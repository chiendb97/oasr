// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The TMA ring between the Hopper lane's producer warp and its consumer
// warpgroups, and the named barriers the lane reserves.
//
// CUTLASS's `PipelineTmaAsync` is the general form of this ring.  Two things
// about it are wrong for a one-CTA kernel, and both are why this file exists:
//
//  * With a cluster of one, every consumer *thread* arrives on the empty
//    barrier (`multicast_consumer_arrival_count = num_consumers`), so each
//    release is 128 or 256 `mbarrier.arrive`s on one shared word.  Here one
//    thread per consumer warpgroup arrives.  That is sound because a
//    warpgroup's `wgmma` is one asynchronous operation for all four of its
//    warps: once `wgmma.wait_group` returns in any of them, the whole
//    warpgroup's reads of the stage are done.  (FlashAttention-3 carries the
//    same fix as `PipelineTmaAsyncNoCluster`, for the same measured reason.)
//  * Its transaction count is a construction-time constant.  The paged
//    producer issues a tile as several page-sized boxes from several lanes; the
//    count is still the whole tile, but the lane that registers it must do so
//    before any other lane's box can land, which is an ordering this ring makes
//    explicit (`producer_acquire` then `__syncwarp` in the caller).
//
// No cluster, no multicast: every barrier is CTA-local.

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>

namespace oasr {
namespace attention {

/*! \brief Named barriers of the Hopper lane.
 *
 * Ids below `cutlass::arch::ReservedNamedBarriers::FirstUserBarrier` belong to
 * CUTLASS (0 is `__syncthreads`).  The hardware has 16.
 */
enum class FmhaSm90Barrier : uint32_t {
    //! Consumers -> producer: the Q tile in shared memory may be overwritten.
    QueryEmpty = uint32_t(cutlass::arch::ReservedNamedBarriers::FirstUserBarrier),
    //! The round-robin between consumer warpgroups (one id per warpgroup).
    WarpSchedulerWG1,
    WarpSchedulerWG2,
    WarpSchedulerWG3,
    //! The zeroing of a V tile's rows past the length (all consumer warpgroups).
    VTail,
    //! Each consumer warpgroup's epilogue staging, on its own (one id each).
    EpilogueWG1,
    EpilogueWG2,
    EpilogueWG3,
};
static_assert(uint32_t(FmhaSm90Barrier::EpilogueWG3) < 16, "the hardware has 16 named barriers");

CUTLASS_DEVICE void fmha_named_sync(uint32_t num_threads, FmhaSm90Barrier id) {
    asm volatile("bar.sync %0, %1;" : : "r"(uint32_t(id)), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE void fmha_named_sync(uint32_t num_threads, uint32_t id) {
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE void fmha_named_arrive(uint32_t num_threads, FmhaSm90Barrier id) {
    asm volatile("bar.arrive %0, %1;" : : "r"(uint32_t(id)), "r"(num_threads) : "memory");
}

CUTLASS_DEVICE void fmha_named_arrive(uint32_t num_threads, uint32_t id) {
    asm volatile("bar.arrive %0, %1;" : : "r"(id), "r"(num_threads) : "memory");
}

/*! \brief A `kStages` ring of TMA-filled shared-memory stages.
 *
 * \tparam kStages ring depth
 *
 * Full barrier: one producer arrival plus the transaction bytes.  Empty
 * barrier: one arrival per consumer warpgroup.
 */
template <int kStages>
struct FmhaTmaPipeline {
    using FullBarrier = cutlass::arch::ClusterTransactionBarrier;
    using EmptyBarrier = cutlass::arch::ClusterBarrier;
    using PipelineState = cutlass::PipelineState<kStages>;

    struct SharedStorage {
        FullBarrier full[kStages];
        EmptyBarrier empty[kStages];
    };

    FullBarrier* full_;
    EmptyBarrier* empty_;
    uint32_t transaction_bytes_;
    uint32_t release_stride_;  //!< threads per release arrival: a warpgroup or a warp

    /*! \brief Bind to the shared storage; the elected thread of warp 0 initialises.
     *
     * The caller must make the initialisation visible (`__syncthreads` after
     * every pipeline is constructed) before any thread waits on it.
     *
     * `per_warp_release`: one release arrival per consumer *warp* rather than
     * per warpgroup.  A stage read only by `wgmma` can be released by one
     * thread of the warpgroup once its `wgmma.wait_group` returns -- the gemm
     * is the warpgroup's.  A stage some warps also read with ordinary loads
     * (`ldmatrix` of the bias tile) cannot: each warp's reads are its own, so
     * each warp arrives after them.
     */
    CUTLASS_DEVICE FmhaTmaPipeline(SharedStorage& storage, uint32_t transaction_bytes,
                                   uint32_t num_consumer_warpgroups, bool init,
                                   bool per_warp_release = false)
        : full_(&storage.full[0]),
          empty_(&storage.empty[0]),
          transaction_bytes_(transaction_bytes),
          release_stride_(per_warp_release ? cutlass::NumThreadsPerWarp
                                           : cutlass::NumThreadsPerWarpGroup) {
        if (init) {
            uint32_t const arrivals =
                num_consumer_warpgroups * (cutlass::NumThreadsPerWarpGroup / release_stride_);
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < kStages; ++s) {
                full_[s].init(1);
                empty_[s].init(arrivals);
            }
            cutlass::arch::fence_barrier_init();
        }
    }

    // --- producer (one warp) ---------------------------------------------

    /*! \brief Wait for the stage to drain; the leader registers the bytes. */
    CUTLASS_DEVICE void producer_acquire(PipelineState const& state, bool is_leader) {
        empty_[state.index()].wait(state.phase());
        if (is_leader) {
            full_[state.index()].arrive_and_expect_tx(transaction_bytes_);
        }
    }

    CUTLASS_DEVICE uint64_t* producer_get_barrier(PipelineState const& state) {
        return reinterpret_cast<uint64_t*>(&full_[state.index()]);
    }

    /*! \brief Before exit: wait for every stage the consumers still hold. */
    CUTLASS_DEVICE void producer_tail(PipelineState state) {
        CUTLASS_PRAGMA_UNROLL
        for (int s = 0; s < kStages; ++s) {
            empty_[state.index()].wait(state.phase());
            ++state;
        }
    }

    // --- consumers (whole warpgroups) -----------------------------------

    CUTLASS_DEVICE void consumer_wait(PipelineState const& state) {
        full_[state.index()].wait(state.phase());
    }

    /*! \brief One arrival per warpgroup (or warp), after its last read. */
    CUTLASS_DEVICE void consumer_release(PipelineState const& state) {
        if (threadIdx.x % release_stride_ == 0) {
            empty_[state.index()].arrive();
        }
    }
};

}  // namespace attention
}  // namespace oasr
