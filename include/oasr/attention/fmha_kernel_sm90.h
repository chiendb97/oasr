// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The Hopper lane's kernel shell: one producer warpgroup, one to three consumer
// warpgroups, a persistent tile loop, and the barriers between them.
//
// Structurally FlashAttention-3's `hopper/flash_fwd_kernel_sm90.h`:
//
//  * Warpgroup 0 is the producer.  It gives back its registers
//    (`setmaxnreg.dec` to 24 with two consumer warpgroups) and only its first
//    warp stays: it issues every TMA, so the consumers never wait on an
//    address computation and get `setmaxnreg.inc` to 240.
//  * The tile loop is **persistent** (`FmhaStaticPersistentScheduler`): one CTA
//    per SM (two for a 64-row tile at head dim 64) walks the tile list, and the
//    producer -- which keeps no per-tile state the consumers need -- runs ahead
//    into the next tile's Q, K and V while the consumers are still in this
//    tile's last gemms and epilogue.
//    That matters more for OASR than for FA3's benchmarks: a Conformer
//    utterance is ~250 frames, two K tiles, so a non-persistent CTA would spend
//    a large share of its life in its prologue with nothing to overlap it.
//
// Not carried over: clusters and multicast (a CTA's K/V is never another's),
// FA3's `barrier_O` (`sO` does not overlay the ring here, see
// `fmha_epilogue_sm90.h`), and its append-KV, rotary, FP8 and pack-GQA paths.

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>

#include "fmha_pipeline_sm90.h"
#include "fmha_seqlen.h"
#include "fmha_softmax.h"

namespace oasr {
namespace attention {

using namespace cute;

/*! \brief A grid of the CTAs the device holds at once, striding through the tile list.
 *
 * Tile order is `m_block` fastest, then head, then `(batch, split)`: the CTAs
 * running at any moment hold neighbouring Q tiles of the same head, so their
 * K/V reads hit L2 after the first.  Under a local mask a higher Q tile sees
 * at least as many keys, so `m_block` is walked from the top (longest first).
 *
 * Under a causal mask the stride hands out work **in pairs**.  Top-left causal
 * Q tile `m` sees `m + 1` K tiles' worth of keys, so tiles `N - 1 - p` and `p`
 * of one head together cost the same for every `p`; a CTA takes both, and the
 * grid strides over the pairs.  Every CTA then does the same work to within a
 * pair, where striding over single tiles longest-first left the slowest CTA
 * 1.1-1.75x the mean (the one running the head's top tiles each round) -- and
 * the kernel takes as long as its slowest CTA.  Still static: which CTA runs a
 * tile never changes what is computed, so the output is the same bits either
 * way.
 */
struct FmhaStaticPersistentScheduler {
    struct SharedStorage {};

    struct Arguments {
        int num_blocks_m;
        int num_head;
        int batch;
        int num_splits;
        int num_sms;
        bool longest_first;
        //! Hand out `(N - 1 - p, p)` pairs of Q tiles (a causal mask).
        bool paired = false;
    };

    struct Params {
        //! Work units: tiles, or pairs of tiles when `paired`.
        int total_units;
        int num_blocks_m;
        int grid;
        //! Divides a unit index: by `num_blocks_m`, or by the pair count.
        cutlass::FastDivmod unit_divmod;
        cutlass::FastDivmod head_divmod;
        cutlass::FastDivmod split_divmod;
        bool longest_first;
        bool paired;
    };

    static Params to_underlying_arguments(Arguments const& a) {
        int const splits = a.num_splits > 0 ? a.num_splits : 1;
        int const per_head = a.paired ? (a.num_blocks_m + 1) / 2 : a.num_blocks_m;
        int const total = per_head * a.num_head * a.batch * splits;
        int const grid = std::max(1, std::min(total, a.num_sms));
        return Params{total,
                      a.num_blocks_m,
                      grid,
                      cutlass::FastDivmod(std::max(1, per_head)),
                      cutlass::FastDivmod(a.num_head),
                      cutlass::FastDivmod(splits),
                      a.longest_first,
                      a.paired};
    }

    static dim3 get_grid_shape(Params const& params) { return dim3(uint32_t(params.grid), 1, 1); }

    struct WorkTileInfo {
        //! A tile index; when `paired`, `2 * pair + (0: the long tile, 1: the short)`.
        int tile_idx;

        CUTLASS_DEVICE int unit(Params const& params) const {
            return params.paired ? (tile_idx >> 1) : tile_idx;
        }

        CUTLASS_DEVICE bool is_valid(Params const& params) const {
            return unit(params) < params.total_units;
        }

        //! `(m_block, head, batch)`; the split comes from `get_split`.
        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t> get_block_coord(
            Params const& params) const {
            int pos, rest, bidh, bidb_split;
            rest = params.unit_divmod.divmod(pos, unit(params));
            bidb_split = params.head_divmod.divmod(bidh, rest);
            int split;
            int const bidb = params.split_divmod.divmod(split, bidb_split);
            int m_block = pos;
            if (params.paired) {
                m_block = (tile_idx & 1) ? pos : params.num_blocks_m - 1 - pos;
            } else if (params.longest_first) {
                m_block = params.num_blocks_m - 1 - pos;
            }
            return {m_block, bidh, bidb};
        }

        CUTLASS_DEVICE int get_split(Params const& params) const {
            int const bidb_split = params.head_divmod.divide(params.unit_divmod.divide(unit(params)));
            int split;
            params.split_divmod.divmod(split, bidb_split);
            return split;
        }
    };

    CUTLASS_DEVICE FmhaStaticPersistentScheduler(SharedStorage*) {}

    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& params) const {
        return {params.paired ? 2 * int(blockIdx.x) : int(blockIdx.x)};
    }

    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& params,
                                              WorkTileInfo const& current) const {
        if (!params.paired) {
            return {current.tile_idx + params.grid};
        }
        if ((current.tile_idx & 1) == 0) {
            // The pair's short tile, unless the long one was the middle of an
            // odd count (`p == N - 1 - p`) and so the whole pair.
            int pos;
            params.unit_divmod.divmod(pos, current.tile_idx >> 1);
            if (2 * pos + 1 < params.num_blocks_m) {
                return {current.tile_idx + 1};
            }
        }
        return {2 * ((current.tile_idx >> 1) + params.grid)};
    }
};

template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
struct FmhaKernelSm90 {
    using CollectiveMainloop = CollectiveMainloop_;
    using CollectiveEpilogue = CollectiveEpilogue_;
    using TileScheduler = TileScheduler_;

    using Element = typename CollectiveMainloop::Element;
    using TileShape_MNK_PV = typename CollectiveMainloop::TileShape_MNK_PV;
    using TiledMmaPV = typename CollectiveMainloop::TiledMmaPV;
    using Pipeline = typename CollectiveMainloop::Pipeline;
    using PipelineState = typename CollectiveMainloop::PipelineState;
    using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;

    static constexpr bool Split = CollectiveMainloop::Split;
    static constexpr int kBlockM = CollectiveMainloop::kBlockM;
    static constexpr int NumMmaWarpGroups = CollectiveMainloop::NumMmaWarpGroups;
    static constexpr int NumMmaThreads = CollectiveMainloop::NumMmaThreads;
    static constexpr uint32_t MaxThreadsPerBlock =
        NumMmaThreads + cutlass::NumThreadsPerWarpGroup;
    //! A one-warpgroup tile (64 rows: the short-query shapes, a streaming
    //! chunk or a cross-attention) is small enough to keep two CTAs resident
    //! per SM, and needs to: its tiles are a few K blocks long, so one CTA's
    //! prologue -- the Q load, the first K wait, the epilogue -- is most of
    //! its life, and only a second CTA hides it.  Two CTAs share the register
    //! file, so such a tile does not rebalance with `setmaxnreg` (128 each,
    //! what `__launch_bounds__(256, 2)` gives every thread already).  Wider
    //! tiles keep one CTA and FlashAttention-3's register split.
    //! Head dim 64 only: at 128 the output accumulator alone is 64 registers
    //! and the 128-register cap spills (measured: 272-1692 bytes).
    static constexpr uint32_t MinBlocksPerMultiprocessor =
        (NumMmaWarpGroups == 1 && CollectiveMainloop::kHeadDim <= 64) ? 2 : 1;
    static constexpr bool UseRegisterReconfig = MinBlocksPerMultiprocessor == 1;
    //! `setmaxnreg` targets: the producer warpgroup gives back what the
    //! consumers take, within the 64K-register file of one resident CTA
    //! (FlashAttention-3's split per consumer count).
    static constexpr uint32_t LoadRegisterRequirement =
        NumMmaWarpGroups == 1 ? 56 : (NumMmaWarpGroups == 2 ? 24 : 32);
    static constexpr uint32_t MmaRegisterRequirement =
        NumMmaWarpGroups == 1 ? 256 : (NumMmaWarpGroups == 2 ? 240 : 160);

    struct SharedStorage {
        struct TensorStorage : cute::aligned_struct<1024> {
            typename CollectiveMainloop::TensorStorage mainloop;
            typename CollectiveEpilogue::TensorStorage epilogue;
        } tensors;
        struct PipelineStorage : cute::aligned_struct<16> {
            alignas(16) cutlass::arch::ClusterTransactionBarrier barrier_q;
            alignas(16) typename Pipeline::SharedStorage pipeline_k;
            alignas(16) typename Pipeline::SharedStorage pipeline_v;
        } pipelines;
    };

    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    struct Params {
        typename CollectiveMainloop::Params mainloop;
        typename CollectiveEpilogue::Params epilogue;
        typename TileScheduler::Params scheduler;
    };

    static dim3 get_grid_shape(Params const& params) {
        return TileScheduler::get_grid_shape(params.scheduler);
    }
    static dim3 get_block_shape() { return dim3(MaxThreadsPerBlock, 1, 1); }

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);
        int const warp_idx = cutlass::canonical_warp_idx_sync();
        int const warp_group_idx = cutlass::canonical_warp_group_idx();
        bool const lane_predicate = cute::elect_one_sync();

        bool const initializer = warp_idx == 0 && lane_predicate;
        if (initializer) {
            CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
            CollectiveEpilogue::prefetch_tma_descriptors(params.epilogue);
            shared_storage.pipelines.barrier_q.init(1);
        }
        // K's stage also carries the bias tile when it comes by TMA, and a
        // bias variant releases K per warp (`FmhaTmaPipeline`).
        Pipeline pipeline_k(shared_storage.pipelines.pipeline_k,
                            CollectiveMainloop::TmaTransactionBytesKV +
                                (params.mainloop.bias_tma
                                     ? CollectiveMainloop::TmaTransactionBytesBias
                                     : 0u),
                            NumMmaWarpGroups, initializer,
                            /*per_warp_release=*/CollectiveMainloop::Has_bias);
        Pipeline pipeline_v(shared_storage.pipelines.pipeline_v,
                            CollectiveMainloop::TmaTransactionBytesKV, NumMmaWarpGroups,
                            initializer);
        __syncthreads();

        CollectiveMainloop mainloop;
        CollectiveEpilogue epilogue;
        TileScheduler scheduler(nullptr);

        auto seqlen_info = [&](int const bidb) {
            return SeqlenInfo_t{bidb,
                                int(get<0>(params.mainloop.shape_q)),
                                int(get<0>(params.mainloop.shape_k)),
                                params.mainloop.cu_seqlens_q,
                                params.mainloop.cu_seqlens_k,
                                params.mainloop.seqused_k,
                                params.mainloop.seqstarts_k,
                                params.mainloop.bias_offsets};
        };

        if (warp_group_idx == 0) {
            // --- producer -------------------------------------------------
            if constexpr (UseRegisterReconfig) {
                cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
            }
            int const warp_idx_in_wg = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
            if (warp_idx_in_wg != 0) {
                return;
            }
            PipelineState smem_pipe_write{0, 1, 0};
            int work_idx = 0;
            CUTLASS_PRAGMA_NO_UNROLL
            for (auto work = scheduler.get_initial_work(params.scheduler);
                 work.is_valid(params.scheduler);
                 work = scheduler.get_next_work(params.scheduler, work)) {
                auto const block_coord = work.get_block_coord(params.scheduler);
                SeqlenInfo_t const info = seqlen_info(get<2>(block_coord));
                mainloop.load(params.mainloop, pipeline_k, pipeline_v, smem_pipe_write,
                              shared_storage, info, block_coord, work.get_split(params.scheduler),
                              work_idx);
            }
            mainloop.load_tail(pipeline_k, pipeline_v, smem_pipe_write);
        } else {
            // --- consumers ------------------------------------------------
            if constexpr (UseRegisterReconfig) {
                cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
            }
            int const thread_idx = int(threadIdx.x) - cutlass::NumThreadsPerWarpGroup;
            TiledMmaPV tiled_mma_pv;
            PipelineState smem_pipe_read;
            CollectiveMainloop::mma_init(warp_group_idx - 1);
            int work_idx = 0;
            CUTLASS_PRAGMA_NO_UNROLL
            for (auto work = scheduler.get_initial_work(params.scheduler);
                 work.is_valid(params.scheduler);
                 work = scheduler.get_next_work(params.scheduler, work)) {
                auto const block_coord = work.get_block_coord(params.scheduler);
                SeqlenInfo_t const info = seqlen_info(get<2>(block_coord));
                int const split_idx = work.get_split(params.scheduler);

                // The row max as a tree with three consumer warpgroups, a chain
                // with fewer: bit-identical, and measured each way (`Softmax`).
                Softmax<2 * (2 * kBlockM / NumMmaThreads),
                        /*kTreeMax=*/(CollectiveMainloop::NumMmaWarpGroups >= 3)>
                    softmax(
                    params.mainloop.softmax_scale_log2);
                softmax.init();
                Tensor tOrO = partition_fragment_C(tiled_mma_pv, select<0, 1>(TileShape_MNK_PV{}));
                bool const tile_valid = mainloop.mma(params.mainloop, pipeline_k, pipeline_v,
                                                     smem_pipe_read, tOrO, softmax, thread_idx,
                                                     work_idx, info, block_coord, split_idx,
                                                     shared_storage);
                if constexpr (Split) {
                    // An empty split still stores: its LSE is -inf and the
                    // combine weights it to zero (see `fmha_kernel.h`).
                    if (!tile_valid) {
                        cute::clear(tOrO);
                    }
                    epilogue.store_partial(params.epilogue, tOrO, softmax.log_sum_exp(),
                                           tiled_mma_pv, thread_idx, info, block_coord,
                                           split_idx);
                } else if (tile_valid) {
                    epilogue.store(params.epilogue, tOrO, shared_storage, tiled_mma_pv,
                                   thread_idx, info, block_coord);
                } else {
                    epilogue.store_zero(params.epilogue, thread_idx, info, block_coord);
                }
            }
            if constexpr (!Split) {
                epilogue.store_tail(thread_idx);
            }
        }
    }
};

}  // namespace attention
}  // namespace oasr
