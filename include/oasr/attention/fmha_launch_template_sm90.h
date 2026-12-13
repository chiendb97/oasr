// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Build and launch the Hopper (sm_90a) warp-specialised FMHA.
//
// A separate entry point from `run_fmha` rather than a `kIsWarpSpecialized`
// arm inside it, because on sm_90 the two lanes coexist: this one serves what
// TMA can address -- head dims 64 and 128, 16-byte aligned strides, pages of a
// multiple of 16 rows -- and `run_fmha<90, ...>` (the Ampere-class
// collective, which runs on Hopper unchanged) keeps everything else: packed
// varlen, an fp8 KV cache, other head dims, odd strides.  The Python router
// (`oasr/functionals/attention.py`) picks per call from the same facts this
// file checks, and this file still refuses -- `cudaErrorNotSupported` -- what
// it cannot address rather than issuing a TMA on a misaligned base.

#pragma once

#include <algorithm>

#include <cuda_runtime.h>

#include <oasr/common/arch_dispatch.h>
#include <oasr/common/cute_sm80.h>

#include "fmha_epilogue_sm90.h"
#include "fmha_kernel_sm90.h"
#include "fmha_mainloop_sm90.h"
#include "fmha_params.h"

namespace oasr {
namespace attention {

/*! \brief The Hopper lane's tile for one (head dim, element) cell.
 *
 * `block_m` is 64 rows per consumer warpgroup, ping-ponged round-robin.
 * The ring is as deep as shared memory allows under the 227 KiB opt-in once
 * `sQ` and the epilogue's own `sO` are paid for.  Mirrored in Python by
 * `oasr/jit/fmha.py::sm90_tile` -- the test pins the two together.
 */
struct FmhaSm90Tile {
    int block_m;
    int block_n;
    int stages;
};

constexpr FmhaSm90Tile fmhaSm90Tile(int head_dim) {
    // D=64:  Q 24 KiB + (K + V) 2 x 2 x 16 KiB + O 24 KiB = 112 KiB; three
    //        consumer warpgroups (~8% over 128 rows on the long shapes).
    // D=128: Q 32 KiB + (K + V) 2 x 2 x 32 KiB + O 32 KiB = 192 KiB.
    return head_dim <= 64 ? FmhaSm90Tile{192, 128, 2} : FmhaSm90Tile{128, 128, 2};
}

/*! \brief The tile a bias variant runs.
 *
 * Two limits a bias adds:
 *  * registers: the bias tile is read into the score accumulator's layout,
 *    32 more registers a thread at 192 rows, where three consumer warpgroups
 *    have 160 each -- it spills (measured: 0.8-2.5 KB).  A bias variant runs
 *    two warpgroups, 128 rows, instead;
 *  * shared memory: one `block_m x block_n` bias tile per K stage
 *    (`CollectiveFmhaMainloopSm90::SmemLayoutBias`).  Where that would
 *    overflow the 227 KiB opt-in -- head dim 128 at 128 x 128 -- the K tile
 *    narrows to 64 columns.
 * Mirrored by `oasr/jit/fmha.py::sm90_fit_bias`.
 */
constexpr FmhaSm90Tile fmhaSm90FitBias(FmhaSm90Tile t, int head_dim, bool has_bias,
                                       int elem_bytes) {
    if (has_bias && t.block_m > 128) {
        t.block_m = 128;
    }
    auto bytes = [&](FmhaSm90Tile x) {
        return (2 * x.block_m * head_dim + 2 * x.stages * x.block_n * head_dim +
                (has_bias ? x.stages * x.block_m * x.block_n : 0)) *
                   elem_bytes +
               2048;
    };
    return bytes(t) <= 227 * 1024 ? t : FmhaSm90Tile{t.block_m, 64, t.stages};
}

/*! \brief Whether TMA can address this problem; the launcher refuses otherwise.
 *
 * A tensor map wants a 16-byte aligned base and every stride but the
 * innermost a multiple of 16 bytes.  A paged pool additionally needs pages of a
 * whole number of 16-row boxes.  Host-side, from the arguments only.
 */
template <class Element>
bool fmhaSm90Addressable(FmhaParams<Element> const& p, bool paged) {
    auto aligned_ptr = [](void const* ptr) {
        return (reinterpret_cast<uintptr_t>(ptr) % 16) == 0;
    };
    auto aligned_stride = [](StrideQKV const& s) {
        int64_t const e = int64_t(sizeof(Element));
        return (cute::get<0>(s) * e) % 16 == 0 && (cute::get<2>(s) * e) % 16 == 0 &&
               (cute::get<3>(s) * e) % 16 == 0;
    };
    if (!aligned_ptr(p.ptr_q) || !aligned_ptr(p.ptr_k) || !aligned_ptr(p.ptr_v) ||
        !aligned_ptr(p.ptr_o)) {
        return false;
    }
    if (!aligned_stride(p.stride_q) || !aligned_stride(p.stride_k) ||
        !aligned_stride(p.stride_v) || !aligned_stride(p.stride_o)) {
        return false;
    }
    if (p.cu_seqlens_q != nullptr || p.cu_seqlens_k != nullptr || p.bias_offsets != nullptr) {
        return false;  // packed varlen: the Ampere-class collective's
    }
    if (paged && (int(cute::get<0>(p.shape_k)) % 16) != 0) {
        return false;
    }
    return true;
}

template <int kHeadDim, class Element, bool Is_causal, bool Is_local, bool Has_bias,
          bool PagedKV, bool Split = false, int kBlockM_ = 0, int kBlockN_ = 0,
          int kStages_ = 0>
cudaError_t run_fmha_sm90(FmhaParams<Element> const& params, cudaStream_t stream) {
    static_assert(kHeadDim == 64 || kHeadDim == 128, "the Hopper lane serves D 64 and 128");
    static constexpr FmhaSm90Tile kTile = fmhaSm90FitBias(
        kBlockM_ > 0 ? FmhaSm90Tile{kBlockM_, kBlockN_, kStages_} : fmhaSm90Tile(kHeadDim),
        kHeadDim, Has_bias, int(sizeof(Element)));

    if (!fmhaSm90Addressable(params, PagedKV)) {
        return cudaErrorNotSupported;
    }

    using CollectiveMainloop =
        CollectiveFmhaMainloopSm90<kTile.block_m, kTile.block_n, kHeadDim, kTile.stages, Element,
                                   Is_causal, Is_local, Has_bias, PagedKV, Split>;
    using CollectiveEpilogue = CollectiveFmhaEpilogueSm90<kTile.block_m, kHeadDim, Element,
                                                          CollectiveMainloop::NumMmaThreads>;
    using Scheduler = FmhaStaticPersistentScheduler;
    using AttnKernel = FmhaKernelSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>;
    static_assert(AttnKernel::SharedStorageSize <= 227 * 1024,
                  "the Hopper tile does not fit sm_90's shared memory");
    // The persistent grid: as many CTAs as can be resident at once.  The
    // kernel's launch bounds ask for this many per SM; shared memory (228 KiB
    // per SM, 1 KiB of it reserved per CTA) may allow fewer.
    constexpr int kCtasPerSm =
        std::max(1, std::min(int(AttnKernel::MinBlocksPerMultiprocessor),
                             int((228 * 1024) / (AttnKernel::SharedStorageSize + 1024))));

    typename AttnKernel::Params kernel_params;
    kernel_params.mainloop = CollectiveMainloop::to_underlying_arguments(params);
    // `shape_q` carries the *real* head dim: the store predicate bounds the
    // columns written by it (see `run_fmha`).
    kernel_params.epilogue = CollectiveEpilogue::to_underlying_arguments(
        params.ptr_o, params.shape_q, params.stride_o, params.ptr_o_partial,
        params.ptr_lse_partial);

    int const num_blocks_m = cute::ceil_div(int(cute::get<0>(params.shape_q)), kTile.block_m);
    int const num_splits = Split ? (params.num_splits > 0 ? params.num_splits : 1) : 1;
    kernel_params.scheduler = Scheduler::to_underlying_arguments(
        {num_blocks_m, int(cute::get<2>(params.shape_q)), int(cute::get<3>(params.shape_q)),
         num_splits,
         oasr::getDeviceMultiProcessorCount() * kCtasPerSm,
         /*longest_first=*/Is_causal || Is_local,
         /*paired=*/Is_causal});

    return cute_sm80::launch_kernel<AttnKernel>(kernel_params, stream);
}

}  // namespace attention
}  // namespace oasr
