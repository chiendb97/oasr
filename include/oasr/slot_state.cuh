// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Pure CUDA kernel for slot-addressed streaming state: the gather of every
// declared state's active slots before a chunk forward, and the scatter of the
// new state back after it, each as one launch for all the states.
//
// A slot-cached encoder declares one persistent tensor per state, the stream's
// slot on a declared axis (`oasr/cache/state.py`).  A Zipformer declares about a
// hundred, so the per-state `index_select` / `index_copy_` pair was ~200 copy
// kernels per streaming step -- each a few microseconds of latency, together the
// largest single cost of the step's graph.  This kernel takes the whole list.
//
// Every operand is described as `[outer, rows, inner]`: `inner` the dimensions
// after the slot axis, which must be one dense block; `outer` the dimensions
// before it, which must collapse to one stride; `rows` the slot axis itself --
// the cache's slot extent on the persistent side and the batch on the other.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace oasr {
namespace slot_state {

//! Descriptors one launch carries.  The parameter block stays inside the
//! 4 KiB every CUDA version accepts (`SlotCopyParams` is ~3.5 KiB); a longer
//! list is split across launches by the caller.
constexpr int kMaxDescs = 48;

//! Bytes one work item copies from one wide row.  A narrower row is packed
//! several to an item instead, so a warp has about this much to move either way.
constexpr int kChunkBytes = 4096;

//! Vectors a lane keeps in flight per loop trip.
constexpr int kUnroll = 4;

//! One operand pair: `src` and `dst` as `[outer, rows, inner]`, strides in bytes.
struct SlotCopyDesc {
    const char* src;
    char* dst;
    int64_t src_outer_stride;
    int64_t dst_outer_stride;
    int64_t src_row_stride;
    int64_t dst_row_stride;
    int32_t item_begin;      // first work item of this pair (exclusive prefix sum)
    int32_t rows;            // outer * batch
    int32_t rows_per_item;   // > 1 only when inner_bytes < kChunkBytes
    int32_t chunks_per_row;  // > 1 only when inner_bytes > kChunkBytes
    int32_t inner_bytes;
    int32_t vec_bytes;  // 16, 8, 4, 2 or 1: divides every address and stride above
};

struct SlotCopyParams {
    SlotCopyDesc desc[kMaxDescs];
    const int64_t* slot_ids;  // (batch,)
    int32_t num_descs;
    int32_t batch;
    int32_t total_items;
    int32_t slot_extent;  // the persistent side's slot-axis length
    int32_t gather;       // 1: the slot indexes the source rows; 0: the destination's
};

namespace detail {

template <int V>
struct VecOf;
template <>
struct VecOf<16> {
    using type = uint4;
};
template <>
struct VecOf<8> {
    using type = uint2;
};
template <>
struct VecOf<4> {
    using type = uint32_t;
};
template <>
struct VecOf<2> {
    using type = uint16_t;
};
template <>
struct VecOf<1> {
    using type = uint8_t;
};

// The `[outer, rows, inner]` row of `row`, as source and destination offsets.
__device__ __forceinline__ void RowOffsets(const SlotCopyParams& p, const SlotCopyDesc& d,
                                           int32_t row, int64_t& src_off, int64_t& dst_off) {
    const int32_t outer = row / p.batch;
    const int32_t b = row - outer * p.batch;
    const int64_t slot = p.slot_ids[b];
    if (slot < 0 || slot >= p.slot_extent) {
        // What `index_select` / `index_copy_` do with an out-of-range index: a
        // device-side fault, not a silent copy from (or into) a neighbour.
        __trap();
    }
    const int64_t src_row = p.gather ? slot : b;
    const int64_t dst_row = p.gather ? b : slot;
    src_off = outer * d.src_outer_stride + src_row * d.src_row_stride;
    dst_off = outer * d.dst_outer_stride + dst_row * d.dst_row_stride;
}

// One work item: `n_rows` consecutive rows from `first_row`, bytes
// [byte_begin, byte_end) of each, `V` bytes per access, a warp's lanes striding
// through the item's vectors.
template <int V>
__device__ __forceinline__ void CopyItem(const SlotCopyParams& p, const SlotCopyDesc& d,
                                         int32_t first_row, int32_t n_rows, int32_t byte_begin,
                                         int32_t byte_end, int lane) {
    using VecT = typename VecOf<V>::type;
    const int32_t per_row = (byte_end - byte_begin) / V;
    const int32_t total = n_rows * per_row;
    // A single-row item (the common case for a wide state) resolves its slot
    // once; a packed item resolves it per access.
    int64_t row_src = 0, row_dst = 0;
    if (n_rows == 1) {
        RowOffsets(p, d, first_row, row_src, row_dst);
    }
    for (int32_t v0 = lane; v0 < total; v0 += 32 * kUnroll) {
        VecT buf[kUnroll];
        char* dst[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int32_t v = v0 + u * 32;
            dst[u] = nullptr;
            if (v < total) {
                int64_t src_off = row_src, dst_off = row_dst;
                int32_t r = 0;
                if (n_rows != 1) {
                    r = v / per_row;
                    RowOffsets(p, d, first_row + r, src_off, dst_off);
                }
                const int32_t off = byte_begin + (v - r * per_row) * V;
                buf[u] = *reinterpret_cast<const VecT*>(d.src + src_off + off);
                dst[u] = d.dst + dst_off + off;
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (dst[u] != nullptr) {
                *reinterpret_cast<VecT*>(dst[u]) = buf[u];
            }
        }
    }
}

}  // namespace detail

// One warp per work item, grid-striding.  An item belongs to the last pair whose
// `item_begin` does not exceed it (a binary search over at most kMaxDescs).
// `__grid_constant__`: the descriptors are read in place from the parameter
// bank, so indexing them by a runtime value does not copy the block per thread.
__global__ void SlotCopyKernel(const __grid_constant__ SlotCopyParams p) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t warps = static_cast<int32_t>((gridDim.x * blockDim.x) >> 5);
    for (int32_t item = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
         item < p.total_items; item += warps) {
        int lo = 0;
        int hi = p.num_descs - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (p.desc[mid].item_begin <= item) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const SlotCopyDesc& d = p.desc[lo];
        const int32_t local = item - d.item_begin;
        int32_t first_row, n_rows, byte_begin, byte_end;
        if (d.chunks_per_row > 1) {
            first_row = local / d.chunks_per_row;
            n_rows = 1;
            byte_begin = (local - first_row * d.chunks_per_row) * kChunkBytes;
            byte_end = min(d.inner_bytes, byte_begin + kChunkBytes);
        } else {
            first_row = local * d.rows_per_item;
            n_rows = min(d.rows_per_item, d.rows - first_row);
            byte_begin = 0;
            byte_end = d.inner_bytes;
        }
        switch (d.vec_bytes) {
            case 16:
                detail::CopyItem<16>(p, d, first_row, n_rows, byte_begin, byte_end, lane);
                break;
            case 8:
                detail::CopyItem<8>(p, d, first_row, n_rows, byte_begin, byte_end, lane);
                break;
            case 4:
                detail::CopyItem<4>(p, d, first_row, n_rows, byte_begin, byte_end, lane);
                break;
            case 2:
                detail::CopyItem<2>(p, d, first_row, n_rows, byte_begin, byte_end, lane);
                break;
            default:
                detail::CopyItem<1>(p, d, first_row, n_rows, byte_begin, byte_end, lane);
                break;
        }
    }
}

//! Launch one batch of at most kMaxDescs pairs.  `blocks` x 256 threads.
inline cudaError_t LaunchSlotCopy(const SlotCopyParams& params, int blocks, cudaStream_t stream) {
    if (params.total_items == 0 || params.num_descs == 0) {
        return cudaSuccess;
    }
    SlotCopyKernel<<<blocks, 256, 0, stream>>>(params);
    return cudaGetLastError();
}

}  // namespace slot_state
}  // namespace oasr
