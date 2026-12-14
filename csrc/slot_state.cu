// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// TVM-FFI launchers for the slot-state gather / scatter (include/oasr/slot_state.cuh).
//
// Both take the whole list of states at once: `index_select` / `index_copy_`
// for every pair, in one launch per kMaxDescs pairs.  Every pair is validated
// here, on the host, against the kernel's `[outer, rows, inner]` contract; the
// Python side decides beforehand which states meet it (`rows_dense` in
// oasr/functionals/slot_state.py mirrors `Collapse` below) and copies any other
// one itself, so a violation reaching this file is a caller bug and raises.

#include <cstdint>
#include <limits>
#include <oasr/slot_state.cuh>
#include <tvm/ffi/container/array.h>
#include <vector>

#include "tvm_ffi_utils.h"

using namespace oasr;
using oasr::slot_state::kChunkBytes;
using oasr::slot_state::kMaxDescs;
using oasr::slot_state::SlotCopyDesc;
using oasr::slot_state::SlotCopyParams;

using TensorList = tvm::ffi::Array<tvm::ffi::Tensor>;
using AxisList = tvm::ffi::Array<int64_t>;

namespace {

// `t` as `[outer, rows, inner]` around `axis`, strides in bytes.  False when it
// is not: the dimensions after the axis are not one dense block, or the ones
// before it do not collapse to a single stride.  A dimension of extent 1 is
// never stepped along, so its stride is free.
struct Collapsed {
    int64_t outer;
    int64_t rows;
    int64_t inner_bytes;
    int64_t outer_stride;  // bytes; 0 when outer == 1
    int64_t row_stride;    // bytes
};

bool Collapse(const TensorView& t, int64_t axis, Collapsed& out) {
    const int n = t.ndim();
    const int64_t esize = static_cast<int64_t>(get_element_size(t.dtype()));
    int64_t inner = 1;
    int64_t expect = 1;  // the stride a dense inner dimension must have
    for (int d = n - 1; d > axis; --d) {
        if (t.size(d) != 1 && t.stride(d) != expect) {
            return false;
        }
        expect *= t.size(d);
        inner *= t.size(d);
    }
    int64_t outer = 1;
    int64_t outer_stride = 0;
    bool have = false;  // the stride of the innermost non-unit outer dimension
    for (int d = static_cast<int>(axis) - 1; d >= 0; --d) {
        if (t.size(d) == 1) {
            continue;
        }
        if (!have) {
            outer_stride = t.stride(d);
            expect = t.stride(d) * t.size(d);
            have = true;
        } else {
            if (t.stride(d) != expect) {
                return false;
            }
            expect *= t.size(d);
        }
        outer *= t.size(d);
    }
    out.outer = outer;
    out.rows = t.size(axis);
    out.inner_bytes = inner * esize;
    out.outer_stride = outer_stride * esize;
    out.row_stride = t.stride(axis) * esize;
    return true;
}

bool SameDtype(const TensorView& a, const TensorView& b) {
    return a.dtype().code == b.dtype().code && a.dtype().bits == b.dtype().bits &&
           a.dtype().lanes == b.dtype().lanes;
}

int VecBytes(std::initializer_list<int64_t> values) {
    for (int v : {16, 8, 4, 2}) {
        bool ok = true;
        for (int64_t x : values) {
            if (x % v != 0) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return v;
        }
    }
    return 1;
}

// Validate every pair, build its descriptor, launch.  `persistent[i]` is the
// slot-cached tensor (slot axis of length `slot_extent`), `batched[i]` the
// per-step one (slot axis of length `batch`); `gather` says which way bytes move.
void SlotCopy(const TensorList& persistent, const TensorList& batched, TensorView slot_ids,
              const AxisList& axes, bool gather) {
    const char* op = gather ? "slot_state_gather" : "slot_state_scatter";
    const int64_t count = static_cast<int64_t>(persistent.size());
    TVM_FFI_ICHECK_EQ(static_cast<int64_t>(batched.size()), count)
        << op << ": " << count << " persistent tensors but " << batched.size() << " batched ones";
    TVM_FFI_ICHECK_EQ(static_cast<int64_t>(axes.size()), count)
        << op << ": " << count << " tensors but " << axes.size() << " slot axes";
    if (count == 0) {
        return;
    }
    CHECK_INPUT(slot_ids);
    CheckIntVector(slot_ids, 64, 0, "slot_ids", slot_ids);
    const int64_t batch = slot_ids.size(0);
    if (batch == 0) {
        return;
    }
    TVM_FFI_ICHECK_LE(batch, std::numeric_limits<int32_t>::max()) << op << ": batch too large";

    int64_t slot_extent = -1;
    std::vector<SlotCopyDesc> descs;
    descs.reserve(count);
    for (int64_t i = 0; i < count; ++i) {
        TensorView p(persistent[i]);
        TensorView b(batched[i]);
        const int64_t axis = axes[i];
        CHECK_INPUT(p);
        CHECK_INPUT(b);
        TVM_FFI_ICHECK(p.device().device_id == slot_ids.device().device_id &&
                       b.device().device_id == slot_ids.device().device_id)
            << op << ": state " << i << " is not on slot_ids' device";
        TVM_FFI_ICHECK(SameDtype(p, b)) << op << ": state " << i << " has two dtypes";
        TVM_FFI_ICHECK_EQ(p.ndim(), b.ndim()) << op << ": state " << i << " has two ranks";
        TVM_FFI_ICHECK(0 <= axis && axis < p.ndim())
            << op << ": state " << i << " has slot axis " << axis << " outside rank " << p.ndim();
        for (int d = 0; d < p.ndim(); ++d) {
            if (d != axis) {
                TVM_FFI_ICHECK_EQ(p.size(d), b.size(d))
                    << op << ": state " << i << " differs on axis " << d;
            }
        }
        TVM_FFI_ICHECK_EQ(b.size(axis), batch)
            << op << ": state " << i << " has " << b.size(axis) << " rows on its slot axis, "
            << "slot_ids has " << batch;
        if (slot_extent < 0) {
            slot_extent = p.size(axis);
        }
        TVM_FFI_ICHECK_EQ(p.size(axis), slot_extent)
            << op << ": every persistent state needs the same slot extent";
        TVM_FFI_ICHECK(!StorageOverlaps(p, b))
            << op << ": state " << i << "'s two tensors share storage";
        Collapsed pc, bc;
        TVM_FFI_ICHECK(Collapse(p, axis, pc) && Collapse(b, axis, bc))
            << op << ": state " << i << " is not [outer, rows, inner] around axis " << axis
            << " (inner dims must be dense, outer dims must collapse to one stride)";
        if (pc.outer == 0 || pc.inner_bytes == 0) {
            continue;
        }
        TVM_FFI_ICHECK_LE(pc.outer * batch, std::numeric_limits<int32_t>::max())
            << op << ": state " << i << " has too many rows";
        TVM_FFI_ICHECK_LE(pc.inner_bytes, std::numeric_limits<int32_t>::max())
            << op << ": state " << i << " has too wide a row";

        const char* p_ptr = static_cast<const char*>(p.data_ptr());
        const char* b_ptr = static_cast<const char*>(b.data_ptr());
        SlotCopyDesc d{};
        d.src = gather ? p_ptr : b_ptr;
        d.dst = const_cast<char*>(gather ? b_ptr : p_ptr);
        d.src_outer_stride = gather ? pc.outer_stride : bc.outer_stride;
        d.dst_outer_stride = gather ? bc.outer_stride : pc.outer_stride;
        d.src_row_stride = gather ? pc.row_stride : bc.row_stride;
        d.dst_row_stride = gather ? bc.row_stride : pc.row_stride;
        d.rows = static_cast<int32_t>(pc.outer * batch);
        d.inner_bytes = static_cast<int32_t>(pc.inner_bytes);
        d.vec_bytes =
            VecBytes({static_cast<int64_t>(reinterpret_cast<uintptr_t>(p_ptr)),
                      static_cast<int64_t>(reinterpret_cast<uintptr_t>(b_ptr)), pc.inner_bytes,
                      pc.outer_stride, bc.outer_stride, pc.row_stride, bc.row_stride});
        if (d.inner_bytes > kChunkBytes) {
            d.chunks_per_row = (d.inner_bytes + kChunkBytes - 1) / kChunkBytes;
            d.rows_per_item = 1;
        } else {
            d.chunks_per_row = 1;
            d.rows_per_item = kChunkBytes / d.inner_bytes;
        }
        descs.push_back(d);
    }
    TVM_FFI_ICHECK_LE(slot_extent, std::numeric_limits<int32_t>::max())
        << op << ": slot extent too large";

    cudaStream_t stream = get_stream(slot_ids.device());
    const int max_blocks = getDeviceMultiProcessorCount() * 8;
    for (size_t first = 0; first < descs.size(); first += kMaxDescs) {
        SlotCopyParams params{};
        params.slot_ids = static_cast<const int64_t*>(slot_ids.data_ptr());
        params.batch = static_cast<int32_t>(batch);
        params.slot_extent = static_cast<int32_t>(slot_extent);
        params.gather = gather ? 1 : 0;
        int64_t items = 0;
        int n = 0;
        for (size_t k = first; k < descs.size() && n < kMaxDescs; ++k, ++n) {
            SlotCopyDesc d = descs[k];
            d.item_begin = static_cast<int32_t>(items);
            items += d.chunks_per_row > 1
                         ? static_cast<int64_t>(d.rows) * d.chunks_per_row
                         : (static_cast<int64_t>(d.rows) + d.rows_per_item - 1) / d.rows_per_item;
            TVM_FFI_ICHECK_LE(items, std::numeric_limits<int32_t>::max())
                << op << ": too much work for one launch";
            params.desc[n] = d;
        }
        params.num_descs = n;
        params.total_items = static_cast<int32_t>(items);
        const int64_t warps_per_block = 256 / 32;
        const int blocks = static_cast<int>(
            std::min<int64_t>(max_blocks, (items + warps_per_block - 1) / warps_per_block));
        cudaError_t status = slot_state::LaunchSlotCopy(params, blocks, stream);
        TVM_FFI_ICHECK(status == cudaSuccess)
            << op << " launch failed: " << cudaGetErrorString(status);
    }
}

}  // namespace

// out[i] = buffers[i].index_select(axes[i], slot_ids), for every i.
void slot_state_gather(TensorList outputs, TensorList buffers, TensorView slot_ids, AxisList axes) {
    SlotCopy(buffers, outputs, slot_ids, axes, /*gather=*/true);
}

// buffers[i].index_copy_(axes[i], slot_ids, sources[i]), for every i.  `buffers`
// is the destination, so it comes first (AGENTS.md rule 4).
void slot_state_scatter(TensorList buffers, TensorList sources, TensorView slot_ids,
                        AxisList axes) {
    SlotCopy(buffers, sources, slot_ids, axes, /*gather=*/false);
}
