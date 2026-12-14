// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// TVM-FFI JIT binding exports for the slot-state gather / scatter.

#include <tvm/ffi/container/array.h>

#include "tvm_ffi_utils.h"

void slot_state_gather(tvm::ffi::Array<tvm::ffi::Tensor> outputs,
                       tvm::ffi::Array<tvm::ffi::Tensor> buffers, TensorView slot_ids,
                       tvm::ffi::Array<int64_t> axes);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(slot_state_gather, slot_state_gather);

void slot_state_scatter(tvm::ffi::Array<tvm::ffi::Tensor> buffers,
                        tvm::ffi::Array<tvm::ffi::Tensor> sources, TensorView slot_ids,
                        tvm::ffi::Array<int64_t> axes);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(slot_state_scatter, slot_state_scatter);
