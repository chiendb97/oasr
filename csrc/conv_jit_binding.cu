// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// TVM-FFI JIT binding exports for conv1d kernels.

#include "tvm_ffi_utils.h"

// Forward declarations — conv1d launchers
void depthwise_conv1d(TensorView output, TensorView input, TensorView weight, Optional bias_opt,
                      int64_t padding_left, int64_t padding_right, Optional mask_opt,
                      bool add_input);
void depthwise_conv1d_varlen(TensorView output, TensorView input, TensorView weight,
                             Optional bias_opt, Optional fill_opt, TensorView cu_seqlens,
                             Optional seq_ids_opt, int64_t max_seqlen, int64_t padding_left,
                             int64_t padding_right);
void depthwise_conv1d_silu(TensorView output, TensorView input, TensorView weight,
                           Optional bias_opt, int64_t padding_left, int64_t padding_right);
void causal_conv1d(TensorView output, TensorView input, TensorView state, TensorView weight,
                   Optional bias_opt);

// TVM-FFI symbol exports
TVM_FFI_DLL_EXPORT_TYPED_FUNC(depthwise_conv1d, depthwise_conv1d);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(depthwise_conv1d_varlen, depthwise_conv1d_varlen);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(depthwise_conv1d_silu, depthwise_conv1d_silu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(causal_conv1d, causal_conv1d);
