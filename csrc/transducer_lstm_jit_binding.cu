// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// TVM-FFI JIT binding exports for the LSTM-predictor greedy decode.

#include <tvm/ffi/container/array.h>

#include "tvm_ffi_utils.h"

void lstm_greedy_decode(TensorView tokens, TensorView frames, Optional probs, TensorView counts,
                        TensorView h_out, TensorView c_out, TensorView dec_proj_out,
                        TensorView workspace, TensorView enc_proj, TensorView lengths,
                        TensorView h_in, TensorView c_in, TensorView dec_proj_in, TensorView emb,
                        TensorView w_lstm, TensorView b_lstm, TensorView w_proj, TensorView b_proj,
                        TensorView w_head, TensorView b_head, int64_t vocab, int64_t max_sym,
                        int64_t blank, int64_t grid, int64_t window, int64_t slots, int64_t ring,
                        int64_t smem);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(lstm_greedy_decode, lstm_greedy_decode);

tvm::ffi::Array<int64_t> lstm_greedy_plan(int64_t batch, int64_t hidden, int64_t layers,
                                          int64_t joiner, int64_t vocab, bool track, int64_t sms,
                                          int64_t smem, int64_t grid, int64_t window, int64_t slots,
                                          int64_t ring);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(lstm_greedy_plan, lstm_greedy_plan);
