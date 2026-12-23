// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// TVM-FFI launcher for the fused greedy decode with an LSTM predictor.

#include <limits>
#include <oasr/transducer/lstm_greedy.cuh>
#include <tvm/ffi/container/array.h>

#include "tvm_ffi_utils.h"

using namespace oasr;

namespace {

constexpr DLDataType dl_int64 = {kDLInt, 64, 1};

bool is_dtype(const TensorView& t, DLDataType d) {
    return t.dtype().code == d.code && t.dtype().bits == d.bits && t.dtype().lanes == d.lanes;
}

// Contiguous, on the device, and 16-byte aligned: what the kernel loads as vectors.
void check_vectors(const TensorView& t, const char* name) {
    CHECK_INPUT(t);
    CHECK_CONTIGUOUS_INPUT(t);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16, 0u)
        << name << " must be 16-byte aligned (the kernel reads 16-byte vectors)";
}

// A packed weight or bias of `bytes` bytes (LstmGreedyWeights lays them out).
void check_packed(const TensorView& t, const char* name, int64_t bytes) {
    check_vectors(t, name);
    TVM_FFI_ICHECK(t.numel() * (t.dtype().bits / 8) == bytes)
        << name << " must hold " << bytes << " bytes, packed by LstmGreedyWeights.prepare; got "
        << t.numel() * (t.dtype().bits / 8);
}

transducer::LstmGreedyShape shape_of(int64_t batch, int64_t hidden, int64_t layers, int64_t joiner,
                                     int64_t vocab) {
    transducer::LstmGreedyShape s{};
    s.B = static_cast<int>(batch);
    s.H = static_cast<int>(hidden);
    s.L = static_cast<int>(layers);
    s.J = static_cast<int>(joiner);
    s.V = static_cast<int>(vocab);
    return s;
}

transducer::LstmGreedyTuning tuning_of(int64_t grid, int64_t window, int64_t slots, int64_t ring,
                                       int64_t smem) {
    transducer::LstmGreedyTuning t{};
    t.grid = static_cast<int>(grid);
    t.window = static_cast<int>(window);
    t.slots = static_cast<int>(slots);
    t.ring = static_cast<int>(ring);
    t.smem = static_cast<int>(smem);
    return t;
}

}  // namespace

// Greedy-decode `enc_proj` with an LSTM predictor from the state `(h_in, c_in,
// dec_proj_in)`: one cooperative launch, at most one CTA per SM.  The weights are packed
// for the tensor cores and the biases fp32 (LstmGreedyWeights.prepare).  `workspace` is a
// byte tensor of the plan's workspace bytes; `grid`, `window`, `slots`, `ring` and `smem`
// pin parts of the plan, 0 leaving each to it.
void lstm_greedy_decode(TensorView tokens, TensorView frames, Optional probs, TensorView counts,
                        TensorView h_out, TensorView c_out, TensorView dec_proj_out,
                        TensorView workspace, TensorView enc_proj, TensorView lengths,
                        TensorView h_in, TensorView c_in, TensorView dec_proj_in, TensorView emb,
                        TensorView w_lstm, TensorView b_lstm, TensorView w_proj, TensorView b_proj,
                        TensorView w_head, TensorView b_head, int64_t vocab, int64_t max_sym,
                        int64_t blank, int64_t grid, int64_t window, int64_t slots, int64_t ring,
                        int64_t smem) {
    CHECK_INPUT(enc_proj);
    CHECK_DIM(3, enc_proj);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(enc_proj);
    CHECK_DIM(3, h_in);
    const int64_t B = enc_proj.size(0), J = enc_proj.size(2);
    const int64_t L = h_in.size(0), H = h_in.size(2);
    const transducer::LstmGreedyShape s = shape_of(B, H, L, J, vocab);
    if (B == 0)
        return;
    TVM_FFI_ICHECK(transducer::lstmGreedyShapeOk(s))
        << "the fused LSTM decode takes 1.." << transducer::kLstmMaxRows << " rows, 1.."
        << transducer::kLstmMaxLayers << " layers, a hidden and a joiner dim that are multiples of "
        << "16 and a vocabulary of at most " << transducer::kLstmMaxVocab << "; got B=" << B
        << " L=" << L << " H=" << H << " J=" << J << " V=" << vocab;
    TVM_FFI_ICHECK(enc_proj.size(1) <= std::numeric_limits<int>::max())
        << "enc_proj has more frames than an int counts";
    TVM_FFI_ICHECK(enc_proj.stride(0) % 8 == 0 && enc_proj.stride(1) % 8 == 0 &&
                   reinterpret_cast<uintptr_t>(enc_proj.data_ptr()) % 16 == 0)
        << "enc_proj rows must be 16-byte aligned (the kernel reads 16-byte vectors)";
    CHECK_INPUT(lengths);
    CHECK_CONTIGUOUS_INPUT(lengths);
    TVM_FFI_ICHECK(is_dtype(lengths, dl_int64) && lengths.ndim() == 1 && lengths.size(0) == B)
        << "lengths must be int64 of shape (B,)";

    for (const TensorView* t : {&h_in, &c_in, &h_out, &c_out}) {
        check_vectors(*t, "a hidden or cell state");
        TVM_FFI_ICHECK(t->ndim() == 3 && t->size(0) == L && t->size(1) == B && t->size(2) == H)
            << "hidden and cell states must be (L, B, H)";
    }
    for (const TensorView* t : {&dec_proj_in, &dec_proj_out}) {
        check_vectors(*t, "dec_proj");
        TVM_FFI_ICHECK(t->ndim() == 2 && t->size(0) == B && t->size(1) == J)
            << "dec_proj must be (B, J)";
    }
    check_vectors(emb, "emb");
    TVM_FFI_ICHECK(emb.ndim() == 2 && emb.size(1) == H && emb.size(0) >= vocab)
        << "emb must be (>= V, H): the LSTM's input is its hidden size";
    check_packed(w_lstm, "w_lstm", L * s.lstmBlocks() * s.lstmBytes());
    check_packed(w_proj, "w_proj", static_cast<int64_t>(s.projBlocks()) * s.projBytes());
    check_packed(w_head, "w_head", static_cast<int64_t>(s.headBlocks()) * s.headBytes());
    check_packed(b_lstm, "b_lstm", L * s.lstmBlocks() * 128);
    check_packed(b_proj, "b_proj", static_cast<int64_t>(s.projBlocks()) * 64);
    check_packed(b_head, "b_head", static_cast<int64_t>(s.headBlocks()) * 64);
    TVM_FFI_ICHECK(is_dtype(b_lstm, dl_float32) && is_dtype(b_proj, dl_float32) &&
                   is_dtype(b_head, dl_float32))
        << "the packed biases are fp32";
    for (const TensorView* t : {&h_in, &c_in, &h_out, &c_out, &dec_proj_in, &dec_proj_out, &emb,
                                &w_lstm, &w_proj, &w_head}) {
        TVM_FFI_ICHECK(is_dtype(*t, enc_proj.dtype()))
            << "every floating-point operand but the biases must share enc_proj's dtype";
    }

    CHECK_INPUT(tokens);
    CHECK_CONTIGUOUS_INPUT(tokens);
    TVM_FFI_ICHECK(is_dtype(tokens, dl_int32) && tokens.ndim() == 2 && tokens.size(0) == B)
        << "tokens must be int32 of shape (B, cap)";
    const int64_t cap = tokens.size(1);
    CHECK_INPUT(frames);
    CHECK_CONTIGUOUS_INPUT(frames);
    TVM_FFI_ICHECK(is_dtype(frames, dl_int32) && frames.ndim() == 2 && frames.size(0) == B &&
                   frames.size(1) == cap)
        << "frames must be int32 of shape (B, cap)";
    CHECK_INPUT(counts);
    CHECK_CONTIGUOUS_INPUT(counts);
    TVM_FFI_ICHECK(is_dtype(counts, dl_int32) && counts.ndim() == 1 && counts.size(0) == B)
        << "counts must be int32 of shape (B,)";
    if (probs.has_value()) {
        const TensorView pr = probs.value();
        CHECK_INPUT(pr);
        CHECK_CONTIGUOUS_INPUT(pr);
        TVM_FFI_ICHECK(is_dtype(pr, dl_float32) && pr.ndim() == 2 && pr.size(0) == B &&
                       pr.size(1) == cap)
            << "probs must be float32 of shape (B, cap)";
    }
    CHECK_INPUT(workspace);
    TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 256 == 0 &&
                   workspace.numel() * (workspace.dtype().bits / 8) >=
                       static_cast<int64_t>(transducer::lstmGreedyWorkspace(
                                                s, transducer::kLstmMaxGrid, probs.has_value())
                                                .total))
        << "workspace must be 256-byte aligned and hold lstm_greedy_plan's workspace bytes";

    cudaStream_t stream = get_stream(enc_proj.device());
    auto launch = [&](auto zero) {
        using T = decltype(zero);
        transducer::LstmGreedyParams<T> p{};
        p.enc_proj = static_cast<const T*>(enc_proj.data_ptr());
        p.enc_stride_b = enc_proj.stride(0);
        p.enc_stride_t = enc_proj.stride(1);
        p.num_frames = static_cast<int>(enc_proj.size(1));
        p.lengths = static_cast<const int64_t*>(lengths.data_ptr());
        p.h_in = static_cast<const T*>(h_in.data_ptr());
        p.c_in = static_cast<const T*>(c_in.data_ptr());
        p.dec_proj_in = static_cast<const T*>(dec_proj_in.data_ptr());
        p.emb = static_cast<const T*>(emb.data_ptr());
        p.w_head = static_cast<const T*>(w_head.data_ptr());
        p.w_lstm = static_cast<const T*>(w_lstm.data_ptr());
        p.w_proj = static_cast<const T*>(w_proj.data_ptr());
        p.b_head = static_cast<const float*>(b_head.data_ptr());
        p.b_lstm = static_cast<const float*>(b_lstm.data_ptr());
        p.b_proj = static_cast<const float*>(b_proj.data_ptr());
        p.tokens = static_cast<int32_t*>(tokens.data_ptr());
        p.frames = static_cast<int32_t*>(frames.data_ptr());
        p.probs = OptionalDataPtr<float>(probs);
        p.counts = static_cast<int32_t*>(counts.data_ptr());
        p.h_out = static_cast<T*>(h_out.data_ptr());
        p.c_out = static_cast<T*>(c_out.data_ptr());
        p.dec_proj_out = static_cast<T*>(dec_proj_out.data_ptr());
        p.shape = s;
        p.cap = static_cast<int>(cap);
        p.max_sym = static_cast<int>(max_sym);
        p.blank = static_cast<int>(blank);
        const cudaError_t status = transducer::LstmGreedyDecode<T>(
            p, workspace.data_ptr(), tuning_of(grid, window, slots, ring, smem), stream);
        TVM_FFI_ICHECK(status == cudaSuccess)
            << "fused LSTM greedy decode failed: " << cudaGetErrorString(status);
    };
    if (is_dtype(enc_proj, dl_float16)) {
        launch(half{});
    } else {
#if OASR_LSTM_TARGET_SM >= 80
        TVM_FFI_ICHECK(is_dtype(enc_proj, dl_bfloat16))
            << "the fused LSTM decode is half precision only";
        launch(__nv_bfloat16{});
#else
        TVM_FFI_ICHECK(false) << "the fused LSTM decode takes fp16 only on this GPU: its tensor "
                                 "cores have no bf16";
#endif
    }
}

// The plan of a decode of these sizes: {grid, window, slots, stage ring bytes, resident
// M-blocks of the head, of all LSTM layers, shared memory bytes, workspace bytes}, or {}
// where it cannot run.  On `sms` SMs whose blocks get `smem` bytes of dynamic shared
// memory, or with `sms` 0 on the current device, `smem` then a pin like the last four.
tvm::ffi::Array<int64_t> lstm_greedy_plan(int64_t batch, int64_t hidden, int64_t layers,
                                          int64_t joiner, int64_t vocab, bool track, int64_t sms,
                                          int64_t smem, int64_t grid, int64_t window, int64_t slots,
                                          int64_t ring) {
    const transducer::LstmGreedyShape s = shape_of(batch, hidden, layers, joiner, vocab);
    if (!transducer::lstmGreedyShapeOk(s))
        return {};
    int n = static_cast<int>(sms), bytes = static_cast<int>(smem);
    if (n == 0) {
        const cudaError_t status = track ? transducer::lstmGreedyDevice<half, true>(&n, &bytes)
                                         : transducer::lstmGreedyDevice<half, false>(&n, &bytes);
        TVM_FFI_ICHECK(status == cudaSuccess)
            << "fused LSTM decode device query failed: " << cudaGetErrorString(status);
    }
    const transducer::LstmGreedyPlan p =
        transducer::lstmGreedyPlan(s, track, n, bytes, tuning_of(grid, window, slots, ring, smem));
    if (p.grid == 0)
        return {};
    int64_t lstm = 0;
    for (int l = 0; l < s.L; ++l)
        lstm += p.lay.res.lstm[l];
    // For any grid, so that the launch checks it without the plan.
    const int64_t workspace = static_cast<int64_t>(
        transducer::lstmGreedyWorkspace(s, transducer::kLstmMaxGrid, track).total);
    return {p.grid, p.window, p.slots, p.lay.ring, p.lay.res.head, lstm, p.lay.total, workspace};
}
