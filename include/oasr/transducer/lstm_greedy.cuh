// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Fused greedy decode with an LSTM predictor (NeMo's RNN-T, Nemotron ASR): one
// cooperative launch, one CTA an SM, decodes up to 64 utterances in lockstep, every SM
// working on every step.
//
// A decode step reads the whole vocabulary head and, after an emission, every LSTM
// weight: 30 MB on Nemotron, far more than one SM streams quickly.  So each CTA owns a
// share of the outputs, and the weights are the A operand of the `mma` instruction with
// the batch as its B operand: one read of a weight serves eight columns, and a step
// costs the weights rather than the rows.
//
// A round is a sequence of phases with a grid barrier after each:
//
//   layer l   (0 .. L-1, for the rows that emitted last round) a CTA computes the four
//             gates of its hidden units -- four units an M-block of 16 outputs -- so the
//             cell update is local, and publishes their new hidden state;
//   project   its share of the decoder projection for those rows, then of the joiner
//             input relu(round(enc + dec)) of every (row, frame) slot;
//   joint     its share of the vocabulary's logits for every slot; the best (logit,
//             token) of a slot goes into a 64-bit atomicMax tagged with the round, so
//             nothing is reset between rounds.
//
// Then every CTA reads the winners and takes the same decision for every row.
//
// The window.  A row evaluates its next few frames at once.  The first of them that is
// not blank decides: the ones before it were blank under this very predictor state, so
// the row emits there, and what was evaluated past it is dropped.  That is the
// frame-by-frame loop's decision exactly, in fewer rounds -- on read speech 0.6 a frame
// at a window of eight against 1.6 at one.  `slots` bounds rows times window, so rows
// that finish hand their slots to the rest.
//
// Numerical contract.  Every rounding point is the op-by-op loop's: `enc + dec` rounded
// before its ReLU, logits rounded to the activation dtype before the argmax (ties to the
// lowest token, NaN above all), fp32 gates with b_ih then b_hh added, the cell stored
// rounded and the hidden state round(o * tanh(cell)) of the unrounded one, the projection
// rounded after its bias.  A dot product is accumulated in K slices -- four for a gate
// (two over the input, two over the hidden state) and a projection, two for a logit --
// each one chain of `mma` in K order, summed (s0 + s1) + (s2 + s3): one chain would wait
// out the instruction's latency at every link.  The slices are fixed, so nothing a row
// computes depends on its batch, the window, the slots, the stage ring, what is resident
// or the grid: its tokens, frames and carried state are the same bits in any of them.
//
// Memory.  Weights and columns stream from global memory through a ring of two to four
// stages in shared memory, one under the MMAs while the others load.  What the ring leaves
// goes to M-blocks of weights that stay resident for the whole decode, the head's first.
// The balance is a property of the GPU -- how many M-blocks a CTA owns, how much shared
// memory it has -- and lstmGreedyPlan makes it from those facts alone, so one box can check
// every GPU's.  What an architecture changes in the code hangs on OASR_LSTM_TARGET_SM, so
// one box can run that too.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <oasr/common/math.h>
#include <oasr/common/vec_dtypes.h>
#include <oasr/transducer/greedy_decode.cuh>
#include <oasr/transducer/greedy_key.cuh>
#include <type_traits>

//! The SM family this code is for.  Not always the GPU's own: a test builds another
//! family's code for the GPU it has, to run it there.
#ifndef OASR_LSTM_TARGET_SM
#define OASR_LSTM_TARGET_SM OASR_TARGET_SM
#endif

namespace oasr {
namespace transducer {

constexpr int kLstmThreads = 256;
constexpr int kLstmWarps = kLstmThreads / 32;
//! Rows one launch decodes.
constexpr int kLstmMaxRows = 64;
//! Frames a row evaluates in one round, and (row, frame) pairs in all.
constexpr int kLstmMaxWindow = 8;
constexpr int kLstmMaxSlots = 128;
constexpr int kLstmMaxLayers = 4;
constexpr int kLstmMaxGrid = 256;
//! Largest vocabulary: a candidate's token is the low half of its key.
constexpr int kLstmMaxVocab = 65535;

//! One M-block (16 outputs) of weights by one K block (16 inputs), in the order of the
//! MMA's A fragments: 16 bytes a lane.
constexpr int kBlockBytes = 512;
//! Accumulator tiles (16 outputs by 8 columns) a warp holds.
constexpr int kAcc = 16;
//! K slices of a dot product (see the numerical contract).
constexpr int kLstmSlices = 4;  // two over the layer's input, two over its hidden state
constexpr int kProjSlices = 4;
constexpr int kHeadSlices = 2;

__host__ __device__ constexpr int ceilDiv(int a, int b) { return (a + b - 1) / b; }

//! The decode's sizes, and those of its packed weights: an M-block is (K steps, slices)
//! blocks of kBlockBytes.
struct LstmGreedyShape {
    int B, H, L, J, V;
    __host__ __device__ constexpr int headBlocks() const { return ceilDiv(V, 16); }
    //! Four units' four gates each.
    __host__ __device__ constexpr int lstmBlocks() const { return H / 4; }
    __host__ __device__ constexpr int projBlocks() const { return J / 16; }
    __host__ __device__ constexpr int headSteps() const { return ceilDiv(J / 16, kHeadSlices); }
    __host__ __device__ constexpr int lstmSteps() const { return ceilDiv(H / 16, kLstmSlices / 2); }
    __host__ __device__ constexpr int projSteps() const { return ceilDiv(H / 16, kProjSlices); }
    __host__ __device__ constexpr int headBytes() const {
        return headSteps() * kHeadSlices * kBlockBytes;
    }
    __host__ __device__ constexpr int lstmBytes() const {
        return lstmSteps() * kLstmSlices * kBlockBytes;
    }
    __host__ __device__ constexpr int projBytes() const {
        return projSteps() * kProjSlices * kBlockBytes;
    }
};

//! M-blocks of weights a CTA keeps resident.
struct LstmGreedyResidents {
    int head;
    int lstm[kLstmMaxLayers];
};

//! Byte offsets into a CTA's dynamic shared memory.
struct LstmGreedyLayout {
    int ring;                 // bytes of the stage ring, at offset 0
    int encw;                 // (pb, slots, 16) T: its share of the round's frames
    int decs;                 // (pb, B, 16) T: the decoder projections it owns
    int cells;                // (L, lb, B, 4) T: the cells it owns
    int bhead, blstm, bproj;  // fp32 biases: (hb, 16), (L, lb, 16, 2), (pb, 16)
    int lse;                  // (hb, slots, 2) fp32, tracking only
    int whead, wlstm;         // resident M-blocks of weights
    LstmGreedyResidents res;  // how many
    int hb, lb, pb;           // M-blocks a CTA owns at most: head, LSTM layer, projection
    int total;
};

//! Bytes past the stage ring a warp may read (see WarpShare): three column tiles of a
//! stage of 16 K blocks.
constexpr int kOverread = 3 * 16 * 256;

constexpr LstmGreedyLayout lstmGreedyLayout(const LstmGreedyShape& s, int G, int slots, bool track,
                                            int ring, const LstmGreedyResidents& res) {
    LstmGreedyLayout y{};
    y.hb = ceilDiv(s.headBlocks(), G);
    y.lb = ceilDiv(s.lstmBlocks(), G);
    y.pb = ceilDiv(s.projBlocks(), G);
    y.ring = ring;
    y.encw = ring;
    y.decs = y.encw + y.pb * slots * 32;
    y.cells = y.decs + y.pb * s.B * 32;
    y.bhead = y.cells + (s.L * y.lb * s.B * 8 + 15) / 16 * 16;
    y.blstm = y.bhead + y.hb * 64;
    y.bproj = y.blstm + s.L * y.lb * 128;
    y.lse = y.bproj + y.pb * 64;
    y.whead = y.lse + (track ? y.hb * slots * 8 : 0);
    y.res = res;
    y.wlstm = y.whead + res.head * s.headBytes();
    y.total = y.wlstm;
    for (int l = 0; l < s.L; ++l) y.total += res.lstm[l] * s.lstmBytes();
    if (y.total < ring + kOverread) y.total = ring + kOverread;
    return y;
}

//! The smallest stage ring: two stages of 8 K blocks of one streamed M-block and every
//! column tile.  A shorter one leaves a pass without a block to compute.
constexpr int lstmGreedyMinRing(int slots) {
    return 2 * 8 * (kBlockBytes + 256 * ceilDiv(slots, 8));
}

//! How a launch runs on one GPU.  `grid` is 0 where the decode does not fit.
struct LstmGreedyPlan {
    int grid, window;
    int slots;  // a multiple of 8, at least the rows
    LstmGreedyLayout lay;
};

//! Pinned choices, for tests and for timing the plan's own; 0 leaves one to the plan.
struct LstmGreedyTuning {
    int grid, window, slots, ring;
    int smem;  // shared memory to plan within, when less than the GPU's: a smaller GPU's plan
};

//! Shared memory a GPU with some to spare gives the ring: three stages of two LSTM
//! blocks and 64 columns.  Past it a resident block of the head buys more.
constexpr int kLstmRingBytes = 72 * 1024;
//! With less than this a 64-slot pass streams its columns for one or two M-blocks at a
//! time, and half the slots decode a small batch faster (sm_75's 64 KB).
constexpr int kLstmTightRing = 56 * 1024;

/*! \brief The plan of a launch on `sms` SMs whose blocks get `smem` bytes of dynamic
 *         shared memory.
 *
 * A pure function of the sizes, so any box can check any GPU's plan.  Timed on an H100,
 * whole and cut down to other GPUs' SM counts and shared memory: a window of 8 and 64
 * slots are the fastest, or within noise of it, at every batch size; the ring is worth
 * more than anything resident until kLstmRingBytes.
 */
constexpr LstmGreedyPlan lstmGreedyPlan(const LstmGreedyShape& s, bool track, int sms, int smem,
                                        const LstmGreedyTuning& pin = {}) {
    LstmGreedyPlan p{};
    if (pin.smem > 0 && pin.smem < smem) smem = pin.smem;
    // A CTA with no M-block of any phase would only wait at the barriers.
    int g = s.headBlocks() > s.lstmBlocks() ? s.headBlocks() : s.lstmBlocks();
    g = g < sms ? g : sms;
    g = g < kLstmMaxGrid ? g : kLstmMaxGrid;
    if (pin.grid > 0 && pin.grid < g) g = pin.grid;
    const int window = pin.window > 0 && pin.window < kLstmMaxWindow ? pin.window : kLstmMaxWindow;
    // The ring's room with nothing resident.
    auto room = [&](int slots) {
        return (smem - lstmGreedyLayout(s, g, slots, track, 0, {}).total) / 1024 * 1024;
    };
    int slots = pin.slots > 0 ? pin.slots : (window * s.B < 64 ? window * s.B : 64);
    if (pin.slots == 0 && room(slots) < kLstmTightRing && slots > 32) slots = 32;
    slots = slots > s.B ? slots : s.B;
    // Whole tiles: a pass writes all eight columns of its last one.
    slots = ceilDiv(slots < kLstmMaxSlots ? slots : kLstmMaxSlots, 8) * 8;

    int ring = pin.ring > 0 ? pin.ring / 1024 * 1024 : room(slots);
    if (pin.ring == 0 && ring > kLstmRingBytes) ring = kLstmRingBytes;
    if (g < 1 || ring < lstmGreedyMinRing(slots)) return p;
    // Whole M-blocks beside it, the head's first: every round reads them.
    LstmGreedyResidents res{};
    auto fits = [&](int r) { return lstmGreedyLayout(s, g, slots, track, r, res).total <= smem; };
    if (!fits(ring)) return p;
    const LstmGreedyLayout own = lstmGreedyLayout(s, g, slots, track, ring, res);
    while (res.head < own.hb) {
        ++res.head;
        if (!fits(ring)) {
            --res.head;
            break;
        }
    }
    for (int l = 0; l < s.L; ++l) {
        while (res.lstm[l] < own.lb) {
            ++res.lstm[l];
            if (!fits(ring)) {
                --res.lstm[l];
                break;
            }
        }
    }
    // And what is left of the last one back to the ring.
    while (pin.ring == 0 && fits(ring + 1024)) ring += 1024;
    p.grid = g;
    p.window = window;
    p.slots = slots;
    p.lay = lstmGreedyLayout(s, g, slots, track, ring, res);
    return p;
}

template <typename T>
struct LstmGreedyParams {
    // ---- per-row inputs ----
    const T* enc_proj;  // (B, frames, J), last dim contiguous: encoder in joiner space
    int64_t enc_stride_b;
    int64_t enc_stride_t;
    int num_frames;
    const int64_t* lengths;  // (B,) valid frames, clamped to [0, num_frames]
    const T* h_in;           // (L, B, H) hidden state the decode starts from
    const T* c_in;           // (L, B, H) cell state
    const T* dec_proj_in;    // (B, J) decoder projection of h_in[L - 1]
    // ---- weights, packed (LstmGreedyShape), biases fp32 in M-block order ----
    const T* emb;         // (>= V, H) label embedding, as the model holds it
    const T* w_head;      // (V / 16, steps, slices, 256)
    const T* w_lstm;      // (L, H / 4, steps, slices, 256): input slices, then hidden
    const T* w_proj;      // (J / 16, steps, slices, 256)
    const float* b_head;  // (V / 16, 16)
    const float* b_lstm;  // (L, H / 4, 16, 2): b_ih, b_hh
    const float* b_proj;  // (J / 16, 16)
    // ---- outputs ----
    int32_t* tokens;  // (B, cap)
    int32_t* frames;  // (B, cap)
    float* probs;     // (B, cap) posterior of each emission, or nullptr
    int32_t* counts;  // (B,) emissions per row (may exceed cap)
    T* h_out;         // (L, B, H)
    T* c_out;         // (L, B, H)
    T* dec_proj_out;  // (B, J)
    // ---- workspace (lstmGreedyWorkspace), carved by the launcher ----
    T* hx;                     // (L, 2, B, H) hidden state, by the parity of the row's emissions
    T* xj;                     // (slots, J) joiner inputs
    float2* lse;               // (G, slots) each CTA's (max, sum) of exp(logits), tracking only
    unsigned long long* best;  // (slots,) round-tagged argmax keys; zeroed
    unsigned* bar;             // grid barrier arrivals; zeroed
    // ---- sizes ----
    LstmGreedyShape shape;
    int cap, max_sym, blank;
    int window, slots;
    LstmGreedyLayout lay;
};

namespace lg {

//! [lo, hi) of `n` M-blocks for CTA `i` of `g`.
__device__ __forceinline__ void share(int n, int i, int g, int* lo, int* hi) {
    *lo = static_cast<int>(static_cast<int64_t>(n) * i / g);
    *hi = static_cast<int>(static_cast<int64_t>(n) * (i + 1) / g);
}

// Grid-wide barrier on a monotonic counter, in two halves: every CTA adds one with
// release semantics, then waits, with acquire, for all of this barrier's arrivals.
__device__ __forceinline__ void gridArrive(unsigned* bar, unsigned& target) {
    __syncthreads();
    target += gridDim.x;
    if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(bar) : "memory");
    }
}
__device__ __forceinline__ void gridWait(const unsigned* bar, unsigned target) {
    if (threadIdx.x == 0) {
        unsigned v;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
        } while (static_cast<int>(v - target) < 0);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Global to shared memory: asynchronous from Ampere on.
// ---------------------------------------------------------------------------

//! 16 bytes, `kOff` bytes past both addresses.
template <int kOff = 0>
__device__ __forceinline__ void load16(void* smem_dst, const void* gmem_src) {
#if OASR_LSTM_TARGET_SM >= 80
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0 + %2], [%1 + %3], 16;\n" ::"r"(dst), "l"(gmem_src),
                 "n"(kOff), "n"(kOff)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(static_cast<unsigned char*>(smem_dst) + kOff) =
        __ldcg(reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(gmem_src) + kOff));
#endif
}

//! 8 bytes.
__device__ __forceinline__ void load8(void* smem_dst, const void* gmem_src) {
#if OASR_LSTM_TARGET_SM >= 80
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint2*>(smem_dst) = __ldcg(reinterpret_cast<const uint2*>(gmem_src));
#endif
}

__device__ __forceinline__ void commit() {
#if OASR_LSTM_TARGET_SM >= 80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void waitGroup() {
#if OASR_LSTM_TARGET_SM >= 80
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void waitAll() {
#if OASR_LSTM_TARGET_SM >= 80
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

//! Waits until at most `pending` (0..3) of the latest groups are in flight.
__device__ __forceinline__ void waitStages(int pending) {
    if (pending >= 3) waitGroup<3>();
    else if (pending == 2) waitGroup<2>();
    else if (pending == 1) waitGroup<1>();
    else waitGroup<0>();
}

//! This thread's share of one stage of `nstr` streamed M-blocks: 16 bytes of each
//! 4 KB of the stage's K blocks.
__device__ __forceinline__ void stageWeights(unsigned char* dst, const unsigned char* src, int nstr,
                                             int bytes, int stage_bytes, bool w0, bool w1) {
    constexpr int kSecond = kLstmThreads * 16;
#if OASR_LSTM_TARGET_SM >= 80
#pragma unroll 1
    for (int b = 0; b < nstr; ++b) {
        if (w0) load16(dst, src);
        if (w1) load16<kSecond>(dst, src);
        src += bytes;
        dst += stage_bytes;
    }
#else
    // No asynchronous copy: keep eight loads in flight in registers instead.
#pragma unroll 1
    for (int b = 0; b < nstr; b += 4) {
        uint4 v[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned char* s = src + static_cast<int64_t>(b + i) * bytes;
            if (b + i < nstr && w0) v[i][0] = __ldcg(reinterpret_cast<const uint4*>(s));
            if (b + i < nstr && w1) v[i][1] = __ldcg(reinterpret_cast<const uint4*>(s + kSecond));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned char* d = dst + (b + i) * stage_bytes;
            if (b + i < nstr && w0) *reinterpret_cast<uint4*>(d) = v[i][0];
            if (b + i < nstr && w1) *reinterpret_cast<uint4*>(d + kSecond) = v[i][1];
        }
    }
#endif
}

//! This thread's share of one stage of columns col0, col0 + cstep, ...: 16 bytes of
//! each, `off` bytes into the column.
template <typename T>
__device__ __forceinline__ void stageColumns(unsigned char* dst, const T* const* xtab, int col0,
                                             int n, int cstep, int off) {
    constexpr int kNext = kLstmWarps * 512;
#if OASR_LSTM_TARGET_SM >= 80
#pragma unroll 1
    for (int c = col0; c < n; c += cstep) {
        load16(dst, reinterpret_cast<const unsigned char*>(xtab[c]) + off);
        dst += kNext;
    }
#else
#pragma unroll 1
    for (int c = col0; c < n; c += 8 * cstep) {
        uint4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (c + i * cstep < n) {
                v[i] = __ldcg(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const unsigned char*>(xtab[c + i * cstep]) + off));
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (c + i * cstep < n) *reinterpret_cast<uint4*>(dst + i * kNext) = v[i];
        }
        dst += 8 * kNext;
    }
#endif
}

// ---------------------------------------------------------------------------
// Tensor cores
// ---------------------------------------------------------------------------

// c += A(16 x 16) . B(16 x 8), this lane's fragments.
template <typename T>
__device__ __forceinline__ void mmaBlock(float (&c)[4], const uint4& a, const uint2& b) {
#if OASR_LSTM_TARGET_SM >= 80
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
            "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
            "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
#else
    // Turing's tensor cores take 8 of K at a time, and no bf16.
    static_assert(!std::is_same_v<T, __nv_bfloat16>, "no bf16 tensor cores on this GPU");
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(a.z), "r"(a.w), "r"(b.y));
#endif
}

//! The accumulator of (block, tile, slice).  Compile-time: an accumulator array
//! indexed at run time lives in local memory.
template <int KS, int MPW, int NPW>
constexpr int accAt(int m, int n, int s) {
    return (m * (MPW == 2 ? kAcc / KS / 2 : NPW) + n) * KS + s;
}

// One K step's fragments: KS slices of MPW M-blocks of weights and of NPW column
// tiles.
template <int KS, int MPW, int NPW, int UK>
struct Frags {
    static constexpr int kUS = UK / KS;
    uint4 a[MPW][KS];
    uint2 b[KS][NPW];
    // An M-block is (step, slice) blocks of 512 bytes.  A column's K blocks lie
    // contiguously, each group of four permuted by the column (see gemmPass), so K
    // block k of this lane's column is at pb[k & 3] + (k & ~3) * 32.
    __device__ __forceinline__ void load(const unsigned char* const (&pa)[2],
                                         const unsigned char* const (&pb)[4], int j) {
#pragma unroll
        for (int s = 0; s < KS; ++s) {
            const int k = s * kUS + j;
#pragma unroll
            for (int m = 0; m < MPW; ++m) {
                a[m][s] = *reinterpret_cast<const uint4*>(pa[m] + (j * KS + s) * kBlockBytes);
            }
#pragma unroll
            for (int n = 0; n < NPW; ++n) {
                b[s][n] = *reinterpret_cast<const uint2*>(pb[k & 3] + (k & ~3) * 32 + n * UK * 256);
            }
        }
    }
    template <typename T>
    __device__ __forceinline__ void mma(float (&acc)[kAcc][4]) const {
#pragma unroll
        for (int s = 0; s < KS; ++s) {
#pragma unroll
            for (int n = 0; n < NPW; ++n) {
#pragma unroll
                for (int m = 0; m < MPW; ++m) {
                    mmaBlock<T>(acc[accAt<KS, MPW, NPW>(m, n, s)], a[m][s], b[s][n]);
                }
            }
        }
    }
};

// The first `ns` K steps of a stage: all of them but in a short last one.  With few
// MMA chains the next step's fragments load under this step's MMAs.
template <typename T, int KS, int MPW, int NPW, int UK>
__device__ __forceinline__ void mmaSteps(float (&acc)[kAcc][4],
                                         const unsigned char* const (&a)[2],
                                         const unsigned char* const (&b)[4], int ns) {
    using F = Frags<KS, MPW, NPW, UK>;
    constexpr int kUS = F::kUS;
    if (ns == kUS) {
        if constexpr (KS * MPW * NPW <= 4) {
            F cur;
            cur.load(a, b, 0);
#pragma unroll
            for (int j = 0; j < kUS; ++j) {
                F next;
                if (j + 1 < kUS) next.load(a, b, j + 1);
                cur.template mma<T>(acc);
                if (j + 1 < kUS) cur = next;
            }
        } else {
#pragma unroll
            for (int j = 0; j < kUS; ++j) {
                F f;
                f.load(a, b, j);
                f.template mma<T>(acc);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < kUS; ++j) {
            if (j >= ns) break;
            F f;
            f.load(a, b, j);
            f.template mma<T>(acc);
        }
    }
}

template <typename T, int UK>
__device__ __forceinline__ void mmaStage(float (&acc)[kAcc][4], const unsigned char* const (&a)[2],
                                         const unsigned char* const (&b)[4], int ns, int ks,
                                         int mpw, int npw) {
    if (ks == 4) {
        if (mpw == 1) {
            if (npw == 1) mmaSteps<T, 4, 1, 1, UK>(acc, a, b, ns);
            else if (npw == 2) mmaSteps<T, 4, 1, 2, UK>(acc, a, b, ns);
            else mmaSteps<T, 4, 1, 4, UK>(acc, a, b, ns);
        } else {
            if (npw == 1) mmaSteps<T, 4, 2, 1, UK>(acc, a, b, ns);
            else mmaSteps<T, 4, 2, 2, UK>(acc, a, b, ns);
        }
    } else if (mpw == 1) {
        if (npw == 1) mmaSteps<T, 2, 1, 1, UK>(acc, a, b, ns);
        else if (npw == 2) mmaSteps<T, 2, 1, 2, UK>(acc, a, b, ns);
        else if (npw == 4) mmaSteps<T, 2, 1, 4, UK>(acc, a, b, ns);
        else mmaSteps<T, 2, 1, 8, UK>(acc, a, b, ns);
    } else {
        if (npw == 1) mmaSteps<T, 2, 2, 1, UK>(acc, a, b, ns);
        else if (npw == 2) mmaSteps<T, 2, 2, 2, UK>(acc, a, b, ns);
        else mmaSteps<T, 2, 2, 4, UK>(acc, a, b, ns);
    }
}

// ---------------------------------------------------------------------------
// How a pass is cut among the warps
// ---------------------------------------------------------------------------

//! `mpw` M-blocks by `npw` column tiles a warp, `wn` warps to a group of blocks.
struct WarpCut {
    int mpw, npw, wn;
};

//! SM cycles one m16n8k16 MMA occupies the tensor cores: A100's full rate, Hopper's
//! for `mma.sync` (measured), and half of A100's on the rest (assumed on sm_100).
constexpr float kMmaCycles =
    OASR_LSTM_TARGET_SM == 80 ? 2.0f : (OASR_LSTM_TARGET_SM == 90 ? 1.6f : 4.0f);

// The cut that takes the fewest cycles a K step: shared-memory reads at 128 bytes a
// cycle (a warp's A fragments are 512 bytes a block, its B fragments 256 a tile), a
// warp's own MMAs (one per ~8.6 cycles, a chained one ~50 after the last) and
// the tensor cores.  mpw == 0 when `ks` slices of nm x nt do not fit eight warps.
constexpr WarpCut cutPass(int ks, int nm, int nt) {
    WarpCut best{0, 0, 0};
    float bt = 1e30f;
    for (int mpw = 1; mpw <= 2; ++mpw) {
        for (int npw = 1; npw <= 8; npw *= 2) {
            const int chains = mpw * npw * ks;
            const int wn = ceilDiv(nt, npw), act = ceilDiv(nm, mpw) * wn;
            if (chains > kAcc || act > kLstmWarps) continue;
            const float read = static_cast<float>(act * (4 * mpw + 2 * npw) * ks);
            const float own = chains * 8.6f > 50.0f ? chains * 8.6f : 50.0f;
            const float cores = act * chains * kMmaCycles;
            float t = read > own ? read : own;
            t = cores > t ? cores : t;
            if (t < bt) {
                bt = t;
                best = {mpw, npw, wn};
            }
        }
    }
    return best;
}

//! cutPass for every pass, and the most blocks a pass can take, by [two or four
//! slices][blocks][tiles].
struct CutTable {
    static constexpr int kTiles = kLstmMaxSlots / 8 + 1;
    uint8_t cut[2][kLstmWarps + 1][kTiles];  // mpw - 1 | log2(npw) << 1 | (wn - 1) << 4
    uint8_t per[2][kTiles];
};

constexpr CutTable cutTable() {
    CutTable t{};
    for (int e = 0; e < 2; ++e) {
        for (int nt = 1; nt < CutTable::kTiles; ++nt) {
            for (int nm = 1; nm <= kLstmWarps; ++nm) {
                const WarpCut c = cutPass(2 << e, nm, nt);
                if (c.mpw == 0) continue;
                const int lg = c.npw == 8 ? 3 : c.npw >> 1;
                t.cut[e][nm][nt] =
                    static_cast<uint8_t>((c.mpw - 1) | (lg << 1) | ((c.wn - 1) << 4));
                t.per[e][nt] = static_cast<uint8_t>(nm);
            }
        }
        t.per[e][0] = kLstmWarps;
    }
    return t;
}

static __constant__ const CutTable kCuts = cutTable();

//! What a warp computes of a pass: `mine` column tiles from n0 (none when idle) of
//! block m, and of block m + 1 when `two`.
struct WarpShare {
    int mpw, npw, m, n0, mine;
    bool two;
};

__device__ __forceinline__ WarpShare warpShare(int four, int nm, int nt, int warp) {
    const int cut = kCuts.cut[four][nm][nt];
    WarpShare w;
    w.mpw = (cut & 1) + 1;
    w.npw = 1 << ((cut >> 1) & 3);
    const int wn = (cut >> 4) + 1;
    // warp / wn for warp < 8: multiply by ceil(64 / wn), a byte each.
    const int g = (warp * static_cast<int>((0x080a0b0d10162040ull >> (8 * (wn - 1))) & 0xff)) >> 6;
    w.m = g * w.mpw;
    w.n0 = (warp - g * wn) * w.npw;
    const int left = w.m < nm ? nt - w.n0 : 0;
    w.mine = left < 0 ? 0 : (left > w.npw ? w.npw : left);
    // Its last tiles may be missing: the narrowest variant that covers the rest.  It reads
    // up to three absent tiles (kOverread), whose accumulators are dropped.
    w.npw = w.mine > 4 ? 8 : (w.mine > 2 ? 4 : (w.mine > 1 ? 2 : 1));
    w.two = w.mpw == 2;
    return w;
}

// ---------------------------------------------------------------------------
// A pass: 16 * nm outputs by n columns
// ---------------------------------------------------------------------------

//! What a phase computes on this CTA, worked out once at the start.
struct __align__(16) Phase {
    const unsigned char* gw;  // its weights in global memory, from its first M-block
    int rw;                   // the resident ones, an offset into shared memory
    int own, res;             // M-blocks, the first `res` of them resident
    int bytes;                // bytes of an M-block
    int steps, seg;           // K steps, and K blocks of a column segment
    int lks, slseg;           // log2 of the K slices, how many are the first segment's
    int lo, pad;              // the first M-block
};

template <typename T>
struct GemmPass {
    int lks, slseg, steps, seg, bytes;  // as the phase's
    int n, nt;                          // columns, and tiles of eight
    int nm, nres;                       // M-blocks, the first nres of them resident
    const unsigned char* gw;            // the pass's weights in global memory
    const unsigned char* rw;            // the resident ones
    const T* const* xp;                 // the columns' first segment
    const T* const* xq;                 // and second
};

template <typename T>
__device__ __forceinline__ void gemmPass(float (&acc)[kAcc][4], const GemmPass<T>& g,
                                         const WarpShare& w, unsigned char* smem, int ring) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // A stage is 2^lq K blocks: the streamed M-blocks', then every column's 2^lq x 32
    // bytes, one column after the other.
    const int nstr = g.nm - g.nres;
    const int kbytes = nstr * kBlockBytes + g.nt * 256;
    const int lq = 32 * kbytes <= ring ? 4 : 3;
    const int uk = 1 << lq, lus = lq - g.lks, us = 1 << lus, stage = kbytes << lq;
    const int nring = 2 + (3 * stage <= ring) + (4 * stage <= ring);
    const int nst = (g.steps + us - 1) >> lus, wst = nstr << (lq + 9);

    const unsigned char* wsrc = g.gw + static_cast<int64_t>(g.nres) * g.bytes + tid * 16;
    // Columns: a warp instruction fills whole 128-byte lines of one column (scattered
    // over shared memory the same bytes land at half the rate), its groups of four K
    // blocks permuted by the column, so the eight columns of a tile read a K block
    // from distinct banks.
    const int kc = lane & (2 * uk - 1), k = kc >> 1;
    const int sl = k >> lus, jj = k & (us - 1);
    const bool second = sl >= g.slseg;
    const int kbase = (second ? sl - g.slseg : sl) * g.steps;
    const T* const* const xtab = second ? g.xq : g.xp;
    const int col0 = (warp << (4 - lq)) + (lane >> (lq + 1));
    const int cstep = kLstmWarps << (4 - lq);
    const int xdst = wst + (col0 << (lq + 5)) + ((kc ^ ((col0 & 3) << 1)) << 4);
    // This lane's B fragments, by K block mod 4, and its A fragments, resident or staged.
    const int xlane = wst + (w.n0 << (lq + 8)) + ((lane >> 2) << (lq + 5)) + (lane & 3) * 8;
    int bo[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) bo[i] = xlane + ((i ^ ((lane >> 2) & 3)) << 5);
    const int m0 = w.m, m1 = w.m + 1 < g.nm ? w.m + 1 : w.m;
    const int ao0 = (m0 < g.nres ? m0 * g.bytes : (m0 - g.nres) << (lq + 9)) + lane * 16;
    const int ao1 = (m1 < g.nres ? m1 * g.bytes : (m1 - g.nres) << (lq + 9)) + lane * 16;

    unsigned char* dw = smem;  // the slot loaded next
    unsigned char* dr = smem;  // the slot read next
    unsigned char* const dend = smem + nring * stage;
    int ld = 0;
    // Stage `st` is read while the nring - 1 after it load; the slot of stage st - 1 is
    // free once every warp has met at stage st.
#pragma unroll 1
    for (int st = -1; st < nst; ++st) {
        if (st >= 0) {
            waitStages(st == 0 ? nring - 1 : nring - 2);
            __syncthreads();
        }
        const int upto = st < 0 ? nring : (st == 0 ? 0 : 1);
#pragma unroll 1
        for (int i = 0; i < upto; ++i, ++ld) {
            if (ld < nst) {
                const int s0 = ld << lus, left = g.steps - s0;
                const int ns = left < us ? left : us;
                const int wc = ns << (g.lks + 5);  // threads the stage's weights keep busy
                stageWeights(dw + tid * 16, wsrc, nstr, g.bytes, kBlockBytes << lq, tid < wc,
                             tid + kLstmThreads < wc);
                wsrc += kBlockBytes << lq;
                // Past the end of a short last stage: a K block of it, unread.
                int kb = kbase + s0 + (jj < ns ? jj : ns - 1);
                kb = kb < g.seg ? kb : g.seg - 1;
                stageColumns(dw + xdst, xtab, col0, g.n, cstep, kb * 32 + (kc & 1) * 16);
                dw += stage;
                if (dw == dend) dw = smem;
            }
            commit();
        }
        if (st >= 0) {
            if (w.mine > 0) {
                const unsigned char* const rs = g.rw + (st << (lq + 9));
                const unsigned char* const a[2] = {(m0 < g.nres ? rs : dr) + ao0,
                                                   (m1 < g.nres ? rs : dr) + ao1};
                const unsigned char* const b[4] = {dr + bo[0], dr + bo[1], dr + bo[2], dr + bo[3]};
                const int left = g.steps - (st << lus), ns = left < us ? left : us;
                if (lq == 4) mmaStage<T, 16>(acc, a, b, ns, 1 << g.lks, w.mpw, w.npw);
                else mmaStage<T, 8>(acc, a, b, ns, 1 << g.lks, w.mpw, w.npw);
            }
            dr += stage;
            if (dr == dend) dr = smem;
        }
    }
}

// ---------------------------------------------------------------------------
// The joint's reductions
// ---------------------------------------------------------------------------

// One level of a max tree over lanes that differ in `mask`: of 2 N tiles' keys, a lane
// keeps the half its bit selects, reduced with its partner's.
template <int N>
__device__ __forceinline__ void halveMax(uint32_t (&k)[8][2], bool hi, int mask) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t keep = hi ? k[i + N][e] : k[i][e], give = hi ? k[i][e] : k[i + N][e];
            const uint32_t got = __shfl_xor_sync(0xffffffffu, give, mask);
            k[i][e] = got > keep ? got : keep;
        }
    }
}

// (max, sum of exp(x - max)) of two sets: commutative to the bit, unlike
// detail::lseCombine, so a tree gives the same bits whichever lane folds it.
__device__ __forceinline__ float2 lseAdd(float2 a, float2 b) {
    const bool less = a.x < b.x;
    const float2 hi = less ? b : a, lo = less ? a : b;
    return make_float2(hi.x, lo.x == -INFINITY ? hi.y : hi.y + lo.y * __expf(lo.x - hi.x));
}

template <int N>
__device__ __forceinline__ void halveLse(float2 (&k)[8][2], bool hi, int mask) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float2 keep = hi ? k[i + N][e] : k[i][e], give = hi ? k[i][e] : k[i + N][e];
            float2 got;
            got.x = __shfl_xor_sync(0xffffffffu, give.x, mask);
            got.y = __shfl_xor_sync(0xffffffffu, give.y, mask);
            k[i][e] = lseAdd(keep, got);
        }
    }
}

//! A round's slots: `win` frames of each of `nlive` rows.
struct Round {
    int nlive, nemit, win, nslot;
    float inv_win;
    //! Which live row a slot belongs to: slot / win.
    __device__ __forceinline__ int row(int slot) const {
        return static_cast<int>((slot + 0.5f) * inv_win);
    }
};

//! A CTA's shared memory: the rows' bookkeeping, the same in every CTA, and what it owns.
template <typename T>
struct Cta {
    int *len, *t, *sym, *cnt;  // per row: frames, position, symbols emitted there, emissions
    int* tok;                  // ... and its last token
    int *live, *erow;          // the live rows, and those whose predictor steps
    uint32_t* key;             // per slot: this CTA's best candidate, then the grid's
    T *encw, *decs, *cells;    // see LstmGreedyLayout
    float *bhead, *blstm, *bproj;
    float2* lse;
};

// An LSTM pass's outputs into cells and hidden states.  Lane l holds units (l >> 2) & 3 of
// a block: gates i and f in the lower half of a warp, g and o in the upper.
template <typename T>
__device__ __forceinline__ void updateCells(const float (&acc)[kAcc][4], const GemmPass<T>& g,
                                            const WarpShare& w, int layer, int ma, int lo,
                                            const LstmGreedyParams<T>& p, const Cta<T>& s) {
    const int lane = threadIdx.x & 31, q = lane >> 2, unit = q & 3;
    const bool low = lane < 16;
    const int B = p.shape.B;
#pragma unroll
    for (int i = 0; i < kAcc / kLstmSlices; ++i) {
        // acc[4 i ..]: with two blocks a warp, block i / 2 and its tile i % 2.
        const int bi = w.two ? i >> 1 : 0, ti = w.two ? i & 1 : i;
        if (ti >= w.mine || w.m + bi >= g.nm) continue;
        const int own = ma + w.m + bi, blk = layer * p.lay.lb + own;
        const float* const b = s.blstm + ((blk * 16 + q) << 1);
        float d[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = (acc[i * 4][k] + acc[i * 4 + 1][k]) + (acc[i * 4 + 2][k] + acc[i * 4 + 3][k]);
            d[k] += b[k < 2 ? 0 : 16];
            d[k] += b[k < 2 ? 1 : 17];
        }
        // Swap halves, so each lane has all four gates of one (unit, row).
        const float o0 = __shfl_xor_sync(0xffffffffu, low ? d[1] : d[0], 16);
        const float o1 = __shfl_xor_sync(0xffffffffu, low ? d[3] : d[2], 16);
        const float gi = low ? d[0] : o0, gf = low ? d[2] : o1;
        const float gg = low ? o0 : d[1], go = low ? o1 : d[3];
        const int col = (w.n0 + ti) * 8 + 2 * (lane & 3) + (lane >> 4);
        if (col < g.n) {
            const int r = s.erow[col];
            T* const cell = s.cells + (blk * B + r) * 4 + unit;
            const float c = fastSigmoid(gf) * toFloat<T>(*cell) + fastSigmoid(gi) * tanhf(gg);
            *cell = fromFloat<T>(c);
            // A row's new hidden state goes where its emission count's parity points.
            const int64_t row = (static_cast<int64_t>(layer) * 2 + (s.cnt[r] & 1)) * B + r;
            T* const h = p.hx + row * p.shape.H;
            __stcg(h + (lo + own) * 4 + unit, fromFloat<T>(fastSigmoid(go) * tanhf(c)));
        }
    }
}

// The decoder projection of the rows that emitted, one M-block of it.
template <typename T>
__device__ __forceinline__ void projectRows(const float (&acc)[kAcc][4], const GemmPass<T>& g,
                                            const WarpShare& w, int ma,
                                            const LstmGreedyParams<T>& p, const Cta<T>& s) {
    const int lane = threadIdx.x & 31, q = lane >> 2;
    const float b[2] = {s.bproj[ma * 16 + q], s.bproj[ma * 16 + q + 8]};
#pragma unroll
    for (int i = 0; i < kAcc / kProjSlices; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = (w.n0 + i) * 8 + 2 * (lane & 3) + (k & 1);
            if (i < w.mine && col < g.n) {
                s.decs[(ma * p.shape.B + s.erow[col]) * 16 + q + (k & 2) * 4] = fromFloat<T>(
                    (acc[i * 4][k] + acc[i * 4 + 1][k]) + (acc[i * 4 + 2][k] + acc[i * 4 + 3][k]) +
                    b[k >> 1]);
            }
        }
    }
}

// One M-block of the joiner's input for every slot: relu(round(enc + dec)).
template <typename T>
__device__ __forceinline__ void joinSlots(const Round& rd, int ma, int lo,
                                          const LstmGreedyParams<T>& p, const Cta<T>& s) {
#pragma unroll 1
    for (int c = threadIdx.x; c < rd.nslot * 4; c += kLstmThreads) {
        const int slot = c >> 2, at = (c & 3) * 4, pos = rd.row(slot), r = s.live[pos];
        if (s.t[r] + slot - pos * rd.win >= s.len[r]) continue;
        const T* const e = s.encw + (ma * p.slots + slot) * 16 + at;
        const T* const d = s.decs + (ma * p.shape.B + r) * 16 + at;
        T x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = fromFloat<T>(
                relu<float>(detail::roundTo<T>(toFloat<T>(e[i]) + toFloat<T>(d[i]))));
        }
        __stcg(reinterpret_cast<uint2*>(p.xj + slot * p.shape.J + (lo + ma) * 16 + at),
               *reinterpret_cast<uint2*>(x));
    }
}

// A joint pass's best token of every slot, into `s.key`.  Each lane has its two columns'
// keys of a tile over the outputs it holds; the tiles (absent ones 0) are reduced over
// the eight lanes that share a column by exchanging halves: lane l ends with tile l >> 2.
template <typename T, bool kTrack>
__device__ __forceinline__ void bestTokens(const float (&acc)[kAcc][4], const GemmPass<T>& g,
                                           const WarpShare& w, int ma, int lo,
                                           const LstmGreedyParams<T>& p, const Cta<T>& s) {
    const int lane = threadIdx.x & 31, q = lane >> 2, col = 2 * (lane & 3), V = p.shape.V;
    uint32_t kt[8][2];
    float2 lt[kTrack ? 8 : 1][2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // acc[2 i ..]: with two blocks a warp, block i / 4 and its tile i % 4.
        const int bi = w.two ? i >> 2 : 0, ti = w.two ? i & 3 : i;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            kt[i][e] = 0u;
            if constexpr (kTrack) lt[i][e] = make_float2(-INFINITY, 0.0f);
        }
        if (ti >= w.mine || w.m + bi >= g.nm) continue;
        const float* const b = s.bhead + (ma + w.m + bi) * 16 + q;
        const int v = (lo + ma + w.m + bi) * 16 + q;
        const bool ina = v < V, inb = v + 8 < V;
        const float ba = b[0], bb = b[8];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float xa = acc[2 * i][e] + acc[2 * i + 1][e] + ba;
            const float xb = acc[2 * i][e + 2] + acc[2 * i + 1][e + 2] + bb;
            const uint32_t ka = ina ? gc::packKeyRounded<T>(xa, v) : 0u;
            const uint32_t kb = inb ? gc::packKeyRounded<T>(xb, v + 8) : 0u;
            kt[i][e] = ka > kb ? ka : kb;
            if constexpr (kTrack) {
                lt[i][e] = lseAdd(make_float2(ina ? detail::roundTo<T>(xa) : -INFINITY, 1.0f),
                                  make_float2(inb ? detail::roundTo<T>(xb) : -INFINITY, 1.0f));
            }
        }
    }
    if constexpr (kTrack) {
        halveLse<4>(lt, lane & 16, 16);
        halveLse<2>(lt, lane & 8, 8);
        halveLse<1>(lt, lane & 4, 4);
        const int bi = w.two ? q >> 2 : 0, ti = w.two ? q & 3 : q;
        if (ti < w.mine && w.m + bi < g.nm) {
            float2* const to = s.lse + (ma + w.m + bi) * p.slots + (w.n0 + ti) * 8 + col;
            to[0] = lt[0][0];
            to[1] = lt[0][1];
        }
    }
    // Two blocks' tiles into one set, before the exchange.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (w.two) {
                kt[i][e] = kt[i + 4][e] > kt[i][e] ? kt[i + 4][e] : kt[i][e];
                kt[i + 4][e] = 0u;
            }
        }
    }
    halveMax<4>(kt, lane & 16, 16);
    halveMax<2>(kt, lane & 8, 8);
    halveMax<1>(kt, lane & 4, 4);
    if (w.n0 + q < g.nt) {
        atomicMax(&s.key[(w.n0 + q) * 8 + col], kt[0][0]);
        atomicMax(&s.key[(w.n0 + q) * 8 + col + 1], kt[0][1]);
    }
}

}  // namespace lg

//! Byte offsets of the global workspace; the argmax keys and the barrier counter are last
//! and contiguous, so the launcher zeroes them with one memset.
struct LstmGreedyWorkspace {
    size_t hx, xj, lse, best, bar, total;
};

//! For every plan of up to kLstmMaxSlots slots on `G` CTAs.  The same for fp16 and bf16.
constexpr LstmGreedyWorkspace lstmGreedyWorkspace(const LstmGreedyShape& s, int G, bool track) {
    auto up = [](size_t n) { return (n + 255) / 256 * 256; };
    LstmGreedyWorkspace w{};
    w.hx = 0;
    w.xj = w.hx + up(size_t{2} * s.L * 2 * s.B * s.H);
    w.lse = w.xj + up(size_t{2} * kLstmMaxSlots * s.J);
    w.best = w.lse + (track ? up(sizeof(float2) * G * kLstmMaxSlots) : 0);
    w.bar = w.best + up(sizeof(unsigned long long) * kLstmMaxSlots);
    w.total = w.bar + 256;
    return w;
}

template <typename T, bool kTrack>
__global__ void __launch_bounds__(kLstmThreads, 1) lstmGreedyKernel(const LstmGreedyParams<T> p) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int G = gridDim.x, cta = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const LstmGreedyShape& S = p.shape;
    const int B = S.B, H = S.H, L = S.L, J = S.J;

    __shared__ int s_rows[7][kLstmMaxRows];
    __shared__ uint32_t s_mask[4];  // the live rows (0, 1) and the emitting ones (2, 3), as bits
    __shared__ uint32_t s_key[kLstmMaxSlots];
    __shared__ const T* s_xp[kLstmMaxSlots];
    __shared__ const T* s_xq[kLstmMaxRows];
    __shared__ lg::Phase s_phase[kLstmMaxLayers + 2];
    __shared__ int s_slot[kTrack ? kLstmMaxRows : 1];
    __shared__ float2 s_parts[kTrack ? kLstmMaxGrid : 1];
    const lg::Cta<T> s{s_rows[0],
                       s_rows[1],
                       s_rows[2],
                       s_rows[3],
                       s_rows[4],
                       s_rows[5],
                       s_rows[6],
                       s_key,
                       reinterpret_cast<T*>(smem + p.lay.encw),
                       reinterpret_cast<T*>(smem + p.lay.decs),
                       reinterpret_cast<T*>(smem + p.lay.cells),
                       reinterpret_cast<float*>(smem + p.lay.bhead),
                       reinterpret_cast<float*>(smem + p.lay.blstm),
                       reinterpret_cast<float*>(smem + p.lay.bproj),
                       reinterpret_cast<float2*>(smem + p.lay.lse)};
    // This CTA's M-blocks of the head, of each LSTM layer and of the projection.
    int v0, v1, u0, u1, d0, d1;
    lg::share(S.headBlocks(), cta, G, &v0, &v1);
    lg::share(S.lstmBlocks(), cta, G, &u0, &u1);
    lg::share(S.projBlocks(), cta, G, &d0, &d1);
    const int nu = u1 - u0, nd = d1 - d0;

    // ---- setup: everything only this CTA uses, all of it in flight at once ----
    if (tid < L + 2) {
        // Phases 0 .. L-1 are the layers, L the projection, L + 1 the joint.
        const bool is_lstm = tid < L, is_proj = tid == L;
        lg::Phase f;
        f.lo = is_lstm ? u0 : (is_proj ? d0 : v0);
        f.own = is_lstm ? nu : (is_proj ? nd : v1 - v0);
        f.res = is_lstm ? p.lay.res.lstm[tid] : (is_proj ? 0 : p.lay.res.head);
        f.res = f.res < f.own ? f.res : f.own;
        f.bytes = is_lstm ? S.lstmBytes() : (is_proj ? S.projBytes() : S.headBytes());
        f.steps = is_lstm ? S.lstmSteps() : (is_proj ? S.projSteps() : S.headSteps());
        f.seg = (tid > L ? J : H) >> 4;
        f.lks = tid > L ? 1 : 2;
        f.slseg = is_proj ? 4 : 2;
        const T* const w = is_lstm ? p.w_lstm : (is_proj ? p.w_proj : p.w_head);
        f.gw = reinterpret_cast<const unsigned char*>(w) +
               static_cast<int64_t>(is_lstm ? tid * S.lstmBlocks() + f.lo : f.lo) * f.bytes;
        f.rw = is_lstm ? p.lay.wlstm : p.lay.whead;
        for (int l = 0; is_lstm && l < tid; ++l) f.rw += p.lay.res.lstm[l] * f.bytes;
        s_phase[tid] = f;
    }
#pragma unroll 1
    for (int i = tid; i < L * nu * B; i += kLstmThreads) {
        const int y = i / B, r = i - y * B, l = y / nu, b = y - l * nu;
        lg::load8(s.cells + ((l * p.lay.lb + b) * B + r) * 4,
                  p.c_in + (static_cast<int64_t>(l) * B + r) * H + (u0 + b) * 4);
    }
#pragma unroll 1
    for (int i = tid; i < nd * B * 2; i += kLstmThreads) {
        const int x = i >> 1, b = x / B, r = x - b * B;
        lg::load16(s.decs + i * 8,
                   p.dec_proj_in + static_cast<int64_t>(r) * J + (d0 + b) * 16 + (i & 1) * 8);
    }
#pragma unroll 1
    for (int i = tid; i < (v1 - v0) * 4; i += kLstmThreads) {
        lg::load16(s.bhead + i * 4, p.b_head + v0 * 16 + i * 4);
    }
#pragma unroll 1
    for (int i = tid; i < nd * 4; i += kLstmThreads) {
        lg::load16(s.bproj + i * 4, p.b_proj + d0 * 16 + i * 4);
    }
#pragma unroll 1
    for (int i = tid; i < L * nu * 8; i += kLstmThreads) {
        const int y = i >> 3, l = y / nu, b = y - l * nu, at = (i & 7) * 4;
        lg::load16(s.blstm + (l * p.lay.lb + b) * 32 + at,
                   p.b_lstm + (l * S.lstmBlocks() + u0 + b) * 32 + at);
    }
    lg::commit();
    // The hidden state, any CTA any part: it is read only past a grid barrier.
    const int per = H / 8;  // 16-byte vectors a row
    const int64_t nvec = static_cast<int64_t>(L) * B * per;
    const int64_t v0h = static_cast<int64_t>(cta) * kLstmThreads + tid;
    const int64_t dvec = static_cast<int64_t>(G) * kLstmThreads;
#pragma unroll 1
    for (int64_t i = v0h; i < nvec; i += dvec) {
        const int at = static_cast<int>(i), row = at / per, l = row / B, r = row - l * B;
        const int k = (at - row * per) * 8;
        *reinterpret_cast<uint4*>(p.hx + (static_cast<int64_t>(l) * 2 * B + r) * H + k) =
            *reinterpret_cast<const uint4*>(p.h_in + static_cast<int64_t>(row) * H + k);
    }
    {
        bool live = false;
        if (tid < B) {
            const int64_t n = p.lengths[tid];
            s.len[tid] = n < 0 ? 0 : (n > p.num_frames ? p.num_frames : static_cast<int>(n));
            s.t[tid] = s.sym[tid] = s.cnt[tid] = s.tok[tid] = 0;
            live = n > 0 && p.num_frames > 0;
        }
        const uint32_t bits = __ballot_sync(0xffffffffu, live);
        if (lane == 0 && warp < 2) {
            s_mask[warp] = bits;
            s_mask[2 + warp] = 0u;
        }
    }
    lg::waitAll();
    __syncthreads();

    unsigned target = 0;
    int round = 0;
    while (true) {
        // ---- this round's rows: live ones, and those whose predictor steps ----
        const unsigned long long lmask =
            s_mask[0] | static_cast<unsigned long long>(s_mask[1]) << 32;
        const unsigned long long emask =
            s_mask[2] | static_cast<unsigned long long>(s_mask[3]) << 32;
        lg::Round rd;
        rd.nlive = __popcll(lmask);
        rd.nemit = __popcll(emask);
        if (tid < B) {
            const unsigned long long bit = 1ull << tid;
            if (lmask & bit) s.live[__popcll(lmask & (bit - 1))] = tid;
            if (emask & bit) s.erow[__popcll(emask & (bit - 1))] = tid;
        }
        if (tid < kLstmMaxSlots) s.key[tid] = 0u;
        __syncthreads();  // a warp's lanes wrote entries another warp reads
        // As many frames a row as the slots allow.
        int win = static_cast<int>((p.slots + 0.25f) /
                                   static_cast<float>(rd.nlive > 0 ? rd.nlive : 1));
        win = win > p.window ? p.window : (win < 1 ? 1 : win);
        rd.win = win;
        rd.inv_win = 1.0f / static_cast<float>(win);
        rd.nslot = rd.nlive * win;
        // The frames of this CTA's joiner inputs: they land under the predictor's phases.
#pragma unroll 1
        for (int c = tid; c < nd * rd.nslot * 2; c += kLstmThreads) {
            const int x = c >> 1, b = nd > 1 ? x / rd.nslot : 0, slot = x - b * rd.nslot;
            const int pos = rd.row(slot), r = s.live[pos], t = s.t[r] + slot - pos * win;
            const int half = (c & 1) * 8;
            if (t < s.len[r]) {
                lg::load16(s.encw + (b * p.slots + slot) * 16 + half,
                           p.enc_proj + r * p.enc_stride_b +
                               static_cast<int64_t>(t) * p.enc_stride_t + (d0 + b) * 16 + half);
            }
        }
        lg::commit();

        // ph < L: LSTM layer ph; L: projection and joiner inputs; L + 1: the joint.
#pragma unroll 1
        for (int ph = rd.nemit > 0 ? 0 : L; ph < L + 2; ++ph) {
            const bool is_lstm = ph < L, is_proj = ph == L, is_joint = ph > L;
            const lg::Phase f = s_phase[ph];
            lg::GemmPass<T> g;
            g.lks = f.lks;
            g.slseg = f.slseg;
            g.steps = f.steps;
            g.seg = f.seg;
            g.bytes = f.bytes;
            g.n = is_joint ? rd.nslot : rd.nemit;
            g.nt = (g.n + 7) >> 3;
            g.xp = s_xp;
            g.xq = s_xq;
            if (tid < g.n && f.own > 0) {
                if (is_joint) {
                    s_xp[tid] = p.xj + tid * J;
                } else {
                    // The layer below's new state (or the label's embedding), and its own old.
                    const int r = s.erow[tid], wp = s.cnt[r] & 1;
                    const T* const h = p.hx + static_cast<int64_t>(ph) * 2 * B * H;
                    s_xp[tid] = ph == 0 ? p.emb + static_cast<int64_t>(s.tok[r]) * H
                                        : h + ((wp - 2) * B + r) * H;
                    if (is_lstm) s_xq[tid] = h + ((wp ^ 1) * B + r) * H;
                }
            }
            // Blocks a pass can take: by its accumulators, and streamed ones by two stages
            // of 8 K blocks in the ring.
            const int cap_acc = is_proj ? 1 : lg::kCuts.per[is_joint ? 0 : 1][g.nt];
            const int cap_str = (p.lay.ring / 16 - g.nt * 256) / kBlockBytes;
#pragma unroll 1
            for (int ma = 0; ma < f.own; ma += g.nm) {
                __syncthreads();
                const int rleft = f.res > ma ? f.res - ma : 0;
                int nm = f.own - ma;
                nm = nm > cap_acc ? cap_acc : nm;
                nm = nm > rleft + cap_str ? rleft + cap_str : nm;
                g.nm = nm;
                g.nres = rleft < nm ? rleft : nm;
                g.gw = f.gw + static_cast<int64_t>(ma) * f.bytes;
                g.rw = smem + f.rw + ma * f.bytes;
                const lg::WarpShare w = lg::warpShare(is_joint ? 0 : 1, nm, g.nt, warp);

                float acc[kAcc][4];
#pragma unroll
                for (int i = 0; i < kAcc; ++i) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[i][k] = 0.0f;
                }
                if (g.n > 0) lg::gemmPass<T>(acc, g, w, smem, p.lay.ring);

                if (is_proj) {
                    lg::waitAll();
                    __syncthreads();
                    if (w.mine > 0) lg::projectRows<T>(acc, g, w, ma, p, s);
                    __syncthreads();
                    lg::joinSlots<T>(rd, ma, f.lo, p, s);
                } else if (w.mine > 0) {
                    if (is_lstm) lg::updateCells<T>(acc, g, w, ph, ma, f.lo, p, s);
                    else lg::bestTokens<T, kTrack>(acc, g, w, ma, f.lo, p, s);
                }
            }
            if (is_proj && rd.nlive == 0) break;
            if (is_joint) {
                __syncthreads();
                if (tid < rd.nslot) {
                    atomicMax(p.best + tid,
                              (static_cast<unsigned long long>(round + 1) << 32) | s.key[tid]);
                    if constexpr (kTrack) {
                        float2 sum = make_float2(-INFINITY, 0.0f);
#pragma unroll 1
                        for (int b = 0; b < f.own; ++b) {
                            sum = lg::lseAdd(sum, s.lse[b * p.slots + tid]);
                        }
                        p.lse[static_cast<int64_t>(cta) * p.slots + tid] = sum;
                    }
                }
            }
            lg::gridArrive(p.bar, target);
            if (round == 0 && is_proj) {
                // The resident weights, under the wait: nothing before the joint reads them.
#pragma unroll 1
                for (int k = 0; k < L + 2; ++k) {
                    const lg::Phase r = s_phase[k];
#pragma unroll 1
                    for (int c = tid * 16; c < r.res * r.bytes; c += kLstmThreads * 16) {
                        lg::load16(smem + r.rw + c, r.gw + c);
                    }
                }
                lg::commit();
            }
            lg::gridWait(p.bar, target);
        }
        if (rd.nlive == 0) break;

        // ---- the decision, the same in every CTA ----
        // The next round's keys come at least one barrier after everyone has read these.
        if (tid < rd.nslot) s.key[tid] = static_cast<uint32_t>(__ldcg(p.best + tid));
        __syncthreads();
        bool live = false, emit = false;
        if (tid < B && ((lmask >> tid) & 1)) {
            const int r = tid, first = __popcll(lmask & ((1ull << r) - 1)) * win;
            const int t = s.t[r], sym = s.sym[r], left = s.len[r] - t;
            const int nf = win < left ? win : left;
            int f = 0, tok = p.blank;
#pragma unroll 1
            for (; f < nf; ++f) {
                tok = gc::keyToken(s.key[first + f]);
                if (tok != p.blank && (f > 0 || sym < p.max_sym)) {
                    emit = true;
                    break;
                }
            }
            if (emit) {
                const int c = s.cnt[r];
                // One CTA records a row, whichever: they all know the same.
                if (cta == r % G && c < p.cap) {
                    p.tokens[static_cast<int64_t>(r) * p.cap + c] = tok;
                    p.frames[static_cast<int64_t>(r) * p.cap + c] = t + f;
                }
                s.cnt[r] = c + 1;
                s.tok[r] = tok;
                if constexpr (kTrack) s_slot[r] = first + f;
            }
            s.t[r] = t + f;
            s.sym[r] = emit ? (f == 0 ? sym : 0) + 1 : 0;
            live = t + f < s.len[r];
        }
        const uint32_t lbits = __ballot_sync(0xffffffffu, live);
        const uint32_t ebits = __ballot_sync(0xffffffffu, emit);
        if (lane == 0 && warp < 2) {
            s_mask[warp] = lbits;
            s_mask[2 + warp] = ebits;
        }
        __syncthreads();
        if constexpr (kTrack) {
            // An emission's posterior, from every CTA's part of its slot's logsumexp in CTA
            // order.  The parts outlive the predictor phases this emission leads to.
#pragma unroll 1
            for (int r = cta; r < B; r += G) {
                if (!((s_mask[2 + (r >> 5)] >> (r & 31)) & 1) || s.cnt[r] > p.cap) continue;
                const int slot = s_slot[r];
#pragma unroll 1
                for (int i = tid; i < G; i += kLstmThreads) {
                    s_parts[i] = __ldcg(p.lse + static_cast<int64_t>(i) * p.slots + slot);
                }
                __syncthreads();
                if (tid == 0) {
                    float2 sum = make_float2(-INFINITY, 0.0f);
#pragma unroll 1
                    for (int i = 0; i < G; ++i) sum = lg::lseAdd(sum, s_parts[i]);
                    p.probs[static_cast<int64_t>(r) * p.cap + s.cnt[r] - 1] =
                        __expf(gc::keyLogit<T>(s.key[slot]) - (sum.x + __logf(sum.y)));
                }
                __syncthreads();
            }
        }
        ++round;
    }

    // ---- the carried state ----
    lg::gridArrive(p.bar, target);
    lg::gridWait(p.bar, target);
#pragma unroll 1
    for (int64_t i = v0h; i < nvec; i += dvec) {
        const int at = static_cast<int>(i), row = at / per, l = row / B, r = row - l * B;
        const int k = (at - row * per) * 8;
        *reinterpret_cast<uint4*>(p.h_out + static_cast<int64_t>(row) * H + k) =
            __ldcg(reinterpret_cast<const uint4*>(
                p.hx + ((static_cast<int64_t>(l) * 2 + (s.cnt[r] & 1)) * B + r) * H + k));
    }
#pragma unroll 1
    for (int i = tid; i < L * nu * B; i += kLstmThreads) {
        const int y = i / B, r = i - y * B, l = y / nu, b = y - l * nu;
        *reinterpret_cast<uint2*>(p.c_out + (static_cast<int64_t>(l) * B + r) * H + (u0 + b) * 4) =
            *reinterpret_cast<const uint2*>(s.cells + ((l * p.lay.lb + b) * B + r) * 4);
    }
#pragma unroll 1
    for (int i = tid; i < nd * B * 2; i += kLstmThreads) {
        const int x = i >> 1, b = x / B, r = x - b * B;
        *reinterpret_cast<uint4*>(p.dec_proj_out + static_cast<int64_t>(r) * J + (d0 + b) * 16 +
                                  (i & 1) * 8) = *reinterpret_cast<const uint4*>(s.decs + i * 8);
    }
    if (cta == 0 && tid < B) p.counts[tid] = s.cnt[tid];
}

//! What the plan reads of the current device: its SMs, and the dynamic shared memory its
//! blocks get beside the kernel's static arrays and the 1 KB the driver keeps.
template <typename T, bool kTrack>
cudaError_t lstmGreedyDevice(int* sms, int* smem) {
    int dev = 0, optin = 0;
    cudaFuncAttributes attr;
    cudaError_t st = cudaFuncGetAttributes(&attr, lstmGreedyKernel<T, kTrack>);
    if (st == cudaSuccess) st = cudaGetDevice(&dev);
    if (st == cudaSuccess) st = cudaDeviceGetAttribute(sms, cudaDevAttrMultiProcessorCount, dev);
    if (st == cudaSuccess) {
        st = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    }
    if (st != cudaSuccess) {
        cudaGetLastError();
        return st;
    }
    *smem = optin - static_cast<int>(attr.sharedSizeBytes) - 1024;
    return cudaSuccess;
}

template <typename T, bool kTrack>
cudaError_t launchLstmGreedy(LstmGreedyParams<T> p, void* workspace, const LstmGreedyTuning& pin,
                             cudaStream_t stream) {
    auto kernel = lstmGreedyKernel<T, kTrack>;
    int sms = 0, smem = 0, per_sm = 0;
    cudaError_t st = lstmGreedyDevice<T, kTrack>(&sms, &smem);
    if (st != cudaSuccess) return st;
    const LstmGreedyPlan plan = lstmGreedyPlan(p.shape, kTrack, sms, smem, pin);
    if (plan.grid == 0) return cudaErrorInvalidConfiguration;
    p.window = plan.window;
    p.slots = plan.slots;
    p.lay = plan.lay;
    const LstmGreedyWorkspace ws = lstmGreedyWorkspace(p.shape, plan.grid, kTrack);
    char* const base = static_cast<char*>(workspace);
    p.hx = reinterpret_cast<T*>(base + ws.hx);
    p.xj = reinterpret_cast<T*>(base + ws.xj);
    p.lse = reinterpret_cast<float2*>(base + ws.lse);
    p.best = reinterpret_cast<unsigned long long*>(base + ws.best);
    p.bar = reinterpret_cast<unsigned*>(base + ws.bar);
    // The limit, not this launch's size: another thread's launch may set it too.
    st = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    // Every CTA must be resident at once: the grid barrier waits for all of them.
    if (st == cudaSuccess) {
        st = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kLstmThreads,
                                                           plan.lay.total);
    }
    if (st != cudaSuccess) {
        cudaGetLastError();
        return st;
    }
    if (per_sm * sms < plan.grid) return cudaErrorCooperativeLaunchTooLarge;
    st = cudaMemsetAsync(p.best, 0, ws.total - ws.best, stream);
    if (st == cudaSuccess) {
        void* args[] = {&p};
        st = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(plan.grid),
                                         dim3(kLstmThreads), args, plan.lay.total, stream);
    }
    if (st != cudaSuccess) cudaGetLastError();  // not sticky: do not hand it to the next launch
    return st;
}

//! Whether the decode takes a model and batch of these sizes at all (whether it fits a
//! GPU is the plan's to say).
constexpr bool lstmGreedyShapeOk(const LstmGreedyShape& s) {
    return s.B >= 1 && s.B <= kLstmMaxRows && s.L >= 1 && s.L <= kLstmMaxLayers && s.H >= 16 &&
           s.H % 16 == 0 && s.J >= 16 && s.J % 16 == 0 && s.V >= 1 && s.V <= kLstmMaxVocab;
}

//! Launch the decode: `p` carries the inputs, weights, outputs and sizes; the plan and the
//! workspace -- lstmGreedyWorkspace(...).total bytes, 256-byte aligned, nothing in it
//! initialised -- are filled in here.  Posteriors are computed when `p.probs` is given.
template <typename T>
cudaError_t LstmGreedyDecode(const LstmGreedyParams<T>& p, void* workspace,
                             const LstmGreedyTuning& pin, cudaStream_t stream) {
    if (p.shape.B == 0) return cudaSuccess;
    if (!lstmGreedyShapeOk(p.shape) || p.num_frames < 0) return cudaErrorInvalidValue;
    return p.probs != nullptr ? launchLstmGreedy<T, true>(p, workspace, pin, stream)
                              : launchLstmGreedy<T, false>(p, workspace, pin, stream);
}

}  // namespace transducer
}  // namespace oasr
