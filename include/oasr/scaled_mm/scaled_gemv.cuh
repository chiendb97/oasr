// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The small-M int8 scaled GEMM: ``D[M,N] = epilogue(A @ Bᵀ)`` for a decode step,
// a streaming chunk of one or two utterances -- M of a few rows, where the tiled
// CUTLASS kernel (``scaled_mm_cutlass_template.h``) is latency-bound: its output
// tiles number N / 64 per M tile, each walking all of K, so a narrow layer
// (N = 256..512) lights a handful of SMs and reads its weight at a fraction of
// the bandwidth.  Here every CTA owns ``kCols`` output channels for ``kRows``
// rows and its warps split K, so the grid is N / kCols CTAs and the weight is
// streamed once, coalesced, by the whole GPU.
//
// The int8 lane's contract holds bit for bit:
//
// * the dot products are ``dp4a`` into int32 -- exact, so any order and any split
//   of K gives the accumulator the tiled kernel's ``mma.sync`` gives.  The tiled
//   kernel saturates on overflow; at |q| <= 128 an int32 sum cannot overflow below
//   K = 131,072, so the launcher refuses past K = 131,056;
// * the epilogue is the same element functors over the same ``Array<float, 4>``
//   fragments the CUTLASS visitor tree applies (``scaled_mm_epilogue.h``):
//   ``t = b_scale * f32(acc)``, ``y = a_scale * t + bias`` (one FMA), the
//   activation (``ScaledMmRuntimeActivation`` -- the CUTLASS functors), one
//   rounding to the output; and for a quantizing launch the rounding to T, then
//   ``MulRintClampInt8`` with the consumer's multiplier.
//
// So a row computed here is bitwise the row the tiled kernel computes, and a
// model stays batch-invariant whichever kernel its M selects.  int8 only: an fp8
// accumulator is fp32, whose bits depend on the summation order.

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include <cutlass/array.h>
#include <cutlass/functional.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <oasr/scaled_mm/scaled_mm_functors.h>
#include <oasr/scaled_mm/scaled_mm_status.h>

namespace oasr {
namespace scaled_mm {
namespace gemv {

//! The deepest K the exact int32 dot product serves: |q| <= 128 (an int8 a foreign
//! checkpoint may hold; OASR's quantizers stop at 127), so 128 * 128 * K < 2^31,
//! K a multiple of 16.
constexpr int64_t kMaxK = 131056;

//! Fragment width of the epilogue: the tiled kernel's ``kElementsPerAccess``.
constexpr int kFrag = 4;

template <typename ElementD>
struct GemvParams {
    int8_t const* A;        //!< [M, K] row-major
    int8_t const* B;        //!< [N, K] row-major
    float const* a_scale;   //!< [M] (per token) or [1] (per tensor)
    float const* b_scale;   //!< [N]
    ElementD const* bias;   //!< [N] in the output (or round) dtype, or null
    float const* out_mul;   //!< [N] the consumer's multiplier (quantizing launch only)
    void* D;                //!< [M, N]: ElementD, or int8 for a quantizing launch
    int M, N, K;
    bool a_per_token;
    int activation;
};

//! Sixteen int8 products summed into ``acc`` (four ``dp4a``): exact.
__device__ __forceinline__ int dot16(int4 const& a, int4 const& b, int acc) {
    acc = __dp4a(a.x, b.x, acc);
    acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc);
    acc = __dp4a(a.w, b.w, acc);
    return acc;
}

//! A 16-byte weight load that does not allocate in L1: the weight is read once.
__device__ __forceinline__ int4 loadStream(int8_t const* p) {
    int4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

/*! \brief ``kRows`` x ``kCols`` outputs per CTA; ``kWarps`` warps split K.
 *
 * Lane ``l`` of warp ``w`` reads 16 bytes at K offset ``(w * 32 + l) * 16`` and
 * then every ``kWarps * 512`` bytes: each warp load is 512 contiguous bytes of
 * one weight row.  The int32 partials are summed across lanes by shuffles and
 * across warps in shared memory, then ``kRows * kCols / 4`` threads apply the
 * epilogue to four consecutive channels each.
 */
template <typename ElementT, int kRows, int kCols, int kWarps, bool kQuant>
__global__ void __launch_bounds__(kWarps * 32)
    scaledGemvKernel(GemvParams<ElementT> const p) {
    static_assert(kCols % kFrag == 0, "a CTA's channels are whole epilogue fragments");
    constexpr int kThreads = kWarps * 32;
    static_assert(kRows * kCols / kFrag <= kThreads, "one epilogue fragment per thread");

    int const lane = threadIdx.x % 32;
    int const warp = threadIdx.x / 32;
    // Row tiles vary fastest, so the CTAs that share a column group's weight run
    // together and its re-reads past the first are L2 hits.
    int const m0 = blockIdx.x * kRows;
    int const n0 = blockIdx.y * kCols;
    int const rows = min(kRows, p.M - m0);

    int acc[kRows][kCols];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            acc[r][c] = 0;
        }
    }

    int8_t const* b_base = p.B + static_cast<int64_t>(n0) * p.K;
    int8_t const* a_base = p.A + static_cast<int64_t>(m0) * p.K;
    for (int k = (warp * 32 + lane) * 16; k < p.K; k += kThreads * 16) {
        int4 b[kCols];
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            b[c] = loadStream(b_base + static_cast<int64_t>(c) * p.K + k);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (r < rows) {
                int4 const a =
                    __ldg(reinterpret_cast<int4 const*>(a_base + static_cast<int64_t>(r) * p.K + k));
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    acc[r][c] = dot16(a, b[c], acc[r][c]);
                }
            }
        }
    }

    // Across the warp's lanes, then across warps: integer sums, any order.
    __shared__ int partial[kWarps][kRows * kCols];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            int v = acc[r][c];
#pragma unroll
            for (int off = 16; off >= 1; off /= 2) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                partial[warp][r * kCols + c] = v;
            }
        }
    }
    __syncthreads();

    constexpr int kFragsPerRow = kCols / kFrag;
    int const item = threadIdx.x;
    if (item >= kRows * kFragsPerRow) {
        return;
    }
    int const r = item / kFragsPerRow;
    if (r >= rows) {
        return;
    }
    int const c0 = (item % kFragsPerRow) * kFrag;
    int const m = m0 + r;
    int const n = n0 + c0;

    cutlass::Array<int32_t, kFrag> frag_acc;
#pragma unroll
    for (int i = 0; i < kFrag; ++i) {
        int s = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            s += partial[w][r * kCols + c0 + i];
        }
        frag_acc[i] = s;
    }

    // The visitor tree of ``ScaledMmDequant`` / ``ScaledMmEpilogue``, node for node,
    // on the same fragment types (``VisitorCompute`` converts each input fragment
    // to fp32, applies the functor to ``Array<float, kFrag>``, converts the result).
    using FragF = cutlass::Array<float, kFrag>;
    using CutlassT = ElementT;
    cutlass::NumericArrayConverter<float, int32_t, kFrag> acc_cvt;
    FragF acc_f = acc_cvt(frag_acc);
    FragF b_scale;
    FragF bias;
    FragF a_scale;
    float const a = p.a_scale[p.a_per_token ? m : 0];
#pragma unroll
    for (int i = 0; i < kFrag; ++i) {
        b_scale[i] = p.b_scale[n + i];
        a_scale[i] = a;
    }
    if (p.bias != nullptr) {
        cutlass::Array<CutlassT, kFrag> bias_t;
#pragma unroll
        for (int i = 0; i < kFrag; ++i) {
            bias_t[i] = p.bias[n + i];
        }
        cutlass::NumericArrayConverter<float, CutlassT, kFrag> bias_cvt;
        bias = bias_cvt(bias_t);
    } else {
        bias.fill(0.0f);  // VisitorRowBroadcast's null_default
    }
    FragF t = cutlass::multiplies<FragF>{}(b_scale, acc_f);
    FragF y = cutlass::homogeneous_multiply_add<FragF>{}(a_scale, t, bias);
    FragF act = ScaledMmRuntimeActivation<FragF>{}(y, ScaledMmActivationArgs{p.activation});

    if constexpr (!kQuant) {
        cutlass::NumericArrayConverter<CutlassT, float, kFrag, cutlass::FloatRoundStyle::round_to_nearest>
            out_cvt;
        cutlass::Array<CutlassT, kFrag> out = out_cvt(act);
        CutlassT* d = static_cast<CutlassT*>(p.D) + static_cast<int64_t>(m) * p.N + n;
#pragma unroll
        for (int i = 0; i < kFrag; ++i) {
            d[i] = out[i];
        }
    } else {
        // ``ScaledMmQuantEpilogue``: act(y) rounded to T, back to fp32, times the
        // consumer's multiplier, rint and clamp, converted to int8 (exactly).
        cutlass::NumericArrayConverter<CutlassT, float, kFrag, cutlass::FloatRoundStyle::round_to_nearest>
            to_t;
        cutlass::NumericArrayConverter<float, CutlassT, kFrag> from_t;
        FragF y_t = from_t(to_t(act));
        FragF mul;
#pragma unroll
        for (int i = 0; i < kFrag; ++i) {
            mul[i] = p.out_mul[n + i];
        }
        FragF q = MulRintClampInt8<FragF>{}(y_t, mul);
        cutlass::NumericArrayConverter<int8_t, float, kFrag, cutlass::FloatRoundStyle::round_to_nearest>
            q_cvt;
        cutlass::Array<int8_t, kFrag> q8 = q_cvt(q);
        int8_t* d = static_cast<int8_t*>(p.D) + static_cast<int64_t>(m) * p.N + n;
#pragma unroll
        for (int i = 0; i < kFrag; ++i) {
            d[i] = q8[i];
        }
    }
}

/*! \brief Launch the GEMV for ``p`` (``ElementT``: the output dtype, or the round
 * dtype of a quantizing launch).  Refuses what it cannot compute exactly. */
template <typename ElementT, int kRows, int kCols, int kWarps, bool kQuant>
ScaledMmStatus runScaledGemv(GemvParams<ElementT> const& p, cudaStream_t stream) {
    if (!isScaledMmActivation(p.activation) || p.K % 16 != 0 || p.N % kCols != 0 ||
        p.K > kMaxK || p.K <= 0) {
        return ScaledMmStatus::CANNOT_IMPLEMENT;
    }
    // 16-byte loads of both operands.
    if (reinterpret_cast<uintptr_t>(p.A) % 16 != 0 || reinterpret_cast<uintptr_t>(p.B) % 16 != 0) {
        return ScaledMmStatus::CANNOT_IMPLEMENT;
    }
    if (p.M == 0) {
        return ScaledMmStatus::SUCCESS;
    }
    if (p.N / kCols > 65535) {
        return ScaledMmStatus::CANNOT_IMPLEMENT;
    }
    dim3 const grid(static_cast<unsigned>((p.M + kRows - 1) / kRows),
                    static_cast<unsigned>(p.N / kCols));
    scaledGemvKernel<ElementT, kRows, kCols, kWarps, kQuant>
        <<<grid, kWarps * 32, 0, stream>>>(p);
    return cudaGetLastError() == cudaSuccess ? ScaledMmStatus::SUCCESS
                                             : ScaledMmStatus::RUN_FAILED;
}

}  // namespace gemv
}  // namespace scaled_mm
}  // namespace oasr
