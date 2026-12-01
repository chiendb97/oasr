// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Activation quantization kernels — no framework dependencies.
//
// Per-token symmetric 8-bit: one scale per row, chosen from that row alone, so
// a row quantizes identically whatever else shares the batch (padding rows,
// co-batched utterances, capture buckets).  Two formats, one set of kernels
// (``QuantTraits``): int8 (``Q = 127``) and fp8 e4m3 (``Q = 448``).  The numerics
// are pinned and the torch reference
// (``oasr.functionals.quant.reference_quantize_per_token``) reproduces them bit
// for bit:
//
//     x'    = f32(x) * smooth_inv              (smoother applied BEFORE the amax)
//     amax  = max(max_j |x'_j|, eps)
//     inv   = Q / amax                         (IEEE division: __fdiv_rn)
//     q_j   = int8: clamp(rne(x'_j * inv), -127, 127)
//             fp8:  e4m3_rne_satfinite(x'_j * inv)   (the product rounded to fp32 first)
//     scale = amax / Q                         (IEEE division: __fdiv_rn)
//
// OASR builds with ``--use_fast_math``, under which a bare ``/`` is an
// approximation; every division here is spelled ``__fdiv_rn`` and every
// product ``__fmul_rn`` so the kernel and the reference agree at rounding ties.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>

#include <oasr/common/reduction.h>
#include <oasr/common/vec_dtypes.h>

namespace oasr {
namespace quant {
using namespace oasr::reduction;

// One quantized element of each format: its symmetric range and how an fp32
// value ``x * inv`` becomes it.
template <typename OutT>
struct QuantTraits;

template <>
struct QuantTraits<int8_t> {
    static constexpr float kMax = 127.0f;
    __device__ __forceinline__ static int8_t quantize(float x, float inv) {
        int q = __float2int_rn(__fmul_rn(x, inv));
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        return static_cast<int8_t>(q);
    }
};

// e4m3 (``float8_e4m3fn``): round to nearest even, saturating to +-448 (the
// format has no infinity; its all-ones pattern is NaN).  Equivalent to torch's
// ``clamp(-448, 448).to(torch.float8_e4m3fn)`` for every finite input.
template <>
struct QuantTraits<__nv_fp8_e4m3> {
    static constexpr float kMax = 448.0f;
    __device__ __forceinline__ static __nv_fp8_e4m3 quantize(float x, float inv) {
        __nv_fp8_e4m3 q;
        q.__x = __nv_cvt_float_to_fp8(__fmul_rn(x, inv), __NV_SATFINITE, __NV_E4M3);
        return q;
    }
};

// The int8 range the GEMM epilogue's quantizing tree shares (``MulRintClampInt8``).
constexpr int kQuantMax = 127;

__device__ __forceinline__ int8_t quantizeInt8(float x, float inv) {
    return QuantTraits<int8_t>::quantize(x, inv);
}

// Eight per-channel fp32 multipliers (a smoother, a static multiplier) as two
// 16-byte loads.  ``p`` must be 16-byte aligned: the 8-wide launchers take this
// path only when the multiplier is (``QuantizePerToken`` / ``QuantizeStatic``),
// so every 8-wide vector's multipliers are one aligned 32-byte run.
__device__ __forceinline__ void loadMul8(const float* __restrict__ p, float (&m)[8]) {
    const float4 lo = __ldg(reinterpret_cast<const float4*>(p));
    const float4 hi = __ldg(reinterpret_cast<const float4*>(p) + 1);
    m[0] = lo.x;
    m[1] = lo.y;
    m[2] = lo.z;
    m[3] = lo.w;
    m[4] = hi.x;
    m[5] = hi.y;
    m[6] = hi.z;
    m[7] = hi.w;
}

template <typename T, int VecSize, bool kSmooth>
__device__ __forceinline__ void loadRowVec(const T* __restrict__ row_input,
                                           const float* __restrict__ smooth_inv, int vec_idx,
                                           float (&x)[VecSize]) {
    oasr::Vec<T, VecSize> v;
    if constexpr (VecSize == 1) {
        v[0] = row_input[vec_idx];
    } else {
        v.load(row_input + vec_idx * VecSize);
    }
    [[maybe_unused]] float s[VecSize];
    if constexpr (kSmooth) {
        if constexpr (VecSize == 8) {
            loadMul8(smooth_inv + vec_idx * VecSize, s);
        } else {
#pragma unroll
            for (int j = 0; j < VecSize; ++j) {
                s[j] = smooth_inv[vec_idx * VecSize + j];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < VecSize; ++j) {
        x[j] = static_cast<float>(v[j]);
        if constexpr (kSmooth) {
            x[j] = __fmul_rn(x[j], s[j]);
        }
    }
}

template <typename OutT, int VecSize>
__device__ __forceinline__ void storeRowVec(OutT* __restrict__ row_output, int vec_idx,
                                            const float (&x)[VecSize], float inv) {
    static_assert(sizeof(OutT) == 1, "8-bit outputs only");
    OutT q[VecSize];
#pragma unroll
    for (int j = 0; j < VecSize; ++j) {
        q[j] = QuantTraits<OutT>::quantize(x[j], inv);
    }
    if constexpr (VecSize == 8) {
        *reinterpret_cast<int2*>(row_output + vec_idx * VecSize) = *reinterpret_cast<int2*>(q);
    } else {
#pragma unroll
        for (int j = 0; j < VecSize; ++j) {
            row_output[vec_idx * VecSize + j] = q[j];
        }
    }
}

// Narrow rows (up to 32 * VecsPerLane vectors): one warp per row, several rows
// per CTA, the row held in registers between the amax and the quantize — a
// single read of global memory and no shared-memory round trip.
template <typename T, typename OutT, int VecSize, int VecsPerLane, bool kSmooth>
__global__ void quantizePerTokenWarpKernel(const T* __restrict__ input,
                                           const float* __restrict__ smooth_inv,
                                           OutT* __restrict__ output, float* __restrict__ scale,
                                           int64_t num_rows, int hidden_size, float eps) {
    constexpr float kMax = QuantTraits<OutT>::kMax;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (row >= num_rows) {
        return;
    }
    const T* row_input = input + row * hidden_size;
    OutT* row_output = output + row * hidden_size;
    const int vec_count = hidden_size / VecSize;

    float x[VecsPerLane][VecSize];
    float local_max = 0.0f;
#pragma unroll
    for (int c = 0; c < VecsPerLane; ++c) {
        const int i = lane + c * WARP_SIZE;
        if (i < vec_count) {
            loadRowVec<T, VecSize, kSmooth>(row_input, smooth_inv, i, x[c]);
#pragma unroll
            for (int j = 0; j < VecSize; ++j) {
                local_max = fmaxf(local_max, fabsf(x[c][j]));
            }
        }
    }
    const float amax = fmaxf(warpReduceMax(local_max), eps);
    const float inv = __fdiv_rn(kMax, amax);
    if (lane == 0) {
        scale[row] = __fdiv_rn(amax, kMax);
    }
#pragma unroll
    for (int c = 0; c < VecsPerLane; ++c) {
        const int i = lane + c * WARP_SIZE;
        if (i < vec_count) {
            storeRowVec<OutT, VecSize>(row_output, i, x[c], inv);
        }
    }
}

// Wide rows (up to blockDim * VecsPerThread vectors): one CTA per row, the row
// held in registers, a block-wide max.
template <typename T, typename OutT, int VecSize, int VecsPerThread, bool kSmooth>
__global__ void quantizePerTokenBlockKernel(const T* __restrict__ input,
                                            const float* __restrict__ smooth_inv,
                                            OutT* __restrict__ output, float* __restrict__ scale,
                                            int hidden_size, float eps) {
    constexpr float kMax = QuantTraits<OutT>::kMax;
    const int64_t row = blockIdx.x;
    const T* row_input = input + row * hidden_size;
    OutT* row_output = output + row * hidden_size;
    const int vec_count = hidden_size / VecSize;

    __shared__ float smem_amax;

    float x[VecsPerThread][VecSize];
    float local_max = 0.0f;
#pragma unroll
    for (int c = 0; c < VecsPerThread; ++c) {
        const int i = threadIdx.x + c * blockDim.x;
        if (i < vec_count) {
            loadRowVec<T, VecSize, kSmooth>(row_input, smooth_inv, i, x[c]);
#pragma unroll
            for (int j = 0; j < VecSize; ++j) {
                local_max = fmaxf(local_max, fabsf(x[c][j]));
            }
        }
    }
    float amax = blockReduceMax(local_max);
    if (threadIdx.x == 0) {
        amax = fmaxf(amax, eps);
        smem_amax = amax;
        scale[row] = __fdiv_rn(amax, kMax);
    }
    __syncthreads();
    const float inv = __fdiv_rn(kMax, smem_amax);
#pragma unroll
    for (int c = 0; c < VecsPerThread; ++c) {
        const int i = threadIdx.x + c * blockDim.x;
        if (i < vec_count) {
            storeRowVec<OutT, VecSize>(row_output, i, x[c], inv);
        }
    }
}

// Fallback for any width: one CTA per row, two passes over global memory (the
// second from L1/L2).  Serves unaligned rows and rows too wide to hold.
template <typename T, typename OutT, int VecSize, bool kSmooth>
__global__ void quantizePerTokenKernel(const T* __restrict__ input,
                                       const float* __restrict__ smooth_inv,
                                       OutT* __restrict__ output, float* __restrict__ scale,
                                       int hidden_size, float eps) {
    constexpr float kMax = QuantTraits<OutT>::kMax;
    const int64_t row = blockIdx.x;
    const T* row_input = input + row * hidden_size;
    OutT* row_output = output + row * hidden_size;
    const int vec_count = hidden_size / VecSize;

    __shared__ float smem_amax;

    float local_max = 0.0f;
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        float x[VecSize];
        loadRowVec<T, VecSize, kSmooth>(row_input, smooth_inv, i, x);
#pragma unroll
        for (int j = 0; j < VecSize; ++j) {
            local_max = fmaxf(local_max, fabsf(x[j]));
        }
    }
    float amax = blockReduceMax(local_max);
    if (threadIdx.x == 0) {
        amax = fmaxf(amax, eps);
        smem_amax = amax;
        scale[row] = __fdiv_rn(amax, kMax);
    }
    __syncthreads();
    const float inv = __fdiv_rn(kMax, smem_amax);

    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        float x[VecSize];
        loadRowVec<T, VecSize, kSmooth>(row_input, smooth_inv, i, x);
        storeRowVec<OutT, VecSize>(row_output, i, x, inv);
    }
}

// Threads per CTA: one warp per 8 vectors' worth of work, at least one warp,
// at most 1024 — a 256-wide row is one warp, a 2048-wide row eight.
inline int quantizeThreads(int vec_count) {
    int threads = ((vec_count + 31) / 32) * 32;
    threads = threads < 32 ? 32 : threads;
    return threads > 1024 ? 1024 : threads;
}

constexpr int kWarpRowsPerBlock = 8;
constexpr int kBlockRowThreads = 256;

template <typename T, typename OutT, int VecsPerLane, bool kSmooth>
void launchWarpRows(const T* input, const float* smooth_inv, OutT* output, float* scale,
                    int64_t num_rows, int hidden_size, float eps, cudaStream_t stream) {
    dim3 block(kWarpRowsPerBlock * WARP_SIZE);
    dim3 grid(static_cast<unsigned int>((num_rows + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock));
    quantizePerTokenWarpKernel<T, OutT, 8, VecsPerLane, kSmooth><<<grid, block, 0, stream>>>(
        input, smooth_inv, output, scale, num_rows, hidden_size, eps);
}

template <typename T, typename OutT, int VecsPerThread, bool kSmooth>
void launchBlockRows(const T* input, const float* smooth_inv, OutT* output, float* scale,
                     int64_t num_rows, int hidden_size, float eps, cudaStream_t stream) {
    dim3 block(kBlockRowThreads);
    dim3 grid(static_cast<unsigned int>(num_rows));
    quantizePerTokenBlockKernel<T, OutT, 8, VecsPerThread, kSmooth>
        <<<grid, block, 0, stream>>>(input, smooth_inv, output, scale, hidden_size, eps);
}

// Register-resident dispatch for 8-aligned rows: a warp per row up to 1024
// columns, a 256-thread CTA per row up to 16384.  Returns false past that.
template <typename T, typename OutT, bool kSmooth>
bool launchResident(const T* input, const float* smooth_inv, OutT* output, float* scale,
                    int64_t num_rows, int hidden_size, float eps, cudaStream_t stream) {
    const int vec_count = hidden_size / 8;
    if (vec_count <= WARP_SIZE) {
        launchWarpRows<T, OutT, 1, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                            hidden_size, eps, stream);
    } else if (vec_count <= 2 * WARP_SIZE) {
        launchWarpRows<T, OutT, 2, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                            hidden_size, eps, stream);
    } else if (vec_count <= 4 * WARP_SIZE) {
        launchWarpRows<T, OutT, 4, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                            hidden_size, eps, stream);
    } else if (vec_count <= kBlockRowThreads) {
        launchBlockRows<T, OutT, 1, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                             hidden_size, eps, stream);
    } else if (vec_count <= 2 * kBlockRowThreads) {
        launchBlockRows<T, OutT, 2, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                             hidden_size, eps, stream);
    } else if (vec_count <= 4 * kBlockRowThreads) {
        launchBlockRows<T, OutT, 4, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                             hidden_size, eps, stream);
    } else if (vec_count <= 8 * kBlockRowThreads) {
        launchBlockRows<T, OutT, 8, kSmooth>(input, smooth_inv, output, scale, num_rows,
                                             hidden_size, eps, stream);
    } else {
        return false;
    }
    return true;
}

template <typename T, typename OutT>
cudaError_t QuantizePerToken(const T* input, const float* smooth_inv, OutT* output, float* scale,
                             int64_t num_rows, int hidden_size, float eps, cudaStream_t stream) {
    if (num_rows == 0) {
        return cudaSuccess;
    }
    // The 8-wide path loads 16 bytes of input, stores 8 bytes of output and
    // reads the smoother 16 bytes at a time (``loadMul8``).
    const bool vec8 = hidden_size % 8 == 0 && reinterpret_cast<uintptr_t>(input) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(output) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(smooth_inv) % 16 == 0;
    dim3 grid(static_cast<unsigned int>(num_rows));
    if (vec8) {
        const bool resident =
            smooth_inv != nullptr
                ? launchResident<T, OutT, true>(input, smooth_inv, output, scale, num_rows,
                                                hidden_size, eps, stream)
                : launchResident<T, OutT, false>(input, smooth_inv, output, scale, num_rows,
                                                 hidden_size, eps, stream);
        if (resident) {
            return cudaGetLastError();
        }
        dim3 block(quantizeThreads(hidden_size / 8));
        if (smooth_inv != nullptr) {
            quantizePerTokenKernel<T, OutT, 8, true>
                <<<grid, block, 0, stream>>>(input, smooth_inv, output, scale, hidden_size, eps);
        } else {
            quantizePerTokenKernel<T, OutT, 8, false>
                <<<grid, block, 0, stream>>>(input, smooth_inv, output, scale, hidden_size, eps);
        }
    } else {
        dim3 block(quantizeThreads(hidden_size));
        if (smooth_inv != nullptr) {
            quantizePerTokenKernel<T, OutT, 1, true>
                <<<grid, block, 0, stream>>>(input, smooth_inv, output, scale, hidden_size, eps);
        } else {
            quantizePerTokenKernel<T, OutT, 1, false>
                <<<grid, block, 0, stream>>>(input, smooth_inv, output, scale, hidden_size, eps);
        }
    }
    return cudaGetLastError();
}

// =============================================================================
// Static (calibrated) 8-bit quantization
//
//     q_j = int8: clamp(rne(f32(x_j) * mul[j % K]), -127, 127)
//           fp8:  e4m3_rne_satfinite(f32(x_j) * mul[j % K])
//
// ``mul`` is the per-channel multiplier ``smooth_inv * (1 / input_scale)``
// (``oasr.functionals.quant.static_multiplier``), computed once when the layer is
// bound, so a static layer's quantize is one multiply per element: no amax, no
// division.  The same expression the 8-bit-output GEMM epilogue evaluates
// (``MulRintClampInt8`` / ``MulSatFp8``), so the fused and unfused paths agree bit
// for bit.
// =============================================================================

// Thread ``(x, y)`` of the grid owns one column -- a vector of ``VecSize``
// channels -- and walks the rows: its multipliers are loaded once, and no
// per-element division or modulo recovers the channel.  A warp spans 32
// consecutive column vectors of one row (512 contiguous bytes of fp16 input on
// the 8-wide path).
template <typename T, typename OutT, int VecSize>
__global__ void quantizeStaticKernel(const T* __restrict__ input, const float* __restrict__ mul,
                                     OutT* __restrict__ output, int64_t num_rows,
                                     int vecs_per_row) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vecs_per_row) {
        return;
    }
    float m[VecSize];
    if constexpr (VecSize == 8) {
        loadMul8(mul + col * VecSize, m);
    } else {
#pragma unroll
        for (int j = 0; j < VecSize; ++j) {
            m[j] = mul[col * VecSize + j];
        }
    }
    const int64_t row_stride = static_cast<int64_t>(gridDim.y) * blockDim.y;
    const int64_t hidden = static_cast<int64_t>(vecs_per_row) * VecSize;
    for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; r < num_rows;
         r += row_stride) {
        const int64_t off = r * hidden + static_cast<int64_t>(col) * VecSize;
        oasr::Vec<T, VecSize> x;
        if constexpr (VecSize == 1) {
            x[0] = input[off];
        } else {
            x.load(input + off);
        }
        OutT q[VecSize];
#pragma unroll
        for (int j = 0; j < VecSize; ++j) {
            q[j] = QuantTraits<OutT>::quantize(static_cast<float>(x[j]), m[j]);
        }
        if constexpr (VecSize == 8) {
            *reinterpret_cast<int2*>(output + off) = *reinterpret_cast<int2*>(q);
        } else {
#pragma unroll
            for (int j = 0; j < VecSize; ++j) {
                output[off + j] = q[j];
            }
        }
    }
}

template <typename T, typename OutT>
cudaError_t QuantizeStatic(const T* input, const float* mul, OutT* output, int64_t num_rows,
                           int hidden_size, cudaStream_t stream) {
    if (num_rows == 0 || hidden_size == 0) {
        return cudaSuccess;
    }
    const bool vec8 = hidden_size % 8 == 0 && reinterpret_cast<uintptr_t>(input) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(output) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(mul) % 16 == 0;
    const int vecs_per_row = vec8 ? hidden_size / 8 : hidden_size;
    // 32 columns x 8 rows per CTA.  Enough CTAs to fill the device a few times
    // over (``kMaxBlocks``); each thread's row loop takes the rest.
    constexpr int kCols = 32;
    constexpr int kRows = 8;
    constexpr int64_t kMaxBlocks = 4096;
    const int64_t grid_x = (vecs_per_row + kCols - 1) / kCols;
    const int64_t want_y = (num_rows + kRows - 1) / kRows;
    const int64_t cap_y = std::max<int64_t>(1, std::min<int64_t>(65535, kMaxBlocks / grid_x));
    const dim3 grid(static_cast<unsigned int>(grid_x),
                    static_cast<unsigned int>(std::min<int64_t>(want_y, cap_y)));
    const dim3 block(kCols, kRows);
    if (vec8) {
        quantizeStaticKernel<T, OutT, 8>
            <<<grid, block, 0, stream>>>(input, mul, output, num_rows, vecs_per_row);
    } else {
        quantizeStaticKernel<T, OutT, 1>
            <<<grid, block, 0, stream>>>(input, mul, output, num_rows, vecs_per_row);
    }
    return cudaGetLastError();
}

}  // namespace quant
}  // namespace oasr
