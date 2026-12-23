// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Direct NHWC grouped/depthwise Conv2D kernels.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <oasr/common/math.h>

namespace oasr {
namespace conv {

namespace detail {

template <typename Activation>
__device__ __forceinline__ float groupedConv2dActivate(float value) {
    return Activation{}(value);
}

// The input rows image `n` has: the ones at or past them read as zero, like the
// padding below the image, and are skipped the same way.  Null `lengths`: all `H`.
__device__ __forceinline__ int conv2dValidRows(const int* lengths, int n, int H) {
    return lengths == nullptr ? H : min(H, lengths[n]);
}

// True depthwise convolution (K == IC == groups) is the hot path in both
// Zipformer and Nemotron.  Threads span channels, which makes every NHWC
// activation access coalesced.  A block computes QTile adjacent output columns
// so every filter tap loaded by a thread is reused QTile times.
template <typename T, typename Activation, int KernelH, int KernelW, int QTile>
__global__ void depthwiseConv2dKernel(const T* __restrict__ input, const T* __restrict__ filter,
                                      const T* __restrict__ bias, T* __restrict__ output, int N,
                                      int H, int W, int channels, int R, int S, int P, int Q,
                                      int pad_h, int pad_w, int stride_h, int stride_w,
                                      int dilation_h, int dilation_w,
                                      const int* __restrict__ lengths) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels)
        return;

    int q0 = blockIdx.y * QTile;
    int np = blockIdx.z;
    int n = np / P;
    int p = np - n * P;
    if (n >= N || p >= P || q0 >= Q)
        return;

    // Images are offset in 64 bits -- past 2^31 elements the whole-tensor int
    // offset wrapped to an illegal address -- and positions inside one image in
    // 32 (the launcher refuses an image that would not fit).
    const T* input_n = input + static_cast<int64_t>(n) * H * W * channels;
    T* output_n = output + static_cast<int64_t>(n) * P * Q * channels;

    float bias_value = bias == nullptr ? 0.0f : static_cast<float>(bias[channel]);
    float acc[QTile];
#pragma unroll
    for (int q_it = 0; q_it < QTile; ++q_it) {
        acc[q_it] = bias_value;
    }
    int input_h0 = p * stride_h - pad_h;
    int valid_h = conv2dValidRows(lengths, n, H);

    int r_end = KernelH == 0 ? R : KernelH;
    int s_end = KernelW == 0 ? S : KernelW;
#pragma unroll
    for (int r = 0; r < r_end; ++r) {
        int h = input_h0 + r * dilation_h;
        if (h < 0 || h >= valid_h)
            continue;
#pragma unroll
        for (int s = 0; s < s_end; ++s) {
            int tap = r * S + s;
            float weight = static_cast<float>(filter[channel * R * S + tap]);
#pragma unroll
            for (int q_it = 0; q_it < QTile; ++q_it) {
                int q = q0 + q_it;
                int w = q * stride_w - pad_w + s * dilation_w;
                if (q < Q && w >= 0 && w < W) {
                    int input_offset = (h * W + w) * channels + channel;
                    acc[q_it] = fmaf(static_cast<float>(input_n[input_offset]), weight, acc[q_it]);
                }
            }
        }
    }

#pragma unroll
    for (int q_it = 0; q_it < QTile; ++q_it) {
        int q = q0 + q_it;
        if (q < Q) {
            int output_offset = (p * Q + q) * channels + channel;
            output_n[output_offset] = static_cast<T>(groupedConv2dActivate<Activation>(acc[q_it]));
        }
    }
}

// Shared-memory tiled depthwise convolution for the stride-1-in-width,
// undilated case (Zipformer's ConvNeXt 7x7).  The register-blocked kernel
// above reads every tap of every output from global memory: a 7x7 window is 49
// loads per output with only its QTile outputs of reuse, so on Zipformer's
// (64, 500, 19, 128) activation it measured 1.46 ms -- ~7x its memory bound --
// moving the window through L2 again for every output row.
//
// Here a block stages one input tile -- the (TP-1)*stride_h + R rows and
// 8*NQS + S - 1 columns its outputs read, for 32 channels -- in shared memory
// once.  A thread owns one (channel, output row) and a strip of 8 output
// columns; per filter row it reads the strip's 8 + S - 1 inputs into registers
// and applies all S taps from there, so each staged value is read S times from
// a register rather than S times from memory.
//
// Bit-identical to depthwiseConv2dKernel: every output accumulates its taps in
// the same (r, s) row-major fmaf order starting from the bias.  Taps that fall
// in the padding read a staged zero instead of being skipped, and
// fmaf(0, w, acc) == acc exactly.
template <int R, int S>
struct DepthwiseTile {
    static constexpr int kChannels = 32;  // one warp's lanes span channels
    static constexpr int kStrip = 8;      // output columns per thread
    static constexpr int kRows = 4;       // output rows per block (blockDim.y)
};

template <typename T, typename Activation, int R, int S>
__global__ void depthwiseConv2dTiledKernel(const T* __restrict__ input, const T* __restrict__ filter,
                                           const T* __restrict__ bias, T* __restrict__ output,
                                           int H, int W, int channels, int P, int Q, int pad_h,
                                           int pad_w, int stride_h, int q_tiles, int tile_rows,
                                           int tile_cols, bool vector_staging) {
    using Tile = DepthwiseTile<R, S>;
    constexpr int kC = Tile::kChannels;
    constexpr int kStrip = Tile::kStrip;
    extern __shared__ __align__(16) unsigned char depthwise_tile_smem[];
    T* tile = reinterpret_cast<T*>(depthwise_tile_smem);  // [tile_rows][tile_cols][kC]

    const int strips = blockDim.z;
    const int c_group = blockIdx.x / q_tiles;
    const int q0 = (blockIdx.x - c_group * q_tiles) * strips * kStrip;
    const int c0 = c_group * kC;
    const int p0 = blockIdx.y * blockDim.y;
    const int n = blockIdx.z;
    const int h0 = p0 * stride_h - pad_h;
    const int w0 = q0 - pad_w;

    // Stage the tile: positions x channels, zero outside the image.  Sixteen
    // bytes at a time when every channel run is whole and aligned -- the launcher
    // checks the base pointer and the channel count -- element by element
    // otherwise (and for a channel group that runs past the last channel).
    const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int nthreads = blockDim.x * blockDim.y * blockDim.z;
    const int64_t image = static_cast<int64_t>(n) * H * W;
    constexpr int kVec = 16 / sizeof(T);
    if (vector_staging && c0 + kC <= channels) {
        constexpr int kVecs = kC / kVec;
        for (int i = tid; i < tile_rows * tile_cols * kVecs; i += nthreads) {
            const int v = i % kVecs;
            const int pos = i / kVecs;
            const int col = pos % tile_cols;
            const int row = pos / tile_cols;
            const int h = h0 + row;
            const int w = w0 + col;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (h >= 0 && h < H && w >= 0 && w < W) {
                val = *reinterpret_cast<const uint4*>(
                    input + (image + static_cast<int64_t>(h) * W + w) * channels + c0 + v * kVec);
            }
            reinterpret_cast<uint4*>(tile)[i] = val;
        }
    } else {
        for (int i = tid; i < tile_rows * tile_cols * kC; i += nthreads) {
            const int c = i % kC;
            const int pos = i / kC;
            const int col = pos % tile_cols;
            const int row = pos / tile_cols;
            const int h = h0 + row;
            const int w = w0 + col;
            T v = static_cast<T>(0.0f);
            if (h >= 0 && h < H && w >= 0 && w < W && c0 + c < channels) {
                v = input[(image + static_cast<int64_t>(h) * W + w) * channels + c0 + c];
            }
            tile[i] = v;
        }
    }
    __syncthreads();

    const int c = c0 + threadIdx.x;
    const int p = p0 + threadIdx.y;
    if (c >= channels || p >= P) return;
    const int qs = q0 + threadIdx.z * kStrip;
    if (qs >= Q) return;

    float acc[kStrip];
    const float b = bias == nullptr ? 0.0f : static_cast<float>(bias[c]);
#pragma unroll
    for (int j = 0; j < kStrip; ++j) acc[j] = b;

    const T* wc = filter + static_cast<int64_t>(c) * R * S;
    const int col0 = threadIdx.z * kStrip;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const T* row = tile + ((threadIdx.y * stride_h + r) * tile_cols + col0) * kC + threadIdx.x;
        float x[kStrip + S - 1];
#pragma unroll
        for (int k = 0; k < kStrip + S - 1; ++k) x[k] = static_cast<float>(row[k * kC]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float wt = static_cast<float>(wc[r * S + s]);
#pragma unroll
            for (int j = 0; j < kStrip; ++j) acc[j] = fmaf(x[j + s], wt, acc[j]);
        }
    }

    T* out = output + ((static_cast<int64_t>(n) * P + p) * Q + qs) * channels + c;
#pragma unroll
    for (int j = 0; j < kStrip; ++j) {
        if (qs + j < Q) {
            out[static_cast<int64_t>(j) * channels] =
                static_cast<T>(groupedConv2dActivate<Activation>(acc[j]));
        }
    }
}

// Launch the tiled kernel; ``false`` when the shape is outside its envelope
// (the caller then takes the register-blocked kernel).
template <typename T, typename Activation, int R, int S>
bool launchDepthwiseConv2dTiled(const T* input, const T* filter, const T* bias, T* output, int N,
                                int H, int W, int channels, int P, int Q, int pad_h, int pad_w,
                                int stride_h, int stride_w, int dilation_h, int dilation_w,
                                cudaStream_t stream) {
    using Tile = DepthwiseTile<R, S>;
    if (stride_w != 1 || dilation_h != 1 || dilation_w != 1 || N > 65535) return false;
    const int strips = Q <= 8 ? 1 : (Q <= 16 ? 2 : (Q <= 24 ? 3 : 4));
    const int q_tiles = (Q + strips * Tile::kStrip - 1) / (strips * Tile::kStrip);
    const int tile_rows = (Tile::kRows - 1) * stride_h + R;
    const int tile_cols = strips * Tile::kStrip + S - 1;
    const size_t smem = static_cast<size_t>(tile_rows) * tile_cols * Tile::kChannels * sizeof(T);
    if (smem > 48 * 1024) return false;
    const int c_groups = (channels + Tile::kChannels - 1) / Tile::kChannels;
    const int p_tiles = (P + Tile::kRows - 1) / Tile::kRows;
    if (static_cast<int64_t>(c_groups) * q_tiles > 0x7fffffff || p_tiles > 65535) return false;
    dim3 block(Tile::kChannels, Tile::kRows, strips);
    dim3 grid(c_groups * q_tiles, p_tiles, N);
    const bool vector_staging = channels % (16 / static_cast<int>(sizeof(T))) == 0 &&
                                reinterpret_cast<uintptr_t>(input) % 16 == 0;
    depthwiseConv2dTiledKernel<T, Activation, R, S><<<grid, block, smem, stream>>>(
        input, filter, bias, output, H, W, channels, P, Q, pad_h, pad_w, stride_h, q_tiles,
        tile_rows, tile_cols, vector_staging);
    return true;
}

// Dense (groups == 1) convolution with a handful of input taps: the first
// layer of a subsampling stem, where a single input channel fans out to 256.
// Its output is the largest activation in the encoder (U2++ at 64 x 10 s:
// 653 MB, Nemotron's 1.07 GB) and its arithmetic is negligible (nine
// multiply-adds per output), so the kernel is bound by writing that output once.
// cuDNN's implicit GEMM ran it at 15 % of HBM bandwidth on H100 (1.28 ms over
// a 0.22 ms write), and CUTLASS's needs 8-aligned channels.
//
// A thread owns 8 adjacent output channels -- one 16-byte store -- and keeps
// their taps in registers (`kMaxTaps` x 8 floats), so the loop over pixels
// reads nothing per output but the input window, which the threads sharing a
// pixel read at the same addresses.  Consecutive threads cover consecutive
// channel groups and then consecutive pixels, so a warp's stores are one
// contiguous run of the NHWC output.
//
// Bit-identical to groupedConv2dKernel at groups == 1: every output starts
// from its bias and accumulates the in-bounds taps in the same (r, s, c)
// row-major fmaf order, skipping the out-of-bounds ones.
struct SmallChannelConv2d {
    static constexpr int kMaxTaps = 9;  // IC * R * S: a 3x3 over one channel
    static constexpr int kVec = 8;      // output channels per thread (16 bytes)
    static constexpr int kThreads = 256;
    static constexpr int kMaxBlocks = 4096;  // grid-stride beyond: taps load once per thread
};

template <typename T, typename Activation>
__global__ void smallChannelConv2dKernel(const T* __restrict__ input, const T* __restrict__ filter,
                                         const T* __restrict__ bias, T* __restrict__ output,
                                         int H, int W, int IC, int K, int R, int S, int P, int Q,
                                         int pad_h, int pad_w, int stride_h, int stride_w,
                                         int dilation_h, int dilation_w, uint32_t num_pixels) {
    using Cfg = SmallChannelConv2d;
    constexpr int kTaps = Cfg::kMaxTaps;
    constexpr int kVec = Cfg::kVec;
    const int taps = IC * R * S;
    const int c0 = threadIdx.x * kVec;

    // The thread's taps and their window offsets, once.
    float wt[kTaps][kVec];
    int tap_dh[kTaps], tap_dw[kTaps], tap_c[kTaps];
#pragma unroll
    for (int t = 0; t < kTaps; ++t) {
        const int c = t < taps ? t % IC : 0;
        const int rs = t < taps ? t / IC : 0;
        tap_c[t] = c;
        tap_dh[t] = (rs / S) * dilation_h;
        tap_dw[t] = (rs % S) * dilation_w;
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            wt[t][v] = t < taps ? static_cast<float>(filter[(c0 + v) * taps + t]) : 0.0f;
        }
    }
    float b[kVec];
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
        b[v] = bias == nullptr ? 0.0f : static_cast<float>(bias[c0 + v]);
    }

    const uint32_t step = gridDim.x * blockDim.y;
    for (uint32_t pix = blockIdx.x * blockDim.y + threadIdx.y; pix < num_pixels; pix += step) {
        const uint32_t q = pix % Q;
        const uint32_t np = pix / Q;
        const uint32_t p = np % P;
        const uint32_t n = np / P;
        const T* input_n = input + static_cast<int64_t>(n) * H * W * IC;
        const int h0 = static_cast<int>(p) * stride_h - pad_h;
        const int w0 = static_cast<int>(q) * stride_w - pad_w;

        float acc[kVec];
#pragma unroll
        for (int v = 0; v < kVec; ++v) acc[v] = b[v];
#pragma unroll
        for (int t = 0; t < kTaps; ++t) {
            const int h = h0 + tap_dh[t];
            const int w = w0 + tap_dw[t];
            if (t < taps && h >= 0 && h < H && w >= 0 && w < W) {
                const float x = static_cast<float>(input_n[(h * W + w) * IC + tap_c[t]]);
#pragma unroll
                for (int v = 0; v < kVec; ++v) acc[v] = fmaf(x, wt[t][v], acc[v]);
            }
        }

        alignas(16) T vals[kVec];
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            vals[v] = static_cast<T>(groupedConv2dActivate<Activation>(acc[v]));
        }
        *reinterpret_cast<uint4*>(output + static_cast<int64_t>(pix) * K + c0) =
            *reinterpret_cast<const uint4*>(vals);
    }
}

// The one-channel 3x3 stem every in-tree subsampling front end opens with
// (U2++ / WeNet, Nemotron, Zipformer).  smallChannelConv2dKernel's schedule --
// each tap's window offsets in registers, a global load per tap and a pixel
// divmod per output -- takes 149 registers, so one 256-thread CTA fits an SM
// and its eight warps cannot keep the stores in flight: 0.12-0.6 TB/s on H100,
// where writing the output is the whole cost.  Here the window is compile-time,
// the input rows a tile of output rows reads sit in shared memory (as float),
// and a CTA loads its threads' taps once and then walks tiles grid-stride, so
// two CTAs fit an SM (117 registers).  What then bounds it is instructions per
// byte stored, so a pixel whose window lies inside the image -- all of them at
// U2++'s zero padding -- takes a path with no per-tap bounds test, and pixel
// coordinates are stepped, not divided out: nine shared-memory loads, 72 FMAs
// and one 16-byte store per thread and pixel.  Measured on H100, fp16, against
// cuDNN: U2++'s stem 0.29-0.32x at 4-64 rows of 8.3 s (1.5-1.8 TB/s),
// Nemotron's 0.31x, Zipformer's 1 -> 8 0.22x (113 us at 64 x 10 s, where the
// schedule above took 206).  Four channels per thread (half the registers,
// twice the CTAs) was slower: occupancy was not what it lacked.
//
// Bit-identical to smallChannelConv2dKernel (and so to groupedConv2dKernel):
// the same nine taps from the bias, in the same (r, s) row-major fmaf order,
// out-of-bounds taps skipped rather than read as zero.
struct SmallChannelConv2d3x3 {
    static constexpr int kR = 3;
    static constexpr int kS = 3;
    static constexpr int kTaps = kR * kS;
    static constexpr int kVec = SmallChannelConv2d::kVec;
    static constexpr int kThreads = SmallChannelConv2d::kThreads;
    static constexpr int kMinBlocksPerSm = 2;
    // Pixel visits per thread per tile: what a tile's two barriers and its
    // patch load are spread over.
    static constexpr int kVisitsPerTile = 16;
    static constexpr int kMaxPatchBytes = 48 * 1024;  // no opt-in needed

    // Input rows a tile of `rows` output rows reads.
    __host__ __device__ static int patchRows(int rows, int stride_h, int dilation_h) {
        return (rows - 1) * stride_h + (kR - 1) * dilation_h + 1;
    }
};

template <typename T, typename Activation>
__global__ __launch_bounds__(SmallChannelConv2d3x3::kThreads,
                             SmallChannelConv2d3x3::kMinBlocksPerSm) void
smallChannelConv2d3x3Kernel(const T* __restrict__ input, const T* __restrict__ filter,
                            const T* __restrict__ bias, T* __restrict__ output, int H, int W,
                            int K, int P, int Q, int pad_h, int pad_w, int stride_h, int stride_w,
                            int dilation_h, int dilation_w, int rows_per_tile,
                            int tiles_per_image, int num_tiles) {
    using Cfg = SmallChannelConv2d3x3;
    constexpr int kVec = Cfg::kVec;
    extern __shared__ float patch[];
    const int c0 = threadIdx.x * kVec;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    // The thread's taps (KRSC with C == 1: tap t of channel k is filter[k * 9 + t]), once.
    float wt[Cfg::kTaps][kVec];
#pragma unroll
    for (int t = 0; t < Cfg::kTaps; ++t) {
#pragma unroll
        for (int v = 0; v < kVec; ++v) {
            wt[t][v] = static_cast<float>(filter[(c0 + v) * Cfg::kTaps + t]);
        }
    }
    float b[kVec];
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
        b[v] = bias == nullptr ? 0.0f : static_cast<float>(bias[c0 + v]);
    }

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int n = tile / tiles_per_image;
        const int p0 = (tile - n * tiles_per_image) * rows_per_tile;
        const int rows = min(rows_per_tile, P - p0);
        const int h_begin = p0 * stride_h - pad_h;
        const int patch_len = Cfg::patchRows(rows, stride_h, dilation_h) * W;
        const T* input_n = input + static_cast<int64_t>(n) * H * W;

        __syncthreads();  // the previous tile's readers are done with the patch
        for (int i = tid; i < patch_len; i += nthreads) {
            const int hr = i / W;
            const int h = h_begin + hr;
            patch[i] = (h >= 0 && h < H) ? static_cast<float>(input_n[h * W + (i - hr * W)])
                                         : 0.0f;
        }
        __syncthreads();

        T* output_tile = output + (static_cast<int64_t>(n) * P + p0) * Q * K;
        const int pixels = rows * Q;
        // (pr, q) of pixel i, stepped rather than divided out: lanes may exceed Q.
        int pr = threadIdx.y / Q;
        int q = threadIdx.y - pr * Q;
        const int lane_rows = blockDim.y / Q;
        const int lane_cols = blockDim.y - lane_rows * Q;
        for (int i = threadIdx.y; i < pixels; i += blockDim.y) {
            const int hl = pr * stride_h;  // patch row of tap r = 0
            const int h0 = h_begin + hl;
            const int w0 = q * stride_w - pad_w;

            float acc[kVec];
#pragma unroll
            for (int v = 0; v < kVec; ++v) acc[v] = b[v];
            if (h0 >= 0 && h0 + (Cfg::kR - 1) * dilation_h < H && w0 >= 0 &&
                w0 + (Cfg::kS - 1) * dilation_w < W) {
                // The whole window is inside the image: no tap to skip.
                const float* window = patch + hl * W + w0;
#pragma unroll
                for (int r = 0; r < Cfg::kR; ++r) {
#pragma unroll
                    for (int s = 0; s < Cfg::kS; ++s) {
                        const float x = window[r * dilation_h * W + s * dilation_w];
#pragma unroll
                        for (int v = 0; v < kVec; ++v)
                            acc[v] = fmaf(x, wt[r * Cfg::kS + s][v], acc[v]);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < Cfg::kR; ++r) {
                    const int h = h0 + r * dilation_h;
                    const float* patch_row = patch + (hl + r * dilation_h) * W;
#pragma unroll
                    for (int s = 0; s < Cfg::kS; ++s) {
                        const int w = w0 + s * dilation_w;
                        if (h >= 0 && h < H && w >= 0 && w < W) {
                            const float x = patch_row[w];
#pragma unroll
                            for (int v = 0; v < kVec; ++v)
                                acc[v] = fmaf(x, wt[r * Cfg::kS + s][v], acc[v]);
                        }
                    }
                }
            }

            alignas(16) T vals[kVec];
#pragma unroll
            for (int v = 0; v < kVec; ++v) {
                vals[v] = static_cast<T>(groupedConv2dActivate<Activation>(acc[v]));
            }
            *reinterpret_cast<uint4*>(output_tile + static_cast<int64_t>(i) * K + c0) =
                *reinterpret_cast<const uint4*>(vals);
            pr += lane_rows;
            q += lane_cols;
            if (q >= Q) {
                q -= Q;
                ++pr;
            }
        }
    }
}

// Rows per tile for smallChannelConv2d3x3Kernel, or 0 when even one output row's
// input does not fit the shared-memory patch.
inline int smallChannelConv2d3x3RowsPerTile(int K, int P, int Q, int W, int stride_h,
                                            int dilation_h) {
    using Cfg = SmallChannelConv2d3x3;
    const int lanes = Cfg::kThreads / (K / Cfg::kVec);
    int rows = (Cfg::kVisitsPerTile * lanes + Q - 1) / Q;
    rows = rows < P ? rows : P;
    while (rows > 0 && static_cast<int64_t>(Cfg::patchRows(rows, stride_h, dilation_h)) * W *
                               static_cast<int64_t>(sizeof(float)) >
                           Cfg::kMaxPatchBytes) {
        --rows;
    }
    return rows;
}

// Whether smallChannelConv2dKernel serves this problem.  The Python dispatch
// asks the same question (`oasr.functionals.conv._small_channel_eligible`).
template <typename T>
inline bool smallChannelConv2dServes(const T* output, int N, int IC, int K, int R, int S, int P,
                                     int Q, int groups) {
    using Cfg = SmallChannelConv2d;
    static_assert(sizeof(T) * Cfg::kVec == 16, "one 16-byte store per thread");
    const int64_t pixels = static_cast<int64_t>(N) * P * Q;
    return groups == 1 && IC * R * S <= Cfg::kMaxTaps && K % Cfg::kVec == 0 &&
           K / Cfg::kVec <= Cfg::kThreads && reinterpret_cast<uintptr_t>(output) % 16 == 0 &&
           pixels > 0 && pixels <= 0x7fffffff;
}

template <typename T, typename Activation>
cudaError_t launchSmallChannelConv2d(const T* input, const T* filter, const T* bias, T* output,
                                     int N, int H, int W, int IC, int K, int R, int S, int P,
                                     int Q, int pad_h, int pad_w, int stride_h, int stride_w,
                                     int dilation_h, int dilation_w, cudaStream_t stream) {
    using Cfg = SmallChannelConv2d;
    const int groups_per_pixel = K / Cfg::kVec;
    const int pixels_per_block = Cfg::kThreads / groups_per_pixel;
    if (IC == 1 && R == SmallChannelConv2d3x3::kR && S == SmallChannelConv2d3x3::kS) {
        const int rows = smallChannelConv2d3x3RowsPerTile(K, P, Q, W, stride_h, dilation_h);
        const int tiles_per_image = rows > 0 ? (P + rows - 1) / rows : 0;
        const int64_t num_tiles = static_cast<int64_t>(N) * tiles_per_image;
        if (rows > 0 && num_tiles <= 0x7fffffff) {
            int device = 0;
            int sms = 0;
            cudaError_t err = cudaGetDevice(&device);
            if (err == cudaSuccess)
                err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
            if (err != cudaSuccess)
                return err;
            const int64_t resident =
                static_cast<int64_t>(sms) * SmallChannelConv2d3x3::kMinBlocksPerSm;
            const int grid = static_cast<int>(num_tiles < resident ? num_tiles : resident);
            const size_t smem = static_cast<size_t>(SmallChannelConv2d3x3::patchRows(
                                    rows, stride_h, dilation_h)) *
                                W * sizeof(float);
            smallChannelConv2d3x3Kernel<T, Activation>
                <<<grid, dim3(groups_per_pixel, pixels_per_block), smem, stream>>>(
                    input, filter, bias, output, H, W, K, P, Q, pad_h, pad_w, stride_h, stride_w,
                    dilation_h, dilation_w, rows, tiles_per_image, static_cast<int>(num_tiles));
            return cudaGetLastError();
        }
    }
    const uint32_t pixels = static_cast<uint32_t>(static_cast<int64_t>(N) * P * Q);
    const int64_t blocks = (static_cast<int64_t>(pixels) + pixels_per_block - 1) / pixels_per_block;
    dim3 block(groups_per_pixel, pixels_per_block);
    dim3 grid(static_cast<unsigned>(blocks < Cfg::kMaxBlocks ? blocks : Cfg::kMaxBlocks));
    smallChannelConv2dKernel<T, Activation><<<grid, block, 0, stream>>>(
        input, filter, bias, output, H, W, IC, K, R, S, P, Q, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, pixels);
    return cudaGetLastError();
}

// General grouped convolution.  Each output element belongs to one output
// channel, whose group selects the contiguous input-channel slice it reduces.
// This is primarily the correctness/general-coverage path; true depthwise
// traffic takes the packed specialization above.
template <typename T, typename Activation, int KernelH, int KernelW>
__global__ void groupedConv2dKernel(const T* __restrict__ input, const T* __restrict__ filter,
                                    const T* __restrict__ bias, T* __restrict__ output, int N,
                                    int H, int W, int IC, int K, int R, int S, int P, int Q,
                                    int pad_h, int pad_w, int stride_h, int stride_w,
                                    int dilation_h, int dilation_w, int groups,
                                    int64_t num_outputs, const int* __restrict__ lengths) {
    int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= num_outputs)
        return;

    int out_channel = linear % K;
    int64_t position = linear / K;
    int q = position % Q;
    position /= Q;
    int p = position % P;
    int n = position / P;
    // As in depthwiseConv2dKernel: images in 64 bits, positions within one in 32.
    const T* input_n = input + static_cast<int64_t>(n) * H * W * IC;

    int in_channels_per_group = IC / groups;
    int out_channels_per_group = K / groups;
    int group = out_channel / out_channels_per_group;
    int input_channel0 = group * in_channels_per_group;
    int input_h0 = p * stride_h - pad_h;
    int input_w0 = q * stride_w - pad_w;
    int valid_h = conv2dValidRows(lengths, n, H);
    float acc = bias == nullptr ? 0.0f : static_cast<float>(bias[out_channel]);

    int r_end = KernelH == 0 ? R : KernelH;
    int s_end = KernelW == 0 ? S : KernelW;
#pragma unroll
    for (int r = 0; r < r_end; ++r) {
        int h = input_h0 + r * dilation_h;
        if (h < 0 || h >= valid_h)
            continue;
#pragma unroll
        for (int s = 0; s < s_end; ++s) {
            int w = input_w0 + s * dilation_w;
            if (w < 0 || w >= W)
                continue;
            int input_base = (h * W + w) * IC + input_channel0;
            int filter_base = ((out_channel * R + r) * S + s) * in_channels_per_group;
            for (int c = 0; c < in_channels_per_group; ++c) {
                acc = fmaf(static_cast<float>(input_n[input_base + c]),
                           static_cast<float>(filter[filter_base + c]), acc);
            }
        }
    }
    output[linear] = static_cast<T>(groupedConv2dActivate<Activation>(acc));
}

// `pad_h` / `pad_w` lead the image and the `_end` ones trail it; a kernel needs only
// the leading ones, the output extent covering the rest.  `lengths` (nullable) is
// each image's valid height: the register-blocked depthwise and the general kernel
// take it, and a call carrying it goes to them.
template <typename T, typename Activation, int KernelH, int KernelW>
cudaError_t launchGroupedConv2d(const T* input, const T* filter, const T* bias, T* output, int N,
                                int H, int W, int IC, int K, int R, int S, int pad_h, int pad_w,
                                int pad_h_end, int pad_w_end, int stride_h, int stride_w,
                                int dilation_h, int dilation_w, int groups, const int* lengths,
                                cudaStream_t stream) {
    int P = (H + pad_h + pad_h_end - dilation_h * (R - 1) - 1) / stride_h + 1;
    int Q = (W + pad_w + pad_w_end - dilation_w * (S - 1) - 1) / stride_w + 1;

    if (lengths == nullptr && smallChannelConv2dServes(output, N, IC, K, R, S, P, Q, groups)) {
        return launchSmallChannelConv2d<T, Activation>(input, filter, bias, output, N, H, W, IC, K,
                                                       R, S, P, Q, pad_h, pad_w, stride_h,
                                                       stride_w, dilation_h, dilation_w, stream);
    }
    if constexpr (KernelH == 7 && KernelW == 7) {
        if (lengths == nullptr && groups == IC && K == IC &&
            launchDepthwiseConv2dTiled<T, Activation, 7, 7>(input, filter, bias, output, N, H, W,
                                                            IC, P, Q, pad_h, pad_w, stride_h,
                                                            stride_w, dilation_h, dilation_w,
                                                            stream)) {
            return cudaGetLastError();
        }
    }
    if (groups == IC && K == IC && N * P <= 65535) {
        int threads = IC <= 32 ? 32 : (IC <= 64 ? 64 : (IC <= 128 ? 128 : 256));
        constexpr int kQTile = KernelH == 3 && KernelW == 3 ? 4 : 2;
        dim3 grid((IC + threads - 1) / threads, (Q + kQTile - 1) / kQTile, N * P);
        depthwiseConv2dKernel<T, Activation, KernelH, KernelW, kQTile>
            <<<grid, threads, 0, stream>>>(input, filter, bias, output, N, H, W, IC, R, S, P, Q,
                                           pad_h, pad_w, stride_h, stride_w, dilation_h,
                                           dilation_w, lengths);
    } else {
        constexpr int kThreads = 256;
        int64_t num_outputs = static_cast<int64_t>(N) * P * Q * K;
        const int64_t blocks = (num_outputs + kThreads - 1) / kThreads;
        if (blocks > 0x7fffffff)
            return cudaErrorInvalidConfiguration;  // grid.x limit
        groupedConv2dKernel<T, Activation, KernelH, KernelW>
            <<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
                input, filter, bias, output, N, H, W, IC, K, R, S, P, Q, pad_h, pad_w, stride_h,
                stride_w, dilation_h, dilation_w, groups, num_outputs, lengths);
    }
    return cudaGetLastError();
}

}  // namespace detail

template <typename T, typename Activation = IdentityActivation>
cudaError_t GroupedConv2D(const T* input, const T* filter, const T* bias, T* output, int N, int H,
                          int W, int IC, int K, int R, int S, int pad_h, int pad_w,
                          int pad_h_end, int pad_w_end, int stride_h, int stride_w,
                          int dilation_h, int dilation_w, int groups, const int* lengths,
                          cudaStream_t stream) {
    if (R == 3 && S == 3) {
        return detail::launchGroupedConv2d<T, Activation, 3, 3>(
            input, filter, bias, output, N, H, W, IC, K, R, S, pad_h, pad_w, pad_h_end, pad_w_end,
            stride_h, stride_w, dilation_h, dilation_w, groups, lengths, stream);
    }
    if (R == 7 && S == 7) {
        return detail::launchGroupedConv2d<T, Activation, 7, 7>(
            input, filter, bias, output, N, H, W, IC, K, R, S, pad_h, pad_w, pad_h_end, pad_w_end,
            stride_h, stride_w, dilation_h, dilation_w, groups, lengths, stream);
    }
    return detail::launchGroupedConv2d<T, Activation, 0, 0>(
        input, filter, bias, output, N, H, W, IC, K, R, S, pad_h, pad_w, pad_h_end, pad_w_end,
        stride_h, stride_w, dilation_h, dilation_w, groups, lengths, stream);
}

}  // namespace conv
}  // namespace oasr
