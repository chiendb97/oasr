// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Pure CUDA conv1d kernels — no framework dependencies.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <oasr/common/math.h>
#include <oasr/common/types.h>
#include <oasr/common/utils.h>
#include <oasr/common/vec_dtypes.h>

namespace oasr {
namespace conv {

// =============================================================================
// Depthwise 1D Convolution Kernel
// =============================================================================

template <typename T, typename MaskT, int VecSize, bool FuseMask, bool AddInput>
__global__ void depthwiseConv1DKernel(
    const T* __restrict__ input,     // [batch, seq_len, channels]
    const T* __restrict__ weight,    // [kernel_size, channels]
    const T* __restrict__ bias,      // [channels] or nullptr
    const MaskT* __restrict__ mask,  // [batch, seq_len, 1] or nullptr
    T* __restrict__ output,          // [batch, out_len, channels]
    int batch_size, int seq_len, int channels, int kernel_size, int padding_left) {
    const int vec_id = threadIdx.x;  // which vector chunk [0, channels/VecSize)
    const int s_id = blockIdx.x;     // output sequence position
    const int b_id = blockIdx.y;     // batch index

    const int c_offset = vec_id * VecSize;  // starting channel for this thread

    int s_start = s_id - padding_left;
    int s_end = min(s_start + kernel_size, seq_len);
    s_start = max(s_start, 0);

    int k_start = max(padding_left - s_id, 0);

    // Rows are offset in 64 bits -- past 2^31 elements the int product wrapped
    // into another row's memory -- and positions inside one row in 32 (the
    // launcher refuses a row that would not fit).
    const int64_t row = static_cast<int64_t>(b_id) * seq_len;
    const T* input_base = input + row * channels + c_offset;
    const T* weight_base = weight + c_offset;

    // Accumulate in float for numerical stability
    float acc[VecSize];
#pragma unroll
    for (int v = 0; v < VecSize; v++) {
        acc[v] = 0.0f;
    }

    for (int i = s_start; i < s_end; i++) {
        Vec<T, VecSize> in_vec;
        in_vec.load(input_base + i * channels);

        Vec<T, VecSize> w_vec;
        w_vec.load(weight_base + (k_start + i - s_start) * channels);

#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            float in_value = static_cast<float>(in_vec[v]);
            if constexpr (FuseMask) {
                in_value *= static_cast<float>(mask[row + i]);
            }
            acc[v] += in_value * static_cast<float>(w_vec[v]);
        }
    }

    if (bias != nullptr) {
        Vec<T, VecSize> bias_vec;
        bias_vec.load(bias + c_offset);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] += static_cast<float>(bias_vec[v]);
        }
    }

    // Paraformer's FSMN memory block computes
    //   (depthwise(input * mask) + input * mask) * mask.
    // Specializing both flags at launch keeps the ordinary depthwise path free
    // of mask/residual branches while folding that whole expression into this
    // one kernel for the FSMN path.
    if constexpr (AddInput) {
        Vec<T, VecSize> input_vec;
        input_vec.load(input_base + s_id * channels);
        float input_scale = 1.0f;
        if constexpr (FuseMask) {
            input_scale = static_cast<float>(mask[row + s_id]);
        }
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] += static_cast<float>(input_vec[v]) * input_scale;
        }
    }

    if constexpr (FuseMask) {
        const float output_scale = static_cast<float>(mask[row + s_id]);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] *= output_scale;
        }
    }

    // Store result
    T* output_row = output + static_cast<int64_t>(b_id) * gridDim.x * channels;
    const int out_offset = s_id * channels + c_offset;
    Vec<T, VecSize> out_vec;
#pragma unroll
    for (int v = 0; v < VecSize; v++) {
        out_vec[v] = static_cast<T>(acc[v]);
    }
    out_vec.store(output_row + out_offset);
}

// =============================================================================
// Depthwise 1D Convolution over sequence-packed segments
// =============================================================================

// Segment `s` is rows [cu_seqlens[s], cu_seqlens[s + 1]) of one gapless
// [total, channels] tensor and is convolved as if it were alone: a tap before
// its first row reads `fill` (zero when nullptr), a tap past its last reads
// zero.  `fill` is a causal convolution's left context where that context is
// not zero: the Conformer pads its convolution module's *input*, so what the
// depthwise convolution sees before a segment is GLU(pointwise bias).
//
// Taps accumulate in the order depthwiseConv1DKernel's do over the same
// segment with `fill` rows prepended, and a fill tap is the same product, so
// the two agree bit for bit.
//
// Grid, without `seq_ids`: (max segment length, segments), and a block past
// its segment's end returns.  With `seq_ids` ([total], each row's segment):
// one block per row, which takes its segment from `seq_ids` -- a launch then
// has the rows as its only extent, so a CUDA graph captured at a row capacity
// runs no idle block per segment slot and position.  A row whose id names no
// segment, or one it does not lie in, is written as zero.
template <typename T, int VecSize>
__global__ void depthwiseConv1DVarlenKernel(
    const T* __restrict__ input,          // [total, channels]
    const T* __restrict__ weight,         // [kernel_size, channels]
    const T* __restrict__ bias,           // [channels] or nullptr
    const T* __restrict__ fill,           // [channels] or nullptr
    const int* __restrict__ cu_seqlens,   // [segments + 1]
    const int* __restrict__ seq_ids,      // [total] or nullptr
    T* __restrict__ output,               // [total, channels]
    int num_segs, int channels, int kernel_size, int padding_left) {
    const int c_offset = threadIdx.x * VecSize;
    int seg = blockIdx.y;
    int t = blockIdx.x;  // position within the segment
    if (seq_ids != nullptr) {
        const int row = blockIdx.x;
        seg = seq_ids[row];
        bool inside = seg >= 0 && seg < num_segs;
        if (inside) {
            t = row - cu_seqlens[seg];
            inside = t >= 0 && t < cu_seqlens[seg + 1] - cu_seqlens[seg];
        }
        if (!inside) {
            Vec<T, VecSize> zero_vec;
#pragma unroll
            for (int v = 0; v < VecSize; v++) {
                zero_vec[v] = static_cast<T>(0.0f);
            }
            zero_vec.store(output + static_cast<int64_t>(row) * channels + c_offset);
            return;
        }
    }
    const int start = cu_seqlens[seg];
    const int len = cu_seqlens[seg + 1] - start;
    if (t >= len) {
        return;
    }

    // Taps [0, k_start) fall before the segment; the rest read rows
    // [s_start, s_end) of it, and those past its end are skipped.
    int s_start = t - padding_left;
    const int s_end = min(s_start + kernel_size, len);
    const int k_start = min(max(-s_start, 0), kernel_size);
    s_start = max(s_start, 0);

    const T* input_base = input + static_cast<int64_t>(start) * channels + c_offset;
    const T* weight_base = weight + c_offset;

    float acc[VecSize];
#pragma unroll
    for (int v = 0; v < VecSize; v++) {
        acc[v] = 0.0f;
    }

    if (fill != nullptr && k_start > 0) {
        Vec<T, VecSize> fill_vec;
        fill_vec.load(fill + c_offset);
        for (int k = 0; k < k_start; k++) {
            Vec<T, VecSize> w_vec;
            w_vec.load(weight_base + k * channels);
#pragma unroll
            for (int v = 0; v < VecSize; v++) {
                acc[v] += static_cast<float>(fill_vec[v]) * static_cast<float>(w_vec[v]);
            }
        }
    }

    for (int i = s_start; i < s_end; i++) {
        Vec<T, VecSize> in_vec;
        in_vec.load(input_base + static_cast<int64_t>(i) * channels);

        Vec<T, VecSize> w_vec;
        w_vec.load(weight_base + (k_start + i - s_start) * channels);

#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] += static_cast<float>(in_vec[v]) * static_cast<float>(w_vec[v]);
        }
    }

    if (bias != nullptr) {
        Vec<T, VecSize> bias_vec;
        bias_vec.load(bias + c_offset);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] += static_cast<float>(bias_vec[v]);
        }
    }

    Vec<T, VecSize> out_vec;
#pragma unroll
    for (int v = 0; v < VecSize; v++) {
        out_vec[v] = static_cast<T>(acc[v]);
    }
    out_vec.store(output + static_cast<int64_t>(start + t) * channels + c_offset);
}

// =============================================================================
// Fused Depthwise 1D Convolution + SiLU Kernel
// =============================================================================

template <typename T, int VecSize>
__global__ void depthwiseConv1DSiluKernel(
    const T* __restrict__ input,   // [batch, seq_len, channels]
    const T* __restrict__ weight,  // [kernel_size, channels]
    const T* __restrict__ bias,    // [channels] or nullptr
    T* __restrict__ output,        // [batch, out_len, channels]
    int batch_size, int seq_len, int channels, int kernel_size, int padding_left) {
    const int vec_id = threadIdx.x;  // which vector chunk [0, channels/VecSize)
    const int s_id = blockIdx.x;     // output sequence position
    const int b_id = blockIdx.y;     // batch index

    const int c_offset = vec_id * VecSize;  // starting channel for this thread

    int s_start = s_id - padding_left;
    int s_end = min(s_start + kernel_size, seq_len);
    s_start = max(s_start, 0);

    int k_start = max(padding_left - s_id, 0);

    // Rows are offset in 64 bits -- past 2^31 elements the int product wrapped
    // into another row's memory -- and positions inside one row in 32 (the
    // launcher refuses a row that would not fit).
    const int64_t row = static_cast<int64_t>(b_id) * seq_len;
    const T* input_base = input + row * channels + c_offset;
    const T* weight_base = weight + c_offset;

    // Accumulate in float for numerical stability
    float acc[VecSize];
#pragma unroll
    for (int v = 0; v < VecSize; v++) {
        acc[v] = 0.0f;
    }

    for (int i = s_start; i < s_end; i++) {
        Vec<T, VecSize> in_vec;
        in_vec.load(input_base + i * channels);

        Vec<T, VecSize> w_vec;
        w_vec.load(weight_base + (k_start + i - s_start) * channels);

#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] += static_cast<float>(in_vec[v]) * static_cast<float>(w_vec[v]);
        }
    }

    if (bias != nullptr) {
        Vec<T, VecSize> bias_vec;
        bias_vec.load(bias + c_offset);
#pragma unroll
        for (int v = 0; v < VecSize; v++) {
            acc[v] += static_cast<float>(bias_vec[v]);
        }
    }

    for (int v = 0; v < VecSize; v++) {
        acc[v] = oasr::swish(acc[v]);
    }

    T* output_row = output + static_cast<int64_t>(b_id) * gridDim.x * channels;
    const int out_offset = s_id * channels + c_offset;
    Vec<T, VecSize> out_vec;
#pragma unroll
    for (int v = 0; v < VecSize; v++) {
        out_vec[v] = static_cast<T>(acc[v]);
    }
    out_vec.store(output_row + out_offset);
}

// =============================================================================
// Causal Conv1D with State Kernel
// =============================================================================

template <typename T>
__global__ void causalConv1DKernel(const T* __restrict__ input,  // [batch, chunk_len, channels]
                                   const T* __restrict__ state,  // [batch, kernel_size-1, channels]
                                   const T* __restrict__ weight,  // [channels, 1, kernel_size]
                                   const T* __restrict__ bias,    // [channels] or nullptr
                                   T* __restrict__ output,        // [batch, chunk_len, channels]
                                   int batch_size, int chunk_len, int channels, int kernel_size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_elements = static_cast<int64_t>(batch_size) * chunk_len * channels;

    if (idx >= total_elements)
        return;

    const int c = static_cast<int>(idx % channels);
    const int t = static_cast<int>((idx / channels) % chunk_len);
    const int64_t b = idx / (static_cast<int64_t>(channels) * chunk_len);

    const int state_len = kernel_size - 1;

    float sum = 0.0f;

    for (int k = 0; k < kernel_size; k++) {
        int input_pos = t - (kernel_size - 1) + k;
        float val;

        if (input_pos < 0) {
            int state_pos = state_len + input_pos;  // Maps -state_len to 0, etc.
            const int64_t state_idx = (b * state_len + state_pos) * channels + c;
            val = static_cast<float>(state[state_idx]);
        } else {
            const int64_t input_idx = (b * chunk_len + input_pos) * channels + c;
            val = static_cast<float>(input[input_idx]);
        }

        int weight_idx = c * kernel_size + k;
        sum += val * static_cast<float>(weight[weight_idx]);
    }

    if (bias != nullptr) {
        sum += static_cast<float>(bias[c]);
    }

    output[idx] = static_cast<T>(sum);
}

// The new state is the last `state_len` positions of [old state | chunk].
// One thread owns one (batch, channel) column and rewrites it in ascending
// position order.  A short chunk shifts the old state down -- position `s`
// takes position `s + chunk_len` -- and when every position had a thread of its
// own, whether a source was read before another thread overwrote it was up to
// the scheduler: under load, later positions came back copied into earlier
// ones.  In one thread, ascending order reads each source before anything
// writes over it.
template <typename T>
__global__ void updateConvStateKernel(const T* __restrict__ input,  // [batch, chunk_len, channels]
                                      T* __restrict__ state,        // [batch, state_len, channels]
                                      int batch_size, int chunk_len, int channels, int state_len) {
    const int64_t column = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= static_cast<int64_t>(batch_size) * channels)
        return;

    const int64_t b = column / channels;
    const int64_t c = column % channels;
    T* state_column = state + b * state_len * channels + c;
    const T* input_column = input + b * chunk_len * channels + c;

    // Positions [0, kept) come from the old state, the rest from the chunk.
    const int kept = state_len > chunk_len ? state_len - chunk_len : 0;
    for (int s = 0; s < kept; ++s) {
        state_column[static_cast<int64_t>(s) * channels] =
            state_column[static_cast<int64_t>(s + chunk_len) * channels];
    }
    for (int s = kept; s < state_len; ++s) {
        state_column[static_cast<int64_t>(s) * channels] =
            input_column[static_cast<int64_t>(chunk_len - state_len + s) * channels];
    }
}

// =============================================================================
// Typed Launchers — raw pointer interface, returns cudaError_t
// =============================================================================

/**
 * @brief Depthwise separable 1D convolution
 *
 * Efficient implementation for Conformer-style depthwise convolutions.
 * Each input channel is convolved with its own filter.
 * Takes the vectorized kernel when the channel count is a whole number of
 * vectors and every operand sits on a vector boundary, else the scalar one.
 *
 * @param input   Input [batch, seq_len, channels]
 * @param weight  Weight [kernel_size, channels]
 * @param bias    Optional bias [channels], nullptr to skip
 * @param mask    Optional multiplicative mask [batch, seq_len, 1]
 * @param output  Output [batch, out_len, channels]
 * @param batch_size  Batch dimension
 * @param seq_len     Sequence length
 * @param channels    Number of channels
 * @param kernel_size Convolution kernel size
 * @param padding_left  Zero padding before the sequence
 * @param padding_right Zero padding after the sequence
 * @param add_input     Add the (optionally masked) input before the output mask
 * @param stream      CUDA stream
 */
template <typename T, typename MaskT = T>
cudaError_t DepthwiseConv1D(const T* input, const T* weight, const T* bias, const MaskT* mask,
                            T* output, int batch_size, int seq_len, int channels, int kernel_size,
                            int padding_left, int padding_right, bool add_input,
                            cudaStream_t stream) {
    const int out_len = seq_len + padding_left + padding_right - kernel_size + 1;
    dim3 grid_size(out_len, batch_size);

    constexpr int kVecSize = VecTypeTrait<T>::VecSize;
    // Every operand but the mask, which is read one position at a time, is
    // accessed in vectors, so every base must sit on one.
    const bool aligned =
        oasr::isAligned<T, kVecSize>(input) && oasr::isAligned<T, kVecSize>(weight) &&
        oasr::isAligned<T, kVecSize>(output) &&
        (bias == nullptr || oasr::isAligned<T, kVecSize>(bias));

    // Mask and residual modes are compile-time specializations so existing
    // Conformer / Zipformer calls do not pay for Paraformer's fused FSMN
    // contract.
#define OASR_LAUNCH_DEPTHWISE(vec_size)                                                            \
    do {                                                                                           \
        dim3 block_size(channels / (vec_size));                                                    \
        if (mask != nullptr) {                                                                     \
            if (add_input) {                                                                       \
                depthwiseConv1DKernel<T, MaskT, (vec_size), true, true>                            \
                    <<<grid_size, block_size, 0, stream>>>(input, weight, bias, mask, output,      \
                                                           batch_size, seq_len, channels,          \
                                                           kernel_size, padding_left);             \
            } else {                                                                               \
                depthwiseConv1DKernel<T, MaskT, (vec_size), true, false>                           \
                    <<<grid_size, block_size, 0, stream>>>(input, weight, bias, mask, output,      \
                                                           batch_size, seq_len, channels,          \
                                                           kernel_size, padding_left);             \
            }                                                                                      \
        } else if (add_input) {                                                                    \
            depthwiseConv1DKernel<T, MaskT, (vec_size), false, true>                               \
                <<<grid_size, block_size, 0, stream>>>(input, weight, bias, mask, output,          \
                                                       batch_size, seq_len, channels, kernel_size, \
                                                       padding_left);                              \
        } else {                                                                                   \
            depthwiseConv1DKernel<T, MaskT, (vec_size), false, false>                              \
                <<<grid_size, block_size, 0, stream>>>(input, weight, bias, mask, output,          \
                                                       batch_size, seq_len, channels, kernel_size, \
                                                       padding_left);                              \
        }                                                                                          \
    } while (0)

    if (aligned && channels % kVecSize == 0 && (channels / kVecSize) <= 1024) {
        OASR_LAUNCH_DEPTHWISE(kVecSize);
    } else {
        OASR_LAUNCH_DEPTHWISE(1);
    }

#undef OASR_LAUNCH_DEPTHWISE

    return cudaGetLastError();
}

/**
 * @brief Depthwise 1D convolution over sequence-packed segments
 *
 * Each segment of the packed rows is convolved alone, with `fill` (or zero)
 * before it and zero after it; see depthwiseConv1DVarlenKernel.  The
 * convolution is length-preserving: padding_left + padding_right ==
 * kernel_size - 1, which the caller checks.
 *
 * @param input       Input [total, channels], segments back to back
 * @param weight      Weight [kernel_size, channels]
 * @param bias        Optional bias [channels], nullptr to skip
 * @param fill        Optional left context [channels], nullptr for zero
 * @param cu_seqlens  [num_segs + 1] int32 segment boundaries in rows
 * @param seq_ids     Optional [total] int32 segment of each row: one block per
 *                    row, and max_seqlen unused; nullptr for one per position
 * @param output      Output [total, channels]
 * @param num_segs    Number of segments
 * @param max_seqlen  At least the longest segment: positions past it are not written
 * @param total       Rows of input and output
 * @param channels    Number of channels
 * @param kernel_size Convolution kernel size
 * @param padding_left Taps before the current position
 * @param stream      CUDA stream
 */
template <typename T>
cudaError_t DepthwiseConv1DVarlen(const T* input, const T* weight, const T* bias, const T* fill,
                                  const int* cu_seqlens, const int* seq_ids, T* output,
                                  int num_segs, int max_seqlen, int total, int channels,
                                  int kernel_size, int padding_left, cudaStream_t stream) {
    dim3 grid_size(max_seqlen, num_segs);
    if (seq_ids != nullptr) {
        grid_size = dim3(total);
    }
    if (grid_size.x == 0 || grid_size.y == 0) {
        return cudaSuccess;
    }
    constexpr int kVecSize = VecTypeTrait<T>::VecSize;
    // Every operand is read in vectors, so every base must sit on one.
    const bool aligned =
        oasr::isAligned<T, kVecSize>(input) && oasr::isAligned<T, kVecSize>(weight) &&
        oasr::isAligned<T, kVecSize>(output) &&
        (bias == nullptr || oasr::isAligned<T, kVecSize>(bias)) &&
        (fill == nullptr || oasr::isAligned<T, kVecSize>(fill));
    if (aligned && channels % kVecSize == 0 && (channels / kVecSize) <= 1024) {
        depthwiseConv1DVarlenKernel<T, kVecSize><<<grid_size, channels / kVecSize, 0, stream>>>(
            input, weight, bias, fill, cu_seqlens, seq_ids, output, num_segs, channels,
            kernel_size, padding_left);
    } else {
        depthwiseConv1DVarlenKernel<T, 1><<<grid_size, channels, 0, stream>>>(
            input, weight, bias, fill, cu_seqlens, seq_ids, output, num_segs, channels,
            kernel_size, padding_left);
    }
    return cudaGetLastError();
}

/**
 * @brief Fused Depthwise 1D convolution + SiLU activation
 *
 * Takes the vectorized kernel when the channel count is a whole number of
 * vectors and every operand sits on a vector boundary, else the scalar one.
 *
 * @param input   Input [batch, seq_len, channels]
 * @param weight  Weight [kernel_size, channels]
 * @param bias    Optional bias [channels], nullptr to skip
 * @param output  Output [batch, out_len, channels]
 * @param batch_size  Batch dimension
 * @param seq_len     Sequence length
 * @param channels    Number of channels
 * @param kernel_size Convolution kernel size
 * @param padding_left  Zero padding before the sequence
 * @param padding_right Zero padding after the sequence
 * @param stream      CUDA stream
 */
template <typename T>
cudaError_t DepthwiseConv1DSilu(const T* input, const T* weight, const T* bias, T* output,
                                int batch_size, int seq_len, int channels, int kernel_size,
                                int padding_left, int padding_right, cudaStream_t stream) {
    const int out_len = seq_len + padding_left + padding_right - kernel_size + 1;
    dim3 grid_size(out_len, batch_size);

    constexpr int kVecSize = VecTypeTrait<T>::VecSize;
    // Every operand is accessed in vectors, so every base must sit on one.
    const bool aligned =
        oasr::isAligned<T, kVecSize>(input) && oasr::isAligned<T, kVecSize>(weight) &&
        oasr::isAligned<T, kVecSize>(output) &&
        (bias == nullptr || oasr::isAligned<T, kVecSize>(bias));

    // A thread owns one vector, and a block has at most 1024 of them.
    if (aligned && channels % kVecSize == 0 && (channels / kVecSize) <= 1024) {
        dim3 block_size(channels / kVecSize);
        depthwiseConv1DSiluKernel<T, kVecSize><<<grid_size, block_size, 0, stream>>>(
            input, weight, bias, output, batch_size, seq_len, channels, kernel_size, padding_left);
    } else {
        dim3 block_size(channels);
        depthwiseConv1DSiluKernel<T, 1><<<grid_size, block_size, 0, stream>>>(
            input, weight, bias, output, batch_size, seq_len, channels, kernel_size, padding_left);
    }

    return cudaGetLastError();
}

/**
 * @brief Pointwise (1x1) convolution
 *
 * Essentially a GEMM: output = input * weight^T + bias.
 * Input is reshaped to [batch*seq_len, in_channels] and multiplied by weight [out_channels,
 * in_channels].
 *
 * @param input        Input [batch * seq_len, in_channels] (pre-reshaped)
 * @param weight       Weight [out_channels, in_channels]
 * @param bias         Optional bias [out_channels], nullptr to skip
 * @param output       Output [batch * seq_len, out_channels]
 * @param batch_size   Batch dimension
 * @param seq_len      Sequence length
 * @param in_channels  Number of input channels
 * @param out_channels Number of output channels
 * @param stream       CUDA stream
 */
template <typename T>
cudaError_t PointwiseConv1D(const T* input, const T* weight, const T* bias, T* output,
                            int batch_size, int seq_len, int in_channels, int out_channels,
                            cudaStream_t stream);

/**
 * @brief Pointwise (1x1) convolution with fused activation
 *
 * Essentially a GEMM with fused activation: output = activation(input * weight^T + bias).
 *
 * @param input        Input [batch * seq_len, in_channels] (pre-reshaped)
 * @param weight       Weight [out_channels, in_channels]
 * @param bias         Optional bias [out_channels], nullptr to skip
 * @param output       Output [batch * seq_len, out_channels]
 * @param batch_size   Batch dimension
 * @param seq_len      Sequence length
 * @param in_channels  Number of input channels
 * @param out_channels Number of output channels
 * @param activation   Activation type (RELU, GELU, or SWISH)
 * @param stream       CUDA stream
 */
template <typename T>
cudaError_t PointwiseConv1DActivation(const T* input, const T* weight, const T* bias, T* output,
                                      int batch_size, int seq_len, int in_channels,
                                      int out_channels, ActivationType activation,
                                      cudaStream_t stream);

/**
 * @brief Causal convolution with state management (streaming)
 *
 * Performs causal conv1d using a rolling state buffer for streaming inference.
 * After computing the output, the state buffer is automatically updated with
 * the latest input positions.
 *
 * @param input       Current input chunk [batch, chunk_len, channels]
 * @param state       State buffer [batch, kernel_size-1, channels] (read/write)
 * @param weight      Convolution weight [channels, 1, kernel_size]
 * @param bias        Optional bias [channels], nullptr to skip
 * @param output      Output [batch, chunk_len, channels]
 * @param batch_size  Batch dimension
 * @param chunk_len   Current chunk length
 * @param channels    Number of channels
 * @param kernel_size Convolution kernel size
 * @param stream      CUDA stream
 */
template <typename T>
cudaError_t CausalConv1D(const T* input, T* state, const T* weight, const T* bias, T* output,
                         int batch_size, int chunk_len, int channels, int kernel_size,
                         cudaStream_t stream) {
    constexpr int block_size = 256;
    const int state_len = kernel_size - 1;

    // A zero-block grid is a launch error, so an empty chunk or an empty state
    // (kernel_size 1) skips its launch rather than failing it.
    const int64_t total_elements = static_cast<int64_t>(batch_size) * chunk_len * channels;
    if (total_elements > 0) {
        const int64_t grid_size = (total_elements + block_size - 1) / block_size;
        causalConv1DKernel<T><<<static_cast<unsigned int>(grid_size), block_size, 0, stream>>>(
            input, state, weight, bias, output, batch_size, chunk_len, channels, kernel_size);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
    }

    // After the convolution, which reads the old state (same stream, so ordered).
    const int64_t columns = static_cast<int64_t>(batch_size) * channels;
    if (columns > 0 && state_len > 0 && chunk_len > 0) {
        const int64_t state_grid = (columns + block_size - 1) / block_size;
        updateConvStateKernel<T><<<static_cast<unsigned int>(state_grid), block_size, 0, stream>>>(
            input, state, batch_size, chunk_len, channels, state_len);
    }

    return cudaGetLastError();
}

}  // namespace conv
}  // namespace oasr
