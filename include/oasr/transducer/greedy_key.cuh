// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The argmax key the fused transducer decodes exchange: a (logit, token) candidate
// as one unsigned integer whose maximum is the argmax.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <oasr/common/vec_dtypes.h>
#include <type_traits>

namespace oasr {
namespace transducer {
namespace gc {

template <typename T>
__device__ __forceinline__ uint16_t bitsOf(T v) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat16_as_ushort(v);
    } else {
        return __half_as_ushort(v);
    }
}

template <typename T>
__device__ __forceinline__ T fromBits(uint16_t u) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __ushort_as_bfloat16(u);
    } else {
        return __ushort_as_half(u);
    }
}

// A candidate as one unsigned key: the logit's own bits (it is rounded to T),
// made monotone, in the high half -- NaN above everything, as torch.argmax
// propagates it, and -0 equal to +0 -- and the complemented token in the low
// half.  One unsigned max is then argmaxBetter's order: the larger logit, then
// the lower token.  Needs V <= 65535; 0 is "no candidate" (every real one is
// larger: -inf's high half is 0x03ff for fp16, 0x007f for bf16).
template <typename T>
__device__ __forceinline__ uint32_t packKey(float logit, int v) {
    const uint32_t u =
        isnan(logit) ? 0x7fffu : (logit == 0.0f ? 0u : bitsOf<T>(fromFloat<T>(logit)));
    const uint32_t k = (u & 0x8000u) ? (~u & 0xffffu) : (u | 0x8000u);
    return (k << 16) | (0xffffu - static_cast<uint32_t>(v));
}

// packKey of `logit` rounded to T, with one conversion: NaN and zero are read off the
// rounded bits, so there is no comparison to branch on.
template <typename T>
__device__ __forceinline__ uint32_t packKeyRounded(float logit, int v) {
    constexpr uint32_t kInf = std::is_same_v<T, __nv_bfloat16> ? 0x7f80u : 0x7c00u;
    uint32_t u = bitsOf<T>(fromFloat<T>(logit));
    const uint32_t mag = u & 0x7fffu;
    u = mag > kInf ? 0x7fffu : (mag == 0u ? 0u : u);
    const uint32_t k = (u & 0x8000u) ? (~u & 0xffffu) : (u | 0x8000u);
    return (k << 16) | (0xffffu - static_cast<uint32_t>(v));
}

template <typename T>
__device__ __forceinline__ float keyLogit(uint32_t key) {
    const uint32_t k = key >> 16;
    const uint32_t u = (k & 0x8000u) ? (k & 0x7fffu) : (~k & 0xffffu);
    return toFloat<T>(fromBits<T>(static_cast<uint16_t>(u)));
}

__device__ __forceinline__ int keyToken(uint32_t key) {
    return static_cast<int>(0xffffu - (key & 0xffffu));
}

}  // namespace gc
}  // namespace transducer
}  // namespace oasr
