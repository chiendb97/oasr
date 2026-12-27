// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// DefaultGemmConfig<SM>::type -- the one GEMM configuration an architecture
// runs when nothing more specific was chosen.  Its values live in
// default_configs.inc, which Python reads too (oasr/jit/default_configs.py):
// do not spell a tile here or in a dispatching header.

#pragma once

#include <oasr/gemm/cutlass_gemm_configs.h>

namespace oasr {
namespace gemm {

// Defined only for the architectures the table lists, so naming a default for
// one it does not is a compile error rather than a guess.
template <int SM>
struct DefaultGemmConfig;

#define OASR_GEMM_DEFAULT_MMA(SM, BM, BN, BK, WM, WN, WK, STAGES)         \
    template <>                                                           \
    struct DefaultGemmConfig<SM> {                                        \
        using type = CutlassGemmConfig<BM, BN, BK, WM, WN, WK, STAGES, SM>; \
    };
#define OASR_GEMM_DEFAULT_WGMMA(SM, TM, TN, TK, CM, CN, SMS, STAGES, PINGPONG)           \
    template <>                                                                          \
    struct DefaultGemmConfig<SM> {                                                       \
        using type = CutlassGemmConfigSm90<TM, TN, TK, CM, CN, SMS, STAGES, SM, PINGPONG>; \
    };
// The Conv2D lines are include/oasr/conv/default_config.h's.
#define OASR_CONV2D_DEFAULT_MMA(...)
#define OASR_CONV2D_DEFAULT_WGMMA(...)

#include <oasr/gemm/default_configs.inc>

#undef OASR_GEMM_DEFAULT_MMA
#undef OASR_GEMM_DEFAULT_WGMMA
#undef OASR_CONV2D_DEFAULT_MMA
#undef OASR_CONV2D_DEFAULT_WGMMA

}  // namespace gemm
}  // namespace oasr
