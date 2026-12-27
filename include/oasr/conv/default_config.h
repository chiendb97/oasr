// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// DefaultConv2dConfig<SM>::type -- the one Conv2D (implicit GEMM) configuration
// an architecture runs when nothing more specific was chosen.  Its values live
// in oasr/gemm/default_configs.inc, which Python reads too.

#pragma once

#include <oasr/conv/cutlass_conv2d_configs.h>

namespace oasr {
namespace conv {

template <int SM>
struct DefaultConv2dConfig;

#define OASR_CONV2D_DEFAULT_MMA(SM, BM, BN, BK, WM, WN, WK, STAGES)         \
    template <>                                                             \
    struct DefaultConv2dConfig<SM> {                                        \
        using type = CutlassConv2dConfig<BM, BN, BK, WM, WN, WK, STAGES, SM>; \
    };
#define OASR_CONV2D_DEFAULT_WGMMA(SM, TM, TN, TK, CM, CN, STAGES)         \
    template <>                                                           \
    struct DefaultConv2dConfig<SM> {                                      \
        using type = CutlassConv2dConfigSm90<TM, TN, TK, CM, CN, STAGES, SM>; \
    };
// The GEMM lines are include/oasr/gemm/default_config.h's.
#define OASR_GEMM_DEFAULT_MMA(...)
#define OASR_GEMM_DEFAULT_WGMMA(...)

#include <oasr/gemm/default_configs.inc>

#undef OASR_CONV2D_DEFAULT_MMA
#undef OASR_CONV2D_DEFAULT_WGMMA
#undef OASR_GEMM_DEFAULT_MMA
#undef OASR_GEMM_DEFAULT_WGMMA

}  // namespace conv
}  // namespace oasr
