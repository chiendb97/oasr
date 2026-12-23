// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The per-row key window of the `local` attention variants.
//
// `fmha_block.h` bounds the K loop with it and `fmha_mask.h` masks the tiles
// that straddle it; both ask this struct, so the window has one definition.

#pragma once

#include <algorithm>
#include <cstdint>

#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>

namespace oasr {
namespace attention {

/*! \brief The keys a query row of a windowed call may attend to.
 *
 * Rows come in chunks of `chunk`.  Row `r`, in the chunk whose first row is
 * `c0 = r - r % chunk`, sees keys
 *
 *     [c0 - left + offset,  c0 + chunk - 1 + right + offset]
 *
 * so every row of a chunk sees the same ones: NeMo's `chunked_limited` mask,
 * WeNet's static-chunk one.  A chunk of 1 makes `c0` the row itself, which is
 * the plain sliding window `[r - left, r + right]`.
 *
 * `offset` is the key index of query row 0's own frame: 0 when queries and keys
 * are one sequence (the top-left alignment of `fmha_mask.h`), the cached length
 * when the queries are a chunk following a KV cache.
 *
 * A negative `left` or `right` is unbounded on that side.  The constructor folds
 * the four into two distances from `c0`, an unbounded one further than any key,
 * so the device neither adds them up nor asks which sides are bounded.
 */
struct FmhaWindow {
    static constexpr int kUnbounded = 1 << 30;

    int below = kUnbounded;     //!< the first key is `c0 - below`
    int above = kUnbounded;     //!< the last key is `c0 + above`
    cutlass::FastDivmod chunk;  //!< divisor 1 unless the window is chunked

    FmhaWindow() = default;

    FmhaWindow(int64_t left, int64_t right, int64_t chunk_rows, int64_t offset)
        : below(left < 0 ? kUnbounded : int(std::min<int64_t>(left - offset, kUnbounded))),
          above(right < 0 ? kUnbounded
                          : int(std::min<int64_t>(chunk_rows - 1 + right + offset, kUnbounded))),
          chunk(int(chunk_rows)) {}

    //! `c0`: the first row of the chunk that holds `row`.
    CUTLASS_HOST_DEVICE int chunk_start(int const row) const {
        return chunk.div(row) * chunk.divisor;
    }

    //! First key row `row` sees; may be negative.
    CUTLASS_HOST_DEVICE int first_key(int const row) const { return chunk_start(row) - below; }

    //! Last key row `row` sees, inclusive; may be past the last there is.
    CUTLASS_HOST_DEVICE int last_key(int const row) const { return chunk_start(row) + above; }
};

}  // namespace attention
}  // namespace oasr
