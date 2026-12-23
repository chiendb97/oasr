// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The element-wise `-inf` mask over one Q-tile x K-tile score block.
//
// Structurally modelled on FlashAttention's `hopper/mask.h`, with two
// differences:
//
//  * **Top-left causal.**  FA's `causal_row_offset` carries
//    `+ seqlen_k - seqlen_q`, aligning the diagonal to the bottom-right corner.
//    OASR aligns top-left to match `torch`'s `is_causal`, which every parity
//    test compares against, so that term is absent.  This and
//    `fmha_block.h::get_n_block_min_max` are the only two sites that encode the
//    convention.
//
//  * **A per-row key start** (`seqstart_k`).  Left padding -- an HF-convention
//    batched prompt -- has a per-stream *lower* bound on the key index that a
//    compile-time window cannot express, since the pad amount differs per row
//    of the batch.  It is row-independent *within* a CTA, though, so it costs a
//    column-only predicate rather than the row x column one causal needs.
//
// The mainloop masks a tile only where some bound crosses it, and then with every
// predicate the variant has; the interior of the K loop gets none at all.  The
// CuTeDSL backend applies the full predicate set to every tile; at 64x64 that
// is 4096 compares and selects per tile that the interior does not need.
//
// What only the query row decides is computed once per Q tile, in the
// constructor.  A window's chunk start is a division, and a thread repeating it
// on every K tile ran 9% slower at head dim 64 on Hopper and 25% slower on the
// Ampere-class loop, whose registers it pushed past three CTAs per SM (H100).
//
// Masking is **assignment** to `-INFINITY`, never `min`/`fmin`.  Shared memory
// past a sequence end can hold a NaN bit pattern (the K/V load is bounded by
// length, not by the tensor extent), `Q dot K_stale` is then NaN, and only an
// assignment intercepts it.  `fmin(NaN, -inf)` does not.

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

#include "fmha_utils.h"
#include "fmha_window.h"

namespace oasr {
namespace attention {

using namespace cute;

/*! \brief The score mask of one Q tile, applied one K tile at a time.
 *
 * \tparam kBlockM   Q rows per CTA
 * \tparam kBlockN   K columns per tile
 * \tparam TiledMma  the MMA whose C partition `tSrS` came from
 * \tparam Is_causal top-left causal
 * \tparam Is_local  per-row window, `FmhaWindow` (exclusive with `Is_causal`)
 */
template <int kBlockM, int kBlockN, typename TiledMma, bool Is_causal, bool Is_local>
struct Mask {
    static_assert(!(Is_causal && Is_local), "causal and local are exclusive");

    //! Rows of the score fragment one thread holds.
    static constexpr int kRows = decltype(size<0>(acc_rowcol(
        TiledMma{}
            .get_thread_slice(_0{})
            .partition_C(cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}))
            .layout())))::value;

    // All keys below are relative to this thread's first column, because
    // `apply` compares them with thread 0's columns.
    int seqlen_key;      //!< first key past the stream's length
    int seqstart_key;    //!< first key the stream has
    int below;           //!< keys a row sees before `row_key`, at most
    int above;           //!< keys a row sees from `row_key` on, at most
    int row_key[kRows];  //!< the row's own key, or its chunk's first (`Is_local`)

    CUTLASS_DEVICE Mask(int const thread_idx, int const m_block, int const seqlen_k,
                        int const seqstart_k, FmhaWindow const& window)
        : below(window.below), above(Is_local ? window.above + 1 : 1) {
        Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tScS = TiledMma{}.get_thread_slice(thread_idx).partition_C(cS);
        Tensor tScS_rowcol = make_tensor(tScS.data(), acc_rowcol(tScS.layout()));
        int const col_offset = get<1>(tScS_rowcol(_0{}, _0{}));
        seqlen_key = seqlen_k - col_offset;
        seqstart_key = seqstart_k - col_offset;
        if constexpr (Is_causal || Is_local) {
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < kRows; ++m) {
                int const row = int(get<0>(tScS_rowcol(m, _0{}))) + m_block * kBlockM;
                row_key[m] = (Is_local ? window.chunk_start(row) : row) - col_offset;
            }
        }
    }

    /*! \brief Mask `tSrS`, the scores against K tile `n_block`, in place.
     *
     * \tparam Seqlenk_mask  also bound the columns by the stream's length, which
     *                       only the first tile can cross
     */
    template <bool Seqlenk_mask, typename Engine, typename Layout>
    CUTLASS_DEVICE void apply(Tensor<Engine, Layout>& tSrS, int const n_block) const {
        static_assert(Layout::rank == 3, "tSrS is an MMA-C fragment");

        Tensor tSrS_rowcol = make_tensor(tSrS.data(), acc_rowcol(tSrS.layout()));
        // Thread 0's coordinates are compile-time constants.  Comparing against
        // a limit that has *this* thread's own offset subtracted out therefore
        // keeps the inner compare free of per-thread address arithmetic.
        Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor t0ScS = TiledMma{}.get_thread_slice(_0{}).partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), acc_rowcol(t0ScS.layout()));

        int const tile_key = n_block * kBlockN;
        int const seqlen_limit = seqlen_key - tile_key;
        int const seqstart_limit = seqstart_key - tile_key;

        if constexpr (!Is_causal && !Is_local) {
            // Column-only predicates: the whole column is masked or none of it
            // is, so the row loop is inside.
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                int const col = int(get<1>(t0ScS_rowcol(_0{}, n)));
                if ((Seqlenk_mask && col >= seqlen_limit) || col < seqstart_limit) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int m = 0; m < kRows; ++m) {
                        tSrS_rowcol(m, n) = -INFINITY;
                    }
                }
            }
        } else {
            // Top-left causal: query row `r` sees keys `[0, r]`, so its
            // exclusive limit is `r + 1`.  FA has `+ seqlen_k - seqlen_q` here;
            // we do not.  See the header.
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < kRows; ++m) {
                int const row = row_key[m] - tile_key;
                // Each side takes the tighter of its bounds here, once a row,
                // so the inner loop keeps one compare per side.
                int limit_right = row + above;
                if constexpr (Seqlenk_mask) {
                    limit_right = std::min(limit_right, seqlen_limit);
                }
                int limit_left = seqstart_limit;
                if constexpr (Is_local) {
                    limit_left = std::max(limit_left, row - below);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    int const col = int(get<1>(t0ScS_rowcol(_0{}, n)));
                    if (col >= limit_right || col < limit_left) {
                        tSrS_rowcol(m, n) = -INFINITY;
                    }
                }
            }
        }
    }
};

}  // namespace attention
}  // namespace oasr
