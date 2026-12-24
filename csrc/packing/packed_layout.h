// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Host planning of a sequence-packed encoder row: the batch's packed extent and
// the layout of indices the packed forward reads (oasr/models/conformer/packing.py).
//
// It lives in C++ because a CUDA graph leaves the planning as most of what the
// host does for a packed forward.  In numpy the layout is ~40 array operations,
// each costing its binding overhead rather than its arithmetic: ~130 us per
// micro-batch on the step-loop thread at one row, which is what serving a lone
// request pays.  Here it is one pass over the tokens and the input frames.
//
// The numpy implementation stays the reference: the two must agree exactly
// (tests/models/arch/test_conformer_packing.py), and it serves a build without
// ``_C``.  No torch: this is integer arithmetic on caller-owned buffers.

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace oasr {
namespace packing {

/// ``(kernel, stride)`` of each valid convolution of a subsampling stem, in order.
using ConvSpecs = std::vector<std::pair<int64_t, int64_t>>;

/// Output frames of ``frames`` valid input frames through ``specs``: the frames
/// whose whole window is valid, as Python computes them (floor division).
int64_t outputFrames(int64_t frames, const ConvSpecs& specs);

/// The packed shape of a batch (``PackedExtent``).
struct Extent {
    std::vector<int64_t> lengths;     ///< input frames per row, clamped to [0, input_width]
    std::vector<int64_t> out_frames;  ///< encoder frames per row
    std::vector<int64_t> rows;        ///< rows with at least one encoder frame: the segments
    int64_t num_tokens = 0;
    int64_t max_seg_len = 0;
    int64_t input_frames = 0;  ///< the stem's input row: the segments' spans (see ``gap``)
    int64_t out_width = 0;     ///< ``outputFrames(input_width)``, at least 0
};

/// ``gap`` is 0 for a stem of valid convolutions: a segment spans its input
/// frames rounded up to ``rate``.  A stem that pads (Nemotron's causal one) reads
/// past a segment's edges, and takes ``gap`` spare output slots before the first
/// segment and after each: a segment then spans ``rate * (out_frames + gap)``.
Extent packedExtent(const std::vector<int64_t>& lengths, int64_t input_width, int64_t rate,
                    const ConvSpecs& specs, int64_t gap = 0);

/// Rows a stage of a gapped stem reads outside a segment: two before its first
/// (kernel 3, padded on the left) and one past its last (stride 2, on the right).
constexpr int64_t kEdgeLeft = 2;
constexpr int64_t kEdgeRight = 1;
constexpr int64_t kEdgeRows = kEdgeLeft + kEdgeRight;

/// Sizes a layout is laid out at: the batch's own, or a capacity's.
struct LayoutDims {
    int64_t tokens;           ///< ``num_tokens`` of the layout (>= the batch's)
    int64_t segments;         ///< segment slots (>= the batch's segments, plus the padding's)
    int64_t rows;             ///< batch rows the out-lengths slot holds (>= the batch's)
    int64_t input_frames;     ///< the stem's input row (>= the batch's)
    int64_t seg_len;          ///< longest segment; padding tokens are cut to it
    int64_t edge_levels = 0;  ///< a gapped stem's stages, each with its edge rows; else 0
};

/// int64 words of a layout at ``dims`` (``_layout_words`` in packing.py).
int64_t layoutWords(const LayoutDims& dims);

/// Writes the layout of a batch into ``words`` (``layoutWords(dims)`` int64s):
/// ``unpack`` int64[tokens], ``edges`` int64[edge_levels * segments * kEdgeRows]
/// (a gapped stem's: the rows of each stage's input to read as zero, an unused
/// slot naming row 0, which is in the leading gap), then as int32 ``stem | positions | seq_ids``
/// [tokens each], ``cu_seqlens`` [segments + 1], ``out_lengths`` [rows] and
/// ``input_index`` [input_frames] -- the order and the values of
/// ``layout_from_extent``.  ``lengths`` / ``out_frames`` have ``batch`` entries
/// and ``rows`` ``num_rows``, all as ``packedExtent`` gives them.  The caller
/// has checked that ``dims`` holds the batch.
void fillLayout(const int64_t* lengths, const int64_t* out_frames, int64_t batch,
                const int64_t* rows, int64_t num_rows, int64_t input_width, int64_t rate,
                int64_t out_width, const LayoutDims& dims, int64_t* words, int64_t gap = 0,
                const ConvSpecs& specs = {});

}  // namespace packing
}  // namespace oasr
