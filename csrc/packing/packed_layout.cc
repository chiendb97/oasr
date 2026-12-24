// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0

#include "packing/packed_layout.h"

#include <algorithm>
#include <cstring>

namespace oasr {
namespace packing {

namespace {

/// Python's ``a // b`` for ``b > 0``: rounds toward negative infinity.
inline int64_t floorDiv(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return (a % b != 0 && a < 0) ? q - 1 : q;
}

inline int64_t ceilToMultiple(int64_t n, int64_t rate) {
    return floorDiv(n + rate - 1, rate) * rate;
}

}  // namespace

int64_t outputFrames(int64_t frames, const ConvSpecs& specs) {
    for (const auto& [kernel, stride] : specs) {
        frames = std::max<int64_t>(0, floorDiv(frames - kernel, stride) + 1);
    }
    return frames;
}

Extent packedExtent(const std::vector<int64_t>& lengths, int64_t input_width, int64_t rate,
                    const ConvSpecs& specs, int64_t gap) {
    Extent ext;
    const size_t batch = lengths.size();
    ext.lengths.resize(batch);
    ext.out_frames.resize(batch);
    ext.rows.reserve(batch);
    for (size_t b = 0; b < batch; ++b) {
        const int64_t len = std::clamp<int64_t>(lengths[b], 0, std::max<int64_t>(input_width, 0));
        const int64_t out = outputFrames(len, specs);
        ext.lengths[b] = len;
        ext.out_frames[b] = out;
        if (out > 0) {
            ext.rows.push_back(static_cast<int64_t>(b));
            ext.num_tokens += out;
            ext.max_seg_len = std::max(ext.max_seg_len, out);
            ext.input_frames += gap > 0 ? rate * (out + gap) : ceilToMultiple(len, rate);
        }
    }
    ext.input_frames += rate * gap;  // ahead of the first segment
    ext.out_width = std::max<int64_t>(outputFrames(input_width, specs), 0);
    return ext;
}

int64_t layoutWords(const LayoutDims& d) {
    const int64_t int32s = 3 * d.tokens + d.segments + 1 + d.rows + d.input_frames;
    return d.tokens + d.edge_levels * d.segments * kEdgeRows + (int32s + 1) / 2;
}

void fillLayout(const int64_t* lengths, const int64_t* out_frames, int64_t batch,
                const int64_t* rows, int64_t num_rows, int64_t input_width, int64_t rate,
                int64_t out_width, const LayoutDims& d, int64_t* words, int64_t gap,
                const ConvSpecs& specs) {
    int64_t* unpack = words;
    int64_t* edges = words + d.tokens;
    const int64_t num_edges = d.edge_levels * d.segments * kEdgeRows;
    std::fill(edges, edges + num_edges, 0);
    int32_t* stem = reinterpret_cast<int32_t*>(edges + num_edges);
    int32_t* pos = stem + d.tokens;
    int32_t* sid = pos + d.tokens;
    int32_t* cu = sid + d.tokens;
    int32_t* olen = cu + d.segments + 1;
    int32_t* inp = olen + d.rows;
    // The int32 region rounds up to whole words: keep its last half-word defined.
    const int64_t int32s = 3 * d.tokens + d.segments + 1 + d.rows + d.input_frames;
    if (int32s % 2) {
        stem[int32s] = 0;
    }

    // A frame past its segment's span reads on into the next row, or the last
    // frame of the batch: the value is never used, the read must only be valid.
    const int64_t last_frame = std::max<int64_t>(batch * input_width - 1, 0);
    int64_t tok = 0;
    int64_t in_off = rate * gap;
    std::fill(inp, inp + in_off, 0);
    cu[0] = 0;
    for (int64_t s = 0; s < num_rows; ++s) {
        const int64_t r = rows[s];
        const int64_t n = out_frames[r];
        const int64_t span = gap > 0 ? rate * (n + gap) : ceilToMultiple(lengths[r], rate);
        const int64_t stem_off = in_off / rate;  // spans are whole multiples of the rate
        const int64_t unpack_off = r * out_width;
        for (int64_t j = 0; j < n; ++j) {
            pos[tok + j] = static_cast<int32_t>(j);
            sid[tok + j] = static_cast<int32_t>(s);
            stem[tok + j] = static_cast<int32_t>(stem_off + j);
            unpack[tok + j] = unpack_off + j;
        }
        const int64_t frame0 = r * input_width;
        for (int64_t f = 0; f < span; ++f) {
            inp[in_off + f] = static_cast<int32_t>(std::min(frame0 + f, last_frame));
        }
        // The rows of each stage's input the segment reads outside itself.
        int64_t first = in_off;
        int64_t len = lengths[r];
        for (int64_t l = 0; l < d.edge_levels; ++l) {
            int64_t* e = edges + (l * d.segments + s) * kEdgeRows;
            for (int64_t i = 0; i < kEdgeLeft; ++i) {
                e[i] = first - kEdgeLeft + i;
            }
            for (int64_t i = 0; i < kEdgeRight; ++i) {
                e[kEdgeLeft + i] = first + len + i;
            }
            const auto [kernel, stride] = specs[static_cast<size_t>(l)];
            len = floorDiv(len - kernel, stride) + 1;
            first /= stride;
        }
        tok += n;
        in_off += span;
        cu[s + 1] = static_cast<int32_t>(tok);
    }
    // The capacity's padding: tokens in segments of their own, at most
    // ``seg_len`` long; empty slots after them; input frames that read row 0;
    // and rows of no length.
    const int64_t pad = d.tokens - tok;
    const int64_t seg_len = std::max<int64_t>(d.seg_len, 1);
    const int64_t pad_segs = pad > 0 ? (pad + seg_len - 1) / seg_len : 0;
    for (int64_t i = 0; i < pad; ++i) {
        pos[tok + i] = static_cast<int32_t>(i % seg_len);
        sid[tok + i] = static_cast<int32_t>(num_rows + i / seg_len);
        stem[tok + i] = 0;
        unpack[tok + i] = 0;
    }
    for (int64_t j = 1; j <= pad_segs; ++j) {
        cu[num_rows + j] = static_cast<int32_t>(tok + std::min(j * seg_len, pad));
    }
    for (int64_t j = num_rows + pad_segs + 1; j <= d.segments; ++j) {
        cu[j] = static_cast<int32_t>(d.tokens);
    }
    for (int64_t b = 0; b < d.rows; ++b) {
        olen[b] = b < batch ? static_cast<int32_t>(out_frames[b]) : 0;
    }
    if (d.input_frames > in_off) {
        std::memset(inp + in_off, 0, sizeof(int32_t) * (d.input_frames - in_off));
    }
}

}  // namespace packing
}  // namespace oasr
