// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// Bindings for the sequence-packed forward's host planning
// (oasr/models/conformer/packing.py): one call for a batch's packed extent,
// one to write its layout.  Each replaces a few dozen numpy operations whose
// cost is their binding overhead, on the step-loop thread, once per micro-batch.

#pragma once

#include <algorithm>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <utility>
#include <vector>

#include "packing/packed_layout.h"

namespace py = pybind11;

namespace oasr {
namespace pybind {

inline void registerPackingBindings(py::module_& m) {
    py::module_ pm = m.def_submodule("packing", "Sequence-packing host planning");
    using Int64Array = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

    pm.def(
        "packed_extent",
        [](const std::vector<int64_t>& lengths, int64_t input_width, int64_t rate,
           const oasr::packing::ConvSpecs& specs, int64_t gap) {
            TORCH_CHECK(rate >= 1, "rate must be positive, got ", rate);
            TORCH_CHECK(gap >= 0, "gap must not be negative, got ", gap);
            for (const auto& [kernel, stride] : specs) {
                TORCH_CHECK(stride >= 1, "a stem stride must be positive, got ", stride);
            }
            const auto ext = oasr::packing::packedExtent(lengths, input_width, rate, specs, gap);
            auto array = [](const std::vector<int64_t>& v) {
                return Int64Array(static_cast<py::ssize_t>(v.size()), v.data());
            };
            return py::make_tuple(array(ext.lengths), array(ext.out_frames), array(ext.rows),
                                  ext.num_tokens, ext.max_seg_len, ext.input_frames, ext.out_width);
        },
        py::arg("lengths"), py::arg("input_width"), py::arg("rate"), py::arg("conv_specs"),
        py::arg("gap") = 0,
        R"doc(The packed extent of rows of ``lengths`` input frames.

Returns ``(lengths, out_frames, rows, num_tokens, max_seg_len, input_frames,
out_width)``: the fields of ``PackedExtent``, as its numpy reference computes
them for a stem of valid convolutions ``conv_specs`` = ``[(kernel, stride), ...]``,
the segments ``gap`` output slots apart.)doc");

    pm.def(
        "fill_layout",
        [](const Int64Array& lengths, const Int64Array& out_frames, const Int64Array& rows,
           int64_t input_width, int64_t rate, int64_t out_width, int64_t tokens, int64_t segments,
           int64_t rows_cap, int64_t input_frames, int64_t seg_len, torch::Tensor words,
           int64_t gap, const oasr::packing::ConvSpecs& specs) {
            TORCH_CHECK(words.device().is_cpu() && words.scalar_type() == torch::kInt64 &&
                            words.is_contiguous(),
                        "words must be a contiguous CPU int64 tensor");
            TORCH_CHECK(lengths.ndim() == 1 && out_frames.ndim() == 1 && rows.ndim() == 1,
                        "lengths, out_frames and rows must be 1-D");
            TORCH_CHECK(rate >= 1 && input_width >= 0 && out_width >= 0, "invalid extent");
            const int64_t batch = lengths.shape(0);
            const int64_t num_rows = rows.shape(0);
            TORCH_CHECK(out_frames.shape(0) == batch, "one out_frames entry per row");
            // A gapped stem's stages halve the row, down to the encoder's frames.
            const int64_t levels = gap > 0 ? static_cast<int64_t>(specs.size()) : 0;
            int64_t strides = 1;
            for (int64_t l = 0; l < levels; ++l) {
                TORCH_CHECK(specs[l].second == 2, "a gapped stem's stages have stride 2");
                strides *= 2;
            }
            TORCH_CHECK(gap >= 0 && (gap == 0 || strides == rate),
                        "a gapped stem's strides must multiply to its rate");
            const oasr::packing::LayoutDims dims{tokens,       segments, rows_cap,
                                                 input_frames, seg_len,  levels};
            TORCH_CHECK(words.numel() >= oasr::packing::layoutWords(dims), "a layout needs ",
                        oasr::packing::layoutWords(dims), " int64 words, got ", words.numel());
            // Every extent the fill writes through, checked before it writes: a
            // batch its dims do not hold is an error, not a heap overrun.
            const int64_t* len = lengths.data();
            const int64_t* out = out_frames.data();
            const int64_t* row = rows.data();
            int64_t n = 0;
            int64_t frames = rate * gap;
            for (int64_t s = 0; s < num_rows; ++s) {
                TORCH_CHECK(row[s] >= 0 && row[s] < batch && (s == 0 || row[s] > row[s - 1]),
                            "rows must be increasing batch rows");
                TORCH_CHECK(out[row[s]] > 0 && len[row[s]] >= 0 && len[row[s]] <= input_width,
                            "a segment needs frames within the input width");
                TORCH_CHECK(out[row[s]] <= out_width,
                            "a row's encoder frames exceed the output width: ", out[row[s]], " > ",
                            out_width);
                n += out[row[s]];
                TORCH_CHECK(
                    gap == 0 || oasr::packing::outputFrames(len[row[s]], specs) == out[row[s]],
                    "a row's encoder frames are not its stem's");
                frames +=
                    gap > 0 ? rate * (out[row[s]] + gap) : (len[row[s]] + rate - 1) / rate * rate;
            }
            const int64_t pad = tokens - n;
            TORCH_CHECK(pad <= 0 || seg_len >= 1, "padding tokens need a segment length");
            const int64_t pad_segs =
                pad > 0 ? (pad + std::max<int64_t>(seg_len, 1) - 1) / std::max<int64_t>(seg_len, 1)
                        : 0;
            TORCH_CHECK(pad >= 0 && batch <= rows_cap && frames <= input_frames &&
                            num_rows + pad_segs <= segments,
                        "the batch does not fit the layout's dims");
            int64_t* dst = words.data_ptr<int64_t>();
            {
                py::gil_scoped_release release;
                oasr::packing::fillLayout(len, out, batch, row, num_rows, input_width, rate,
                                          out_width, dims, dst, gap, specs);
            }
        },
        py::arg("lengths"), py::arg("out_frames"), py::arg("rows"), py::arg("input_width"),
        py::arg("rate"), py::arg("out_width"), py::arg("tokens"), py::arg("segments"),
        py::arg("rows_cap"), py::arg("input_frames"), py::arg("seg_len"), py::arg("words"),
        py::arg("gap") = 0, py::arg("conv_specs") = oasr::packing::ConvSpecs{},
        R"doc(Write a batch's packed layout into ``words``, as ``layout_from_extent``'s
numpy reference lays it out at ``(tokens, segments, rows_cap, input_frames,
seg_len)``.  ``lengths`` / ``out_frames`` / ``rows`` are a ``PackedExtent``'s.)doc");
}

}  // namespace pybind
}  // namespace oasr
