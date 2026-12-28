#!/usr/bin/env python3
"""
Unit tests for functional convolution API (TVM-FFI JIT path).
"""

import functools

import pytest
import torch
import torch.nn.functional as F
from helpers import tol

import oasr
from oasr.functionals.conv import _get_conv2d_module
from oasr.jit.conv import (
    _CONV1D_ACTIVATION_HEURISTIC_RULES,
    _CONV1D_HEURISTIC_RULES,
    CONV2D_DEFAULT,
    CutlassConv2dConfig,
    conv2d_activation_func_name,
    conv2d_func_name,
    get_unique_conv2d_compile_configs,
    heuristic_inactive,
    reset_heuristic_stats,
    select_default_conv1d_activation_config,
    select_default_conv1d_config,
    select_default_conv2d_config,
)
from oasr.jit.core import _TARGET_SMS, _get_target_sm

# Every test in this module allocates directly on ``device="cuda"`` and calls a
# JIT-compiled kernel, so the whole file is CUDA-only.  Declaring that here is
# what lets the CPU CI job run `pytest tests/` and get a green, meaningful run
# instead of a wall of `RuntimeError: No CUDA GPUs are available`.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")


class TestDenseConv1D:
    """Tests for the packed-BTC dense Conv1D functional API."""

    @pytest.mark.parametrize(
        "batch_size,seq_len,in_channels,out_channels,kernel_size,padding,stride,dilation",
        [
            (1, 3000, 80, 384, 3, 1, 1, 1),
            (1, 3000, 384, 384, 3, 1, 2, 1),
            (2, 65, 64, 128, 5, 4, 2, 2),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_conv1d(
        self,
        batch_size,
        seq_len,
        in_channels,
        out_channels,
        kernel_size,
        padding,
        stride,
        dilation,
        dtype,
    ):
        x = torch.randn(batch_size, seq_len, in_channels, device="cuda", dtype=dtype)
        weight = torch.randn(out_channels, kernel_size, in_channels, device="cuda", dtype=dtype)
        bias = torch.randn(out_channels, device="cuda", dtype=dtype)

        output = oasr.conv1d(x, weight, bias, padding, stride, dilation)
        expected = F.conv1d(
            x.transpose(1, 2),
            weight.permute(0, 2, 1),
            bias,
            padding=padding,
            stride=stride,
            dilation=dilation,
        ).transpose(1, 2)

        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
        assert output.is_contiguous()

    @pytest.mark.parametrize("activation,fn", [(0, F.relu), (2, F.silu)])
    def test_conv1d_activation(self, activation, fn):
        x = torch.randn(2, 127, 64, device="cuda", dtype=torch.float16)
        weight = torch.randn(128, 3, 64, device="cuda", dtype=torch.float16)
        bias = torch.randn(128, device="cuda", dtype=torch.float16)

        output = oasr.conv1d_activation(x, weight, bias, activation, padding=1)
        expected = fn(
            F.conv1d(x.transpose(1, 2), weight.permute(0, 2, 1), bias, padding=1)
        ).transpose(1, 2)
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_paraformer_conv1d_relu_production_tactic(self, dtype):
        x = torch.randn(1, 502, 512, device="cuda", dtype=dtype)
        weight = torch.randn(512, 3, 512, device="cuda", dtype=dtype)
        bias = torch.randn(512, device="cuda", dtype=dtype)

        output = oasr.conv1d_activation(x, weight, bias, 0)
        expected = F.relu(F.conv1d(x.transpose(1, 2), weight.permute(0, 2, 1), bias)).transpose(
            1, 2
        )

        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)

    def test_conv1d_destination_passing(self):
        x = torch.randn(2, 31, 64, device="cuda", dtype=torch.float16)
        weight = torch.randn(128, 3, 64, device="cuda", dtype=torch.float16)
        out = torch.empty(2, 16, 128, device="cuda", dtype=torch.float16)

        result = oasr.conv1d(x, weight, padding=1, stride=2, out=out)

        assert result.data_ptr() == out.data_ptr()

    @pytest.mark.parametrize(
        "shape",
        [
            (1, 3000, 80, 384, 3, 1, 1, 1),
            (1, 3000, 384, 384, 3, 1, 2, 1),
            (1, 3000, 128, 1280, 3, 1, 1, 1),
            (1, 3000, 1280, 1280, 3, 1, 2, 1),
            (1, 502, 512, 512, 3, 0, 1, 1),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_sm120_production_tactic_is_compiled(self, shape, dtype):
        cfg = select_default_conv1d_config(*shape, dtype, 120)
        assert cfg.compile_name != CONV2D_DEFAULT.compile_name
        assert cfg.compile_name in get_unique_conv2d_compile_configs(120)

    def test_unmeasured_shape_uses_default(self):
        shape = (2, 3000, 80, 384, 3, 1, 1, 1)
        assert select_default_conv1d_config(*shape, torch.float16, 120) is CONV2D_DEFAULT
        assert select_default_conv1d_config(*shape, torch.bfloat16, 120) is CONV2D_DEFAULT
        assert select_default_conv1d_config(*shape, torch.float16, 80) is CONV2D_DEFAULT

    def test_the_tables_are_registered_per_sm_family(self):
        """The Conv1D half of the same defect as the GEMM heuristic: the selector
        opened with ``if sm != 120``, so which architectures are measured was a
        branch with one possible answer.  It is these dicts' keys now, and a key
        outside the compiled families would be data no call can reach."""
        for registry in (_CONV1D_HEURISTIC_RULES, _CONV1D_ACTIVATION_HEURISTIC_RULES):
            assert registry, "no Conv1D rule table is registered at all"
            assert set(registry) <= set(_TARGET_SMS), (
                f"tables registered for {sorted(set(registry) - set(_TARGET_SMS))}, "
                f"which _SM_FAMILY never resolves to"
            )

    def test_every_table_only_names_tiles_its_own_arch_compiles(self):
        """A rule naming a config outside its arch's emitted set raises
        ``AttributeError: Module has no function …`` on the first call that hits
        it — on that architecture only.  Both sides are pure functions of ``sm``,
        so every registered table is checked from any box."""
        for registry in (_CONV1D_HEURISTIC_RULES, _CONV1D_ACTIVATION_HEURISTIC_RULES):
            for sm, by_dtype in registry.items():
                compiled = get_unique_conv2d_compile_configs(sm)
                for dtype, by_shape in by_dtype.items():
                    for shape, cfg in by_shape.items():
                        where = f"sm{sm} {dtype} {shape}"
                        assert cfg.kSmVersion == sm, (
                            f"{where}: registered under sm{sm} but names a "
                            f"kSmVersion={cfg.kSmVersion} config"
                        )
                        assert (
                            cfg.compile_name in compiled
                        ), f"{where}: {cfg.compile_name} is not in sm{sm}'s emitted set"

    def test_an_untuned_arch_is_counted_not_silent(self):
        """Conv1D has no per-shape miss table, so an architecture with no rules at
        all was invisible in every counter — ``format_gap_report`` said "every
        call reached an OASR kernel" while every conv1d ran the fallback tile."""
        sm = next((s for s in _TARGET_SMS if s not in _CONV1D_HEURISTIC_RULES), None)
        if sm is None:
            pytest.skip("every compiled SM family has a tuned Conv1D table")
        shape = (1, 3000, 80, 384, 3, 1, 1, 1)
        reset_heuristic_stats()
        assert select_default_conv1d_config(*shape, torch.float16, sm) is CONV2D_DEFAULT
        assert heuristic_inactive() == {sm: 1}
        reset_heuristic_stats()
        select_default_conv1d_config(*shape, torch.float16, 120)
        assert not heuristic_inactive()

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_sm120_paraformer_activation_tactic_is_compiled(self, dtype):
        shape = (1, 502, 512, 512, 3, 0, 1, 1)
        cfg = select_default_conv1d_activation_config(*shape, dtype, 120)
        assert cfg.compile_name != CONV2D_DEFAULT.compile_name
        assert cfg.compile_name in get_unique_conv2d_compile_configs(120)


class TestDepthwiseConv1D:
    """Tests for oasr.depthwise_conv1d() functional API."""

    @pytest.mark.parametrize(
        "batch_size,seq_len,channels,kernel_size",
        [
            (1, 64, 128, 3),
            (2, 128, 256, 7),
            (4, 256, 512, 31),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_depthwise_conv1d(self, batch_size, seq_len, channels, kernel_size, dtype):
        padding = (kernel_size - 1) // 2

        x = torch.randn(batch_size, seq_len, channels, device="cuda", dtype=dtype)
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype)
        bias = torch.randn(channels, device="cuda", dtype=dtype)

        output = oasr.depthwise_conv1d(x, weight, bias, padding)

        # PyTorch reference
        x_nchw = x.permute(0, 2, 1)
        weight_pt = weight.permute(1, 0).view(channels, 1, kernel_size)
        ref_nchw = F.conv1d(
            x_nchw, weight_pt, bias=bias, stride=1, padding=padding, groups=channels
        )
        expected = ref_nchw.permute(0, 2, 1)

        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_depthwise_conv1d_destination_passing(self, dtype):
        """Test depthwise conv1d with pre-allocated output tensor."""
        batch_size, seq_len, channels, kernel_size = 2, 128, 256, 7
        padding = (kernel_size - 1) // 2

        x = torch.randn(batch_size, seq_len, channels, device="cuda", dtype=dtype)
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype)
        bias = torch.randn(channels, device="cuda", dtype=dtype)
        out = torch.empty(batch_size, seq_len, channels, device="cuda", dtype=dtype)

        result = oasr.depthwise_conv1d(x, weight, bias, padding, out=out)

        assert result.data_ptr() == out.data_ptr()

    @pytest.mark.parametrize("padding", [(8, 2), (10, 0), (0, 10)])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_asymmetric_padding(self, padding, dtype):
        batch_size, seq_len, channels, kernel_size = 2, 37, 128, 11
        x = torch.randn(batch_size, seq_len, channels, device="cuda", dtype=dtype)
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype)
        bias = torch.randn(channels, device="cuda", dtype=dtype)

        output = oasr.depthwise_conv1d(x, weight, bias, padding)
        expected = F.conv1d(
            F.pad(x.transpose(1, 2), padding),
            weight.T.unsqueeze(1),
            bias,
            groups=channels,
        ).transpose(1, 2)

        assert output.shape == x.shape
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float16])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_fused_fsmn_mask_and_input(self, mask_dtype, dtype):
        batch_size, seq_len, channels, kernel_size = 2, 43, 128, 11
        padding = (7, 3)
        x = torch.randn(batch_size, seq_len, channels, device="cuda", dtype=dtype)
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype)
        # Include internal holes, not only right padding: this catches applying
        # the mask only after convolution instead of on every input tap.
        mask_bool = torch.rand(batch_size, seq_len, 1, device="cuda") > 0.25
        mask = mask_bool if mask_dtype is torch.bool else mask_bool.to(dtype)

        output = oasr.depthwise_conv1d(
            x,
            weight,
            padding=padding,
            mask=mask,
            add_input=True,
        )
        masked = x * mask
        conv = F.conv1d(
            F.pad(masked.transpose(1, 2), padding),
            weight.T.unsqueeze(1),
            groups=channels,
        ).transpose(1, 2)
        expected = (conv + masked) * mask

        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_asymmetric_silu(self, dtype):
        seq_len, channels, kernel_size = 31, 128, 7
        padding = (5, 1)
        x = torch.randn(1, seq_len, channels, device="cuda", dtype=dtype)
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype)
        bias = torch.randn(channels, device="cuda", dtype=dtype)

        output = oasr.depthwise_conv1d_silu(x, weight, bias, padding)
        expected = F.silu(
            F.conv1d(
                F.pad(x.transpose(1, 2), padding),
                weight.T.unsqueeze(1),
                bias,
                groups=channels,
            )
        ).transpose(1, 2)
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("operand", ["input", "weight", "bias", "out"])
    @pytest.mark.parametrize("op", ["plain", "fsmn", "silu"])
    def test_an_unaligned_operand_takes_the_scalar_path(self, op, operand, dtype):
        """A whole-vector channel count does not put an operand on a vector boundary.

        Both launchers chose the vector kernel on the channel count alone, so an
        operand that is an odd-offset view of a larger buffer faulted with
        ``misaligned address`` -- which also poisons the CUDA context for the
        rest of the process.
        """
        batch_size, seq_len, channels, kernel_size = 2, 37, 128, 11
        operands = {
            "input": torch.randn(batch_size, seq_len, channels, device="cuda", dtype=dtype),
            "weight": torch.randn(kernel_size, channels, device="cuda", dtype=dtype),
            "bias": torch.randn(channels, device="cuda", dtype=dtype),
            "out": torch.empty(batch_size, seq_len, channels, device="cuda", dtype=dtype),
        }
        conv = oasr.depthwise_conv1d_silu if op == "silu" else oasr.depthwise_conv1d
        kwargs = {"padding": (8, 2)}
        if op == "fsmn":
            kwargs["mask"] = torch.rand(batch_size, seq_len, 1, device="cuda") > 0.25
            kwargs["add_input"] = True
        expected = conv(**operands, **kwargs).clone()

        aligned = operands[operand]
        shifted = torch.empty(aligned.numel() + 1, device="cuda", dtype=dtype)[1:]
        operands[operand] = shifted.view(aligned.shape).copy_(aligned)
        assert operands[operand].data_ptr() % 16 != 0
        # Nothing the first call left behind may stand in for this one's output.
        operands["out"].fill_(float("nan"))

        output = conv(**operands, **kwargs)
        torch.testing.assert_close(output, expected, **tol(dtype))


class TestDepthwiseConv1DVarlen:
    """``oasr.depthwise_conv1d_varlen``: each packed segment convolved alone.

    The oracle is the dense kernel over the segment by itself, with ``left``
    rows of ``fill`` prepended -- the context a padded forward gives a row --
    and the two must agree bit for bit: the varlen kernel accumulates the same
    taps in the same order.  An empty segment, a one-frame one and one shorter
    than the kernel sit among the others.
    """

    LENGTHS = [37, 1, 0, 120, 15, 14, 3]

    @staticmethod
    def _segments(lengths, channels, dtype):
        cu = [0]
        for t in lengths:
            cu.append(cu[-1] + t)
        x = torch.randn(cu[-1], channels, device="cuda", dtype=dtype)
        return x, torch.tensor(cu, device="cuda", dtype=torch.int32)

    @pytest.mark.parametrize("channels", [256, 72, 13])
    @pytest.mark.parametrize(
        "kernel_size,padding", [(15, (14, 0)), (15, (7, 7)), (3, (1, 1)), (31, (30, 0))]
    )
    @pytest.mark.parametrize("with_fill", [True, False])
    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_each_segment_is_the_dense_kernel_alone(
        self, channels, kernel_size, padding, with_fill, with_bias, dtype
    ):
        torch.manual_seed(0)
        x, cu = self._segments(self.LENGTHS, channels, dtype)
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype) * 0.3
        bias = torch.randn(channels, device="cuda", dtype=dtype) if with_bias else None
        fill = torch.randn(channels, device="cuda", dtype=dtype) if with_fill else None

        out = oasr.depthwise_conv1d_varlen(
            x, weight, bias, padding, cu_seqlens=cu, max_seqlen=max(self.LENGTHS), fill=fill
        )

        left, right = padding
        bounds = cu.tolist()
        for start, end in zip(bounds[:-1], bounds[1:]):
            if start == end:
                continue
            segment = x[start:end].unsqueeze(0)
            if fill is not None:
                context = fill.view(1, 1, -1).expand(1, left, -1)
                segment = torch.cat((context, segment), dim=1).contiguous()
                ref = oasr.depthwise_conv1d(segment, weight, bias, (0, right))
            else:
                ref = oasr.depthwise_conv1d(segment, weight, bias, (left, right))
            assert torch.equal(out[start:end], ref[0])

    @staticmethod
    def _seq_ids(cu, total):
        """Each row's segment, ``-1`` past the last one."""
        ids = torch.full((total,), -1, dtype=torch.int32)
        bounds = cu.tolist()
        for s, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            ids[start:end] = s
        return ids.to(cu.device)

    @pytest.mark.parametrize("channels", [256, 13])
    @pytest.mark.parametrize("kernel_size,padding", [(15, (14, 0)), (15, (7, 7)), (3, (1, 1))])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_one_block_per_row_is_the_per_segment_launch(
        self, channels, kernel_size, padding, dtype
    ):
        """``seq_ids`` changes the grid, not a value: bit for bit the same rows,
        and the rows past the last segment -- a capacity's padding -- zero."""
        torch.manual_seed(3)
        x, cu = self._segments(self.LENGTHS, channels, dtype)
        total = int(cu[-1])
        padded = torch.cat((x, torch.randn(9, channels, device="cuda", dtype=dtype)))
        weight = torch.randn(kernel_size, channels, device="cuda", dtype=dtype) * 0.3
        bias = torch.randn(channels, device="cuda", dtype=dtype)
        fill = torch.randn(channels, device="cuda", dtype=dtype)

        by_segment = oasr.depthwise_conv1d_varlen(
            x, weight, bias, padding, cu_seqlens=cu, max_seqlen=max(self.LENGTHS), fill=fill
        )
        by_row = oasr.depthwise_conv1d_varlen(
            padded,
            weight,
            bias,
            padding,
            cu_seqlens=cu,
            max_seqlen=0,
            fill=fill,
            seq_ids=self._seq_ids(cu, total + 9),
        )
        assert torch.equal(by_row[:total], by_segment)
        assert torch.equal(by_row[total:], torch.zeros_like(by_row[total:]))

    def test_a_row_its_id_does_not_hold_is_zero(self):
        """An id past the segments, or naming a segment the row is not in, is
        written as zero rather than read out of bounds."""
        x, cu = self._segments([4, 3], 64, torch.float16)
        weight = torch.randn(3, 64, device="cuda", dtype=torch.float16)
        ids = torch.tensor([0, 0, 0, 0, 1, 7, 0], device="cuda", dtype=torch.int32)
        out = oasr.depthwise_conv1d_varlen(
            x, weight, None, 1, cu_seqlens=cu, max_seqlen=0, seq_ids=ids
        )
        ref = oasr.depthwise_conv1d_varlen(x, weight, None, 1, cu_seqlens=cu, max_seqlen=4)
        assert torch.equal(out[:5], ref[:5])
        assert torch.equal(out[5:], torch.zeros_like(out[5:]))

    def test_seq_ids_must_cover_every_row(self):
        x, cu = self._segments([5], 64, torch.float16)
        weight = torch.randn(3, 64, device="cuda", dtype=torch.float16)
        ids = torch.zeros(4, device="cuda", dtype=torch.int32)
        with pytest.raises(Exception, match="one entry per row"):
            oasr.depthwise_conv1d_varlen(
                x, weight, None, 1, cu_seqlens=cu, max_seqlen=5, seq_ids=ids
            )

    def test_one_block_per_row_takes_more_segments_than_a_grid_has_rows(self):
        """The 65535-segment limit is the per-segment grid's; a launch by row has none."""
        weight = torch.randn(3, 64, device="cuda", dtype=torch.float16)
        cu = torch.arange(70001, device="cuda", dtype=torch.int32)
        x = torch.randn(70000, 64, device="cuda", dtype=torch.float16)
        ids = torch.arange(70000, device="cuda", dtype=torch.int32)
        out = oasr.depthwise_conv1d_varlen(
            x, weight, None, 1, cu_seqlens=cu, max_seqlen=0, seq_ids=ids
        )
        # Every segment is one row, so only the centre tap reads it.
        ref = (x.float() * weight[1].float()).to(torch.float16)
        assert torch.equal(out, ref)

    def test_destination_passing_and_rows_outside_every_segment(self):
        """``out`` is written in place, and only the segments' rows of it."""
        x, cu = self._segments([5, 9], 64, torch.float16)
        weight = torch.randn(3, 64, device="cuda", dtype=torch.float16)
        out = torch.full((16, 64), 7.0, device="cuda", dtype=torch.float16)
        got = oasr.depthwise_conv1d_varlen(
            torch.cat((x, x[:2])), weight, None, 1, out, cu_seqlens=cu, max_seqlen=9
        )
        assert got.data_ptr() == out.data_ptr()
        assert torch.equal(out[14:], torch.full_like(out[14:], 7.0))

    def test_a_padding_that_changes_the_length_is_refused(self):
        x, cu = self._segments([5], 64, torch.float16)
        weight = torch.randn(15, 64, device="cuda", dtype=torch.float16)
        with pytest.raises(Exception, match="length-preserving"):
            oasr.depthwise_conv1d_varlen(x, weight, None, (14, 2), cu_seqlens=cu, max_seqlen=5)

    def test_more_segments_than_a_grid_has_rows_are_refused(self):
        x = torch.empty(0, 64, device="cuda", dtype=torch.float16)
        weight = torch.randn(3, 64, device="cuda", dtype=torch.float16)
        cu = torch.zeros(65537, device="cuda", dtype=torch.int32)
        with pytest.raises(Exception, match="at most 65535 segments"):
            oasr.depthwise_conv1d_varlen(x, weight, None, 1, cu_seqlens=cu, max_seqlen=0)

    @pytest.mark.parametrize("left", [14, 0])
    def test_the_layer_torch_path_agrees(self, left):
        """``DepthwiseConv1d.forward_varlen``'s per-segment torch path is the
        kernel's oracle on CPU; here both run on the same CUDA input."""
        from oasr.layers._backend import layers_backend_override
        from oasr.layers.conv import DepthwiseConv1d

        torch.manual_seed(1)
        layer = DepthwiseConv1d(64, 15).to("cuda", torch.float16)
        x, cu = self._segments(self.LENGTHS, 64, torch.float16)
        fill = torch.randn(64, device="cuda", dtype=torch.float16) if left else None
        padding = (left, 14 - left)
        kernel = layer.forward_varlen(x, cu, max(self.LENGTHS), fill=fill, padding=padding)
        with layers_backend_override("torch"):
            torch_path = layer.forward_varlen(x, cu, max(self.LENGTHS), fill=fill, padding=padding)
        rows = torch.cat(
            [torch.arange(a, b) for a, b in zip(cu.tolist()[:-1], cu.tolist()[1:])]
        ).to("cuda")
        torch.testing.assert_close(
            kernel.index_select(0, rows), torch_path.index_select(0, rows), rtol=1e-2, atol=1e-2
        )

    def test_the_layer_torch_path_agrees_by_row(self):
        """With ``seq_ids`` both paths zero the rows outside every segment."""
        from oasr.layers._backend import layers_backend_override
        from oasr.layers.conv import DepthwiseConv1d

        torch.manual_seed(2)
        layer = DepthwiseConv1d(64, 15).to("cuda", torch.float16)
        x, cu = self._segments(self.LENGTHS, 64, torch.float16)
        x = torch.cat((x, torch.randn(5, 64, device="cuda", dtype=torch.float16)))
        ids = self._seq_ids(cu, x.size(0))
        fill = torch.randn(64, device="cuda", dtype=torch.float16)
        kernel = layer.forward_varlen(x, cu, 0, fill=fill, padding=(14, 0), seq_ids=ids)
        with layers_backend_override("torch"):
            torch_path = layer.forward_varlen(x, cu, 0, fill=fill, padding=(14, 0), seq_ids=ids)
        torch.testing.assert_close(kernel, torch_path, rtol=1e-2, atol=1e-2)
        assert torch.equal(kernel[-5:], torch.zeros_like(kernel[-5:]))


class TestCausalConv1D:
    """``oasr.causal_conv1d``: one streaming chunk, with its state carried in place.

    The oracle is the whole utterance at once: chunks of any length, fed in
    order, must give the full causal convolution and leave the state holding the
    last ``K - 1`` inputs.  The state is a copy, so it is compared exactly.
    """

    @staticmethod
    def _whole(x, w, b):
        K, C = w.shape[-1], x.shape[-1]
        y = F.conv1d(
            F.pad(x.transpose(1, 2).float(), (K - 1, 0)),
            w.float(),
            None if b is None else b.float(),
            groups=C,
        )
        return y.transpose(1, 2)

    @staticmethod
    def _tail(state0, x):
        return torch.cat([state0, x], dim=1)[:, -state0.shape[1] :]

    #: Chunks shorter than the state (a shift), as long, and longer.
    @pytest.mark.parametrize("chunks", [(1, 1, 3, 2, 1), (14, 14), (3, 20, 7)])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_chunks_reproduce_the_whole_utterance(self, chunks, dtype):
        torch.manual_seed(sum(chunks))
        B, C, K = 3, 96, 15
        x = torch.randn(B, sum(chunks), C, device="cuda", dtype=dtype)
        w = torch.randn(C, 1, K, device="cuda", dtype=dtype) / K
        b = torch.randn(C, device="cuda", dtype=dtype)
        state = torch.zeros(B, K - 1, C, device="cuda", dtype=dtype)
        state0 = state.clone()

        outs, t = [], 0
        for n in chunks:
            outs.append(oasr.causal_conv1d(x[:, t : t + n], state, w, b))
            t += n

        torch.testing.assert_close(
            torch.cat(outs, dim=1).float(), self._whole(x, w, b), rtol=2e-2, atol=2e-2
        )
        assert torch.equal(state, self._tail(state0, x))

    def test_the_state_shift_is_exact_under_co_tenant_load(self):
        """A chunk shorter than the state shifts it down: position ``s`` takes
        ``s + L``.  Every position had a thread of its own, so whether a thread
        read its source before another overwrote it was the scheduler's choice;
        with a GEMM on another stream the state came back wrong in ~60% of calls
        (2 in 20 alone).  One thread per channel column now shifts in order."""
        torch.manual_seed(0)
        B, C, K, L = 64, 2048, 31, 1
        x = torch.randn(B, L, C, device="cuda", dtype=torch.float16)
        w = torch.randn(C, 1, K, device="cuda", dtype=torch.float16)
        state0 = torch.randn(B, K - 1, C, device="cuda", dtype=torch.float16)
        want = self._tail(state0, x)
        hog = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())

        wrong = 0
        for _ in range(20):
            with torch.cuda.stream(side):
                hog @ hog
            state = state0.clone()
            oasr.causal_conv1d(x, state, w)
            torch.cuda.synchronize()
            wrong += int(not torch.equal(state, want))
        assert wrong == 0, f"the state came back wrong in {wrong} of 20 calls"

    def test_kernel_size_one_has_no_state(self):
        """An empty state used to be a zero-block launch, which CUDA refuses."""
        x = torch.randn(2, 5, 64, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 1, 1, device="cuda", dtype=torch.float16)
        state = torch.empty(2, 0, 64, device="cuda", dtype=torch.float16)
        y = oasr.causal_conv1d(x, state, w)
        torch.testing.assert_close(y, x * w[:, 0, 0], rtol=1e-3, atol=1e-3)

    def test_a_state_of_the_wrong_shape_is_refused(self):
        """It was read and written as [B, K - 1, C] whatever its shape."""
        x = torch.randn(2, 4, 64, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 1, 15, device="cuda", dtype=torch.float16)
        state = torch.zeros(2, 2, 64, device="cuda", dtype=torch.float16)
        with pytest.raises(RuntimeError, match=r"state must be \[B, K - 1, C\]"):
            oasr.causal_conv1d(x, state, w)

    def test_an_output_sharing_the_input_is_refused(self):
        """The state update reads the input after the convolution wrote ``out``."""
        x = torch.randn(2, 4, 64, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 1, 15, device="cuda", dtype=torch.float16)
        state = torch.zeros(2, 14, 64, device="cuda", dtype=torch.float16)
        with pytest.raises(RuntimeError, match="must not share memory"):
            oasr.causal_conv1d(x, state, w, out=x)


class TestPointwiseConv1dLayer:
    """Tests for oasr.layers.PointwiseConv1d (delegates to oasr.gemm)."""

    @pytest.mark.parametrize(
        "batch_size,seq_len,in_channels,out_channels",
        [
            (2, 128, 256, 512),
            (4, 256, 512, 256),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_pointwise_conv1d_layer(self, batch_size, seq_len, in_channels, out_channels, dtype):
        layer = oasr.PointwiseConv1d(in_channels, out_channels, bias=True).cuda().to(dtype)
        x = torch.randn(batch_size, seq_len, in_channels, device="cuda", dtype=dtype)

        output = layer(x)

        assert output.shape == (batch_size, seq_len, out_channels)
        # Reference via plain matmul with the same weights
        weight = layer.weight.squeeze(-1)  # [out_channels, in_channels]
        x_flat = x.reshape(-1, in_channels)
        expected = torch.matmul(x_flat, weight.T)
        if layer.bias is not None:
            expected = expected + layer.bias
        expected = expected.reshape(batch_size, seq_len, out_channels)
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)


class TestConv2D:
    """Tests for oasr.conv2d() functional API."""

    @pytest.mark.parametrize(
        "N,H,W,IC,K,R,S",
        [
            (1, 32, 32, 16, 32, 3, 3),
            (2, 16, 16, 32, 64, 3, 3),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_conv2d(self, N, H, W, IC, K, R, S, dtype):
        pad_h, pad_w = 1, 1
        stride_h, stride_w = 1, 1
        dilation_h, dilation_w = 1, 1

        # NHWC layout
        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        # KRSC layout
        filt = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)

        output = oasr.conv2d(
            x,
            filt,
            bias=None,
            pad_h=pad_h,
            pad_w=pad_w,
            stride_h=stride_h,
            stride_w=stride_w,
            dilation_h=dilation_h,
            dilation_w=dilation_w,
        )

        P = (H + 2 * pad_h - dilation_h * (R - 1) - 1) // stride_h + 1
        Q = (W + 2 * pad_w - dilation_w * (S - 1) - 1) // stride_w + 1
        assert output.shape == (N, P, Q, K)

    def test_untuned_tile_is_the_narrowest_covering_n_extent(self):
        """``select_default_conv2d_config`` may only narrow the default's N tile.

        Same M and K extents and stage count, so the grid and the accumulation
        order are the default's; and the narrowest compiled N extent that still
        covers the output channels, so no CTA computes columns it discards.
        """
        sm = _get_target_sm()
        default = CONV2D_DEFAULT
        if not isinstance(default, CutlassConv2dConfig):
            pytest.skip("a CUTLASS 3.x architecture keeps its default tile")
        mainloop = (default.block_m, default.block_k, default.warp_k, default.kStages)
        widths = sorted(
            {
                cfg.block_n
                for cfg in get_unique_conv2d_compile_configs(sm).values()
                if (cfg.block_m, cfg.block_k, cfg.warp_k, cfg.kStages) == mainloop
            }
        )
        for k in (1, 8, 16, 31, 32, 33, 48, 64, 65, 96, 128, 129, 512):
            cfg = select_default_conv2d_config(k, sm)
            assert cfg.compile_name in get_unique_conv2d_compile_configs(sm)
            assert (cfg.block_m, cfg.block_k, cfg.warp_k, cfg.kStages) == mainloop
            covering = [n for n in widths if k <= n < default.block_n]
            if covering:
                assert cfg.block_n == covering[0], f"K={k}: block_n {cfg.block_n}"
            else:
                assert cfg is default, f"K={k}: {cfg.compile_name}"

    @pytest.mark.parametrize("K", [8, 32, 64])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_untuned_tile_is_bit_identical_to_the_default(self, K, dtype):
        """Narrowing the N tile is a pure speed choice (Zipformer's ``8 -> 32``
        encoder_embed conv: 3.0x), so the default tile is an exact oracle."""
        if select_default_conv2d_config(K, _get_target_sm()) is CONV2D_DEFAULT:
            pytest.skip(f"no narrower compiled tile covers K={K} on this architecture")
        torch.manual_seed(0)
        x = torch.randn(3, 41, 80, 8, device="cuda", dtype=dtype)
        w = torch.randn(K, 3, 3, 8, device="cuda", dtype=dtype) * 0.1
        b = torch.randn(K, device="cuda", dtype=dtype)
        module = _get_conv2d_module()

        got = oasr.conv2d(x, w, b, stride_h=2, stride_w=2)
        want = torch.full_like(got, float("nan"))
        getattr(module, conv2d_func_name(CONV2D_DEFAULT))(want, x, w, b, 0, 0, 2, 2, 1, 1)
        assert torch.equal(got, want)

        got = oasr.conv2d_activation(x, w, b, activation_type=0, stride_h=2, stride_w=2)
        want = torch.full_like(got, float("nan"))
        getattr(module, conv2d_activation_func_name(CONV2D_DEFAULT))(
            want, x, w, b, 0, 0, 0, 2, 2, 1, 1
        )
        assert torch.equal(got, want)


class TestGroupedConv2D:
    """Grouped/depthwise direct NHWC kernel and 1x1 GEMM specialization."""

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "N,H,W,IC,K,R,S,pad,stride,groups",
        [
            (2, 31, 17, 16, 16, 3, 3, 1, 1, 16),
            (1, 25, 13, 128, 128, 7, 7, 3, 1, 128),
            (2, 19, 11, 16, 32, 3, 3, 1, 2, 4),
            (1, 13, 9, 8, 8, 5, 5, 2, 1, 2),
        ],
    )
    def test_grouped_conv2d(self, dtype, N, H, W, IC, K, R, S, pad, stride, groups):
        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        weight = torch.randn(K, R, S, IC // groups, device="cuda", dtype=dtype)
        bias = torch.randn(K, device="cuda", dtype=dtype)

        got = oasr.conv2d(x, weight, bias, pad, pad, stride, stride, groups=groups)
        ref = F.conv2d(
            x.permute(0, 3, 1, 2),
            weight.permute(0, 3, 1, 2),
            bias,
            padding=pad,
            stride=stride,
            groups=groups,
        ).permute(0, 2, 3, 1)

        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
        assert got.is_contiguous()

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "N,H,W,C,pad_h,pad_w",
        [
            (2, 14, 19, 128, 3, 3),  # Zipformer's ConvNeXt, offline
            (2, 14, 19, 128, 0, 3),  # ... streaming (left context is cached, not padded)
            (1, 11, 40, 64, 3, 3),  # more than one 32-column tile
            (3, 9, 5, 40, 3, 3),  # a channel group running past the last channel
        ],
    )
    def test_tiled_depthwise_7x7(self, dtype, N, H, W, C, pad_h, pad_w):
        """The shared-memory tiled path (stride-1, undilated 7x7 depthwise)."""
        x = torch.randn(N, H, W, C, device="cuda", dtype=dtype)
        weight = torch.randn(C, 7, 7, 1, device="cuda", dtype=dtype)
        bias = torch.randn(C, device="cuda", dtype=dtype)
        got = oasr.conv2d(x, weight, bias, pad_h, pad_w, 1, 1, groups=C)
        ref = F.conv2d(
            x.permute(0, 3, 1, 2).float(),
            weight.permute(0, 3, 1, 2).float(),
            bias.float(),
            padding=(pad_h, pad_w),
            groups=C,
        ).permute(0, 2, 3, 1)
        torch.testing.assert_close(got.float(), ref, rtol=2e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_tiled_depthwise_staging_paths_agree(self, dtype):
        """A misaligned input takes the element-wise staging; the result must be
        bit-identical to the 16-byte staging of the same values."""
        x = torch.randn(2, 12, 19, 128, device="cuda", dtype=dtype)
        weight = torch.randn(128, 7, 7, 1, device="cuda", dtype=dtype)
        bias = torch.randn(128, device="cuda", dtype=dtype)
        backing = torch.empty(x.numel() + 1, device="cuda", dtype=dtype)
        shifted = backing[1:].view_as(x)  # 2-byte offset: not 16-byte aligned
        shifted.copy_(x)
        aligned = oasr.conv2d(x, weight, bias, 3, 3, 1, 1, groups=128)
        unaligned = oasr.conv2d(shifted, weight, bias, 3, 3, 1, 1, groups=128)
        assert torch.equal(aligned, unaligned)

    @pytest.mark.parametrize(
        "activation,fn",
        [(0, F.relu), (1, lambda x: F.gelu(x, approximate="tanh")), (2, F.silu)],
    )
    def test_grouped_conv2d_activation(self, activation, fn):
        x = torch.randn(2, 23, 13, 16, device="cuda", dtype=torch.float16)
        weight = torch.randn(16, 3, 3, 1, device="cuda", dtype=torch.float16)
        bias = torch.randn(16, device="cuda", dtype=torch.float16)

        got = oasr.conv2d_activation(x, weight, bias, activation, 1, 1, groups=16)
        ref = fn(
            F.conv2d(
                x.permute(0, 3, 1, 2),
                weight.permute(0, 3, 1, 2),
                bias,
                padding=1,
                groups=16,
            )
        ).permute(0, 2, 3, 1)
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_pointwise_conv2d_uses_destination(self, dtype):
        x = torch.randn(2, 17, 9, 64, device="cuda", dtype=dtype)
        weight = torch.randn(128, 1, 1, 64, device="cuda", dtype=dtype)
        bias = torch.randn(128, device="cuda", dtype=dtype)
        out = torch.empty(2, 17, 9, 128, device="cuda", dtype=dtype)

        got = oasr.conv2d(x, weight, bias, out=out)
        ref = F.conv2d(x.permute(0, 3, 1, 2), weight.permute(0, 3, 1, 2), bias).permute(0, 2, 3, 1)
        assert got.data_ptr() == out.data_ptr()
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    def test_invalid_groups_rejected_before_jit(self):
        x = torch.randn(1, 5, 5, 8, device="cuda", dtype=torch.float16)
        weight = torch.randn(8, 3, 3, 2, device="cuda", dtype=torch.float16)
        with pytest.raises(ValueError, match="must divide"):
            oasr.conv2d(x, weight, groups=3)

    #: Image heights for a 23-row batch: whole, cut, empty, and past the image.
    HEIGHTS = [23, 9, 0, 40]

    @staticmethod
    def _operands(K, R, groups, dtype, heights):
        """``(x, x masked, weight, bias, lengths)``: NaN where ``x`` must not be read."""
        torch.manual_seed(K + R + groups)
        x = torch.randn(4, 23, 17, 32, device="cuda", dtype=dtype)
        weight = torch.randn(K, R, R, 32 // groups, device="cuda", dtype=dtype) * 0.3
        bias = torch.randn(K, device="cuda", dtype=dtype)
        if heights is None:
            return x, x, weight, bias, None
        lengths = torch.tensor(heights, device="cuda")
        past = (torch.arange(23, device="cuda") >= lengths[:, None])[:, :, None, None]
        return (
            x.masked_fill(past, float("nan")),
            x.masked_fill(past, 0.0),
            weight,
            bias,
            lengths,
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("heights", [None, HEIGHTS], ids=["whole", "heights"])
    @pytest.mark.parametrize(
        "pads", [((2, 1), (2, 1)), ((0, 0), (2, 1)), ((3, 0), (0, 2))], ids=["both", "freq", "mix"]
    )
    @pytest.mark.parametrize(
        "K,R,stride,groups",
        [(32, 3, 2, 32), (32, 7, 1, 32), (32, 5, 1, 32), (64, 3, 2, 8)],
        ids=["nemotron-3x3", "tiled-7x7", "runtime-5x5", "grouped"],
    )
    def test_own_padding_and_heights_equal_a_masked_padded_copy(
        self, K, R, stride, groups, pads, heights, dtype
    ):
        """The same kernel on a copy that was masked and padded by hand, bit for bit."""
        dirty, clean, weight, bias, lengths = self._operands(K, R, groups, dtype, heights)
        copy = F.pad(clean, (0, 0, *pads[1], *pads[0]))
        got = oasr.conv2d(
            dirty, weight, bias, *pads, stride, stride, groups=groups, lengths=lengths
        )
        want = oasr.conv2d(copy, weight, bias, 0, 0, stride, stride, groups=groups)
        assert torch.equal(got, want)
        got = oasr.conv2d_activation(
            dirty, weight, bias, 2, *pads, stride, stride, groups=groups, lengths=lengths
        )
        want = oasr.conv2d_activation(copy, weight, bias, 2, 0, 0, stride, stride, groups=groups)
        assert torch.equal(got, want)

    def test_a_split_batch_keeps_its_own_heights(self, monkeypatch):
        """An oversized batch runs as several launches, each with its rows' heights."""
        import oasr.functionals.conv as fc

        x, _, weight, bias, lengths = self._operands(32, 3, 32, torch.float16, self.HEIGHTS)
        args = (x, weight, bias, (2, 1), (2, 1), 2, 2)
        whole = oasr.conv2d(*args, groups=32, lengths=lengths)
        whole_act = oasr.conv2d_activation(*args[:3], 0, *args[3:], groups=32, lengths=lengths)
        monkeypatch.setattr(fc, "_MAX_LAUNCH_TENSOR_BYTES", x.stride(0) * x.element_size())
        assert len(fc._row_slices("conv2d", x, whole)) == 4
        assert torch.equal(oasr.conv2d(*args, groups=32, lengths=lengths), whole)
        split_act = oasr.conv2d_activation(*args[:3], 0, *args[3:], groups=32, lengths=lengths)
        assert torch.equal(split_act, whole_act)

    @pytest.mark.parametrize("extra", ["trailing", "lengths"])
    def test_a_dense_call_refuses_what_its_backends_cannot_take(self, extra):
        x = torch.randn(1, 9, 9, 8, device="cuda", dtype=torch.float16)
        weight = torch.randn(8, 3, 3, 8, device="cuda", dtype=torch.float16)
        lengths = torch.tensor([4], device="cuda") if extra == "lengths" else None
        pad = (2, 1) if extra == "trailing" else 1
        for fn in (oasr.conv2d, oasr.conv2d_activation):
            with pytest.raises(ValueError, match="symmetric padding and no lengths"):
                fn(x, weight, pad_h=pad, lengths=lengths)


class TestSmallChannelConv2D:
    """The direct kernel for a dense convolution of at most nine input taps.

    Reached through the grouped launcher at ``groups=1`` -- what the dispatch
    calls on an SM in ``_SMALL_CHANNEL_SMS`` -- so it is checked on every
    architecture, gate or not.
    """

    CASES = [
        # N, H, W, IC, K, R, S, pad_h, pad_w, stride_h, stride_w
        (2, 41, 80, 1, 256, 3, 3, 0, 0, 2, 2),  # U2++ / WeNet Conv2dSubsampling, first layer
        (2, 37, 128, 1, 256, 3, 3, 1, 1, 2, 2),  # Nemotron's dw_striding stem, first layer
        (3, 29, 80, 1, 8, 3, 3, 0, 1, 1, 1),  # Zipformer's Conv2dSubsampling, first layer
        (1, 17, 23, 1, 64, 1, 9, 0, 4, 1, 1),  # a 1x9 window
        (2, 15, 21, 3, 32, 1, 3, 0, 1, 1, 2),  # three channels: taps walk (r, s, c)
        (1, 9, 7, 1, 2048, 3, 3, 1, 1, 1, 1),  # the widest output it serves
        # The 3x3 stems' tiled kernel at real lengths: more tiles than resident
        # CTAs (grid-stride), a ragged last tile, padding at both ends.
        (14, 833, 80, 1, 256, 3, 3, 0, 0, 2, 2),
        (5, 601, 128, 1, 256, 3, 3, 1, 1, 2, 2),
        (6, 413, 80, 1, 8, 3, 3, 0, 1, 1, 1),
    ]

    @staticmethod
    def _run(x, weight, bias, act, pad_h, pad_w, stride_h, stride_w, out):
        from oasr.functionals.conv import _get_grouped_conv2d_module

        _get_grouped_conv2d_module().grouped_conv2d_activation(
            out, x, weight, bias, act, pad_h, pad_w, stride_h, stride_w, 1, 1, 1, pad_h, pad_w, None
        )
        return out

    @staticmethod
    def _out_shape(x, weight, pad_h, pad_w, stride_h, stride_w):
        N, H, W, _ = x.shape
        K, R, S, _ = weight.shape
        return (N, (H + 2 * pad_h - R) // stride_h + 1, (W + 2 * pad_w - S) // stride_w + 1, K)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize(
        "act,fn",
        [(0, F.relu), (2, F.silu), (3, lambda t: t)],
        ids=["relu", "swish", "identity"],
    )
    def test_matches_fp32_reference(self, dtype, case, act, fn):
        N, H, W, IC, K, R, S, ph, pw, sh, sw = case
        torch.manual_seed(0)
        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        weight = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)
        bias = torch.randn(K, device="cuda", dtype=dtype)
        out = torch.empty(self._out_shape(x, weight, ph, pw, sh, sw), device="cuda", dtype=dtype)
        got = self._run(x, weight, bias, act, ph, pw, sh, sw, out)
        ref = fn(
            F.conv2d(
                x.permute(0, 3, 1, 2).float(),
                weight.permute(0, 3, 1, 2).float(),
                bias.float(),
                padding=(ph, pw),
                stride=(sh, sw),
            )
        ).permute(0, 2, 3, 1)
        tol = 1e-2 if dtype is torch.float16 else 4e-2
        torch.testing.assert_close(got.float(), ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("case", CASES)
    def test_bit_identical_to_the_generic_kernel(self, dtype, case):
        """An output 2 bytes off a 16-byte boundary falls back to groupedConv2dKernel;
        the two must agree exactly (same taps, same fmaf order, from the bias)."""
        N, H, W, IC, K, R, S, ph, pw, sh, sw = case
        torch.manual_seed(1)
        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        weight = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)
        bias = torch.randn(K, device="cuda", dtype=dtype)
        shape = self._out_shape(x, weight, ph, pw, sh, sw)
        fast = self._run(
            x, weight, bias, 0, ph, pw, sh, sw, torch.empty(shape, device="cuda", dtype=dtype)
        )
        backing = torch.empty(fast.numel() + 1, device="cuda", dtype=dtype)
        generic = self._run(x, weight, bias, 0, ph, pw, sh, sw, backing[1:].view(shape))
        assert torch.equal(fast, generic)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "case",
        [(3, 61, 40, 1, 64, 3, 3, 2, 2, 1, 1, 2, 2), (2, 50, 33, 1, 16, 3, 3, 1, 0, 2, 1, 3, 1)],
        ids=["dilated", "dilated-strided"],
    )
    def test_a_dilated_window_is_bit_identical_too(self, dtype, case):
        """The tiled 3x3 kernel reads dilated taps out of its shared-memory patch."""
        from oasr.functionals.conv import _get_grouped_conv2d_module

        N, H, W, IC, K, R, S, ph, pw, sh, sw, dh, dw = case
        torch.manual_seed(2)
        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        weight = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)
        bias = torch.randn(K, device="cuda", dtype=dtype)
        P = (H + 2 * ph - dh * (R - 1) - 1) // sh + 1
        Q = (W + 2 * pw - dw * (S - 1) - 1) // sw + 1
        mod = _get_grouped_conv2d_module()
        fast = torch.empty(N, P, Q, K, device="cuda", dtype=dtype)
        backing = torch.empty(fast.numel() + 1, device="cuda", dtype=dtype)
        generic = backing[1:].view(fast.shape)
        for out in (fast, generic):
            mod.grouped_conv2d_activation(
                out, x, weight, bias, 0, ph, pw, sh, sw, dh, dw, 1, ph, pw, None
            )
        assert torch.equal(fast, generic)

    def test_dispatch_takes_it_only_where_measured(self, monkeypatch):
        """The one-channel 3x3 stems on a measured SM, Zipformer's 1 -> 8 and the
        1 -> 256 of U2++ and Nemotron; not a wider 3x3 (unmeasured), not a wide
        output from another window (the general schedule lost there), not 18
        taps, not another SM family."""
        import oasr.functionals.conv as fc

        def half(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.float16)

        x = half(2, 41, 80, 1)
        k8, out8 = half(8, 3, 3, 1), half(2, 39, 78, 8)
        monkeypatch.setattr(fc, "_SMALL_CHANNEL_SMS", frozenset({_get_target_sm()}))
        assert fc._small_channel_eligible(x, k8, out8)
        assert fc._small_channel_eligible(x, half(256, 3, 3, 1), half(2, 20, 39, 256))
        assert not fc._small_channel_eligible(x, half(512, 3, 3, 1), half(2, 20, 39, 512))
        assert not fc._small_channel_eligible(x, half(64, 1, 9, 1), half(2, 41, 72, 64))
        assert fc._small_channel_eligible(x, half(8, 1, 9, 1), half(2, 41, 72, 8))
        assert not fc._small_channel_eligible(x, half(12, 3, 3, 1), half(2, 39, 78, 12))
        assert not fc._small_channel_eligible(half(2, 41, 80, 2), half(8, 3, 3, 2), out8)
        monkeypatch.setattr(fc, "_SMALL_CHANNEL_SMS", frozenset())
        assert not fc._small_channel_eligible(x, k8, out8)


class TestConv2DCudnn:
    """Tests for oasr.conv2d() with cuDNN backend (small IC, e.g. conformer subsampling)."""

    @pytest.mark.parametrize(
        "N,H,W,IC,K,R,S,pad_h,pad_w,stride_h,stride_w",
        [
            # IC=1: conformer subsampling first layer
            (1, 80, 100, 1, 32, 3, 3, 1, 1, 2, 2),
            (2, 80, 200, 1, 64, 3, 3, 1, 1, 2, 2),
            # IC=3: e.g. RGB-like input
            (1, 32, 32, 3, 32, 3, 3, 1, 1, 1, 1),
            # IC=4
            (2, 16, 16, 4, 64, 3, 3, 1, 1, 2, 2),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_cudnn_conv2d(self, N, H, W, IC, K, R, S, pad_h, pad_w, stride_h, stride_w, dtype):
        dilation_h, dilation_w = 1, 1

        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        filt = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)

        output = oasr.conv2d(
            x,
            filt,
            bias=None,
            pad_h=pad_h,
            pad_w=pad_w,
            stride_h=stride_h,
            stride_w=stride_w,
            dilation_h=dilation_h,
            dilation_w=dilation_w,
        )

        # PyTorch reference: convert NHWC → NCHW for F.conv2d
        x_nchw = x.permute(0, 3, 1, 2).contiguous()
        # KRSC → KCRS (PyTorch standard)
        filt_nchw = filt.permute(0, 3, 1, 2).contiguous()
        ref_nchw = F.conv2d(
            x_nchw.float(),
            filt_nchw.float(),
            padding=(pad_h, pad_w),
            stride=(stride_h, stride_w),
            dilation=(dilation_h, dilation_w),
        )
        expected = ref_nchw.permute(0, 2, 3, 1).to(dtype)

        P = (H + 2 * pad_h - dilation_h * (R - 1) - 1) // stride_h + 1
        Q = (W + 2 * pad_w - dilation_w * (S - 1) - 1) // stride_w + 1
        assert output.shape == (N, P, Q, K)
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_cudnn_conv2d_with_bias(self, dtype):
        N, H, W, IC, K, R, S = 2, 80, 100, 1, 32, 3, 3
        pad_h, pad_w, stride_h, stride_w = 1, 1, 2, 2

        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        filt = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)
        bias = torch.randn(K, device="cuda", dtype=dtype)

        output = oasr.conv2d(
            x,
            filt,
            bias=bias,
            pad_h=pad_h,
            pad_w=pad_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )

        # PyTorch reference
        x_nchw = x.permute(0, 3, 1, 2).contiguous()
        filt_nchw = filt.permute(0, 3, 1, 2).contiguous()
        conv = F.conv2d(
            x_nchw.float(),
            filt_nchw.float(),
            padding=(pad_h, pad_w),
            stride=(stride_h, stride_w),
        ).permute(0, 2, 3, 1)
        expected = conv + bias.float()

        # The ladder's bound, plus half an output ulp of the *pre-bias* value: a
        # cuDNN engine may round the convolution to the output dtype before it
        # adds the bias (seen on sm_100, bf16: 8 of 128000 elements one ulp of
        # |conv| ~ 2-4 off, where the biased result is small).
        unit = 2.0**-8 if dtype == torch.bfloat16 else 2.0**-11
        bound = expected.abs() * 1e-2 + 1e-2 + conv.abs() * unit
        diff = (output.float() - expected).abs()
        assert bool((diff <= bound).all()), f"max |diff| {float(diff.max()):.4g}"

    @pytest.mark.parametrize(
        "activation_type,activation_fn",
        [
            (0, lambda x: torch.relu(x)),  # RELU
            (1, lambda x: torch.nn.functional.gelu(x)),  # GELU
            (2, lambda x: torch.nn.functional.silu(x)),  # SWISH
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_cudnn_conv2d_activation(self, activation_type, activation_fn, dtype):
        N, H, W, IC, K, R, S = 1, 80, 100, 1, 32, 3, 3
        pad_h, pad_w, stride_h, stride_w = 1, 1, 2, 2

        x = torch.randn(N, H, W, IC, device="cuda", dtype=dtype)
        filt = torch.randn(K, R, S, IC, device="cuda", dtype=dtype)
        bias = torch.randn(K, device="cuda", dtype=dtype)

        output = oasr.conv2d_activation(
            x,
            filt,
            bias=bias,
            activation_type=activation_type,
            pad_h=pad_h,
            pad_w=pad_w,
            stride_h=stride_h,
            stride_w=stride_w,
        )

        # PyTorch reference
        x_nchw = x.permute(0, 3, 1, 2).contiguous()
        filt_nchw = filt.permute(0, 3, 1, 2).contiguous()
        ref_nchw = F.conv2d(
            x_nchw.float(),
            filt_nchw.float(),
            bias=bias.float(),
            padding=(pad_h, pad_w),
            stride=(stride_h, stride_w),
        )
        expected = activation_fn(ref_nchw).permute(0, 2, 3, 1).to(dtype)

        rtol, atol = (2e-2, 5e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
        torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)


class TestRowSlices:
    """Where a batch is split, decided from the addressable extent, not guessed."""

    def test_a_batch_that_fits_is_one_launch(self):
        from oasr.functionals.conv import _row_slices

        x = torch.empty(3, 512, 520, 512, device="meta", dtype=torch.bfloat16)
        assert _row_slices("conv2d", x, x[:, ::2, ::2, :32]) is None

    def test_the_split_bounds_every_tensor_at_2gib(self):
        from oasr.functionals.conv import _MAX_LAUNCH_TENSOR_BYTES, _row_slices

        x = torch.empty(9, 512, 520, 512, device="meta", dtype=torch.bfloat16)
        out = torch.empty(9, 255, 259, 32, device="meta", dtype=torch.bfloat16)
        slices = _row_slices("conv2d", x, out)
        per_row = x.stride(0) * x.element_size()
        assert [s.start for s in slices] == list(range(0, 9, slices[0].stop))
        assert slices[-1].stop == 9
        rows = slices[0].stop
        assert rows * per_row <= _MAX_LAUNCH_TENSOR_BYTES < (rows + 1) * per_row

    def test_the_widest_tensor_decides(self):
        """An output wider than the input (a channel-expanding conv) sets the split."""
        from oasr.functionals.conv import _MAX_LAUNCH_TENSOR_BYTES, _row_slices

        x = torch.empty(64, 30000, 80, 1, device="meta", dtype=torch.float16)
        out = torch.empty(64, 29998, 80, 8, device="meta", dtype=torch.float16)
        rows = _row_slices("conv2d", x, out)[0].stop
        assert rows * out.stride(0) * out.element_size() <= _MAX_LAUNCH_TENSOR_BYTES

    def test_a_row_too_large_to_address_is_refused(self):
        """No split along the batch can fix it, and launching it corrupts memory."""
        from oasr.functionals.conv import _row_slices

        x = torch.empty(2, 400000, 1024, 4, device="meta", dtype=torch.float16)
        with pytest.raises(ValueError, match="one batch row spans 3.05 GiB"):
            _row_slices("conv2d", x, x)


@pytest.mark.cuda
@pytest.mark.slow
class TestConvLargeTensor:
    """Every convolution entry point on a batch one launch cannot address.

    CUTLASS's implicit-GEMM convolutions (Conv2D, and Conv1D as a height-one
    Conv2D) address their tensors with 32-bit **byte** offsets, and past 2 GiB
    refuse the problem.  At ``max_batch_size >= ~220`` that once came back as an
    **engine-wide empty transcript**: the Conformer subsampling's second conv
    crossed the limit, the launcher raised, and the micro-batch retry that would
    have named it died on already-released waveforms.  The in-tree grouped and
    depthwise kernels used 32-bit *element* offsets and did worse past 2^31
    elements: an illegal address that poisons the CUDA context (depthwise
    ``conv2d``), or a silently wrong tail of the batch (``depthwise_conv1d``).

    Only ``conv2d_activation`` split the batch.  Every entry point now does, by
    the same rule, and the in-tree kernels address with 64-bit offsets.  The
    oracle is the same op on one row at a time rather than a torch reference:
    what is checked is that tiling changes nothing, and a bit-exact comparison
    says that where a tolerance would not.
    """

    @staticmethod
    def _rand(*shape, dtype=torch.bfloat16, scale=0.1):
        return torch.randn(*shape, device="cuda", dtype=dtype) * scale

    @staticmethod
    def _per_row(op, x, want, *args, **kwargs):
        for i in range(x.shape[0]):
            op(x[i : i + 1], *args, out=want[i : i + 1], **kwargs)
        return want

    @pytest.mark.parametrize("fused", [True, False], ids=["conv2d_activation", "conv2d"])
    def test_conv2d_over_2gib_matches_per_row(self, fused):
        # 8 * 512 * 520 * 512 * 2 B = 2.03 GiB of input — just past the limit,
        # and the smallest shape that crosses it without a large output.
        N, H, W, IC, K = 8, 512, 520, 512, 32
        assert N * H * W * IC * 2 > 2**31, "shape must exceed the int32 byte limit"
        torch.manual_seed(0)
        x = self._rand(N, H, W, IC)
        filt = self._rand(K, 3, 3, IC, scale=0.02)
        bias = self._rand(K)
        if fused:
            op = functools.partial(oasr.conv2d_activation, activation_type=0)
        else:
            op = oasr.conv2d
        got = op(x, filt, bias, stride_h=2, stride_w=2)
        want = self._per_row(op, x, torch.empty_like(got), filt, bias, stride_h=2, stride_w=2)
        assert torch.equal(got, want)

    def test_depthwise_conv2d_past_2_31_elements_matches_per_row(self):
        """Nemotron's subsampling shape: 10 rows of 300 s.  ``N * P`` exceeds the
        packed kernel's grid, so this was the general grouped kernel — whose
        ``int`` offsets wrapped into an illegal address."""
        N, H, W, C = 10, 15000, 64, 256
        assert N * H * W * C > 2**31, "shape must exceed int32 element offsets"
        torch.manual_seed(0)
        x = self._rand(N, H, W, C, dtype=torch.float16)
        filt = self._rand(C, 3, 3, 1, dtype=torch.float16)
        bias = self._rand(C, dtype=torch.float16)
        got = oasr.conv2d(x, filt, bias, stride_h=2, stride_w=2, groups=C)
        want = self._per_row(
            oasr.conv2d, x, torch.empty_like(got), filt, bias, stride_h=2, stride_w=2, groups=C
        )
        assert torch.equal(got, want)

    @pytest.mark.parametrize("fused", [False, True], ids=["conv1d", "conv1d_activation"])
    def test_conv1d_over_2gib_matches_per_row(self, fused):
        B, T, C = 300, 3000, 1280  # Whisper's second frontend conv; 2.15 GiB
        assert B * T * C * 2 > 2**31
        torch.manual_seed(0)
        x = self._rand(B, T, C)
        filt = self._rand(C, 3, C, scale=0.02)
        bias = self._rand(C)
        op = functools.partial(oasr.conv1d_activation, activation_type=1) if fused else oasr.conv1d
        got = op(x, filt, bias, padding=1)
        want = self._per_row(op, x, torch.empty_like(got), filt, bias, padding=1)
        assert torch.equal(got, want)

    @pytest.mark.parametrize("variant", ["plain", "fsmn", "silu"])
    def test_depthwise_conv1d_past_2_31_elements_matches_per_row(self, variant):
        """A Conformer-width conv module over 56 rows of 300 s.  On ``main`` the
        rows past 2^31 elements came back silently wrong (max error 5.7)."""
        B, T, C, K = 56, 30000, 1280, 15
        assert B * T * C > 2**31, "shape must exceed int32 element offsets"
        torch.manual_seed(0)
        x = self._rand(B, T, C, dtype=torch.float16)
        weight = self._rand(K, C, dtype=torch.float16)
        bias = self._rand(C, dtype=torch.float16)
        if variant == "silu":
            op, extra = oasr.depthwise_conv1d_silu, {}
        else:
            op = oasr.depthwise_conv1d
            extra = {}
            if variant == "fsmn":  # Paraformer's masked residual contract
                mask = torch.ones(B, T, 1, device="cuda", dtype=torch.bool)
                mask[:, -1000:] = False
                extra = {"mask": mask, "add_input": True}
        got = op(x, weight, bias, K // 2, **extra)
        want = torch.empty_like(got)
        for i in range(B):
            row = {k: (v[i : i + 1] if k == "mask" else v) for k, v in extra.items()}
            op(x[i : i + 1], weight, bias, K // 2, out=want[i : i + 1], **row)
        assert torch.equal(got, want)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestEveryCompiledConv2dVariantIsCorrect:
    """The conv2d half of the sweep in ``test_gemm.py``.

    Implicit GEMM instantiates the same ``DefaultThreadMapTensorOp`` epilogue
    from the same shared tile list (``oasr.jit.gemm.TileShapeConfigs``), so a
    tile CUTLASS cannot address produces a wrong conv2d kernel as readily as a
    wrong GEMM one — ``b128x16x64_w32x16x64`` measured 1.2x relative error here.
    Conv2D never had a rule naming it, which is exactly why the sweep is over
    the compiled set rather than over the rules.
    """

    @pytest.mark.parametrize(
        "name,cfg",
        sorted(get_unique_conv2d_compile_configs(_get_target_sm()).items()),
        ids=sorted(get_unique_conv2d_compile_configs(_get_target_sm())),
    )
    def test_matches_an_fp32_reference(self, name, cfg):
        # IC >= _CUDNN_IC_THRESHOLD and a 3x3 filter, so neither the cuDNN
        # branch nor the 1x1 GEMM specialisation takes the call away from the
        # CUTLASS variant under test.
        N, H, W, IC, OC, R, S = 1, 64, 32, 64, 72, 3, 3
        torch.manual_seed(0)
        x = torch.randn(N, H, W, IC, device="cuda", dtype=torch.float16) * 0.5
        w = torch.randn(OC, R, S, IC, device="cuda", dtype=torch.float16) * 0.05
        b = torch.randn(OC, device="cuda", dtype=torch.float16) * 0.05
        # NaN rather than empty: a partially written tile otherwise returns
        # whatever the allocator last held, which can pass a loose tolerance.
        out = torch.full((N, H, W, OC), float("nan"), device="cuda", dtype=torch.float16)

        fn = getattr(_get_conv2d_module(), conv2d_func_name(cfg))
        fn(out, x, w, b, 1, 1, 1, 1, 1, 1)

        ref = F.conv2d(
            x.permute(0, 3, 1, 2).float(),
            w.permute(0, 3, 1, 2).float(),
            b.float(),
            padding=1,
        ).permute(0, 2, 3, 1)
        assert torch.isfinite(out).all(), f"{name}: left NaN behind"
        rel = (out.float() - ref).abs().max().item() / ref.abs().max().item()
        assert rel < 2e-2, f"{name}: relative error {rel:.4g}"


class TestConv2dOperandsAreChecked:
    """The dense Conv2D launchers refuse a wrong operand before taking a pointer.

    Called directly: ``oasr.conv2d`` sizes ``out`` itself and sends a narrow
    input to another backend, so the public function reaches these launchers
    with valid operands unless the caller passes ``out=``.
    """

    N, H, W, IC, K = 2, 12, 10, 32, 64

    def _operands(self, dtype=torch.float16):
        torch.manual_seed(0)
        x = torch.randn(self.N, self.H, self.W, self.IC, device="cuda", dtype=dtype)
        filt = torch.randn(self.K, 3, 3, self.IC, device="cuda", dtype=dtype)
        out = torch.zeros(self.N, self.H, self.W, self.K, device="cuda", dtype=dtype)
        return x, filt, out

    def _launch(self, activation, out, x, filt, bias=None, pad=1, stride=1):
        from oasr.functionals import conv as fc

        if activation:
            fc._conv2d_activation_fn(self.K)(
                out, x, filt, bias, oasr.ACTIVATION_RELU, pad, pad, stride, stride, 1, 1
            )
        else:
            fc._conv2d_fn(self.K)(out, x, filt, bias, pad, pad, stride, stride, 1, 1)

    @pytest.mark.parametrize("activation", [False, True], ids=["conv2d", "conv2d_activation"])
    def test_valid_operands_still_run(self, activation):
        x, filt, out = self._operands()
        bias = torch.randn(self.K, device="cuda", dtype=x.dtype)
        self._launch(activation, out, x, filt, bias)
        ref = F.conv2d(
            x.permute(0, 3, 1, 2).float(), filt.permute(0, 3, 1, 2).float(), bias.float(), padding=1
        )
        ref = (ref.relu() if activation else ref).permute(0, 2, 3, 1)
        torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("activation", [False, True], ids=["conv2d", "conv2d_activation"])
    def test_an_out_of_another_shape_is_refused(self, activation):
        """Without padding the output is two rows shorter: this ``out`` is too small."""
        x, filt, _ = self._operands()
        small = torch.zeros(self.N, self.H - 2, self.W - 2, self.K, device="cuda", dtype=x.dtype)
        with pytest.raises(ValueError, match=r"out must be \(2, 12, 10, 64\)"):
            self._launch(activation, small, x, filt)
        assert not bool(small.any()), "a refused call wrote to out"
        full = torch.zeros(self.N, self.H, self.W, self.K, device="cuda", dtype=x.dtype)
        with pytest.raises(ValueError, match=r"out must be \(2, 10, 8, 64\)"):
            self._launch(activation, full, x, filt, pad=0)
        with pytest.raises(ValueError, match=r"out must be \(2, 6, 5, 64\)"):
            self._launch(activation, full, x, filt, stride=2)

    @pytest.mark.parametrize("activation", [False, True], ids=["conv2d", "conv2d_activation"])
    def test_another_dtype_or_device_is_refused(self, activation):
        x, filt, out = self._operands()
        with pytest.raises(TypeError, match="out must have the input's dtype"):
            self._launch(activation, out.to(torch.int8), x, filt)
        with pytest.raises(TypeError, match="filter must have the input's dtype"):
            self._launch(activation, out, x, filt.to(torch.bfloat16))
        with pytest.raises(TypeError, match="bias must have the input's dtype"):
            self._launch(activation, out, x, filt, torch.zeros(self.K, device="cuda"))
        with pytest.raises(TypeError, match="filter must be a CUDA tensor"):
            self._launch(activation, out, x, filt.cpu())

    @pytest.mark.parametrize("activation", [False, True], ids=["conv2d", "conv2d_activation"])
    def test_a_wrong_shape_or_layout_is_refused(self, activation):
        x, filt, out = self._operands()
        with pytest.raises(ValueError, match="filter must be .K, R, S, IC. with the input's IC"):
            self._launch(activation, out, x, filt[..., :16].contiguous())
        with pytest.raises(ValueError, match=f"bias must hold {self.K} elements"):
            self._launch(activation, out, x, filt, torch.zeros(8, device="cuda", dtype=x.dtype))
        wide = torch.randn(self.N, self.H, self.W, 2 * self.IC, device="cuda", dtype=x.dtype)
        strided = wide[..., ::2]
        assert strided.shape == x.shape and not strided.is_contiguous()
        with pytest.raises(ValueError, match="input must be contiguous"):
            self._launch(activation, out, strided, filt)
        with pytest.raises(ValueError, match="expected input .N, H, W, IC."):
            self._launch(activation, out, x[0], filt)
        with pytest.raises(ValueError, match="the filter does not fit the padded input"):
            self._launch(activation, out, x[:, :2, :2].contiguous(), filt, pad=0)
        with pytest.raises(ValueError, match="stride and dilation at least 1"):
            self._launch(activation, out, x, filt, stride=0)

    def test_the_conv1d_launcher_checks_dtype_and_bias(self):
        """It already checked shapes; the element type and the bias layout it did not."""
        from oasr.functionals import conv as fc

        x = torch.randn(2, 20, 32, device="cuda", dtype=torch.float16)
        filt = torch.randn(64, 3, 32, device="cuda", dtype=torch.float16)
        out = torch.zeros(2, 20, 64, device="cuda", dtype=torch.float16)
        conv1d = fc._default_conv1d_fn()
        conv1d(out, x, filt, None, 1, 1, 1)
        assert bool(out.float().abs().sum() > 0)
        with pytest.raises(TypeError, match="out must have the input's dtype"):
            conv1d(out.to(torch.int8), x, filt, None, 1, 1, 1)
        with pytest.raises(TypeError, match="filter must have the input's dtype"):
            conv1d(out, x, filt.to(torch.bfloat16), None, 1, 1, 1)
        strided = torch.zeros(128, device="cuda", dtype=torch.float16)[::2]
        with pytest.raises(ValueError, match="bias must be contiguous"):
            conv1d(out, x, filt, strided, 1, 1, 1)
