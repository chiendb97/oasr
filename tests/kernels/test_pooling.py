#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Correctness and contract tests for AvgPool1D (``oasr/functionals/pooling.py``).

The five geometries are the branch table: ceil vs floor, padded vs not, and
whether padding counts toward the divisor, plus a rank-2 input.  ``dtype`` is
*not* a third axis over all of them -- a mean reduction takes the same path in
each format -- so it stays at the served fp16 plus fp32 as the reference.
"""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn.functional as F
from helpers import assert_dest_passing, assert_graph_replay

import oasr


def _reference(
    x: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: int,
    ceil_mode: bool,
    count_include_pad: bool,
) -> torch.Tensor:
    return (
        F.avg_pool1d(
            x.transpose(-2, -1),
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
        )
        .transpose(-2, -1)
        .contiguous()
    )


@pytest.mark.cuda
class TestAvgPool1d:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize(
        "shape,kernel,stride,padding,ceil_mode,count_include_pad",
        [
            ((2, 16, 128), 2, 2, 0, False, True),
            ((2, 17, 13), 2, 2, 0, True, True),
            ((2, 17, 128), 3, 2, 1, False, True),
            ((2, 16, 128), 3, 2, 1, True, False),
            ((19, 64), 5, 3, 2, True, False),
        ],
    )
    def test_matches_torch(
        self,
        dtype,
        shape,
        kernel,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
    ):
        torch.manual_seed(0)
        x = torch.randn(*shape, device="cuda", dtype=dtype)
        got = oasr.avg_pool1d(
            x,
            kernel,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
        )
        ref = _reference(x, kernel, stride, padding, ceil_mode, count_include_pad)
        tolerance = 1e-5 if dtype is torch.float32 else 2e-2
        torch.testing.assert_close(got, ref, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_production_shape_and_destination_passing(self, dtype):
        """The Whisper-width shape, which is where this kernel actually runs."""
        x = torch.randn(1, 1500, 1280, device="cuda", dtype=dtype)
        out = torch.empty(1, 750, 1280, device="cuda", dtype=dtype)
        assert_dest_passing(
            oasr.avg_pool1d, x, 2, out=out, stride=2, expected=_reference(x, 2, 2, 0, False, True)
        )

    def test_rejects_wrong_destination_shape(self):
        x = torch.randn(2, 16, 32, device="cuda", dtype=torch.float16)
        out = torch.empty(2, 9, 32, device="cuda", dtype=torch.float16)
        with pytest.raises(Exception, match="output must have T=8 C=32"):
            oasr.avg_pool1d(x, 2, 2, out=out)

    def test_rejects_noncontiguous_input(self):
        x = torch.randn(2, 32, 16, device="cuda", dtype=torch.float16).transpose(1, 2)
        assert not x.is_contiguous()
        with pytest.raises(Exception, match="contiguous"):
            oasr.avg_pool1d(x, 2, 2)

    def test_cuda_graph_capture_replay(self):
        x = torch.randn(2, 32, 64, device="cuda", dtype=torch.float16)
        out = torch.empty(2, 16, 64, device="cuda", dtype=torch.float16)
        assert_graph_replay(
            lambda: oasr.avg_pool1d(x, 2, 2, out=out),
            out=out,
            mutate=x.normal_,
            expected=lambda: _reference(x, 2, 2, 0, False, True),
        )


@pytest.mark.cuda
class TestUnalignedOperands:
    """The vector kernels load and store 128-bit vectors.

    Both launchers chose them on the channel count alone, so an input or output
    that is an odd-offset view of a larger buffer faulted with ``misaligned
    address`` -- which also poisons the CUDA context for the rest of the process.
    Such a call now takes the scalar kernel, and which kernel ran must not be
    observable: the bits are those of the aligned call.
    """

    #: One call per vector kernel.
    OPS = {
        "avg_k2_s2": functools.partial(oasr.avg_pool1d, kernel_size=2, stride=2),
        "avg_generic": functools.partial(oasr.avg_pool1d, kernel_size=3, stride=2, padding=1),
        "max": functools.partial(oasr.max_pool1d, kernel_size=3, stride=2, padding=1),
    }

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    # 512 takes a vector kernel when aligned; 128 takes the narrow one in fp16.
    @pytest.mark.parametrize("channels", [512, 128])
    @pytest.mark.parametrize("operand", ["input", "out"])
    @pytest.mark.parametrize("op", list(OPS))
    def test_an_unaligned_operand_returns_the_aligned_bits(self, op, operand, channels, dtype):
        torch.manual_seed(0)
        pool = self.OPS[op]
        x = torch.randn(2, 16, channels, device="cuda", dtype=dtype)
        expected = pool(x)
        operands = {"input": x, "out": torch.empty_like(expected)}

        aligned = operands[operand]
        shifted = torch.empty(aligned.numel() + 1, device="cuda", dtype=dtype)[1:]
        operands[operand] = shifted.view(aligned.shape).copy_(aligned)
        assert operands[operand].data_ptr() % 16 != 0

        assert torch.equal(pool(**operands), expected)


class TestAvgPool1dValidation:
    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"kernel_size": 0}, "kernel_size must be positive"),
            ({"kernel_size": 2, "stride": 0}, "stride must be positive"),
            ({"kernel_size": 2, "padding": 2}, "at most half"),
            ({"kernel_size": (2, 3)}, "one-element tuple"),
        ],
    )
    def test_invalid_arguments_fail_before_jit(self, kwargs, match):
        with pytest.raises((TypeError, ValueError), match=match):
            oasr.avg_pool1d(torch.randn(2, 8, 4), **kwargs)

    def test_invalid_rank_fails_before_jit(self):
        with pytest.raises(ValueError, match="TC or BTC"):
            oasr.avg_pool1d(torch.randn(8), 2)

    def test_invalid_output_length_fails_before_jit(self):
        with pytest.raises(ValueError, match="invalid output length"):
            oasr.avg_pool1d(torch.randn(2, 1, 4), 4)
