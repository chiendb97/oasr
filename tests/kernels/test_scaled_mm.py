#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``oasr/functionals/scaled_mm.py``: the 8-bit W8A8 GEMM with its dequant epilogue.

Three layers of checking:

* every compiled tile variant against the reference, on shapes no tile divides
  (``TestEveryCompiledVariantIsCorrect`` — the GEMM family's lesson: a tile whose
  epilogue cannot address its output still runs and returns wrong values);
* the int32 accumulator is exact, so the kernel's output is **bitwise** the same
  for a row computed alone or among 1000 others — batch invariance by
  construction, which the CI's bit-identical-transcripts property relies on;
* the launcher contracts: destination passing, alignment, graph replay.

The epilogue fuses ``a_scale * t + bias`` into an FMA, so against the fp32 torch
reference the output agrees to within an output ulp, not bitwise.

The fp8 e4m3 lane (``TestFp8``) accumulates in fp32, so it is not exact -- but
every one of its tiles sums each output in the same order (fast accumulation, no
K sliced across warps, no split), so all of them compute the same bits, and the
row-alone-vs-in-a-batch check is bitwise there too.  At a K that is not a whole
number of 32-element MMA steps that holds only among the tiles which place the
remainder alike, and the selection serves such a K with those alone
(``oasr.jit.scaled_mm.serves_shape``).
"""

from __future__ import annotations

import pytest
import torch
from helpers import assert_dest_passing, assert_graph_replay

import oasr
from oasr.functionals.quant import static_multiplier
from oasr.functionals.scaled_mm import (
    _get_scaled_mm_module,
    activation_id,
    reference_scaled_mm,
    reference_scaled_mm_quant,
)
from oasr.jit.gemm import _epilogue_covers_warp
from oasr.jit.scaled_mm import (
    _EPILOGUE_ELEMENT_BITS,
    _T16,
    LANE_ID,
    ScaledGemvConfig,
    _gemv_pick,
    get_production_configs,
    heuristic_config,
    lane_available,
    scaled_mm_func_name,
    scaled_mm_quant_func_name,
    select_config,
    selectable_configs,
    serves_shape,
)

pytestmark = pytest.mark.cuda

_DTYPES = (torch.float16, torch.bfloat16)
_ACTIVATIONS = (None, "relu", "swish", "gelu", "gelu_tanh")


def _operands(m: int, n: int, k: int, dtype: torch.dtype, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8, device="cuda")
    a_scale = torch.rand(m, generator=g, device="cuda") * 0.01 + 1e-3
    b_scale = torch.rand(n, generator=g, device="cuda") * 0.01 + 1e-3
    bias = torch.randn(n, generator=g, device="cuda").to(dtype)
    return a, b, a_scale, b_scale, bias


def _assert_within_an_ulp(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert not torch.isnan(got).any()
    # fp16 has 10 mantissa bits, bf16 7: one ulp of the larger operand, plus the
    # activation's own fast-math approximation near zero.
    rel = 2.0**-9 if got.dtype == torch.float16 else 2.0**-6
    tol = ref.float().abs() * rel + 1e-3
    diff = (got.float() - ref.float()).abs()
    assert bool((diff <= tol).all()), f"max diff {float(diff.max())}"


class TestEveryCompiledVariantIsCorrect:
    @pytest.mark.parametrize("name", sorted(get_production_configs()))
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("m,n,k", [(1710, 128, 384), (200, 264, 384), (1, 256, 2048)])
    def test_variant(self, name, dtype, m, n, k):
        cfg = get_production_configs()[name]
        fn = getattr(_get_scaled_mm_module(), scaled_mm_func_name(cfg))
        a, b, a_scale, b_scale, bias = _operands(m, n, k, dtype, seed=m + n)
        for act in _ACTIVATIONS:
            out = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
            fn(out, a, b, a_scale, b_scale, bias, activation_id(act))
            _assert_within_an_ulp(
                out, reference_scaled_mm(a, b, a_scale, b_scale, bias, act, dtype)
            )

    def test_every_variant_covers_a_warp(self):
        """The thin-N epilogue trap is a config-space property, checked statically.

        A property of the ``mma.sync`` lane's warp tiles (a native lane has none).
        """
        for cfg in get_production_configs(lane=LANE_ID["int8"]).values():
            if isinstance(cfg, ScaledGemvConfig):
                continue  # no warp tile: one thread stores each four-channel fragment
            assert _epilogue_covers_warp(cfg.tile, element_bits=_EPILOGUE_ELEMENT_BITS), cfg


class TestFunctional:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("m", [1, 16, 17, 1000])
    def test_matches_reference_with_and_without_bias(self, dtype, m):
        a, b, a_scale, b_scale, bias = _operands(m, 768, 256, dtype, seed=m)
        for bias_or_none in (bias, None):
            got = oasr.scaled_mm(a, b, a_scale, b_scale, bias_or_none, "swish", out_dtype=dtype)
            ref = reference_scaled_mm(a, b, a_scale, b_scale, bias_or_none, "swish", dtype)
            _assert_within_an_ulp(got, ref)

    def test_accumulator_is_exact(self):
        """Unit scales, no bias, identity: the output is the int32 product, rounded once."""
        a, b, _, _, _ = _operands(64, 128, 2048, torch.float16)
        ones_m = torch.ones(64, device="cuda")
        ones_n = torch.ones(128, device="cuda")
        got = oasr.scaled_mm(a, b, ones_m, ones_n, None, None, out_dtype=torch.float16)
        exact = torch._int_mm(a.cpu(), b.cpu().t()).float().half()
        assert torch.equal(got.cpu(), exact)

    @pytest.mark.parametrize("n,k", [(768, 256), (256, 2048)])
    def test_rows_are_bitwise_independent_of_the_batch(self, n, k):
        """M=1 and M=1000 pick different tiles; int32 sums make the row identical anyway."""
        a, b, a_scale, b_scale, bias = _operands(1000, n, k, torch.float16)
        if select_config(1, n, k) == select_config(1000, n, k):
            # The native heuristic (sm_90 / sm_100) keeps one tile here; that
            # lane's tile and batch invariance is test_scaled_mm_native.py's.
            pytest.skip(f"M=1 and M=1000 run one tile at n={n} k={k} on this SM")
        full = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "swish")
        for r in (0, 517, 999):
            one = oasr.scaled_mm(
                a[r : r + 1].contiguous(),
                b,
                a_scale[r : r + 1].contiguous(),
                b_scale,
                bias,
                "swish",
            )
            assert torch.equal(one[0], full[r])

    def test_leading_dims_are_flattened(self):
        a, b, a_scale, b_scale, bias = _operands(4 * 30, 256, 256, torch.bfloat16)
        got = oasr.scaled_mm(
            a.reshape(4, 30, 256), b, a_scale, b_scale, bias, None, out_dtype=torch.bfloat16
        )
        assert got.shape == (4, 30, 256)
        _assert_within_an_ulp(
            got.reshape(120, 256),
            reference_scaled_mm(a, b, a_scale, b_scale, bias, None, torch.bfloat16),
        )

    def test_unknown_activation_is_refused(self):
        with pytest.raises(ValueError, match="cannot fuse"):
            activation_id("tanh")


def _gemv_configs():
    return {
        name: cfg
        for name, cfg in get_production_configs(lane=LANE_ID["int8"]).items()
        if isinstance(cfg, ScaledGemvConfig)
    }


class TestSmallMGemv:
    """The small-M variants (``scaled_gemv.cuh``) compute the tiled kernel's bits.

    The exact int32 accumulator makes the sum order-free, and the epilogue is the
    tiled visitor tree's own functors over the same fragments; a mismatch here
    (a functor applied on a scalar instead of an ``Array``, an FMA left
    uncontracted) is what would make a model's output depend on whether its M
    picked the GEMV.
    """

    @pytest.mark.parametrize(
        "m,n,k",
        [
            (1, 512, 2048),
            (3, 384, 1536),
            (7, 1280, 5120),
            (16, 256, 256),
            (5, 2048, 512),
            (2, 264, 400),
        ],
    )
    def test_bitwise_equal_to_the_tiled_kernel(self, m, n, k):
        mod = _get_scaled_mm_module("int8", LANE_ID["int8"])
        tiled = getattr(mod, scaled_mm_func_name(_T16))
        tiled_q = getattr(mod, scaled_mm_quant_func_name(_T16))
        a, b, a_scale, b_scale, _ = _operands(m, n, k, torch.float16, seed=m * 31 + n)
        a_tensor = a_scale[:1].contiguous()
        mul = torch.rand(n, device="cuda") * 40.0 + 1.0
        for name, cfg in _gemv_configs().items():
            fn = getattr(mod, scaled_mm_func_name(cfg))
            fn_q = getattr(mod, scaled_mm_quant_func_name(cfg))
            for dtype in _DTYPES:
                bias = (torch.randn(n, device="cuda") * 3.0).to(dtype)
                for act in _ACTIVATIONS:
                    for sa in (a_scale, a_tensor):
                        for bias_or_none in (bias, None):
                            ref = torch.empty(m, n, dtype=dtype, device="cuda")
                            got = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
                            tiled(ref, a, b, sa, b_scale, bias_or_none, activation_id(act))
                            fn(got, a, b, sa, b_scale, bias_or_none, activation_id(act))
                            assert torch.equal(ref.view(torch.int16), got.view(torch.int16)), (
                                name,
                                dtype,
                                act,
                                sa.numel(),
                                bias_or_none is None,
                            )
                            code = 0 if dtype == torch.float16 else 1
                            ref_q = torch.empty(m, n, dtype=torch.int8, device="cuda")
                            got_q = torch.full((m, n), 99, dtype=torch.int8, device="cuda")
                            tiled_q(
                                ref_q,
                                a,
                                b,
                                sa,
                                b_scale,
                                bias_or_none,
                                mul,
                                activation_id(act),
                                code,
                            )
                            fn_q(
                                got_q,
                                a,
                                b,
                                sa,
                                b_scale,
                                bias_or_none,
                                mul,
                                activation_id(act),
                                code,
                            )
                            assert torch.equal(ref_q, got_q), (name, dtype, act, "q8")

    @pytest.mark.parametrize("n,k", [(512, 2048), (256, 256)])
    def test_a_row_is_the_same_on_either_side_of_the_gemv_boundary(self, n, k):
        """M=1 runs the GEMV, M=1000 a tiled kernel: the row's bits do not move."""
        assert isinstance(select_config(1, n, k), ScaledGemvConfig)
        assert not isinstance(select_config(1000, n, k), ScaledGemvConfig)
        a, b, a_scale, b_scale, bias = _operands(1000, n, k, torch.bfloat16, seed=n)
        full = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "gelu", out_dtype=torch.bfloat16)
        for r in (0, 333, 999):
            one = oasr.scaled_mm(
                a[r : r + 1].contiguous(),
                b,
                a_scale[r : r + 1].contiguous(),
                b_scale,
                bias,
                "gelu",
                out_dtype=torch.bfloat16,
            )
            assert torch.equal(one[0], full[r])

    def test_the_heuristic_takes_it_only_at_small_m(self):
        for n, k in ((256, 256), (512, 2048), (18944, 3584), (1280, 5120)):
            assert isinstance(heuristic_config(1, n, k, 120, 170), ScaledGemvConfig)
            assert isinstance(heuristic_config(2, n, k, 120, 170), ScaledGemvConfig)
            assert not isinstance(heuristic_config(17, n, k, 120, 170), ScaledGemvConfig)
        # A wide layer at M = 8 fills the GPU with tiled CTAs already.
        assert not isinstance(heuristic_config(8, 5120, 1280, 120, 170), ScaledGemvConfig)
        # Past the exact int32 range the tiled kernel's saturating MMA keeps it.
        assert _gemv_pick(1, 8, 131072, 170) is None

    def test_a_k_past_the_exact_range_is_refused(self):
        cfg = next(iter(_gemv_configs().values()))
        fn = getattr(_get_scaled_mm_module("int8", LANE_ID["int8"]), scaled_mm_func_name(cfg))
        k = 131072  # 128 * 128 * 131072 == 2**31: one past int32
        a = torch.ones(1, k, dtype=torch.int8, device="cuda")
        b = torch.ones(8, k, dtype=torch.int8, device="cuda")
        out = torch.empty(1, 8, dtype=torch.float16, device="cuda")
        one = torch.ones(1, device="cuda")
        with pytest.raises(RuntimeError, match="gemv"):
            fn(out, a, b, one, torch.ones(8, device="cuda"), None, activation_id(None))


class TestContract:
    def test_destination_passing(self):
        a, b, a_scale, b_scale, bias = _operands(64, 256, 256, torch.float16)
        out = torch.empty(64, 256, dtype=torch.float16, device="cuda")
        assert_dest_passing(oasr.scaled_mm, a, b, a_scale, b_scale, bias, None, out=out)
        _assert_within_an_ulp(
            out, reference_scaled_mm(a, b, a_scale, b_scale, bias, None, torch.float16)
        )

    def test_alignment_contract_names_the_shape(self):
        a, b, a_scale, b_scale, _ = _operands(8, 256, 264, torch.float16)
        with pytest.raises(RuntimeError, match="K % 16 == 0"):
            oasr.scaled_mm(a, b, a_scale, b_scale)

    def test_scale_shapes_are_checked(self):
        a, b, a_scale, b_scale, _ = _operands(8, 256, 256, torch.float16)
        with pytest.raises(RuntimeError, match="a_scale needs one float per row"):
            oasr.scaled_mm(a, b, a_scale[:7].contiguous(), b_scale)

    def test_graph_replay_recomputes(self):
        a, b, a_scale, b_scale, bias = _operands(256, 512, 256, torch.float16)
        out = torch.empty(256, 512, dtype=torch.float16, device="cuda")

        def launch():
            return oasr.scaled_mm(a, b, a_scale, b_scale, bias, "relu", out=out)

        def mutate():
            a.neg_()
            a_scale.mul_(2.0)

        assert_graph_replay(
            launch,
            out=out,
            mutate=mutate,
            expected=lambda: reference_scaled_mm(a, b, a_scale, b_scale, bias, "relu"),
            rtol=2.0**-9,
            atol=1e-3,
        )


_FP8 = torch.float8_e4m3fn


def _fp8_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return lane_available(major * 10 + minor, "fp8")


def _fp8_operands(m: int, n: int, k: int, dtype: torch.dtype, seed: int = 0):
    """Quantized-like e4m3 operands: heavy-tailed values over the whole range."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = (torch.randn(m, k, generator=g, device="cuda") * 64.0).clamp(-448, 448).to(_FP8)
    b = (torch.randn(n, k, generator=g, device="cuda") * 64.0).clamp(-448, 448).to(_FP8)
    a_scale = torch.rand(m, generator=g, device="cuda") * 1e-3 + 1e-4
    b_scale = torch.rand(n, generator=g, device="cuda") * 1e-3 + 1e-4
    bias = torch.randn(n, generator=g, device="cuda").to(dtype)
    return a, b, a_scale, b_scale, bias


def _assert_fp8_close(got: torch.Tensor, ref: torch.Tensor) -> None:
    """An output ulp, plus the fp32 accumulator's rounding (the reference sums exactly)."""
    assert not torch.isnan(got).any()
    rel = 2.0**-8 if got.dtype == torch.float16 else 2.0**-6
    tol = ref.float().abs() * rel + 2e-3
    diff = (got.float() - ref.float()).abs()
    assert bool((diff <= tol).all()), f"max diff {float(diff.max())}"


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


def _fp8_variants() -> dict:
    """``{name: config}`` of every fp8 variant a call on this device may be served with.

    The device's lane -- and its companion's where it keeps one: on sm120 the
    TMA lane hands most shapes to the ``mma.sync`` tiles, which are then
    production kernels and not an A/B arm.  Each is loaded from its own lane's
    module (``cfg.lane``).
    """
    return selectable_configs(fmt="fp8")


def _fp8_fn(cfg, name=scaled_mm_func_name):
    return getattr(_get_scaled_mm_module("fp8", cfg.lane), name(cfg))


@pytest.mark.skipif(not _fp8_supported(), reason="fp8 tensor cores need sm89+")
class TestFp8:
    @pytest.mark.parametrize("name", sorted(_fp8_variants()))
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("m,n,k", [(1710, 128, 384), (200, 264, 384), (1, 256, 2048)])
    def test_variant(self, name, dtype, m, n, k):
        fn = _fp8_fn(_fp8_variants()[name])
        a, b, a_scale, b_scale, bias = _fp8_operands(m, n, k, dtype, seed=m + n)
        for act in _ACTIVATIONS:
            out = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
            fn(out, a, b, a_scale, b_scale, bias, activation_id(act))
            _assert_fp8_close(out, reference_scaled_mm(a, b, a_scale, b_scale, bias, act, dtype))

    def test_config_space_never_splits_k(self):
        """The summation order is a property of the config space: no sliced K, no split.

        The ``mma.sync`` lane's rule (the native lanes': ``test_scaled_mm_native.py``).
        """
        cfgs = get_production_configs(fmt="fp8", lane=LANE_ID["fp8"]).values()
        assert cfgs
        for cfg in cfgs:
            assert cfg.fp8 and cfg.block_k == cfg.warp_k and not cfg.stream_k, cfg
            assert _epilogue_covers_warp(cfg.tile, element_bits=_EPILOGUE_ELEMENT_BITS), cfg

    @pytest.mark.parametrize("m,n,k", [(1000, 768, 2048), (300, 896, 18944)])
    def test_every_tile_computes_the_same_bits(self, m, n, k):
        a, b, a_scale, b_scale, bias = _fp8_operands(m, n, k, torch.float16)
        outs = {}
        for name, cfg in _fp8_variants().items():
            out = torch.empty(m, n, dtype=torch.float16, device="cuda")
            _fp8_fn(cfg)(out, a, b, a_scale, b_scale, bias, 3)
            outs[name] = out
        first = next(iter(outs.values()))
        assert all(torch.equal(o, first) for o in outs.values()), "a tile summed in another order"

    @pytest.mark.parametrize("k", [112, 240])
    def test_a_k_of_part_mma_steps_is_served_by_tiles_that_agree(self, k):
        """K % 128 = 112: the 64- and 128-deep tiles cut such a K into other steps.

        A 2.x tile takes the K remainder, ``K % block_k`` elements, as its first
        K tile, so every 32-element MMA step after it starts at that offset --
        48 for a 64-deep tile here, 112 for a 128-deep one -- and the fp32 sums
        round apart in about one output in a million.  M picks the tile, so
        that would be a row that depends on its batch: ``serves_shape`` leaves
        such a K to the 128-deep tiles alone.  67 M outputs, because a
        difference that rare is otherwise a test that passes on a broken rule
        (54 and 68 outputs differed here with all eight tiles compared).
        """
        m, n = 16384, 4096
        lane = LANE_ID["fp8"]
        serving = {
            name: cfg
            for name, cfg in get_production_configs(fmt="fp8", lane=lane).items()
            if serves_shape(cfg, k)
        }
        assert len(serving) >= 2 and {cfg.block_k for cfg in serving.values()} == {128}
        a, b, a_scale, b_scale, _ = _fp8_operands(m, n, k, torch.float16, seed=k)
        first = None
        for name, cfg in serving.items():
            out = torch.empty(m, n, dtype=torch.float16, device="cuda")
            _fp8_fn(cfg)(out, a, b, a_scale, b_scale, None, activation_id(None))
            if first is None:
                first = out
            else:
                differ = int((out != first).sum())
                assert differ == 0, f"{name}: {differ} outputs of {m * n} in another order"
        # What the public path does with it: one K depth at every M.
        picks = {select_config(rows, n, k, fmt="fp8", lane=lane) for rows in (1, 17, 300, m)}
        assert len(picks) > 1 and {cfg.block_k for cfg in picks} == {128}

    @pytest.mark.parametrize("n,k", [(768, 256), (256, 2048), (1024, 4096)])
    def test_rows_are_bitwise_independent_of_the_batch(self, n, k):
        """Every row computed in batches of 1, 16, 64 and 919 -- different tiles -- matches.

        fp16 and all 1000 rows: an order difference in the fp32 sums flips an fp16
        rounding in only ~1 output in 4000, so a few sampled rows would miss it.
        """
        a, b, a_scale, b_scale, bias = _fp8_operands(1000, n, k, torch.float16)
        cuts = (0, 1, 17, 81, 1000)
        if len({select_config(hi - lo, n, k, fmt="fp8") for lo, hi in zip(cuts, cuts[1:])}) == 1:
            pytest.skip(f"every cut runs one tile at n={n} k={k} on this SM")  # as above
        full = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "swish")
        parts = [
            oasr.scaled_mm(
                a[lo:hi].contiguous(), b, a_scale[lo:hi].contiguous(), b_scale, bias, "swish"
            )
            for lo, hi in zip(cuts, cuts[1:])
        ]
        assert torch.equal(torch.cat(parts), full)

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_quantizing_epilogue_is_the_unfused_pair(self, dtype):
        """Every tile's fp8-output epilogue == ``quantize_static(scaled_mm(...))``, bit for bit."""
        m, n, k = 333, 1024, 512
        a, b, a_scale, b_scale, bias = _fp8_operands(m, n, k, dtype)
        out_mul = static_multiplier(torch.tensor([0.05], device="cuda"), None, n)
        code = 0 if dtype == torch.float16 else 1
        y = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "swish", out_dtype=dtype)
        unfused = oasr.quantize_static(y, out_mul, dtype=_FP8)
        for cfg in _fp8_variants().values():
            q = torch.empty(m, n, dtype=_FP8, device="cuda")
            _fp8_fn(cfg, scaled_mm_quant_func_name)(
                q, a, b, a_scale, b_scale, bias, out_mul, activation_id("swish"), code
            )
            assert torch.equal(_bytes(q), _bytes(unfused)), cfg.compile_name
        ref = reference_scaled_mm_quant(a, b, a_scale, b_scale, bias, "swish", out_mul, dtype)
        # The reference GEMM is exact, the kernel's fp32: within one e4m3 step.
        diff = (q.float() - ref.float()).abs()
        assert bool((diff <= ref.float().abs() * 2.0**-3 + 2.0**-9).all())

    def test_formats_cannot_be_mixed(self):
        a, b, a_scale, b_scale, _ = _fp8_operands(8, 256, 256, torch.float16)
        b_int8 = torch.zeros(256, 256, dtype=torch.int8, device="cuda")
        with pytest.raises(RuntimeError, match="A and B must be float8_e4m3fn"):
            oasr.scaled_mm(a, b_int8, a_scale, b_scale)

    def test_graph_replay_recomputes(self):
        a, b, a_scale, b_scale, bias = _fp8_operands(256, 512, 256, torch.float16)
        out = torch.empty(256, 512, dtype=torch.float16, device="cuda")

        def launch():
            return oasr.scaled_mm(a, b, a_scale, b_scale, bias, "relu", out=out)

        def mutate():
            a.copy_((-a.float()).to(_FP8))
            a_scale.mul_(2.0)

        assert_graph_replay(
            launch,
            out=out,
            mutate=mutate,
            expected=lambda: reference_scaled_mm(a, b, a_scale, b_scale, bias, "relu"),
            rtol=2.0**-8,
            atol=2e-3,
        )
