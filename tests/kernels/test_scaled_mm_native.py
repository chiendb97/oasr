# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The native (CUTLASS 3.x) scaled-GEMM lanes: Hopper (sm90), Blackwell (sm100, and fp8 on sm120).

Two halves:

* **The config space and the lane rules** -- pure functions of an SM family and a
  compute capability, checked on any machine: every native tile is one CUTLASS
  builds (one that is not fails its whole JIT module), the default lane on each
  device, int8 on sm100 confined to compute capability 10.0 (tcgen05 ``kind::i8``
  exists for ``sm_100a`` only) and built for that target, tuning entries routed to
  the lane they were measured on -- and, for sm120, whose TMA lane keeps the
  ``mma.sync`` lane as its companion, which of the two a shape is served by.
* **The kernels** -- run only where the device's native lane exists (H100, B200,
  an RTX 50 for fp8), and skipped elsewhere: every variant against the
  reference, the quantizing epilogue against the unfused pair bit for bit, every
  tile computing the same bits (the batch invariance each format's lane
  promises), graph replay, and the ``mma.sync`` A/B arm on the same device.  On
  sm120 also what the companion rests on: both lanes' tiles compute the same
  bits, so a row's value does not depend on which lane its batch was sent to.
"""

from __future__ import annotations

import pytest
import torch
from helpers import assert_graph_replay

import oasr
import oasr.jit.core as jcore
import oasr.jit.scaled_mm as jsm
from oasr.functionals.quant import static_multiplier
from oasr.functionals.scaled_mm import (
    _get_scaled_mm_module,
    activation_id,
    reference_scaled_mm,
    scaled_mm_quant,
)
from oasr.jit.scaled_mm import (
    LANE_ID,
    NATIVE_LANE_ID,
    NativeScaledMmConfig,
    ScaledGemvConfig,
    get_production_configs,
    scaled_mm_func_name,
    scaled_mm_quant_func_name,
)

_DTYPES = (torch.float16, torch.bfloat16)
_ACTIVATIONS = (None, "relu", "swish", "gelu", "gelu_tanh")
_FP8 = torch.float8_e4m3fn


def _as_device(monkeypatch, major: int, minor: int) -> None:
    monkeypatch.setattr(jsm, "_device_capability", lambda: (major, minor))


# =============================================================================
# The config space and the lane rules (any machine)
# =============================================================================


class TestConfigSpace:
    @pytest.mark.parametrize("key", sorted(NATIVE_LANE_ID))
    def test_every_native_tile_is_buildable(self, key):
        sm, fmt = key
        cfgs = {
            name: cfg
            for name, cfg in get_production_configs(sm, fmt, NATIVE_LANE_ID[key]).items()
            if not isinstance(cfg, ScaledGemvConfig)
        }
        assert len(cfgs) == len(jsm._NATIVE_TILES[sm]), "a production tile failed the predicate"
        for name, cfg in cfgs.items():
            assert isinstance(cfg, NativeScaledMmConfig)
            assert (
                name.startswith(f"sm{sm}_") and cfg.fmt == fmt and cfg.lane == NATIVE_LANE_ID[key]
            )
            # One summation order for every tile: one K tile is 128 elements, and
            # no native variant splits K.
            assert cfg.block_k == 128 and not cfg.stream_k

    @pytest.mark.parametrize(
        "cfg",
        [
            NativeScaledMmConfig(90, 256, 128, 2, 1, "pingpong"),  # a ping-pong WG owns <= 128 rows
            NativeScaledMmConfig(90, 64, 128, 1, 1, "cooperative"),  # two WGs need >= 128 rows
            NativeScaledMmConfig(90, 64, 128, 1, 1, "1sm"),  # not an sm90 schedule
            NativeScaledMmConfig(100, 256, 128, 1, 1, "1sm"),  # the 1-SM MMA is <= 128 rows
            NativeScaledMmConfig(100, 256, 128, 1, 1, "2sm"),  # a CTA pair needs an even cluster M
            NativeScaledMmConfig(100, 256, 160, 2, 1, "2sm"),  # 16-bit 2-SM TMA epilogue: N%64
            NativeScaledMmConfig(90, 64, 120, 1, 1, "pingpong"),  # N % 16
            NativeScaledMmConfig(90, 64, 128, 1, 1, "pingpong", block_k=64),  # BK = 128
            # sm120: f8f6f4 only, no multicast, a 64 x 32 epilogue sub-tile, and
            # two pipeline stages of A and B in 99 KiB of shared memory.
            NativeScaledMmConfig(120, 64, 128, 1, 1, "pingpong"),  # int8
            NativeScaledMmConfig(120, 64, 128, 2, 1, "pingpong", fp8=True),  # a cluster
            NativeScaledMmConfig(120, 128, 128, 1, 1, "cooperative", fp8=True),  # not built
            NativeScaledMmConfig(120, 32, 64, 1, 1, "pingpong", fp8=True),  # under 64 rows
            NativeScaledMmConfig(120, 64, 80, 1, 1, "pingpong", fp8=True),  # N % 32
            NativeScaledMmConfig(120, 128, 256, 1, 1, "pingpong", fp8=True),  # one stage fits
            NativeScaledMmConfig(120, 64, 128, 1, 1, "pingpong", block_k=64, fp8=True),  # BK
        ],
        ids=lambda c: c.compile_name,
    )
    def test_the_predicate_refuses_what_cutlass_asserts(self, cfg):
        assert not jsm._native_buildable(cfg)

    @pytest.mark.parametrize("key", sorted(NATIVE_LANE_ID))
    def test_a_tuning_entry_round_trips(self, key):
        for cfg in get_production_configs(key[0], key[1], NATIVE_LANE_ID[key]).values():
            params = jsm.config_to_params(cfg)
            assert params["lane"] == NATIVE_LANE_ID[key]
            assert jsm.config_from_params(params) == cfg

    @pytest.mark.parametrize("key", sorted(NATIVE_LANE_ID))
    def test_only_the_measured_lane_builds_the_gemv(self, key):
        """sm90 int8 carries the GEMV variants, under its own names; nothing else does."""
        sm, fmt = key
        gemv = [
            cfg
            for cfg in get_production_configs(sm, fmt, NATIVE_LANE_ID[key]).values()
            if isinstance(cfg, ScaledGemvConfig)
        ]
        if sm not in jsm._NATIVE_GEMV_SM or fmt != "int8":
            assert not gemv
            return
        assert len(gemv) == len(jsm._GEMV_PRODUCTION)
        for cfg in gemv:
            assert cfg.sm == sm and cfg.lane == NATIVE_LANE_ID[key]
            assert cfg.compile_name.startswith(f"sm{sm}_gemv_")
        mma = get_production_configs(sm, fmt, LANE_ID[fmt]).values()
        assert all(c.sm == 0 for c in mma if isinstance(c, ScaledGemvConfig))

    def test_names_are_unique_across_lanes(self):
        names = [
            scaled_mm_func_name(c)
            for key, lane in NATIVE_LANE_ID.items()
            for c in get_production_configs(key[0], key[1], lane).values()
        ]
        names += [
            scaled_mm_func_name(c)
            for fmt in jsm.FORMATS
            for c in get_production_configs(90, fmt, LANE_ID[fmt]).values()
        ]
        assert len(names) == len(set(names))


class TestDefaultLane:
    @pytest.mark.parametrize(
        "cap, int8_lane, fp8_lane",
        [
            ((9, 0), "sm90_int8_wgmma", "sm90_fp8_wgmma"),
            ((10, 0), "sm100_int8_umma", "sm100_fp8_umma"),
            # B300: the sm100 family, but no tcgen05 int8 to build for.
            ((10, 3), "sm80_int8_mma", "sm100_fp8_umma"),
            # RTX 50: CUTLASS's sm120 builder takes f8f6f4 and nothing else.
            ((12, 0), "sm80_int8_mma", "sm120_fp8_tma"),
            ((12, 1), "sm80_int8_mma", "sm120_fp8_tma"),
            ((8, 9), "sm80_int8_mma", "sm89_fp8_mma"),
        ],
    )
    def test_each_device_defaults_to_its_fastest_lane(self, monkeypatch, cap, int8_lane, fp8_lane):
        _as_device(monkeypatch, *cap)
        sm = jcore.sm_family(*cap)
        assert jsm.default_lane(sm, "int8") == int8_lane
        assert jsm.default_lane(sm, "fp8") == fp8_lane

    def test_naming_the_mma_sync_lane_on_hopper(self, monkeypatch):
        """The A/B arm: the 2.x configs, on a device whose default is native."""
        _as_device(monkeypatch, 9, 0)
        cfgs = get_production_configs(90, "int8", LANE_ID["int8"])
        assert cfgs and all(not isinstance(c, NativeScaledMmConfig) for c in cfgs.values())

    def test_a_lane_is_checked_against_its_family_and_format(self):
        with pytest.raises(ValueError, match="sm90's, not sm100's"):
            get_production_configs(100, "int8", "sm90_int8_wgmma")
        with pytest.raises(ValueError, match="serves fp8, not int8"):
            get_production_configs(90, "int8", "sm90_fp8_wgmma")
        with pytest.raises(ValueError, match="unknown scaled_mm lane"):
            get_production_configs(90, "int8", "sm90_int4_wgmma")

    def test_the_8bit_output_alignment(self):
        assert jsm.quant_n_alignment("sm90_int8_wgmma") == 16
        assert jsm.quant_n_alignment("sm100_fp8_umma") == 16
        assert jsm.quant_n_alignment("sm120_fp8_tma") == 16
        assert jsm.quant_n_alignment("sm80_int8_mma") == jsm.N_ALIGNMENT

    @pytest.mark.parametrize(
        "cap, fmt, lanes",
        [
            ((9, 0), "fp8", ["sm90_fp8_wgmma"]),
            ((10, 0), "int8", ["sm100_int8_umma"]),
            ((12, 0), "int8", ["sm80_int8_mma"]),
            # The one device served from two lanes, so from two modules.
            ((12, 0), "fp8", ["sm120_fp8_tma", "sm89_fp8_mma"]),
            ((8, 9), "fp8", ["sm89_fp8_mma"]),
        ],
    )
    def test_the_lanes_a_call_is_served_from(self, monkeypatch, cap, fmt, lanes):
        _as_device(monkeypatch, *cap)
        assert jsm.served_lanes(jcore.sm_family(*cap), fmt) == lanes


class TestHeuristic:
    @pytest.mark.parametrize(
        "key", sorted(k for k, lane in NATIVE_LANE_ID.items() if not jsm.companion_lane(lane))
    )
    def test_it_picks_a_production_tile_and_no_padding_tile(self, key):
        sm, fmt = key
        lane = NATIVE_LANE_ID[key]
        built = get_production_configs(sm, fmt, lane)
        for m in (1, 7, 64, 65, 200, 1000, 4096, 16384):
            for n, k in ((256, 256), (2048, 256), (256, 2048), (896, 18944), (5120, 1280)):
                cfg = jsm.heuristic_config(m, n, k, sm=sm, num_sms=132, fmt=fmt, lane=lane)
                assert built[cfg.compile_name] == cfg
                assert cfg.block_m == 64 or 2 * m > cfg.block_m, (m, n, k, cfg.compile_name)

    @pytest.mark.parametrize("lane", ["sm90_fp8_wgmma", "sm100_int8_umma", "sm100_fp8_umma"])
    def test_a_decode_step_takes_the_smallest_tile(self, lane):
        sm = jsm._NATIVE_LANE_KEY[lane][0]
        fmt = jsm.lane_format(lane)
        cfg = jsm.heuristic_config(1, 256, 256, sm=sm, num_sms=132, fmt=fmt, lane=lane)
        assert (cfg.block_m, cfg.block_n) == (64, 64)

    @pytest.mark.parametrize(
        "m, n, k, want",
        [
            (1, 256, 256, "sm90_gemv_r1_c4_w4"),
            (1, 4096, 11008, "sm90_gemv_r1_c4_w4"),
            # Two rows read the weight once: the single-row 8-warp variant the
            # mma.sync bands take from K = 1024 lost to wgmma by 1.48x here.
            (2, 5120, 1280, "sm90_gemv_r2_c4_w8"),
            (2, 18944, 3584, "sm90_gemv_r2_c4_w8"),
            (4, 512, 2048, "sm90_gemv_r1_c4_w8"),  # the mma.sync bands from M = 3
            (4, 4096, 11008, "sm90_b64x64x128_c1x1_pp"),  # a wide layer fills the GPU
            (17, 256, 256, "sm90_b64x64x128_c1x1_pp"),
        ],
    )
    def test_small_m_on_hopper_int8_takes_the_gemv(self, m, n, k, want):
        """Measured on an H100 (``_NATIVE_GEMV_SM``): wgmma's 64-row tile is padding there."""
        cfg = jsm.heuristic_config(m, n, k, sm=90, num_sms=132, lane="sm90_int8_wgmma")
        assert cfg.compile_name == want
        assert get_production_configs(90, "int8", "sm90_int8_wgmma")[want] == cfg

    def test_the_gemv_switch_turns_it_off(self, monkeypatch):
        """``OASR_SCALED_MM_GEMV=0`` holds for the native lane too: the smallest tile."""
        monkeypatch.setattr(jsm, "_GEMV_ENABLED", False)
        jsm._select.cache_clear()
        try:
            cfg = jsm.heuristic_config(1, 256, 256, sm=90, num_sms=132, lane="sm90_int8_wgmma")
            assert isinstance(cfg, NativeScaledMmConfig) and (cfg.block_m, cfg.block_n) == (64, 64)
        finally:
            jsm._select.cache_clear()


class TestCompanionLane:
    """sm120 fp8: the TMA lane serves beside the ``mma.sync`` lane, not instead of it.

    The numbers are an RTX 5090's (170 SMs), where the rule was measured.
    """

    SM, SMS = 120, 170
    LANE, MMA = "sm120_fp8_tma", LANE_ID["fp8"]

    def _pick(self, m, n, k, sms=SMS, lane=LANE, op=None):
        return jsm.heuristic_config(m, n, k, sm=self.SM, num_sms=sms, fmt="fp8", lane=lane, op=op)

    def test_only_sm120_keeps_a_companion(self):
        assert jsm.companion_lane(self.LANE) == self.MMA
        others = [lane for lane in NATIVE_LANE_ID.values() if lane != self.LANE]
        assert others and all(jsm.companion_lane(lane) is None for lane in others)
        assert jsm.companion_lane(self.MMA) is None

    def test_a_call_chooses_among_both_lanes_tiles(self):
        own = get_production_configs(self.SM, "fp8", self.LANE)
        mma = get_production_configs(self.SM, "fp8", self.MMA)
        both = jsm.selectable_configs(self.SM, "fp8", self.LANE)
        assert both == {**own, **mma} and len(both) == len(own) + len(mma)
        assert {c.lane for c in both.values()} == {self.LANE, self.MMA}
        # Named, the mma.sync lane is itself alone: the A/B arm.
        assert jsm.selectable_configs(self.SM, "fp8", self.MMA) == mma
        # A lane without a companion chooses among its own.
        assert jsm.selectable_configs(90, "fp8", "sm90_fp8_wgmma") == get_production_configs(
            90, "fp8", "sm90_fp8_wgmma"
        )

    @pytest.mark.parametrize(
        "m, n, k, tile",
        [
            # Measured against the best mma.sync tile: 0.88x, 0.78x ...
            (4096, 2048, 256, (64, 128)),
            (16384, 2048, 256, (64, 128)),  # K = 256 never takes the tall tile
            (8192, 1536, 384, (64, 128)),
            # ... and from K = 384 the tall tile once it has five CTAs an SM.
            (16384, 1536, 384, (128, 128)),
            (2048, 3072, 1024, (64, 128)),
            (4096, 4096, 1024, (128, 128)),
            (16384, 1024, 4096, (128, 128)),
        ],
    )
    def test_a_launch_that_fills_the_gpu_takes_a_tma_tile(self, m, n, k, tile):
        cfg = self._pick(m, n, k)
        assert cfg.lane == self.LANE and (cfg.block_m, cfg.block_n) == tile
        assert get_production_configs(self.SM, "fp8", self.LANE)[cfg.compile_name] == cfg

    @pytest.mark.parametrize(
        "m, n, k",
        [
            (1, 256, 256),  # a decode step: the warp-specialized launch costs 1.3x there
            (200, 2048, 256),
            (2048, 2048, 256),  # 512 CTAs of 64 x 128 on 170 SMs: three an SM, not 4.5
            (1024, 3072, 1024),
            (16384, 1280, 5120),  # past the deepest K a TMA tile won at
            (4096, 18944, 18944),
        ],
    )
    def test_any_other_launch_is_the_mma_sync_lanes_pick(self, m, n, k):
        cfg = self._pick(m, n, k)
        assert cfg.lane == self.MMA
        assert cfg == self._pick(m, n, k, lane=self.MMA)

    def test_the_threshold_is_per_sm(self):
        """A part with fewer SMs fills sooner: the rule counts CTAs an SM, not outputs."""
        m, n, k = 1024, 2048, 256  # 256 CTAs of 64 x 128
        assert self._pick(m, n, k).lane == self.MMA  # 1.5 an SM on 170
        assert self._pick(m, n, k, sms=48).lane == self.LANE  # 5.3 an SM on 48

    @pytest.mark.parametrize("k", [16, 272, 1040, 4080])
    def test_a_k_of_part_mma_steps_stays_on_mma_sync(self, k):
        """The lanes put the K remainder at opposite ends, and round differently for it."""
        assert jsm.COMPANION_K_STEP == 32 and k % 32
        native = next(iter(get_production_configs(self.SM, "fp8", self.LANE).values()))
        mma = next(iter(get_production_configs(self.SM, "fp8", self.MMA).values()))
        assert not jsm.serves_shape(native, k) and jsm.serves_shape(mma, k)
        assert jsm.serves_shape(native, k + 16)
        assert self._pick(16384, 4096, k).lane == self.MMA
        # A lane that serves alone rounds one way at any K.
        hopper = next(iter(get_production_configs(90, "fp8", "sm90_fp8_wgmma").values()))
        assert jsm.serves_shape(hopper, k)

    def test_a_quantizing_launch_a_tma_tile_cannot_store_is_fused_on_mma_sync(self):
        """N % 16 == 8: the TMA lane would run two launches, the mma.sync launcher fuses."""
        quant = jsm.FORMAT_OPS["fp8"][1]
        assert self._pick(4096, 2056, 256).lane == self.LANE
        assert self._pick(4096, 2056, 256, op=quant).lane == self.MMA
        assert self._pick(4096, 2048, 256, op=quant).lane == self.LANE
        with pytest.raises(ValueError, match="is a int8 launch, not fp8"):
            self._pick(4096, 2048, 256, op=jsm.FORMAT_OPS["int8"][1])


class TestTuningEntries:
    def test_a_companion_lanes_entry_serves_the_native_lane(self, monkeypatch):
        """sm120: one tuning file names tiles of both lanes, and both resolve."""
        _as_device(monkeypatch, 12, 0)
        op, lane, mma_lane = "scaled_mm_fp8", "sm120_fp8_tma", LANE_ID["fp8"]
        native = next(iter(get_production_configs(120, "fp8", lane).values()))
        mma = next(iter(get_production_configs(120, "fp8", mma_lane).values()))
        assert jsm._unusable_reason(op, native, 120, lane) is None
        assert jsm._unusable_reason(op, mma, 120, lane) is None
        assert jsm._unusable_reason(op, mma, 120) is None  # the default on this (faked) device
        # Named, the mma.sync lane is the 2.x arm and takes no TMA tile.
        assert "belongs to lane" in jsm._unusable_reason(op, native, 120, mma_lane)
        # A TMA tile at a K the two lanes round differently is refused, by K.
        assert "K=272" in jsm._unusable_reason(op, native, 120, lane, 272)
        assert jsm._unusable_reason(op, native, 120, lane, 256) is None
        assert jsm._unusable_reason(op, mma, 120, lane, 272) is None

    def test_an_entry_serves_only_the_lane_it_was_measured_on(self, monkeypatch):
        _as_device(monkeypatch, 9, 0)
        native = next(iter(get_production_configs(90, "int8", "sm90_int8_wgmma").values()))
        mma = next(iter(get_production_configs(90, "int8", LANE_ID["int8"]).values()))
        assert jsm._unusable_reason("scaled_mm", native, 90, "sm90_int8_wgmma") is None
        assert jsm._unusable_reason("scaled_mm", mma, 90, LANE_ID["int8"]) is None
        assert "belongs to lane" in jsm._unusable_reason("scaled_mm", native, 90, LANE_ID["int8"])
        assert "belongs to lane" in jsm._unusable_reason("scaled_mm", mma, 90, "sm90_int8_wgmma")
        # The default lane on this (faked) Hopper is the native one.
        assert jsm._unusable_reason("scaled_mm", native, 90) is None
        # A GEMV entry is its lane's too: the same kernel, another module.
        gemv = get_production_configs(90, "int8", "sm90_int8_wgmma")["sm90_gemv_r1_c4_w4"]
        assert jsm._unusable_reason("scaled_mm_quant", gemv, 90, "sm90_int8_wgmma") is None
        assert "belongs to lane" in jsm._unusable_reason("scaled_mm", gemv, 90, LANE_ID["int8"])


class TestBuild:
    def test_the_native_template_renders(self):
        from oasr.jit.templates import render_template

        for key, lane in NATIVE_LANE_ID.items():
            cfg = next(iter(get_production_configs(key[0], key[1], lane).values()))
            text = render_template(
                "scaled_mm_cutlass_template_sm90.cu.jinja",
                op_name="probe",
                fp8=cfg.fp8,
                func_name=scaled_mm_func_name(cfg),
                quant_func_name=scaled_mm_quant_func_name(cfg),
                tile_m=cfg.block_m,
                tile_n=cfg.block_n,
                tile_k=cfg.block_k,
                cluster_m=cfg.cluster_m,
                cluster_n=cfg.cluster_n,
                schedule=cfg.cpp_schedule,
                sm_version=cfg.sm,
            )
            assert f"NativeSchedule::{cfg.cpp_schedule}, {cfg.sm}>" in text
            assert f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({scaled_mm_quant_func_name(cfg)}" in text

    def test_int8_on_sm100_builds_for_sm_100a(self, monkeypatch):
        """``sm_100f`` defines no tcgen05 ``kind::i8``: the int8 module must name ``sm_100a``."""
        monkeypatch.setattr(jcore, "_get_cuda_arch", lambda: (10, 0))
        flags = jcore._default_cuda_cflags(jsm._NATIVE_GENCODE[(100, "int8")])
        assert "-gencode=arch=compute_100a,code=sm_100a" in flags
        assert "-gencode=arch=compute_100f,code=sm_100f" in jcore._default_cuda_cflags()
        assert (100, "fp8") not in jsm._NATIVE_GENCODE  # fp8 keeps the family target


# =============================================================================
# The kernels (H100 / B200, and an RTX 50 for fp8)
# =============================================================================


def _native_lanes_here() -> list:
    """``[(fmt, lane), ...]`` of the native lanes this device runs."""
    if not torch.cuda.is_available():
        return []
    sm = jcore.sm_family(*torch.cuda.get_device_capability())
    return [
        (fmt, NATIVE_LANE_ID[(sm, fmt)])
        for fmt in jsm.FORMATS
        if jsm.native_lane_available(sm, fmt)
    ]


_HERE = _native_lanes_here()
_VARIANTS = [
    (fmt, lane, name)
    for fmt, lane in _HERE
    for name in sorted(get_production_configs(fmt=fmt, lane=lane))
]
needs_native = pytest.mark.skipif(not _HERE, reason="no native scaled-GEMM lane on this device")


def _operands(fmt: str, m: int, n: int, k: int, dtype: torch.dtype, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if fmt == "int8":
        a = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8, device="cuda")
        b = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8, device="cuda")
        a_scale = torch.rand(m, generator=g, device="cuda") * 0.01 + 1e-3
        b_scale = torch.rand(n, generator=g, device="cuda") * 0.01 + 1e-3
    else:
        a = (torch.randn(m, k, generator=g, device="cuda") * 64.0).clamp(-448, 448).to(_FP8)
        b = (torch.randn(n, k, generator=g, device="cuda") * 64.0).clamp(-448, 448).to(_FP8)
        a_scale = torch.rand(m, generator=g, device="cuda") * 1e-3 + 1e-4
        b_scale = torch.rand(n, generator=g, device="cuda") * 1e-3 + 1e-4
    bias = torch.randn(n, generator=g, device="cuda").to(dtype)
    return a, b, a_scale, b_scale, bias


def _assert_close(fmt: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    """An output ulp (int8: the accumulator is exact), plus fp8's fp32 summation."""
    assert not torch.isnan(got).any()
    if fmt == "int8":
        rel, atol = (2.0**-9 if got.dtype == torch.float16 else 2.0**-6), 1e-3
    else:
        rel, atol = (2.0**-8 if got.dtype == torch.float16 else 2.0**-6), 2e-3
    diff = (got.float() - ref.float()).abs()
    assert bool((diff <= ref.float().abs() * rel + atol).all()), f"max diff {float(diff.max())}"


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


@needs_native
@pytest.mark.cuda
class TestEveryNativeVariant:
    @pytest.mark.parametrize("fmt,lane,name", _VARIANTS)
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("m,n,k", [(1710, 128, 384), (200, 264, 384), (1, 256, 2048)])
    def test_variant(self, fmt, lane, name, dtype, m, n, k):
        cfg = get_production_configs(fmt=fmt, lane=lane)[name]
        fn = getattr(_get_scaled_mm_module(fmt, lane), scaled_mm_func_name(cfg))
        a, b, a_scale, b_scale, bias = _operands(fmt, m, n, k, dtype, seed=m + n)
        for act in _ACTIVATIONS:
            out = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
            fn(out, a, b, a_scale, b_scale, bias, activation_id(act))
            _assert_close(fmt, out, reference_scaled_mm(a, b, a_scale, b_scale, bias, act, dtype))

    @pytest.mark.parametrize("fmt,lane,name", _VARIANTS)
    def test_a_static_per_tensor_scale(self, fmt, lane, name):
        """The activation-scale leaf's runtime switch: one scale for every row."""
        cfg = get_production_configs(fmt=fmt, lane=lane)[name]
        fn = getattr(_get_scaled_mm_module(fmt, lane), scaled_mm_func_name(cfg))
        a, b, _, b_scale, bias = _operands(fmt, 300, 512, 256, torch.float16)
        scale = torch.tensor([3e-3], device="cuda")
        out = torch.empty(300, 512, dtype=torch.float16, device="cuda")
        fn(out, a, b, scale, b_scale, None, activation_id("swish"))
        _assert_close(fmt, out, reference_scaled_mm(a, b, scale, b_scale, None, "swish"))

    @pytest.mark.parametrize("fmt,lane,name", _VARIANTS)
    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_quantizing_epilogue_is_the_unfused_pair(self, fmt, lane, name, dtype):
        """The 8-bit-output epilogue == ``quantize_static(scaled_mm(...))``, bit for bit."""
        cfg = get_production_configs(fmt=fmt, lane=lane)[name]
        m, n, k = 333, 1024, 512
        qdtype = torch.int8 if fmt == "int8" else _FP8
        a, b, a_scale, b_scale, bias = _operands(fmt, m, n, k, dtype)
        out_mul = static_multiplier(torch.tensor([0.05], device="cuda"), None, n)
        fp = torch.empty(m, n, dtype=dtype, device="cuda")
        getattr(_get_scaled_mm_module(fmt, lane), scaled_mm_func_name(cfg))(
            fp, a, b, a_scale, b_scale, bias, activation_id("swish")
        )
        unfused = oasr.quantize_static(fp, out_mul, dtype=qdtype)
        q = torch.empty(m, n, dtype=qdtype, device="cuda")
        getattr(_get_scaled_mm_module(fmt, lane), scaled_mm_quant_func_name(cfg))(
            q,
            a,
            b,
            a_scale,
            b_scale,
            bias,
            out_mul,
            activation_id("swish"),
            int(dtype != torch.float16),
        )
        assert torch.equal(_bytes(q), _bytes(unfused)), cfg.compile_name


@needs_native
@pytest.mark.cuda
class TestNativeLaneInvariants:
    @pytest.mark.parametrize("fmt,lane", _HERE)
    @pytest.mark.parametrize("m,n,k", [(1000, 768, 2048), (300, 896, 18944)])
    def test_every_tile_computes_the_same_bits(self, fmt, lane, m, n, k):
        """int8: an exact accumulator; fp8: one summation order for every tile."""
        a, b, a_scale, b_scale, bias = _operands(fmt, m, n, k, torch.float16)
        mod = _get_scaled_mm_module(fmt, lane)
        outs = {}
        for name, cfg in get_production_configs(fmt=fmt, lane=lane).items():
            out = torch.empty(m, n, dtype=torch.float16, device="cuda")
            getattr(mod, scaled_mm_func_name(cfg))(out, a, b, a_scale, b_scale, bias, 3)
            outs[name] = out
        first = next(iter(outs.values()))
        assert all(torch.equal(o, first) for o in outs.values()), "a tile computed other bits"

    @pytest.mark.parametrize("fmt,lane", _HERE)
    def test_rows_are_bitwise_independent_of_the_batch(self, fmt, lane):
        n, k = 768, 2048
        a, b, a_scale, b_scale, bias = _operands(fmt, 1000, n, k, torch.float16)
        cuts = (0, 1, 17, 81, 1000)
        full = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "swish", lane=lane)
        parts = [
            oasr.scaled_mm(
                a[lo:hi].contiguous(),
                b,
                a_scale[lo:hi].contiguous(),
                b_scale,
                bias,
                "swish",
                lane=lane,
            )
            for lo, hi in zip(cuts, cuts[1:])
        ]
        assert torch.equal(torch.cat(parts), full)

    @pytest.mark.parametrize("fmt,lane", _HERE)
    def test_an_unaligned_quantizing_launch_unfuses(self, fmt, lane):
        """N % 16 != 0 has no 8-bit TMA store: the functional runs the unfused pair."""
        m, n, k = 64, 264, 256
        qdtype = torch.int8 if fmt == "int8" else _FP8
        a, b, a_scale, b_scale, bias = _operands(fmt, m, n, k, torch.float16)
        out_mul = static_multiplier(torch.tensor([0.05], device="cuda"), None, n)
        q = scaled_mm_quant(a, b, a_scale, b_scale, bias, "relu", out_mul, torch.float16, lane=lane)
        y = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "relu", lane=lane)
        assert torch.equal(_bytes(q), _bytes(oasr.quantize_static(y, out_mul, dtype=qdtype)))

    @pytest.mark.parametrize("fmt,lane", _HERE)
    def test_the_mma_sync_arm_agrees(self, fmt, lane):
        """The A/B arm on the same device: both lanes within the reference's tolerance."""
        a, b, a_scale, b_scale, bias = _operands(fmt, 512, 1024, 512, torch.bfloat16)
        ref = reference_scaled_mm(a, b, a_scale, b_scale, bias, "gelu", torch.bfloat16)
        for which in (lane, LANE_ID[fmt]):
            got = oasr.scaled_mm(
                a, b, a_scale, b_scale, bias, "gelu", out_dtype=torch.bfloat16, lane=which
            )
            _assert_close(fmt, got, ref)

    @pytest.mark.parametrize("fmt,lane", _HERE)
    def test_graph_replay_recomputes(self, fmt, lane):
        a, b, a_scale, b_scale, bias = _operands(fmt, 256, 512, 256, torch.float16)
        out = torch.empty(256, 512, dtype=torch.float16, device="cuda")

        def launch():
            return oasr.scaled_mm(a, b, a_scale, b_scale, bias, "relu", out=out, lane=lane)

        def mutate():
            a.copy_((-a.float()).to(a.dtype))
            a_scale.mul_(2.0)

        assert_graph_replay(
            launch,
            out=out,
            mutate=mutate,
            expected=lambda: reference_scaled_mm(a, b, a_scale, b_scale, bias, "relu"),
            rtol=2.0**-8,
            atol=2e-3,
        )


# -----------------------------------------------------------------------------
# A lane that serves beside its mma.sync companion (sm120 fp8)
# -----------------------------------------------------------------------------

_PAIRS = [(fmt, lane, jsm.companion_lane(lane)) for fmt, lane in _HERE if jsm.companion_lane(lane)]
needs_companion = pytest.mark.skipif(
    not _PAIRS, reason="no native lane with a mma.sync companion on this device (sm120 fp8)"
)

#: A width no shipped tuning file covers, so the shape heuristic decides the lane.
_N = 3104


def _uncovered(fmt: str, n: int, k: int) -> None:
    for op in jsm.FORMAT_OPS[fmt]:
        assert jsm.signature_tier(op, n, k) is None, f"a tuning entry covers {op} N={n} K={k}"


@needs_companion
@pytest.mark.cuda
class TestCompanionLaneOnDevice:
    @pytest.mark.parametrize("fmt,lane,mma", _PAIRS)
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("m,n,k", [(1000, 768, 2048), (300, 896, 18944), (2500, 1024, 96)])
    def test_every_tile_of_both_lanes_computes_the_same_bits(self, fmt, lane, mma, dtype, m, n, k):
        """What lets one call go to either lane: fp- and 8-bit-output launchers alike.

        Every activation, with and without a bias, a scale per token and one per
        tensor: the two kernels are separate translation units of one epilogue,
        and under fast math nothing but this says they contract it alike.
        """
        assert k % jsm.COMPANION_K_STEP == 0
        a, b, a_scale, b_scale, bias = _operands(fmt, m, n, k, dtype, seed=k)
        out_mul = static_multiplier(torch.tensor([0.05], device="cuda"), None, n)
        static = torch.tensor([3e-4], device="cuda")
        configs = jsm.selectable_configs(fmt=fmt, lane=lane)
        assert {cfg.lane for cfg in configs.values()} == {lane, mma}
        cases = [(act, bias, a_scale) for act in _ACTIVATIONS]
        cases += [("swish", None, a_scale), (None, bias, static), ("relu", None, static)]
        for act, case_bias, scale in cases:
            fp, q = {}, {}
            for name, cfg in configs.items():
                mod = _get_scaled_mm_module(fmt, cfg.lane)
                fp[name] = torch.empty(m, n, dtype=dtype, device="cuda")
                getattr(mod, scaled_mm_func_name(cfg))(
                    fp[name], a, b, scale, b_scale, case_bias, activation_id(act)
                )
                q[name] = torch.empty(m, n, dtype=a.dtype, device="cuda")
                getattr(mod, scaled_mm_quant_func_name(cfg))(
                    q[name],
                    a,
                    b,
                    scale,
                    b_scale,
                    case_bias,
                    out_mul,
                    activation_id(act),
                    int(dtype != torch.float16),
                )
            for kind, outs in (("fp", fp), ("8-bit", q)):
                first = _bytes(next(iter(outs.values())))
                differ = [name for name, out in outs.items() if not torch.equal(_bytes(out), first)]
                where = f"{kind} output, activation {act}, bias {case_bias is not None}"
                assert not differ, f"other bits from {differ} ({where})"

    @pytest.mark.parametrize("fmt,lane,mma", _PAIRS)
    @pytest.mark.parametrize("k", [1056, 1040])
    def test_rows_are_bitwise_independent_of_the_lane_their_batch_took(self, fmt, lane, mma, k):
        """A batch on a TMA tile, its rows again in batches the mma.sync lane serves.

        K = 1056 is whole MMA steps: the full batch is a TMA tile's.  K = 1040
        is not, and there the two lanes round apart (about one output in 50 000
        in its last bit): the selection keeps that K on one lane, and this is
        the test that fails if it stops.
        """
        m = 8192
        _uncovered(fmt, _N, k)
        a, b, a_scale, b_scale, bias = _operands(fmt, m, _N, k, torch.float16, seed=k)
        cuts = (0, 1, 17, 300, 2000, m)
        picks = [jsm.select_config(hi - lo, _N, k, fmt=fmt).lane for lo, hi in zip(cuts, cuts[1:])]
        full_lane = jsm.select_config(m, _N, k, fmt=fmt).lane
        if k % jsm.COMPANION_K_STEP == 0:
            assert full_lane == lane and mma in picks, "the test must cross the lanes"
        else:
            assert full_lane == mma and set(picks) == {mma}
        full = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "swish")
        parts = [
            oasr.scaled_mm(
                a[lo:hi].contiguous(), b, a_scale[lo:hi].contiguous(), b_scale, bias, "swish"
            )
            for lo, hi in zip(cuts, cuts[1:])
        ]
        assert torch.equal(torch.cat(parts), full)
        assert torch.equal(full, oasr.scaled_mm(a, b, a_scale, b_scale, bias, "swish", lane=mma))

    @pytest.mark.parametrize("fmt,lane,mma", _PAIRS)
    @pytest.mark.parametrize("n", [_N, _N + 8])
    def test_a_quantizing_launch_is_the_unfused_pair_on_either_lane(self, fmt, lane, mma, n):
        """N % 16 == 0 fuses on a TMA tile; N % 16 == 8 on the mma.sync lane's."""
        m, k = 4096, 256
        _uncovered(fmt, n, k)
        want = lane if n % 16 == 0 else mma
        assert jsm.select_quant_config(m, n, k, fmt=fmt).lane == want
        a, b, a_scale, b_scale, bias = _operands(fmt, m, n, k, torch.bfloat16)
        out_mul = static_multiplier(torch.tensor([0.05], device="cuda"), None, n)
        q = scaled_mm_quant(a, b, a_scale, b_scale, bias, "relu", out_mul, torch.bfloat16)
        y = oasr.scaled_mm(a, b, a_scale, b_scale, bias, "relu", out_dtype=torch.bfloat16, lane=mma)
        assert torch.equal(_bytes(q), _bytes(oasr.quantize_static(y, out_mul, dtype=a.dtype)))

    @pytest.mark.parametrize("fmt,lane,mma", _PAIRS)
    def test_graph_replay_recomputes_on_a_tma_tile(self, fmt, lane, mma):
        """A captured TMA launch reads its operands again: the descriptors hold addresses."""
        m, k = 4096, 256
        _uncovered(fmt, _N, k)
        assert jsm.select_config(m, _N, k, fmt=fmt).lane == lane
        a, b, a_scale, b_scale, bias = _operands(fmt, m, _N, k, torch.float16)
        out = torch.empty(m, _N, dtype=torch.float16, device="cuda")

        def launch():
            return oasr.scaled_mm(a, b, a_scale, b_scale, bias, "relu", out=out)

        def mutate():
            a.copy_((-a.float()).to(a.dtype))
            a_scale.mul_(2.0)

        assert_graph_replay(
            launch,
            out=out,
            mutate=mutate,
            expected=lambda: reference_scaled_mm(a, b, a_scale, b_scale, bias, "relu"),
            rtol=2.0**-8,
            atol=2e-3,
        )
