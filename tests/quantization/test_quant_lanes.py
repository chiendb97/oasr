# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``oasr/quantization/kernels/lanes.py`` and the lane choice at bind.

What a quantized layer runs on is decided once, at bind, and must be what the
report says it is (AGENTS.md rule 3):

* **the device is keyed by its kernel family**, as the JIT builds it: an sm_121
  device runs the sm_120 kernels, an sm_87 one the sm_86 kernels.  Keyed by the
  raw capability, every lane table missed them -- the GEMMs fell to a torch lane
  and a quantized convolution raised;
* **``auto`` never falls back to a torch lane**.  The torch lanes are baselines
  and A/B arms, reached by naming ``torch``; what the CUTLASS lanes cannot serve
  is a declared gap (sm75 runs the counted torch reference) or a refusal, and a
  GEMM outside their operand contract is not selected at all;
* **a bad ``OASR_SCALED_MM_BACKEND`` is refused where it takes effect**, the first
  bind -- not at import, which every model file reaches.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import oasr.jit.scaled_mm as jsm
import oasr.quantization.kernels.lanes as lanes
from oasr.jit.core import sm_family
from oasr.layers import Conv2d, Linear
from oasr.layers._backend import gap_hits
from oasr.quantization import QuantizationSpec, apply_quantization, bind_quantization
from oasr.quantization.kernels import (
    CutlassSm80Int8Lane,
    CutlassSm89Fp8Lane,
    TorchIntMMLane,
    TorchScaledMMLane,
)
from oasr.quantization.kernels.lanes import CutlassSm80Int8ConvLane
from oasr.quantization.spec import FP8_W8A8, INT8_W8A8, QuantGroup

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="bind picks a lane on CUDA")


class _Wrap(torch.nn.Module):
    """A one-layer model, so a spec can name it."""

    def __init__(self, layer: torch.nn.Module) -> None:
        super().__init__()
        self.layer = layer


def _quantized_linear(in_features: int = 64, out_features: int = 96) -> Linear:
    torch.manual_seed(0)
    layer = Linear(in_features, out_features)
    holder = _Wrap(layer)
    apply_quantization(
        holder, QuantizationSpec((QuantGroup(INT8_W8A8, ("layer",)),)), quantize=True
    )
    return layer


def _quantized_conv() -> Conv2d:
    torch.manual_seed(0)
    layer = Conv2d(16, 32, 3, stride=2)
    layer.register_buffer("input_scale", torch.full((1,), 0.02))
    spec = QuantizationSpec.for_model(_Wrap(layer), INT8_W8A8, module_types=("conv",))
    apply_quantization(_Wrap(layer), spec, quantize=True)
    return layer


def _as_device(monkeypatch, major: int, minor: int) -> None:
    import oasr.jit.scaled_mm as jsm

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (major, minor))
    # Whether a native lane runs reads the process's capability, not the patched
    # query above: on a real cc 10.0 card a simulated 10.3 still bound the native
    # int8 lane, which 10.3 cannot run.
    monkeypatch.setattr(jsm, "_device_capability", lambda: (major, minor))


class TestSmFamily:
    @pytest.mark.parametrize(
        "cap, family",
        [((8, 0), 80), ((8, 7), 86), ((8, 8), 86), ((10, 3), 100), ((12, 1), 120), ((12, 0), 120)],
    )
    def test_a_device_runs_its_family(self, cap, family):
        assert sm_family(*cap) == family

    def test_an_unbuilt_capability_is_itself(self):
        """Not some other architecture's entry: a lane table then refuses it by name."""
        assert sm_family(11, 0) == 110
        assert not CutlassSm80Int8Lane.is_supported(sm_family(11, 0))[0]

    @cuda
    @pytest.mark.parametrize("cap", [(12, 1), (8, 7), (10, 3)])
    def test_bind_keys_the_gemm_lane_by_family(self, monkeypatch, cap):
        layer = _quantized_linear().cuda().half()
        _as_device(monkeypatch, *cap)
        bind_quantization(_Wrap(layer))
        assert isinstance(layer.quant_method.lane, CutlassSm80Int8Lane)
        native = sm_family(*cap) in (80, 86, 89, 120)
        assert layer.quant_method.lane_note == (
            "native" if native else f"non-native lane on sm{sm_family(*cap)}"
        )

    @cuda
    def test_bind_keys_the_conv_lane_by_family(self, monkeypatch):
        layer = _quantized_conv().cuda().half()
        _as_device(monkeypatch, 12, 1)
        bind_quantization(_Wrap(layer))
        assert isinstance(layer.quant_method.lane, CutlassSm80Int8ConvLane)
        assert layer.quant_method.lane_note == "native"


class TestAutoNeverFallsBackToTorch:
    def test_the_torch_lanes_are_not_auto_candidates(self):
        assert not TorchIntMMLane.in_auto and not TorchScaledMMLane.in_auto
        assert CutlassSm80Int8Lane.in_auto

    def test_sm75_has_no_auto_lane(self, monkeypatch):
        monkeypatch.setattr(lanes, "_backend", lambda: "auto")
        lane, why = lanes.choose_lane(INT8_W8A8, 96, 64, torch.float16, 75)
        assert lane is None and "cutlass_sm80_int8" in why and "torch" not in why

    def test_an_unaligned_gemm_has_no_auto_lane(self, monkeypatch):
        monkeypatch.setattr(lanes, "_backend", lambda: "auto")
        assert lanes.choose_lane(INT8_W8A8, 96, 24, torch.float16, 120)[0] is None
        assert lanes.choose_lane(FP8_W8A8, 96, 24, torch.float16, 120)[0] is None

    def test_naming_torch_reaches_the_torch_lanes(self, monkeypatch):
        monkeypatch.setattr(lanes, "_backend", lambda: "torch")
        assert isinstance(
            lanes.choose_lane(INT8_W8A8, 96, 64, torch.float16, 75)[0], TorchIntMMLane
        )
        lane, _ = lanes.choose_lane(FP8_W8A8, 96, 64, torch.float16, 120)
        assert isinstance(lane, TorchScaledMMLane)

    @cuda
    def test_sm75_takes_the_declared_gap(self, monkeypatch):
        """The gap the report counts, running the torch reference -- it used to be
        unreachable, because ``auto`` handed sm75 to ``torch._int_mm`` as 'native'."""
        monkeypatch.setattr(lanes, "_backend", lambda: "auto")
        layer = _quantized_linear().cuda().half()
        _as_device(monkeypatch, 7, 5)
        before = gap_hits().get("scaled-mm-int8-sm75", 0)
        bind_quantization(_Wrap(layer))
        assert layer.quant_method.lane is None
        assert layer.quant_method.lane_note == "reference (declared gap scaled-mm-int8-sm75)"
        assert gap_hits()["scaled-mm-int8-sm75"] == before + 1


class TestNativeLanes:
    """The native CUTLASS 3.x lanes come first where they run, and only there."""

    @pytest.fixture(autouse=True)
    def _auto(self, monkeypatch):
        monkeypatch.setattr(lanes, "_backend", lambda: "auto")

    @pytest.mark.parametrize(
        "cap, fmt, lane_cls",
        [
            ((9, 0), "int8", lanes.CutlassSm90Int8Lane),
            ((9, 0), "fp8", lanes.CutlassSm90Fp8Lane),
            ((10, 0), "int8", lanes.CutlassSm100Int8Lane),
            ((10, 0), "fp8", lanes.CutlassSm100Fp8Lane),
            # B300: no tcgen05 int8 (sm_100a only), so the mma.sync lane, reported as such.
            ((10, 3), "int8", CutlassSm80Int8Lane),
            ((10, 3), "fp8", lanes.CutlassSm100Fp8Lane),
            # RTX 50: CUTLASS's sm120 builder is fp8 only; mma.sync is its int8 path.
            ((12, 0), "int8", CutlassSm80Int8Lane),
            ((12, 0), "fp8", lanes.CutlassSm120Fp8Lane),
            ((12, 1), "fp8", lanes.CutlassSm120Fp8Lane),
            ((8, 9), "fp8", CutlassSm89Fp8Lane),
        ],
    )
    def test_auto_takes_the_native_lane_where_it_runs(self, monkeypatch, cap, fmt, lane_cls):
        monkeypatch.setattr(jsm, "_device_capability", lambda: cap)
        scheme = INT8_W8A8 if fmt == "int8" else FP8_W8A8
        lane, note = lanes.choose_lane(scheme, 768, 256, torch.float16, sm_family(*cap))
        assert type(lane) is lane_cls
        native = lane_cls.kernel == "native" or sm_family(*cap) in (89, 120)
        assert note == ("native" if native else f"non-native lane on sm{sm_family(*cap)}")

    def test_a_native_lane_runs_on_its_own_family_only(self, monkeypatch):
        """An sm120 lane on a Hopper process: refused by family, so mma.sync serves."""
        monkeypatch.setattr(jsm, "_device_capability", lambda: (12, 0))
        ok, why = lanes.CutlassSm120Fp8Lane.is_supported(90)
        assert not ok and "sm120" in why
        assert lanes.CutlassSm120Fp8Lane.is_supported(120) == (True, "")
        # Its family, on a device of another: nothing native runs in this process.
        monkeypatch.setattr(jsm, "_device_capability", lambda: (8, 9))
        ok, why = lanes.CutlassSm120Fp8Lane.is_supported(120)
        assert not ok and "no native fp8 kernel runs" in why
        ok, why = lanes.CutlassSm100Int8Lane.is_supported(100)
        assert not ok and "sm_100a only" in why

    def test_the_sm120_lane_serves_fp8_alone(self, monkeypatch):
        monkeypatch.setattr(jsm, "_device_capability", lambda: (12, 0))
        cls = lanes.CutlassSm120Fp8Lane
        assert cls.can_implement(FP8_W8A8, 768, 256, torch.bfloat16) == (True, "")
        ok, why = cls.can_implement(INT8_W8A8, 768, 256, torch.float16)
        assert not ok and "fp8" in why
        ok, why = cls.can_implement(FP8_W8A8, 768, 250, torch.float16)
        assert not ok and "K % 16" in why
        # A K of part MMA steps is the lane's too: its companion's tiles serve it.
        assert cls.can_implement(FP8_W8A8, 768, 144, torch.float16) == (True, "")

    def test_mma_sync_names_the_2x_lanes(self, monkeypatch):
        """The A/B arm for what a native lane buys: the mma.sync lane on Hopper."""
        monkeypatch.setattr(lanes, "_backend", lambda: "mma_sync")
        monkeypatch.setattr(jsm, "_device_capability", lambda: (9, 0))
        lane, note = lanes.choose_lane(INT8_W8A8, 768, 256, torch.float16, 90)
        assert type(lane) is CutlassSm80Int8Lane and note == "non-native lane on sm90"
        lane, _ = lanes.choose_lane(FP8_W8A8, 768, 256, torch.float16, 90)
        assert type(lane) is CutlassSm89Fp8Lane
        # No torch lane, and on sm75 nothing: naming a backend requires it.
        assert lanes.choose_lane(INT8_W8A8, 768, 256, torch.float16, 75)[0] is None
        # RTX 50: the 2.x lane alone, where the default serves from it and the TMA lane.
        monkeypatch.setattr(jsm, "_device_capability", lambda: (12, 0))
        lane, note = lanes.choose_lane(FP8_W8A8, 768, 256, torch.float16, 120)
        assert type(lane) is CutlassSm89Fp8Lane and note == "native"

    def test_cutlass_prefers_native(self, monkeypatch):
        monkeypatch.setattr(lanes, "_backend", lambda: "cutlass")
        monkeypatch.setattr(jsm, "_device_capability", lambda: (9, 0))
        lane, _ = lanes.choose_lane(INT8_W8A8, 768, 256, torch.float16, 90)
        assert type(lane) is lanes.CutlassSm90Int8Lane
        monkeypatch.setattr(jsm, "_device_capability", lambda: (12, 0))
        lane, _ = lanes.choose_lane(FP8_W8A8, 768, 256, torch.float16, 120)
        assert type(lane) is lanes.CutlassSm120Fp8Lane

    def test_the_lane_ids_match_the_jit(self):
        """The lane classes spell their ids out (no import per call); pinned here."""
        native = [
            cls for cls in lanes._LANES if cls.backend == "cutlass" and cls.kernel == "native"
        ]
        for cls in native:
            assert cls.lane == jsm.NATIVE_LANE_ID[(cls.sm, cls.fmt)]
            assert cls.name == f"cutlass_sm{cls.sm}_{cls.fmt}"
        # Every native lane the JIT builds has the class that binds a layer to it.
        assert {(cls.sm, cls.fmt) for cls in native} == set(jsm.NATIVE_LANE_ID)
        assert lanes._MMA_LANE == jsm.LANE_ID

    def test_a_native_lane_precedes_the_lane_it_serves_before(self):
        """``_LANES`` is a priority list: a 2.x lane listed first would shadow the native one."""
        order = {cls: i for i, cls in enumerate(lanes._LANES)}
        for cls in lanes._LANES:
            if cls.backend == "cutlass" and cls.kernel == "native":
                mma = CutlassSm80Int8Lane if cls.fmt == "int8" else CutlassSm89Fp8Lane
                assert order[cls] < order[mma], cls.name


def test_mma_sync_is_a_backend_value(monkeypatch):
    monkeypatch.setenv("OASR_SCALED_MM_BACKEND", "mma_sync")
    lanes._backend.cache_clear()
    try:
        assert lanes._backend() == "mma_sync"
        assert lanes.forced_backend() == "mma_sync"
    finally:
        monkeypatch.delenv("OASR_SCALED_MM_BACKEND")
        lanes._backend.cache_clear()


class TestGemmOperandContract:
    @pytest.mark.parametrize(
        "shape, needle", [((24, 32), "in_features=24"), ((64, 36), "out_features=36")]
    )
    def test_an_unaligned_gemm_says_why(self, shape, needle):
        assert needle in Linear(*shape).quant_unsupported()
        assert Linear(64, 96).quant_unsupported() is None

    def test_selection_skips_it_and_records_why(self):
        model = torch.nn.Module()
        model.ok = Linear(64, 96)
        model.odd = Linear(24, 32)
        spec = QuantizationSpec.for_model(model, INT8_W8A8)
        assert spec.resolve("ok") is not None and spec.resolve("odd") is None
        assert "in_features=24" in spec.producer["skipped"]["odd"]

    def test_naming_it_is_refused(self):
        model = torch.nn.Module()
        model.odd = Linear(24, 32)
        spec = QuantizationSpec((QuantGroup(INT8_W8A8, ("odd",)),))
        with pytest.raises(ValueError, match="in_features=24"):
            apply_quantization(model, spec, quantize=True)


class TestBackendSwitch:
    def _run(self, code: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "OASR_SCALED_MM_BACKEND": "cultass"}
        return subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
        )

    def test_a_bad_value_does_not_stop_a_model_import(self):
        result = self._run("import oasr.models.conformer; print('imported')")
        assert result.returncode == 0, result.stderr
        assert "imported" in result.stdout

    def test_a_bad_value_is_refused_at_the_first_lane_choice(self):
        result = self._run(
            "import torch\n"
            "from oasr.quantization.kernels.lanes import choose_lane\n"
            "from oasr.quantization.spec import INT8_W8A8\n"
            "choose_lane(INT8_W8A8, 96, 64, torch.float16, 120)\n"
        )
        assert result.returncode != 0
        assert "OASR_SCALED_MM_BACKEND='cultass'" in result.stderr
