#!/usr/bin/env python3
"""
Unit tests for JIT compilation infrastructure.
Verifies that JitSpec can compile and load modules correctly.
"""

import pytest


class TestJitInfrastructure:
    """Tests for JIT compilation system."""

    def test_jit_env_paths_exist(self):
        """Verify JIT environment paths are valid."""
        from oasr.jit.env import OASR_CSRC_DIR, OASR_INCLUDE_DIR

        assert OASR_CSRC_DIR.exists(), f"OASR_CSRC_DIR does not exist: {OASR_CSRC_DIR}"
        assert OASR_INCLUDE_DIR.exists(), f"OASR_INCLUDE_DIR does not exist: {OASR_INCLUDE_DIR}"

    def test_gen_activation_module(self):
        """Verify activation JIT spec can be created."""
        from oasr.jit.activation import gen_activation_module

        spec = gen_activation_module()
        assert spec.name == "activation"
        assert len(spec.sources) == 2  # activation.cu + binding

    def test_gen_norm_module(self):
        """Verify norm JIT spec can be created."""
        from oasr.jit.norm import gen_norm_module

        spec = gen_norm_module()
        assert spec.name == "norm"
        assert len(spec.sources) == 2

    def test_gen_pooling_module(self):
        """Verify pooling JIT spec can be created."""
        from oasr.jit.pooling import gen_pooling_module

        spec = gen_pooling_module()
        assert spec.name == "pooling"
        assert len(spec.sources) == 2

    def test_gen_slot_state_module(self):
        """Verify slot_state JIT spec can be created."""
        from oasr.jit.slot_state import gen_slot_state_module

        spec = gen_slot_state_module()
        assert spec.name == "slot_state"
        assert len(spec.sources) == 2

    def test_gen_conv_module(self):
        """Verify conv JIT spec can be created."""
        from oasr.jit.conv import gen_conv_module

        spec = gen_conv_module()
        assert spec.name == "conv"
        assert len(spec.sources) == 2

    def test_gen_conv2d_module(self):
        """Verify conv2d JIT spec can be created.

        Each CUTLASS tile config is rendered as a self-contained ``.cu`` (with
        its own ``TVM_FFI_DLL_EXPORT_TYPED_FUNC``), so the spec holds one source
        per unique compile config — count varies by target SM.
        """
        from oasr.jit.conv import gen_conv2d_module

        spec = gen_conv2d_module()
        assert spec.name == "conv2d"
        assert len(spec.sources) >= 1
        assert all(p.suffix == ".cu" for p in spec.sources)

    def test_gen_gemm_module(self):
        """Verify gemm JIT spec can be created.

        Like conv2d, each tile variant is a self-contained ``.cu``; the source
        count equals the number of unique compile configs for the target SM.
        """
        from oasr.jit.gemm import gen_gemm_module

        spec = gen_gemm_module()
        assert spec.name == "gemm"
        assert len(spec.sources) >= 1
        assert all(p.suffix == ".cu" for p in spec.sources)

    def test_gen_bmm_module(self):
        """Verify bmm JIT spec can be created."""
        from oasr.jit.gemm import gen_bmm_module

        spec = gen_bmm_module()
        assert spec.name == "bmm"
        assert len(spec.sources) >= 1
        assert all(p.suffix == ".cu" for p in spec.sources)

    def test_gen_group_gemm_module(self):
        """Verify group_gemm JIT spec can be created."""
        from oasr.jit.gemm import gen_group_gemm_module

        spec = gen_group_gemm_module()
        assert spec.name == "group_gemm"
        assert len(spec.sources) >= 1
        assert all(p.suffix == ".cu" for p in spec.sources)

    def test_gen_all_modules(self):
        """Verify AOT gen_all_modules returns all expected specs."""
        from oasr.aot import gen_all_modules
        from oasr.jit.scaled_mm import gen_scaled_mm_fp8_modules, module_name

        specs = gen_all_modules()
        names = [s.name for s in specs]
        expected = {
            "activation",
            "norm",
            "pooling",
            "slot_state",
            "recurrent",
            "conv",
            "conv2d",
            "cudnn_conv2d",
            "grouped_conv2d",
            "gemm",
            "bmm",
            "group_gemm",
            "gemm_log_softmax",
            "ctc_decoder",
            "softmax",
            "topk",
            "fft",
            "features",
            "transducer",
            "transducer_lstm",
            # What decoder_type="ctc_wfst" loads: without it a server whose JIT
            # is disabled could decode with every family but that one.
            "wfst_decoder",
            "quant",
            # The int8 scaled GEMM on this device's lane: ``scaled_mm`` (mma.sync),
            # or the native module on sm90 / sm100 (``scaled_mm_sm90``, ...).
            module_name("int8"),
            "kv_quant",
        }
        assert expected.issubset(set(names)), f"missing modules: {expected - set(names)}"
        # Not `len(specs) == len(expected)`: three families contribute one spec
        # per *cell* rather than one per family -- fused attention by
        # `(dtype, head_dim)`, the fused gated MLP by `(dtype, activation)` and
        # the fused recurrent step by `(dtype, kind)` -- and the count is a
        # function of which architecture this box is.
        # Pin the *extras* by what they are instead of by how many there are.
        per_cell = ("fmha_", "gated_mlp_", "recurrent_step_")
        # The fp8 scaled GEMM exists only where its lane does (sm89+) -- two
        # modules on sm120, whose TMA lane serves beside the mma.sync one -- and
        # the int8 convolution only where the int8 lane does (sm80+).
        per_arch = {spec.name for spec in gen_scaled_mm_fp8_modules()} | {"scaled_conv"}
        extras = [n for n in names if n not in expected]
        unknown = [n for n in extras if not n.startswith(per_cell) and n not in per_arch]
        assert not unknown, f"unexpected AOT modules: {unknown}"
        assert len(names) == len(set(names)), f"duplicate AOT specs: {names}"

    def test_the_fp8_scaled_gemm_is_registered_where_its_lane_serves_the_arch(self):
        from oasr.aot import gen_all_modules
        from oasr.jit.core import _get_target_sm
        from oasr.jit.scaled_mm import (
            gen_scaled_mm_fp8_modules,
            lane_available,
            module_name,
            served_lanes,
        )

        names = {s.name for s in gen_all_modules()}
        available = lane_available(_get_target_sm(), "fp8")
        assert (module_name("fp8") in names) == available
        # Every lane a call is served from, not only the default one: on sm120
        # the TMA lane hands most shapes to its mma.sync companion, and a server
        # whose JIT is disabled would fail on the first of them.
        served = [spec.name for spec in gen_scaled_mm_fp8_modules()]
        assert set(served) <= names
        assert len(served) == (len(served_lanes(fmt="fp8")) if available else 0)

    def test_the_int8_convolution_is_registered_where_its_lane_serves_the_arch(self):
        from oasr.aot import gen_all_modules
        from oasr.jit.core import _get_target_sm
        from oasr.jit.scaled_conv import lane_available

        names = {s.name for s in gen_all_modules()}
        assert ("scaled_conv" in names) == lane_available(_get_target_sm())

    def test_attention_cells_are_registered_where_the_lane_serves_the_arch(self):
        """An AOT set that skips attention means every engine JITs it at load.

        The cells are the shapes shipped models reach -- head_dim 64 for
        Conformer / Zipformer / Whisper, 128 for Paraformer's SANM and the
        Qwen2-Audio decoder -- so a missing one is a 30 s stall on the first
        request, not a failure, which is why nothing else would notice.
        """
        from oasr.aot import gen_all_modules
        from oasr.jit.core import _get_target_sm
        from oasr.jit.fmha import SUPPORTED_SM

        names = {s.name for s in gen_all_modules()}
        cells = {n for n in names if n.startswith("fmha_")}
        if _get_target_sm() in SUPPORTED_SM:
            assert cells, "the C++ attention lane serves this arch but registered no cells"
            assert any("d64" in n for n in cells)
            assert any("d128" in n for n in cells)
        else:
            assert not cells, "cells registered for an arch the lane does not serve"

    def test_gated_mlp_cells_are_registered_where_the_lane_serves_the_arch(self):
        """Same argument as attention: a missing cell is a stall, not a failure.

        SwiGLU in both served dtypes is what every gated feed-forward block in
        scope uses -- Qwen2-Audio's LM and the Nemotron encoder -- and each
        cell already carries all six tiles in both bias modes, so these two
        cover the shipped set.
        """
        from oasr.aot import gen_all_modules
        from oasr.jit.core import _get_target_sm
        from oasr.jit.gated_mlp import SUPPORTED_SM

        names = {s.name for s in gen_all_modules()}
        cells = {n for n in names if n.startswith("gated_mlp_")}
        if _get_target_sm() in SUPPORTED_SM:
            assert cells, "the C++ gated-MLP lane serves this arch but registered no cells"
            assert any("float16_silu" in n for n in cells)
            assert any("bfloat16_silu" in n for n in cells)
        else:
            assert not cells, "cells registered for an arch the lane does not serve"

    def test_recurrent_step_cells_are_registered_where_the_lane_serves_the_arch(self):
        """Same argument again: a missing cell is a stall, not a failure.

        An LSTM in both served dtypes is what every shipped recurrent layer in
        scope uses -- a transducer predictor, Nemotron's prediction network --
        and each cell already carries all eight tiles, so these two cover the
        shipped set.  A vanilla RNN compiles its own cell on first use.
        """
        from oasr.aot import gen_all_modules
        from oasr.jit.core import _get_target_sm
        from oasr.jit.recurrent_step import SUPPORTED_SM

        names = {s.name for s in gen_all_modules()}
        cells = {n for n in names if n.startswith("recurrent_step_")}
        if _get_target_sm() in SUPPORTED_SM:
            assert cells, "the C++ recurrent-step lane serves this arch but registered no cells"
            assert any("float16_lstm" in n for n in cells)
            assert any("bfloat16_lstm" in n for n in cells)
        else:
            assert not cells, "cells registered for an arch the lane does not serve"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestTheSourceRoot:
    """Where the JIT reads ``csrc/``, ``include/`` and CUTLASS at run time.

    An installed ``oasr/`` has ``site-packages`` for a parent, so a wheel that
    looked only beside the package -- as every build did -- failed its first
    kernel with ninja's "missing and no known rule to make it".  The build now
    copies the sources into ``oasr/_data/`` (``setup.py``'s ``BuildPy``).
    """

    @staticmethod
    def _sources(root):
        (root / "csrc").mkdir(parents=True)
        (root / "csrc" / "tvm_ffi_utils.h").write_text("// probe\n")
        (root / "include" / "oasr").mkdir(parents=True)

    def test_a_checkout_is_its_own_source_root(self, tmp_path):
        from oasr.jit.env import resolve_source_root

        package = tmp_path / "oasr"
        package.mkdir()
        self._sources(tmp_path)
        assert resolve_source_root(package) == (tmp_path, "checkout")

    def test_an_installed_package_reads_its_bundled_copy(self, tmp_path):
        from oasr.jit.env import BUNDLED_DIRNAME, resolve_source_root

        package = tmp_path / "site-packages" / "oasr"
        package.mkdir(parents=True)
        self._sources(package / BUNDLED_DIRNAME)
        assert resolve_source_root(package) == (package / BUNDLED_DIRNAME, "bundled")

    def test_a_checkout_wins_over_a_bundled_copy_beside_it(self, tmp_path):
        """The checkout is the live tree; a bundle inside it could only be stale."""
        from oasr.jit.env import BUNDLED_DIRNAME, resolve_source_root

        package = tmp_path / "oasr"
        self._sources(tmp_path)
        self._sources(package / BUNDLED_DIRNAME)
        assert resolve_source_root(package) == (tmp_path, "checkout")

    def test_a_directory_that_merely_has_an_include_is_not_a_checkout(self, tmp_path):
        """``site-packages/include`` exists in some environments."""
        from oasr.jit.env import BUNDLED_DIRNAME, resolve_source_root

        site = tmp_path / "site-packages"
        (site / "include").mkdir(parents=True)
        (site / "csrc").mkdir()
        package = site / "oasr"
        self._sources(package / BUNDLED_DIRNAME)
        assert resolve_source_root(package)[1] == "bundled"

    def test_no_sources_at_all_is_named_before_a_build_starts(self, tmp_path, monkeypatch):
        import oasr.jit.core as core
        from oasr.jit import env
        from oasr.jit.env import resolve_source_root

        package = tmp_path / "site-packages" / "oasr"
        package.mkdir(parents=True)
        assert resolve_source_root(package)[1] == "missing"

        monkeypatch.setattr(env, "OASR_SOURCE_KIND", "missing")
        src = tmp_path / "k.cu"
        src.write_text("// empty\n")
        spec = core.JitSpec(name="probe", sources=[src])
        with pytest.raises(RuntimeError, match="'probe' cannot be compiled: .*not installed"):
            spec._compile(str(tmp_path / "build" / "probe.so"))

    def test_this_checkout_compiles_from_itself(self):
        from oasr.jit import env

        assert env.OASR_SOURCE_KIND == "checkout"
        env.require_sources("anything")

    def test_the_ninja_wheel_is_found_without_path(self, monkeypatch):
        """`ninja` is a declared dependency, but its binary is on PATH only while
        its environment is activated -- not for `/venv/bin/python -m ...`."""
        pytest.importorskip("ninja")
        from pathlib import Path

        import oasr.jit.cpp_ext as cpp_ext

        monkeypatch.setattr(cpp_ext.shutil, "which", lambda name: None)
        cpp_ext.ninja_executable.cache_clear()
        try:
            found = Path(cpp_ext.ninja_executable())
        finally:
            cpp_ext.ninja_executable.cache_clear()
        assert found.name == "ninja" and found.is_file()


# ---------------------------------------------------------------------------
# The CuTeDSL stream helper, shared by every compiled CuTeDSL callable
# ---------------------------------------------------------------------------


class TestTheTargetArchIsNeverGuessedAtCompileTime:
    """``_get_cuda_arch`` used to answer ``(8, 0)`` when nothing could be detected.

    That is a real architecture, so a box where CUDA was invisible — torch
    without a runtime, ``nvidia-smi`` absent — compiled
    ``-gencode arch=compute_80,code=sm_80`` and produced a library that would not
    run on whatever card eventually appeared. Nothing reported it, and the guess
    was indistinguishable from an A100.

    The guess still exists, because it has to: the JIT config generators resolve
    a target SM at *import* time (``jit.gemm``'s ``GEMM_DEFAULT``, ``jit.conv``'s
    ``CONV2D_DEFAULT``) and the CPU test job imports the package. What changed is
    that producing a ``.so`` refuses it.
    """

    def test_detection_returns_none_rather_than_a_plausible_arch(self, monkeypatch):
        """The heart of it.  ``(8, 0)`` as a failure value is indistinguishable
        from an A100, so every caller downstream believed it."""
        import torch

        from oasr import compilation_context
        from oasr.jit import core

        def _no_smi(*args, **kwargs):
            raise OSError("nvidia-smi not found")

        monkeypatch.setattr(core, "_arch_from_env", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(compilation_context.subprocess, "check_output", _no_smi)
        # The driver's answer is kept for the process; ask again, here and after.
        compilation_context.forget_host_gpus()
        try:
            assert core._detect_cuda_arch() is None
        finally:
            compilation_context.forget_host_gpus()

    def test_import_time_resolution_still_answers_without_a_device(self, monkeypatch):
        """The property that keeps ``import oasr`` working on a CPU box."""
        from oasr.jit import core

        monkeypatch.setattr(core, "_detect_cuda_arch", lambda: None)
        assert core._get_cuda_arch() == core._ASSUMED_ARCH

    def test_compiling_refuses_an_undetected_arch(self, monkeypatch):
        from oasr.jit import core

        monkeypatch.setattr(core, "_detect_cuda_arch", lambda: None)
        with pytest.raises(RuntimeError, match="no CUDA device was detected"):
            core.require_known_cuda_arch("module 'probe'")

    def test_the_refusal_names_the_way_out(self, monkeypatch):
        """A build box with no GPU is a legitimate case, so the error has to say
        how to proceed rather than only that it will not."""
        from oasr.jit import core

        monkeypatch.setattr(core, "_detect_cuda_arch", lambda: None)
        with pytest.raises(RuntimeError) as excinfo:
            core.require_known_cuda_arch("module 'probe'")
        assert "OASR_CUDA_ARCH_LIST" in str(excinfo.value)

    def test_a_real_build_reaches_the_guard(self, monkeypatch, tmp_path):
        """Not just that the function refuses — that ``_compile`` calls it."""
        from oasr.jit import core

        monkeypatch.setattr(core, "_detect_cuda_arch", lambda: None)
        spec = core.JitSpec(name="probe", sources=[], extra_cuda_cflags=[])
        with pytest.raises(RuntimeError, match="no CUDA device was detected"):
            spec._compile(str(tmp_path / "probe.so"))

    @pytest.mark.cuda
    def test_the_detected_arch_is_accepted_here(self):
        """On a box with a GPU, nothing above may fire in the ordinary case.

        The only test in this class that needs one: the rest drive the
        no-device path through ``monkeypatch``, which is the point — the
        behaviour they cover is what happens on a machine like the CPU CI job,
        so gating them on CUDA would test it nowhere.
        """
        from oasr.jit import core

        assert core._detect_cuda_arch() is not None
        core.require_known_cuda_arch("module 'probe'")


class TestTheArchOverride:
    """``OASR_CUDA_ARCH_LIST`` is documented as the manual override for JIT arch
    detection and, for the JIT gencode, did nothing at all: ``_default_cuda_cflags``
    always emits its own ``-gencode``, so ``cpp_ext`` drops the context's arch flags.

    It is now the escape hatch the compile-time refusal needs — under one rule.
    """

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("9.0", (9, 0)),
            ("9.0a", (9, 0)),
            ("10.0f", (10, 0)),
            ("8.6", (8, 6)),
            ("  8.0  ", (8, 0)),
            ("9", (9, 0)),
        ],
    )
    def test_a_single_entry_is_an_unambiguous_target(self, monkeypatch, value, expected):
        from oasr.jit import core

        monkeypatch.setenv("OASR_CUDA_ARCH_LIST", value)
        assert core._arch_from_env() == expected

    @pytest.mark.parametrize("value", ["8.0 9.0a", "8.0,9.0", "8.0 9.0 10.0a"])
    def test_several_entries_are_left_to_the_aot_path(self, monkeypatch, value):
        """Two or more cannot mean "the JIT target" — the JIT builds one module
        for one architecture. Picking the first would silently compile for the
        wrong card on a machine that has the right one."""
        from oasr.jit import core

        monkeypatch.setenv("OASR_CUDA_ARCH_LIST", value)
        assert core._arch_from_env() is None

    @pytest.mark.parametrize("value", ["", "   ", "sm_90", "hopper"])
    def test_junk_is_ignored_rather_than_crashing_the_import(self, monkeypatch, value):
        from oasr.jit import core

        monkeypatch.setenv("OASR_CUDA_ARCH_LIST", value)
        assert core._arch_from_env() is None

    def test_the_override_unblocks_a_box_with_no_device(self, monkeypatch):
        """The case the refusal exists for: a build machine with no GPU."""
        from oasr.jit import core

        monkeypatch.setattr(core, "_arch_from_env", lambda: (9, 0))
        monkeypatch.setenv("OASR_CUDA_ARCH_LIST", "9.0")
        core.require_known_cuda_arch("module 'probe'")


class TestCuteRuntimeStream:
    """The shared stream helper (``oasr.jit.cute_runtime``).

    Every compiled CuTeDSL callable needs a ``CUstream``, and the obvious
    spelling — ``CUstream(torch.cuda.current_stream().cuda_stream)`` — cost 4.1 us
    per call, which was two thirds of the recurrent step's launch and 15% of an
    FMHA call.  Correctness is the point here: the handle must identify the
    *current* stream, including a side stream, or a kernel lands on the wrong one.
    """

    def test_returns_the_current_stream(self, device):
        import torch as _t

        from oasr.jit.cute_runtime import current_stream

        default = current_stream()
        raw = _t._C._cuda_getCurrentRawStream(_t.cuda.current_device())
        assert int(default) == int(raw)

    def test_tracks_a_stream_switch(self, device):
        import torch as _t

        from oasr.jit.cute_runtime import current_stream

        outer = int(current_stream())
        side = _t.cuda.Stream()
        with _t.cuda.stream(side):
            inner = int(current_stream())
        assert inner == side.cuda_stream
        assert inner != outer, "a side stream must not be served the default handle"
        assert int(current_stream()) == outer

    def test_handles_are_cached_per_stream(self, device):
        from oasr.jit.cute_runtime import current_stream

        assert current_stream() is current_stream()

    def test_the_fmha_path_uses_it(self):
        """The FMHA hot path must go through the same helper, not rebuild it."""
        import inspect

        from oasr.functionals import attention

        src = inspect.getsource(attention)
        # The assignment, not the prose: the module documents the old spelling.
        assert "stream = _CUstream(" not in src, "the 4.1 us spelling is back on the FMHA path"
        assert src.count("stream = _current_stream()") >= 2


# ---------------------------------------------------------------------------
# The CUTLASS 2.x tile space, and the constraint that keeps it buildable
# ---------------------------------------------------------------------------


class TestTileSpaceIsBuildable:
    """A tile that CUTLASS cannot express must never enter a config space.

    This is the layer where ``block_n=16`` got in.  It passed every gate that
    existed: the tile divides its warp shape, its operands fit in shared memory,
    the variant compiled, the launcher ran, and the tuner timed it and liked it
    well enough to write a production rule.  What none of those could see is that
    CUTLASS's tensor-op epilogue folds 32 lanes into a ``kAccessRows x
    kAccessWidth`` grid computed from the *tile*, asserts nothing about the
    product, and at ``block_n=16`` gets 16 — so half the lanes write rows outside
    their own slot and the kernel returns wrong numbers at full speed.

    These run without a GPU on purpose: the config space is pure Python, so the
    CPU job can hold the line for every arch, not just the one in the box.
    """

    def _all_declared_tiles(self):
        from oasr.jit.gemm import (
            _SPLITK_PARALLEL_TILES,
            _STREAMK_TILES,
            GemmExtraTileConfigs,
            TileShapeConfigs,
        )

        return TileShapeConfigs + GemmExtraTileConfigs + _STREAMK_TILES + _SPLITK_PARALLEL_TILES

    def test_the_lane_grid_covers_a_warp_for_every_built_tile(self):
        """Every tile that survives the filter maps all 32 lanes of its warps."""
        from oasr.jit.gemm import _epilogue_covers_warp, _epilogue_output_map

        for tile in self._all_declared_tiles():
            if not _epilogue_covers_warp(tile):
                continue  # refused by _tile_is_buildable; covered below
            width, rows, iters_col, iters_row = _epilogue_output_map(tile)
            assert width * rows == 32, f"{tile}: lane grid {rows}x{width}"
            assert iters_col >= 1 and iters_row >= 1, f"{tile}: {iters_row}x{iters_col} iterations"

    def test_block_n_16_is_refused(self):
        """The tile shape that shipped wrong results, stated as a unit.

        Written against a constructed tile rather than against the list, so it
        keeps its meaning if the list ever drops the entry.
        """
        from oasr.jit.gemm import TileShape, _epilogue_covers_warp, _epilogue_output_map

        tile = TileShape(block_m=128, block_n=16, block_k=64, warp_m=32, warp_n=16, warp_k=64)
        width, rows, _, _ = _epilogue_output_map(tile)
        assert (width, rows) == (2, 8), "the lane grid derivation drifted from CUTLASS"
        assert not _epilogue_covers_warp(tile), "block_n=16 is not addressable at 8 elems/access"

    def test_a_zero_iteration_tile_is_refused(self):
        """The other way the epilogue under-covers: no access at all.

        ``RowArrangement``'s 1-D branch (taken once ``block_n / warp_n`` reaches
        8 warps) computes ``kIterationsColumn = block_n / 8 / 32``, which is 0
        below ``block_n = 256``.  It has no ``static_assert`` either, so the
        constraint has to name this case as well as the narrow-grid one.
        """
        from oasr.jit.gemm import TileShape, _epilogue_covers_warp, _epilogue_output_map

        tile = TileShape(block_m=16, block_n=128, block_k=64, warp_m=16, warp_n=16, warp_k=64)
        assert _epilogue_output_map(tile)[2] == 0
        assert not _epilogue_covers_warp(tile)

    def test_no_built_config_has_an_unbuildable_tile(self):
        """Across every family that renders from the shared tile list.

        GEMM, BMM and grouped GEMM render from ``get_unique_compile_configs``
        and Conv2D from ``get_unique_conv2d_compile_configs``, so one bad tile
        used to produce four wrong kernels.
        """
        from oasr.jit.conv import get_unique_conv2d_compile_configs
        from oasr.jit.gemm import TileShape, _epilogue_covers_warp, get_unique_compile_configs

        for sm in (75, 80, 86, 89, 90, 100, 120):
            spaces = {
                "gemm": get_unique_compile_configs(sm),
                "conv2d": get_unique_conv2d_compile_configs(sm),
            }
            for family, configs in spaces.items():
                for name, cfg in configs.items():
                    if not hasattr(cfg, "block_n"):
                        continue  # SM90+ config: a different epilogue entirely
                    tile = TileShape(
                        block_m=cfg.block_m,
                        block_n=cfg.block_n,
                        block_k=cfg.block_k,
                        warp_m=cfg.warp_m,
                        warp_n=cfg.warp_n,
                        warp_k=cfg.warp_k,
                    )
                    assert _epilogue_covers_warp(tile), f"sm{sm} {family}: {name}"

    def test_the_refusal_is_recorded_with_a_reason(self):
        """A dropped tile is not silent — it is the reason a tile that looks
        tuneable never shows up in the autotuner's candidate list."""
        from oasr.jit.gemm import get_all_autotune_configs, rejected_tiles

        get_all_autotune_configs(120)
        rejected = rejected_tiles()
        assert "b128x16x64_w32x16x64" in rejected
        reason = rejected["b128x16x64_w32x16x64"]
        assert "block_n=16" in reason and "wrong results" in reason

    def test_every_heuristic_rule_names_a_built_config(self):
        """The rule table is a hand-carried constant; the config space is derived.

        Dropping a tile from the space silently orphans any rule that named it,
        and an orphaned rule is not an error at runtime — ``_plan`` catches the
        ``AttributeError`` and falls back to ``GEMM_DEFAULT``, which at the one
        affected shape is 3.5x slower than the right tile.  So the join between
        the two is checked here rather than discovered in a benchmark.
        """
        from oasr.jit.gemm import (
            _GEMM_HEURISTIC_RULES_SM120,
            GEMM_DEFAULT,
            get_unique_compile_configs,
        )

        built = get_unique_compile_configs(120)
        orphans = [
            (op, N, K, m_max, choice.name)
            for (op, N, K), rules in _GEMM_HEURISTIC_RULES_SM120.items()
            for m_max, choice in rules
            if not isinstance(choice, str)
            and choice is not GEMM_DEFAULT
            and (choice.kSmVersion != 120 or choice.compile_name not in built)
        ]
        assert not orphans, f"rules naming a config SM120 never compiles: {orphans}"


# ---------------------------------------------------------------------------
# The CUTLASS 2.x architecture tag, and the trait coverage that bounds it
# ---------------------------------------------------------------------------


#: The architectures served by the CUTLASS 2.x lane alone.  SM90 and SM100 build
#: their GEMMs from the 3.x collective builders *and* this lane
#: (``oasr.jit.gemm._MIXED_LANE_SMS``); the K-decompositions live on its half.
_SM_2X = (75, 80, 86, 89, 120)
_SM_MIXED = (90, 100)


class TestKDecompositionsAreArchUniform:
    """Stream-K and parallel split-K exist on every CUTLASS 2.x architecture.

    Both were built inside ``_get_sm120_configs`` and nowhere else, so on an
    A100, a T4, an L40S or an RTX 30-series card they were not in the config
    space at all.  Three things followed, none of them visible from a passing
    test run: ``oasr.autotune()`` had no Stream-K arm to find on a shape that
    starves the data-parallel grid; ``OASR_GEMM_STREAMK`` and
    ``OASR_GEMM_SPLITK_PARALLEL`` were inert despite ``AGENTS.md`` documenting
    them as global build knobs; and ``gemm_activation`` had no *valid* split-K
    anywhere but SM120, because serial split-K applies its epilogue per
    K-partition and the registration refuses it for a fused activation.

    Pure Python, so the CPU job holds this for every architecture rather than
    for whichever card the runner happens to have.
    """

    def _space(self, sm):
        from oasr.jit.gemm import get_unique_compile_configs

        return get_unique_compile_configs(sm)

    @pytest.mark.parametrize("sm", _SM_2X)
    def test_every_2x_arch_gets_both_decompositions(self, sm):
        configs = self._space(sm)
        sk = [c for c in configs.values() if getattr(c, "stream_k", False)]
        pk = [c for c in configs.values() if getattr(c, "parallel_split_k", False)]
        assert sk, f"sm_{sm} has no Stream-K variant in its compile set"
        assert pk, f"sm_{sm} has no parallel split-K variant in its compile set"

    @pytest.mark.parametrize("sm", _SM_MIXED)
    def test_the_mixed_arches_decompose_on_their_mma_half(self, sm):
        """Deep-K small-M shapes ran 2-3.2x behind cuBLAS on H100 with no K split
        anywhere in the 3.x space; the mma.sync half carries the 2.x Stream-K and
        parallel split-K.  The 3.x lane has none: CUTLASS's Stream-K scheduler was
        built and measured there (2026-10-01, 76 points per arch) and won nowhere --
        its deterministic split-K ran 1.3x behind the unsplit kernel."""
        from oasr.jit.gemm import CutlassGemmConfig, get_all_autotune_configs

        space = get_all_autotune_configs(sm).values()
        dec = [
            c
            for c in space
            if getattr(c, "stream_k", False) or getattr(c, "parallel_split_k", False)
        ]
        assert any(c.stream_k for c in dec) and any(c.parallel_split_k for c in dec)
        assert all(isinstance(c, CutlassGemmConfig) for c in dec)

    def test_turing_builds_them_at_two_pipeline_stages_only(self):
        """Measured, not assumed: sm_75 at three or four stages fails with
        ``incomplete type "cutlass::gemm::kernel::DefaultGemmUniversal<...>"``,
        the same 2-stage-only tensor-op specialisation that makes
        ``RecurrentArch<75>`` set ``kStages = 2``.  80/86/89/120 build at 2, 3
        and 4.  A uniform stage list would put unbuildable TUs into Turing's
        space, and one of those fails the whole module."""
        for cfg in self._space(75).values():
            if getattr(cfg, "stream_k", False) or getattr(cfg, "parallel_split_k", False):
                assert cfg.kStages == 2, (
                    f"sm_75 {cfg.compile_name} is a {cfg.kStages}-stage decomposition; "
                    f"Turing's kernel::DefaultGemm has no such specialisation"
                )

    def test_the_stage_tables_cover_exactly_the_mma_families(self):
        """A family missing from either table raises ``KeyError`` when its config
        space is generated — deliberately, because silently receiving no
        decompositions is how this became SM120-only.  An extra key is dead data
        that nothing will ever read."""
        from oasr.jit.gemm import _SM_SPLITK_PARALLEL_STAGES, _SM_STREAMK_STAGES

        assert set(_SM_STREAMK_STAGES) == set(_SM_2X) | set(_SM_MIXED)
        assert set(_SM_SPLITK_PARALLEL_STAGES) == set(_SM_2X) | set(_SM_MIXED)

    @pytest.mark.parametrize("sm", _SM_2X + _SM_MIXED)
    def test_gemm_activation_has_a_valid_split_k(self, sm):
        """The consequence with teeth.

        ``oasr/tune/backends/gemm.py`` skips a ``split_k > 1`` config for
        ``gemm_activation`` unless it is the *parallel* decomposition, since
        serial split-K would apply the activation to each K-partition's partial
        sum.  With parallel split-K absent, the count of fused-activation
        split-K candidates was exactly zero on four of the five 2.x arches.
        """
        from oasr.jit.gemm import get_all_autotune_configs

        valid = [
            c
            for c in get_all_autotune_configs(sm).values()
            if getattr(c, "split_k", 1) > 1 and getattr(c, "parallel_split_k", False)
        ]
        assert valid, (
            f"sm_{sm} has no split-K candidate a fused-activation GEMM can use; "
            f"serial split-K is refused for gemm_activation by construction"
        )

    @pytest.mark.parametrize("sm", _SM_2X + _SM_MIXED)
    def test_the_build_knobs_are_global(self, sm, monkeypatch):
        """``OASR_GEMM_STREAMK=0`` / ``OASR_GEMM_SPLITK_PARALLEL=0`` must take
        effect on every architecture, which is what ``AGENTS.md`` promises.  They
        were read inside the SM120 branch, so on any other card they changed
        nothing at all."""
        from oasr.jit import gemm as jit_gemm

        monkeypatch.setattr(jit_gemm, "_STREAMK_ENABLED", False)
        monkeypatch.setattr(jit_gemm, "_SPLITK_PARALLEL_ENABLED", False)
        configs = jit_gemm.get_unique_compile_configs(sm)
        assert not [c for c in configs.values() if getattr(c, "stream_k", False)]
        assert not [c for c in configs.values() if getattr(c, "parallel_split_k", False)]

    def test_a_larger_smem_budget_never_yields_fewer_tiles(self):
        """sm_80's 164 KB must admit at least what sm_86's 100 KB does.

        A relationship rather than a magic count: it catches a transposed or
        mistyped entry in the stage tables, which a fixed number would only
        catch by accident.
        """
        from oasr.jit.gemm import _SM_MAX_SMEM_BYTES

        assert _SM_MAX_SMEM_BYTES[80] > _SM_MAX_SMEM_BYTES[86]
        sk80 = [c for c in self._space(80).values() if getattr(c, "stream_k", False)]
        sk86 = [c for c in self._space(86).values() if getattr(c, "stream_k", False)]
        assert len(sk80) >= len(sk86)


class TestTuringIsTwoStageOnly:
    """Nothing in the GEMM family may ask ``arch::Sm75`` for three pipeline stages.

    CUTLASS specialises ``kernel::DefaultGemm`` for ``Sm75`` + ``OpClassTensorOp``
    at **two** stages and no other count, so a three-stage Turing variant does not
    run slower, it fails to compile -- and one unbuildable TU fails the whole
    module.  Four places asked anyway, from two unrelated directions:

    * ``_get_sm75_configs`` emitted ``[2, 3]``, which took `gemm`, `bmm`,
      `group_gemm` and `gemm_log_softmax` down together;
    * the BMM **general lane**'s ``kGeneralStages`` was a flat 3 -- a genuine
      Ampere measurement (the deep-K win *is* the ``cp.async`` overlap, and sm_75
      has no ``cp.async``) applied to a card where it is not a choice;
    * and three ``if constexpr (SM_VERSION == 75)`` dispatch tiles hardcoded a 3.

    The rest of the tree already knew — ``default_config_for_sm`` returns
    ``kStages=2`` for sm_75 and says so in a comment, ``RecurrentArch<75>`` sets
    two, and A6's K-decomposition table builds Turing at two.  These are the
    tests that would have noticed the disagreement.

    Pure Python and source-level, so the CPU job holds the line for a card nobody
    has; the C++ side is gated by compiling every emitted TU
    (``.artifacts/arch_portability_audit.md`` § A10).
    """

    def test_the_config_space_emits_only_two_stage_variants(self):
        from oasr.jit.gemm import get_unique_compile_configs

        offenders = {
            name: cfg.kStages
            for name, cfg in get_unique_compile_configs(75).items()
            if cfg.kStages != 2
        }
        assert not offenders, (
            f"sm_75 emits {len(offenders)} variant(s) CUTLASS cannot build: {offenders}. "
            f"kernel::DefaultGemm's Sm75 tensor-op specialisation is two-stage only."
        )

    def test_the_space_is_not_empty(self):
        """The other way to satisfy the test above: emit nothing at all."""
        from oasr.jit.gemm import get_unique_compile_configs

        configs = get_unique_compile_configs(75)
        assert len(configs) >= 12, f"sm_75 emits only {len(configs)} variants"

    def test_the_default_survives_the_narrowing(self):
        """Dropping the 3-stage half must not drop what the un-tuned path asks for."""
        from oasr.jit.gemm import default_config_for_sm, get_unique_compile_configs

        default = default_config_for_sm(75)
        assert default.kStages == 2
        assert default.compile_name in get_unique_compile_configs(75)

    @pytest.mark.parametrize(
        "header",
        [
            "include/oasr/gemm/gemm.cuh",
            "include/oasr/gemm/group_gemm.cuh",
            "include/oasr/gemm/gemm_log_softmax.cuh",
        ],
    )
    def test_no_gemm_dispatch_tile_asks_turing_for_three_stages(self, header):
        """``CutlassGemmConfig<..., Stages, 75>`` with Stages != 2 is a build break.

        The three headers that pick a configuration per architecture.  A pinned
        build instantiates one architecture's branch, so on any one machine the
        others are text nothing compiles.  They no longer spell a tile: each
        names ``DefaultGemmConfig<75>``, whose one definition is the shared
        table (``include/oasr/gemm/default_configs.inc``,
        ``tests/kernels/test_default_configs.py``), so this reads the table --
        and that the header still goes through it.  The portable build
        (``oasr.jit.portable``, ``tests/kernels/test_aot.py``) compiles every
        branch at once; this stays as the check that needs no compiler.
        """
        from helpers import REPO_ROOT

        from oasr.jit.default_configs import gemm_default

        src = (REPO_ROOT / header).read_text()
        assert "DefaultGemmConfig<75>::type" in src, f"{header} no longer reads the shared table"
        assert "CutlassGemmConfig<" not in src, f"{header} spells a tile of its own again"
        assert gemm_default(75).fields["stages"] == 2

    def test_the_bmm_general_lane_drops_to_two_on_turing(self):
        """``kGeneralStages`` is a measured 3 on Ampere and later, and must be
        conditional rather than constant — the measurement's own reasoning
        (``cp.async`` multistage overlap) does not exist on sm_75."""
        from helpers import REPO_ROOT

        src = (REPO_ROOT / "include/oasr/gemm/bmm.cuh").read_text()
        block = src[src.index("constexpr int kGeneralStages") - 200 :]
        block = block[: block.index("#endif") + 6]
        assert "OASR_TARGET_SM < 80" in block, block
        assert "kGeneralStages = 2" in block and "kGeneralStages = 3" in block, block

    def test_conv_keeps_its_three_stage_turing_tile(self):
        """The one 3-stage sm_75 config that is *correct*, and must not be "fixed".

        CUTLASS's conv is not its GEMM: ``DefaultConv2dFprop`` does have an Sm75
        multistage specialisation, and the conv2d module builds its three-stage
        sm_75 TUs. A reader arriving with the audit note in hand would drop them
        to match the GEMM family; this says why not.

        The dispatching header used to spell that tile itself.  It now takes
        Conv2D's default from the shared table like every other launcher
        (``tests/kernels/test_default_configs.py`` checks the line is a variant
        the generator emits -- the old Python default for Turing was not), so
        what this holds is the generator: three stages stay available there.
        """
        from helpers import REPO_ROOT

        from oasr.jit.conv import get_all_conv2d_autotune_configs

        emitted = {str(getattr(c, "compile_name", c)) for c in get_all_conv2d_autotune_configs(75)}
        assert "sm75_b16x128x64_w16x32x64_s3" in emitted
        src = (REPO_ROOT / "include/oasr/conv/conv2d.cuh").read_text()
        assert "DefaultConv2dConfig<75>::type" in src and "CutlassConv2dConfig<" not in src


class TestCutlass2xArchTagIsInstantiable:
    """A JIT target must name a CUTLASS tag that CUTLASS can build for half.

    ``device::Gemm`` / ``device::GemmUniversal`` default their ``Operator_``
    parameter from ``device::DefaultGemmConfiguration<OpClassTensorOp, ArchTag,
    ElementA, ElementB, ElementC, ElementAccumulator>``, and CUTLASS specialises
    that trait for *generic* element types at three tags only: Sm70, Sm75, Sm80.
    ``Sm86`` has none; ``Sm89``'s are FP8-only.  Naming either for fp16/bf16
    selects the undefined primary template, so every rendered TU in the gemm,
    bmm, group_gemm and gemm_log_softmax modules fails with 67 "incomplete type"
    errors — i.e. **no OASR GEMM builds at all** on A10 / A40 / L4 / L40S /
    RTX 4090.  Conv2D and the recurrent family were unaffected and green, which
    is why nothing else caught it.

    Nothing here restates the allowed set: it is parsed back out of the vendored
    CUTLASS headers, so a submodule bump that adds (or drops) a tag moves this
    test with it rather than leaving a stale constant behind.

    CPU-only and arch-independent, like the tile-space tests above — the whole
    point is to hold the line for targets that are not in the box.
    """

    #: The 2.x lane.  SM90/SM100 use the 3.x CollectiveBuilder, whose arch tags
    #: are a different constraint entirely, so they are out of scope here.
    CUTLASS_2X_TARGETS = (75, 80, 86, 89, 120)

    @staticmethod
    def _generic_tensorop_tags():
        """Arch tags with a generic-element ``DefaultGemmConfiguration``.

        "Generic" is the point: a specialisation written against concrete types
        (``float_e4m3_t``, ``int8_t``, ``double``) does not answer for half, and
        ``Sm89`` has four of those and nothing else — which is exactly how it
        looked buildable.
        """
        import re
        from pathlib import Path

        import assets

        # Gated, not asserted.  The submodule is a build prerequisite, not a
        # checkout one -- ``test-cpu.yml`` deliberately initialises no
        # submodules because it compiles nothing -- so a hard assert turned the
        # one job this test was written for red.  Going through the registry
        # makes the skip *counted*: it shows up in the end-of-run ``external
        # assets:`` table, and ``--strict-assets`` (which both GPU workflows
        # pass, and where the submodule is really present) still fails on it.
        header = Path(assets.require("CUTLASS_DIR")) / (
            "include/cutlass/gemm/device/default_gemm_configuration.h"
        )
        pattern = re.compile(
            r"struct\s+DefaultGemmConfiguration<\s*"
            r"arch::OpClassTensorOp\s*,\s*arch::(Sm\d+)\s*,\s*"
            r"ElementA\s*,\s*ElementB\s*,",
            re.MULTILINE,
        )
        tags = set(pattern.findall(header.read_text()))
        assert tags, "the DefaultGemmConfiguration parse found nothing; CUTLASS moved"
        return tags

    @staticmethod
    def _declared_arch_tags():
        """``sm -> "SmNN"`` as ``CutlassArch`` declares it, parsed from the header.

        Read from the source rather than instantiated, because the mapping is a
        C++ type alias with no Python surface — and because a *missing*
        specialisation has to be visible as a missing key, not as an exception.
        """
        import re

        from helpers import REPO_ROOT

        header = REPO_ROOT / "include" / "oasr" / "gemm" / "cutlass_gemm_configs.h"
        pattern = re.compile(
            r"struct\s+CutlassArch<(\d+)>\s*\{\s*using\s+Type\s*=\s*cutlass::arch::(Sm\d+)\s*;",
            re.MULTILINE,
        )
        return {int(sm): tag for sm, tag in pattern.findall(header.read_text())}

    def test_cutlass_specialises_the_trait_for_sm80_and_not_for_sm86_or_sm89(self):
        """The fact the mapping rests on, asserted against CUTLASS itself.

        If a CUTLASS bump ever adds half support for Sm86/Sm89, this fails and
        the collapse below becomes a choice rather than a requirement.
        """
        tags = self._generic_tensorop_tags()
        assert "Sm80" in tags, "Sm80 lost its generic tensor-op configuration"
        assert "Sm86" not in tags
        assert "Sm89" not in tags

    def test_every_2x_target_names_a_buildable_tag(self):
        """The join: declared tag ∈ what CUTLASS can actually instantiate."""
        buildable = self._generic_tensorop_tags()
        declared = self._declared_arch_tags()
        for sm in self.CUTLASS_2X_TARGETS:
            assert sm in declared, f"sm{sm} is a JIT target with no CutlassArch specialisation"
            assert declared[sm] in buildable, (
                f"CutlassArch<{sm}>::Type is cutlass::arch::{declared[sm]}, which has no "
                f"generic DefaultGemmConfiguration — every gemm/bmm/group_gemm TU for sm{sm} "
                f"fails to compile. Buildable tags: {sorted(buildable)}"
            )

    def test_ampere_and_later_collapse_onto_sm80(self):
        """Stated as a unit so the intent survives the join above.

        Keeps its meaning if CUTLASS ever grows a *non-half* Sm86 tag: the
        collapse is deliberate, not merely whatever happens to pass.
        """
        declared = self._declared_arch_tags()
        for sm in (80, 86, 89, 120):
            assert (
                declared[sm] == "Sm80"
            ), f"CutlassArch<{sm}> should map to Sm80, got {declared[sm]}"
        assert declared[75] == "Sm75", "Turing has its own m16n8k8 composition"

    def test_the_collapse_does_not_merge_the_tile_spaces(self):
        """Each target keeps its own smem budget, config space and cache key.

        The tag is the only thing that collapses.  If ``compile_name`` ever
        dropped the ``smNN`` prefix, two architectures would share one autotune
        cache entry and one JIT hash directory.
        """
        from oasr.jit.gemm import _SM_MAX_SMEM_BYTES, get_unique_compile_configs

        assert _SM_MAX_SMEM_BYTES[80] != _SM_MAX_SMEM_BYTES[86], "sm_86 took A100's smem budget"
        for sm in (80, 86, 89, 120):
            names = get_unique_compile_configs(sm)
            assert names, f"sm{sm} produced an empty config space"
            assert all(
                n.startswith(f"sm{sm}_") for n in names
            ), f"sm{sm} config names are not arch-keyed"
        assert set(get_unique_compile_configs(86)) != set(get_unique_compile_configs(80))


# ---------------------------------------------------------------------------
# The CUTLASS 3.x Conv2D config space
# ---------------------------------------------------------------------------


class TestConv3xConfigSpaceIsBuildable:
    """Conv is not GEMM, and this config space used to assume it was.

    ``CutlassConv2dConfigSm90`` was written as a field-for-field mirror of
    ``CutlassGemmConfigSm90``, and three of the borrowed decisions meant **no**
    dense Conv2D kernel compiled on sm_90 or sm_100 — the whole JIT module, 205
    errors, on every H100 / H200 / B200 / GB200:

    * the mainloop got GEMM's schedule tags, but ``conv``'s ``CollectiveBuilder``
      is ``enable_if``'d on ``conv::KernelImplicitTmaWarpSpecialized*``;
    * the K mode was flat, but implicit GEMM's K axis is the filter's (C, S, R)
      modes, so the builder wants a nested ``Shape<Int<BK>>``;
    * the M tile was scaled by a co-operating-SM count, which SM100 rejects
      outright ("Invalid TileShape_M.") — the 2-SM atom comes from the cluster.

    None of that is visible from Python, so these tests hold the two *shape*
    rules that bound the emitted space, and the arch-agnostic invariants that
    let a CPU box speak for a GPU it does not have. The C++ side is gated by
    compiling the rendered TUs; see ``.artifacts/arch_portability_audit.md`` § A2.
    """

    #: The two CUTLASS 3.x conv targets.
    TARGETS = (90, 100)

    def test_the_default_is_a_config_that_gets_compiled(self):
        """Per arch, because SM90 and SM100 are generated at different K tiles.

        The module compiles exactly what the generator emits and the functional
        API looks the default up by ``compile_name``, so a default outside the
        set is an ``AttributeError`` on the first un-tuned call — the same
        invariant ``default_config_for_sm`` carries on the GEMM side.
        """
        from oasr.jit.conv import CutlassConv2dConfigSm90, get_unique_conv2d_compile_configs

        for sm in self.TARGETS:
            default = CutlassConv2dConfigSm90(
                tile_m=128,
                tile_n=128,
                tile_k=128 if sm == 90 else 64,
                cluster_m=1,
                cluster_n=1,
                kStages=3,
                kSmVersion=sm,
            )
            built = get_unique_conv2d_compile_configs(sm)
            assert default.compile_name in built, (
                f"sm{sm}: CONV2D_DEFAULT {default.compile_name} is not in the "
                f"{len(built)} configs the module compiles"
            )

    def test_sm90_tiles_fit_the_mainloop_pipeline(self):
        """One stage has to fit, or ``StageCountAutoCarveout`` resolves to zero.

        The failure is ``"Specialization requires Stages set to value 1 or more"``
        at compile time, and one unbuildable variant fails the whole module — so
        the budget is a filter on the space, not a note.
        """
        from oasr.jit.conv import _sm90_conv_tile_ok, get_unique_conv2d_compile_configs

        for cfg in get_unique_conv2d_compile_configs(90).values():
            assert _sm90_conv_tile_ok(cfg.tile_m, cfg.tile_n, cfg.tile_k), cfg.compile_name

        # …and the predicate is the measured boundary, not a guess: 106,496 B
        # builds and the next rung (114,688 B) does not.
        assert _sm90_conv_tile_ok(256, 160, 128) and not _sm90_conv_tile_ok(256, 192, 128)
        assert _sm90_conv_tile_ok(192, 224, 128) and not _sm90_conv_tile_ok(192, 256, 128)

    def test_sm100_pairs_a_256_row_tile_only_with_the_2sm_atom(self):
        from oasr.jit.conv import _sm100_conv_tile_ok, get_unique_conv2d_compile_configs

        for cfg in get_unique_conv2d_compile_configs(100).values():
            assert _sm100_conv_tile_ok(cfg.tile_m, cfg.cluster_m), cfg.compile_name

        assert _sm100_conv_tile_ok(256, 2) and not _sm100_conv_tile_ok(256, 1)
        assert _sm100_conv_tile_ok(128, 1) and _sm100_conv_tile_ok(64, 1)

    def test_the_config_carries_no_gemm_only_axis(self):
        """``pingpong`` and ``kSMs`` are gone, and must stay gone.

        Both were inert-looking mirrors of the GEMM config. ``pingpong`` doubled
        the emitted kernel count with a schedule conv does not have on SM90;
        ``kSMs`` silently doubled the M tile into a shape SM100 refuses. A field
        that encodes something the kernel cannot express is not harmless.
        """
        from oasr.jit.conv import CutlassConv2dConfigSm90

        fields = set(CutlassConv2dConfigSm90.__dataclass_fields__)
        assert not (fields & {"pingpong", "kSMs"}), f"GEMM-only axis is back: {fields}"

    def test_every_emitted_config_has_a_unique_arch_keyed_name(self):
        """Two configs under one name would silently compile one kernel twice.

        Dropping ``pingpong`` removed it from ``compile_name`` too, so this is
        the check that the remaining fields still separate every variant.
        """
        from oasr.jit.conv import get_unique_conv2d_compile_configs

        for sm in self.TARGETS:
            cfgs = get_unique_conv2d_compile_configs(sm)
            assert cfgs, f"sm{sm} emitted nothing"
            assert all(n.startswith(f"sm{sm}_") for n in cfgs), f"sm{sm} names are not arch-keyed"
            rebuilt = {c.compile_name for c in cfgs.values()}
            assert len(rebuilt) == len(cfgs)

    def test_the_space_stays_within_the_module_build_budget(self):
        """A wide 3.x space is a first-call OOM, not merely a slow build.

        Each CUTLASS 3.x conv translation unit peaks near 3.7 GB in ``cicc`` and
        ninja defaults to nproc-way parallelism, so the emitted count is a
        resource decision. Held near the GEMM SM90 space (16) rather than left
        to grow silently; raise it from a measurement.
        """
        from oasr.jit.conv import get_unique_conv2d_compile_configs

        for sm in self.TARGETS:
            n = len(get_unique_conv2d_compile_configs(sm))
            assert n <= 24, f"sm{sm} emits {n} conv TUs; widen deliberately, with a measurement"


# ---------------------------------------------------------------------------
# Which architectures the JIT claims, and which it refuses
# ---------------------------------------------------------------------------


class TestTargetArchitectures:
    """The served set is a table, and everything reads the same table.

    It used to be a nearest-lower walk over a map that listed ``70`` and
    ``103`` as *families*, neither of which could build:

    * **sm_70** — the toolchain dropped ``compute_70`` (``nvcc
      --list-gpu-arch`` starts at ``compute_75``) and no ``CutlassArch<70>``
      exists. It is refused by name.
    * **sm_103** — CUTLASS (through 4.9.0) has no *dense* FP16/BF16 GEMM
      collective for ``arch::Sm103``; the SM100 dense builder's ``enable_if``
      names ``Sm100`` (and Rubin's ``Sm107``), never ``Sm103``, and the only
      ``sm103_*`` GEMM builder is block-scaled. So there is
      no 103 *family* -- but a B300 still runs the SM100 collectives, so sm_103
      is a *raw capability served by family 100*, built as ``sm_100f``.

    Both reached ``_render_all_variants`` and died on
    ``AttributeError: 'CutlassGemmConfig' object has no attribute 'tile_m'`` --
    a 2.x config handed to the 3.x template, forty frames from the cause.

    A nearest-lower rule is also unsafe in its own right for the 3.x lane:
    ``CUTLASS_ARCH_MMA_SM100_ENABLED`` requires ``__CUDA_ARCH__ == 1000``
    exactly, so a part resolved *down* onto the 100 family would compile and
    then take ``CUTE_INVALID_CONTROL_PATH`` at run time. Refusing by name is
    the only answer that is neither a crash nor a wrong kernel.

    CPU-only: the tables are pure Python.
    """

    def test_volta_is_gone_from_every_table(self):
        """sm_70 is not a target, anywhere that names targets."""
        from helpers import REPO_ROOT

        from oasr.jit.core import _SM_FAMILY, _TARGET_SMS

        assert 70 not in _SM_FAMILY and 70 not in _TARGET_SMS

        # The C++ runtime table has to agree, or an AOT build would dispatch to
        # a family the JIT never emits.
        arch_dispatch = (REPO_ROOT / "include/oasr/common/arch_dispatch.h").read_text()
        assert "if (sm >= 70) return 70;" not in arch_dispatch
        assert "case 70:" not in arch_dispatch

        # …and so does the build default.
        cmake = (REPO_ROOT / "CMakeLists.txt").read_text()
        assert "CMAKE_CUDA_ARCHITECTURES 70 " not in cmake

    def test_the_cpp_family_table_matches_the_python_one(self):
        """AOT and JIT must resolve a device to the *same* family.

        ``resolveSmVersion`` is the AOT half of ``_SM_FAMILY``. If it names a
        family the generators do not emit, an AOT build dispatches into a
        ``CutlassArch`` specialization that does not exist -- which is what a
        leftover ``103`` did after sm_103 moved onto the 100 family: the JIT
        built a B300 as family 100 while the C++ switch still claimed 103.
        """
        import re

        from helpers import REPO_ROOT

        from oasr.jit.core import _TARGET_SMS

        src = (REPO_ROOT / "include/oasr/common/arch_dispatch.h").read_text()
        resolve = src[src.index("inline int resolveSmVersion") :]
        resolve = resolve[: resolve.index("\n}")]
        families = {int(m) for m in re.findall(r"if \(sm >= \d+\) return (\d+);", resolve)}
        assert families == set(_TARGET_SMS), (
            f"C++ resolveSmVersion families {sorted(families)} != "
            f"Python _TARGET_SMS {sorted(_TARGET_SMS)}"
        )

        cases = {int(m) for m in re.findall(r"case (\d+):", src)}
        assert cases == set(
            _TARGET_SMS
        ), f"C++ dispatch cases {sorted(cases)} != Python _TARGET_SMS {sorted(_TARGET_SMS)}"

    def test_an_unserved_capability_raises_naming_itself(self):
        """Not a silent resolve-down, and not an AttributeError later."""
        import oasr.jit.core as core

        # sm_103 is *not* here: it is served by the 100 family via sm_100f.
        for sm, cap in ((70, (7, 0)), (110, (11, 0)), (72, (7, 2)), (62, (6, 2))):
            original = core._get_cuda_arch
            core._get_cuda_arch = lambda cap=cap: cap
            try:
                with pytest.raises(RuntimeError, match=rf"sm_{sm}\b"):
                    core._get_target_sm()
            finally:
                core._get_cuda_arch = original

    def test_every_served_capability_resolves_to_a_family_with_a_config_space(self):
        """The join: what the device map promises, the generators must supply."""
        from oasr.jit.conv import get_unique_conv2d_compile_configs
        from oasr.jit.core import _SM_FAMILY, _TARGET_SMS
        from oasr.jit.gemm import get_unique_compile_configs

        assert set(_SM_FAMILY.values()) == set(_TARGET_SMS)
        for raw, family in _SM_FAMILY.items():
            assert family in _TARGET_SMS, raw
            for name, fn in (
                ("gemm", get_unique_compile_configs),
                ("conv2d", get_unique_conv2d_compile_configs),
            ):
                cfgs = fn(family)
                assert cfgs, f"sm_{raw} -> family {family}: {name} space is empty"

    def test_the_config_spaces_refuse_an_unserved_family(self):
        """No ``else`` fallthrough: an unlisted SM must not inherit SM120's tiles."""
        from oasr.jit.conv import get_unique_conv2d_compile_configs
        from oasr.jit.gemm import get_unique_compile_configs

        for sm in (70, 103, 110, 999):
            for fn in (get_unique_compile_configs, get_unique_conv2d_compile_configs):
                with pytest.raises(ValueError, match=rf"sm_{sm}\b"):
                    fn(sm)

    def test_a_3x_family_only_serves_another_part_through_a_family_target(self):
        """The rule that makes the explicit table necessary rather than tidy.

        A capability may be served by a *different* capability's kernels only
        when those kernels actually run there. For the 2.x ``mma.sync`` lane
        that is free (sm_87/88 on the 86 family, sm_121 on the 120 one). For
        the CUTLASS 3.x lane it is not: those MMA paths are gated on an exact
        ``__CUDA_ARCH__``, so the build must name a CUDA **family** target or
        every atom is preprocessed out and the kernel traps at run time.

        sm_103 on the 100 family is the one case, and ``_GENCODE_TARGET`` is
        what makes it sound.
        """
        from oasr.jit.core import _GENCODE_TARGET, _SM_FAMILY

        THREE_X = {90, 100}
        for raw, family in _SM_FAMILY.items():
            if family in THREE_X and raw != family:
                target = _GENCODE_TARGET.get(raw, "")
                assert target.endswith("f"), (
                    f"sm_{raw} is served by the arch-exact 3.x family {family} but builds "
                    f"for {target or f'sm_{raw}a'}; its MMA paths are gated on "
                    f"__CUDA_ARCH__ == {family * 10} and would be compiled out, leaving "
                    f"CUTE_INVALID_CONTROL_PATH at run time"
                )

    def test_blackwell_ultra_rides_the_sm100_family_target(self):
        """sm_103 is served by sm_100's kernels, through a CUDA *family* target.

        Two halves, both load-bearing:

        * **The family.** CUTLASS (through 4.9.0) has no dense FP16/BF16 GEMM
          collective for ``arch::Sm103`` -- the SM100 dense builder's
          ``enable_if`` names ``Sm100`` (and Rubin's ``Sm107``), never
          ``Sm103``, and the only ``sm103_*`` GEMM builder is block-scaled --
          so 103 compiles the Sm100 collectives.
        * **The target.** Those cannot be built as ``sm_103a``:
          ``CUTLASS_ARCH_MMA_SM100_ENABLED`` is gated on ``__CUDA_ARCH__ ==
          1000`` exactly, so at 1030 every tcgen05 atom is preprocessed out and
          the kernel reaches ``CUTE_INVALID_CONTROL_PATH`` at run time -- it
          *compiles*, which is what makes it dangerous. ``sm_100f`` defines
          ``__CUDA_ARCH__ == 1000`` plus the family macro, so CUTLASS enables
          ``SM100F`` and emits the same code (measured byte-identical PTX).

        sm_100 uses the same target, so both share one JIT cache entry.
        """
        import oasr.jit.core as core

        flags = {}
        original = core._get_cuda_arch
        try:
            for cap in ((10, 0), (10, 3)):
                core._get_cuda_arch = lambda cap=cap: cap
                assert core._get_target_sm() == 100
                flags[cap] = [f for f in core._default_cuda_cflags() if "gencode" in f]
        finally:
            core._get_cuda_arch = original

        assert flags[(10, 0)] == flags[(10, 3)], f"must be one binary: {flags}"
        assert "sm_100f" in flags[(10, 3)][0], (
            f"sm_103 needs the family target; an arch-conditional one compiles the "
            f"tcgen05 atoms out: {flags[(10, 3)]}"
        )
        assert "103a" not in flags[(10, 3)][0]

    def test_only_the_sm100_family_overrides_its_gencode_target(self):
        """Everything else builds for its own capability, and must keep doing so.

        A family target is not a free generalisation: ``code=sm_86`` produces
        sm_86 SASS, which will not load on an sm_87 device, and these flags
        embed no PTX to JIT from. So sm_87 / sm_88 / sm_121 stay on their own
        targets -- safe because the 2.x ``mma.sync`` lane they land on is not
        arch-conditional.
        """
        import oasr.jit.core as core

        assert set(core._GENCODE_TARGET) == {100, 103}
        original = core._get_cuda_arch
        try:
            for cap, expect in (
                ((8, 7), "compute_87,code=sm_87"),
                ((8, 8), "compute_88,code=sm_88"),
                ((9, 0), "compute_90a,code=sm_90a"),
                ((12, 1), "compute_121a,code=sm_121a"),
            ):
                core._get_cuda_arch = lambda cap=cap: cap
                got = [f for f in core._default_cuda_cflags() if "gencode" in f][0]
                assert expect in got, f"sm_{cap[0] * 10 + cap[1]}: {got}"
        finally:
            core._get_cuda_arch = original


class TestSm100GemmTileSpace:
    """Every emitted SM100 GEMM tile must be one CUTLASS can build.

    17 of 37 could not. Thirteen because ``CutlassGemmConfigSm90`` scaled the
    tile M by the co-operating-SM count -- ``BM * kSMs`` made the 256-row
    configs 512 and tripped ``static_assert(M == 128 || M == 256, "Invalid
    TileShape_M.")`` -- the *same* defect the conv config inherited from this
    one, and that A2 fixed on the conv side only. Four more because the 2-SM
    16-bit epilogue refuses a ``CtaN`` above 128 that is not a multiple of 64.

    One unbuildable variant fails the whole JIT module, so the effect was that
    **no** GEMM, BMM or grouped GEMM built on B200 at all.
    """

    def test_every_emitted_tile_satisfies_the_cutlass_constraints(self):
        from oasr.jit.gemm import _sm100_gemm_tile_ok, get_unique_compile_configs, is_native_lane

        cfgs = {n: c for n, c in get_unique_compile_configs(100).items() if is_native_lane(c, 100)}
        assert cfgs
        for name, cfg in cfgs.items():
            assert _sm100_gemm_tile_ok(cfg.tile_m, cfg.tile_n, cfg.kSMs), name

    def test_the_predicate_is_the_measured_boundary(self):
        """Stated as units so the rules survive a rewrite of the ladder."""
        from oasr.jit.gemm import _sm100_gemm_tile_ok

        # 1-SM atom: M in {64, 128}; 2-SM atom: M in {128, 256}.
        assert _sm100_gemm_tile_ok(128, 128, 1) and not _sm100_gemm_tile_ok(256, 128, 1)
        assert _sm100_gemm_tile_ok(256, 128, 2) and not _sm100_gemm_tile_ok(512, 128, 2)
        assert not _sm100_gemm_tile_ok(64, 128, 2)
        # N: a multiple of 8, at most 256.
        assert not _sm100_gemm_tile_ok(128, 512, 2) and not _sm100_gemm_tile_ok(128, 132, 1)
        # 2-SM 16-bit epilogue: N above 128 must divide by 64…
        assert not _sm100_gemm_tile_ok(128, 160, 2) and not _sm100_gemm_tile_ok(128, 224, 2)
        assert _sm100_gemm_tile_ok(128, 192, 2) and _sm100_gemm_tile_ok(128, 256, 2)
        # …and that restriction is 2-SM only.
        assert _sm100_gemm_tile_ok(128, 160, 1) and _sm100_gemm_tile_ok(128, 224, 1)

    def test_the_tile_m_is_not_scaled_by_the_sm_count(self):
        """``kSMs`` selects the schedule; it must never scale the tile.

        Read out of the header, not inferred from the Python config: the
        scaling lived in the C++ ``TileShape`` alias, so the emitted config
        still says ``tile_m=256`` either way and a Python-side assertion would
        pass while the build failed. This is the half a config-space test
        cannot see, which is why the compile matrix in
        ``.artifacts/arch_portability_audit.md`` § A11 is the real gate.
        """
        import re

        from helpers import REPO_ROOT

        src = (REPO_ROOT / "include/oasr/gemm/cutlass_gemm_configs.h").read_text()
        tile = re.search(r"struct CutlassGemmConfigSm90 \{.*?using TileShape = ([^;]+);", src, re.S)
        assert tile, "CutlassGemmConfigSm90's TileShape alias moved"
        assert "kSMs" not in tile.group(1), (
            f"TileShape scales M by kSMs again: {tile.group(1).strip()} — CUTLASS wants the "
            f"combined MMA extent, so 256 becomes 512 and trips 'Invalid TileShape_M.'"
        )

        # …and the 256-row tiles the doubling broke are in the space.
        from oasr.jit.gemm import get_unique_compile_configs

        m256 = [
            c for c in get_unique_compile_configs(100).values() if getattr(c, "tile_m", 0) == 256
        ]
        assert m256, "every 256-row SM100 tile was filtered out"
        assert all(c.kSMs == 2 for c in m256), "a 256-row MMA tile needs the 2-SM atom"

    def test_sm90_is_unaffected(self):
        """SM90 always passes kSMs=1, so removing the scaling changed nothing.

        Pinned because the fix touched a struct both architectures share.
        """
        from oasr.jit.gemm import get_unique_compile_configs, is_native_lane

        native = [c for c in get_unique_compile_configs(90).values() if is_native_lane(c, 90)]
        # 16 clustered + 5 small 1x1 tiles at K-tile 64 + the 2 small-tile pilot winners
        assert len(native) == 23
        assert all(c.kSMs == 1 for c in native)


def _struct_body(src: str, name: str) -> str:
    """Slice one ``struct <name> { ... };`` out of a header, braces balanced."""
    start = src.index(f"struct {name} {{")
    depth, i = 0, src.index("{", start)
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[start : j + 1]
    raise AssertionError(f"unbalanced braces in struct {name}")


class TestSm100BatchedAndGroupedGemm:
    """BMM and grouped GEMM had their *own* SM100 breakage, past the tile space.

    A11 fixed the shared tile ladder and ``gemm`` built -- but ``bmm`` and
    ``group_gemm`` still failed, for two unrelated reasons, and one unbuildable
    variant fails the whole JIT module either way:

    * **BMM** declared a source operand (``ElementC = ElementCD``) it never
      used. Both call sites hardcode ``beta = 0`` and ``oasr.functionals.bmm``
      has no C parameter, but a non-void ElementC reserves C-tile smem
      unconditionally at compile time. Measured carveout on SM100 at
      ``128xNx128`` fp16 -- 25600 / 33792 / 82944 / 51200 / 115712 / 67584
      bytes for N = 64…256, against a flat 17408 for void C -- left
      ``(232448 - carveout) / stage_bytes`` below the required two stages at
      N = 224 and N = 256.
    * **Grouped GEMM** named ``KernelPtrArrayTmaWarpSpecializedCooperative``
      unconditionally. That schedule has no SM100 specialization, so the
      builder fell through to its primary template and failed with
      ``has no member "CollectiveOp"``.

    Both live in C++ template arguments, so no config-space assertion can see
    them; these read the headers.
    """

    @staticmethod
    def _template_src() -> str:
        from helpers import REPO_ROOT

        return (REPO_ROOT / "include/oasr/gemm/gemm_cutlass_template_sm90.h").read_text()

    @staticmethod
    def _config_src() -> str:
        from helpers import REPO_ROOT

        return (REPO_ROOT / "include/oasr/gemm/cutlass_gemm_configs.h").read_text()

    def test_the_bmm_epilogue_declares_no_source_operand(self):
        body = _struct_body(self._template_src(), "CutlassBmmKernelSm90")
        epilogue = body[body.index("using CollectiveEpilogue") :]
        epilogue = epilogue[: epilogue.index(";")]
        # ElementC is the argument following ElementCompute.
        assert "ElementCompute, void," in " ".join(epilogue.split()), (
            "BMM's epilogue took a source operand again. D = alpha * (A @ B^T) has none, "
            "and a non-void ElementC reserves C-tile smem unconditionally, which drops the "
            "SM100 mainloop below two stages at tile N of 224 and 256."
        )

    def test_the_bmm_refuses_a_beta_it_cannot_honour(self):
        """Declare, don't ignore: no source operand means beta must be zero."""
        body = _struct_body(self._template_src(), "CutlassBmmKernelSm90")
        assert "if (beta != 0.0f)" in body and "NOT_SUPPORTED" in body, (
            "BMM must refuse a non-zero beta rather than silently return "
            "alpha * A @ B^T to a caller expecting D to be accumulated into."
        )

    def test_the_grouped_schedules_are_taken_from_the_config(self):
        body = _struct_body(self._template_src(), "CutlassGroupGemmKernelSm90")
        for alias in ("EpilogueSchedule", "MainloopSchedule"):
            line = next(ln for ln in body.splitlines() if ln.strip().startswith(f"using {alias} ="))
            assert "CutlassGemmConfig::Group" in line, (
                f"grouped {alias} is hardcoded again ({line.strip()}); the cooperative "
                f"ptr-array schedule has no SM100 specialization, so this must come from "
                f"the config's per-arch selector."
            )

    def test_the_config_maps_sm100_to_the_sm100_grouped_schedules(self):
        body = _struct_body(self._config_src(), "GemmScheduleSelector<100, kSMs, kPingpong>")
        assert "GroupSMTypeAdapter<kSMs>" in body
        for k, sched in ((1, "1SmSm100"), (2, "2SmSm100")):
            adapter = _struct_body(self._config_src(), f"GroupSMTypeAdapter<{k}>")
            assert f"KernelPtrArrayTmaWarpSpecialized{sched}" in adapter
            assert f"PtrArrayTmaWarpSpecialized{k}Sm" in adapter

    def test_sm90_keeps_the_cooperative_grouped_schedule(self):
        """The SM100 split must not disturb the arch that already worked."""
        src = self._config_src()
        primary = _struct_body(src, "GemmScheduleSelector")
        assert "KernelPtrArrayTmaWarpSpecializedCooperative" in primary
        assert "PtrArrayTmaWarpSpecializedCooperative" in primary


class TestCompilerIdentityIsInTheCacheKey:
    """A toolkit upgrade must not keep loading libraries the old nvcc built.

    The content hash covered sources, headers, flags and the CUTLASS stamp but
    not the compiler, so a CUDA upgrade kept serving old binaries -- and the
    tuning results measured on them -- until someone cleared the cache by hand.
    """

    def test_a_different_nvcc_is_a_different_hash(self, monkeypatch, tmp_path):
        import oasr.jit.core as core

        src = tmp_path / "k.cu"
        src.write_text("// empty\n")
        spec = core.JitSpec(name="identity_probe", sources=[src])
        monkeypatch.setattr(core, "_nvcc_identity", lambda: "nvcc-13.2.51")
        a = spec._content_hash()
        monkeypatch.setattr(core, "_nvcc_identity", lambda: "nvcc-13.3.0")
        b = spec._content_hash()
        assert a != b


class TestTheCacheKeyIsTheBuildNotTheCheckout:
    """The key missed what reached the commands and held where the checkout sat.

    ``OASR_EXTRA_*``, ``CC`` and ``CXX`` reached the compiler without reaching
    the key, so changing one kept loading the library built without it; the
    CUTLASS include path was in it, so every new worktree rebuilt the whole
    cache.  The key now hashes the expanded commands, the checkout's root
    abstracted, and the versions of the tools they name.
    """

    _ENV = (
        "OASR_EXTRA_CFLAGS",
        "OASR_EXTRA_CUDAFLAGS",
        "OASR_EXTRA_LDFLAGS",
        "CC",
        "CXX",
        "OASR_NVCC",
    )

    @pytest.fixture
    def spec(self, monkeypatch, tmp_path):
        """A spec whose commands expand without a CUDA toolkit, in a clean environment."""
        import oasr.jit.core as core
        import oasr.jit.cpp_ext as cpp_ext

        monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/opt/cuda")
        monkeypatch.setattr(cpp_ext, "_cuda_version_ge", lambda version: True)
        for var in self._ENV:
            monkeypatch.delenv(var, raising=False)
        src = tmp_path / "k.cu"
        src.write_text("// empty\n")
        return core.gen_jit_spec("key_probe", [src])

    @pytest.mark.parametrize(
        "var, value",
        [
            ("OASR_EXTRA_CFLAGS", "-DPROBE=1"),
            ("OASR_EXTRA_CUDAFLAGS", "-lineinfo"),
            ("OASR_EXTRA_LDFLAGS", "-Wl,--as-needed"),
            ("CC", "/opt/gcc-13/bin/gcc"),
            ("CXX", "/opt/gcc-13/bin/g++"),
            ("OASR_NVCC", "/opt/cuda-next/bin/nvcc"),
        ],
    )
    def test_what_reaches_the_commands_reaches_the_key(self, spec, monkeypatch, var, value):
        before = spec._content_hash()
        monkeypatch.setenv(var, value)
        assert spec._content_hash() != before

    def test_a_host_compiler_upgraded_in_place_changes_the_key(self, spec, monkeypatch):
        import oasr.jit.cpp_ext as cpp_ext

        before = spec._content_hash()
        monkeypatch.setattr(cpp_ext, "get_compiler_version", lambda command: "g++ (GCC) 99.1")
        assert spec._content_hash() != before

    def test_the_tvm_ffi_version_is_in_the_key(self, spec, monkeypatch):
        import oasr.jit.cpp_ext as cpp_ext

        before = spec._content_hash()
        monkeypatch.setattr(cpp_ext.tvm_ffi, "__version__", "99.0.0", raising=False)
        assert spec._content_hash() != before

    def test_the_checkout_root_is_abstracted_not_dropped(self, spec):
        from oasr.jit import env
        from oasr.jit.cpp_ext import build_identity

        identity = build_identity(extra_cuda_cflags=spec.extra_cuda_cflags)
        assert str(env.OASR_PROJECT_ROOT) not in identity
        assert "<oasr>/include" in identity

    def test_where_cutlass_sits_is_not_in_the_key_but_its_version_is(self, spec, monkeypatch):
        """A stamp of its own: the CPU job checks out no submodule, and the real
        stamp is then empty, which no bump can change."""
        from oasr.jit import env

        def stamp(inc, version_h):
            monkeypatch.setattr(env, "cutlass_version_stamp", lambda: [(inc, version_h)])
            return spec._content_hash()

        before = stamp("/here/3rdparty/cutlass/include", b"#define CUTLASS_MINOR 6\n")
        assert stamp("/elsewhere/cutlass/include", b"#define CUTLASS_MINOR 6\n") == before
        assert stamp("/here/3rdparty/cutlass/include", b"#define CUTLASS_MINOR 7\n") != before

    def test_an_installed_package_and_a_checkout_share_a_key(self, spec, monkeypatch, tmp_path):
        """The bundled root (``oasr/_data``) is abstracted like a checkout's, so a
        wheel and a checkout with the same sources build each module once."""
        from oasr.jit import env
        from oasr.jit.cpp_ext import build_identity

        identities = []
        for root in (tmp_path / "checkout", tmp_path / "site-packages" / "oasr" / "_data"):
            root = root.resolve()
            for sub in ("csrc", "include", "3rdparty/cutlass/include"):
                (root / sub).mkdir(parents=True)
            monkeypatch.setattr(env, "OASR_PROJECT_ROOT", root)
            monkeypatch.setattr(env, "OASR_CSRC_DIR", root / "csrc")
            monkeypatch.setattr(env, "OASR_INCLUDE_DIR", root / "include")
            cutlass = [str(root / "3rdparty" / "cutlass" / "include")]
            monkeypatch.setattr(env, "OASR_CUTLASS_INCLUDE_DIRS", cutlass)
            identity = build_identity(extra_cuda_cflags=spec.extra_cuda_cflags)
            assert str(root) not in identity
            assert "<oasr>/3rdparty/cutlass/include" in identity
            identities.append(identity)
        assert identities[0] == identities[1]

    def test_without_a_toolkit_the_key_still_answers(self, monkeypatch, tmp_path):
        """The CPU job computes keys and builds nothing; no nvcc must not raise there."""
        import oasr.jit.core as core
        import oasr.jit.cpp_ext as cpp_ext

        def _no_toolkit():
            raise RuntimeError("Could not find nvcc")

        monkeypatch.setattr(cpp_ext, "get_cuda_path", _no_toolkit)
        src = tmp_path / "k.cu"
        src.write_text("// empty\n")
        assert core.JitSpec(name="key_probe", sources=[src])._content_hash()


class TestGeneratedSourcesAreKeyedByTheirText:
    """A rendered source was written to a shared path named after its variant,
    and the key hashed whatever that path held when it was read.  Another
    checkout rendering other text under the same name could rewrite it between
    the hash and the compile, and cache its library under this one's key.  The
    text is now held in memory, keyed, and written into the build directory the
    key names.
    """

    @pytest.fixture
    def build(self, monkeypatch, tmp_path):
        """``_compile`` without a compiler: returns the source texts each build compiled."""
        from pathlib import Path

        import oasr.jit.core as core
        import oasr.jit.templates as templates

        monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path / "jit")
        monkeypatch.setattr(templates, "render_template", lambda name, **kw: f"// {kw['text']}\n")
        monkeypatch.setattr(core, "require_known_cuda_arch", lambda what: None)
        monkeypatch.setattr(core, "run_ninja", lambda **kw: None)
        compiled = []

        def _ninja(**kw):
            compiled.append([Path(s).read_text() for s in kw["sources"]])
            return ""

        monkeypatch.setattr(core, "generate_ninja_build_for_op", _ninja)

        def run(spec):
            spec._compile(str(spec._get_lib_path()) + ".partial")
            return compiled[-1]

        return run

    def test_a_build_compiles_the_text_its_key_was_computed_from(self, build):
        from oasr.jit.core import JinjaJitSpec

        mine = JinjaJitSpec("probe", "probe.cu.jinja", {"text": "mine"})
        theirs = JinjaJitSpec("probe", "probe.cu.jinja", {"text": "theirs"})
        assert mine._get_lib_dir() != theirs._get_lib_dir()
        assert build(mine) == ["// mine\n"]
        assert build(theirs) == ["// theirs\n"]

    def test_the_source_is_written_beside_its_library(self, build, tmp_path):
        from oasr.jit.core import JinjaJitSpec

        spec = JinjaJitSpec("probe", "probe.cu.jinja", {"text": "mine"})
        assert not (tmp_path / "jit").exists(), "rendering wrote before the build"
        build(spec)
        assert (spec._get_lib_dir() / "gen" / "probe.cu").read_text() == "// mine\n"

    def test_a_resumed_build_keeps_the_source_file_it_wrote(self, build):
        """An interrupted build resumes from its objects; a rewritten source, even
        an identical one, has a newer mtime and ninja recompiles every object."""
        from oasr.jit.core import JinjaJitSpec

        spec = JinjaJitSpec("probe", "probe.cu.jinja", {"text": "mine"})
        build(spec)
        path = spec._get_lib_dir() / "gen" / "probe.cu"
        inode = path.stat().st_ino
        build(spec)
        assert path.stat().st_ino == inode


class TestOneArchitecturePerProcess:
    """A process compiles and caches its kernels for one architecture, the
    current device's, and nothing said so: a model on a device of another
    family launched kernels built and tiled for the wrong one.
    """

    @pytest.fixture
    def host(self, monkeypatch):
        """cuda:0 an sm_120 (current), cuda:1 an sm_90, cuda:2 an sm_121."""
        import torch

        from oasr.jit import core

        caps = {0: (12, 0), 1: (9, 0), 2: (12, 1)}
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: caps[index])
        monkeypatch.setattr(core, "_detect_cuda_arch", lambda: caps[0])
        monkeypatch.setattr(core, "_arch_from_env", lambda: None)
        return core

    @pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:2", "cpu"])
    def test_a_device_of_the_process_family_is_accepted(self, host, device):
        host.require_device_family(device)

    def test_a_device_of_another_family_is_refused_naming_the_way_out(self, host):
        with pytest.raises(RuntimeError) as info:
            host.require_device_family("cuda:1")
        msg = str(info.value)
        assert "sm_90" in msg and "sm_120" in msg and "CUDA_VISIBLE_DEVICES" in msg

    def test_the_arch_override_sets_the_process_family(self, host, monkeypatch):
        monkeypatch.setattr(host, "_detect_cuda_arch", lambda: (9, 0))
        monkeypatch.setattr(host, "_arch_from_env", lambda: (9, 0))
        host.require_device_family("cuda:1")
        with pytest.raises(RuntimeError, match="OASR_CUDA_ARCH_LIST"):
            host.require_device_family("cuda:0")


class TestProductionCompileSet:
    """Production modules compile what the tuning DB references, not the whole space."""

    @pytest.mark.parametrize("sm", [75, 80, 86, 89, 120])
    def test_production_is_a_subset_holding_the_default(self, sm):
        from oasr.jit.gemm import (
            default_config_for_sm,
            get_production_configs,
            get_unique_compile_configs,
        )

        prod = get_production_configs(sm)
        assert set(prod) <= set(get_unique_compile_configs(sm))
        assert default_config_for_sm(sm).compile_name in prod

    def test_every_shipped_rule_is_in_the_production_set(self):
        from oasr.jit.gemm import _GEMM_HEURISTIC_RULES, GEMM_DEFAULT, get_production_configs

        for sm, table in _GEMM_HEURISTIC_RULES.items():
            prod = get_production_configs(sm)
            for key, rules in table.items():
                for _m, choice in rules:
                    if isinstance(choice, str) or choice is GEMM_DEFAULT:
                        continue
                    assert choice.compile_name in prod, f"sm{sm} {key}: {choice.compile_name}"

    @pytest.mark.parametrize("sm", [75, 80, 86, 89, 90, 100, 120])
    def test_no_variant_is_in_both_modules(self, sm, monkeypatch):
        """The tuning module holds the space *minus* production, never an overlap.

        Two libraries instantiating one CUTLASS kernel share its template static
        members (``STB_GNU_UNIQUE``), and ``GemmUniversalBase``'s cached
        ``device_ordinal_`` then made the second library skip
        ``cudaFuncSetAttribute`` for its own Stream-K kernel, which failed to
        launch -- an order-dependent failure of the fp32 sweep.
        """
        import oasr.jit.gemm as jg

        monkeypatch.setattr(jg, "_get_target_sm", lambda: sm)
        monkeypatch.setattr(jg, "_FROZEN_PRODUCTION", {})
        monkeypatch.setattr(jg, "_BUILT_PRODUCTION", {})
        prod = set(jg._level_configs("production"))
        tune = set(jg._level_configs("tune"))
        assert not (prod & tune)
        assert prod | tune == set(jg.get_unique_compile_configs(sm))

    @pytest.mark.parametrize("family, native_only", [("gemm", False), ("bmm", True)])
    def test_a_tuning_reload_cannot_make_the_modules_overlap(
        self, family, native_only, monkeypatch
    ):
        """The tuning level re-derived production from the *reloaded* DB, so a config
        the old DB named and the new one dropped was in both the production library
        already loaded and the tuning module compiled after it."""
        import oasr.jit.gemm as jg

        sm = 120
        monkeypatch.setattr(jg, "_get_target_sm", lambda: sm)
        monkeypatch.setattr(jg, "_COMPILE_SET", "tuned")
        monkeypatch.setattr(jg, "_FROZEN_PRODUCTION", {})
        monkeypatch.setattr(jg, "_BUILT_PRODUCTION", {})
        # Two configs only a tuning DB can bring into production.
        dropped, added = sorted(
            set(jg.get_unique_compile_configs(sm)) - set(jg.get_production_configs(sm))
        )[:2]
        monkeypatch.setattr(jg, "_tuned_compile_names", lambda _sm: [dropped])
        level = {"family": family, "native_only": native_only}
        prod = set(jg._level_configs("production", **level))
        assert dropped in prod

        monkeypatch.setattr(jg, "_tuned_compile_names", lambda _sm: [added])
        jg._on_tuning_reload()
        tune = set(jg._level_configs("tune", **level))
        assert not (prod & tune), f"in both modules: {sorted(prod & tune)}"
        assert added in tune, "a config the reloaded DB names must stay reachable"
        assert set(jg._level_configs("production", **level)) == prod
        if family == "gemm":  # dispatch only offers what the loaded library holds
            assert jg._BUILT_PRODUCTION[sm] == frozenset(prod)

    def test_the_all_knob_restores_the_whole_space(self, monkeypatch):
        import oasr.jit.gemm as jg

        monkeypatch.setattr(jg, "_COMPILE_SET", "all")
        assert set(jg.get_production_configs(120)) == set(jg.get_unique_compile_configs(120))

    @pytest.mark.parametrize("sm", [86, 89])
    def test_the_100k_ampere_ada_parts_get_four_stage_tiles(self, sm):
        """sm_86/89 share sm_120's 100 KiB budget; a per-SM stage list once denied
        them every 4-stage winner sm_120's table picks."""
        from oasr.jit.gemm import get_unique_compile_configs

        assert any(c.kStages == 4 for c in get_unique_compile_configs(sm).values())


class TestMixedGemmLane:
    """SM90/SM100 GEMM: the native 3.x lane plus the CUTLASS 2.x ``mma.sync`` one.

    The 11-model census measured the best 3.x config 1.86x (H100) / 1.43x (B200)
    slower than cuBLAS, which won 1170 / 1126 of 1234 points: 128/256-wide tiles
    at K-tile 128 and no split-K cannot serve N or K of 48-512 at small M.  The
    2.x lane can -- it is what OASR tuned to cuBLAS parity elsewhere -- and
    ``mma.sync`` runs on both.  Pure Python, like the tile-space tests above.
    """

    @pytest.mark.parametrize("sm", _SM_MIXED)
    def test_the_space_holds_both_lanes(self, sm):
        from oasr.jit.gemm import CutlassGemmConfig, CutlassGemmConfigSm90, get_all_autotune_configs

        space = get_all_autotune_configs(sm).values()
        assert any(isinstance(c, CutlassGemmConfig) for c in space)
        assert any(isinstance(c, CutlassGemmConfigSm90) for c in space)
        assert all(c.kSmVersion == sm for c in space)

    @pytest.mark.parametrize("sm", _SM_MIXED)
    def test_the_native_lane_has_small_tiles(self, sm):
        """64-wide, K-tile 64, one CTA per cluster: the shapes the census is made of."""
        from oasr.jit.gemm import get_unique_compile_configs, is_native_lane

        small = [
            c
            for c in get_unique_compile_configs(sm).values()
            if is_native_lane(c, sm) and c.tile_k == 64 and (c.cluster_m, c.cluster_n) == (1, 1)
        ]
        assert any(c.tile_m == 64 for c in small) and any(c.tile_n == 64 for c in small)

    @pytest.mark.parametrize("sm", _SM_MIXED)
    @pytest.mark.parametrize("level", ["production", "tune"])
    def test_bmm_and_grouped_gemm_keep_the_native_lane(self, sm, level, monkeypatch):
        """Their modules render ``native_only`` and register no mma.sync tactic."""
        import oasr.jit.gemm as jg

        monkeypatch.setattr(jg, "_get_target_sm", lambda: sm)
        native = jg._level_configs(level, native_only=True)
        assert native and all(jg.is_native_lane(c, sm) for c in native.values())
        everything = jg._level_configs(level)
        assert set(native) == {n for n, c in everything.items() if jg.is_native_lane(c, sm)}

    @pytest.mark.parametrize("sm", _SM_MIXED)
    def test_the_mma_half_renders_with_the_sm80_tag(self, sm, monkeypatch):
        """``CutlassArch<90>`` / ``<100>`` are the 3.x tags (no InstructionShape), so
        the 2.x template must instantiate the Sm80 kernels; the 3.x one keeps the
        family's own."""
        import oasr.jit.gemm as jg

        monkeypatch.setattr(jg, "_get_target_sm", lambda: sm)
        space = jg.get_unique_compile_configs(sm)
        mma = next(n for n, c in space.items() if not jg.is_native_lane(c, sm))
        native = next(n for n, c in space.items() if jg.is_native_lane(c, sm))
        paths = jg._render_all_variants(
            "gemm_cutlass_template.cu.jinja",
            "gemm_cutlass_template_sm90.cu.jinja",
            "gemm",
            with_activation=True,
            configs={mma: space[mma], native: space[native]},
        )
        text = {p.name: p.text for p in paths}
        mma_src = text[f"gemm_sm{sm}_{mma}.cu"]
        native_src = text[f"gemm_sm{sm}_{native}.cu"]
        assert "CutlassGemmConfig<" in mma_src and ", 80>;" in mma_src
        assert "CutlassGemmConfigSm90<" in native_src and f"{sm}," in native_src

    @pytest.mark.parametrize("sm", _SM_MIXED)
    def test_the_codec_round_trips_both_lanes(self, sm):
        """A tuning file on a mixed family names configs of both lanes; each must
        decode to the config it was written from (the lane is per config)."""
        import oasr.jit.gemm as jg

        for cfg in jg.get_all_autotune_configs(sm).values():
            params = jg.gemm_config_to_params(cfg, sentinel_default=False)
            assert jg.gemm_config_from_params(params, sm) == cfg, cfg.name


class TestReleaseFlags:
    """The JIT compiles CUTLASS the way CUTLASS's own release builds do."""

    def test_device_asserts_are_compiled_out(self):
        """Without ``-DNDEBUG`` CuTe's device ``assert()``s are ``__assertfail``
        calls inside the GEMM mainloop, and ptxas serialises every wgmma across a
        function call (C7510): all ten kernels of every SM90 variant, measured on
        a cross-compile.  OASR's own sources contain no ``assert()``."""
        from oasr.jit import core

        assert "-DNDEBUG" in core._default_cuda_cflags()


# ---------------------------------------------------------------------------
# The cache never names a partly written library (audit #23)
# ---------------------------------------------------------------------------


def _a_real_shared_library():
    """Bytes of a shared library that is certainly complete: torch's own."""
    from pathlib import Path

    import torch

    return (Path(torch.__file__).parent / "lib" / "libc10.so").read_bytes()


class TestTheCacheNeverNamesAPartialLibrary:
    """``dlopen`` of a truncated library is not an error, it is ``SIGBUS``.

    The JIT linked straight to the cached ``.so``, so the name existed from the
    first byte the linker wrote.  A process that found it mid-link loaded it,
    and a link killed mid-write left it behind for every later process to load;
    both died of ``SIGBUS`` inside ``dlopen``, with no exception to catch and no
    trace pointing at the cache.  The library is now built under a staging name
    and renamed into place, and a truncated one -- from a cache written before
    that -- is rebuilt rather than loaded.
    """

    def test_a_complete_library_is_recognised(self, tmp_path):
        from oasr.jit.cubin_loader import is_complete_shared_object

        lib = tmp_path / "lib.so"
        lib.write_bytes(_a_real_shared_library())
        assert is_complete_shared_object(lib)

    @pytest.mark.parametrize("keep", [0.0, 0.01, 0.5, 0.99])
    def test_a_truncated_library_is_not(self, tmp_path, keep):
        from oasr.jit.cubin_loader import is_complete_shared_object

        data = _a_real_shared_library()
        lib = tmp_path / "lib.so"
        lib.write_bytes(data[: int(len(data) * keep)])
        assert not is_complete_shared_object(lib)
        # A page, because that is the loader's unit: torch's own library ends in
        # a byte no section or segment refers to, so one byte proves nothing.
        lib.write_bytes(data[:-4096])
        assert not is_complete_shared_object(lib), "one page short is still short"

    def test_missing_and_foreign_files_are_not(self, tmp_path):
        from oasr.jit.cubin_loader import is_complete_shared_object

        assert not is_complete_shared_object(tmp_path / "absent.so")
        (tmp_path / "text.so").write_text(
            "not an ELF file at all, but long enough to have a header"
        )
        assert not is_complete_shared_object(tmp_path / "text.so")

    def test_the_final_name_appears_only_when_the_library_is_whole(self, tmp_path):
        from oasr.jit.cubin_loader import locked_compile

        data = _a_real_shared_library()
        lib = tmp_path / "mod" / "mod.so"
        seen = []

        def compile_fn(path):
            assert path != str(lib), "the build was handed the published name"
            with open(path, "wb") as f:
                f.write(data[: len(data) // 2])
                f.flush()
                seen.append(lib.exists())
                f.write(data[len(data) // 2 :])

        locked_compile(str(lib), compile_fn)
        assert seen == [False], "the cached name existed while the library was half-written"
        assert lib.read_bytes() == data
        assert not (tmp_path / "mod" / "mod.so.partial").exists()

    def test_a_partial_left_by_a_killed_link_is_discarded_first(self, tmp_path):
        """Not left for the build tool to judge: a newer partial looks up to date."""
        from oasr.jit.cubin_loader import locked_compile

        data = _a_real_shared_library()
        lib = tmp_path / "mod.so"
        staging = tmp_path / "mod.so.partial"
        staging.write_bytes(data[:1000])

        def compile_fn(path):
            assert not staging.exists(), "the killed link's partial reached the build"
            with open(path, "wb") as f:
                f.write(data)

        locked_compile(str(lib), compile_fn)
        assert lib.read_bytes() == data

    def test_a_truncated_library_already_in_the_cache_is_rebuilt(self, tmp_path):
        from oasr.jit.cubin_loader import locked_compile

        data = _a_real_shared_library()
        lib = tmp_path / "mod.so"
        lib.write_bytes(data[: len(data) // 2])
        calls = []

        def compile_fn(path):
            calls.append(path)
            with open(path, "wb") as f:
                f.write(data)

        locked_compile(str(lib), compile_fn)
        assert len(calls) == 1 and lib.read_bytes() == data
        locked_compile(str(lib), compile_fn)
        assert len(calls) == 1, "a complete library was rebuilt"


#: A linker that writes half its output, signals, waits, and only then finishes:
#: the window a real link has, made wide enough to land in.
_SLOW_LINK = r"""#!/bin/bash
out=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [ "${args[$i]}" = "-o" ]; then out="${args[$((i + 1))]}"; fi
done
if [[ " $* " == *" -shared "* ]] && [ -n "$out" ]; then
  tmp="$(mktemp)"
  newargs=()
  skip=0
  for a in "$@"; do
    if [ $skip = 1 ]; then newargs+=("$tmp"); skip=0
    elif [ "$a" = "-o" ]; then newargs+=("-o"); skip=1
    else newargs+=("$a"); fi
  done
  c++ "${newargs[@]}" || exit 1
  size=$(stat -c %s "$tmp")
  head -c $((size / 2)) "$tmp" > "$out"
  touch "$LINK_MARK"
  sleep "$SLOW_LINK_S"
  cat "$tmp" > "$out"
  rm -f "$tmp"
  exit 0
fi
exec c++ "$@"
"""

_PROBE_CU = """#include "tvm_ffi_utils.h"

int64_t add_one(int64_t x) { return x + 1; }

TVM_FFI_DLL_EXPORT_TYPED_FUNC(add_one, add_one);
"""

_LOAD = """
import sys
from pathlib import Path

from oasr.jit.core import gen_jit_spec

print("add_one(41) =", gen_jit_spec("jit_publish_probe", [Path(sys.argv[1])]).build_and_load().add_one(41))
"""


@pytest.mark.cuda
class TestAKilledOrUnfinishedLinkIsNeverLoaded:
    """The two ways #23 reached a process, through the real JIT, nvcc and linker."""

    @staticmethod
    def _setup(tmp_path):
        import os

        (tmp_path / "slow_cxx.sh").write_text(_SLOW_LINK)
        (tmp_path / "slow_cxx.sh").chmod(0o755)
        (tmp_path / "probe.cu").write_text(_PROBE_CU)
        (tmp_path / "load.py").write_text(_LOAD)
        # Every process links with the same CXX, because CXX is in the cache key:
        # a process with another one would build its own library rather than
        # meet the slow link.
        return dict(
            os.environ,
            OASR_JIT_DIR=str(tmp_path / "jit"),
            CXX=str(tmp_path / "slow_cxx.sh"),
            LINK_MARK=str(tmp_path / "linking"),
        )

    @staticmethod
    def _start(tmp_path, env, slow_s=0):
        import subprocess
        import sys

        env = dict(env, SLOW_LINK_S=str(slow_s))
        return subprocess.Popen(
            [sys.executable, str(tmp_path / "load.py"), str(tmp_path / "probe.cu")],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    @staticmethod
    def _wait_for_the_link(tmp_path, proc):
        import time

        deadline = time.monotonic() + 300
        while not (tmp_path / "linking").exists():
            assert proc.poll() is None, proc.communicate()[0][-2000:]
            assert time.monotonic() < deadline, "the link never started"
            time.sleep(0.05)

    @staticmethod
    def _loaded(proc) -> str:
        out = proc.communicate(timeout=600)[0]
        assert proc.returncode == 0, f"exit {proc.returncode} (-7 is SIGBUS): {out[-2000:]}"
        assert "add_one(41) = 42" in out, out[-2000:]
        return out

    def test_a_process_arriving_mid_link_waits_for_the_whole_library(self, tmp_path):
        env = self._setup(tmp_path)
        first = self._start(tmp_path, env, slow_s=3)
        self._wait_for_the_link(tmp_path, first)
        second = self._start(tmp_path, env)
        self._loaded(second)
        self._loaded(first)

    def test_a_link_killed_mid_write_leaves_nothing_to_load(self, tmp_path):
        import os
        import signal

        env = self._setup(tmp_path)
        first = self._start(tmp_path, env, slow_s=600)
        self._wait_for_the_link(tmp_path, first)
        os.killpg(first.pid, signal.SIGKILL)
        first.wait()
        published = list((tmp_path / "jit").glob("*/*/jit_publish_probe.so"))
        assert not published, "a killed link left a library under the cached name"
        self._loaded(self._start(tmp_path, env))


# ---------------------------------------------------------------------------
# A failed build is not repeated (audit G18)
# ---------------------------------------------------------------------------


@pytest.fixture
def failing_build(monkeypatch, tmp_path):
    """A spec whose build fails, with no compiler: returns ``(spec, attempts)``.

    ``attempts`` counts how many times a build actually ran -- what each retry
    of a real CUTLASS module costs minutes of.
    """
    import oasr.jit.core as core

    monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path / "jit")
    monkeypatch.setattr(core, "require_known_cuda_arch", lambda what: None)
    monkeypatch.setattr(core, "generate_ninja_build_for_op", lambda **kw: "")
    attempts = []

    def _ninja(**kw):
        attempts.append(1)
        raise RuntimeError("Ninja build failed. Ninja output:\nprobe.cu(1): error: deliberate")

    monkeypatch.setattr(core, "run_ninja", _ninja)
    monkeypatch.setattr(core, "_FAILED_BUILDS", {}, raising=False)
    src = tmp_path / "probe.cu"
    src.write_text("// probe\n")
    return core.JitSpec(name="g18_probe", sources=[src]), attempts


class TestAFailedBuildIsNotRepeatedInProcess:
    """Every module getter is ``functools.cache``-wrapped, and that remembers a
    result but not an exception, so a module whose build failed was built again
    on every call -- minutes per call for a CUTLASS module."""

    def test_the_second_call_raises_the_first_failure_without_building(self, failing_build):
        spec, attempts = failing_build
        with pytest.raises(RuntimeError, match="Ninja build failed"):
            spec.build_and_load()
        for _ in range(3):
            with pytest.raises(RuntimeError, match="deliberate") as excinfo:
                spec.build_and_load()
        assert len(attempts) == 1, f"{len(attempts)} builds for 4 calls"
        from oasr.jit.errors import JitBuildError

        assert isinstance(excinfo.value, JitBuildError)

    def test_forgetting_re_arms_the_build(self, failing_build):
        from oasr.jit.core import forget_failed_builds

        spec, attempts = failing_build
        for _ in range(2):
            with pytest.raises(RuntimeError):
                spec.build_and_load()
            forget_failed_builds()
        assert len(attempts) == 2

    def test_a_lock_timeout_is_not_remembered(self, failing_build, monkeypatch):
        """Another process holding the lock is a transient, not a property of the key."""
        import oasr.jit.core as core
        from oasr.jit.errors import JitBuildLockTimeout

        spec, attempts = failing_build

        def _timeout(lib, fn, lock_timeout=600):
            raise JitBuildLockTimeout("held")

        monkeypatch.setattr(core, "locked_compile", _timeout)
        for _ in range(2):
            with pytest.raises(JitBuildLockTimeout):
                spec.build_and_load()
        assert core._FAILED_BUILDS == {}


class TestABuildFailureCanBeToldFromOtherErrors:
    """The engine's warm-ups survive most of their failures; a module that did
    not build is the one they must not (``ASREngine._raise_if_kernel_build_failed``),
    so it has to be recognisable from the exception alone."""

    def test_a_first_failure_names_its_library(self, failing_build):
        from oasr.jit.core import build_failure_behind

        spec, _ = failing_build
        with pytest.raises(RuntimeError) as first:
            spec.build_and_load()
        assert build_failure_behind(first.value) == str(spec._get_lib_path())

    def test_a_repeat_is_recognised_by_its_type(self, failing_build):
        from oasr.jit.core import build_failure_behind

        spec, _ = failing_build
        with pytest.raises(RuntimeError):
            spec.build_and_load()
        with pytest.raises(RuntimeError) as repeat:
            spec.build_and_load()
        assert "g18_probe" in build_failure_behind(repeat.value)

    def test_a_failure_a_caller_wrapped_is_still_found(self, failing_build):
        from oasr.jit.core import build_failure_behind

        spec, _ = failing_build
        with pytest.raises(ValueError) as wrapped:
            try:
                spec.build_and_load()
            except RuntimeError as exc:
                raise ValueError("the layer could not run") from exc
        assert build_failure_behind(wrapped.value) == str(spec._get_lib_path())

    def test_any_other_error_is_not_a_build_failure(self, failing_build):
        from oasr.jit.core import build_failure_behind

        spec, _ = failing_build
        with pytest.raises(RuntimeError):
            spec.build_and_load()
        assert build_failure_behind(RuntimeError("CUDA out of memory")) is None
        assert build_failure_behind(RuntimeError("")) is None


_LOCK_CHILD = r"""
import json, sys, time
from pathlib import Path
import oasr.jit.cubin_loader as cl

lib, mode, marker = sys.argv[1], sys.argv[2], Path(sys.argv[3])
ready = Path(lib + ".waiter_ready")
cl.WAIT_REPORT_S = 0.2

def compile_fn(path):
    marker.write_text("building")
    with open(lib + ".attempts", "a") as f:
        f.write("x")
    if mode == "slow_fail":
        # Fail only once the waiter is waiting: it has to have started its wait
        # before this attempt's record exists, or it is a later arrival.
        deadline = time.monotonic() + 60
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(1.0)
    if mode == "slow_hold":
        time.sleep(30.0)
    raise RuntimeError("Ninja build failed. Ninja output:\nprobe.cu(1): error: deliberate")

if mode == "fast_fail":
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text("waiting")
try:
    cl.locked_compile(lib, compile_fn, lock_timeout=float(sys.argv[4]) if len(sys.argv) > 4 else 600)
    print("BUILT")
except Exception as exc:
    print(type(exc).__name__ + ": " + str(exc).splitlines()[0])
"""


class TestAFailedBuildIsSharedWithItsWaiters:
    """Processes that start together wait on one build lock.  When the build
    they waited for failed, each took the lock in turn and ran the same failing
    build again: *N* processes, *N* builds back to back, and the later ones
    out of lock wait before their own turn came."""

    @staticmethod
    def _child(tmp_path, lib, mode, timeout=None):
        import os
        import subprocess
        import sys
        from pathlib import Path

        import oasr

        script = tmp_path / "child.py"
        script.write_text(_LOCK_CHILD)
        args = [sys.executable, str(script), str(lib), mode, str(tmp_path / f"{mode}.started")]
        if timeout is not None:
            args.append(str(timeout))
        # The child must import the ``oasr`` under test: a script's own directory
        # goes on ``sys.path``, not the working directory, so without this a
        # worktree's run imports the editable install.
        env = dict(os.environ, PYTHONPATH=str(Path(oasr.__file__).resolve().parents[1]))
        return subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
        )

    @staticmethod
    def _wait_for(path, proc):
        import time

        deadline = time.monotonic() + 60
        while not path.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the holder never started building"
            time.sleep(0.02)

    def _attempts(self, lib):
        p = lib.with_name(lib.name + ".attempts")
        return len(p.read_text()) if p.exists() else 0

    def test_a_waiter_raises_the_failure_it_waited_for(self, tmp_path):
        lib = tmp_path / "jit" / "probe" / "k" / "probe.so"
        holder = self._child(tmp_path, lib, "slow_fail")
        self._wait_for(tmp_path / "slow_fail.started", holder)
        waiter = self._child(tmp_path, lib, "fast_fail")
        w_out, w_err = waiter.communicate(timeout=120)
        h_out, _ = holder.communicate(timeout=120)
        assert h_out.startswith("RuntimeError: Ninja build failed"), h_out
        assert w_out.startswith("JitBuildError: the build of"), (w_out, w_err)
        assert self._attempts(lib) == 1, "the waiter built again"
        assert "waiting" in w_err and f"pid {holder.pid}" in w_err, w_err

    def test_a_process_arriving_after_the_failure_builds_again(self, tmp_path):
        """The record is for the processes that waited, not a refusal for ever."""
        lib = tmp_path / "jit" / "probe" / "k" / "probe.so"
        first = self._child(tmp_path, lib, "fast_fail")
        assert first.communicate(timeout=120)[0].startswith("RuntimeError")
        later = self._child(tmp_path, lib, "fast_fail")
        assert later.communicate(timeout=120)[0].startswith("RuntimeError")
        assert self._attempts(lib) == 2

    def test_giving_up_on_the_lock_names_the_holder(self, tmp_path):
        lib = tmp_path / "jit" / "probe" / "k" / "probe.so"
        holder = self._child(tmp_path, lib, "slow_hold")
        try:
            self._wait_for(tmp_path / "slow_hold.started", holder)
            waiter = self._child(tmp_path, lib, "fast_fail", timeout=0.5)
            out = waiter.communicate(timeout=120)[0]
            assert out.startswith("JitBuildLockTimeout: gave up after"), out
            assert f"pid {holder.pid}" in out, out
        finally:
            holder.kill()
            holder.wait()


# ---------------------------------------------------------------------------
# Pruning the cache (audit G18)
# ---------------------------------------------------------------------------


class TestPruneCache:
    """Nothing ever removed a key: every header edit, flag or toolchain change
    left the previous build behind, and so did every one-off module.  One cache
    measured 17 GiB in 2369 keys across 75 modules."""

    DAY = 86400.0

    @pytest.fixture
    def cache(self, monkeypatch, tmp_path):
        import os
        import time

        import oasr.jit.core as core

        root = tmp_path / "jit"
        monkeypatch.setattr(core.env, "OASR_JIT_DIR", root)
        now = time.time()

        def key(module, name, *, built_days, used_days=None, size=1000):
            d = root / module / name
            d.mkdir(parents=True)
            lib = d / f"{module}.so"
            lib.write_bytes(b"\0" * size)
            stamp = now - built_days * self.DAY
            os.utime(lib, (stamp, stamp))
            if used_days is not None:
                used = d / core._LAST_USED
                used.touch()
                t = now - used_days * self.DAY
                os.utime(used, (t, t))
            os.utime(d, (stamp, stamp))
            return d

        return key

    def test_old_keys_go_and_each_module_keeps_its_newest(self, cache):
        from oasr.jit.core import prune_cache

        old = cache("gemm", "a", built_days=90)
        older = cache("gemm", "b", built_days=120)
        newest = cache("gemm", "c", built_days=60)
        lone = cache("norm", "a", built_days=400)
        report = prune_cache(unused_days=30)
        assert {p for p, _, _ in report.removed} == {old, older}
        assert newest.exists() and lone.exists() and not old.exists() and not older.exists()
        assert report.keys == 4 and report.freed_bytes == 2000

    def test_a_key_loaded_recently_is_kept_however_old_its_build(self, cache):
        from oasr.jit.core import prune_cache

        cache("gemm", "new", built_days=1)
        stamped = cache("gemm", "stamped", built_days=200, used_days=2)
        prune_cache(unused_days=30)
        assert stamped.exists()

    def test_a_dry_run_reports_and_removes_nothing(self, cache):
        from oasr.jit.core import prune_cache

        cache("gemm", "a", built_days=90)
        old = cache("gemm", "b", built_days=120)
        report = prune_cache(unused_days=30, dry_run=True)
        assert [p for p, _, _ in report.removed] == [old] and old.exists()

    def test_looking_at_a_key_does_not_make_it_look_used(self, cache):
        """A lock probe that created the lock file moved the key's mtime, so a
        dry run made the real prune that followed keep everything it listed."""
        from oasr.jit.core import prune_cache

        cache("gemm", "a", built_days=1)
        old = cache("gemm", "b", built_days=90)
        before = old.stat().st_mtime
        prune_cache(unused_days=30, dry_run=True)
        assert old.stat().st_mtime == before
        assert not list(old.glob("*.lock"))

    def test_a_file_written_into_an_old_key_does_not_revive_it(self, cache):
        """The directory's own mtime is not a use: any file created in it moves it."""
        from oasr.jit.core import prune_cache

        cache("gemm", "a", built_days=1)
        old = cache("gemm", "b", built_days=90)
        (old / "gemm.so.lock").touch()  # what an older filelock left behind
        prune_cache(unused_days=30)
        assert not old.exists()

    def test_keep_zero_lets_a_whole_module_go(self, cache):
        from oasr.jit.core import prune_cache

        lone = cache("transducer_phases_v2", "a", built_days=400)
        prune_cache(unused_days=30, keep=0)
        assert not lone.exists()

    def test_a_key_whose_build_holds_the_lock_is_left_alone(self, cache, tmp_path):
        import os
        import subprocess
        import sys

        from oasr.jit.core import prune_cache

        cache("gemm", "a", built_days=1)
        busy = cache("gemm", "b", built_days=90)
        hold = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys, time, filelock\n"
                "l = filelock.FileLock(sys.argv[1]); l.acquire(); print('held', flush=True)\n"
                "time.sleep(60)",
                str(busy / "gemm.so.lock"),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert hold.stdout.readline().strip() == "held"
            # Taking the lock created a file in the key, which moved its mtime.
            stamp = (busy / "gemm.so").stat().st_mtime
            os.utime(busy, (stamp, stamp))
            report = prune_cache(unused_days=30)
            assert report.in_use == [busy] and busy.exists()
        finally:
            hold.kill()
            hold.wait()

    def test_a_load_stamps_its_key(self, monkeypatch, tmp_path):
        """The stamp is what tells a prune that an old build is still in use."""
        import importlib
        import shutil
        import sys
        import types

        import oasr.jit.core as core
        import oasr.jit.errors as errors

        monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path / "jit")
        monkeypatch.setattr(errors, "_registered", True)
        src = tmp_path / "probe.cu"
        src.write_text("// probe\n")
        spec = core.JitSpec(name="g18_stamp", sources=[src])
        lib = spec._get_lib_path()
        lib.parent.mkdir(parents=True)
        # Any complete ELF library stands in; the load itself is stubbed.  A
        # standalone CPython (python-build-standalone, the CI image's) links the
        # stdlib extensions in, so none of them has a file: torch's is the one
        # a test environment always has.
        elf = next(
            m.__file__
            for m in map(
                importlib.import_module, ("_json", "_ctypes", "_socket", "select", "torch._C")
            )
            if (getattr(m, "__file__", None) or "").endswith(".so")
        )
        shutil.copy(elf, lib)
        monkeypatch.setitem(
            sys.modules, "tvm_ffi", types.SimpleNamespace(load_module=lambda path: "module")
        )
        assert spec.build_and_load() == "module"
        assert (lib.parent / core._LAST_USED).exists()

    def test_the_cli_prunes(self, cache, capsys):
        from oasr.cli import main

        cache("gemm", "a", built_days=1)
        old = cache("gemm", "b", built_days=90)
        assert main(["jit", "prune", "--dry-run"]) == 0
        assert old.exists() and "would remove 1 keys" in capsys.readouterr().out
        assert main(["jit", "prune", "--unused-days", "30"]) == 0
        assert not old.exists() and "removed 1 keys" in capsys.readouterr().out


class TestCudnnComesFromTheWheel:
    """``_torch_cudnn_paths`` finds the cuDNN wheel through a *namespace* ``nvidia``.

    A plain ``pip install torch`` leaves ``site-packages/nvidia/`` as a directory
    the cuDNN, cuBLAS, ... wheels share with no ``__init__.py``, so the package
    has a ``__path__`` and no ``__file__``.  Reading ``__file__`` found cuDNN only
    where an unrelated wheel happened to ship that file, and ``cudnn_conv2d``
    failed to build everywhere else (seen on a fresh CUDA 13 CI image).
    """

    @staticmethod
    def _namespace(monkeypatch, *dirs):
        import sys
        import types

        ns = types.ModuleType("nvidia")
        ns.__path__ = [str(d) for d in dirs]
        assert not hasattr(ns, "__file__")
        monkeypatch.setitem(sys.modules, "nvidia", ns)

    @staticmethod
    def _wheel(base):
        root = base / "nvidia" / "cudnn"
        (root / "include").mkdir(parents=True)
        (root / "include" / "cudnn.h").write_text("")
        (root / "lib").mkdir()
        (root / "lib" / "libcudnn.so.9").write_text("")
        return root.resolve()

    def test_a_namespace_package_is_searched(self, tmp_path, monkeypatch):
        from oasr.jit.conv import _torch_cudnn_paths

        root = self._wheel(tmp_path)
        self._namespace(monkeypatch, tmp_path / "nvidia")
        assert _torch_cudnn_paths() == (root / "include", root / "lib" / "libcudnn.so.9")

    def test_the_entry_that_holds_cudnn_wins(self, tmp_path, monkeypatch):
        from oasr.jit.conv import _torch_cudnn_paths

        (tmp_path / "other" / "nvidia" / "cublas").mkdir(parents=True)
        root = self._wheel(tmp_path / "site")
        self._namespace(monkeypatch, tmp_path / "other" / "nvidia", tmp_path / "site" / "nvidia")
        assert _torch_cudnn_paths()[0] == root / "include"

    def test_no_wheel_leaves_the_system_cudnn(self, tmp_path, monkeypatch):
        from oasr.jit.conv import _torch_cudnn_paths

        self._namespace(monkeypatch, tmp_path / "nvidia")
        assert _torch_cudnn_paths() == (None, None)
