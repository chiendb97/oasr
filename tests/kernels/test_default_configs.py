# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""One default GEMM configuration per architecture, read by C++ and by Python.

``include/oasr/gemm/default_configs.inc`` is the table.  The dispatching headers
include it, ``oasr.jit.default_configs`` parses it, and the two used to be two
tables that disagreed (a ``16x128x64`` tile in the headers, ``128x128x64`` in
Python).  These tests hold the three things that keep it one:

* nothing but the table spells a default tile -- no header, no Python literal;
* every line is a configuration the architecture's generator emits, so the
  module that is compiled contains the default it is asked for by name;
* the kernel the header instantiates *is* the one Python names: the portable
  ``gemm`` and the pinned default variant give the same bits.
"""

from __future__ import annotations

import importlib.util
import json
import re

import pytest
import torch
from helpers import REPO_ROOT

from oasr.jit import conv as jit_conv, default_configs, gemm as jit_gemm

ARCHITECTURES = (75, 80, 86, 89, 90, 100, 120)
TABLE = REPO_ROOT / "include" / default_configs.TABLE

#: Headers that pick a configuration per architecture, and the wrapper each must name.
DISPATCHING = {
    "include/oasr/gemm/gemm.cuh": "DefaultGemmConfig",
    "include/oasr/gemm/group_gemm.cuh": "DefaultGemmConfig",
    "include/oasr/gemm/gemm_log_softmax.cuh": "DefaultGemmConfig",
    "include/oasr/conv/conv2d.cuh": "DefaultConv2dConfig",
}


class TestTheTable:
    def test_it_lists_every_architecture_once_for_both_families(self):
        table = default_configs.parse(TABLE.read_text(), str(TABLE))
        for family in ("gemm", "conv2d"):
            assert sorted(sm for f, sm in table if f == family) == list(ARCHITECTURES), family

    def test_the_kernel_generation_is_the_architectures_own(self):
        """sm_90 and sm_100 take a CUTLASS 3.x kernel, everything else mma.sync:
        the headers instantiate the kernel class of that generation around it."""
        for sm in ARCHITECTURES:
            wanted = "wgmma" if sm in (90, 100) else "mma"
            assert default_configs.gemm_default(sm).lane == wanted, sm
            assert default_configs.conv2d_default(sm).lane == wanted, sm

    def test_turing_keeps_the_only_pipeline_depth_its_gemm_has(self):
        """``kernel::DefaultGemm``'s Sm75 tensor-op specialisation is fixed at two
        stages: three is a compile error in a module no CI GPU would have built."""
        assert default_configs.gemm_default(75).fields["stages"] == 2

    @pytest.mark.parametrize(
        "text, message",
        [
            ("OASR_GEMM_DEFAULT_MMA(80, 64, 64, 64, 32, 32, 64)", "takes 8 arguments"),
            ("OASR_GEMM_DEFAULT_MMA(80, 64, 64, 64, 32, 32, 64, kStages)", "integer literals"),
            ("OASR_GEMM_DEFAULT_MMA(80, 64, 64,\n 64, 32, 32, 64, 3)", "not a default-config"),
            ("#define X 1", "not a default-config"),
            (
                "OASR_GEMM_DEFAULT_MMA(80, 64, 64, 64, 32, 32, 64, 3)\n"
                "OASR_GEMM_DEFAULT_MMA(80, 32, 64, 64, 16, 32, 64, 3)",
                "a second gemm default for sm_80",
            ),
        ],
    )
    def test_a_line_python_cannot_read_is_an_error_not_a_guess(self, text, message):
        """C++ sees whatever is written.  A line this parser skipped would be a
        default the two sides disagree on."""
        with pytest.raises(ValueError, match=message):
            default_configs.parse(text)

    def test_comments_and_blank_lines_are_the_only_other_content(self):
        parsed = default_configs.parse(
            "// a note\n\nOASR_CONV2D_DEFAULT_WGMMA(90, 1, 2, 3, 4, 5, 6)\n"
        )
        assert parsed[("conv2d", 90)].fields == {
            "sm": 90,
            "tile_m": 1,
            "tile_n": 2,
            "tile_k": 3,
            "cluster_m": 4,
            "cluster_n": 5,
            "stages": 6,
        }

    def test_an_architecture_without_a_line_is_named(self):
        with pytest.raises(KeyError, match="no default gemm configuration for sm_70"):
            default_configs.gemm_default(70)


class TestNothingElseSpellsADefault:
    @pytest.mark.parametrize("header", sorted(DISPATCHING))
    def test_a_dispatching_header_names_the_table_and_no_tile(self, header):
        text = (REPO_ROOT / header).read_text()
        literal = re.findall(r"using Config\s*=[^;]*<\s*\d+\s*,\s*\d+[^;]*;", text)
        assert not literal, f"{header} spells a tile; name {DISPATCHING[header]}<SM>::type"
        named = {int(sm) for sm in re.findall(DISPATCHING[header] + r"<(\d+)>::type", text)}
        assert named == set(ARCHITECTURES), header

    @pytest.mark.parametrize("sm", ARCHITECTURES)
    def test_pythons_gemm_default_is_the_tables_line(self, sm):
        entry = default_configs.gemm_default(sm)
        config = jit_gemm.default_config_for_sm(sm)
        f = entry.fields
        if entry.lane == "mma":
            assert isinstance(config, jit_gemm.CutlassGemmConfig)
            got = (
                config.block_m,
                config.block_n,
                config.block_k,
                config.warp_m,
                config.warp_n,
                config.warp_k,
                config.kStages,
            )
            assert got == tuple(f[n] for n in default_configs.FIELDS[("gemm", "mma")][1:])
        else:
            assert isinstance(config, jit_gemm.CutlassGemmConfigSm90)
            got = (
                config.tile_m,
                config.tile_n,
                config.tile_k,
                config.cluster_m,
                config.cluster_n,
                config.kSMs,
                config.kStages,
                int(config.pingpong),
            )
            assert got == tuple(f[n] for n in default_configs.FIELDS[("gemm", "wgmma")][1:])
        assert config.kSmVersion == sm

    @pytest.mark.parametrize("sm", ARCHITECTURES)
    def test_pythons_conv2d_default_is_the_tables_line(self, sm):
        entry = default_configs.conv2d_default(sm)
        config = jit_conv.default_conv2d_config_for_sm(sm)
        if entry.lane == "mma":
            assert (config.block_m, config.block_n, config.block_k, config.kStages) == tuple(
                entry.fields[n] for n in ("block_m", "block_n", "block_k", "stages")
            )
        else:
            assert (config.tile_m, config.tile_n, config.tile_k, config.kStages) == tuple(
                entry.fields[n] for n in ("tile_m", "tile_n", "tile_k", "stages")
            )


class TestADefaultIsAKernelThatExists:
    @pytest.mark.parametrize("sm", ARCHITECTURES)
    def test_the_gemm_default_is_a_variant_the_generator_emits(self, sm):
        """The module compiles the generator's variants and the functional API asks
        for the default by name: one outside the set is an ``AttributeError`` on the
        first call no rule covers."""
        emitted = {
            str(getattr(c, "compile_name", c)) for c in jit_gemm.get_all_autotune_configs(sm)
        }
        assert jit_gemm.default_config_for_sm(sm).compile_name in emitted

    @pytest.mark.parametrize("sm", ARCHITECTURES)
    def test_the_conv2d_default_is_a_variant_the_generator_emits(self, sm):
        emitted = {
            str(getattr(c, "compile_name", c)) for c in jit_conv.get_all_conv2d_autotune_configs(sm)
        }
        assert jit_conv.default_conv2d_config_for_sm(sm).compile_name in emitted

    @pytest.mark.parametrize("sm", [sm for sm in ARCHITECTURES if sm not in (90, 100)])
    def test_an_mma_default_computes_a_row_from_that_row_alone(self, sm):
        """What lets a selector fall back to the default without a row's bits
        depending on the batch it arrived in (``is_batch_invariant``)."""
        assert jit_gemm.is_batch_invariant(jit_gemm.default_config_for_sm(sm))

    @pytest.mark.parametrize("sm", [sm for sm in ARCHITECTURES if sm not in (90, 100)])
    def test_an_mma_defaults_epilogue_covers_its_warp(self, sm):
        """A half-precision tensor-op epilogue with ``block_n < 32`` maps half a
        warp's lanes and returns values ~100x off, silently."""
        assert default_configs.gemm_default(sm).fields["block_n"] >= 32


def _selection_tool():
    path = REPO_ROOT / "scripts" / "gemm_default_config.py"
    spec = importlib.util.spec_from_file_location("gemm_default_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(config, M, ms, *, lane="sm80_mma", n=3, **params):
    return {
        "op": "gemm",
        "M": M,
        "N": 256,
        "K": 256,
        "dtype": "bfloat16",
        "config": config,
        "params": {"kind": "cutlass", "lane": lane, **params},
        "median_ms": ms,
        "n": n,
    }


class TestHowADefaultIsChosen:
    """``scripts/gemm_default_config.py``: the ranking a line of the table comes from."""

    @pytest.fixture
    def measurements(self, tmp_path):
        rows = [
            # Measured everywhere, never the best: the steady candidate.
            _row("steady", 16, 1.2),
            _row("steady", 256, 1.2),
            _row("steady", 4096, 1.2),
            # Best where the tuner tried it, never tried where it would lose.
            _row("flattered", 16, 1.0),
            _row("slow", 256, 4.0),
            _row("slow", 4096, 4.0),
            _row("slow", 16, 4.0),
            # Fast, and not a kernel a default may be: it splits K.
            _row("split", 16, 0.5, split_k=4),
            _row("split", 256, 0.5, split_k=4),
            _row("split", 4096, 0.5, split_k=4),
            _row("fastest", 256, 1.0),
            _row("fastest", 4096, 1.0),
        ]
        path = tmp_path / "measurements.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_a_cell_a_candidate_was_not_measured_in_counts_against_it(self, measurements):
        tool = _selection_tool()
        cells, params = tool.read_measurements([measurements])
        ranking = {r["config"]: r for r in tool.rank(cells, params)}
        # On its one measured cell it is second only to the split kernel...
        assert ranking["flattered"]["measured"] < ranking["steady"]["measured"]
        # ...and filled with each unmeasured cell's slowest it is behind.
        assert ranking["flattered"]["score"] > ranking["steady"]["score"]
        assert ranking["flattered"]["coverage"] == pytest.approx(1 / 3)

    def test_a_kernel_that_splits_k_is_not_a_candidate(self, measurements):
        tool = _selection_tool()
        cells, params = tool.read_measurements([measurements])
        names = [r["config"] for r in tool.rank(cells, params)]
        assert "split" not in names and names[0] in ("steady", "fastest")

    def test_the_reference_is_the_best_kernel_of_any_kind(self, measurements):
        """Slowdowns are against the cell's fastest kernel, the split one included,
        so a score does not move with the candidate set."""
        tool = _selection_tool()
        cells, params = tool.read_measurements([measurements])
        steady = next(r for r in tool.rank(cells, params) if r["config"] == "steady")
        assert steady["measured"] == pytest.approx(1.2 / 0.5)

    def test_a_later_better_sampled_row_replaces_the_screening_one(self, tmp_path):
        tool = _selection_tool()
        path = tmp_path / "m.jsonl"
        rows = [_row("a", 16, 9.0, n=3), _row("a", 16, 1.0, n=9)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        cells, _params = tool.read_measurements([path])
        assert list(cells.values()) == [{"a": 1.0}]

    def test_an_architectures_own_generation_is_the_lane_ranked(self):
        tool = _selection_tool()
        mixed = {"a": {"lane": "sm80_mma"}, "b": {"lane": "sm90_wgmma"}, "c": {"lane": "sm80_mma"}}
        assert tool.native_lane(mixed) == "sm90_wgmma"
        assert tool.native_lane({"a": {"lane": "sm80_mma"}}) == "sm80_mma"


@pytest.mark.cuda
class TestTheHeaderAndPythonAreOneKernel:
    """Compiled, not read: the portable launcher runs the header's default, the
    pinned module's default variant is the one Python names, and on an
    architecture whose default is batch-invariant they give the same bits."""

    @pytest.fixture(autouse=True)
    def _cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("rows", [1, 37, 512])
    def test_the_portable_gemm_is_the_pinned_default_variant_bit_for_bit(self, dtype, rows):
        from oasr.functionals import gemm as functional
        from oasr.jit import portable

        if not jit_gemm.is_batch_invariant(jit_gemm.GEMM_DEFAULT):
            pytest.skip("a 3.x default is not bit-stable across builds of one tile")
        generator = torch.Generator(device="cuda").manual_seed(rows)
        A = torch.randn(rows, 256, device="cuda", dtype=dtype, generator=generator)
        B = torch.randn(96, 256, device="cuda", dtype=dtype, generator=generator) / 16
        C = torch.randn(96, device="cuda", dtype=dtype, generator=generator)
        pinned = torch.empty(rows, 96, device="cuda", dtype=dtype)
        header = torch.empty_like(pinned)
        functional._default_gemm_fn()(pinned, A, B, C, 1)
        portable.load("gemm").gemm(header, A, B, C, 1)
        assert torch.equal(pinned, header)
        reference = torch.addmm(C.float(), A.float(), B.float().t())
        assert torch.allclose(pinned.float(), reference, atol=0.05, rtol=0.02)
