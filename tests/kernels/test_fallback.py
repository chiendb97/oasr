# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A backend that cannot be had gives way to the next one, and says so.

``oasr.jit.fallback`` is one rule: a kernel family's best backend is passed
over only when it *cannot be had in this process* -- nothing precompiled
matches and ``OASR_DISABLE_JIT`` forbids compiling.  The next backend is a real
kernel computing the same function, every step is recorded, and a backend that
*fails* is never stepped past.  These tests hold each half of that, and the
live case: a process that may not compile, given only portable modules, still
computes -- and is told what it lost.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from oasr.jit import core, fallback, portable
from oasr.jit.errors import JitBuildError, JitDisabledError


@pytest.fixture(autouse=True)
def _clean_record():
    fallback.forget()
    yield
    fallback.forget()


class _Spec:
    """A module spec that loads, refuses, or breaks."""

    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, 0

    def build_and_load(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


class _Module:
    def __init__(self, **functions):
        self.__dict__.update(functions)


def _refusal(name="gemm"):
    return JitDisabledError(
        f"kernel module {name!r} is not precompiled for this device (120a), and "
        "OASR_DISABLE_JIT forbids compiling it.\nNo precompiled provider was found."
    )


class TestWhatCountsAsUnavailable:
    def test_only_a_module_that_may_not_be_compiled(self):
        assert fallback.unavailable(_refusal()).startswith("kernel module 'gemm'")
        # A compile that failed, a launch that failed, a missing symbol: defects.
        assert fallback.unavailable(JitBuildError("nvcc: error")) is None
        assert fallback.unavailable(RuntimeError("CUDA error: illegal address")) is None
        assert fallback.unavailable(AttributeError("gemm_sm120_...")) is None

    def test_the_reason_is_one_line(self):
        """The provider listing belongs to the error raised when nothing is left."""
        assert "\n" not in fallback.unavailable(_refusal())


class TestAModuleAndItsPortableStandIn:
    def test_the_pinned_module_is_used_when_it_can_be_had(self, monkeypatch):
        monkeypatch.setattr(fallback, "portable_stand_in", lambda family: pytest.fail("asked"))
        pinned = object()
        assert fallback.load_module("gemm", _Spec(pinned), portable="gemm") is pinned
        assert fallback.fallbacks() == []

    def test_the_portable_module_stands_in_and_is_recorded(self, monkeypatch, caplog):
        stand_in = _Module(gemm=lambda *a: "portable")
        monkeypatch.setattr(fallback, "portable_stand_in", lambda family: stand_in)
        with caplog.at_level(logging.WARNING, logger="oasr.jit"):
            module = fallback.load_module("gemm", _Spec(error=_refusal()), portable="gemm")
        assert module is stand_in
        (entry,) = fallback.fallbacks()
        assert (entry.family, entry.chosen) == ("gemm", "the portable module")
        assert entry.skipped[0][0] == "the pinned module" and "gemm" in entry.skipped[0][1]
        assert entry.note == fallback.PORTABLE_NOTE
        assert "using the portable module" in caplog.text and "'gemm'" in caplog.text

    def test_it_is_said_once(self, monkeypatch, caplog):
        monkeypatch.setattr(fallback, "portable_stand_in", lambda family: _Module())
        with caplog.at_level(logging.WARNING, logger="oasr.jit"):
            for _ in range(3):
                fallback.load_module("gemm", _Spec(error=_refusal()), portable="gemm")
        assert caplog.text.count("using the portable module") == 1

    def test_a_lane_that_steps_down_per_call_does_not_log_per_call(self, caplog):
        """Each missing specialization names itself in its reason; the log is
        keyed on which backends were passed over, or it would run at request rate."""
        with caplog.at_level(logging.WARNING, logger="oasr.jit"):
            for kernel in ("fmha_d64_h4", "fmha_d64_h8", "fmha_d64_h4"):
                fallback.record("attention", "cxx", [("cute", f"kernel module {kernel!r} ...")])
        assert caplog.text.count("kernel family 'attention'") == 1
        # The record still holds the latest reason.
        assert "fmha_d64_h4" in fallback.fallbacks()[0].skipped[0][1]
        # Another lane behind it is another thing to say.
        with caplog.at_level(logging.WARNING, logger="oasr.jit"):
            fallback.record("attention", "sdpa", [("cute", "x"), ("cxx", "y")])
        assert caplog.text.count("kernel family 'attention'") == 2

    @pytest.mark.parametrize(
        "error",
        [JitBuildError("nvcc exited 1"), RuntimeError("CUDA error"), OSError("disk full")],
    )
    def test_a_module_that_failed_is_never_stepped_past(self, monkeypatch, error):
        """A defect behind a stand-in is a slowdown and a green test run."""
        monkeypatch.setattr(fallback, "portable_stand_in", lambda family: pytest.fail("asked"))
        with pytest.raises(type(error)):
            fallback.load_module("gemm", _Spec(error=error), portable="gemm")
        assert fallback.fallbacks() == []

    def test_a_family_without_a_stand_in_keeps_its_error(self):
        with pytest.raises(JitDisabledError, match="kernel module 'bmm'"):
            fallback.load_module("bmm", _Spec(error=_refusal("bmm")))

    def test_when_neither_can_be_had_the_error_names_both(self, monkeypatch):
        def missing(family):
            raise _refusal("gemm_portable")

        monkeypatch.setattr(fallback, "portable_stand_in", missing)
        with pytest.raises(JitDisabledError) as caught:
            fallback.load_module("gemm", _Spec(error=_refusal()), portable="gemm")
        text = str(caught.value)
        assert "kernel module 'gemm'" in text and "portable stand-in cannot be had" in text
        assert "kernel module 'gemm_portable'" in text
        assert fallback.fallbacks() == []


class TestAPortableModuleUnderAPinnedModulesNames:
    def test_every_variant_name_is_the_operations_one_launcher(self):
        module = _Module(gemm=object(), gemm_activation=object(), diagnostics=object())
        seen = fallback.PortableVariants(module, {"gemm_": "gemm"})
        assert seen.gemm_sm120_b64x64x64_w32x32x64_s3 is module.gemm
        assert seen.gemm_sm120_b128x128x64_w64x64x64_s3_spk4 is module.gemm
        assert seen.gemm_sm120_b64x64x64_w32x32x64_s3_activation is module.gemm_activation
        assert seen.diagnostics is module.diagnostics

    def test_a_split_k_count_is_not_passed_to_a_kernel_that_does_not_split(self):
        """A tuning entry names a split-K variant *and its count*; the default
        configuration refuses a count above one ("GemmActivation kernel failed:
        unknown error" on a one-row GEMM, the first shape a table splits)."""
        seen_args = []
        module = _Module(gemm=lambda *a: seen_args.append(a))
        seen = fallback.PortableVariants(module, {"gemm_": "gemm"}, one_slice=True)
        seen.gemm_sm120_b32x64x64_w16x32x64_s3_spk16("out", "A", "B", None, 16)
        assert seen_args == [("out", "A", "B", None, 1)]
        # One callable per operation, whatever variant name asked for it.
        assert (
            seen.gemm_sm120_b32x64x64_w16x32x64_s3_spk16 is seen.gemm_sm120_b64x64x64_w32x32x64_s3
        )
        # A family with no such argument is handed its launcher as it is.
        plain = fallback.PortableVariants(module, {"gemm_": "gemm"})
        assert plain.gemm_anything is module.gemm

    def test_a_name_the_module_lacks_is_still_missing(self):
        seen = fallback.PortableVariants(_Module(gemm=object()), {"gemm_": "gemm"})
        assert getattr(seen, "workspace_cache_stats", None) is None

    def test_an_operation_with_no_portable_build_is_refused_by_name(self):
        seen = fallback.PortableVariants(
            _Module(conv2d=object()),
            {"conv2d_": "conv2d"},
            refused={"conv1d_": "the Conv1d launchers of this kernel have no portable build"},
        )
        assert seen.conv2d_sm120_b128x128x64_w64x64x64_s3 is not None
        with pytest.raises(JitDisabledError, match="Conv1d launchers.*no portable build"):
            _ = seen.conv1d_sm120_b128x128x64_w64x64x64_s3


class TestLanesFastestFirst:
    def test_the_first_lane_that_can_be_had_is_taken(self):
        def cxx():
            raise _refusal("fmha_cxx")

        lane, kernel = fallback.step_down("attention", [("cxx", cxx), ("cute", lambda: "k")])
        assert (lane, kernel) == ("cute", "k")
        (entry,) = fallback.fallbacks()
        assert entry.chosen == "cute" and entry.skipped[0][0] == "cxx"

    def test_the_best_lane_leaves_no_record(self):
        assert fallback.step_down("attention", [("cxx", lambda: 1)]) == ("cxx", 1)
        assert fallback.fallbacks() == []

    def test_a_lane_that_broke_is_not_passed_over(self):
        def broken():
            raise RuntimeError("the kernel did not launch")

        with pytest.raises(RuntimeError, match="did not launch"):
            fallback.step_down("attention", [("cxx", broken), ("cute", lambda: 1)])

    def test_with_nothing_left_the_last_path_is_recorded(self):
        def gone():
            raise _refusal()

        result = fallback.step_down("gated_mlp", [("cxx", gone), ("cute", gone)], last="two GEMMs")
        assert result == (None, None)
        (entry,) = fallback.fallbacks()
        assert entry.chosen == "two GEMMs" and [n for n, _ in entry.skipped] == ["cxx", "cute"]

    def test_with_no_last_path_the_error_carries_every_reason(self):
        def gone(name):
            def getter():
                raise _refusal(name)

            return getter

        with pytest.raises(JitDisabledError) as caught:
            fallback.step_down("x", [("cxx", gone("a")), ("cute", gone("b"))])
        assert "kernel module 'b'" in str(caught.value) and "cxx: kernel module 'a'" in str(
            caught.value
        )

    def test_the_report_names_what_serves_and_what_did_not(self):
        fallback.record("gemm", "the portable module", [("the pinned module", "why")], "a note")
        assert fallback.format_report() == (
            "gemm: the portable module (a note) -- instead of the pinned module: why"
        )


class TestARefusalIsRemembered:
    """The module getters above a refusal are ``functools.cache``-wrapped, which
    remembers no exception: without a memo each call re-hashed the headers and
    walked the providers to be refused again."""

    def test_the_second_refusal_does_not_look_again(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        monkeypatch.setenv("OASR_JIT_DIR", str(tmp_path))
        monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path)
        core.forget_failed_builds()
        source = tmp_path / "k.cu"
        source.write_text("// nothing\n")
        spec = core.JitSpec("refused_module", [source], ["-gencode=arch=compute_80,code=sm_80"])
        with pytest.raises(JitDisabledError):
            spec.build_and_load()
        monkeypatch.setattr(spec, "try_load", lambda headers=None: pytest.fail("looked again"))
        with pytest.raises(JitDisabledError, match="refused_module"):
            spec.build_and_load()
        # ...until something that could change the answer happens.
        core.forget_failed_builds()
        monkeypatch.setattr(spec, "try_load", lambda headers=None: "found")
        assert spec.build_and_load() == "found"

    def test_it_is_only_consulted_while_compiling_is_forbidden(self, tmp_path, monkeypatch):
        monkeypatch.setitem(core._UNAVAILABLE, "m", "refused earlier")
        monkeypatch.delenv("OASR_DISABLE_JIT", raising=False)
        source = tmp_path / "k.cu"
        source.write_text("// nothing\n")
        spec = core.JitSpec("m", [source], ["-gencode=arch=compute_80,code=sm_80"])
        monkeypatch.setattr(spec, "try_load", lambda headers=None: "loaded")
        assert spec.build_and_load() == "loaded"


def _run(program, env, timeout=1800):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=timeout,
    )


@pytest.mark.cuda
class TestAProcessThatMayNotCompileRunsOnPortableModules:
    """A provider that holds the portable modules and nothing else.

    The image built for several GPU generations at once: no pinned, tuned
    module for any of them.  Every family with a portable build computes, with
    the answer the tuned build would give; one without says what is missing.
    """

    FAMILIES = ("gemm", "gemm_log_softmax", "group_gemm", "recurrent", "conv2d")

    @pytest.fixture(scope="class")
    def provider(self, tmp_path_factory):
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        out = tmp_path_factory.mktemp("portable-only")
        command = [sys.executable, "-m", "oasr.aot", "--out-dir", str(out), "--no-pinned"]
        for family in self.FAMILIES:
            command += ["--module", portable.module_name(family)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        return out

    def test_gemm_computes_on_the_stand_in_and_the_record_says_so(self, provider, tmp_path):
        done = _run(
            """
            import json
            import torch
            import torch.nn.functional as F
            import oasr
            from oasr.jit import fallback

            g = torch.Generator(device="cuda").manual_seed(0)
            for dtype in (torch.float16, torch.bfloat16):
                for rows in (1, 40, 700):
                    x = torch.randn(rows, 256, device="cuda", dtype=dtype, generator=g)
                    w = torch.randn(192, 256, device="cuda", dtype=dtype, generator=g) / 16
                    b = torch.randn(192, device="cuda", dtype=dtype, generator=g)
                    y = oasr.gemm(x, w, b)
                    ref = F.linear(x.float(), w.float(), b.float())
                    assert torch.allclose(y.float(), ref, atol=0.06, rtol=0.03), (dtype, rows)
                    z = oasr.gemm_activation(x, w, b, activation_type=oasr.ACTIVATION_RELU)
                    assert torch.allclose(z.float(), ref.relu(), atol=0.06, rtol=0.03)
                    p = oasr.gemm_log_softmax(x, w, b)
                    assert torch.allclose(
                        p.float(), F.log_softmax(ref, dim=-1), atol=0.08, rtol=0.03
                    )
            print("RECORD", json.dumps([[f.family, f.chosen, f.note] for f in fallback.fallbacks()]))
            """,
            {
                "OASR_AOT_DIR": str(provider),
                "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
                "OASR_DISABLE_JIT": "1",
                "OASR_TUNE_USER_DB": "off",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        record = json.loads(done.stdout.split("RECORD ", 1)[1].splitlines()[0])
        assert {family for family, _chosen, _note in record} == {"gemm", "gemm_log_softmax"}
        assert all(chosen == "the portable module" for _f, chosen, _n in record)
        assert "kernel family 'gemm'" in done.stderr and "using the portable module" in done.stderr
        assert not list((tmp_path / "empty-jit").rglob("*.so"))

    def test_the_stand_in_gives_the_bits_the_tuned_default_gives(self, provider, tmp_path):
        """Not "close": on a 2.x architecture the portable module runs the
        batch-invariant default, and so does this process's pinned default."""
        from oasr.functionals import gemm as functional
        from oasr.jit import gemm as jit_gemm

        if not jit_gemm.is_batch_invariant(jit_gemm.GEMM_DEFAULT):
            pytest.skip("a 3.x default is not bit-stable across builds of one tile")
        generator = torch.Generator(device="cuda").manual_seed(7)
        A = torch.randn(333, 384, device="cuda", dtype=torch.float16, generator=generator)
        B = torch.randn(160, 384, device="cuda", dtype=torch.float16, generator=generator) / 20
        C = torch.randn(160, device="cuda", dtype=torch.float16, generator=generator)
        here = torch.empty(333, 160, device="cuda", dtype=torch.float16)
        functional._default_gemm_fn()(here, A, B, C, 1)
        operands = tmp_path / "operands.pt"
        torch.save({"A": A.cpu(), "B": B.cpu(), "C": C.cpu(), "out": here.cpu()}, operands)
        done = _run(
            f"""
            import torch
            from oasr.functionals import gemm as functional

            t = torch.load({str(operands)!r})
            out = torch.empty_like(t["out"]).cuda()
            functional._default_gemm_fn()(out, t["A"].cuda(), t["B"].cuda(), t["C"].cuda(), 1)
            print("SAME", bool(torch.equal(out.cpu(), t["out"])))
            """,
            {
                "OASR_AOT_DIR": str(provider),
                "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
                "OASR_DISABLE_JIT": "1",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        assert "SAME True" in done.stdout

    def test_conv2d_computes_on_the_stand_in_dense_and_grouped(self, provider, tmp_path):
        """The dense variants resolve to the portable launcher under their own
        names; the grouped launchers are the same code in either module."""
        done = _run(
            """
            import json
            import torch
            import torch.nn.functional as F
            import oasr
            from oasr.jit import fallback

            g = torch.Generator(device="cuda").manual_seed(1)
            x = torch.randn(2, 12, 10, 32, device="cuda", dtype=torch.float16, generator=g)
            w = torch.randn(64, 3, 3, 32, device="cuda", dtype=torch.float16, generator=g) * 0.1
            b = torch.randn(64, device="cuda", dtype=torch.float16, generator=g)
            y = oasr.conv2d(x, w, b, pad_h=1, pad_w=1)
            ref = F.conv2d(
                x.permute(0, 3, 1, 2).float(), w.permute(0, 3, 1, 2).float(), b.float(), padding=1
            ).permute(0, 2, 3, 1)
            assert torch.allclose(y.float(), ref, atol=5e-2, rtol=5e-2)
            dw = torch.randn(32, 3, 3, 1, device="cuda", dtype=torch.float16, generator=g) * 0.1
            z = oasr.conv2d(x, dw, None, pad_h=1, pad_w=1, groups=32)
            ref = F.conv2d(
                x.permute(0, 3, 1, 2).float(), dw.permute(0, 3, 1, 2).float(), None, padding=1,
                groups=32,
            ).permute(0, 2, 3, 1)
            assert torch.allclose(z.float(), ref, atol=5e-2, rtol=5e-2)
            print("RECORD", json.dumps([[f.family, f.chosen, f.note] for f in fallback.fallbacks()]))
            """,
            {
                "OASR_AOT_DIR": str(provider),
                "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
                "OASR_DISABLE_JIT": "1",
                "OASR_TUNE_USER_DB": "off",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        record = {f: (c, n) for f, c, n in json.loads(done.stdout.split("RECORD ", 1)[1])}
        assert record["conv2d"] == ("the portable module", fallback.PORTABLE_NOTE)
        # Nothing is given up for the grouped launchers: no tile is chosen in them.
        assert record["grouped_conv2d"] == ("the portable module", "the same kernels")

    def test_a_family_with_no_portable_build_is_an_error_that_names_it(self, provider, tmp_path):
        done = _run(
            """
            import torch
            import oasr
            from oasr.jit.errors import JitDisabledError

            a = torch.randn(2, 8, 64, device="cuda", dtype=torch.float16)
            b = torch.randn(2, 16, 64, device="cuda", dtype=torch.float16)
            try:
                oasr.bmm(a, b)
            except JitDisabledError as exc:
                print("REFUSED", str(exc).splitlines()[0])
            """,
            {
                "OASR_AOT_DIR": str(provider),
                "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
                "OASR_DISABLE_JIT": "1",
                "OASR_TUNE_USER_DB": "off",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        assert "REFUSED kernel module 'bmm' is not precompiled" in done.stdout

    def test_with_the_jit_enabled_nothing_steps_down(self, tmp_path):
        """The stand-in is for a process that may not compile.  One that may gets
        its pinned module, compiled if need be, and the record stays empty."""
        done = _run(
            """
            import torch
            import oasr
            from oasr.jit import fallback

            x = torch.randn(8, 64, device="cuda", dtype=torch.float16)
            w = torch.randn(32, 64, device="cuda", dtype=torch.float16)
            oasr.gemm(x, w)
            print("RECORD", fallback.fallbacks())
            """,
            {"OASR_TUNE_USER_DB": "off"},
        )
        assert done.returncode == 0, done.stderr[-3000:]
        assert "RECORD []" in done.stdout
