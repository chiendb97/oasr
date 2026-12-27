# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Ahead-of-time kernels: the precompiled-module lookup, the JIT switch, and the portable build.

Three things, in the order a module meets them.

* **Which architectures.**  The driver is asked without creating a CUDA context,
  and a list of architectures means a portable or an ahead-of-time build.
* **Where a module comes from.**  A precompiled provider's copy when it is the
  module this process would build, else the JIT cache, else a compile -- and
  with ``OASR_DISABLE_JIT`` an error that names the module instead of a compile.
* **The portable build** -- the header-level AOT mode: the dispatching launchers
  compiled without ``OASR_TARGET_SM``, choosing their architecture at run time.
  Nothing on the serving path builds them, so these tests are what keeps that
  mode compiling and correct.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from helpers import REPO_ROOT

from oasr import compilation_context as cc
from oasr.compilation_context import CompilationContext
from oasr.jit import artifacts, core, portable
from oasr.jit.errors import JitBuildError, JitDisabledError

A100 = (8, 0)
H100 = (9, 0)
RTX5090 = (12, 0)


def _host(*caps):
    """A host's GPUs as ``nvidia-smi`` lists them: PCI order, ``GPU-<n>...`` UUIDs."""
    return tuple((i, f"GPU-{i}{i}{i}{i}-aaaa", cap) for i, cap in enumerate(caps))


class TestWhichDeviceWithoutACudaContext:
    """What ``nvidia-smi`` can say about the visible devices, and where it has to stop."""

    def test_one_kind_of_gpu_is_known_whatever_is_visible(self):
        gpus = _host(RTX5090, RTX5090)
        assert cc.resolve_visible(gpus, visible=None, order="") == (
            [RTX5090, RTX5090],
            True,
        )
        assert cc.resolve_visible(gpus, visible="1", order="") == (
            [RTX5090],
            True,
        )

    def test_mixed_gpus_are_a_set_until_their_cuda_order_is_known(self):
        """CUDA enumerates fastest first unless told otherwise: ordinal 0 is not PCI 0."""
        gpus = _host(A100, H100)
        caps, ordered = cc.resolve_visible(gpus, visible=None, order="")
        assert (sorted(caps), ordered) == ([A100, H100], False)
        # An ordinal in that unknown order could be either GPU.
        assert cc.resolve_visible(gpus, visible="1", order="") is None
        # In PCI order an index is the driver's own.
        assert cc.resolve_visible(gpus, visible="1,0", order="PCI_BUS_ID") == (
            [H100, A100],
            True,
        )

    def test_a_uuid_names_its_gpu_in_any_order(self):
        gpus = _host(A100, H100)
        assert cc.resolve_visible(gpus, visible="GPU-1111-aaaa", order="") == (
            [H100],
            True,
        )
        assert cc.resolve_visible(gpus, visible="GPU-1,GPU-0", order="") == (
            [H100, A100],
            True,
        )

    def test_what_cannot_be_resolved_is_not_guessed(self):
        gpus = _host(A100, H100)
        # An unknown UUID (a MIG device), or a prefix two GPUs share.
        assert cc.resolve_visible(gpus, visible="MIG-1234", order="") is None
        assert cc.resolve_visible(gpus, visible="GPU-", order="") is None
        # No driver answer at all.
        assert cc.resolve_visible(None, visible=None, order="") is None

    def test_the_visible_list_ends_where_cuda_stops_reading_it(self):
        gpus = _host(A100, A100, A100)
        assert cc.resolve_visible(gpus, visible="0,,2", order="")[0] == [A100]
        assert cc.resolve_visible(gpus, visible="1,7,0", order="")[0] == [A100]
        assert cc.resolve_visible(gpus, visible="", order="")[0] == []

    def test_the_driver_is_asked_once_and_its_silence_is_an_answer(self, monkeypatch):
        calls = []

        def smi(*args, **kwargs):
            calls.append(args)
            return "0, GPU-aaaa, 12.0\n1, GPU-bbbb, 9.0\n"

        monkeypatch.setattr(cc.subprocess, "check_output", smi)
        cc.forget_host_gpus()
        try:
            assert cc.host_gpus() == ((0, "GPU-aaaa", (12, 0)), (1, "GPU-bbbb", (9, 0)))
            assert cc.host_gpus() is cc.host_gpus() and len(calls) == 1

            def absent(*args, **kwargs):
                raise FileNotFoundError("nvidia-smi")

            monkeypatch.setattr(cc.subprocess, "check_output", absent)
            cc.forget_host_gpus()
            assert cc.host_gpus() is None
        finally:
            cc.forget_host_gpus()

    @pytest.mark.cuda
    def test_importing_the_package_creates_no_cuda_context(self):
        """A client, a forking loader and a framework that picks its own device all import us."""
        program = textwrap.dedent("""
            import torch
            import oasr, oasr.engine, oasr.layers, oasr.models
            from oasr.jit.core import _get_target_sm
            assert _get_target_sm() >= 75
            print("initialized:", torch.cuda.is_initialized())
        """)
        done = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, timeout=300
        )
        assert done.returncode == 0, done.stderr[-2000:]
        assert "initialized: False" in done.stdout, done.stdout


class TestTheArchitectureList:
    """``OASR_CUDA_ARCH_LIST`` as a list: the targets of a portable or ahead-of-time build."""

    def test_each_entry_becomes_the_target_this_package_builds_it_for(self):
        ctx = CompilationContext("8.0 9.0, 10.0  12.0a")
        # Hopper needs its arch-specific target, Blackwell its family one.
        assert ctx.gencode_targets() == ["80", "90a", "100f", "120a"]
        assert ctx.get_nvcc_flags_list()[1] == "-gencode=arch=compute_90a,code=sm_90a"
        assert ctx.get_sm_list() == [80, 90, 100, 120]

    def test_a_suffix_that_was_written_is_kept(self):
        assert CompilationContext("10.0a 12.1a").gencode_targets() == ["100a", "121a"]

    def test_a_kernel_keeps_the_generations_it_supports(self):
        ctx = CompilationContext("8.0 9.0a 10.0f")
        assert ctx.gencode_targets(supported_major_versions=[9, 10]) == ["90a", "100f"]
        with pytest.raises(RuntimeError, match="No supported CUDA architectures"):
            ctx.get_nvcc_flags_list(supported_major_versions=[12])

    def test_a_list_is_not_a_jit_target(self, monkeypatch):
        """Two entries cannot mean "the device": a pinned module is built for one."""
        monkeypatch.setenv("OASR_CUDA_ARCH_LIST", "8.0 9.0a")
        assert core._arch_from_env() is None
        monkeypatch.setenv("OASR_CUDA_ARCH_LIST", "9.0a")
        assert core._arch_from_env() == (9, 0)


def _spec(tmp_path, text="// kernel\n", flags=("-DOASR_TARGET_SM=90", "-O3"), target="90a"):
    source = tmp_path / "probe.cu"
    source.write_text(text)
    gencode = [f"-gencode=arch=compute_{target},code=sm_{target}"] if target else []
    return core.JitSpec("probe", [source], extra_cuda_cflags=list(flags) + gencode)


class TestTheSourceKey:
    """What a precompiled module is recognised by: its sources and flags, not its toolchain."""

    def test_it_follows_the_source_the_flags_and_the_name(self, tmp_path):
        key = _spec(tmp_path).source_key()
        assert _spec(tmp_path).source_key() == key
        assert _spec(tmp_path, text="// another kernel\n").source_key() != key
        assert _spec(tmp_path, flags=("-DOASR_TARGET_SM=100", "-O3")).source_key() != key
        other = _spec(tmp_path)
        other.name = "another"
        assert other.source_key() != key

    def test_it_does_not_follow_the_architectures(self, tmp_path):
        """They are matched apart: a binary built for more serves a process needing fewer."""
        assert (
            _spec(tmp_path, target="90a").source_key()
            == _spec(tmp_path, target="120a").source_key()
        )
        assert _spec(tmp_path, target="90a").gencode_targets() == ("90a",)

    def test_it_asks_no_compiler(self, tmp_path, monkeypatch):
        """A machine with no CUDA toolkit computes the key the build machine wrote."""
        key = _spec(tmp_path).source_key()

        def no_toolchain(*args, **kwargs):
            raise AssertionError("the source key ran a tool")

        monkeypatch.setattr(core, "build_identity", no_toolchain)
        monkeypatch.setattr(core, "_nvcc_identity", no_toolchain)
        monkeypatch.setattr(subprocess, "check_output", no_toolchain)
        assert _spec(tmp_path).source_key() == key

    def test_a_header_edit_changes_it(self, tmp_path, monkeypatch):
        include = tmp_path / "include"
        include.mkdir()
        (include / "kernel.h").write_text("// one\n")
        monkeypatch.setattr(core, "_PROJECT_HEADER_ROOTS", ((include, (".h",)),))
        before = _spec(tmp_path).source_key()
        (include / "kernel.h").write_text("// two\n")
        assert _spec(tmp_path).source_key() != before

    def test_several_targets_are_read_back_in_order(self, tmp_path):
        spec = core.JitSpec(
            "fat",
            [tmp_path / "x.cu"],
            extra_cuda_cflags=CompilationContext("12.0a 8.0 9.0a").get_nvcc_flags_list(),
        )
        assert spec.gencode_targets() == ("80", "90a", "120a")


def _provider(root, label, spec, *, gencode=None, key=None, tvm_ffi=None, write_library=True):
    """A provider directory holding one (fake) precompiled copy of *spec*."""
    root.mkdir(parents=True, exist_ok=True)
    library = root / spec.name / f"{spec.name}.so"
    if write_library:
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b"not really a library")
    module = artifacts.AotModule(
        name=spec.name,
        key=key or spec.source_key(),
        gencode=tuple(gencode or spec.gencode_targets()),
        path=library,
    )
    artifacts.write_manifest(
        root,
        label,
        [module],
        oasr_version="0.0.0",
        tvm_ffi_version=artifacts._tvm_ffi_version() if tvm_ffi is None else tvm_ffi,
    )
    return root


@pytest.fixture
def aot_dir(tmp_path, monkeypatch):
    """An empty ``OASR_AOT_DIR``, and no provider remembered from before or after."""
    root = tmp_path / "aot"
    root.mkdir()
    monkeypatch.setenv("OASR_AOT_DIR", str(root))
    monkeypatch.setattr(artifacts, "_entry_point_roots", lambda: [])
    artifacts.forget_providers()
    yield root
    artifacts.forget_providers()


class TestAProviderIsLoadedOnlyWhenItIsTheSameModule:
    def test_a_manifest_round_trips_and_can_be_moved(self, tmp_path):
        spec = _spec(tmp_path)
        first = _provider(tmp_path / "built" / "sm90a", "sm90a", spec)
        moved = tmp_path / "mounted"
        first.rename(moved)
        provider = artifacts.read_provider(moved, origin="test")
        assert provider.label == "sm90a" and provider.origin == "test"
        module = provider.modules["probe"]
        assert module.path == moved / "probe" / "probe.so" and module.path.is_file()
        assert (module.key, module.gencode, module.mode) == (spec.source_key(), ("90a",), "pinned")

    def test_the_search_path_is_a_provider_or_a_directory_of_them(self, tmp_path, aot_dir):
        spec = _spec(tmp_path)
        _provider(aot_dir / "sm90a", "sm90a", spec)
        _provider(aot_dir / "portable", "portable", spec, gencode=("80", "90a", "120a"))
        assert [p.label for p in artifacts.providers()] == ["portable", "sm90a"]
        # Named directly, and beside another entry.
        other = _provider(tmp_path / "elsewhere", "sm120a", spec, gencode=("120a",))
        os.environ["OASR_AOT_DIR"] = os.pathsep.join([str(aot_dir / "sm90a"), str(other)])
        assert [p.label for p in artifacts.providers()] == ["sm90a", "sm120a"]

    def test_the_same_sources_for_this_architecture_are_found(self, tmp_path, aot_dir):
        spec = _spec(tmp_path)
        _provider(aot_dir / "sm90a", "sm90a", spec)
        module, reasons = spec.aot_module()
        assert module is not None and reasons == [] and spec.is_aot

    def test_a_portable_copy_serves_any_architecture_it_lists(self, tmp_path, aot_dir):
        _provider(aot_dir / "portable", "portable", _spec(tmp_path), gencode=("80", "90a", "120a"))
        assert _spec(tmp_path, target="120a").is_aot
        module, reasons = _spec(tmp_path, target="100f").aot_module()
        assert module is None
        assert "built for 80, 90a, 120a, not 100f" in reasons[0]

    def test_an_edited_kernel_is_not_shadowed_by_its_old_copy(self, tmp_path, aot_dir):
        """FlashInfer asks its developers to uninstall the cache first; the key does it here."""
        _provider(aot_dir / "sm90a", "sm90a", _spec(tmp_path))
        edited = _spec(tmp_path, text="// kernel, edited\n")
        module, reasons = edited.aot_module()
        assert module is None and "built from other sources or flags" in reasons[0]

    def test_another_tvm_ffi_or_a_missing_file_is_passed_over(self, tmp_path, aot_dir):
        spec = _spec(tmp_path)
        _provider(aot_dir / "old", "sm90a", spec, tvm_ffi="0.0.1")
        _provider(aot_dir / "torn", "sm90a", spec, write_library=False)
        module, reasons = spec.aot_module()
        assert module is None
        assert "linked against tvm-ffi 0.0.1" in reasons[0]
        assert "probe.so is listed and missing" in reasons[1]

    def test_a_manifest_this_version_cannot_read_costs_only_its_provider(
        self, tmp_path, aot_dir, caplog
    ):
        spec = _spec(tmp_path)
        good = _provider(aot_dir / "sm90a", "sm90a", spec)
        newer = _provider(aot_dir / "newer", "sm90a", spec)
        body = json.loads((newer / artifacts.MANIFEST).read_text())
        (newer / artifacts.MANIFEST).write_text(json.dumps({**body, "format": 99}))
        torn = aot_dir / "torn"
        torn.mkdir()
        (torn / artifacts.MANIFEST).write_text("{ not json")
        with caplog.at_level("WARNING", logger="oasr.jit"):
            assert [p.root for p in artifacts.providers()] == [good]
        assert "manifest format 99" in caplog.text and "unreadable manifest" in caplog.text

    def test_an_installed_package_can_name_a_provider(self, tmp_path):
        """One package per architecture, as FlashInfer ships them: found through an entry point."""
        spec = _spec(tmp_path)
        provider = _provider(tmp_path / "site" / "oasr_cache_sm90a" / "aot", "sm90a", spec)
        package = provider.parent
        (package / "__init__.py").write_text(
            "from pathlib import Path\n\ndef directory():\n    return Path(__file__).parent / 'aot'\n"
        )
        info = tmp_path / "site" / "oasr_cache_sm90a-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: oasr-cache-sm90a\nVersion: 1.0\n"
        )
        (info / "entry_points.txt").write_text(
            f"[{artifacts.ENTRY_POINT_GROUP}]\nsm90a = oasr_cache_sm90a:directory\n"
        )
        program = textwrap.dedent("""
            import json
            from oasr.jit import artifacts
            print("FOUND " + json.dumps([[p.label, p.origin, sorted(p.modules)] for p in artifacts.providers()]))
        """)
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(tmp_path / "site"), str(REPO_ROOT)]),
            "OASR_AOT_DIR": "",
        }
        done = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, env=env, timeout=300
        )
        assert done.returncode == 0, done.stderr[-2000:]
        (line,) = [ln for ln in done.stdout.splitlines() if ln.startswith("FOUND ")]
        assert json.loads(line[6:]) == [["sm90a", "oasr.jit_cache:sm90a", ["probe"]]]


class TestTheLifecycle:
    """``try_load`` -> ``build`` -> ``load``: precompiled first, a compile last, or not at all."""

    @pytest.fixture
    def no_compiler(self, tmp_path, monkeypatch):
        """An empty JIT cache, and a compiler that fails the test if it is started."""
        monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path / "jit")

        def compiled(*args, **kwargs):
            raise AssertionError("a compiler was started")

        monkeypatch.setattr(core, "locked_compile", compiled)

    def test_a_precompiled_module_is_loaded_without_a_compiler(
        self, tmp_path, aot_dir, no_compiler, monkeypatch
    ):
        spec = _spec(tmp_path)
        _provider(aot_dir / "sm90a", "sm90a", spec)
        loaded = []
        monkeypatch.setattr(
            core.JitSpec, "load", lambda self, path: loaded.append(path) or "module"
        )
        assert spec.build_and_load() == "module"
        assert loaded == [aot_dir / "sm90a" / "probe" / "probe.so"] and spec.origin == "aot"

    def test_one_that_does_not_load_falls_back_and_says_so(
        self, tmp_path, aot_dir, monkeypatch, caplog
    ):
        spec = _spec(tmp_path)
        _provider(aot_dir / "sm90a", "sm90a", spec)
        monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path / "jit")
        built = tmp_path / "jit" / "probe.so"

        def load(self, path):
            if "aot" in str(path):
                raise OSError("libcudnn.so.9: cannot open shared object file")
            return "built module"

        monkeypatch.setattr(core.JitSpec, "load", load)
        monkeypatch.setattr(core.JitSpec, "build", lambda self, headers=None, jobs=None: built)
        with caplog.at_level("WARNING", logger="oasr.jit"):
            assert spec.build_and_load() == "built module"
        assert spec.origin == "built" and "did not load" in caplog.text
        assert "did not load" in spec.aot_misses[-1]

    def test_with_the_jit_disabled_a_missing_module_is_an_error_that_names_it(
        self, tmp_path, aot_dir, no_compiler, monkeypatch
    ):
        _provider(aot_dir / "sm120a", "sm120a", _spec(tmp_path, target="120a"))
        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        spec = _spec(tmp_path)  # built for 90a: the provider's copy is another architecture's
        with pytest.raises(JitDisabledError) as refused:
            spec.build_and_load()
        said = str(refused.value)
        assert "kernel module 'probe' is not precompiled for this device (90a)" in said
        assert f"sm120a ({aot_dir / 'sm120a'})" in said and "built for 120a, not 90a" in said
        assert "python -m oasr.aot --out-dir" in said
        # What stops for a module that did not build stops for this.
        assert isinstance(refused.value, JitBuildError)

    @pytest.mark.parametrize(
        "value, disabled", [("1", True), ("true", True), ("0", False), ("", False)]
    )
    def test_the_switch_reads_the_usual_spellings(self, monkeypatch, value, disabled):
        monkeypatch.setenv("OASR_DISABLE_JIT", value)
        assert core.jit_disabled() is disabled

    def test_without_the_switch_the_module_is_compiled(self, tmp_path, aot_dir, monkeypatch):
        monkeypatch.setattr(core.env, "OASR_JIT_DIR", tmp_path / "jit")
        monkeypatch.delenv("OASR_DISABLE_JIT", raising=False)
        compiled = []
        monkeypatch.setattr(core, "locked_compile", lambda lib, fn: compiled.append(lib))
        monkeypatch.setattr(core.JitSpec, "load", lambda self, path: "module")
        spec = _spec(tmp_path)
        assert spec.build_and_load() == "module" and spec.origin == "built"
        assert compiled == [str(spec._get_lib_path())]


class TestThePortableSet:
    """The launchers written for the portable build, and how their modules are made."""

    def test_a_portable_module_names_no_target_and_every_architecture(self):
        for family in portable.PORTABLE_SOURCES:
            spec = portable.gen_portable_module(family, "8.0 9.0a 12.0a")
            assert spec.name == f"{family}_portable"
            assert not any("OASR_TARGET_SM" in flag for flag in spec.extra_cuda_cflags), family
            assert spec.gencode_targets() == ("80", "90a", "120a")
            assert all(Path(source).is_file() for source in spec.sources), family

    def test_every_launcher_exports_what_the_list_says(self):
        """The bindings are the truth; the list is what a caller reads."""
        for family, sources in portable.PORTABLE_SOURCES.items():
            binding = (REPO_ROOT / "csrc" / sources[-1]).read_text()
            exported = {
                line.split("(")[1].split(",")[0].strip()
                for line in binding.splitlines()
                if line.startswith("TVM_FFI_DLL_EXPORT_TYPED_FUNC(")
            }
            assert exported == set(portable.PORTABLE_EXPORTS[family]), family

    def test_every_launcher_that_dispatches_at_run_time_is_in_the_set(self):
        """A new ``OASR_DISPATCH_SM`` launcher that no portable module builds would rot unseen."""
        headers = {
            path.name
            for path in (REPO_ROOT / "include" / "oasr").rglob("*.cuh")
            if "OASR_DISPATCH_SM(" in path.read_text()
        }
        assert headers, "no dispatching header left: retire the portable build with it"
        built = "\n".join(
            (REPO_ROOT / "csrc" / source).read_text()
            for sources in portable.PORTABLE_SOURCES.values()
            for source in sources
        )
        for header in sorted(headers):
            assert (
                f"/{header}>" in built
            ), f"{header} dispatches by architecture and is in no portable module"

    def test_a_family_without_a_portable_build_says_which_have_one(self):
        with pytest.raises(KeyError, match="has no portable build"):
            portable.module_name("fmha")


@pytest.mark.cuda
class TestThePortableModulesCompute:
    """Built here without ``OASR_TARGET_SM`` and run: the header-level AOT mode, end to end.

    On one GPU this exercises the run-time dispatch for that GPU's architecture;
    the other architectures' branches are compiled into the same translation
    unit, which is what catches a branch that no longer builds (the grouped
    GEMM's Hopper and Blackwell ones did not, for months).
    """

    M, N, K = 48, 512, 256

    def _gemm_operands(self, dtype):
        torch.manual_seed(0)
        a = torch.randn(self.M, self.K, device="cuda", dtype=dtype)
        b = torch.randn(self.N, self.K, device="cuda", dtype=dtype) * 0.05
        bias = torch.randn(self.N, device="cuda", dtype=dtype)
        return a, b, bias, torch.empty(self.M, self.N, device="cuda", dtype=dtype)

    @pytest.mark.parametrize("family", sorted(portable.PORTABLE_SOURCES))
    def test_it_builds_and_exports_its_launchers(self, family):
        module = portable.load(family)
        for name in portable.PORTABLE_EXPORTS[family]:
            assert callable(getattr(module, name)), name

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_gemm_and_its_activation(self, dtype):
        import oasr

        a, b, bias, out = self._gemm_operands(dtype)
        module = portable.load("gemm")
        module.gemm(out, a, b, bias, 1)
        ref = F.linear(a.float(), b.float(), bias.float())
        torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)
        module.gemm_activation(out, a, b, None, oasr.ACTIVATION_RELU, 1)
        torch.testing.assert_close(
            out.float(), F.linear(a.float(), b.float()).relu(), rtol=5e-2, atol=5e-2
        )

    def test_the_static_launchers_check_their_operands(self):
        a, b, _, _ = self._gemm_operands(torch.float16)
        short = torch.zeros(self.M - 1, self.N, device="cuda", dtype=torch.float16)
        with pytest.raises(ValueError, match="out must hold"):
            portable.load("gemm").gemm(short, a, b, None, 1)
        assert not bool(short.any())

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_grouped_gemm(self, dtype):
        torch.manual_seed(1)
        rows, n, k = [32, 16, 48], 128, 64
        a = torch.randn(sum(rows), k, device="cuda", dtype=dtype)
        b = torch.randn(len(rows), n, k, device="cuda", dtype=dtype)
        offsets = torch.tensor(list(itertools.accumulate(rows)), device="cuda", dtype=torch.int32)
        out = torch.empty(sum(rows), n, device="cuda", dtype=dtype)
        portable.load("group_gemm").group_gemm(out, a, b, offsets)
        parts, start = [], 0
        for group, count in enumerate(rows):
            parts.append(a[start : start + count].float() @ b[group].float().T)
            start += count
        torch.testing.assert_close(out.float(), torch.cat(parts), rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_the_log_softmax_head_is_the_pinned_one_bit_for_bit(self, dtype):
        """One launcher, two build modes: on its own architecture they run the same kernel."""
        import oasr.functionals.gemm as fg

        a, b, bias, out = self._gemm_operands(dtype)
        portable.load("gemm_log_softmax").gemm_log_softmax(out, a, b, bias, 1)
        pinned = torch.empty_like(out)
        fg._get_gemm_log_softmax_module().gemm_log_softmax(pinned, a, b, bias, 1)
        assert torch.equal(out, pinned)
        ref = F.linear(a.float(), b.float(), bias.float()).log_softmax(-1)
        torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dense_conv2d(self, dtype):
        import oasr

        torch.manual_seed(2)
        x = torch.randn(2, 12, 10, 32, device="cuda", dtype=dtype)
        filt = torch.randn(64, 3, 3, 32, device="cuda", dtype=dtype) * 0.1
        bias = torch.randn(64, device="cuda", dtype=dtype)
        out = torch.empty(2, 12, 10, 64, device="cuda", dtype=dtype)
        module = portable.load("conv2d")
        ref = F.conv2d(
            x.permute(0, 3, 1, 2).float(), filt.permute(0, 3, 1, 2).float(), bias.float(), padding=1
        ).permute(0, 2, 3, 1)
        module.conv2d(out, x, filt, bias, 1, 1, 1, 1, 1, 1)
        torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)
        module.conv2d_activation(out, x, filt, bias, oasr.ACTIVATION_RELU, 1, 1, 1, 1, 1, 1)
        torch.testing.assert_close(out.float(), ref.relu(), rtol=5e-2, atol=5e-2)

    def test_the_recurrent_layers_behind_the_public_function(self, monkeypatch):
        """The portable module exports the pinned one's functions, so it can stand in for it."""
        import oasr
        import oasr.functionals.recurrent as fr

        torch.manual_seed(3)
        steps, batch, width = 12, 4, 64
        lstm = torch.nn.LSTM(width, width).cuda().half()
        x = torch.randn(steps, batch, width, device="cuda", dtype=torch.float16)
        h0 = torch.zeros(batch, width, device="cuda", dtype=torch.float16)
        weights = (lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0)

        def run():
            return oasr.lstm_layer(x, h0, h0.clone(), *(w.detach() for w in weights))

        pinned = run()
        monkeypatch.setattr(fr, "_get_recurrent_module", lambda: portable.load("recurrent"))
        through_portable = run()
        ref = lstm(x.float().half(), (h0[None], h0[None]))[0]
        first = through_portable[0] if isinstance(through_portable, tuple) else through_portable
        first_pinned = pinned[0] if isinstance(pinned, tuple) else pinned
        torch.testing.assert_close(first.float(), ref.float(), rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(first.float(), first_pinned.float(), rtol=5e-2, atol=5e-2)


def _run(program, env, timeout=900):
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=timeout,
    )
    return done


@pytest.mark.cuda
class TestAnAheadOfTimeBuildServesAProcessThatCannotCompile:
    """``python -m oasr.aot`` into a directory, then a process with the JIT disabled.

    The kernels come out of this machine's JIT cache when they are in it, so
    the build is a copy; a cold cache compiles two small modules.
    """

    MODULES = ("norm", "gemm_log_softmax")

    @pytest.fixture(scope="class")
    def provider(self, tmp_path_factory):
        out = tmp_path_factory.mktemp("aot")
        command = [sys.executable, "-m", "oasr.aot", "--out-dir", str(out)]
        for name in self.MODULES:
            command += ["--module", name]
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        (pinned,) = [p for p in out.iterdir() if p.is_dir()]
        return pinned

    def test_the_provider_describes_what_it_holds(self, provider):
        body = json.loads((provider / artifacts.MANIFEST).read_text())
        assert body["format"] == artifacts.FORMAT and body["label"] == provider.name
        assert sorted(body["modules"]) == sorted(self.MODULES)
        for name, entry in body["modules"].items():
            assert (provider / entry["file"]).is_file() and entry["mode"] == "pinned"
            assert entry["gencode"] == [provider.name[2:]], name

    def test_a_process_with_the_jit_disabled_runs_on_it(self, provider, tmp_path):
        env = {
            "OASR_AOT_DIR": str(provider.parent),
            "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
            "OASR_DISABLE_JIT": "1",
        }
        done = _run(
            """
            import torch
            import torch.nn.functional as F
            import oasr
            from oasr.jit.errors import JitDisabledError
            from oasr.jit.norm import gen_norm_module
            from oasr.jit.softmax import gen_softmax_module

            x = torch.randn(4, 16, 64, device="cuda", dtype=torch.float16)
            w = torch.ones(64, device="cuda", dtype=torch.float16)
            b = torch.zeros(64, device="cuda", dtype=torch.float16)
            y = oasr.layer_norm(x, w, b)
            assert torch.allclose(y.float(), F.layer_norm(x.float(), (64,)), atol=2e-2)
            spec = gen_norm_module()
            spec.build_and_load()
            print("ORIGIN", spec.origin)
            try:
                gen_softmax_module().build_and_load()
            except JitDisabledError as exc:
                print("REFUSED", str(exc).splitlines()[0])
            """,
            env,
        )
        assert done.returncode == 0, done.stderr[-3000:]
        assert "ORIGIN aot" in done.stdout
        assert "REFUSED kernel module 'softmax' is not precompiled" in done.stdout
        # Nothing was compiled: the JIT directory it was given is still empty.
        assert not list((tmp_path / "empty-jit").rglob("*.so"))

    def test_the_status_command_says_where_each_module_comes_from(self, provider, tmp_path):
        env = {
            **os.environ,
            "OASR_AOT_DIR": str(provider),
            "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
        }
        done = subprocess.run(
            [sys.executable, "-m", "oasr.cli", "jit", "status", "--json", "--require-prebuilt"],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        report = json.loads(done.stdout)
        by_name = {row["module"]: row for row in report["modules"]}
        assert [p["label"] for p in report["providers"]] == [provider.name]
        for name in self.MODULES:
            assert by_name[name]["source"] == "precompiled", by_name[name]
        assert by_name["softmax"]["source"] == "compile"
        # Something would have to be compiled, which is what the flag reports.
        assert done.returncode == 1

    def test_a_copy_of_other_sources_is_not_loaded(self, provider, tmp_path):
        stale = tmp_path / "stale" / provider.name
        stale.parent.mkdir()
        import shutil

        shutil.copytree(provider, stale)
        body = json.loads((stale / artifacts.MANIFEST).read_text())
        body["modules"]["norm"]["key"] = "0" * 16
        (stale / artifacts.MANIFEST).write_text(json.dumps(body))
        done = _run(
            """
            from oasr.jit.errors import JitDisabledError
            from oasr.jit.norm import gen_norm_module
            try:
                gen_norm_module().build_and_load()
            except JitDisabledError as exc:
                print("REFUSED", "built from other sources or flags" in str(exc))
            """,
            {
                "OASR_AOT_DIR": str(stale),
                "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
                "OASR_DISABLE_JIT": "1",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        assert "REFUSED True" in done.stdout

    def test_a_portable_provider_serves_the_portable_loader(self, tmp_path):
        """The other kind of provider: one binary, the architectures it was built for."""
        out = tmp_path / "aot"
        build = subprocess.run(
            [sys.executable, "-m", "oasr.aot", "--out-dir", str(out), "--no-pinned"]
            + ["--module", "gemm_log_softmax_portable"],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        assert build.returncode == 0, build.stdout[-2000:] + build.stderr[-2000:]
        body = json.loads((out / "portable" / artifacts.MANIFEST).read_text())
        assert body["label"] == "portable"
        assert body["modules"]["gemm_log_softmax_portable"]["mode"] == "portable"
        done = _run(
            """
            from oasr.jit import portable
            spec = portable.gen_portable_module("gemm_log_softmax")
            module = spec.build_and_load()
            print("ORIGIN", spec.origin, callable(module.gemm_log_softmax))
            """,
            {
                "OASR_AOT_DIR": str(out),
                "OASR_JIT_DIR": str(tmp_path / "empty-jit"),
                "OASR_DISABLE_JIT": "1",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        assert "ORIGIN aot True" in done.stdout

    def test_the_list_names_the_modules_a_server_loads(self):
        done = subprocess.run(
            [sys.executable, "-m", "oasr.aot", "--list", "--portable"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        pinned = {ln.split()[1] for ln in done.stdout.splitlines() if ln.startswith("pinned")}
        listed = {ln.split()[1] for ln in done.stdout.splitlines() if ln.startswith("portable")}
        assert {"gemm", "norm", "wfst_decoder", "ctc_decoder"} <= pinned
        assert listed == {f"{family}_portable" for family in portable.PORTABLE_SOURCES}
