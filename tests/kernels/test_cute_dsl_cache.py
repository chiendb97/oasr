# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CuTe-DSL kernels are compiled once and kept: the persistent cache and its keys.

A CuTe-DSL kernel used to live in the process that compiled it, so every start
compiled every kernel again.  ``oasr.jit.cute_dsl`` exports each one as an
object file and gives it the lifecycle of every other module: a precompiled
provider, the JIT cache, a compile.  What these tests hold:

* **the key**: an object is reused exactly while its sources, its parameters,
  its target, how it is compiled and its compiler are what they were -- and a
  change to any one of them is a different object, not a stale one;
* **the lifecycle**: a miss compiles and publishes, a hit compiles nothing, a
  process that may not compile is refused by name, and a provider serves one
  whose cache is empty;
* **the kernel**: reloaded from disk, in another process, it gives the bits
  the in-process one gives.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import torch

from oasr.jit import artifacts, core, cute_dsl
from oasr.jit.errors import JitDisabledError

#: A 64-bit little-endian ELF header with no sections and no segments: what
#: the completeness check accepts as a finished object.
_ELF = (
    b"\x7fELF\x02\x01\x01"
    + b"\0" * 9
    + struct.pack("<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0)
)


class _Compiled:
    """What ``cute.compile`` returns, as far as the cache is concerned."""

    def __init__(self, log, options):
        self.log, self.options = log, options

    def export_to_c(self, path, function_name=None, **options):
        self.log.append(("export", function_name, options))
        Path(path).write_bytes(_ELF + function_name.encode())


class _Spec(cute_dsl.CuteDslJitSpec):
    """The real spec with the two steps that need the DSL replaced by files."""

    def load(self, lib_path):
        return ("kernel", Path(lib_path).read_bytes()[len(_ELF) :].decode())


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A kernel tree, a compile site, a JIT directory and a compiler stack, all ours."""
    tree = tmp_path / "kernels" / "cute"
    (tree / "family").mkdir(parents=True)
    (tree / "family" / "kernel.py").write_text("TILE = 64\n")
    (tree / "helpers.py").write_text("# shared\n")
    site = tmp_path / "site.py"
    site.write_text("# descriptors and options\n")
    jit = tmp_path / "jit"
    monkeypatch.setattr(cute_dsl, "_KERNEL_ROOT", tree)
    monkeypatch.setattr(cute_dsl.env, "OASR_JIT_DIR", jit)
    monkeypatch.setattr(core.env, "OASR_JIT_DIR", jit)
    monkeypatch.setattr(cute_dsl, "_stack_fingerprint", lambda: "dsl==4.6.1:record-a")
    monkeypatch.setattr(cute_dsl, "_stack_versions", lambda: "dsl==4.6.1")
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    monkeypatch.delenv("OASR_DISABLE_JIT", raising=False)
    monkeypatch.delenv("OASR_CUTE_PERSIST", raising=False)
    monkeypatch.delenv("OASR_AOT_DIR", raising=False)
    # The DSL's own settings are part of the JIT cache's key: none of this
    # shell's may reach a test that does not set one.
    for name in [n for n in os.environ if n.startswith(("CUTE_DSL_", "CUTE_EXPERIMENTAL_DSL_"))]:
        if name != "CUTE_DSL_ARCH":
            monkeypatch.delenv(name)
    cute_dsl._sources_digest.cache_clear()
    core.forget_failed_builds()
    artifacts.forget_providers()
    log: list = []

    def make(params=None, label="step", family="demo"):
        def compile_fn(**options):
            log.append(("compile", dict(options)))
            return _Compiled(log, options)

        return _Spec(
            family,
            label,
            params or {"dtype": "float16", "tile": [32, 32]},
            compile_fn,
            sources=(site,),
        )

    yield type(
        "World",
        (),
        {"tree": tree, "site": site, "jit": jit, "log": log, "make": staticmethod(make)},
    )
    cute_dsl._sources_digest.cache_clear()
    core.forget_failed_builds()
    artifacts.forget_providers()


def _keys(spec):
    return spec.source_key(), spec._content_hash()


class TestTheName:
    def test_it_is_the_label_and_a_digest_of_every_parameter(self):
        name = cute_dsl.kernel_name("fmha fp16/d64", {"head_dim": 64, "causal": False})
        assert name.startswith("fmha_fp16_d64_") and len(name.rsplit("_", 1)[1]) == 12
        assert name == cute_dsl.kernel_name("fmha fp16/d64", {"causal": False, "head_dim": 64})

    def test_any_parameter_is_another_kernel(self):
        base = {"head_dim": 64, "causal": False, "tile": [64, 64]}
        names = {
            cute_dsl.kernel_name("k", {**base, **change})
            for change in ({}, {"causal": True}, {"head_dim": 128}, {"tile": [64, 128]})
        }
        assert len(names) == 4

    def test_the_spec_carries_it_into_the_file_the_symbol_and_the_manifest_name(self, world):
        spec = world.make()
        assert spec.name == f"cute_demo/{spec.kernel}"
        assert (
            spec._get_lib_path()
            == world.jit / "cute_demo" / spec._content_hash() / f"{spec.kernel}.o"
        )
        assert spec.provider_file() == Path("cute_demo") / f"{spec.kernel}.o"
        assert spec.symbol == f"oasr_demo_{spec.kernel}" and spec.mode == "cute_dsl"


class TestTheKey:
    """Both keys: the provider's (``source_key``) and the JIT cache's."""

    def test_the_same_kernel_has_the_same_keys(self, world):
        assert _keys(world.make()) == _keys(world.make())

    def test_a_kernel_source_edit_changes_both(self, world):
        before = _keys(world.make())
        (world.tree / "family" / "kernel.py").write_text("TILE = 128\n")
        cute_dsl.forget_sources()
        after = _keys(world.make())
        assert after[0] != before[0] and after[1] != before[1]

    def test_so_does_a_shared_helper_and_a_file_added_to_the_tree(self, world):
        seen = {_keys(world.make())}
        (world.tree / "helpers.py").write_text("# shared, edited\n")
        cute_dsl.forget_sources()
        seen.add(_keys(world.make()))
        (world.tree / "family" / "new.py").write_text("")
        cute_dsl.forget_sources()
        seen.add(_keys(world.make()))
        assert len({k[0] for k in seen}) == 3 and len({k[1] for k in seen}) == 3

    def test_so_does_the_compile_site(self, world):
        """The descriptors and options a site passes are part of what is compiled."""
        before = _keys(world.make())
        world.site.write_text("# descriptors and options, edited\n")
        cute_dsl.forget_sources()
        after = _keys(world.make())
        assert after[0] != before[0] and after[1] != before[1]

    def test_another_target_is_another_object(self, world, monkeypatch):
        here = world.make()
        monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90a")
        there = world.make()
        assert here.gencode_targets() == ("120a",) and there.gencode_targets() == ("90a",)
        assert _keys(here)[0] != _keys(there)[0] and _keys(here)[1] != _keys(there)[1]

    def test_parameters_change_the_name_and_share_the_directory(self, world):
        a, b = world.make({"tile": [32, 32]}), world.make({"tile": [64, 64]})
        assert a.kernel != b.kernel and a.source_key() != b.source_key()
        assert a._get_lib_path().parent == b._get_lib_path().parent

    def test_a_new_compiler_version_changes_both(self, world, monkeypatch):
        before = _keys(world.make())
        monkeypatch.setattr(cute_dsl, "_stack_fingerprint", lambda: "dsl==4.7.0:record-b")
        monkeypatch.setattr(cute_dsl, "_stack_versions", lambda: "dsl==4.7.0")
        after = _keys(world.make())
        assert after[0] != before[0] and after[1] != before[1]

    def test_a_rebuilt_wheel_of_one_version_changes_only_this_machines_cache(
        self, world, monkeypatch
    ):
        """A provider is matched on names and versions, so it serves every
        install of them; the local cache trusts nothing it cannot see."""
        before = _keys(world.make())
        monkeypatch.setattr(cute_dsl, "_stack_fingerprint", lambda: "dsl==4.6.1:record-b")
        after = _keys(world.make())
        assert after[0] == before[0] and after[1] != before[1]

    def test_the_default_target_is_the_devices_spelled_as_the_dsl_spells_it(self, monkeypatch):
        monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
        for capability, target in (((8, 9), "sm_89"), ((9, 0), "sm_90a"), ((12, 0), "sm_120a")):
            monkeypatch.setattr(cute_dsl, "_get_cuda_arch", lambda c=capability: c)
            assert cute_dsl.compile_target() == target

    def test_every_compile_names_its_target_tvm_ffi_and_the_operator_semantics(self, world):
        """Each is a setting whose default the DSL has moved: named, it cannot move a kernel."""
        assert cute_dsl.compile_options() == {
            "options": "--enable-tvm-ffi --divmod-semantics=legacy --gpu-arch=sm_120a"
        }
        assert cute_dsl.compile_options(export=True)["no_jit_engine"] is True

    def test_what_every_compile_is_given_is_in_both_keys(self, world, monkeypatch):
        """The options live in this module, which no kernel's sources include."""
        before = _keys(world.make())
        monkeypatch.setattr(
            cute_dsl, "_COMPILE_FLAGS", "--enable-tvm-ffi --divmod-semantics=python"
        )
        after = _keys(world.make())
        assert after[0] != before[0] and after[1] != before[1]

    def test_so_is_how_the_launcher_is_exported(self, world, monkeypatch):
        monkeypatch.setattr(cute_dsl.platform, "machine", lambda: "x86_64")
        before = _keys(world.make())
        monkeypatch.setattr(cute_dsl, "_EXPORT_HOST_CPU", {})
        after = _keys(world.make())
        assert after[0] != before[0] and after[1] != before[1]

    @pytest.mark.parametrize(
        "name,value",
        [
            ("CUTE_DSL_COMPILER_OPT", "opt-level=2"),
            ("CUTE_DSL_USE_EXTENSION_COMPILER", "0"),
            ("CUTE_DSL_ENABLE_ASSERTIONS", "1"),
            ("CUTE_DSL_KEEP", "ptx"),
        ],
    )
    def test_the_dsls_own_environment_changes_only_this_machines_cache(
        self, world, monkeypatch, name, value
    ):
        """The DSL applies its variables on top of the options a compile is
        given, so a kernel built under one is another kernel -- in the cache
        this machine writes.  A provider is matched on what OASR declares."""
        before = _keys(world.make())
        monkeypatch.setenv(name, value)
        after = _keys(world.make())
        assert after[0] == before[0] and after[1] != before[1]

    def test_an_export_names_the_baseline_cpu_of_the_host_architecture(self, monkeypatch):
        """A launcher compiled for the builder's CPU faults where that CPU's
        extensions are missing, and a provider is loaded on other machines."""
        monkeypatch.setattr(cute_dsl.platform, "machine", lambda: "x86_64")
        assert cute_dsl.export_options() == {"host_cpu": "x86-64"}
        # An architecture nothing was verified on keeps the DSL's default.
        monkeypatch.setattr(cute_dsl.platform, "machine", lambda: "riscv64")
        assert cute_dsl.export_options() == {}

    def test_the_target_is_keyed_once_by_name(self, world, monkeypatch):
        """``CUTE_DSL_ARCH`` naming the device's own target is the same kernel as not naming it."""
        named = _keys(world.make())
        monkeypatch.delenv("CUTE_DSL_ARCH")
        monkeypatch.setattr(cute_dsl, "_get_cuda_arch", lambda: (12, 0))
        assert _keys(world.make()) == named


class TestTheLifecycle:
    def test_a_miss_compiles_exports_and_publishes(self, world):
        spec = world.make()
        kernel = spec.build_and_load()
        assert kernel == ("kernel", spec.symbol) and spec.origin == "built"
        # Compiled once, for export: the DSL's execution engine is never used.
        (compiled,) = [e for e in world.log if e[0] == "compile"]
        assert compiled[1] == {
            "options": "--enable-tvm-ffi --divmod-semantics=legacy --gpu-arch=sm_120a",
            "no_jit_engine": True,
        }
        # ... and exported for any CPU of this architecture, not the builder's.
        (exported,) = [e for e in world.log if e[0] == "export"]
        assert exported[2] == cute_dsl.export_options()
        assert spec._get_lib_path().is_file()
        left = sorted(p.name for p in spec._get_lib_path().parent.iterdir())
        assert not [n for n in left if n.endswith((".partial", ".failed"))], left

    def test_a_hit_compiles_nothing(self, world):
        world.make().build_and_load()
        del world.log[:]
        again = world.make()
        assert again.build_and_load() == ("kernel", again.symbol) and again.origin == "cache"
        assert world.log == []

    def test_an_edit_is_a_miss_and_leaves_the_old_object_for_prune(self, world):
        old = world.make()
        old.build_and_load()
        old_path = old._get_lib_path()  # a spec's key follows its sources: read it now
        (world.tree / "family" / "kernel.py").write_text("TILE = 128\n")
        cute_dsl.forget_sources()
        del world.log[:]
        new = world.make()
        new.build_and_load()
        assert [e[0] for e in world.log] == ["compile", "export"] and new.origin == "built"
        assert old_path.is_file() and new._get_lib_path() != old_path

    def test_what_it_was_built_from_is_recorded_beside_it(self, world):
        spec = world.make({"dtype": "bfloat16", "tile": [64, 64]})
        spec.build_and_load()
        recorded = json.loads(spec._get_lib_path().with_suffix(".json").read_text())
        assert recorded == {"family": "demo", "kernel": spec.kernel, "params": spec.params}
        assert cute_dsl.cached_kernels(["demo"]) == [recorded]
        assert cute_dsl.cached_kernels(["other"]) == []

    def test_a_recorded_kernel_is_rebuilt_from_its_family_and_parameters(self, world, monkeypatch):
        spec = world.make({"dtype": "bfloat16", "tile": [64, 64]})
        monkeypatch.setitem(cute_dsl._FAMILIES, "demo", lambda params: world.make(dict(params)))
        rebuilt = cute_dsl.spec_from_identity(spec.identity())
        assert rebuilt.name == spec.name and rebuilt.source_key() == spec.source_key()
        with pytest.raises(KeyError, match="no CuTe-DSL kernel family 'nope'"):
            cute_dsl.spec_from_identity({"family": "nope", "params": {}})

    def test_a_process_that_may_not_compile_is_refused_by_name(self, world, monkeypatch):
        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        spec = world.make()
        with pytest.raises(JitDisabledError) as caught:
            spec.build_and_load()
        assert f"kernel module {spec.name!r} is not precompiled" in str(caught.value)
        assert "(120a)" in str(caught.value) and world.log == []
        assert not world.jit.exists() or not list(world.jit.rglob("*.o"))

    def test_but_it_loads_what_the_cache_already_holds(self, world, monkeypatch):
        world.make().build_and_load()
        del world.log[:]
        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        spec = world.make()
        assert spec.build_and_load() == ("kernel", spec.symbol) and world.log == []

    def test_with_persistence_off_it_is_compiled_in_process_and_not_kept(self, world, monkeypatch):
        monkeypatch.setenv("OASR_CUTE_PERSIST", "0")
        spec = world.make()
        kernel = spec.build_and_load()
        assert isinstance(kernel, _Compiled) and "no_jit_engine" not in kernel.options
        assert not world.jit.exists() and [e[0] for e in world.log] == ["compile"]

    def test_sources_that_cannot_be_read_are_not_half_keyed(self, world, caplog):
        """A key that skipped a file would serve a stale object after it changed."""
        spec = cute_dsl.CuteDslJitSpec(
            "demo",
            "step",
            {},
            lambda **o: _Compiled(world.log, o),
            sources=(world.site.with_name("gone.py"),),
        )
        cute_dsl._WARNED.discard("sources")
        assert isinstance(spec.build_and_load(), _Compiled)
        assert not world.jit.exists() and "not kept" in caplog.text

    def test_a_cache_that_cannot_be_written_still_gives_a_kernel(self, world, monkeypatch, caplog):
        def refuse(lib_path, compile_fn):
            raise PermissionError(13, "read-only cache", lib_path)

        monkeypatch.setattr(cute_dsl, "locked_compile", refuse)
        cute_dsl._WARNED.discard("unwritable")
        kernel = world.make().build_and_load()
        assert isinstance(kernel, _Compiled) and "not writable" in caplog.text

    def test_a_compile_that_fails_raises_what_the_compiler_raised(self, world):
        def broken(**options):
            raise RuntimeError("RecurrentStepCute cannot implement tile (1, 2, 3)")

        spec = _Spec("demo", "bad", {"tile": [1, 2, 3]}, broken, sources=(world.site,))
        with pytest.raises(RuntimeError, match="cannot implement tile"):
            spec.build_and_load()
        assert not spec._get_lib_path().exists()


class TestAProviderServesAnEmptyCache:
    @pytest.fixture
    def provider(self, world, tmp_path):
        built = world.make()
        built.build_and_load()
        root = tmp_path / "aot" / "sm120a"
        target = root / built.provider_file()
        target.parent.mkdir(parents=True)
        target.write_bytes(built._get_lib_path().read_bytes())
        module = artifacts.AotModule(
            built.name, built.source_key(), built.gencode_targets(), target, cute_dsl.MODE
        )
        artifacts.write_manifest(
            root, "sm120a", [module], oasr_version="t", tvm_ffi_version=artifacts._tvm_ffi_version()
        )
        return root

    @pytest.fixture
    def empty_cache(self, world, provider, tmp_path, monkeypatch):
        fresh = tmp_path / "jit-empty"
        monkeypatch.setattr(cute_dsl.env, "OASR_JIT_DIR", fresh)
        monkeypatch.setattr(core.env, "OASR_JIT_DIR", fresh)
        monkeypatch.setenv("OASR_AOT_DIR", str(provider.parent))
        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        artifacts.forget_providers()
        del world.log[:]
        return fresh

    def test_the_precompiled_object_is_loaded_and_nothing_is_compiled(self, world, empty_cache):
        spec = world.make()
        assert spec.is_aot
        assert spec.build_and_load() == ("kernel", spec.symbol) and spec.origin == "aot"
        assert world.log == [] and not empty_cache.exists()

    def test_a_kernel_edited_since_is_not_shadowed_by_its_old_object(self, world, empty_cache):
        (world.tree / "family" / "kernel.py").write_text("TILE = 128\n")
        cute_dsl.forget_sources()
        spec = world.make()
        with pytest.raises(JitDisabledError, match="built from other sources or flags"):
            spec.build_and_load()

    def test_nor_one_built_for_another_architecture_or_compiler(
        self, world, empty_cache, monkeypatch
    ):
        monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90a")
        with pytest.raises(JitDisabledError, match=r"not precompiled for this device \(90a\)"):
            world.make().build_and_load()
        monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
        monkeypatch.setattr(cute_dsl, "_stack_versions", lambda: "dsl==4.7.0")
        core.forget_failed_builds()
        with pytest.raises(JitDisabledError, match="built from other sources or flags"):
            world.make().build_and_load()

    def test_a_specialization_the_provider_lacks_is_refused_alone(self, world, empty_cache):
        missing = world.make({"dtype": "bfloat16", "tile": [64, 64]})
        with pytest.raises(JitDisabledError, match=missing.kernel):
            missing.build_and_load()
        held = world.make()
        assert held.build_and_load() == ("kernel", held.symbol)


class TestPruningKnowsTheseDirectories:
    def test_an_unused_key_is_removed_and_the_newest_kept(self, world):
        old = world.make()
        old.build_and_load()
        old_path = old._get_lib_path()
        (world.tree / "family" / "kernel.py").write_text("TILE = 128\n")
        cute_dsl.forget_sources()
        new = world.make()
        new.build_and_load()
        long_ago = time.time() - 90 * 86400
        for path in old_path.parent.iterdir():
            os.utime(path, (long_ago, long_ago))
        report = core.prune_cache(unused_days=30)
        assert [p for p, _b, _d in report.removed] == [old_path.parent]
        assert new._get_lib_path().is_file() and not old_path.exists()

    def test_a_key_with_a_kernel_being_built_is_left_alone(self, world):
        import filelock

        spec = world.make()
        spec.build_and_load()
        key_dir = spec._get_lib_path().parent
        held = filelock.FileLock(str(key_dir / "another_kernel.o.lock"))
        with held:
            assert core._build_in_progress(key_dir, "cute_demo")
        assert not core._build_in_progress(key_dir, "cute_demo")


def _run(program, env, timeout=900):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=timeout,
    )


_STEP = """
import hashlib, logging, sys
import torch
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
from oasr.jit import recurrent_cute as rc

fn = rc.get_compiled_step(dtype_str="float16", gate_count=4, activation="lstm", hidden=256, batch=32)
g = torch.Generator(device="cuda").manual_seed(0)
B, H = 32, 256
x = torch.randn(B, H, device="cuda", dtype=torch.float16, generator=g)
w = torch.randn(4 * H, H, device="cuda", dtype=torch.float16, generator=g) * 0.05
gates = torch.randn(B, 4 * H, device="cuda", dtype=torch.float16, generator=g)
c = torch.randn(B, H, device="cuda", dtype=torch.float16, generator=g)
h_out, c_out = torch.empty_like(x), torch.empty_like(x)
fn(x, w, gates, c, h_out, c_out, rc.current_stream())
torch.cuda.synchronize()
blob = h_out.cpu().numpy().tobytes() + c_out.cpu().numpy().tobytes()
print("DIGEST", hashlib.sha256(blob).hexdigest(), type(fn).__name__)
"""


def _digest(done):
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.split("DIGEST ", 1)[1].split()[0]


@pytest.mark.cuda
class TestARealKernelAcrossProcesses:
    """The recurrent step, compiled by the DSL: the smallest real kernel."""

    @pytest.fixture(autouse=True)
    def _needs_the_dsl_lane(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        pytest.importorskip("cutlass")
        from oasr.jit import recurrent_cute

        if recurrent_cute._probe() is None:
            pytest.skip("the CuTeDSL recurrent step is not available on this device")

    def test_the_second_process_compiles_nothing_and_computes_the_same(self, tmp_path):
        env = {"OASR_JIT_DIR": str(tmp_path / "jit")}
        first = _run(_STEP, env)
        reference = _digest(first)
        assert "compiling CuTe-DSL kernel 'cute_recurrent/" in first.stderr
        objects = sorted((tmp_path / "jit").glob("cute_recurrent/*/*.o"))
        assert len(objects) == 1
        stamp = objects[0].stat().st_mtime_ns
        second = _run(_STEP, env)
        assert _digest(second) == reference
        assert "compiling CuTe-DSL kernel" not in second.stderr
        assert objects[0].stat().st_mtime_ns == stamp

    def test_the_kept_kernel_is_the_in_process_one_bit_for_bit(self, tmp_path):
        kept = _digest(_run(_STEP, {"OASR_JIT_DIR": str(tmp_path / "jit")}))
        in_process = _run(_STEP, {"OASR_JIT_DIR": str(tmp_path / "jit2"), "OASR_CUTE_PERSIST": "0"})
        assert _digest(in_process) == kept
        assert not (tmp_path / "jit2").exists() or not list((tmp_path / "jit2").rglob("*.o"))

    def test_an_ahead_of_time_build_serves_a_process_that_may_not_compile(self, tmp_path):
        reference = _digest(_run(_STEP, {"OASR_JIT_DIR": str(tmp_path / "jit")}))
        out = tmp_path / "aot"
        build = subprocess.run(
            [sys.executable, "-m", "oasr.aot", "--out-dir", str(out), "--module", "cute_recurrent"],
            capture_output=True,
            text=True,
            timeout=1800,
            env={**os.environ, "OASR_JIT_DIR": str(tmp_path / "jit")},
        )
        assert build.returncode == 0, build.stdout[-2000:] + build.stderr[-2000:]
        (provider,) = [p for p in out.iterdir() if p.is_dir()]
        manifest = json.loads((provider / artifacts.MANIFEST).read_text())
        kernels = {n: e for n, e in manifest["modules"].items() if n.startswith("cute_recurrent/")}
        # The whole tile table, both dtypes, the three cell kinds: not one model's.
        assert len(kernels) >= 6 and all(e["mode"] == "cute_dsl" for e in kernels.values())
        assert "cute_dsl" in manifest["toolchain"]
        served = _run(
            _STEP,
            {
                "OASR_AOT_DIR": str(out),
                "OASR_JIT_DIR": str(tmp_path / "empty"),
                "OASR_DISABLE_JIT": "1",
            },
        )
        assert _digest(served) == reference
        assert not (tmp_path / "empty").exists() or not list((tmp_path / "empty").rglob("*.o"))

    def test_attention_steps_down_when_its_kernel_was_not_precompiled(self, tmp_path):
        """An unnamed call whose CuTe-DSL specialization no provider holds takes
        the next lane that serves it, says so, and still computes attention; a
        caller that *named* the lane is told it cannot be had."""
        done = _run(
            """
            import json
            import torch
            import torch.nn.functional as F
            import oasr
            from oasr.jit import fallback
            from oasr.jit.errors import JitDisabledError

            g = torch.Generator(device="cuda").manual_seed(3)
            q = torch.randn(2, 4, 24, 64, device="cuda", dtype=torch.float16, generator=g)
            k = torch.randn(2, 4, 40, 64, device="cuda", dtype=torch.float16, generator=g)
            v = torch.randn(2, 4, 40, 64, device="cuda", dtype=torch.float16, generator=g)
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
            # Twice: the second call finds what the first one learned, and must
            # land on the same lane with the same answer.
            for _ in range(2):
                out = oasr.fmha(q, k, v, softmax_scale=0.125)
                assert torch.allclose(out.float(), ref, atol=3e-2, rtol=3e-2)
            # A single-query step, which may prefer the other fused lane first.
            step = oasr.fmha(q[:, :, :1], k, v, softmax_scale=0.125)
            assert torch.allclose(step.float(), ref[:, :, :1], atol=3e-2, rtol=3e-2)
            print("RECORD", json.dumps([[f.family, f.chosen] for f in fallback.fallbacks()]))
            # The geometry is remembered, so the kernel is not looked up -- and
            # refused -- again on every call.
            from oasr.functionals import attention as functional
            from oasr.jit import core

            print("REMEMBERED", sorted(set(functional._CUTE_OUT.values())))
            refused = dict(core._UNAVAILABLE)
            core._UNAVAILABLE.clear()
            again = oasr.fmha(q, k, v, softmax_scale=0.125)
            assert torch.equal(again, out) and not core._UNAVAILABLE
            core._UNAVAILABLE.update(refused)
            try:
                oasr.fmha(q, k, v, softmax_scale=0.125, backend="cute")
            except JitDisabledError as exc:
                print("NAMED", str(exc).splitlines()[0])
            """,
            {
                "OASR_JIT_DIR": str(tmp_path / "empty"),
                "OASR_AOT_DIR": str(tmp_path / "no-providers"),
                "OASR_DISABLE_JIT": "1",
                "OASR_TUNE_USER_DB": "off",
                "OASR_ATTN_BACKEND": "auto",
            },
        )
        assert done.returncode == 0, done.stderr[-3000:]
        record = dict(json.loads(done.stdout.split("RECORD ", 1)[1].splitlines()[0]))
        assert record.get("attention") in ("cxx", "sdpa"), record
        remembered = json.loads(
            done.stdout.split("REMEMBERED ", 1)[1].splitlines()[0].replace("'", '"')
        )
        assert remembered and set(remembered) <= {"cxx", "sdpa"}
        assert "kernel family 'attention'" in done.stderr
        assert "NAMED kernel module 'cute_fmha/" in done.stdout


def test_the_fingerprints_read_the_installed_stack():
    """Not mocked: the real functions name TVM-FFI and every DSL distribution."""
    pytest.importorskip("cutlass")
    cute_dsl.forget()
    versions, strict = cute_dsl._stack_versions(), cute_dsl._stack_fingerprint()
    assert "apache-tvm-ffi==" in versions and "nvidia-cutlass-dsl==" in versions
    assert "nvidia-cutlass-dsl-libs" in versions  # the code generator lives in these
    assert all(part in strict for part in versions.split(";")[:1])
    assert (
        hashlib.sha256(strict.encode()).hexdigest() != hashlib.sha256(versions.encode()).hexdigest()
    )
