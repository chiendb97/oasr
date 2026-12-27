# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Ahead-of-time builds: the kernel modules, compiled before a process needs them.

Kernels compile on first use by default.  This module compiles them beforehand
and writes them where the JIT looks first, so a server starts without a
compiler -- and, with ``OASR_DISABLE_JIT=1``, without ever running one::

    python -m oasr.aot --out-dir /opt/oasr/aot --arch "9.0a 12.0a"
    OASR_AOT_DIR=/opt/oasr/aot OASR_DISABLE_JIT=1 oasr-server ...

Nothing is compiled differently for it.  :func:`gen_all_modules` returns the
very ``JitSpec`` objects the JIT builds, and a build runs them: the same
sources, flags and cache.  What an ahead-of-time build adds is where the result
goes -- a *provider* directory with a manifest (:mod:`oasr.jit.artifacts`) --
and that it is made per architecture:

* one **pinned** provider per architecture (``sm90a/``, ``sm120a/``), holding
  every module as that architecture's device would build it;
* optionally the **portable** provider (``--portable``), holding the modules
  that carry several architectures in one binary (:mod:`oasr.jit.portable`).

A module is loaded from a provider only if it is the one the process would
build: its sources, flags and architecture are checked against the manifest, so
a provider never shadows an edited kernel and a missing module is a compile (or,
with the JIT disabled, an error that names it).

Analogous to FlashInfer's ``aot.py`` and its per-architecture jit-cache
providers.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def gen_all_modules() -> List:
    """Generate JIT specs for all OASR kernel families.

    Each GEMM/Conv2D module already contains ALL tile variants compiled into
    a single ``.so``, so no separate ``gen_all_gemm_variants()`` is needed.
    Fused attention is the exception to "one module per family": its cells are
    keyed by ``(dtype, head_dim)`` because those change the shared-memory
    layouts, so :func:`oasr.jit.fmha.gen_fmha_modules` contributes one spec per
    cell -- and none at all on an architecture it does not serve.  The fused
    gated MLP is keyed the same way, by ``(dtype, activation)``.

    Returns:
        List of JitSpec objects for all kernel modules.
    """
    from oasr.jit.activation import gen_activation_module
    from oasr.jit.conv import (
        gen_conv2d_module,
        gen_conv_module,
        gen_cudnn_conv2d_module,
        gen_grouped_conv2d_module,
    )
    from oasr.jit.ctc_decoder import gen_ctc_decoder_module
    from oasr.jit.features import gen_features_module
    from oasr.jit.fft import gen_fft_module
    from oasr.jit.fmha import gen_fmha_kv8_modules, gen_fmha_modules, gen_fmha_sm90_modules
    from oasr.jit.gated_mlp import gen_gated_mlp_modules
    from oasr.jit.gemm import (
        gen_bmm_module,
        gen_gemm_log_softmax_module,
        gen_gemm_module,
        gen_group_gemm_module,
    )
    from oasr.jit.kv_quant import gen_kv_quant_module
    from oasr.jit.norm import gen_norm_module
    from oasr.jit.pooling import gen_pooling_module
    from oasr.jit.quant import gen_quant_module
    from oasr.jit.recurrent import gen_recurrent_module
    from oasr.jit.recurrent_step import gen_recurrent_step_modules
    from oasr.jit.scaled_conv import gen_scaled_conv_modules
    from oasr.jit.scaled_mm import gen_scaled_mm_fp8_modules, gen_scaled_mm_module
    from oasr.jit.slot_state import gen_slot_state_module
    from oasr.jit.softmax import gen_softmax_module
    from oasr.jit.topk import gen_topk_module
    from oasr.jit.transducer import gen_transducer_lstm_module, gen_transducer_module
    from oasr.jit.wfst_decoder import gen_wfst_decoder_module

    # Fused attention, the fused gated MLP and the fused recurrent step are the
    # three families whose module count depends on what shipped models *use*,
    # not on the kernel: one `.so` per (dtype, head_dim) attention cell holding
    # all 12 feature variants, one per (dtype, activation) MLP cell holding all
    # six tiles in both bias modes, and one per (dtype, kind) recurrent cell
    # holding all eight tiles.  All three return an empty list on an
    # architecture their C++ lane is not compiled for, which is why they extend
    # rather than append.
    modules = [
        gen_activation_module(),
        gen_norm_module(),
        gen_pooling_module(),
        gen_slot_state_module(),
        gen_recurrent_module(),
        gen_conv_module(),
        gen_conv2d_module(),
        gen_cudnn_conv2d_module(),
        gen_grouped_conv2d_module(),
        gen_gemm_module(),
        gen_bmm_module(),
        gen_group_gemm_module(),
        gen_gemm_log_softmax_module(),
        gen_quant_module(),
        gen_kv_quant_module(),
        gen_scaled_mm_module(),
        gen_ctc_decoder_module(),
        gen_softmax_module(),
        gen_topk_module(),
        gen_fft_module(),
        gen_features_module(),
        gen_transducer_module(),
        gen_transducer_lstm_module(),
        # What ``decoder_type="ctc_wfst"`` loads: without it a server with the
        # JIT disabled could decode with every family but that one.
        gen_wfst_decoder_module(),
    ]
    modules += gen_scaled_mm_fp8_modules()
    modules += gen_scaled_conv_modules()
    modules += gen_fmha_modules()
    modules += gen_fmha_kv8_modules()
    modules += gen_fmha_sm90_modules()
    modules += gen_gated_mlp_modules()
    modules += gen_recurrent_step_modules()
    return modules


def register_default_modules() -> int:
    """Compile (if needed) and load every default kernel module in this process.

    Returns:
        Number of modules loaded.
    """
    specs = gen_all_modules()
    for spec in specs:
        spec.build_and_load()
    return len(specs)


# ---------------------------------------------------------------------------
# Building providers
# ---------------------------------------------------------------------------

PORTABLE_LABEL = "portable"


def provider_label(spec) -> str:
    """The pinned provider a spec belongs to: its one target, ``sm120a``."""
    (target,) = spec.gencode_targets()
    return f"sm{target}"


#: ``--module`` names that select CuTe-DSL kernels: one per family.
CUTE_DSL_FAMILIES = ("fmha", "gated_mlp", "recurrent")


def _split_modules(modules: Optional[Sequence[str]]) -> Tuple[List[str], Optional[List[str]]]:
    """``(nvcc module names, CuTe-DSL families)`` of a ``--module`` list.

    ``cute_<family>`` selects that family's kernels.  With no list at all
    every family is selected (``None``); with a list, only the families named.
    """
    if not modules:
        return [], None
    named = [m[len("cute_") :] for m in modules if m.startswith("cute_")]
    unknown = sorted(set(named) - set(CUTE_DSL_FAMILIES))
    if unknown:
        raise SystemExit(
            f"no such CuTe-DSL family: {', '.join(unknown)}; "
            f"known: {', '.join('cute_' + f for f in CUTE_DSL_FAMILIES)}"
        )
    return [m for m in modules if not m.startswith("cute_")], named


def cute_dsl_unavailable() -> Optional[str]:
    """Why this process cannot compile CuTe-DSL kernels, or ``None`` if it can.

    It needs the DSL, and a CUDA device of the architecture it is building
    for: a compile site describes its operands with device tensors, and which
    kernel class a family uses is read from the device.
    """
    try:
        import cutlass  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - an optional dependency
        return f"the CuTe DSL is not installed ({exc})"
    from oasr.compilation_context import current_device_capability
    from oasr.jit.core import _get_cuda_arch

    device = current_device_capability()
    if device is None:
        return "no CUDA device is visible, and a CuTe-DSL compile needs one"
    target = _get_cuda_arch()
    if tuple(device) != tuple(target):
        return (
            f"the device is sm_{device[0]}{device[1]} and this provider is for "
            f"sm_{target[0]}{target[1]}: CuTe-DSL kernels are built on the architecture they run on"
        )
    return None


def gen_cute_dsl_specs(families: Optional[Sequence[str]] = None) -> List[Any]:
    """The CuTe-DSL kernels an ahead-of-time build compiles on this device.

    Two sources.  The recurrent step's tile table, which is finite and the
    same for every model.  And **every kernel this machine's JIT cache holds
    for the current sources**: attention and the gated MLP are specialized on
    a model's geometry (head count and width, the MLP's tile), which no table
    lists, so the set a deployment needs is the set its own start-up and
    traffic compiled.  Warm the cache with the model first (start the server,
    or run a benchmark), then build.

    A kernel recorded under an older key -- before an edit to its sources, or
    by another compiler -- is not rebuilt: a cache that has seen many models
    and many edits would turn one build into thousands of compiles of
    specializations nobody is serving.  The warm-up is what says which ones
    are wanted now.  Only this device's, too: a recorded kernel names the
    architecture whose kernel class it used.  *families* keeps the named ones
    (``None``: all).
    """
    from oasr.compilation_context import current_device_capability
    from oasr.jit import cute_dsl

    device = current_device_capability()
    specs: Dict[str, Any] = {}
    try:
        from oasr.jit.recurrent_cute import aot_step_specs

        for spec in aot_step_specs():
            specs.setdefault(spec.name, spec)
    except Exception as exc:  # noqa: BLE001 - the lane is optional
        logging.getLogger("oasr.jit").debug("no CuTe-DSL recurrent table: %s", exc)
    for identity in cute_dsl.cached_kernels():
        arch = identity.get("params", {}).get("arch")
        if arch is not None and (device is None or list(arch) != list(device)):
            continue
        try:
            spec = cute_dsl.spec_from_identity(identity)
        except Exception as exc:  # noqa: BLE001 - a record an older OASR wrote
            logging.getLogger("oasr.jit").debug("skipping recorded kernel %r: %s", identity, exc)
            continue
        if not spec._is_complete(spec._get_lib_path()):
            continue  # recorded under another key: not this build's
        spec.recorded = True
        specs.setdefault(spec.name, spec)
    wanted = set(CUTE_DSL_FAMILIES if families is None else families)
    return [spec for spec in specs.values() if spec.family in wanted]


def build_cute_dsl_kernels(specs: Sequence[Any], progress=None) -> List[Dict[str, Any]]:
    """Compile each CuTe-DSL kernel into the JIT cache, one after another.

    In this process, on its device: the DSL's compiler is not re-entrant.  A
    kernel that fails is reported and left out of the provider; one that came
    from the cache's records is ``skipped`` rather than ``failed`` -- a
    specialization an edit has since made unbuildable is not this build's
    error.
    """
    results = []
    for spec in specs:
        started = time.perf_counter()
        entry: Dict[str, Any] = {"name": spec.name, "error": None}
        try:
            cached = spec._is_complete(spec._get_lib_path())
            spec.build()
            entry["status"] = "cached" if cached else "built"
        except Exception as exc:  # noqa: BLE001 - reported per kernel
            entry["status"] = "skipped" if getattr(spec, "recorded", False) else "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"[-1500:]
        entry["seconds"] = round(time.perf_counter() - started, 2)
        if progress is not None and entry["status"] != "cached":
            progress(f"{spec.name}: {entry['status']} in {entry['seconds']}s")
        results.append(entry)
    return results


def generate_jit_specs(
    portable: bool = False, modules: Optional[Sequence[str]] = None
) -> List[Any]:
    """The ``nvcc`` specs one provider is built from, by name, each once.

    The pinned set for the architecture this process targets
    (:func:`gen_all_modules`), or the portable set for the context's list.
    *modules* keeps the named ones only and refuses a name that is not in the
    set, which is a typo more often than a wish; a ``cute_<family>`` name
    selects CuTe-DSL kernels (:func:`gen_cute_dsl_specs`) and is not looked
    for here.
    """
    modules, _families = _split_modules(modules)
    if portable:
        from oasr.jit.portable import gen_portable_modules

        specs = gen_portable_modules()
    else:
        specs = gen_all_modules()
    by_name: Dict[str, Any] = {}
    for spec in specs:
        by_name.setdefault(spec.name, spec)
    if modules:
        unknown = sorted(set(modules) - set(by_name))
        if unknown:
            raise SystemExit(
                f"no such {'portable ' if portable else ''}module: {', '.join(unknown)}; "
                f"known: {', '.join(sorted(by_name))}"
            )
        return [by_name[name] for name in modules]
    return list(by_name.values())


def copy_built_kernels(specs: Sequence[Any], provider_dir: Path, label: str) -> Path:
    """Copy each spec's library out of the JIT cache into a provider, and describe it.

    Returns the manifest's path.  A spec whose library is not in the cache is
    left out of the manifest: the provider lists what it holds.
    """
    import tvm_ffi

    import oasr
    from oasr.jit import artifacts
    from oasr.jit.cubin_loader import is_complete_shared_object

    provider_dir.mkdir(parents=True, exist_ok=True)
    held = []
    for spec in specs:
        built = spec._get_lib_path()
        if not is_complete_shared_object(built):
            continue
        target = provider_dir / spec.provider_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(target.name + ".tmp")
        shutil.copy2(built, staged)
        os.replace(staged, target)
        held.append(
            artifacts.AotModule(
                name=spec.name,
                key=spec.source_key(),
                gencode=tuple(spec.gencode_targets()),
                path=target,
                mode=spec.mode,
            )
        )
    return artifacts.write_manifest(
        provider_dir,
        label,
        held,
        oasr_version=oasr.__version__,
        tvm_ffi_version=str(getattr(tvm_ffi, "__version__", "unknown")),
        extra={"toolchain": _toolchain(specs)},
    )


def _toolchain(specs: Sequence[Any]) -> Dict[str, str]:
    """What built a provider's modules: recorded, never matched on."""
    from oasr.jit.cute_dsl import MODE, _stack_versions

    tools: Dict[str, str] = {}
    if any(spec.mode != MODE for spec in specs):
        from oasr.jit.cpp_ext import get_nvcc_build

        tools["nvcc"] = get_nvcc_build()
    if any(spec.mode == MODE for spec in specs):
        tools["cute_dsl"] = _stack_versions()
    return tools


def compile_and_package_modules(
    out_dir: Path,
    *,
    portable: bool = False,
    modules: Optional[Sequence[str]] = None,
    jobs: Optional[int] = None,
    progress=None,
    cute_dsl: bool = True,
) -> Dict[str, Any]:
    """Build one provider under *out_dir* for the architecture(s) this process targets.

    The pinned provider of the one architecture ``OASR_CUDA_ARCH_LIST`` (or the
    device) names, or with *portable* the portable provider of the whole list.
    The ``nvcc`` modules are compiled into the JIT cache -- concurrently, never
    loaded, so no GPU is needed -- and copied out.  A pinned provider also
    takes the CuTe-DSL kernels (:func:`gen_cute_dsl_specs`) when this process
    can compile them (:func:`cute_dsl_unavailable`); when it cannot, the report
    says why under ``cute_dsl`` and the provider holds the ``nvcc`` modules
    alone.  Returns a report; ``failed`` lists what did not build, which is
    absent from the provider.
    """
    from oasr.tune.prebuild import prebuild

    nvcc_names, families = _split_modules(modules)
    # A list that names CuTe-DSL families only builds no nvcc module.
    specs = [] if (modules and not nvcc_names) else generate_jit_specs(portable, nvcc_names)
    results = [
        r.to_json()
        for r in prebuild(
            (), jobs or os.cpu_count() or 8, progress=progress, specs=[(s.name, s) for s in specs]
        )
    ]
    dsl_specs: List[Any] = []
    dsl_note: Optional[str] = None
    wants_dsl = cute_dsl and not portable and (not modules or families)
    if wants_dsl:
        dsl_note = cute_dsl_unavailable()
        if dsl_note is None:
            dsl_specs = gen_cute_dsl_specs(families)
            results += build_cute_dsl_kernels(dsl_specs, progress=progress)
        elif progress is not None:
            progress(f"CuTe-DSL kernels not built: {dsl_note}")
    everything = specs + dsl_specs
    if not everything:
        raise SystemExit(f"nothing to build: {dsl_note or 'no module was selected'}")
    label = PORTABLE_LABEL if portable else provider_label(everything[0])
    provider_dir = Path(out_dir) / label
    manifest = copy_built_kernels(everything, provider_dir, label)
    return {
        "provider": label,
        "dir": str(provider_dir),
        "manifest": str(manifest),
        "gencode": sorted({t for s in everything for t in s.gencode_targets()}),
        "modules": results,
        "failed": [r["name"] for r in results if r["status"] == "failed"],
        "cute_dsl": {"kernels": len(dsl_specs), "not_built": dsl_note} if wants_dsl else None,
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _split_archs(values: Optional[Sequence[str]]) -> List[str]:
    out: List[str] = []
    for value in values or ():
        out += value.replace(",", " ").split()
    return out


def _default_archs() -> List[str]:
    """``OASR_CUDA_ARCH_LIST``, else one entry per visible device's architecture."""
    listed = _split_archs([os.environ.get("OASR_CUDA_ARCH_LIST", "")])
    if listed:
        return listed
    from oasr.compilation_context import visible_device_capabilities

    return sorted({f"{major}.{minor}" for major, minor in visible_device_capabilities()})


def _build_in_child(args, arch_list: str, portable: bool) -> Tuple[int, Optional[Dict[str, Any]]]:
    """One provider, in a process of its own.

    The architecture a pinned module is built for is read at import (a family's
    default tile, the lanes an architecture has), so each provider needs an
    interpreter that was started with it.
    """
    report = Path(args.out_dir) / f".report-{os.getpid()}.json"
    command = [sys.executable, "-m", "oasr.aot", "--out-dir", str(args.out_dir), "--one"]
    command += ["--report", str(report)]
    if portable:
        command.append("--portable")
    if args.jobs:
        command += ["--jobs", str(args.jobs)]
    if args.no_cute_dsl:
        command.append("--no-cute-dsl")
    for name in args.module or ():
        command += ["--module", name]
    done = subprocess.run(command, env={**os.environ, "OASR_CUDA_ARCH_LIST": arch_list})
    try:
        return done.returncode, json.loads(report.read_text())
    except (OSError, ValueError):
        return done.returncode or 1, None
    finally:
        report.unlink(missing_ok=True)


def _build_one(args) -> int:
    started = time.time()
    report = compile_and_package_modules(
        Path(args.out_dir),
        portable=args.portable,
        modules=args.module,
        jobs=args.jobs,
        progress=lambda line: print(f"[aot] {line}", flush=True),
        cute_dsl=not args.no_cute_dsl,
    )
    report["seconds"] = round(time.time() - started, 1)
    for module in report["modules"]:
        if module["error"]:
            print(module["error"][-1500:], file=sys.stderr)
    built = sum(m["status"] not in ("failed", "skipped") for m in report["modules"])
    print(
        f"[aot] {report['provider']}: {built} module(s) for "
        f"{', '.join(report['gencode'])} in {report['dir']}"
        + (f"; FAILED: {', '.join(report['failed'])}" if report["failed"] else "")
    )
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    return 1 if report["failed"] else 0


def _list(args) -> int:
    nvcc_names, families = _split_modules(args.module)
    for portable in ([False, True] if args.portable else [False]):
        if args.module and not nvcc_names:
            break
        specs = generate_jit_specs(portable=portable, modules=nvcc_names)
        kind = "portable" if portable else "pinned"
        for spec in specs:
            targets = ",".join(spec.gencode_targets())
            print(
                f"{kind:<9} {spec.name:<34} {len(spec.sources):>3} TUs  {targets}  {spec.source_key()}"
            )
    if args.no_cute_dsl or (args.module and not families):
        return 0
    why = cute_dsl_unavailable()
    if why is not None:
        print(f"cute_dsl  (none: {why})")
        return 0
    for spec in gen_cute_dsl_specs(families):
        print(f"cute_dsl  {spec.name:<72} {','.join(spec.gencode_targets())}  {spec.source_key()}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m oasr.aot",
        description="Compile OASR's kernel modules ahead of time into provider directories "
        "that OASR_AOT_DIR (or a package's oasr.jit_cache entry point) makes the JIT load "
        "before it compiles anything.",
    )
    parser.add_argument("--out-dir", type=Path, help="where the providers are written")
    parser.add_argument(
        "--arch",
        action="append",
        help='architectures to build for, e.g. "8.0 9.0a 12.0a" (repeatable; default: '
        "OASR_CUDA_ARCH_LIST, else the visible devices).  One pinned provider each.",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="also build the portable provider: the multi-architecture modules, for the whole list",
    )
    parser.add_argument("--no-pinned", action="store_true", help="build the portable provider only")
    parser.add_argument(
        "--module",
        action="append",
        help="build only this module (repeatable; default: all).  cute_fmha, cute_gated_mlp "
        "and cute_recurrent select a family's CuTe-DSL kernels",
    )
    parser.add_argument(
        "--no-cute-dsl",
        action="store_true",
        help="leave the CuTe-DSL kernels out (they need the DSL and a GPU of the architecture "
        "being built for; the nvcc modules need neither)",
    )
    parser.add_argument("--jobs", type=int, default=None, help="parallel compiles (default: nproc)")
    parser.add_argument("--list", action="store_true", help="print what would be built, and stop")
    parser.add_argument("--json", type=Path, help="write the per-provider report here")
    # One provider in this process, for the architecture(s) the environment names:
    # what the command above runs once per provider.
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.list:
        return _list(args)
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if args.one:
        return _build_one(args)

    archs = _split_archs(args.arch) or _default_archs()
    if not archs:
        parser.error(
            "no architecture to build for: pass --arch, set OASR_CUDA_ARCH_LIST, "
            "or run where a GPU is visible"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports, status = [], 0
    builds = [] if args.no_pinned else [(arch, False) for arch in archs]
    if args.portable or args.no_pinned:
        builds.append((" ".join(archs), True))
    for arch_list, portable in builds:
        what = "portable modules" if portable else "pinned modules"
        print(f"[aot] {what} for {arch_list}", flush=True)
        code, report = _build_in_child(args, arch_list, portable)
        status = status or code
        if report is not None:
            reports.append(report)
    if args.json:
        args.json.write_text(json.dumps({"providers": reports}, indent=1))
    return status


if __name__ == "__main__":
    sys.exit(main())
