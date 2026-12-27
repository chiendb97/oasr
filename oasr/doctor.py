# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``oasr doctor``: is this machine able to run the engine, and if not, what is missing.

OASR compiles its CUDA kernels on the machine that serves, so a working install
needs more than the package: a CUDA toolkit with ``nvcc``, a host C++ compiler,
``ninja``, the CUTLASS headers, a supported GPU and a driver for it.  Each of
those used to be discovered one failure at a time, deep inside the first
request.  This module checks them up front and says, for each one that is
wrong, what to do about it.

    oasr doctor            # everything, GPU included
    oasr doctor --no-gpu   # the toolchain only (a build machine, a CI runner)

``oasr-server`` runs the toolchain half when it starts and logs what fails.

Nothing here raises: a check that cannot run reports that instead.  Heavy
imports stay inside the functions, so importing this module costs nothing.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

__all__ = ["Check", "run_checks", "stale_extensions", "format_report", "main"]

OK, WARN, FAIL = "ok", "warn", "FAIL"

#: The torch minor the extensions are built against (``pyproject.toml``'s pin).
TORCH_MINOR = "2.12"
#: The CUDA toolkit major the kernels are written for.
CUDA_MAJOR = 13
#: The first driver branch that supports CUDA 13.
MIN_DRIVER = 580

_PACKAGE_DIR = Path(__file__).resolve().parent
#: What ``oasr._C`` is compiled from, relative to a checkout's root (CMakeLists.txt).
_C_SOURCES = (
    "CMakeLists.txt",
    "csrc/pybind",
    "csrc/alignment",
    "csrc/packing",
    "csrc/streaming",
    "csrc/tokenizers",
    "csrc/decoder/ctc/cpu",
)
#: What ``oasr._core`` is compiled from.
_CORE_SOURCES = ("rust/Cargo.toml", "rust/Cargo.lock", "rust/crates", "rust/proto")
_REBUILD = "pip install --no-build-isolation -e ."


@dataclass(frozen=True)
class Check:
    """One thing that was looked at: what it is, how it stands, and the fix when it is wrong."""

    name: str
    status: str
    detail: str
    fix: str = ""


# ---------------------------------------------------------------------------
# Extensions older than their sources
# ---------------------------------------------------------------------------


def _newest_mtime(root: Path, entries: Iterable[str], suffixes: Sequence[str]) -> float:
    newest = 0.0
    for entry in entries:
        path = root / entry
        if path.is_file():
            newest = max(newest, path.stat().st_mtime)
        elif path.is_dir():
            for sub in path.rglob("*"):
                if sub.is_file() and sub.suffix in suffixes:
                    newest = max(newest, sub.stat().st_mtime)
    return newest


def _built_extension(stem: str) -> Optional[Path]:
    hits = sorted(_PACKAGE_DIR.glob(f"{stem}.*.so")) + sorted(_PACKAGE_DIR.glob(f"{stem}.so"))
    return hits[0] if hits else None


def stale_extensions() -> List[Check]:
    """A warning for each compiled extension older than the sources it is built from.

    In a checkout, ``git pull`` updates the sources and nothing rebuilds
    ``oasr/_C*.so`` or ``oasr/_core*.so``.  The process then runs last month's
    extensions against today's Python, silently: a module the new code expects
    is missing, tests gated on it skip, and the server is the old one.  An
    installed wheel has no sources beside it, so there is nothing to compare.
    """
    checkout = _PACKAGE_DIR.parent
    if not (checkout / "CMakeLists.txt").is_file() or not (checkout / "rust").is_dir():
        return []
    found: List[Check] = []
    for stem, entries, suffixes in (
        ("_C", _C_SOURCES, (".cc", ".cpp", ".h", ".txt")),
        ("_core", _CORE_SOURCES, (".rs", ".toml", ".lock", ".proto")),
    ):
        try:
            lib = _built_extension(stem)
            if lib is None:
                continue  # a missing extension is another check's finding
            # A second of slack: a build writes its sources' mtimes too.
            if _newest_mtime(checkout, entries, suffixes) > lib.stat().st_mtime + 1.0:
                found.append(
                    Check(
                        f"oasr.{stem}",
                        WARN,
                        f"{lib.name} is older than its sources: this process runs an earlier build",
                        _REBUILD,
                    )
                )
        except OSError:
            continue
    return found


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------


def _check_package() -> Check:
    from oasr import __version__
    from oasr.jit import env

    if env.OASR_SOURCE_KIND == "missing":
        return Check(
            "kernel sources",
            FAIL,
            f"csrc/ and include/ were not found under {env.OASR_PROJECT_ROOT}",
            "reinstall oasr-server, or in a checkout run `git submodule update --init` and "
            + _REBUILD,
        )
    return Check(
        "oasr-server", OK, f"{__version__}, kernel sources from the {env.OASR_SOURCE_KIND}"
    )


def _check_python() -> Check:
    v = sys.version_info
    text = f"{v.major}.{v.minor}.{v.micro}"
    if (3, 10) <= (v.major, v.minor) <= (3, 13):
        return Check("python", OK, text)
    return Check("python", FAIL, f"{text} is outside 3.10 to 3.13", "use a supported Python")


def _check_torch() -> Check:
    import torch

    version = torch.__version__
    cuda = torch.version.cuda
    if not version.startswith(TORCH_MINOR + "."):
        return Check(
            "torch",
            FAIL,
            f"{version}: oasr._C is built against torch {TORCH_MINOR} and loads beside no other",
            f'pip install "torch>={TORCH_MINOR},<2.13"',
        )
    if cuda is None:
        return Check(
            "torch",
            FAIL,
            f"{version} is a CPU build",
            "install the CUDA build of torch (the default wheel on PyPI)",
        )
    if not cuda.startswith(f"{CUDA_MAJOR}."):
        return Check("torch", WARN, f"{version} is built for CUDA {cuda}, not CUDA {CUDA_MAJOR}")
    return Check("torch", OK, f"{version} (CUDA {cuda})")


def _check_driver() -> Check:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return Check("driver", WARN, "nvidia-smi is not on PATH, so the driver version is unknown")
    out = subprocess.run(
        [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    version = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else ""
    if out.returncode != 0 or not version:
        return Check(
            "driver",
            FAIL,
            (out.stderr or out.stdout).strip()[:200] or "nvidia-smi failed",
            "the GPU is not reachable: check the driver, or the container's GPU access",
        )
    major = int(version.split(".")[0]) if version.split(".")[0].isdigit() else 0
    if major < MIN_DRIVER:
        return Check(
            "driver",
            FAIL,
            f"{version} predates CUDA {CUDA_MAJOR}",
            f"install an NVIDIA driver from the R{MIN_DRIVER} branch or newer",
        )
    return Check("driver", OK, version)


def _check_gpus() -> List[Check]:
    import torch

    from oasr.jit.core import _SM_FAMILY

    if not torch.cuda.is_available():
        return [
            Check(
                "gpu",
                FAIL,
                "torch sees no CUDA device",
                "check the driver and CUDA_VISIBLE_DEVICES; in a container, pass --gpus",
            )
        ]
    found = []
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        major, minor = torch.cuda.get_device_capability(index)
        sm = major * 10 + minor
        free, total = torch.cuda.mem_get_info(index)
        memory = f"{free / 2**30:.1f} of {total / 2**30:.1f} GiB free"
        label = f"gpu {index}"
        if sm not in _SM_FAMILY:
            found.append(
                Check(
                    label,
                    FAIL,
                    f"{name} is sm_{sm}, which OASR has no kernels for",
                    "supported: sm_" + ", sm_".join(str(s) for s in sorted(_SM_FAMILY)),
                )
            )
        elif free < 2 * 2**30:
            found.append(
                Check(label, WARN, f"{name} (sm_{sm}), only {memory}", "free GPU memory first")
            )
        else:
            found.append(Check(label, OK, f"{name} (sm_{sm}), {memory}"))
    return found


def _check_nvcc() -> Check:
    from oasr.jit import cpp_ext

    fix = (
        f"install a CUDA {CUDA_MAJOR} toolkit and put nvcc on PATH, "
        "or set CUDA_HOME (or OASR_NVCC)"
    )
    try:
        nvcc = os.environ.get("OASR_NVCC") or os.path.join(cpp_ext.get_cuda_path(), "bin", "nvcc")
    except RuntimeError as exc:
        return Check("nvcc", FAIL, str(exc), fix)
    if not os.path.isfile(nvcc):
        return Check("nvcc", FAIL, f"{nvcc} does not exist", fix)
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30)
    version = cpp_ext.get_nvcc_build()
    if out.returncode != 0 or version == "unknown":
        return Check("nvcc", FAIL, f"{nvcc} does not run", fix)
    if not version.startswith(f"{CUDA_MAJOR}."):
        return Check("nvcc", FAIL, f"{nvcc} is {version}; the kernels need CUDA {CUDA_MAJOR}", fix)
    return Check("nvcc", OK, f"{version} at {nvcc}")


def _check_cxx() -> Check:
    cxx = os.environ.get("CXX", "c++")
    found = shutil.which(cxx)
    if found is None:
        return Check(
            "c++",
            FAIL,
            f"{cxx!r} is not on PATH: nvcc needs a host compiler",
            "install g++ (build-essential), or set CXX",
        )
    return Check("c++", OK, found)


def _check_ninja() -> Check:
    from oasr.jit import cpp_ext

    ninja = cpp_ext.ninja_executable()
    found = ninja if os.path.isfile(ninja) else shutil.which(ninja)
    if found is None:
        return Check("ninja", FAIL, "no ninja on PATH or in the ninja wheel", "pip install ninja")
    return Check("ninja", OK, found)


def _check_cutlass() -> Check:
    from oasr.jit import env

    if not env.OASR_CUTLASS_INCLUDE_DIRS:
        return Check(
            "CUTLASS headers",
            FAIL,
            f"not found under {env.OASR_PROJECT_ROOT / '3rdparty' / 'cutlass'}",
            "in a checkout: git submodule update --init",
        )
    return Check("CUTLASS headers", OK, env.OASR_CUTLASS_INCLUDE_DIRS[0])


def _check_jit_cache() -> Check:
    from oasr.jit import env

    root = Path(env.OASR_JIT_DIR)
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not os.access(probe, os.W_OK):
        return Check(
            "kernel cache",
            FAIL,
            f"{root} is not writable",
            "set OASR_JIT_DIR to a directory this user can write",
        )
    modules = sum(1 for p in root.iterdir() if p.is_dir()) if root.is_dir() else 0
    note = f"{modules} compiled modules" if modules else "empty: the first run compiles"
    if root.is_dir() and _writable_by_anyone(root):
        # A compiled kernel is a shared library the server loads: whoever can
        # write this directory can run code as the server.
        return Check(
            "kernel cache",
            WARN,
            f"{root} is writable by every user of this machine ({note})",
            f"chmod o-w {root}, or point OASR_JIT_DIR at a directory only the server can write",
        )
    return Check("kernel cache", OK, f"{root} ({note})")


def _writable_by_anyone(path: Path) -> bool:
    """Whether ``path`` is world-writable without the sticky bit (which ``/tmp`` has)."""
    import stat

    mode = path.stat().st_mode
    return bool(mode & stat.S_IWOTH) and not mode & stat.S_ISVTX


def _check_extensions() -> List[Check]:
    found: List[Check] = []
    try:
        from oasr import _C

        missing = [
            a for a in ("alignment", "decoder", "packing", "streaming") if not hasattr(_C, a)
        ]
        if missing:
            found.append(
                Check(
                    "oasr._C",
                    FAIL,
                    f"an earlier build: it has no {', '.join(missing)}",
                    _REBUILD,
                )
            )
        else:
            found.append(Check("oasr._C", OK, "built"))
    except ImportError as exc:
        found.append(Check("oasr._C", FAIL, f"not built ({exc})", _REBUILD))
    try:
        importlib.import_module("oasr._core")
        found.append(Check("oasr._core", OK, "built"))
    except ImportError as exc:
        found.append(
            Check(
                "oasr._core",
                WARN,
                f"not built ({exc}): oasr-server needs it, in-process use does not",
                _REBUILD,
            )
        )
    stale = {c.name: c for c in stale_extensions()}
    return [stale.get(c.name, c) if c.status == OK else c for c in found]


def _check_dependencies() -> List[Check]:
    found = []
    for module, what in (
        ("tvm_ffi", "loads the compiled kernels"),
        ("tokenizers", "Whisper and speech-LLM tokenizers"),
        ("sentencepiece", "icefall and Nemotron tokenizers"),
        ("safetensors", "native and Hugging Face checkpoints"),
        ("huggingface_hub", "a Hub repository id as the checkpoint"),
    ):
        try:
            importlib.import_module(module)
            found.append(Check(module, OK, what))
        except ImportError:
            found.append(Check(module, FAIL, f"missing: {what}", f"pip install {module}"))
    try:
        importlib.import_module("cutlass")
        found.append(Check("CuTeDSL", OK, "fused attention on every supported GPU"))
    except ImportError:
        found.append(
            Check(
                "CuTeDSL",
                WARN,
                "not installed: attention runs on PyTorch on sm_80, 86, 89 and 120",
                'pip install "oasr-server[attention]"',
            )
        )
    return found


def _guard(name: str, fn: Callable[[], object]) -> List[Check]:
    try:
        result = fn()
    except Exception as exc:  # a check must never take the report down with it
        return [Check(name, FAIL, f"the check itself failed: {type(exc).__name__}: {exc}")]
    return list(result) if isinstance(result, list) else [result]  # type: ignore[list-item]


def _unless_jit_disabled(name: str, fn: Callable[[], Check]) -> Callable[[], Check]:
    """*fn*, or "not needed" when nothing may be compiled anyway.

    A server whose kernels were built ahead of time runs with no compiler in the
    image.  Reporting its absence there as a failure, at every start, would
    teach an operator to ignore this report.
    """

    def check() -> Check:
        from oasr.jit.core import jit_disabled

        if jit_disabled():
            return Check(name, OK, "not needed: OASR_DISABLE_JIT forbids compiling")
        return fn()

    return check


def _check_precompiled() -> Check:
    """What the ahead-of-time providers hold for this device, against what a server loads."""
    from oasr.jit import artifacts
    from oasr.jit.core import _headers_digest, jit_disabled

    name = "precompiled kernels"
    build = "python -m oasr.aot --out-dir DIR, then OASR_AOT_DIR=DIR"
    found = artifacts.providers()
    disabled = jit_disabled()
    if not found:
        if disabled:
            return Check(
                name,
                FAIL,
                "OASR_DISABLE_JIT is set and no provider was found: every kernel would be refused",
                build,
            )
        return Check(name, OK, "none found: kernels compile on first use")
    from oasr.aot import generate_jit_specs
    from oasr.jit import fallback
    from oasr.jit.cubin_loader import is_complete_shared_object

    headers = _headers_digest()
    specs = generate_jit_specs()
    missing = [
        spec.name
        for spec in specs
        if spec.aot_module(headers)[0] is None
        and not (disabled and is_complete_shared_object(spec._get_lib_path(headers)))
    ]
    held = ", ".join(f"{p.label} ({len(p.modules)})" for p in found)
    detail = f"{len(specs) - len(missing)} of {len(specs)} modules for this device, from {held}"
    if not missing:
        return Check(name, OK, detail)

    def some(names: List[str]) -> str:
        return ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")

    if not disabled:
        return Check(
            name, WARN, f"{detail}; compiled on first use: {some(missing)}", "oasr jit status"
        )
    # Compiling is forbidden.  A module with a portable stand-in in reach still
    # serves, on the default tile (oasr.jit.fallback); one without is refused.
    stood_in = [m for m in missing if fallback.stand_in_available(m) is not None]
    refused = [m for m in missing if m not in stood_in]
    if refused:
        return Check(
            name,
            FAIL,
            f"{detail}; OASR_DISABLE_JIT is set, so these are refused on first use: "
            f"{some(refused)}",
            f"{build} (`oasr jit status` says why each was passed over)",
        )
    return Check(
        name,
        WARN,
        f"{detail}; served by a portable stand-in, without shape-aware tiles: {some(stood_in)}",
        f"{build}, for this architecture's tuned modules",
    )


def run_checks(*, gpu: bool = True) -> List[Check]:
    """Every check, in the order a failure would be met.  ``gpu=False`` leaves the device alone."""
    plan: List = [
        ("oasr-server", _check_package),
        ("python", _check_python),
        ("torch", _check_torch),
        ("nvcc", _unless_jit_disabled("nvcc", _check_nvcc)),
        ("c++", _unless_jit_disabled("c++", _check_cxx)),
        ("ninja", _unless_jit_disabled("ninja", _check_ninja)),
        ("CUTLASS headers", _check_cutlass),
        ("kernel cache", _check_jit_cache),
        ("precompiled kernels", _check_precompiled),
        ("extensions", _check_extensions),
        ("dependencies", _check_dependencies),
    ]
    if gpu:
        plan[3:3] = [("driver", _check_driver), ("gpu", _check_gpus)]
    checks: List[Check] = []
    for name, fn in plan:
        checks.extend(_guard(name, fn))
    return checks


def format_report(checks: Sequence[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        lines.append(f"{c.status:>4}  {c.name:<{width}}  {c.detail}")
        if c.status != OK and c.fix:
            lines.append(f"      {'':<{width}}  fix: {c.fix}")
    failed = sum(c.status == FAIL for c in checks)
    warned = sum(c.status == WARN for c in checks)
    if failed:
        lines.append(f"\n{failed} problem(s) would stop the engine; {warned} warning(s).")
    elif warned:
        lines.append(f"\nReady, with {warned} warning(s).")
    else:
        lines.append("\nReady.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="oasr doctor",
        description="Check that this machine can run the OASR engine, and say what is missing.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="check the toolchain only: no driver, no device (a build machine or CI runner)",
    )
    args = parser.parse_args(argv)
    checks = run_checks(gpu=not args.no_gpu)
    print(format_report(checks))
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
