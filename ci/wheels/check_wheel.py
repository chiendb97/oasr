#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Check oasr-server wheels before they are published.

Two modes:

* **Static** -- ``check_wheel.py dist/*.whl`` -- reads each wheel without
  installing it: the platform tag, the size against PyPI's limit, the files a
  working install needs (the kernel sources the JIT compiles, the notices), the
  metadata, and each extension's ELF requirements -- no glibc symbol newer than
  manylinux_2_28 allows, no library outside an allow-list (libtorch comes from
  the user's torch and must never be vendored), no build-machine RUNPATH, and
  ``_core`` stripped of debug info.  Needs ``readelf`` (binutils).

* **Installed** -- ``check_wheel.py --installed`` -- runs in a fresh
  environment where the wheel was ``pip install``-ed, from a directory outside
  any checkout: ``import oasr`` reads its bundled kernel sources, ``_C`` loads
  against the installed torch, the console scripts run.  ``--gpu`` also
  compiles two kernels from an empty JIT cache and checks their results;
  ``--transcribe CKPT AUDIO`` runs ``oasr transcribe`` in-process.

Exit status 1 on any failure; every failure is printed.
"""

from __future__ import annotations

import argparse
import email.parser
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

#: PyPI's default per-file upload limit.
MAX_WHEEL_BYTES = 100 * 1000 * 1000
#: manylinux_2_28: AlmaLinux 8's glibc.
MAX_GLIBC = (2, 28)
#: What a wheel must contain, beyond its extensions: the JIT's sources, and the notices.
REQUIRED_FILES = (
    "oasr/_data/csrc/tvm_ffi_utils.h",
    "oasr/_data/csrc/templates/",
    "oasr/_data/include/oasr/",
    "oasr/_data/3rdparty/cutlass/include/cutlass/cutlass.h",
    "oasr/_data/3rdparty/cutlass/include/cute/tensor.hpp",
    "oasr/_data/3rdparty/cutlass/tools/util/include/",
    "oasr/_data/3rdparty/cutlass/LICENSE.txt",
    "oasr/tune/db/README.md",
    "{dist_info}/licenses/LICENSE",
    "{dist_info}/licenses/NOTICE",
    "{dist_info}/licenses/THIRD_PARTY_LICENSES.md",
)
#: Libraries the user's system provides (glibc, the compiler runtime).
SYSTEM_LIBS = {
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "librt.so.1",
    "libpthread.so.0",
    "libgcc_s.so.1",
    "libstdc++.so.6",
    "ld-linux-x86-64.so.2",
}
#: Libraries the user's torch provides; _C links them and must find them there.
TORCH_LIBS = {
    "libtorch.so",
    "libtorch_cpu.so",
    "libtorch_cuda.so",
    "libtorch_python.so",
    "libc10.so",
    "libc10_cuda.so",
    "libcudart.so.13",
}
ALLOWED_NEEDED = {"_C": SYSTEM_LIBS | TORCH_LIBS, "_core": SYSTEM_LIBS}
EXPECTED_RUNPATH = {"_C": "$ORIGIN/../torch/lib", "_core": None}


class Report:
    def __init__(self) -> None:
        self.failures: List[str] = []

    def check(self, ok: bool, what: str) -> bool:
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")
        if not ok:
            self.failures.append(what)
        return ok


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def _readelf(path: Path, *flags: str) -> str:
    return subprocess.run(
        ["readelf", "--wide", *flags, str(path)], check=True, capture_output=True, text=True
    ).stdout


def elf_facts(path: Path) -> Dict[str, object]:
    """NEEDED, RUNPATH/RPATH, the newest GLIBC version required, and whether it has debug info."""
    dynamic = _readelf(path, "-d")
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic)
    runpath = re.findall(r"\((?:RUNPATH|RPATH)\)\s+Library r(?:un)?path: \[([^\]]*)\]", dynamic)
    versions = re.findall(r"Name: GLIBC_(\d+)\.(\d+)", _readelf(path, "-V"))
    newest = max(((int(a), int(b)) for a, b in versions), default=(0, 0))
    debug = ".debug_info" in _readelf(path, "-S")
    return {
        "needed": needed,
        "runpath": runpath[0] if runpath else None,
        "glibc": newest,
        "debug": debug,
    }


def check_wheel_file(path: Path, report: Report) -> None:
    print(f"{path.name}")
    m = re.fullmatch(
        r"oasr_server-(?P<version>[^-]+)-(?P<py>cp3\d+)-(?P<abi>cp3\d+)-(?P<plat>.+)\.whl",
        path.name,
    )
    if not report.check(m is not None, "the filename is a CPython wheel of oasr_server"):
        return
    assert m is not None
    report.check(
        m["plat"] == "manylinux_2_28_x86_64",
        f"platform tag is manylinux_2_28_x86_64 (got {m['plat']})",
    )
    size = path.stat().st_size
    report.check(size <= MAX_WHEEL_BYTES, f"size {size / 1e6:.1f} MB <= PyPI's 100 MB limit")

    dist_info = f"oasr_server-{m['version']}.dist-info"
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        for required in REQUIRED_FILES:
            want = required.format(dist_info=dist_info)
            present = any(n == want or (want.endswith("/") and n.startswith(want)) for n in names)
            report.check(present, f"contains {want}")
        exts = {k: f"oasr/{k}.cpython-{m['py'][2:]}-x86_64-linux-gnu.so" for k in ("_C", "_core")}
        for name in exts.values():
            report.check(name in names, f"contains {name}")
        stray = [
            n
            for n in names
            if n.split("/")[0] in ("tests", "benchmarks", ".artifacts")
            or "__pycache__" in n
            or n.endswith(".pyc")
        ]
        report.check(not stray, f"no tests, benchmarks or bytecode ({stray[:3]})")
        vendored = [n for n in names if n.startswith("oasr_server.libs/")]
        report.check(not vendored, f"no vendored libraries ({vendored[:3]})")

        meta = email.parser.Parser().parsestr(zf.read(f"{dist_info}/METADATA").decode())
        report.check(
            meta["Requires-Python"] == "<3.14,>=3.10",
            f"Requires-Python {meta['Requires-Python']}",
        )
        torch_req = [r for r in meta.get_all("Requires-Dist") or [] if r.startswith("torch")]
        report.check(torch_req == ["torch<2.13,>=2.12"], f"Requires-Dist {torch_req}")
        report.check(
            meta["License-Expression"] == "Apache-2.0",
            f"License-Expression {meta['License-Expression']}",
        )

        with tempfile.TemporaryDirectory() as tmp:
            for key, name in exts.items():
                if name not in names:
                    continue
                so = Path(zf.extract(name, tmp))
                facts = elf_facts(so)
                glibc = ".".join(map(str, facts["glibc"]))  # type: ignore[arg-type]
                report.check(
                    facts["glibc"] <= MAX_GLIBC,  # type: ignore[operator]
                    f"{key}: newest glibc symbol GLIBC_{glibc} <= 2.28",
                )
                extra = sorted(set(facts["needed"]) - ALLOWED_NEEDED[key])  # type: ignore[arg-type]
                report.check(not extra, f"{key}: links only the system and torch ({extra})")
                report.check(
                    facts["runpath"] == EXPECTED_RUNPATH[key],
                    f"{key}: RUNPATH {facts['runpath']!r} (expected {EXPECTED_RUNPATH[key]!r})",
                )
                if key == "_core":
                    size_mb = so.stat().st_size / 1e6
                    report.check(not facts["debug"], f"_core: no debug info ({size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Installed checks
# ---------------------------------------------------------------------------


def _run(cmd: List[str], **kw) -> Tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return p.returncode, (p.stdout + p.stderr)


def check_installed(args: argparse.Namespace, report: Report) -> None:
    from importlib import metadata

    import torch

    import oasr
    from oasr.jit import env

    print(f"oasr {oasr.__version__} at {Path(oasr.__file__).parent}")
    report.check(
        oasr.__version__ == metadata.version("oasr-server"),
        f"oasr.__version__ {oasr.__version__} == the installed distribution's",
    )
    report.check(
        env.OASR_SOURCE_KIND == "bundled",
        f"the JIT reads the bundled sources ({env.OASR_SOURCE_KIND}: {env.OASR_PROJECT_ROOT})",
    )
    report.check(bool(env.OASR_CUTLASS_INCLUDE_DIRS), "CUTLASS headers found in the package")
    report.check(
        torch.__version__.startswith("2.12.") and str(torch.version.cuda).startswith("13."),
        f"torch {torch.__version__} with CUDA {torch.version.cuda} (2.12, CUDA 13)",
    )
    for module in ("oasr._C", "oasr._core"):
        try:
            __import__(module)
            ok, why = True, ""
        except Exception as exc:  # noqa: BLE001 - any failure to load is the finding
            ok, why = False, f": {exc}"
        report.check(ok, f"import {module}{why}")

    bindir = Path(sys.executable).parent
    for script in ("oasr", "oasr-server", "oasr-convert"):
        exe = shutil.which(script, path=str(bindir)) or shutil.which(script)
        if not report.check(exe is not None, f"console script {script} installed"):
            continue
        assert exe is not None
        code, out = _run([exe, "--help"], timeout=120)
        report.check(code == 0 and "usage" in out.lower(), f"{script} --help")

    if args.gpu:
        check_kernels(report)
    if args.transcribe:
        check_transcribe(args.transcribe[0], args.transcribe[1], report)


def check_kernels(report: Report) -> None:
    import torch

    if not report.check(torch.cuda.is_available(), "a CUDA device is visible"):
        return
    from oasr.functionals.gemm import gemm
    from oasr.functionals.norm import layer_norm
    from oasr.jit import env

    cache_files = list(env.OASR_JIT_DIR.rglob("*.so")) if env.OASR_JIT_DIR.exists() else []
    print(f"  JIT cache {env.OASR_JIT_DIR} ({len(cache_files)} libraries before)")
    torch.manual_seed(0)
    x = torch.randn(64, 256, device="cuda", dtype=torch.float16)
    w = torch.randn(256, device="cuda", dtype=torch.float16)
    b = torch.randn(256, device="cuda", dtype=torch.float16)
    t = time.time()
    y = layer_norm(x, w, b, 1e-5)
    torch.cuda.synchronize()
    took = time.time() - t
    ref = torch.nn.functional.layer_norm(x.float(), (256,), w.float(), b.float(), 1e-5)
    err = (y.float() - ref).abs().max().item()
    report.check(err < 1e-2, f"layer_norm: max error {err:.1e} ({took:.1f} s incl. compile)")

    a = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    m = torch.randn(512, 256, device="cuda", dtype=torch.float16)
    t = time.time()
    out = gemm(a, m, batch_invariant=True)  # CUTLASS only, never cuBLAS
    torch.cuda.synchronize()
    took = time.time() - t
    ref = a.float() @ m.float().t()
    rel = ((out.float() - ref).abs().max() / ref.abs().max()).item()
    report.check(rel < 1e-2, f"CUTLASS gemm: max relative error {rel:.1e} ({took:.1f} s)")


def check_transcribe(ckpt: str, audio: str, report: Report) -> None:
    exe = shutil.which("oasr", path=str(Path(sys.executable).parent)) or "oasr"
    t = time.time()
    # The transcript is stdout; the engine's log lines go to stderr.
    p = subprocess.run(
        [exe, "transcribe", audio, "--ckpt-dir", ckpt], capture_output=True, text=True, timeout=3600
    )
    took = time.time() - t
    text = p.stdout.strip()
    if p.returncode != 0:
        print(p.stderr[-2000:], file=sys.stderr)
    report.check(
        p.returncode == 0 and bool(text), f"oasr transcribe ({took:.0f} s): {text[:100]!r}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheels", nargs="*", type=Path, help="wheels to check statically")
    parser.add_argument("--installed", action="store_true", help="check the installed package")
    parser.add_argument("--gpu", action="store_true", help="also compile and run two kernels")
    parser.add_argument(
        "--transcribe", nargs=2, metavar=("CKPT", "AUDIO"), help="also run oasr transcribe"
    )
    args = parser.parse_args()
    if not args.wheels and not args.installed:
        parser.error("give wheels to check, or --installed")

    report = Report()
    for wheel in args.wheels:
        check_wheel_file(wheel, report)
    if args.installed:
        if Path.cwd().joinpath("oasr", "__init__.py").exists():
            parser.error("run --installed outside the checkout, or it imports the checkout")
        os.environ.setdefault("OASR_JIT_DIR", tempfile.mkdtemp(prefix="oasr-jit-"))
        check_installed(args, report)
    if report.failures:
        print(f"\n{len(report.failures)} check(s) failed:", file=sys.stderr)
        for f in report.failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
