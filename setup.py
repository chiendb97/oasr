#!/usr/bin/env python
"""Build steps for ``oasr-server``.  All package metadata is in ``pyproject.toml``.

What ``pyproject.toml`` cannot declare:

* ``oasr._C`` -- the CPU-side decoders and the alignment pass -- built by CMake
  (:class:`CMakeBuild`);
* the kernel sources the JIT compiles at run time, copied into the package
  (:class:`BuildPy`), because an installed ``oasr/`` has no checkout beside it.

``oasr._core``, the Rust serving core, is setuptools-rust's; it is configured
in ``pyproject.toml`` (``[[tool.setuptools-rust.ext-modules]]``).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent

#: Every architecture OASR builds for, when neither ``CUDA_ARCHITECTURES`` nor a
#: GPU says otherwise.  The same list as ``CMAKE_CUDA_ARCHITECTURES`` in
#: CMakeLists.txt and ``_TARGET_SMS`` in oasr/jit/core.py: Turing is the floor
#: (scripts/check_release_metadata.py holds the three together).
DEFAULT_CUDA_ARCHITECTURES = "75;80;86;89;90;100;120"

#: What the JIT compiles at run time, copied into an installed package under
#: ``oasr/_data/`` at the same relative paths -- ``oasr/jit/env.py`` reads it
#: there when the package has no checkout beside it.  CUTLASS contributes its
#: two include roots and its license, not the 1.9 GB submodule.
KERNEL_SOURCES = (
    "csrc",
    "include",
    "3rdparty/cutlass/include",
    "3rdparty/cutlass/tools/util/include",
    "3rdparty/cutlass/LICENSE.txt",
)


def bundle_kernel_sources(root: Path, dest: Path) -> None:
    """Copy :data:`KERNEL_SOURCES` from *root* into *dest*, replacing what is there."""
    missing = [rel for rel in KERNEL_SOURCES if not (root / rel).exists()]
    if missing:
        raise RuntimeError(
            f"cannot bundle the kernel sources: {', '.join(missing)} missing under {root}. "
            "In a checkout, run `git submodule update --init` (it provides 3rdparty/cutlass)."
        )
    if dest.exists():
        shutil.rmtree(dest)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git*")
    for rel in KERNEL_SOURCES:
        src, dst = root / rel, dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=ignore)
        else:
            shutil.copy2(src, dst)


class BuildPy(build_py):
    """``build_py`` that also bundles the kernel sources (:data:`KERNEL_SOURCES`)."""

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return  # an editable install compiles from the checkout itself
        bundle_kernel_sources(ROOT, Path(self.build_lib) / "oasr" / "_data")


def _torch_arch_list(cmake_archs: str) -> str:
    """``"80;90;100"`` -> ``"8.0;9.0;10.0"``: the CMake list in torch's spelling."""
    return ";".join(f"{a[:-1]}.{a[-1]}" for a in cmake_archs.split(";") if a)


class CMakeExtension(Extension):
    """A CMake extension module."""

    def __init__(self, name: str, sourcedir: str = ""):
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


def _find_k2_cmake_dir():
    """Return the directory containing k2Config.cmake.

    Search order:
    1. System-wide install at /usr/local/share/cmake/k2.
    2. pip package in site-packages (fallback for environments without submodule build).
    """
    import glob
    import site
    import sysconfig as _sc

    # 1. System-wide install (e.g. /usr/local/share/cmake/k2).
    system_cmakes = ["/usr/local/share/cmake/k2", "/opt/k2-install/share/cmake/k2"]
    for system_cmake in system_cmakes:
        if os.path.isfile(os.path.join(system_cmake, "k2Config.cmake")):
            return system_cmake

    # 2. pip package layout in site-packages.
    site_dirs = []
    for scheme in ("purelib", "platlib"):
        try:
            site_dirs.append(_sc.get_path(scheme))
        except Exception:
            pass
    try:
        site_dirs.extend(site.getsitepackages())
    except AttributeError:
        pass
    try:
        site_dirs.append(site.getusersitepackages())
    except AttributeError:
        pass

    for site_dir in dict.fromkeys(d for d in site_dirs if d):  # dedup, preserve order
        k2_pkg_dir = os.path.join(site_dir, "k2")
        if not os.path.isdir(k2_pkg_dir):
            continue
        # Standard k2 pip layout: k2/share/cmake/k2/k2Config.cmake
        for candidate in (
            os.path.join(k2_pkg_dir, "share", "cmake", "k2"),
            os.path.join(k2_pkg_dir, "cmake"),
            k2_pkg_dir,
        ):
            if os.path.isfile(os.path.join(candidate, "k2Config.cmake")):
                return candidate
        hits = glob.glob(os.path.join(k2_pkg_dir, "**", "k2Config.cmake"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    return None


def _find_torch_cmake_prefix():
    """Find torch cmake prefix, even inside pip's isolated build env."""
    try:
        import torch

        return torch.utils.cmake_prefix_path
    except ImportError:
        pass

    # In pip's isolated build env, torch isn't importable directly.
    # Probe the system site-packages for the torch cmake config.
    import sysconfig as _sc

    for scheme in ("purelib", "platlib"):
        site_dir = _sc.get_path(scheme)
        candidate = os.path.join(site_dir, "torch", "share", "cmake")
        if os.path.isdir(candidate):
            return candidate

    try:
        import site

        for site_dir in site.getsitepackages():
            candidate = os.path.join(site_dir, "torch", "share", "cmake")
            if os.path.isdir(candidate):
                return candidate
    except AttributeError:
        pass

    return None


def _detect_cuda_architectures() -> str:
    """Return a semicolon-separated list of CUDA SM versions for the host GPUs.

    Queries torch.cuda to find the actual device capabilities so we never pass
    an architecture that the installed CUDA toolkit does not support (e.g.
    compute_70 was dropped in CUDA 12.x).  Falls back to
    :data:`DEFAULT_CUDA_ARCHITECTURES` when CUDA is unavailable or the query
    fails -- a wheel builder has no GPU.
    """
    _FALLBACK = DEFAULT_CUDA_ARCHITECTURES
    try:
        import torch

        if not torch.cuda.is_available():
            return _FALLBACK
        archs: set[str] = set()
        for i in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(i)
            archs.add(f"{major}{minor}")
        return ";".join(sorted(archs)) if archs else _FALLBACK
    except Exception:
        return _FALLBACK


class CMakeBuild(build_ext):
    """Build extension using CMake."""

    def build_extension(self, ext: CMakeExtension) -> None:
        ext_dir = Path(self.get_ext_fullpath(ext.name)).parent.absolute()
        ext_dir.mkdir(parents=True, exist_ok=True)

        build_dir = Path(self.build_temp).absolute()
        build_dir.mkdir(parents=True, exist_ok=True)

        # CMake configuration
        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={ext_dir}",
            # FindPython's spelling, and pybind11's legacy one: build against the
            # interpreter pip is building for, not the first python3 on PATH.
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            "-DBUILD_PYTHON=ON",
        ]

        torch_prefix = _find_torch_cmake_prefix()
        if not torch_prefix:
            # Without this, the failure is CMake's `find_package(Torch)` trace,
            # which names no fix.  torch is not a build requirement on purpose:
            # _C must be built against the torch it will be loaded beside.
            raise RuntimeError(
                "oasr._C links libtorch, and no PyTorch was found in this build "
                "environment. Install it first, then build without isolation:\n"
                '    pip install "torch>=2.12,<2.13"\n'
                "    pip install --no-build-isolation -e .\n"
                "A released wheel (`pip install oasr-server`) needs neither step."
            )
        cmake_args.append(f"-DCMAKE_PREFIX_PATH={torch_prefix}")

        build_type = os.environ.get("CMAKE_BUILD_TYPE", "Release")
        cmake_args.append(f"-DCMAKE_BUILD_TYPE={build_type}")

        # CUDA architectures: honour explicit override, otherwise auto-detect
        # from available GPUs via PyTorch, else every architecture OASR builds.
        cuda_arch = os.environ.get("CUDA_ARCHITECTURES") or _detect_cuda_architectures()
        cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")
        # torch's CMake config replaces CMAKE_CUDA_ARCHITECTURES with -gencode
        # flags of its own, and with no GPU to detect its default list starts at
        # compute_50, which CUDA 13 removed ("nvcc fatal: Unsupported gpu
        # architecture").  Give it the same list, in its spelling.
        cmake_env = dict(os.environ)
        cmake_env.setdefault("TORCH_CUDA_ARCH_LIST", _torch_arch_list(cuda_arch))

        # A distributable wheel (ci/wheels/build.sh): no build-machine paths in
        # _C's RUNPATH.  Off for `pip install -e .`, whose _C keeps them.
        if os.environ.get("OASR_WHEEL_BUILD", "0") == "1":
            cmake_args.append("-DOASR_WHEEL=ON")

        if os.environ.get("OASR_USE_K2", "0") == "1":
            cmake_args.append("-DOASR_USE_K2=ON")
            # Resolve k2's CMake config dir and pass it explicitly so the
            # pip isolated-env CMake step doesn't need to import k2 itself.
            k2_cmake_dir = _find_k2_cmake_dir()
            if k2_cmake_dir:
                cmake_args.append(f"-Dk2_DIR={k2_cmake_dir}")
            else:
                raise RuntimeError(
                    "OASR_USE_K2=1 requires k2 to be installed. " "Run: pip install k2"
                )
            # K2 source tree for internal headers (k2/csrc/, k2/torch/csrc/).
            # Required by the streaming decoder.
            k2_src = os.environ.get("K2_SOURCE_DIR", "/opt/k2-src")
            if k2_src:
                cmake_args.append(f"-DK2_SOURCE_DIR={k2_src}")
        else:
            cmake_args.append("-DOASR_USE_K2=OFF")

        build_args = ["--config", build_type]

        if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
            cpu_count = os.cpu_count() or 1
            build_args.extend(["-j", str(cpu_count)])

        print(f"CMake configure: {' '.join(cmake_args)}")
        subprocess.check_call(
            ["cmake", ext.sourcedir] + cmake_args,
            cwd=build_dir,
            env=cmake_env,
        )

        print(f"CMake build: {' '.join(build_args)}")
        subprocess.check_call(
            ["cmake", "--build", "."] + build_args,
            cwd=build_dir,
            env=cmake_env,
        )


# egg_info refuses an `egg_base` that does not exist, and a fresh clone or an
# unpacked sdist has no build/ yet: every build from a clean tree stopped here
# ("'build' does not exist or is not a directory") before it compiled anything.
(ROOT / "build").mkdir(exist_ok=True)

setup(
    ext_modules=[CMakeExtension("oasr._C", sourcedir=".")],
    cmdclass={"build_ext": CMakeBuild, "build_py": BuildPy},
    # Keep egg-info metadata under build/ instead of polluting the source tree.
    options={"egg_info": {"egg_base": "build"}},
)
