# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Which CUDA architectures kernels are compiled for.

Two questions are answered here, and they are different questions:

* **What is the device?**  The JIT builds a module for one architecture, the one
  it will run on (:func:`current_device_capability`).
* **What is the list?**  A *portable* module -- one binary holding several
  architectures, chosen at run time -- and an ahead-of-time build take a list:
  ``OASR_CUDA_ARCH_LIST`` when it is set, else every visible device
  (:class:`CompilationContext`).

Neither creates a CUDA context when it can avoid one.  ``torch.cuda``'s device
queries initialize CUDA, and the package asks at *import* (the default tile of a
family depends on the architecture), so ``import oasr`` used to create a context
on the first GPU of every process that imported it: a client, a ``fork``-ing
data loader, a framework that wanted to choose the device itself.  The driver's
own tool answers the same question without one, so that is asked first.
"""

from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Optional, Sequence, Set, Tuple

__all__ = [
    "CompilationContext",
    "HostGpu",
    "current_device_capability",
    "forget_host_gpus",
    "host_gpus",
    "resolve_visible",
    "visible_capabilities_without_cuda",
    "visible_device_capabilities",
]

Capability = Tuple[int, int]

#: ``(index, uuid, capability)`` of one GPU as ``nvidia-smi`` lists it (PCI bus order).
HostGpu = Tuple[int, str, Capability]

#: The host's GPUs, asked once per process: they do not change under it.
#: ``None`` inside the list means the question could not be answered.
_HOST_GPUS: List[Optional[Tuple[HostGpu, ...]]] = []


def forget_host_gpus() -> None:
    """Ask the driver again on the next query (tests)."""
    _HOST_GPUS.clear()


def _parse_capability(text: str) -> Capability:
    major, _, minor = text.strip().partition(".")
    return int(major), int(minor or 0)


def host_gpus() -> Optional[Tuple[HostGpu, ...]]:
    """Every GPU on the host, from ``nvidia-smi``; ``None`` if it did not answer.

    No CUDA context is created.  The order is the PCI bus order, which is CUDA's
    own only under ``CUDA_DEVICE_ORDER=PCI_BUS_ID``.
    """
    if _HOST_GPUS:
        return _HOST_GPUS[0]
    gpus: Optional[Tuple[HostGpu, ...]]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        rows = []
        for line in out.strip().splitlines():
            index, uuid, cap = (field.strip() for field in line.split(","))
            rows.append((int(index), uuid, _parse_capability(cap)))
        gpus = tuple(rows)
    except Exception:  # noqa: BLE001 - absent, wedged or unparseable: all "unknown"
        gpus = None
    _HOST_GPUS.append(gpus)
    return gpus


def visible_capabilities_without_cuda() -> Optional[Tuple[List[Capability], bool]]:
    """:func:`resolve_visible` for this host and this process's environment."""
    return resolve_visible(
        host_gpus(),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("CUDA_DEVICE_ORDER", ""),
    )


def resolve_visible(
    gpus: Optional[Sequence[HostGpu]], visible: Optional[str], order: str
) -> Optional[Tuple[List[Capability], bool]]:
    """``(capabilities, ordered)`` of the CUDA-visible devices, or ``None`` if unknowable.

    *gpus* is the host's (``None``: the driver did not answer), *visible* the
    value of ``CUDA_VISIBLE_DEVICES`` (``None``: unset) and *order* that of
    ``CUDA_DEVICE_ORDER``.

    *ordered* says whether the list is indexed by CUDA ordinal.  With every GPU
    visible on a host that mixes architectures it is not -- CUDA enumerates
    fastest first unless ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` -- though the list is
    still the right *set* to compile for.  A numeric ``CUDA_VISIBLE_DEVICES`` on
    such a host names ordinals in that unknown order, so nothing can be said.
    """
    if gpus is None:
        return None
    pci_order = order.strip().upper() == "PCI_BUS_ID"
    uniform = len({cap for _, _, cap in gpus}) <= 1

    if visible is None:
        return [cap for _, _, cap in gpus], pci_order or uniform

    caps: List[Capability] = []
    # CUDA stops reading the list at its first empty or unknown entry.
    for token in (t.strip() for t in visible.split(",")):
        if not token:
            break
        if token.isdigit():
            index = int(token)
            if index >= len(gpus):
                break
            if not (pci_order or uniform):
                # An ordinal in CUDA's own order, which only CUDA knows: on a
                # host of mixed GPUs it could be any of them.
                return None
            caps.append(gpus[index][2])
        else:
            # A UUID, or an unambiguous prefix of one.  MIG devices are named by
            # their own UUIDs, which this list does not hold.
            matches = [cap for _, uuid, cap in gpus if uuid.startswith(token)]
            if len(matches) != 1:
                return None
            caps.append(matches[0])
    return caps, True


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def visible_device_capabilities() -> List[Capability]:
    """The capability of every CUDA-visible device; a set to compile for."""
    torch = _torch()
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        return [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    answer = visible_capabilities_without_cuda()
    if answer is not None:
        return answer[0]
    if torch is not None and torch.cuda.is_available():
        return [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    return []


def current_device_capability() -> Optional[Capability]:
    """The capability of the device kernels will run on, or ``None`` if there is none.

    The current CUDA device once CUDA is initialized.  Before that it is device
    0 of the visible list, which the driver can name without a context unless
    the visible GPUs differ and their CUDA order is unknown; only then is CUDA
    initialized to ask.
    """
    torch = _torch()
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        return tuple(torch.cuda.get_device_capability(torch.cuda.current_device()))  # type: ignore[return-value]
    answer = visible_capabilities_without_cuda()
    if answer is not None:
        caps, ordered = answer
        if caps and (ordered or len(set(caps)) == 1):
            return caps[0]
    if torch is not None and torch.cuda.is_available():
        return tuple(torch.cuda.get_device_capability(torch.cuda.current_device()))  # type: ignore[return-value]
    return None


class CompilationContext:
    """The architectures a multi-architecture build targets.

    ``OASR_CUDA_ARCH_LIST`` when it is set (``"8.0 9.0a 12.0a"``: spaces or
    commas), else every visible device.  A JIT module is pinned to the one
    device it runs on and does not read this; a *portable* module
    (:mod:`oasr.jit.portable`) and :mod:`oasr.aot` do.

    Parameters
    ----------
    cuda_arch_list : str, optional
        An explicit list, overriding the environment and the devices.
    """

    def __init__(self, cuda_arch_list: Optional[str] = None):
        if cuda_arch_list is None:
            cuda_arch_list = os.environ.get("OASR_CUDA_ARCH_LIST", "")
        if cuda_arch_list.strip():
            self.TARGET_CUDA_ARCHS = self._parse_arch_list(cuda_arch_list)
        else:
            self.TARGET_CUDA_ARCHS = self._detect_archs()

    @staticmethod
    def _parse_arch_list(arch_str: str) -> Set[Tuple[int, str]]:
        """Parse ``"8.0 9.0a, 10.0f"`` into ``{(8, "0"), (9, "0a"), (10, "0f")}``.

        A suffix is kept as written.  An entry without one gets the target this
        package builds that capability for (``9.0`` is ``9.0a``): compiled for
        the plain target, a Hopper kernel builds and then aborts where its
        ``wgmma`` atoms were preprocessed out.
        """
        archs: Set[Tuple[int, str]] = set()
        for token in arch_str.replace(",", " ").split():
            suffix = ""
            if token[-1].isalpha():
                suffix, token = token[-1], token[:-1]
            major_text, _, minor_text = token.partition(".")
            major, minor = int(major_text), int(minor_text or 0)
            if suffix:
                archs.add((major, f"{minor}{suffix}"))
            else:
                archs.add(CompilationContext._normalize(major, minor))
        return archs

    @staticmethod
    def _normalize(major: int, minor: int) -> Tuple[int, str]:
        """``(major, "minor+suffix")`` of the gencode target for a capability."""
        from oasr.jit.core import _gencode_target

        target = _gencode_target(major * 10 + minor, major)  # "80", "90a", "100f"
        return major, target[len(str(major)) :]

    @staticmethod
    def _detect_archs() -> Set[Tuple[int, str]]:
        """The visible devices' targets, without a CUDA context where possible."""
        return {
            CompilationContext._normalize(major, minor)
            for major, minor in visible_device_capabilities()
        }

    def gencode_targets(self, supported_major_versions: Optional[List[int]] = None) -> List[str]:
        """The ``compute_X`` / ``sm_X`` suffixes to build for, ascending (``["80", "90a"]``)."""
        picked = sorted(
            (major, minor_suffix)
            for major, minor_suffix in self.TARGET_CUDA_ARCHS
            if supported_major_versions is None or major in supported_major_versions
        )
        return [f"{major}{minor_suffix}" for major, minor_suffix in picked]

    def get_nvcc_flags_list(
        self, supported_major_versions: Optional[List[int]] = None
    ) -> List[str]:
        """One ``-gencode`` flag per target architecture.

        Parameters
        ----------
        supported_major_versions : list of int, optional
            Major SM versions the kernel supports (``[9, 10]`` for a Hopper-and-up
            one).  ``None`` keeps every target.

        Raises
        ------
        RuntimeError
            If no target is left.
        """
        targets = self.gencode_targets(supported_major_versions)
        if not targets:
            if supported_major_versions is not None:
                raise RuntimeError(
                    f"No supported CUDA architectures found for major versions "
                    f"{supported_major_versions}. Available: {sorted(self.TARGET_CUDA_ARCHS)}"
                )
            raise RuntimeError(
                "No CUDA architectures detected. Set OASR_CUDA_ARCH_LIST "
                "or ensure a CUDA-capable GPU is available."
            )
        return [f"-gencode=arch=compute_{t},code=sm_{t}" for t in targets]

    def get_sm_list(self) -> List[int]:
        """The targets as SM numbers, ascending (``[80, 90]``)."""
        sms: Dict[int, None] = {}
        for major, minor_suffix in self.TARGET_CUDA_ARCHS:
            digits = "".join(ch for ch in minor_suffix if ch.isdigit())
            sms[major * 10 + int(digits or "0")] = None
        return sorted(sms)
