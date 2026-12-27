# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The default GEMM and Conv2D configuration of each architecture, read from C++'s own table.

``include/oasr/gemm/default_configs.inc`` is one file with two readers.  The
dispatching headers include it (``oasr/gemm/default_config.h`` turns each line
into ``DefaultGemmConfig<SM>``); this module parses the same lines, and
:data:`oasr.jit.gemm.GEMM_DEFAULT` / :data:`oasr.jit.conv.CONV2D_DEFAULT` are
built from what it returns.  There used to be two tables -- the headers ran a
``16x128x64`` tile and Python a ``128x128x64`` one -- so the fixed-symbol
launchers, the fused CTC head and the generated variants did not agree on what
"the default kernel" was.

Only the table is read: no compiler and no device, so the CPU test job and
``python -m oasr.aot --list`` see the same values a GPU does.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Dict, NamedTuple, Tuple

from . import env

__all__ = [
    "TABLE",
    "DefaultConfig",
    "conv2d_default",
    "gemm_default",
    "table",
]

#: The table, relative to the include root (the checkout's, or an installed
#: package's copy of it).
TABLE = Path("oasr") / "gemm" / "default_configs.inc"

_MMA = ("sm", "block_m", "block_n", "block_k", "warp_m", "warp_n", "warp_k", "stages")

#: ``(family, lane)`` -> the field names of its macro, in argument order: the
#: file's own legend.  The macro is ``OASR_<FAMILY>_DEFAULT_<LANE>``.
FIELDS: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("gemm", "mma"): _MMA,
    ("gemm", "wgmma"): (
        "sm",
        "tile_m",
        "tile_n",
        "tile_k",
        "cluster_m",
        "cluster_n",
        "sms",
        "stages",
        "pingpong",
    ),
    ("conv2d", "mma"): _MMA,
    ("conv2d", "wgmma"): ("sm", "tile_m", "tile_n", "tile_k", "cluster_m", "cluster_n", "stages"),
}

_LINE = re.compile(r"^(OASR_(GEMM|CONV2D)_DEFAULT_(MMA|WGMMA))\(([^()]*)\)$")


class DefaultConfig(NamedTuple):
    """One line of the table: which family, which kernel generation, and its fields."""

    family: str  # "gemm" or "conv2d"
    lane: str  # "mma" (CUTLASS 2.x mma.sync) or "wgmma" (CUTLASS 3.x)
    fields: Dict[str, int]


def parse(text: str, origin: str = "<table>") -> Dict[Tuple[str, int], DefaultConfig]:
    """``(family, sm) -> config`` for every line of *text*.

    Strict on purpose: the C++ side sees whatever is written, so a line this
    cannot read -- a macro split across lines, a non-literal argument, an
    architecture listed twice -- is an error here rather than a default the
    two sides silently disagree on.
    """
    found: Dict[Tuple[str, int], DefaultConfig] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        match = _LINE.match(line)
        if match is None:
            raise ValueError(f"{origin}:{number}: not a default-config line: {raw!r}")
        macro, family, lane, body = match.groups()
        family, lane = family.lower(), lane.lower()
        names = FIELDS[(family, lane)]
        try:
            values = [int(v) for v in body.split(",")]
        except ValueError:
            raise ValueError(
                f"{origin}:{number}: {macro} takes integer literals: {raw!r}"
            ) from None
        if len(values) != len(names):
            raise ValueError(
                f"{origin}:{number}: {macro} takes {len(names)} arguments "
                f"({', '.join(names)}), got {len(values)}"
            )
        fields = dict(zip(names, values))
        key = (family, fields["sm"])
        if key in found:
            raise ValueError(f"{origin}:{number}: a second {key[0]} default for sm_{key[1]}")
        found[key] = DefaultConfig(family, lane, fields)
    return found


@functools.lru_cache(maxsize=1)
def table() -> Dict[Tuple[str, int], DefaultConfig]:
    """The parsed table.  Read once: the defaults are resolved at import."""
    path = env.OASR_INCLUDE_DIR / TABLE
    try:
        text = path.read_text()
    except OSError as exc:
        raise RuntimeError(
            f"the default GEMM configurations are read from {path}, which cannot be read "
            f"({exc}). It ships with the kernel sources: reinstall oasr-server, or in a "
            "checkout restore include/."
        ) from exc
    return parse(text, str(path))


def _lookup(family: str, sm: int) -> DefaultConfig:
    try:
        return table()[(family, sm)]
    except KeyError:
        known = sorted(s for f, s in table() if f == family)
        raise KeyError(
            f"no default {family} configuration for sm_{sm} in {TABLE} "
            f"(it lists {', '.join(f'sm_{s}' for s in known)})"
        ) from None


def gemm_default(sm: int) -> DefaultConfig:
    """The table's GEMM line for architecture family *sm* (75, 80, ..., 120)."""
    return _lookup("gemm", sm)


def conv2d_default(sm: int) -> DefaultConfig:
    """The table's Conv2D line for architecture family *sm*."""
    return _lookup("conv2d", sm)
