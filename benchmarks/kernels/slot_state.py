# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Slot-state gather / scatter -- ``oasr/functionals/slot_state.py``.

The ``torch`` arm is what the slot streaming backend ran before the batched
kernel: one ``index_select`` (gather) or ``index_copy_`` (scatter) per declared
state.  The default state set has a streaming Zipformer's shape -- 16 layers of
attention key / value, non-linear-attention and two convolution caches, an
embed cache and a per-slot counter: 98 states.
"""

from __future__ import annotations

import argparse
from typing import Any, Callable, Dict, List, Tuple

import torch

import oasr
from benchmarks.core.driver import Work, params_of

SUBROUTINES = ["gather", "scatter"]
INTERLEAVE = True
#: Every state is an output; the first one alone would pass a kernel that
#: dropped the other 97.
COMPARE_ALL_OUTPUTS = frozenset(SUBROUTINES)
#: A copy: anything but exact is a defect.
TOLERANCES = {"gather": (0.0, 0.0), "scatter": (0.0, 0.0)}

DEFAULT_CONFIGS: Dict[str, list] = {
    sub: [{"layers": 16, "slots": 65, "batch": b} for b in (8, 32, 64)] for sub in SUBROUTINES
}


def parse_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--layers", type=int, default=None, help="Encoder layers (6 states each)")
    parser.add_argument("--slots", type=int, default=65, help="Slot extent of every buffer")
    parser.add_argument("--batch", type=int, default=None, help="Active slots per step")


def resolve_configs(args: argparse.Namespace, subroutine: str) -> list:
    if args.layers is not None and args.batch is not None:
        return [{"layers": args.layers, "slots": args.slots, "batch": args.batch}]
    return DEFAULT_CONFIGS[subroutine]


def _state_set(layers: int) -> List[Tuple[Tuple[int, ...], int, torch.dtype]]:
    """``(per-stream shape, slot axis, dtype)``, a streaming Zipformer's mix."""
    states: List[Tuple[Tuple[int, ...], int, torch.dtype]] = [((3, 19, 128), 0, torch.float16)]
    for i in range(layers):
        left = 128 if i % 2 == 0 else 64
        states += [
            ((left, 128), 1, torch.float16),  # attention key
            ((1, left, 144), 1, torch.float16),  # non-linear attention
            ((left, 48), 1, torch.float16),  # value, first attention
            ((left, 48), 1, torch.float16),  # value, second attention
            ((15, 192), 0, torch.float16),  # convolution cache, first module
            ((15, 192), 0, torch.float16),  # convolution cache, second module
        ]
    states.append(((), 0, torch.int32))  # processed lengths
    return states


def _bytes_per_slot(layers: int) -> int:
    total = 0
    for shape, _axis, dtype in _state_set(layers):
        n = 1
        for d in shape:
            n *= d
        total += n * torch.empty((), dtype=dtype).element_size()
    return total


def build_fns(
    subroutine: str, cfg: dict, dtype: torch.dtype, args: argparse.Namespace
) -> Dict[str, Callable[[], Any]]:
    del dtype  # each state carries its own
    slots_n, batch = cfg["slots"], cfg["batch"]
    buffers, axes = [], []
    for shape, axis, sdt in _state_set(cfg["layers"]):
        full = (*shape[:axis], slots_n, *shape[axis:])
        buffers.append(torch.zeros(full, device="cuda", dtype=sdt))
        axes.append(axis)
    slots = torch.randperm(slots_n, device="cuda")[:batch]

    if subroutine == "gather":
        outs = oasr.slot_state_gather(buffers, slots, axes)
        return {
            "cuda": lambda: oasr.slot_state_gather(buffers, slots, axes, out=outs),
            "torch": lambda: [b.index_select(a, slots) for b, a in zip(buffers, axes)],
        }

    sources = [b.index_select(a, slots) + 1 for b, a in zip(buffers, axes)]

    def kernel() -> List[torch.Tensor]:
        oasr.slot_state_scatter(buffers, sources, slots, axes)
        return buffers

    def per_state() -> List[torch.Tensor]:
        for b, a, s in zip(buffers, axes, sources):
            b.index_copy_(a, slots, s)
        return buffers

    return {"cuda": kernel, "torch": per_state}


def describe(subroutine: str, cfg: dict, dtype: torch.dtype) -> Work:
    moved = cfg["batch"] * _bytes_per_slot(cfg["layers"])
    states = len(_state_set(cfg["layers"]))
    return Work(
        shape=f"{states} states x {cfg['batch']}/{cfg['slots']} slots",
        params=params_of(cfg),
        bytes=2 * moved,  # each byte read once and written once
    )
