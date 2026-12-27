#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Choose the one default GEMM configuration of an architecture from measurements.

``include/oasr/gemm/default_configs.inc`` holds one configuration per GPU
architecture: what a shape with no tuning entry runs, what a portable module
runs for every shape, and the fused CTC head's GEMM.  This is how a line of it
is chosen, and how to check one that is there.

Two commands::

    # Rank an architecture's candidates from tuner measurements (JSON lines,
    # as `oasr tune build` records them, one row per shape x config):
    python scripts/gemm_default_config.py rank runs/sm90/measurements.jsonl

    # Measure named candidates on *this* GPU, every one on every cell, then rank:
    python scripts/gemm_default_config.py measure --cells cells.jsonl \\
        --candidate b64x64x64_w32x32x64_s3 --candidate b32x64x64_w16x32x64_s4 \\
        --out direct.jsonl

**The score.**  A *cell* is one problem: ``(op, M, N, K, dtype)``.  A
candidate's slowdown in a cell is its time over the fastest kernel measured
there -- any kernel, cuBLAS included, so the reference does not move with the
candidate set.  Its score is the geometric mean of that over every cell.

**A cell a candidate was not measured in counts as that cell's slowest.**  The
tuner screens: it measures in each cell the candidates its cost model expects
to do well, so a candidate's measured cells are the ones that flatter it.
Averaging only those ranks a rarely measured tile above one measured
everywhere.  The pessimistic fill is an upper bound on the true slowdown, and
``coverage`` says how much of a score is bound rather than measurement; the
``measure`` command exists to replace the bound with numbers.

**Ties go to the candidate that does the grid's work soonest.**  The score
counts every cell once, so a 16-row problem weighs what a 65536-row one does:
right for a default, which must not be bad anywhere, and blind to where the
time is.  Candidates within ``--tie`` (2 %) of the best score are therefore
told apart by their total time over the cells all of them were measured in --
the tile that is as robust and finishes the large problems sooner.

**Who may be a default.**  A CUTLASS kernel of the architecture's own
generation, with no split along K (``split_k``, Stream-K, parallel split-K):
the default must compute a row from that row alone, whatever M is, and on the
2.x architectures that is the batch-invariant class
(``oasr.jit.gemm.is_batch_invariant``).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Cell = Tuple[str, int, int, int, str, int]


def read_measurements(paths: Iterable[Path]) -> Tuple[Dict[Cell, Dict[str, float]], Dict[str, Any]]:
    """``(cells, params)``: per cell the median of each config, and each config's parameters.

    A config measured more than once in a cell keeps its best-sampled row (the
    tuner's later stages re-measure the survivors with more repetitions).
    """
    cells: Dict[Cell, Dict[str, Tuple[float, int]]] = collections.defaultdict(dict)
    params: Dict[str, Any] = {}
    for path in paths:
        with open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                cell = (
                    row["op"],
                    int(row["M"]),
                    int(row["N"]),
                    int(row["K"]),
                    row.get("dtype", "bfloat16"),
                    int(row.get("batch", 1)),
                )
                name = row["config"]
                params.setdefault(name, row.get("params") or {})
                samples = int(row.get("n", 1))
                kept = cells[cell].get(name)
                if kept is None or samples >= kept[1]:
                    cells[cell][name] = (float(row["median_ms"]), samples)
    return {c: {n: v[0] for n, v in d.items()} for c, d in cells.items()}, params


def eligible(name: str, params: Dict[str, Any], lane: Optional[str] = None) -> bool:
    """Whether the config *name* may be a default (see the module docstring)."""
    p = params.get(name) or {}
    if p.get("kind", "cutlass") != "cutlass" or name in ("default", "fused", "torch"):
        return False
    if p.get("split_k", 1) != 1 or p.get("stream_k") or p.get("parallel_split_k"):
        return False
    return lane is None or p.get("lane") in (None, lane)


def rank(
    cells: Dict[Cell, Dict[str, float]],
    params: Dict[str, Any],
    *,
    lane: Optional[str] = None,
    names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Every eligible candidate (or *names*), best score first.

    Each row: ``score`` (geometric-mean slowdown, unmeasured cells filled with
    the cell's slowest), ``measured`` (the same over measured cells only),
    ``coverage`` and ``worst`` (the largest measured slowdown).
    """
    candidates = (
        list(names) if names is not None else sorted(n for n in params if eligible(n, params, lane))
    )
    rows = []
    for name in candidates:
        filled, measured, worst = [], [], 0.0
        for times in cells.values():
            best = min(times.values())
            if name in times:
                ratio = times[name] / best
                measured.append(math.log(ratio))
                filled.append(math.log(ratio))
                worst = max(worst, ratio)
            else:
                filled.append(math.log(max(times.values()) / best))
        if not measured:
            continue
        rows.append(
            {
                "config": name,
                "score": math.exp(sum(filled) / len(filled)),
                "measured": math.exp(sum(measured) / len(measured)),
                "coverage": len(measured) / len(cells),
                "worst": worst,
                "params": params.get(name) or {},
            }
        )
    return sorted(rows, key=lambda r: r["score"])


def pick(
    rows: Sequence[Dict[str, Any]], cells: Dict[Cell, Dict[str, float]], tie: float = 0.02
) -> Optional[Dict[str, Any]]:
    """The default *rows* (a :func:`rank` result) argue for, and why.

    The best score; among the candidates within *tie* of it, the one with the
    smallest total time over the cells every one of them was measured in.
    Returns that row with ``tied`` (the names it was told apart from) and
    ``total_ms`` (each tied candidate's total) added, or ``None`` for no rows.
    """
    if not rows:
        return None
    best = rows[0]["score"]
    tied = [r for r in rows if r["score"] <= best * (1.0 + tie)]
    names = [r["config"] for r in tied]
    shared = [times for times in cells.values() if all(n in times for n in names)]
    totals = {n: sum(times[n] for times in shared) for n in names}
    # With no cell in common there is nothing to tell them apart by: the score stands.
    winner = min(tied, key=lambda r: (totals[r["config"]], r["score"])) if shared else tied[0]
    return {**winner, "tied": names, "total_ms": totals, "shared_cells": len(shared)}


def print_pick(choice: Optional[Dict[str, Any]]) -> None:
    if choice is None:
        return
    if len(choice["tied"]) == 1:
        print(f"pick: {choice['config']} (no other candidate within the tie margin)")
        return
    totals = ", ".join(f"{n} {choice['total_ms'][n]:.2f} ms" for n in choice["tied"])
    print(
        f"pick: {choice['config']} -- tied on score with {len(choice['tied']) - 1} other(s); "
        f"total over the {choice['shared_cells']} cells all were measured in: {totals}"
    )


def native_lane(params: Dict[str, Any]) -> Optional[str]:
    """The architecture's own kernel generation: the lane most of its configs are in."""
    lanes = collections.Counter(p.get("lane") for p in params.values() if p.get("lane"))
    if not lanes:
        return None
    # sm_90 and sm_100 also measure the mma.sync kernels; their own lane is the
    # one that is not the Ampere one.
    own = [lane for lane in lanes if lane != "sm80_mma"]
    return own[0] if len(own) == 1 else lanes.most_common(1)[0][0]


def print_ranking(
    rows: Sequence[Dict[str, Any]], cells: int, top: int, marks: Dict[str, str]
) -> None:
    print(f"{cells} cells.  score = geometric-mean slowdown vs the best kernel of each cell")
    print(f"{'score':>7} {'measured':>9} {'coverage':>9} {'worst':>7}  config")
    shown = list(rows[:top]) + [r for r in rows[top:] if r["config"] in marks]
    for row in shown:
        mark = f"   <- {marks[row['config']]}" if row["config"] in marks else ""
        print(
            f"x{row['score']:6.3f} x{row['measured']:8.3f} {row['coverage']:8.1%} "
            f"x{row['worst']:6.2f}  {row['config']}{mark}"
        )


def _cmd_rank(args: argparse.Namespace) -> int:
    cells, params = read_measurements(args.measurements)
    if not cells:
        print("no measurements", file=sys.stderr)
        return 1
    lane = None if args.any_lane else (args.lane or native_lane(params))
    rows = rank(cells, params, lane=lane, names=args.candidate or None)
    marks = {"default": "the default when these were measured"}
    for name in args.mark or ():
        marks[name] = "marked"
    # The recorded default is ranked too, whatever it was: it is the baseline.
    if "default" in params and not any(r["config"] == "default" for r in rows):
        rows += rank(cells, params, names=["default"])
    choice = pick([r for r in rows if r["config"] != "default"], cells, args.tie)
    if args.json:
        print(
            json.dumps(
                {"cells": len(cells), "lane": lane, "ranking": rows, "pick": choice}, indent=1
            )
        )
    else:
        if lane:
            print(f"lane: {lane}")
        print_ranking(rows, len(cells), args.top, marks)
        print_pick(choice)
    return 0


def _cmd_measure(args: argparse.Namespace) -> int:
    import torch

    from oasr.jit.core import _get_target_sm
    from oasr.tune.gemm_tune import GemmCase, benchmark_case

    wanted = list(args.candidate)
    cases = [json.loads(line) for line in open(args.cells) if line.strip()]
    sku = {"name": torch.cuda.get_device_name(0)}
    sm = _get_target_sm()
    started = time.time()
    with open(args.out, "a") as out:
        for index, c in enumerate(cases):
            case = GemmCase(c["op"], c["M"], c["N"], c["K"], c.get("dtype", "bfloat16"))
            # Forced: no candidate is eliminated, so every one has a number in
            # every cell.  cuBLAS and the current default ride along as references.
            arms = wanted + ["torch", "default"]
            result = benchmark_case(case, only=arms, forced=arms, issue_cost=False)
            for name, m in result.results.items():
                if m.status != "ok":
                    continue
                row = {
                    "sm": sm,
                    "sku": sku,
                    "op": case.op,
                    "M": case.M,
                    "N": case.N,
                    "K": case.K,
                    "dtype": case.dtype,
                    "batch": 1,
                    "config": name,
                    "params": {"kind": "torch" if name == "torch" else "cutlass"},
                    "median_ms": m.median_ms,
                    "sigma_ms": m.sigma_ms,
                    "n": m.n,
                    "l2": result.l2_state,
                }
                out.write(json.dumps(row) + "\n")
            out.flush()
            for name, why in result.rejected.items():
                print(f"{case}: {name} not measured: {why}", file=sys.stderr)
            if index % 25 == 0:
                print(f"{index}/{len(cases)} cells, {time.time() - started:.0f} s", flush=True)
    cells, params = read_measurements([Path(args.out)])
    rows = rank(cells, params, names=wanted + ["default"])
    print_ranking(rows, len(cells), len(wanted) + 1, {})
    print_pick(pick([r for r in rows if r["config"] != "default"], cells, args.tie))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("rank", help="rank candidates from recorded measurements")
    r.add_argument("measurements", nargs="+", type=Path, help="measurement JSON-lines files")
    r.add_argument("--lane", help="only this kernel generation (default: the architecture's own)")
    r.add_argument("--any-lane", action="store_true", help="rank every generation together")
    r.add_argument("--candidate", action="append", help="rank only these (repeatable)")
    r.add_argument("--mark", action="append", help="always show this config (repeatable)")
    r.add_argument("--top", type=int, default=8)
    r.add_argument("--tie", type=float, default=0.02, help="scores this close are tied (0.02)")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=_cmd_rank)

    m = sub.add_parser("measure", help="measure named candidates on this GPU, on every cell")
    m.add_argument("--cells", required=True, type=Path, help="JSON lines of {op, M, N, K, dtype}")
    m.add_argument("--candidate", action="append", required=True, help="config name (repeatable)")
    m.add_argument("--out", required=True, type=Path, help="measurements are appended here")
    m.add_argument("--tie", type=float, default=0.02, help="scores this close are tied (0.02)")
    m.set_defaults(func=_cmd_measure)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
