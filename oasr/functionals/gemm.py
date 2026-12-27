# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Functional API for GEMM operations."""

import functools
import logging
from typing import Optional

import torch

# Module-attribute indirection, not ``from ... import``: the per-call
# ``from oasr.jit.gemm import select_default_config`` cost ~0.3 us of importlib
# machinery, but binding the name locally would also break monkeypatching of
# the heuristic at its source, which the dispatch tests rely on.
import oasr.jit.gemm as _jit_gemm
from oasr.api_logging import oasr_api
from oasr.jit.errors import VariantUnsupportedError
from oasr.tune import is_tuning_enabled

logger = logging.getLogger("oasr.functionals.gemm")


@functools.cache
def _get_gemm_module():
    """The GEMM variants: the pinned module, else the portable one under their names.

    The portable module has one launcher per operation, with a variant's
    signature, running the architecture's default configuration; it stands in
    only where the pinned module cannot be had (:mod:`oasr.jit.fallback`).
    """
    from oasr.jit import fallback
    from oasr.jit.gemm import gen_gemm_module

    return fallback.load_module(
        "gemm",
        gen_gemm_module(),
        # Their last argument is a split-K count: the default kernel does not split.
        adapt=lambda module: fallback.PortableVariants(module, {"gemm_": "gemm"}, one_slice=True),
    )


@functools.cache
def _get_bmm_module():
    from oasr.jit.gemm import gen_bmm_module

    return gen_bmm_module().build_and_load()


@functools.cache
def _get_group_gemm_module():
    from oasr.jit import fallback
    from oasr.jit.gemm import gen_group_gemm_module

    return fallback.load_module(
        "group_gemm",
        gen_group_gemm_module(),
        adapt=lambda module: fallback.PortableVariants(module, {"group_gemm_": "group_gemm"}),
    )


def _mark_tune_loaded() -> None:
    _jit_gemm.mark_tuning_module_loaded(_target_sm())


class _TwoModules:
    """Attribute lookup across the production module and the tuning module.

    The tuning module holds only the variants production lacks (see
    ``oasr.jit.gemm._level_configs`` for why never both), so a tuning-space
    variant is found in exactly one of them.  Non-variant attributes (the
    workspace-cache diagnostics) resolve from production; the cache itself is
    one process-wide state either way (a ``STB_GNU_UNIQUE`` static).
    """

    def __init__(self, production, tuning):
        self._production = production
        self._tuning = tuning

    def __getattr__(self, name):
        fn = getattr(self._production, name, None)
        if fn is None and self._tuning is not None:
            fn = getattr(self._tuning, name, None)
        if fn is None:
            raise AttributeError(name)
        return fn


def _load_tuning(gen, production):
    import oasr.jit.gemm as jg

    tuning = gen("tune").build_and_load() if jg.has_tuning_module() else None
    _mark_tune_loaded()
    return _TwoModules(production, tuning)


@functools.cache
def _get_gemm_tune_module():
    """Every GEMM variant of the tuning space (production + ``gemm_tune``)."""
    from oasr.jit.gemm import gen_gemm_module

    return _load_tuning(gen_gemm_module, _get_gemm_module())


@functools.cache
def _get_bmm_tune_module():
    from oasr.jit.gemm import gen_bmm_module

    return _load_tuning(gen_bmm_module, _get_bmm_module())


@functools.cache
def _get_group_gemm_tune_module():
    from oasr.jit.gemm import gen_group_gemm_module

    return _load_tuning(gen_group_gemm_module, _get_group_gemm_module())


@functools.cache
def _get_gemm_log_softmax_module():
    from oasr.jit import fallback
    from oasr.jit.gemm import gen_gemm_log_softmax_module

    # The same launcher either way: the portable build is this source without
    # an architecture pinned.
    return fallback.load_module("gemm_log_softmax", gen_gemm_log_softmax_module())


def _default_gemm_fn():
    from oasr.jit.gemm import GEMM_DEFAULT, gemm_func_name

    return getattr(_get_gemm_module(), gemm_func_name(GEMM_DEFAULT))


def _default_gemm_activation_fn():
    from oasr.jit.gemm import GEMM_DEFAULT, gemm_activation_func_name

    return getattr(_get_gemm_module(), gemm_activation_func_name(GEMM_DEFAULT))


def _default_bmm_fn():
    from oasr.jit.gemm import GEMM_DEFAULT, bmm_func_name

    return getattr(_get_bmm_module(), bmm_func_name(GEMM_DEFAULT))


def _default_group_gemm_fn():
    from oasr.jit.gemm import GEMM_DEFAULT, group_gemm_func_name

    return getattr(_get_group_gemm_module(), group_gemm_func_name(GEMM_DEFAULT))


@functools.cache
def _target_sm() -> int:
    from oasr.jit.core import _get_target_sm

    return _get_target_sm()


def _gemm_io(A: torch.Tensor, N: int, out: Optional[torch.Tensor]):
    """``(A, out)`` → ``(A_contig, out, M)``.  No reshaping: the launcher flattens.

    The ``contiguous()`` is not just a precondition the launchers impose — it is
    faster than the alternative, which is worth stating because it looks like a
    hidden cost.  Zipformer is the architecture that hits it: 11% of its GEMM
    calls arrive with ``A`` a ``(T, B, C)`` view of a contiguous ``(B, T, C)``,
    38 MiB of copies per 8 utterances, an upper bound of 3.2% of wall time.

    Dims 0 and 1 of that view cannot be merged, so ``A.reshape(M, K)`` would copy
    too; the only genuinely copy-free route is a strided *batched* GEMM, and that
    decomposes into ``T`` separate ``(B, C) @ (C, N)`` matmuls — four rows each.
    Measured at Zipformer's own shapes, graph-captured:

        T=478 B=4 C=192 N=192   copy + one GEMM  8.80 us   strided batched 11.63
        T=478 B=4 C=192 N=384   copy + one GEMM  9.13 us   strided batched 22.88
        T=295 B=4 C=192 N=768   copy + one GEMM  9.05 us   strided batched 27.35
        T=148 B=4 C=384 N=384   copy + one GEMM  5.83 us   strided batched 14.01

    So the copy *buys* 1.3-3.0x by turning a pathological batch of thin matmuls
    into one wide GEMM.  Removing it would be a regression.
    """
    if not A.is_contiguous():
        A = A.contiguous()
    if out is None:
        shape = A.shape
        out = A.new_empty(shape[0], N) if len(shape) == 2 else A.new_empty(*shape[:-1], N)
    return A, out, A.numel() // A.shape[-1]


@functools.cache
def _gemm_fn(compile_name: str, activation: bool):
    """Resolve a compiled GEMM variant by ``compile_name`` (cached → a stable
    callable per shape, which keeps CUDA-graph capture/replay deterministic).

    The production module first; a variant only the tuning space has resolves
    from the tuning module, and only once this process has loaded it (a tuner
    or ``oasr.autotune()`` did) -- production never compiles it on demand.
    """
    suffix = "_activation" if activation else ""
    name = f"gemm_{compile_name}{suffix}"
    fn = getattr(_get_gemm_module(), name, None)
    if fn is None and _target_sm() in _jit_gemm._TUNE_LOADED:
        fn = getattr(_get_gemm_tune_module(), name, None)
    if fn is None:
        raise AttributeError(f"no compiled GEMM variant {name}")
    return fn


def _tune_gemm_fn(compile_name: str, activation: bool):
    """A tuning-space GEMM variant, loading the tuning module if needed."""
    suffix = "_activation" if activation else ""
    return getattr(_get_gemm_tune_module(), f"gemm_{compile_name}{suffix}")


def _tune_bmm_fn(compile_name: str):
    """A tuning-space BMM variant, loading the tuning module if needed."""
    return getattr(_get_bmm_tune_module(), f"bmm_{compile_name}")


# ---------------------------------------------------------------------------
# Resolved-dispatch cache
# ---------------------------------------------------------------------------
#
# The choice is a pure function of ``(op, M, N, K, dtype)`` — that is what makes
# it CUDA-graph safe — so resolving it once per distinct shape is sufficient, and
# the per-call work drops to one dict lookup plus one identity compare.  Measured
# at the LSTM input projection (M=64, N=2560, K=640), per call:
#
#     select_default_config          0.56 us   dict get + str(dtype) + rule scan
#     choice.compile_name            0.72 us   a *property*, rebuilt every access
#     _gemm_fn(name, act) cache hit  0.08 us
#     getattr(choice, "split_k", 1)  ~0.1 us
#
# ``compile_name`` was the surprise: it looks like an attribute and is a list
# comprehension plus a ``"_".join``, so the "cached" variant lookup paid to
# rebuild its own cache key on every call.
#
# Keyed on the resolver's identity as well, because the dispatch tests
# monkeypatch ``oasr.jit.gemm.select_default_config`` and a shape-only cache
# would serve them the previous test's decision.  Holding the reference (rather
# than an ``id()``) also rules out address reuse after a patched lambda is
# collected.
_PLAN_CUTLASS = 0
#: A runner (``oasr.tune.runners``) bound for this shape: ``fn`` takes the op's
#: ``oasr.functionals.gemm_torch`` calling convention, output first.  cuBLAS --
#: the tuning file's ``"torch"`` kind -- is one; every further runner is another.
_PLAN_RUNNER = 1
_PLAN_FUSED = 2
_PLAN_DEFAULT = 3

#: The runner each plan kind dispatches to, for :func:`_record_runner`.
_KIND_RUNNER = {_PLAN_CUTLASS: "oasr_cutlass", _PLAN_FUSED: "oasr_fused"}

#: ``(op, activation, M, N, K, dtype)`` -> ``(resolver, kind, fn, split_k)``.
_PLANS: dict = {}

#: A model with a wide spread of M values (long-form, varlen) would otherwise
#: grow this without bound.  Rebuilding an entry costs ~1.4 us, so dropping the
#: whole table on overflow is cheaper than tracking recency.
_PLAN_CACHE_MAX = 4096

_PLAN_WARNED: set = set()


def _clear_plans() -> None:
    """Drop every memoised plan: a tuning-DB reload may change any selection."""
    _PLANS.clear()


def _register_reload_hook() -> None:
    from oasr.tune import database

    database.register_reload_hook(_clear_plans)


_register_reload_hook()


def _plan(op: str, activation: bool, M: int, N: int, K: int, dtype) -> tuple:
    """Resolve — and memoise — the dispatch decision for one shape.

    Returns ``(resolver, kind, fn, split_k)``.  ``kind`` is one of the
    ``_PLAN_*`` constants; ``fn`` is the compiled variant for ``_PLAN_CUTLASS``,
    the runner's bound callable for ``_PLAN_RUNNER``, and ``None`` otherwise.
    """
    resolver = _jit_gemm.select_default_config
    key = (op, activation, M, N, K, dtype)
    plan: Optional[tuple] = _PLANS.get(key)
    if plan is not None and plan[0] is resolver:
        return plan
    runner: Optional[str] = None
    try:
        from oasr.jit.gemm import GEMM_DEFAULT

        choice = resolver(op, M, N, K, dtype, _target_sm())
        from oasr.tune.runners import RunnerChoice, runner_of

        if choice == "torch" or isinstance(choice, RunnerChoice):
            # cuBLAS and every other runner: bound once per shape, when it is
            # first planned -- the call path only invokes ``fn``.

            r = runner_of("gemm", choice)
            if r is None:
                raise LookupError(f"no GEMM runner serves {choice!r}")
            plan = (resolver, _PLAN_RUNNER, r.bind(op, choice), 1)
            runner = r.name
        elif choice == "fused":
            plan = (resolver, _PLAN_FUSED, None, 1)
        elif choice is GEMM_DEFAULT and op == "gemm_log_softmax":
            # The CTC head's rule-less fallback is the fused launcher, not a
            # composed CUTLASS variant (see _dispatch_gemm_log_softmax).
            plan = (resolver, _PLAN_DEFAULT, None, 1)
        else:
            # split_k is a CUTLASS 2.x runtime argument; the SM90+ configs have
            # no such knob (their collective mainloop pipelines K itself), so it
            # is read defensively.  Reading it unconditionally used to raise
            # AttributeError on SM90 and the bare ``except`` turned that into a
            # silent fall-through -- which made the whole shape-aware rule table
            # inert on Hopper.
            name = choice.compile_name
            fn = _bmm_fn(name) if op == "bmm" else _gemm_fn(name, activation)
            plan = (resolver, _PLAN_CUTLASS, fn, getattr(choice, "split_k", 1))
    except Exception:
        # A shape pinned to the fixed default is a degradation, not a crash, and
        # it used to be completely silent.  Say it once per (op, N, K).
        plan = (resolver, _PLAN_DEFAULT, None, 1)
        wkey = (op, N, K)
        if wkey not in _PLAN_WARNED:
            _PLAN_WARNED.add(wkey)
            logger.warning(
                "GEMM dispatch for %s N=%d K=%d could not be resolved; "
                "using the fixed default variant",
                op,
                N,
                K,
                exc_info=True,
            )
    _record_runner(op, plan[1], runner)
    if len(_PLANS) >= _PLAN_CACHE_MAX:
        _PLANS.clear()
    _PLANS[key] = plan
    return plan


def _record_runner(op: str, kind: int, runner: Optional[str] = None) -> None:
    """Count the runner a new plan dispatches to (``oasr.tune.database.runner_counts``).

    The default kind is the fused launcher for the CTC head and the default
    CUTLASS variant everywhere else.  Never lets accounting break a dispatch.
    """
    if runner is None:
        if kind == _PLAN_DEFAULT:
            runner = "oasr_fused" if op == "gemm_log_softmax" else "oasr_cutlass"
        else:
            runner = _KIND_RUNNER.get(kind)
    if runner is None:
        return
    try:
        from oasr.tune.database import record_runner

        record_runner("gemm", op, runner)
    except Exception:  # noqa: BLE001
        logger.debug("could not record the GEMM runner for %s", op, exc_info=True)


def _downgrade(key: tuple, plan: tuple, exc: VariantUnsupportedError) -> None:
    """The planned variant refused its shape: dispatch the default from now on.

    *plan* replaces the memoised entry under *key* (same resolvers, default kind),
    so the refusal is paid once per shape rather than once per call.  Only a
    :class:`~oasr.jit.errors.VariantUnsupportedError` gets here -- nothing was
    launched -- and it is logged once per ``(op, N, K)``: a rule naming a variant
    that cannot run its own shape is a tuning bug, worth one line, not a silence.
    """
    _PLANS[key] = plan
    op, N, K = key[0], key[3], key[4]
    wkey = (op, N, K, "unsupported")
    if wkey not in _PLAN_WARNED:
        _PLAN_WARNED.add(wkey)
        logger.warning(
            "%s (%s M=%d N=%d K=%d); using the fixed default variant for this shape",
            exc,
            op,
            key[2],
            N,
            K,
        )


# ---------------------------------------------------------------------------
# Batch-invariant ("pinned") dispatch
# ---------------------------------------------------------------------------
#
# ``batch_invariant=True`` asks that every output row be bitwise independent of
# M -- of how many other rows share the launch.  The ordinary plan cannot give
# that: its choice (cuBLAS, split-K, Stream-K, a tile) is a function of M, and
# each changes the order a row is summed in.  The pinned plan only ever names a
# member of the class ``oasr.jit.gemm.is_batch_invariant`` defines, all of whose
# members compute the same bits, so it may still pick its tile from M.
#
# It shares ``_PLANS`` with the flag in the key, and records *both* resolvers it
# depends on (the pinned selector consults the tuned table first), for the same
# monkeypatching reason as ``_plan``.  ``(resolver, default_resolver, kind, fn)``.


def _plan_pinned(op: str, activation: bool, M: int, N: int, K: int, dtype) -> tuple:
    """Resolve -- and memoise -- the batch-invariant dispatch for one shape.

    Never degrades to a variant outside the class: a failure falls back to
    ``GEMM_DEFAULT`` only when that is itself batch-invariant (it is on every
    CUTLASS 2.x architecture), and re-raises otherwise.
    """
    resolver = _jit_gemm.select_batch_invariant_config
    default_resolver = _jit_gemm.select_default_config
    key = (op, activation, M, N, K, dtype, True)
    plan: Optional[tuple] = _PLANS.get(key)
    if plan is not None and plan[0] is resolver and plan[1] is default_resolver:
        return plan
    try:
        choice = resolver(op, M, N, K, dtype, _target_sm())
        if not _jit_gemm.is_batch_invariant(choice):
            raise RuntimeError(
                f"{getattr(resolver, '__name__', resolver)} returned {choice!r}, "
                f"which is not batch-invariant"
            )
        plan = (
            resolver,
            default_resolver,
            _PLAN_CUTLASS,
            _gemm_fn(choice.compile_name, activation),
        )
    except Exception:
        if not _jit_gemm.is_batch_invariant(_jit_gemm.GEMM_DEFAULT):
            raise
        plan = (resolver, default_resolver, _PLAN_DEFAULT, None)
        wkey = (op, N, K, "batch_invariant")
        if wkey not in _PLAN_WARNED:
            _PLAN_WARNED.add(wkey)
            logger.warning(
                "batch-invariant GEMM dispatch for %s N=%d K=%d could not be resolved; "
                "using the fixed default variant, which is itself batch-invariant",
                op,
                N,
                K,
                exc_info=True,
            )
    _record_runner(op, plan[2])
    if len(_PLANS) >= _PLAN_CACHE_MAX:
        _PLANS.clear()
    _PLANS[key] = plan
    return plan


def _dispatch_gemm_pinned(out, A, B, C, N, K, M) -> None:
    """``gemm(..., batch_invariant=True)``: a CUTLASS data-parallel variant, always.

    No cuBLAS, no split-K, no Stream-K -- and no fallback to the default unless
    the default is in the class too, since a silent fallback to a kernel whose
    rows depend on M is the one outcome this call exists to rule out.  Only a
    variant that refuses the shape falls back; a failed launch raises.
    """
    if M == 0:
        # No rows, nothing to pin -- and the CUTLASS launchers refuse an empty
        # grid, which the unpinned path only ever avoided by routing it to
        # cuBLAS.
        return
    plan = _plan_pinned("gemm", False, M, N, K, A.dtype)
    if plan[2] == _PLAN_CUTLASS:
        try:
            plan[3](out, A, B, C, 1)
            return
        except VariantUnsupportedError as exc:
            if not _jit_gemm.is_batch_invariant(_jit_gemm.GEMM_DEFAULT):
                raise
            key = ("gemm", False, M, N, K, A.dtype, True)
            _downgrade(key, (plan[0], plan[1], _PLAN_DEFAULT, None), exc)
    _default_gemm_fn()(out, A, B, C, 1)


def _dispatch_gemm_activation_pinned(out, A, B, C, activation_type, N, K, M) -> None:
    """``gemm_activation(..., batch_invariant=True)`` (see ``_dispatch_gemm_pinned``)."""
    if M == 0:
        return
    plan = _plan_pinned("gemm_activation", True, M, N, K, A.dtype)
    if plan[2] == _PLAN_CUTLASS:
        try:
            plan[3](out, A, B, C, activation_type, 1)
            return
        except VariantUnsupportedError as exc:
            if not _jit_gemm.is_batch_invariant(_jit_gemm.GEMM_DEFAULT):
                raise
            key = ("gemm_activation", True, M, N, K, A.dtype, True)
            _downgrade(key, (plan[0], plan[1], _PLAN_DEFAULT, None), exc)
    _default_gemm_activation_fn()(out, A, B, C, activation_type, 1)


#: Why a pinned call never goes through the autotuner, even with tuning on.
#: The tuner times every tactic of the space -- cuBLAS, serial and parallel
#: split-K, Stream-K -- per ``(M, N, K)`` and dispatches the fastest, so the
#: order a row is summed in would follow M (and, between processes, timing
#: noise), which is exactly what a ``batch_invariant=True`` caller asked to
#: rule out.  Its choices within the class are all equally exact, so there is
#: nothing for it to win that the selector does not already pick from.


def _check_runner_operands(
    out: torch.Tensor, A: torch.Tensor, C: Optional[torch.Tensor], M: int, N: int
) -> None:
    """What the launchers check (``CheckGemmOperands``), for the torch lane.

    A shape is routed to a kernel or to cuBLAS by a table the caller does not
    see, so both must refuse the same operands with the same exception.  Torch
    would take two of them: an ``[M, N]`` bias, which ``addmm`` adds whole where
    a kernel reads one row of N, and an ``out`` of another dtype, which it
    converts into.  Only this lane pays for the check; it is the rare one, at
    shapes where the product dwarfs it.
    """
    if out.dtype != A.dtype or out.device != A.device:
        raise TypeError("out must have the input's dtype and device")
    if out.shape[-1] != N or out.numel() != M * N:
        raise ValueError(
            f"out must hold {M} rows of {N} (A's leading dimensions, then N); "
            f"got shape {tuple(out.shape)}"
        )
    if C is not None and C.numel() != N:
        raise ValueError(
            f"bias must hold {N} elements, one per output channel (it is added to every "
            f"row); got shape {tuple(C.shape)}"
        )


def _dispatch_gemm(out, A, B, C, N, K, M) -> None:
    """Shape-aware non-tuning dispatch for ``gemm``.

    Picks a per-shape config via the heuristic rules (CUTLASS variant or torch/
    cuBLAS).  A variant that refuses the shape (``VariantUnsupportedError``, raised
    before anything launches) falls back to the fixed ``GEMM_DEFAULT``, and the plan
    remembers it.  Every other failure propagates: catching it relaunched the
    default over a CUDA error -- a sticky one then surfaced calls later, a
    non-sticky one (a variant that could never launch) only as a slowdown.

    ``A``/``out`` arrive N-D — the CUTLASS launchers flatten internally.  Only
    the cuBLAS escape needs 2-D views, and it is the rare branch (5 of 27 rules),
    so it pays for its own.  ``view``, not ``reshape``: the CUTLASS launchers
    refuse a non-contiguous ``out``, and ``reshape`` made the cuBLAS route accept
    one by writing the product into a copy the caller never sees.

    The decision itself is memoised per shape by :func:`_plan`; only the launch
    remains per-invocation.
    """
    plan = _plan("gemm", False, M, N, K, A.dtype)
    _, kind, fn, split_k = plan
    if kind == _PLAN_CUTLASS:
        try:
            fn(out, A, B, C, split_k)
            return
        except VariantUnsupportedError as exc:
            _downgrade(("gemm", False, M, N, K, A.dtype), (plan[0], _PLAN_DEFAULT, None, 1), exc)
    elif kind == _PLAN_RUNNER:
        _check_runner_operands(out, A, C, M, N)
        fn(out.view(M, N), A.view(M, K), B, C, 1)
        return
    _default_gemm_fn()(out, A, B, C, 1)


def _dispatch_gemm_activation(out, A, B, C, activation_type, N, K, M) -> None:
    """Shape-aware non-tuning dispatch for ``gemm_activation`` (see ``_dispatch_gemm``)."""
    plan = _plan("gemm_activation", True, M, N, K, A.dtype)
    _, kind, fn, split_k = plan
    if kind == _PLAN_CUTLASS:
        try:
            fn(out, A, B, C, activation_type, split_k)
            return
        except VariantUnsupportedError as exc:
            key = ("gemm_activation", True, M, N, K, A.dtype)
            _downgrade(key, (plan[0], _PLAN_DEFAULT, None, 1), exc)
    elif kind == _PLAN_RUNNER:
        _check_runner_operands(out, A, C, M, N)
        fn(out.view(M, N), A.view(M, K), B, C, activation_type, 1)
        return
    _default_gemm_activation_fn()(out, A, B, C, activation_type, 1)


@functools.cache
def _bmm_fn(compile_name: str):
    """Resolve a compiled BMM variant by ``compile_name`` (cached, graph-safe)."""
    name = f"bmm_{compile_name}"
    fn = getattr(_get_bmm_module(), name, None)
    if fn is None and _target_sm() in _jit_gemm._TUNE_LOADED:
        fn = getattr(_get_bmm_tune_module(), name, None)
    if fn is None:
        raise AttributeError(f"no compiled BMM variant {name}")
    return fn


@functools.cache
def _general_bmm_fn():
    """Resolve the general (strided / unaligned) CUTLASS BMM dispatcher."""
    return _get_bmm_module().bmm


def _general_bmm_shapes(A, B, out):
    """``(out, output_shape, M, N, K)`` for the 3-D/4-D broadcasting cases.

    Off the hot path on purpose — every caller that reaches this has at least one
    4-D operand, which is a shape the pre-KG5 contract could not express at all.
    """
    a_batch = A.shape[:-2]
    b_batch = B.shape[:-2]
    if not 1 <= len(a_batch) <= 2 or not 1 <= len(b_batch) <= 2:
        raise ValueError(f"bmm expects 3-D or 4-D operands, got A={A.ndim}D and B={B.ndim}D")
    M, K = A.shape[-2], A.shape[-1]
    N, b_k = B.shape[-2], B.shape[-1]
    if b_k != K:
        raise ValueError(f"bmm contraction mismatch: A has K={K}, B has K={b_k}")

    width = max(len(a_batch), len(b_batch))
    a_padded = (1,) * (width - len(a_batch)) + tuple(a_batch)
    b_padded = (1,) * (width - len(b_batch)) + tuple(b_batch)
    for x, y in zip(a_padded, b_padded):
        if x != y and x != 1 and y != 1:
            raise ValueError(
                f"bmm batch dimensions are not broadcastable: "
                f"A{tuple(a_batch)} vs B{tuple(b_batch)}"
            )
    output_shape = (*(max(x, y) for x, y in zip(a_padded, b_padded)), M, N)
    if out is None:
        out = torch.empty(output_shape, device=A.device, dtype=A.dtype)
    elif out.shape != output_shape:
        raise ValueError(f"bmm out has shape {tuple(out.shape)}, expected {output_shape}")
    return out, output_shape, M, N, K


def _dispatch_bmm(out, A, B, N, K) -> None:
    """Shape-aware non-tuning dispatch for ``bmm``.

    The rule table is keyed on ``("bmm", N, K)`` with M thresholds (the batch
    dimension is not part of the key).  BMM has no Stream-K / parallel split-K
    variants and no runtime split-K argument, so a rule choice only selects a
    tile.  A tile that refuses the shape falls through to the fixed default, as
    in :func:`_dispatch_gemm`; any other failure propagates.
    """
    M = A.shape[1]
    plan = _plan("bmm", False, M, N, K, A.dtype)
    _, kind, fn, _sk = plan
    if kind == _PLAN_CUTLASS:
        try:
            fn(out, A, B)
            return
        except VariantUnsupportedError as exc:
            _downgrade(("bmm", False, M, N, K, A.dtype), (plan[0], _PLAN_DEFAULT, None, 1), exc)
    elif kind == _PLAN_RUNNER:
        fn(out, A, B)
        return
    _default_bmm_fn()(out, A, B)


def _log_softmax_inplace(out2d) -> None:
    """Row-wise in-place log_softmax via the OASR online kernel."""
    from oasr.functionals.softmax import _get_softmax_module

    _get_softmax_module().log_softmax(out2d, out2d)


def _dispatch_gemm_log_softmax(out, A, B, C, N, K, M) -> None:
    """Shape-aware non-tuning dispatch for ``gemm_log_softmax`` (the CTC head).

    Choices (per the ``("gemm_log_softmax", N, K)`` rules):
      * ``"torch"``   — cuBLAS addmm + torch log_softmax (in place);
      * ``"fused"``   — the legacy single-call CUTLASS launcher (fixed 16x128
        tile; best at tiny streaming M);
      * a ``CutlassGemmConfig`` — that GEMM variant composed with the OASR
        online log_softmax kernel on the same buffer (identical numerics to
        the fused path, but the GEMM tile is shape-selected).

    Falls back to the legacy fused launcher (the historical behaviour) when no
    rule matches, or when the rule's GEMM variant refuses the shape; any other
    failure propagates (see :func:`_dispatch_gemm`).

    An unaligned ``N``/``K`` used to be quietly rerouted to cuBLAS here, which
    made this the one GEMM entry point with a different contract from the rest
    of the family — ``gemm`` failed on the same input.  The launchers now all
    raise the same actionable error (``CheckGemmOperands``), and the fix is
    to pad the projection at the model layer, which every in-tree caller does.
    """
    plan = _plan("gemm_log_softmax", False, M, N, K, A.dtype)
    _, kind, fn, split_k = plan
    if kind == _PLAN_RUNNER:
        _check_runner_operands(out, A, C, M, N)
        fn(out.view(M, N), A.view(M, K), B, C, 1)
        return
    if kind == _PLAN_CUTLASS:
        try:
            fn(out, A, B, C, split_k)
        except VariantUnsupportedError as exc:
            key = ("gemm_log_softmax", False, M, N, K, A.dtype)
            _downgrade(key, (plan[0], _PLAN_DEFAULT, None, 1), exc)
        else:
            # The online log_softmax kernel normalises the trailing dim, so it
            # takes the N-D buffer as-is.
            _log_softmax_inplace(out)
            return
    _get_gemm_log_softmax_module().gemm_log_softmax(out, A, B, C, 1)


@oasr_api
def gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    C: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """A linear projection: ``D = A @ B.T + C``.

    Args:
        A: Input tensor [M, K] or [batch, M', K].
        B: Input tensor [N, K].
        C: Optional bias row [N], added to every output row.
        out: Optional pre-allocated output tensor: A's leading dimensions,
            then N.  A wrong shape, dtype or device is refused (``ValueError``
            / ``TypeError``), never written past.
        batch_invariant: Pin the result: every output row is bitwise
            independent of M (how many rows share the launch), at any M
            including below the layer's row floor.  Runs only CUTLASS 2.x
            data-parallel variants (``oasr.jit.gemm.is_batch_invariant``) --
            never cuBLAS, split-K, Stream-K or the autotuner -- and raises
            rather than fall back where none is compiled.  fp16/bf16 on CUDA,
            both dims 8-aligned, like the kernel path itself.

    Returns:
        Output tensor [M, N].
    """
    K = A.shape[-1]
    N = B.shape[0]
    A, out, M = _gemm_io(A, N, out)

    if batch_invariant:
        # Before the tuner on purpose -- see the note above _dispatch_gemm.
        _dispatch_gemm_pinned(out, A, B, C, N, K, M)
        return out

    if is_tuning_enabled():
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("gemm", "gemm"),
            shape_sig=(M, N, K),
            dtype=A.dtype,
            device=A.device,
            runner_args=(out.view(-1, N), A.view(-1, K), B, C),
        )
        return out

    _dispatch_gemm(out, A, B, C, N, K, M)
    return out


@oasr_api
def bmm(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched matrix multiplication: ``D = A @ B.transpose(-1, -2)``.

    One or two batch dimensions, broadcast against each other.  ``B`` is the
    logical ``[..., N, K]`` operand — the historical OASR contract, and
    CUTLASS's ColumnMajor layout — but it may be contiguous along *either*
    trailing axis, so a permuted view is accepted without materializing a
    transpose.  N and K are arbitrary; contiguous 3-D alignment-8 problems stay
    on the tuned tile lane.

    Args:
        A: Input ``[..., M, K]`` with one or two batch dimensions.
        B: Input ``[..., N, K]``.
        out: Optional pre-allocated output tensor.

    Returns:
        Output ``broadcast(batch shapes) + (M, N)``.
    """
    # Python cost is the metric that matters here, so the pre-KG5 shape — two
    # 3-D operands — gets its own minimal branch and never touches the general
    # broadcast machinery.  That is not premature: a Zipformer forward is
    # host-issue-bound at every batch size measured (wall time == enqueue time
    # up to batch 32), and measured against `main`, routing the 3-D case through
    # the general shape code cost **+2.0 us per call, 1.15x geomean** on exactly
    # the shapes that were supported before.  Kernel time was unchanged; all of
    # it was argument handling.  Hence: no `shape[:-2]` slices (each allocates a
    # tuple), no helper frame around the lane test, and `torch.Size` compared
    # directly to a tuple rather than through `tuple()`.
    if A.ndim == 3 and B.ndim == 3:
        a_batch, M, K = A.shape
        b_batch, N, b_k = B.shape
        if b_k != K:
            raise ValueError(f"bmm contraction mismatch: A has K={K}, B has K={b_k}")
        if a_batch == b_batch:
            batch = a_batch
        elif a_batch == 1 or b_batch == 1:
            batch = a_batch if b_batch == 1 else b_batch
        else:
            raise ValueError(
                f"bmm batch dimensions are not broadcastable: A({a_batch},) vs B({b_batch},)"
            )
        if out is None:
            # `torch.empty` with varargs, and no shape tuple built at all: this
            # is the branch every caller that does not pre-allocate takes.
            out = torch.empty(batch, M, N, device=A.device, dtype=A.dtype)
            out_is_contiguous = True  # by construction, so do not go ask it
        else:
            if out.shape != (batch, M, N):
                raise ValueError(f"bmm out has shape {tuple(out.shape)}, expected {(batch, M, N)}")
            out_is_contiguous = out.is_contiguous()
        # The tuned lane's contract, inlined.  Cheapest clauses first: the batch
        # compare and the two remainders are integer work, `is_contiguous()`
        # crosses into C++ and was 0.07 us a call.
        use_aligned = (
            a_batch == b_batch
            and N % 8 == 0
            and K % 8 == 0
            and out_is_contiguous
            and A.is_contiguous()
            and B.is_contiguous()
        )
    else:
        out, output_shape, M, N, K = _general_bmm_shapes(A, B, out)
        # A 4-D operand always broadcasts to a 4-D output, so the 3-D tuned lane
        # is unreachable from here and does not need re-testing.
        use_aligned = False

    if is_tuning_enabled() and use_aligned:
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("gemm", "bmm"),
            shape_sig=(A.shape[0], M, N, K),
            dtype=A.dtype,
            device=A.device,
            runner_args=(out, A, B),
        )
        return out

    if use_aligned:
        _dispatch_bmm(out, A, B, N, K)
    else:
        _general_bmm_fn()(out, A, B)
    return out


@oasr_api
def group_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    offset: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Grouped GEMM with variable problem sizes.

    Args:
        A: Input tensor [L, K].
        B: Input tensor [B, N, K].
        offset: Offset tensor [B] (cumulative row counts).
        out: Optional pre-allocated output tensor.

    Returns:
        Output tensor [L, N].
    """
    L, K = A.shape
    B_count = B.shape[0]
    N = B.shape[1]
    if out is None:
        out = torch.empty(L, N, device=A.device, dtype=A.dtype)

    from oasr.tune import is_tuning_enabled

    if is_tuning_enabled():
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("gemm", "group_gemm"),
            shape_sig=(L, B_count, N, K),
            dtype=A.dtype,
            device=A.device,
            runner_args=(out, A, B, offset),
        )
        return out

    _default_group_gemm_fn()(out, A, B, offset)
    return out


@oasr_api
def gemm_activation(
    A: torch.Tensor,
    B: torch.Tensor,
    C: Optional[torch.Tensor] = None,
    activation_type: int = 2,
    out: Optional[torch.Tensor] = None,
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """GEMM with fused activation: D = activation(A @ B + C).

    Args:
        A: Input tensor [M, K] or [batch, M', K].
        B: Input tensor [N, K].
        C: Optional bias row [N], added to every output row.
        activation_type: Activation type (0=RELU, 1=tanh-GELU, 2=SWISH,
            4=exact-erf GELU).
        out: Optional pre-allocated output tensor.
        batch_invariant: Pin the result so every output row is bitwise
            independent of M; see :func:`gemm`.

    Returns:
        Output tensor [M, N].
    """
    K = A.shape[-1]
    N = B.shape[0]
    A, out, M = _gemm_io(A, N, out)

    if batch_invariant:
        # Before the tuner on purpose -- see the note above _dispatch_gemm.
        _dispatch_gemm_activation_pinned(out, A, B, C, activation_type, N, K, M)
        return out

    if is_tuning_enabled():
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("gemm", "gemm_activation"),
            shape_sig=(M, N, K),
            dtype=A.dtype,
            device=A.device,
            runner_args=(out.view(-1, N), A.view(-1, K), B, C, activation_type),
        )
        return out

    _dispatch_gemm_activation(out, A, B, C, activation_type, N, K, M)
    return out


@oasr_api
def gemm_log_softmax(
    A: torch.Tensor,
    B: torch.Tensor,
    C: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused GEMM + log_softmax: D = log_softmax(A @ B.T + C, dim=-1).

    Drop-in replacement for ``F.log_softmax(F.linear(A, B, C), dim=-1)`` such
    as the CTC head ``F.log_softmax(self.ctc_lo(hidden_states), dim=2)``.

    Args:
        A: Activations [*, K]. Leading dims are flattened to M = prod(A.shape[:-1]).
        B: Weight matrix [N, K] (e.g. ``nn.Linear.weight``).
        C: Optional bias [N], broadcast over rows.
        out: Optional pre-allocated output [*, N] with A's dtype.

    Returns:
        Output tensor with the same leading shape as A and last dim N.
    """
    K = A.shape[-1]
    N = B.shape[0]
    A, out, M = _gemm_io(A, N, out)

    if is_tuning_enabled():
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("gemm", "gemm_log_softmax"),
            shape_sig=(M, N, K),
            dtype=A.dtype,
            device=A.device,
            runner_args=(out.view(-1, N), A.view(-1, K), B, C),
        )
        return out

    _dispatch_gemm_log_softmax(out, A, B, C, N, K, M)
    return out
