# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Every environment variable OASR reads, declared once.

The server's flags are not here: each of those is a flag first and a variable
by rule (``--max-batch-size`` is ``OASR_MAX_BATCH_SIZE``; ``oasr-server --help``
lists them).  These are the variables with no flag: what the JIT builds, where
things are kept, which kernel lane runs, and the switches that put an old path
back so a regression can be attributed to the new one.

One table because there were three -- the code, a hand-written list in
``AGENTS.md`` and whatever the docs mentioned -- and they had drifted: five
variables were documented nowhere, and for fourteen no test named them.

* ``scripts/gen_docs.py`` writes the reference in ``AGENTS.md`` and
  ``docs/environment.md`` from :data:`SWITCHES`.
* ``tests/engine/test_switches.py`` holds the table to the code (a variable
  read and not declared fails, and so does one declared and no longer read),
  to its tests (a switch with two arms names the test that runs both) and to
  its dates (a rollback switch whose release has come has to go, or be given
  a reason to stay).

Plain data: nothing here imports torch, so the documentation generator and a
CPU-only test can load it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

#: What a variable is for, in the order the reference lists them.
KINDS: Dict[str, str] = {
    "build": "What the JIT compiles, and with what",
    "path": "Where things are kept",
    "select": "Which lane or back-end runs",
    "rollback": "An old path kept beside its replacement",
    "tool": "Diagnostics",
    "client": "Credentials",
}

#: The kinds with two arms that must both be run by a test.
TWO_ARMED = ("select", "rollback")


@dataclass(frozen=True)
class Switch:
    """One environment variable."""

    name: str
    #: A key of :data:`KINDS`.
    kind: str
    #: What it does and the values it takes, as the reference prints it.
    purpose: str
    #: The file that reads it.
    read_by: str
    #: The module-level name its value lands in, when a test toggles that
    #: rather than the variable (most are read once, at import).
    flag: Optional[str] = None
    #: The test file that runs both arms.
    tested_by: Optional[str] = None
    #: What that file is known to contain when it names neither the variable
    #: nor ``flag``.
    evidence: Optional[str] = None
    #: ``rollback`` only: the first release the old path may be gone from.  A
    #: rollback switch is a debt with a date; one that outlives it is a second
    #: implementation nobody chose to keep.
    remove_in: Optional[str] = None


SWITCHES: Tuple[Switch, ...] = (
    Switch(
        name="CUDA_ARCHITECTURES",
        kind="build",
        read_by="setup.py",
        purpose="SM targets for the build (e.g. `80` or `80;86`)",
    ),
    Switch(
        name="OASR_CUDA_ARCH_LIST",
        kind="build",
        read_by="oasr/compilation_context.py",
        purpose=(
            "The architecture(s) to compile for, instead of the visible devices'. One entry "
            "(`9.0a`) is the JIT's target: cross-compiling on a machine without that GPU. "
            "Several (`8.0 9.0a 12.0a`) are the list of a portable module and of an "
            "ahead-of-time build (`python -m oasr.aot`); the JIT ignores a list"
        ),
    ),
    Switch(
        name="OASR_EXTRA_CFLAGS",
        kind="build",
        read_by="oasr/jit/cpp_ext.py",
        purpose=(
            "Extra flags for the host compiler of a JIT build, shell-quoted. They are part of the "
            "cache key"
        ),
    ),
    Switch(
        name="OASR_EXTRA_CUDAFLAGS",
        kind="build",
        read_by="oasr/jit/cpp_ext.py",
        purpose=(
            "Extra flags for `nvcc` in a JIT build, shell-quoted. They are part of the cache key"
        ),
    ),
    Switch(
        name="OASR_EXTRA_LDFLAGS",
        kind="build",
        read_by="oasr/jit/cpp_ext.py",
        purpose=(
            "Extra flags for the link of a JIT build, shell-quoted. They are part of the cache "
            "key"
        ),
    ),
    Switch(
        name="OASR_NVCC",
        kind="build",
        read_by="oasr/jit/cpp_ext.py",
        purpose=(
            "The `nvcc` to compile kernels with, when it is not the one in the CUDA toolkit found"
        ),
    ),
    Switch(
        name="OASR_GEMM_COMPILE_SET",
        kind="build",
        read_by="oasr/jit/gemm.py",
        flag="_COMPILE_SET",
        purpose=(
            "Which GEMM configs the JIT compiles: `tuned` (default: the ones the tuning tables, "
            "the untuned default and the coverage basis name) or `all` (the whole tuning space)"
        ),
    ),
    Switch(
        name="OASR_GEMM_STREAMK",
        kind="build",
        read_by="oasr/jit/gemm.py",
        purpose=("`0` skips compiling the Stream-K GEMM variants"),
    ),
    Switch(
        name="OASR_GEMM_SPLITK_PARALLEL",
        kind="build",
        read_by="oasr/jit/gemm.py",
        purpose=("`0` skips compiling the parallel split-K GEMM variants"),
    ),
    Switch(
        name="OASR_DISABLE_JIT",
        kind="build",
        read_by="oasr/jit/core.py",
        purpose=(
            "`1` forbids compiling: a kernel module that is neither precompiled (`OASR_AOT_DIR`) "
            "nor in the JIT cache gives way to another backend that computes the same function, or, "
            "where there is none, raises `JitDisabledError` naming it. For an image whose kernels "
            "were built ahead of time (`python -m oasr.aot`)"
        ),
    ),
    Switch(
        name="OASR_USE_K2",
        kind="build",
        read_by="CMakeLists.txt",
        purpose=(
            "`1` builds the k2-backed WFST decoder (needs `pip install k2` + `K2_SOURCE_DIR`)"
        ),
    ),
    Switch(
        name="OASR_JIT_DIR",
        kind="path",
        read_by="oasr/jit/env.py",
        purpose=(
            "Where compiled kernels are cached (default `~/.cache/oasr/jit`). The container image "
            "sets it inside its `/cache` volume"
        ),
    ),
    Switch(
        name="OASR_AOT_DIR",
        kind="path",
        read_by="oasr/jit/artifacts.py",
        purpose=(
            "Where precompiled kernel modules are looked for before the JIT cache: one or more "
            "directories written by `python -m oasr.aot` (a provider, or a directory of them), "
            "separated like `PATH`. Read-only. A module is loaded from one only when its sources, "
            "flags and architecture are this process's"
        ),
    ),
    Switch(
        name="OASR_JIT_CACHE_DIR",
        kind="path",
        read_by="oasr/jit/env.py",
        purpose=("The older name of `OASR_JIT_DIR`, read when that is unset"),
    ),
    Switch(
        name="OASR_TUNE_USER_DB",
        kind="path",
        read_by="oasr/tune/database.py",
        purpose=(
            "The user tier of the tuning database (default `~/.cache/oasr/tune`): a path moves "
            "it, `off` disables it. The test suite disables it, so a developer's own tuning never "
            "changes what a test observes"
        ),
    ),
    Switch(
        name="OASR_RS_BIN",
        kind="path",
        read_by="benchmarks/service/service.py",
        purpose=("Path to an `oasr-server` executable, for `bench_service.py` and asrbench"),
    ),
    Switch(
        name="OASR_ATTN_BACKEND",
        kind="select",
        read_by="oasr/jit/attention.py",
        tested_by="tests/kernels/test_fmha_cpp.py",
        purpose=(
            "`auto` (default: the `fmha` tuning file's lane and tile for a covered shape, else the "
            "C++ kernel on sm90 and the CuTeDSL one elsewhere -- except a single-query decode step "
            "on sm120, which takes the C++ lane, the one that splits its keys) / `cxx` (the C++ "
            "CUTLASS/CuTe kernel) / `cute` (the CuTeDSL one) / `sdpa` (force fallback). Naming one "
            "**requires** it: a shape it cannot serve raises rather than falling back, and the "
            "tuning file is not consulted. Aliases: `cpp`/`cutlass`→`cxx`, `cutedsl`→`cute`. The "
            "library lanes (`cudnn`, `fa3`, `flashinfer`) are not process-wide: name one per call "
            "(`fmha(backend=...)`) or let a tuning file built with `oasr tune build "
            "--allow-external` pick it per shape"
        ),
    ),
    Switch(
        name="OASR_LAYERS_BACKEND",
        kind="select",
        read_by="oasr/layers/_backend.py",
        tested_by="tests/models/test_linear_batch_invariant.py",
        purpose=(
            '`oasr` (default) or `torch` (parity oracles, and the "is this the kernels\' fault" '
            "A/B). There is no `auto`."
        ),
    ),
    Switch(
        name="OASR_FEATURE_BACKEND",
        kind="select",
        read_by="oasr/features/lfr.py",
        tested_by="tests/features/test_feature_kernels.py",
        purpose=("`torch` forces the reference feature frontend (A/B, parity oracle)"),
    ),
    Switch(
        name="OASR_GATED_MLP_CUTE",
        kind="select",
        read_by="oasr/jit/mlp.py",
        tested_by="tests/kernels/test_gated_mlp.py",
        purpose=(
            "`auto` (default: the `gated_mlp` tuning file's path and tile for a covered shape, else "
            "the one-m-tile band) / `1` (take the fused gated MLP wherever it fits) / `0` (never). "
            "`1` / `0` bypass the tuning file"
        ),
    ),
    Switch(
        name="OASR_GATED_MLP_BACKEND",
        kind="select",
        read_by="oasr/jit/mlp.py",
        tested_by="tests/kernels/test_gated_mlp_cpp.py",
        purpose=(
            "Which fused gated-MLP lane: `auto` (default, prefers `cxx`) / `cxx` (the C++ "
            "CUTLASS/CuTe kernel) / `cute` (the CuTeDSL one). Separate from the switch above, which "
            "decides whether to fuse at all"
        ),
    ),
    Switch(
        name="OASR_RECURRENT_CUTE",
        kind="select",
        read_by="oasr/jit/recurrent_cute.py",
        tested_by="tests/kernels/test_recurrent.py",
        purpose=(
            "`auto` (default: the `recurrent` tuning file's path -- scalar, GEMM and its tactic, or a "
            "fused lane and tile -- for a covered shape, else the hand-timed bands) / `1` / `0` for "
            "the fused recurrent step — whether to fuse at all. `1` / `0`, and a pinned "
            "`OASR_RECURRENT_BACKEND`, bypass the tuning file"
        ),
    ),
    Switch(
        name="OASR_RECURRENT_BACKEND",
        kind="select",
        read_by="oasr/jit/recurrent_cute.py",
        tested_by="tests/kernels/test_recurrent_cpp.py",
        purpose=(
            "Which fused recurrent-step lane: `auto` (default, prefers `cxx`) / `cxx` (the C++ "
            "CUTLASS/CuTe kernel) / `cute` (the CuTeDSL one). Separate from the switch above, which "
            "decides whether to fuse at all"
        ),
    ),
    Switch(
        name="OASR_SCALED_MM_BACKEND",
        kind="select",
        read_by="oasr/quantization/kernels/lanes.py",
        tested_by="tests/quantization/test_quant_lanes.py",
        purpose=(
            "Quantized-GEMM lane: `auto` (default: the CUTLASS lanes only, native 3.x first on "
            "sm90/sm100 and, for fp8 on sm120, beside the 2.x kernel where it is faster -- what "
            "they cannot serve is a declared gap or a refusal, never the torch "
            "lane) / `cutlass` (the int8 and fp8 CUTLASS kernels) / `mma_sync` (the CUTLASS 2.x "
            "kernels only: the A/B arm for the native lanes) / `torch` (`torch._int_mm` / "
            "`torch._scaled_mm` + a torch epilogue). Naming one **requires** it; an unknown value is "
            "refused at the first quantized layer's bind"
        ),
    ),
    Switch(
        name="OASR_TUNE_MODEL_FALLBACK",
        kind="select",
        read_by="oasr/jit/gemm.py",
        flag="_MODEL_FALLBACK",
        tested_by="tests/kernels/tune/test_tuning_db.py",
        purpose=(
            "`auto` (default) ranks a GEMM shape no tuning entry covers with the cost model the "
            "architecture's tuning file ships, when it ships one; `0` keeps every such shape on the "
            "default config (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_FMHA_SM90",
        kind="rollback",
        read_by="oasr/jit/fmha.py",
        tested_by="tests/kernels/test_fmha.py",
        remove_in="0.3.0",
        purpose=(
            "`auto` (default: on sm_90 the C++ lane runs its warp-specialized wgmma/TMA kernel for "
            "every call TMA can address, and the CuTeDSL lane its own for head dims 64 / 128) / `0` "
            "(keep both lanes on sm_90 on their Ampere-class mainloops: the A/B arm)"
        ),
    ),
    Switch(
        name="OASR_RELPOS_FOLD",
        kind="rollback",
        read_by="oasr/layers/attention/attention.py",
        flag="_RELPOS_FOLD",
        tested_by="tests/kernels/test_fmha.py",
        remove_in="0.3.0",
        purpose=(
            "`0` builds the Conformer's offline rel-pos term as the `(B, H, T, T)` `matrix_bd` bias "
            "rather than folding it into the keys plus one per-key bias row "
            "(`RelPositionMultiHeadedAttention._forward_offline_folded`). Not bit-identical: the two "
            "round differently (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_ATTN_WINDOW",
        kind="rollback",
        read_by="oasr/layers/attention/core.py",
        flag="_KERNEL_WINDOW",
        tested_by="tests/models/arch/test_nemotron.py",
        remove_in="0.3.0",
        purpose=(
            "`0` keeps a model's trained key window off the C++ attention lane, so Nemotron attends "
            "by blocks of queries under a materialized mask, as it does on a GPU without that lane. "
            "Not bit-identical: the two round differently (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_PACKING_NATIVE",
        kind="rollback",
        read_by="oasr/models/conformer/packing.py",
        flag="_NATIVE",
        tested_by="tests/models/arch/test_conformer_packing.py",
        remove_in="0.3.0",
        purpose=(
            "`0` plans the packed offline layout in numpy instead of the C++ planner (`_C.packing`, "
            "which a build without `_C` lacks anyway). The same layout either way (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_GEMM_HEURISTIC",
        kind="rollback",
        read_by="oasr/jit/gemm.py",
        flag="_HEURISTIC_ENABLED",
        tested_by="tests/kernels/test_gemm_heuristic.py",
        remove_in="0.3.0",
        purpose=("`0` disables shape-aware GEMM selection (A/B, rollback)"),
    ),
    Switch(
        name="OASR_GEMM_WS_CACHE",
        kind="rollback",
        read_by="include/oasr/common/workspace_cache.h",
        remove_in="0.3.0",
        purpose=("`0` disables the persistent split-K/Stream-K workspace cache"),
    ),
    Switch(
        name="OASR_CTC_FUSED",
        kind="rollback",
        read_by="oasr/functionals/ctc_decode.py",
        tested_by="tests/decoders/test_ctc_gpu.py",
        remove_in="0.3.0",
        purpose=("`0` forces the legacy multi-kernel CTC beam-search step (A/B, rollback)"),
    ),
    Switch(
        name="OASR_SCALED_MM_GEMV",
        kind="rollback",
        read_by="oasr/jit/scaled_mm.py",
        flag="_GEMV_ENABLED",
        tested_by="tests/kernels/test_scaled_mm_native.py",
        remove_in="0.3.0",
        purpose=(
            "`0` keeps the int8 shape heuristic off the small-M GEMV variants (`scaled_gemv.cuh`): "
            "every M takes a tiled kernel. Bit-identical either way (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_QUANT_FUSION",
        kind="rollback",
        read_by="oasr/quantization/apply.py",
        flag="_FUSION_ENABLED",
        tested_by="tests/quantization/test_quant_fusion.py",
        remove_in="0.3.0",
        purpose=(
            "`0` disarms the fused quantize producers (a norm emitting int8, a GEMM quantizing for "
            "its chained consumer): every quantized layer quantizes its own input again. Bit- "
            "identical either way (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_CUTE_PERSIST",
        kind="rollback",
        read_by="oasr/jit/cute_dsl.py",
        tested_by="tests/kernels/test_cute_dsl_cache.py",
        remove_in="0.3.0",
        purpose=(
            "`0` compiles every CuTe-DSL kernel in the process that needs it and keeps none, as "
            "before: nothing is read from or written to the JIT cache or a provider for them. "
            "Bit-identical either way (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_FUSED_ADDNORM",
        kind="rollback",
        read_by="oasr/models/conformer/model.py",
        flag="_FUSED_ADDNORM_ENABLED",
        tested_by="tests/models/arch/test_conformer_addnorm.py",
        remove_in="0.3.0",
        purpose=(
            "`0` builds the Conformer's residual adds as separate kernels instead of folding each "
            "into the layer norm that follows it (`oasr.add_layer_norm_residual`). Decode-identical "
            "either way (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_STREAMING_NATIVE",
        kind="rollback",
        read_by="oasr/engine/input_processor.py",
        flag="_CPP_STREAMING",
        tested_by="tests/engine/test_input_processor.py",
        evidence="append_features",
        remove_in="0.3.0",
        purpose=(
            "`0` appends to a stream's feature ring in the Python loop instead of the C++ one "
            "(`_C.streaming`, which a build without `_C` lacks anyway). The same ring either way "
            "(A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_CUDNN_CONV_FUSED",
        kind="rollback",
        read_by="csrc/cudnn_conv2d_kernel_launcher.cu",
        remove_in="0.3.0",
        purpose=(
            "`0` runs the cuDNN `Conv2d` lane as convolution, bias add and activation in three passes "
            "rather than one fused call (A/B, rollback)"
        ),
    ),
    Switch(
        name="OASR_CAPTURE_GEMM",
        kind="tool",
        read_by="oasr/tune/capture.py",
        purpose=(
            "A path: record the shape, dtype and call count of every GEMM the process runs, and "
            "write them there at exit. CUDA-graph replays are not seen, so turn graphs off when "
            "the counts matter"
        ),
    ),
    Switch(
        name="OASR_NVTX",
        kind="tool",
        read_by="oasr/utils/nvtx.py",
        purpose=("`1` emits NVTX ranges around the engine's step stages, for Nsight Systems"),
    ),
    Switch(
        name="OASR_METRICS",
        kind="tool",
        read_by="oasr/engine/metrics.py",
        tested_by="tests/engine/test_metrics.py",
        purpose=(
            "`0` binds the engine-side metric collector to a no-op (front-end metrics are unaffected)"
        ),
    ),
    Switch(
        name="OASR_API_KEY",
        kind="client",
        read_by="oasr/client.py",
        tested_by="tests/engine/test_server_e2e.py",
        purpose=(
            "The key `oasr.client` and the `oasr` command present, and the one `oasr-server` asks for "
            "(its `--api-key`)"
        ),
    ),
)


def by_name() -> Dict[str, Switch]:
    return {switch.name: switch for switch in SWITCHES}


def reference() -> str:
    """The table the reference pages print, one section per kind."""
    lines = []
    for kind, title in KINDS.items():
        lines += [f"**{title}**", "", "| Variable | Purpose |", "|---|---|"]
        for switch in SWITCHES:
            if switch.kind != kind:
                continue
            purpose = switch.purpose
            if switch.remove_in:
                purpose = f"{purpose.rstrip('.')}. Goes in {switch.remove_in}"
            lines.append(f"| `{switch.name}` | {purpose} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
