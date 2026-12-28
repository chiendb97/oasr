# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Single registry and skip gate for external test assets.

Assets resolve from their own environment variable or ``OASR_ASSET_ROOT``.
Marker files reject incomplete assets. Missing assets are counted, and strict
mode turns skips into failures.

A compiled extension is declared the same way (kind ``build``): it is an input
the suite cannot run without, and one a checkout deletes, so a test that skipped
for want of it is as silent as one that skipped for want of a checkpoint.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pytest

# Asset kinds.  Only used for grouping in the report.
CHECKPOINT = "checkpoint"  # model weights
AUDIO = "audio"  # wav files to transcribe
REFERENCE = "reference"  # an upstream implementation or a captured oracle
GRAPH = "graph"  # a decoding graph (HLG / lang dir)
BUILD = "build"  # a compiled extension `pip install -e .` produces
LIBRARY = "library"  # an optional third-party library an opt-in kernel lane calls

#: Optional single root holding the reference layout of every asset below.
ROOT_ENV = "OASR_ASSET_ROOT"


@dataclass(frozen=True)
class Asset:
    """One externally-supplied input the suite needs."""

    env: str
    kind: str
    what: str
    #: Slot under ``$OASR_ASSET_ROOT`` in the reference layout — the same
    #: layout ``ci/modal_app.py`` seeds.  Empty means the asset has no
    #: root-relative slot and must be named by its own env var.
    relpath: str = ""
    #: Absolute fallback, for assets that are not machine-specific (an upstream
    #: source tree a test docstring pins to a fixed path).  Never a model or a
    #: corpus: those differ per box and belong behind the env var.
    default: str = ""
    #: Relative path under the root that must exist for the asset to count as
    #: present.  Empty means "the root itself is enough".
    marker: str = ""
    #: Optional extra predicate over the resolved root, for cases a single
    #: marker file cannot express.
    probe: Optional[Callable[[Path], bool]] = None
    #: One line on how to obtain it, shown when the asset is missing.
    how: str = ""
    #: For a ``BUILD`` or ``LIBRARY`` asset: the module.  It has no path to point at,
    #: so ``env`` is only its name here; it is present when the module imports
    #: and carries every name in ``attrs`` (its pybind submodules, which a build
    #: from an older tree may lack).
    module: str = ""
    attrs: Tuple[str, ...] = ()

    def declared(self) -> str:
        """Path the suite *would* use: env var, then ``$OASR_ASSET_ROOT``, then default.

        Empty when none of the three applies — the asset is simply unset.
        Does not consult :data:`_DERIVED_DEFAULTS`; use the module-level
        :func:`declared` for that.  A ``BUILD`` asset declares its module name.
        """
        if self.module:
            return self.module
        explicit = os.environ.get(self.env)
        if explicit:
            return explicit
        root = os.environ.get(ROOT_ENV)
        if root and self.relpath:
            return str(Path(root) / self.relpath)
        return self.default


def _has_nonempty_pt(root: Path) -> bool:
    """An HF snapshot can be present as dangling LFS symlinks with no payload."""
    return root.is_dir() and any(p.is_file() and p.stat().st_size > 0 for p in root.rglob("*.pt"))


def _has_wavs(root: Path) -> bool:
    return root.is_dir() and any(root.glob("*.wav"))


def _is_wenet_dir(root: Path) -> bool:
    """``final.pt`` is the marker; ``train.yaml`` is what the converter reads the
    architecture from, so a directory without it cannot serve any test either."""
    return (root / "train.yaml").is_file()


def _built(asset: Asset) -> Optional[str]:
    """The extension's file if it imports with every declared attribute, else ``None``."""
    try:
        mod = importlib.import_module(asset.module)
    except ImportError:
        return None
    if not all(hasattr(mod, a) for a in asset.attrs):
        return None
    return getattr(mod, "__file__", None) or asset.module


_ASSET_LIST: List[Asset] = [
    Asset(
        env="CKPT_DIR",
        kind=CHECKPOINT,
        what="WeNet U2++ conformer checkpoint dir (train.yaml + final.pt)",
        relpath="u2pp_conformer",
        marker="final.pt",
        probe=_is_wenet_dir,
        how="a WeNet release dir; also settable with --ckpt-dir",
    ),
    Asset(
        env="WAV_DIR",
        kind=AUDIO,
        what="directory of 16 kHz .wav files for engine/E2E tests",
        relpath="wavs",
        probe=_has_wavs,
        how="any dir of .wav files; also settable with --wav-dir",
    ),
    Asset(
        env="LIBRISPEECH_DEV_DIR",
        kind=AUDIO,
        what="LibriSpeech dev-clean as asrbench prepares it (manifest.jsonl + FLAC)",
        relpath="librispeech_dev_clean",
        marker="manifest.jsonl",
        how=(
            "python -m benchmarks.asrbench prepare librispeech --subset dev-clean "
            "--download (lands in ~/.cache/oasr/asrbench/librispeech/dev-clean); the "
            "SmoothQuant calibration set"
        ),
    ),
    Asset(
        env="AUDIO_PATH",
        kind=AUDIO,
        what="a single .wav file for the CPU decoder integration tests",
        how="export AUDIO_PATH=$(ls $WAV_DIR/*.wav | head -1); also --audio-path",
    ),
    Asset(
        env="ZIPFORMER_CKPT",
        kind=CHECKPOINT,
        what="icefall Zipformer CTC release",
        relpath="zipformer_ctc",
        probe=_has_nonempty_pt,
        how="huggingface.co/k2-fsa icefall-asr-librispeech-zipformer-*",
    ),
    Asset(
        env="TRANSDUCER_CKPT",
        kind=CHECKPOINT,
        what="icefall Zipformer pruned-RNNT release (transducer branch)",
        relpath="zipformer_transducer",
        probe=_has_nonempty_pt,
        how=(
            "huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-2023-05-15 — "
            "exp/pretrained.pt + data/lang_bpe_500/tokens.txt; load it with "
            "architecture='transducer' (the dir sniffs as zipformer)"
        ),
    ),
    Asset(
        env="STREAMING_ZIPFORMER_CKPT",
        kind=CHECKPOINT,
        what="icefall *causal* (streaming) Zipformer pruned-RNNT release",
        relpath="zipformer_streaming_transducer",
        # The TorchScript streaming export is part of the asset: it is icefall's
        # own streaming forward, the oracle the slot runtime is checked against.
        marker="exp/jit_script_chunk_16_left_128.pt",
        how=(
            "huggingface.co/Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17 — "
            "exp/pretrained.pt + exp/jit_script_chunk_16_left_128.pt + "
            "data/lang_bpe_500/{tokens.txt,bpe.model}; architecture='transducer'"
        ),
    ),
    Asset(
        env="WHISPER_CKPT",
        kind=CHECKPOINT,
        what="HF-format Whisper checkpoint",
        relpath="whisper_tiny",
        marker="model.safetensors",
        how="huggingface.co/openai/whisper-tiny",
    ),
    # The larger Whispers of the catalogue (``oasr models --available``).  Each
    # is one ``oasr pull <name> --to <dir>``.
    Asset(
        env="WHISPER_LARGE_V3_CKPT",
        kind=CHECKPOINT,
        what="HF-format Whisper large-v3 checkpoint",
        relpath="whisper_large_v3",
        marker="model.safetensors",
        how="oasr pull whisper-large-v3 --to <dir>  (huggingface.co/openai/whisper-large-v3)",
    ),
    Asset(
        env="WHISPER_TURBO_CKPT",
        kind=CHECKPOINT,
        what="HF-format Whisper large-v3-turbo checkpoint (4-layer decoder)",
        relpath="whisper_large_v3_turbo",
        marker="model.safetensors",
        how="oasr pull whisper-large-v3-turbo --to <dir>",
    ),
    Asset(
        env="DISTIL_WHISPER_CKPT",
        kind=CHECKPOINT,
        what="HF-format distil-large-v3 checkpoint (2-layer decoder)",
        relpath="distil_large_v3",
        marker="model.safetensors",
        how="oasr pull distil-large-v3 --to <dir>",
    ),
    Asset(
        env="OASR_PARAFORMER_CKPT",
        kind=CHECKPOINT,
        what="FunASR Paraformer checkpoint",
        relpath="paraformer_zh",
        marker="model.pt",
        how="modelscope / huggingface funasr paraformer-zh",
    ),
    Asset(
        env="SPEECH_LLM_TINY",
        kind=CHECKPOINT,
        what="tiny random Qwen2-Audio fixture (fp32 parity oracle)",
        relpath="qwen2_audio_tiny",
        marker="model.safetensors",
        how="generated fixture — see tests/models/arch/test_speech_llm.py",
    ),
    Asset(
        env="SPEECH_LLM_CKPT",
        kind=CHECKPOINT,
        what="real Qwen2-Audio-7B snapshot",
        relpath="qwen2_audio_7b",
        marker="model.safetensors.index.json",
        how="huggingface.co/Qwen/Qwen2-Audio-7B-Instruct",
    ),
    Asset(
        env="NEMOTRON_CKPT",
        kind=CHECKPOINT,
        what="HF-format Nemotron ASR (FastConformer + RNN-T) checkpoint",
        relpath="nemotron_asr_streaming_0.6b",
        marker="model.safetensors",
        how="huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b",
    ),
    Asset(
        env="SILERO_VAD_DIR",
        kind=CHECKPOINT,
        what="Silero VAD v5 weights (the upstream TorchScript archive)",
        relpath="silero_vad",
        marker="silero_vad.jit",
        how=(
            "curl -L -o silero_vad.jit https://raw.githubusercontent.com/snakers4/"
            "silero-vad/master/src/silero_vad/data/silero_vad.jit  (MIT, 2.2 MB)"
        ),
    ),
    Asset(
        env="LANG_DIR",
        kind=GRAPH,
        what="prebuilt lang dir (HLG.pt + words.txt) for the CPU WFST decoder",
        how="k2 lang_bpe dir; also settable with --lang-dir",
    ),
    Asset(
        env="OASR_TEST_FST",
        kind=GRAPH,
        what="decoding graph for the GPU WFST decoder smoke tests",
        relpath="lang_bpe/HLG.pt",
        how="a k2 HLG.pt, or a prebuilt .img",
    ),
    Asset(
        env="OASR_C",
        kind=BUILD,
        what=(
            "the compiled oasr._C extension (CPU decoders, word alignment, feature appends, "
            "packed-layout planning)"
        ),
        module="oasr._C",
        attrs=("alignment", "decoder", "packing", "streaming"),
        how="pip install -e . builds it; a fresh checkout or `git clean -x` has none",
    ),
    Asset(
        env="OASR_CORE",
        kind=BUILD,
        what="the compiled oasr._core extension (the Rust serving front-end: oasr-server)",
        module="oasr._core",
        attrs=("serve",),
        how="pip install -e . builds it (a Rust toolchain and protoc on PATH)",
    ),
    Asset(
        env="FLASH_ATTN_3",
        kind=LIBRARY,
        what="FlashAttention-3 (the flash_attn_3 package): the opt-in fa3 attention lane",
        module="flash_attn_3",
        how="build hopper/ of Dao-AILab/flash-attention (`python setup.py install`); sm_90 only",
    ),
    Asset(
        env="FLASHINFER",
        kind=LIBRARY,
        what="FlashInfer (the flashinfer package): the opt-in flashinfer attention lane",
        module="flashinfer",
        how="pip install flashinfer-python",
    ),
    Asset(
        env="CUTLASS_DIR",
        kind=REFERENCE,
        what="the vendored CUTLASS headers (the 3rdparty/cutlass submodule)",
        # Not machine-specific and not fetched: it is a submodule of this repo,
        # so the default is the checkout itself and the env var exists only to
        # point at one held elsewhere (ci/modal_app.py symlinks /opt/cutlass
        # into that slot rather than setting it).
        default=str(Path(__file__).resolve().parents[1] / "3rdparty" / "cutlass"),
        marker="include/cutlass/gemm/device/default_gemm_configuration.h",
        how="git submodule update --init",
    ),
    Asset(
        env="WENET_REF_DIR",
        kind=REFERENCE,
        what="upstream WeNet v2.0.1 decoder sources (transformer decoder oracle)",
        relpath="wenet_ref",
        default="/tmp/wenet_ref",
        marker="transformer/decoder.py",
        how="see the docstring at the top of tests/models/test_transformer_decoder.py",
    ),
    Asset(
        env="ICEFALL_ZIPFORMER_DIR",
        kind=REFERENCE,
        what="upstream icefall Zipformer sources (encoder parity oracle)",
        relpath="icefall_zipformer_ref",
        default="/tmp/icefall_ref",
        marker="zipformer.py",
        how="copy zipformer.py + scaling.py + subsampling.py from icefall",
    ),
    Asset(
        env="SPEECH_LLM_TINY_REF",
        kind=REFERENCE,
        what="captured HF greedy output for the tiny Qwen2-Audio fixture",
        # Lives inside the fixture dir; the env var only exists to override it.
        marker="ref.pt",
        how="generated alongside the tiny fixture",
    ),
    Asset(
        env="OASR_PARAFORMER_REF",
        kind=REFERENCE,
        what="captured FunASR output for the Paraformer checkpoint",
        marker="ref.pt",
        how="generated alongside the paraformer checkpoint",
    ),
]

ASSETS: Dict[str, Asset] = {a.env: a for a in _ASSET_LIST}

# ``SPEECH_LLM_TINY_REF`` / ``OASR_PARAFORMER_REF`` default to a subdirectory of
# their checkpoint, which is only known once that checkpoint resolves.
_DERIVED_DEFAULTS = {
    "SPEECH_LLM_TINY_REF": ("SPEECH_LLM_TINY", "oasr_ref"),
    "OASR_PARAFORMER_REF": ("OASR_PARAFORMER_CKPT", "oasr_ref"),
}


@dataclass
class _State:
    """Session state: how each asset was used, and whether skips are fatal."""

    strict: bool = False
    allowed_missing: frozenset = frozenset()
    #: env name -> number of tests skipped/failed for want of it.
    gated: Dict[str, int] = field(default_factory=dict)
    #: The part of ``gated`` that was short *contents* of a present asset (too
    #: few files, a missing sub-path), which the report shows beside ``ok``.
    short: Dict[str, int] = field(default_factory=dict)
    #: env names that at least one test actually asked for.
    requested: set = field(default_factory=set)


STATE = _State()


def configure(strict: bool, allow_missing: Iterable[str]) -> None:
    """Called once from ``conftest.pytest_configure``."""
    STATE.strict = strict
    STATE.allowed_missing = frozenset(allow_missing)
    unknown = STATE.allowed_missing - set(ASSETS)
    if unknown:
        raise pytest.UsageError(
            f"--allow-missing-asset names unknown assets: {sorted(unknown)}; "
            f"known: {sorted(ASSETS)}"
        )


def _declared(name: str) -> str:
    asset = ASSETS[name]
    explicit = os.environ.get(asset.env)
    if explicit:
        return explicit
    if name in _DERIVED_DEFAULTS:
        parent, sub = _DERIVED_DEFAULTS[name]
        # An unset parent has no subdirectory: composing one would yield the
        # *relative* path ``oasr_ref``, which resolves against the working
        # directory and would report a bogus location.
        root = ASSETS[parent].declared()
        return str(Path(root) / sub) if root else ""
    return asset.declared()


def declared(name: str) -> str:
    """Path the suite would use for *name*, present or not.

    Use this for building an error message or a nested path; use
    :func:`resolve` / :func:`require` to decide whether to run.
    """
    return _declared(name)


def resolve(name: str) -> Optional[str]:
    """Resolved path if the asset is really present, else ``None``."""
    asset = ASSETS[name]
    if asset.module:
        return _built(asset)
    raw = _declared(name)
    if not raw:  # e.g. AUDIO_PATH with no env var and no default
        return None
    root = Path(raw)
    if asset.marker:
        if not (root / asset.marker).exists():
            return None
    elif not root.exists():
        return None
    if asset.probe is not None and not asset.probe(root):
        return None
    return str(root)


def present(name: str) -> bool:
    return resolve(name) is not None


def require(*names: str) -> str | Tuple[str, ...]:
    """Return the resolved path(s), or skip — or, under ``--strict-assets``, fail.

    This is the *only* place the suite skips for a missing asset, which is what
    makes the end-of-run report and the strict gate complete.
    """
    if not names:
        raise ValueError("require() needs at least one asset name")
    paths = []
    for name in names:
        if name not in ASSETS:
            raise KeyError(f"unknown asset {name!r}; declare it in tests/assets.py")
        STATE.requested.add(name)
        path = resolve(name)
        if path is None:
            _gate(name)
        paths.append(path)
    return paths[0] if len(paths) == 1 else tuple(paths)


def require_contents(name: str, ok: bool, detail: str) -> None:
    """Gate on what a *present* asset holds: a file count, a sub-path, a layout.

    A directory too small for a test, or missing the part of a release a test
    reads, is the same class of problem as a missing asset: the test does not
    run.  So it is counted against the asset and fails under
    ``--strict-assets`` like one.  A bare ``pytest.skip`` did neither, and a
    strict run reported the asset ``ok`` (audit L12).

    For a property that splits valid assets into variants (a causal release
    against a non-causal one, where one test of a pair must skip whichever is
    supplied), skip directly instead: that skip is by design, not a gap.
    """
    if name not in ASSETS:
        raise KeyError(f"unknown asset {name!r}; declare it in tests/assets.py")
    STATE.requested.add(name)
    if ok:
        return
    STATE.gated[name] = STATE.gated.get(name, 0) + 1
    STATE.short[name] = STATE.short.get(name, 0) + 1
    detail = f"{ASSETS[name].what}: {detail} (set ${ASSETS[name].env})"
    if STATE.strict and name not in STATE.allowed_missing:
        pytest.fail(
            f"--strict-assets: {detail}.\n"
            f"A test skipped for an incomplete asset is a test that did not run. "
            f"Supply a complete one, or allow it with --allow-missing-asset "
            f"{ASSETS[name].env}.",
            pytrace=False,
        )
    pytest.skip(detail)


def require_wavs(n: int = 1, env: str = "WAV_DIR") -> List[str]:
    """Return the first *n* ``.wav`` paths under an audio asset.

    Gates twice through the same mechanism: on the directory being present, and
    on it holding enough files (:func:`require_contents`).  A test that takes
    ``[:n]`` of a listing without this runs on however many there happen to be.
    """
    root = require(env)
    assert isinstance(root, str)
    wavs = sorted(Path(root).glob("*.wav"))
    require_contents(env, len(wavs) >= n, f"need {n} .wav file(s) under {root}, found {len(wavs)}")
    return [str(p) for p in wavs[:n]]


def _gate(name: str) -> None:
    """Skip or fail for a missing asset, and record it either way."""
    asset = ASSETS[name]
    STATE.gated[name] = STATE.gated.get(name, 0) + 1
    if asset.module:
        needs = f" with {', '.join(asset.attrs)}" if asset.attrs else ""
        detail = f"{asset.what} does not import ({asset.module}{needs})"
    else:
        where = _declared(name) or "<unset>"
        detail = f"{asset.what} not found at {where} (set ${asset.env})"
    if asset.how:
        detail += f" — {asset.how}"
    if STATE.strict and name not in STATE.allowed_missing:
        pytest.fail(
            f"--strict-assets: {detail}.\n"
            f"A test skipped for a missing asset is the failure mode this flag "
            f"exists to catch. Provide the asset, or allow it explicitly with "
            f"--allow-missing-asset {asset.env}.",
            pytrace=False,
        )
    pytest.skip(detail)


def report_lines() -> List[str]:
    """Human-readable status of every declared asset, for the run report."""
    root = os.environ.get(ROOT_ENV)
    lines = [
        f"  ({ROOT_ENV}={root})" if root else f"  ({ROOT_ENV} unset — per-asset env vars only)"
    ]
    for name in ASSETS:
        path = resolve(name)
        gated = STATE.gated.get(name, 0)
        if path is not None:
            status = "ok"
            note = path
            short = STATE.short.get(name, 0)
            if short:
                verb = "failed" if STATE.strict and name not in STATE.allowed_missing else "skipped"
                note += f"  [{short} test(s) {verb}: incomplete]"
        else:
            status = "MISSING"
            note = _declared(name) or "<unset>"
            if gated:
                verb = "failed" if STATE.strict and name not in STATE.allowed_missing else "skipped"
                note += f"  [{gated} test(s) {verb}]"
            if name in STATE.allowed_missing:
                note += "  [allowed]"
        lines.append(f"  {name:<24} {status:<8} {note}")
    return lines
