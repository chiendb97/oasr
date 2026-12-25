# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The checkpoints OASR is tested with: where each lives, at which revision, and what of it is read.

A Hub repository id has always worked as a checkpoint, and that is where it
stopped: the whole repository came down, at whatever its default branch held
that day.  Several of these repositories carry two to four times the bytes the
engine opens -- training logs, a second and a third copy of the weights in
other frameworks' formats, a 2.3 GiB ``.nemo`` archive beside the safetensors
-- and a default branch moves.

An entry here names a checkpoint by a short name, pins the commit it was tested
at, and lists the files the converter reads.  ``oasr pull <name>`` fetches
exactly those; ``--ckpt-dir <name>`` and ``from_pretrained("<name>")`` do the
same on the way to loading it, and a repository id that is in the catalogue
gets its pin and its file list too (:func:`resolve`).

The licence is the one the publisher states on the repository, verbatim, or
``None`` where the repository states none.  It is recorded so that a native
bundle converted from the checkpoint can say where it came from
(:func:`provenance`); it is not legal advice, and a repository that states no
licence grants none here either.

Adding an entry means running it: every entry is exercised by
``tests/models/test_catalog.py`` against the asset its ``asset`` names, where
that asset is present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "CATALOG",
    "CatalogEntry",
    "available",
    "find",
    "looks_like_repo_id",
    "provenance",
    "resolve",
]


@dataclass(frozen=True)
class CatalogEntry:
    """One tested checkpoint."""

    #: What ``oasr pull`` and ``--ckpt-dir`` take.
    name: str
    #: The Hub repository it is published in.
    repo: str
    #: The commit it was tested at.  Never a branch.
    revision: str
    #: ``allow_patterns``: the files the converter reads, and no others.
    files: Tuple[str, ...]
    #: What it is, for the listing.
    family: str
    #: The decode methods it serves (``EngineConfig.decode_method``), default first.
    decode: Tuple[str, ...]
    #: ``"offline"`` and/or ``"streaming"``.
    modes: Tuple[str, ...]
    #: What it transcribes, for the listing.
    languages: str
    #: The licence the publisher states on the repository, or ``None``.
    license: Optional[str]
    #: Approximate download, in MiB.
    size_mib: int
    #: The registry key to load it with, where the directory does not say:
    #: an icefall pruned-RNNT release sniffs as its CTC sibling.
    architecture: Optional[str] = None
    #: The test asset (``tests/assets.py``) that holds this checkpoint.
    asset: Optional[str] = None
    note: str = ""


#: The three paths of an icefall release the converter opens.  The releases
#: also ship ``exp/epoch-*.pt`` (2.3 GiB), decoding logs and tensorboard events.
_ICEFALL = (
    "exp/pretrained.pt",
    "data/lang_bpe_500/tokens.txt",
    "data/lang_bpe_500/bpe.model",
)
#: A Hugging Face Whisper snapshot without the flax / TF / fp32 / ONNX copies
#: of the same weights.
_WHISPER = ("*.json", "*.txt", "model.safetensors")

_ENTRIES: List[CatalogEntry] = [
    CatalogEntry(
        name="whisper-tiny",
        repo="openai/whisper-tiny",
        revision="169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        files=_WHISPER,
        family="Whisper (attention encoder-decoder)",
        decode=("aed",),
        modes=("offline",),
        languages="multilingual (99); translates to English",
        license="apache-2.0",
        size_mib=148,
        asset="WHISPER_CKPT",
    ),
    CatalogEntry(
        name="whisper-large-v3",
        repo="openai/whisper-large-v3",
        revision="06f233fe06e710322aca913c1bc4249a0d71fce1",
        files=_WHISPER,
        family="Whisper (attention encoder-decoder)",
        decode=("aed",),
        modes=("offline",),
        languages="multilingual (100); translates to English",
        license="apache-2.0",
        size_mib=2950,
        asset="WHISPER_LARGE_V3_CKPT",
    ),
    CatalogEntry(
        name="whisper-large-v3-turbo",
        repo="openai/whisper-large-v3-turbo",
        revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        files=_WHISPER,
        family="Whisper (attention encoder-decoder)",
        decode=("aed",),
        modes=("offline",),
        languages="multilingual (100); does not translate",
        license="mit",
        size_mib=1548,
        asset="WHISPER_TURBO_CKPT",
        note="large-v3's encoder with a 4-layer decoder",
    ),
    CatalogEntry(
        name="distil-large-v3",
        repo="distil-whisper/distil-large-v3",
        revision="8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5",
        files=_WHISPER,
        family="Whisper (attention encoder-decoder)",
        decode=("aed",),
        modes=("offline",),
        languages="English",
        license="mit",
        size_mib=1447,
        asset="DISTIL_WHISPER_CKPT",
        note="large-v3's encoder with a 2-layer decoder, distilled on English",
    ),
    CatalogEntry(
        name="zipformer-ctc-librispeech",
        repo="Zengwei/icefall-asr-librispeech-zipformer-large-cr-ctc-20241018",
        revision="cfde898d2a0f61acb48db0d16337c039bc0eb3ca",
        files=_ICEFALL,
        family="Zipformer (CTC)",
        decode=("ctc",),
        modes=("offline",),
        languages="English",
        license=None,
        size_mib=562,
        asset="ZIPFORMER_CKPT",
    ),
    CatalogEntry(
        name="zipformer-transducer-librispeech",
        repo="Zengwei/icefall-asr-librispeech-zipformer-2023-05-15",
        revision="d8bdbc60b27c21133fd4097222ad5f80bfac9f0d",
        files=_ICEFALL,
        family="Zipformer (transducer)",
        decode=("transducer",),
        modes=("offline",),
        languages="English",
        license=None,
        size_mib=251,
        architecture="transducer",
        asset="TRANSDUCER_CKPT",
    ),
    CatalogEntry(
        name="zipformer-transducer-librispeech-streaming",
        repo="Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17",
        revision="37cb5606808f3d5e55a3fc73554bdf757d82465a",
        files=_ICEFALL,
        family="Zipformer (transducer, causal)",
        decode=("transducer",),
        modes=("streaming", "offline"),
        languages="English",
        license="apache-2.0",
        size_mib=255,
        architecture="transducer",
        asset="STREAMING_ZIPFORMER_CKPT",
    ),
    CatalogEntry(
        name="paraformer-zh",
        repo="funasr/paraformer-zh",
        revision="d7811ee3ac581fbcfdeb37c98c6ba674028433dc",
        files=(
            "config.yaml",
            "configuration.json",
            "model.pt",
            "am.mvn",
            "tokens.json",
            "seg_dict",
        ),
        family="Paraformer (non-autoregressive CIF)",
        decode=("paraformer",),
        modes=("offline",),
        languages="Mandarin, with English words",
        license="apache-2.0",
        size_mib=848,
        asset="OASR_PARAFORMER_CKPT",
    ),
    CatalogEntry(
        name="nemotron-asr-streaming-0.6b",
        repo="nvidia/nemotron-3.5-asr-streaming-0.6b",
        revision="1c8deaecc64b91f034d73e08dd8b64625eb3395d",
        files=("*.json", "model.safetensors"),
        family="Nemotron ASR (FastConformer transducer)",
        decode=("transducer",),
        modes=("streaming", "offline"),
        languages="multilingual; `language` selects the prompt",
        license="other (openmdw-1.1, see the model card)",
        size_mib=2434,
        asset="NEMOTRON_CKPT",
        note="the repository's 2.3 GiB .nemo archive is not read",
    ),
    CatalogEntry(
        name="qwen2-audio-7b-instruct",
        repo="Qwen/Qwen2-Audio-7B-Instruct",
        revision="0a095220c30b7b31434169c3086508ef3ea5bf0a",
        files=("*.json", "*.txt", "*.safetensors"),
        family="Qwen2-Audio (speech LLM)",
        decode=("llm",),
        modes=("offline",),
        languages="multilingual; `prompt` is the instruction",
        license="apache-2.0",
        size_mib=16000,
        asset="SPEECH_LLM_CKPT",
    ),
]

#: Name → entry.  Names are lower case.
CATALOG: Dict[str, CatalogEntry] = {entry.name: entry for entry in _ENTRIES}
_BY_REPO: Dict[str, CatalogEntry] = {entry.repo.lower(): entry for entry in _ENTRIES}

#: A Hub repository id: ``name`` or ``owner/name``, of letters, digits, ``.``,
#: ``_`` and ``-``.  Anything else that reaches the resolver is a path.
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")


def available() -> List[CatalogEntry]:
    """Every entry, in the order they are listed."""
    return list(_ENTRIES)


def find(name_or_repo: str) -> Optional[CatalogEntry]:
    """The entry called ``name_or_repo``, or published as it; ``None`` otherwise."""
    key = str(name_or_repo).strip().lower()
    return CATALOG.get(key) or _BY_REPO.get(key)


def looks_like_repo_id(text: str) -> bool:
    """Whether ``text`` could be a Hub repository id at all.

    ``./models/x``, ``/srv/x``, ``~/x``, ``a/b/c`` and ``x.pt`` are paths.  A
    path that does not exist used to be sent to the Hub as a repository id:
    the request named a directory on this machine to a third party, and the
    answer -- "repository not found" -- said nothing about the typo.
    """
    text = str(text)
    if not _REPO_ID.match(text) or text.startswith(".") or ".." in text:
        return False
    # A file name is not a repository either: `final.pt`, `model.safetensors`.
    return not re.search(
        r"\.(pt|pth|bin|ckpt|onnx|nemo|safetensors|json|yaml|yml|tar|gz|zip)$", text
    )


def resolve(
    model: str,
    *,
    revision: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
) -> Tuple[str, Optional[str], Optional[List[str]], Optional[CatalogEntry]]:
    """``(repo_id, revision, allow_patterns, entry)`` to download ``model`` with.

    A catalogue name, or a repository id the catalogue lists, gets the pinned
    revision and the file list unless the caller gave its own.  Any other
    repository id passes through as it is: the whole repository, at its
    default branch, which is what it always got.
    """
    entry = find(model)
    if entry is None:
        return str(model), revision, allow_patterns, None
    return (
        entry.repo,
        revision or entry.revision,
        list(allow_patterns) if allow_patterns else list(entry.files),
        entry,
    )


def provenance(entry: CatalogEntry, revision: Optional[str] = None) -> Dict[str, Any]:
    """What a bundle converted from ``entry`` records about its source."""
    return {
        "name": entry.name,
        "repo": entry.repo,
        "revision": revision or entry.revision,
        "license": entry.license,
    }
