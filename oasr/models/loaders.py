# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``from_pretrained`` — unified Wenet / Icefall / HuggingFace checkpoint loading.

Resolves a local checkpoint directory, a catalogue name **or** a HuggingFace Hub
repo id to a live, weight-loaded model + config, reusing the format-converter
registry (:func:`~oasr.models.registry.build_model_from_checkpoint`).  Local
dirs load directly; a catalogue name (:mod:`oasr.models.catalog`) is fetched at
its pinned revision, the files the converter reads and no others; any other Hub
id is downloaded via ``huggingface_hub.snapshot_download`` as it always was.
The architecture (Wenet conformer / Icefall zipformer / …) is auto-detected by
the registered converters — ``from_pretrained`` adds only the *source*
resolution.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, Union

import torch

from . import catalog
from .base import BaseAsrModel, BaseModelConfig, LoadReport
from .registry import build_model_from_checkpoint, instantiate_from_bundle, load_checkpoint_bundle

if TYPE_CHECKING:
    from oasr.checkpoints import DecodingDefaults
    from oasr.features import FeatureSpec
    from oasr.tokenizers import TokenizerSpec

logger = logging.getLogger(__name__)


@dataclass
class PretrainedModel:
    """A loaded model plus the checkpoint-derived metadata that travels with it.

    Returned by :func:`load_pretrained`.  The engine consumes the specs
    (tokenizer / features / decoding) instead of sniffing ``ckpt_dir`` paths;
    ``load_report`` is ``None`` for native checkpoints (strict load, nothing
    dropped).
    """

    model: BaseAsrModel
    config: BaseModelConfig
    architecture: str
    tokenizer_spec: Optional["TokenizerSpec"]
    feature_spec: Optional["FeatureSpec"]
    decoding: "DecodingDefaults"
    load_report: Optional[LoadReport]


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Where a checkpoint was found, and what is known about where it came from."""

    #: The directory to load.
    local_dir: str
    #: The catalogue entry it was asked for by, if it was.
    entry: Optional[catalog.CatalogEntry] = None
    #: The Hub repository and commit it was fetched from, when it was fetched
    #: (or sits in a Hub cache, whose layout names both).
    repo: Optional[str] = None
    revision: Optional[str] = None

    def provenance(self) -> Dict[str, Any]:
        """What a native bundle converted from this records as its source."""
        if self.entry is not None:
            return catalog.provenance(self.entry, self.revision)
        if self.repo is not None:
            return {"repo": self.repo, "revision": self.revision, "license": None}
        # A directory of the caller's own.  Its name, not its path: the bundle
        # travels, and where it sat on the machine that made it is nobody's
        # business.
        return {"directory": Path(self.local_dir).name}


#: ``…/models--<owner>--<name>/snapshots/<commit>`` -- the Hub cache's layout.
_HUB_SNAPSHOT = re.compile(r"models--(?P<repo>[^/\\]+)[/\\]snapshots[/\\](?P<rev>[0-9a-f]{7,40})")


def _from_hub_cache(local_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """``(repo, commit)`` when ``local_dir`` is a Hub cache snapshot, else ``(None, None)``."""
    found = _HUB_SNAPSHOT.search(os.path.realpath(local_dir))
    if found is None:
        return None, None
    return found.group("repo").replace("--", "/", 1), found.group("rev")


def resolve_checkpoint(
    model_id_or_path: Union[str, Path],
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
    local_dir: Optional[str] = None,
) -> ResolvedCheckpoint:
    """Resolve a checkpoint source to a local directory.

    In order: a directory that exists is used as it is; a name or repository
    id in the catalogue is fetched at its pinned revision, only the files the
    converter reads; anything else that could be a Hub repository id is
    downloaded whole, as it always was.

    A string that is neither a directory nor a possible repository id is
    **refused here**.  It used to be sent to the Hub: a mistyped
    ``./models/whisper`` named a directory on this machine to a third party,
    and came back as "repository not found".

    ``local_dir`` downloads into that directory instead of the Hub cache
    (``oasr pull --to``).
    """
    text = os.fspath(model_id_or_path)
    path = Path(text).expanduser()
    if path.is_dir():
        repo, commit = _from_hub_cache(str(path))
        return ResolvedCheckpoint(str(path), catalog.find(repo) if repo else None, repo, commit)
    if path.exists():
        raise NotADirectoryError(
            f"{text!r} is a file; a checkpoint is a directory (the one that holds it, "
            "with its config and tokenizer)"
        )

    repo_id, revision, allow_patterns, entry = catalog.resolve(
        text, revision=revision, allow_patterns=allow_patterns
    )
    if entry is None:
        first = text.replace("\\", "/").split("/", 1)[0]
        if not catalog.looks_like_repo_id(text) or ("/" in text and Path(first).is_dir()):
            # A path, or a relative one whose first component is a directory
            # right here: a typo, not a repository.
            raise FileNotFoundError(
                f"no such checkpoint directory: {text!r} (looked for {path.resolve()}). "
                "Pass a directory that exists, a Hub repository id (owner/name), or a "
                "name from `oasr models --available`."
            )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - a base dependency since 0.1
        raise ImportError(
            f"{text!r} is not a local directory and huggingface_hub is not "
            "installed.  Pass a local checkpoint dir, or `pip install huggingface_hub` "
            "to load from the Hub."
        ) from exc
    # What "there is no such repository" is raised as.  Its own import, so a
    # huggingface_hub without the module still downloads.
    not_there: Tuple[Type[BaseException], ...] = ()
    try:
        from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError

        not_there = (RepositoryNotFoundError, HFValidationError)
    except ImportError:  # pragma: no cover - an older huggingface_hub
        pass

    if entry is not None:
        logger.info(
            "Fetching %r: %s at %s, %d file pattern(s), about %d MiB",
            entry.name,
            repo_id,
            (revision or "")[:12],
            len(allow_patterns or ()),
            entry.size_mib,
        )
    else:
        logger.info("Downloading %r from the HuggingFace Hub ...", repo_id)
    # `local_dir` only when asked for: the call is otherwise the one it has
    # always been.
    into: Dict[str, Any] = {} if local_dir is None else {"local_dir": local_dir}
    try:
        # Annotated rather than returned directly: mypy sees `Any` wherever the
        # package is absent and `str` wherever it is installed.
        fetched: str = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=allow_patterns,
            **into,
        )
    except not_there as exc:
        raise FileNotFoundError(
            f"{text!r} is not a directory here, not a name in the catalogue "
            "(`oasr models --available`), and not a repository the Hub will give this "
            f"machine ({type(exc).__name__}).  A private or gated repository needs "
            "`hf auth login` or HF_TOKEN."
        ) from exc
    commit = _from_hub_cache(fetched)[1] or revision
    return ResolvedCheckpoint(fetched, entry, repo_id, commit)


def _resolve_to_local_dir(
    model_id_or_path: Union[str, Path],
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
) -> str:
    """:func:`resolve_checkpoint`, for a caller that only wants the directory."""
    return resolve_checkpoint(
        model_id_or_path, revision=revision, cache_dir=cache_dir, allow_patterns=allow_patterns
    ).local_dir


def _architecture_for(resolved: ResolvedCheckpoint, architecture: Optional[str]) -> Optional[str]:
    """The registry key to load with: the caller's, else the catalogue's.

    Some releases cannot say what they are -- an icefall pruned-RNNT directory
    sniffs as its CTC sibling -- and had to be loaded with ``--architecture``
    by a caller who knew.  The catalogue knows.
    """
    if architecture is not None or resolved.entry is None:
        return architecture
    return resolved.entry.architecture


def from_pretrained(
    model_id_or_path: Union[str, Path],
    *,
    checkpoint_name: str = "final.pt",
    device: str = "cpu",
    dtype: Optional[torch.dtype] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
    architecture: Optional[str] = None,
) -> Tuple[BaseAsrModel, BaseModelConfig]:
    """Load an ASR model + config from a local dir or a HuggingFace Hub id.

    Native OASR checkpoints (``oasr_config.json``, written by ``oasr-convert``)
    load directly with no format conversion; other dirs go through the detected
    (or explicitly overridden) format converter.

    Args:
        model_id_or_path: Local checkpoint directory, or a HuggingFace Hub repo
            id (e.g. ``"Zengwei/icefall-asr-librispeech-zipformer-..."``).
        checkpoint_name: Weights filename inside the resolved dir (Wenet
            ``final.pt`` / Icefall ``pretrained.pt`` — override per format).
        device: Device to map tensors onto.
        dtype: Optional dtype to cast the model into after loading.
        revision: Hub revision (branch / tag / commit) when downloading.
        cache_dir: Hub cache directory override.
        allow_patterns: Restrict which Hub files are downloaded.
        architecture: Explicit registry key, skipping format detection.

    Returns:
        ``(model, config)`` — the live model in eval mode and its config.
    """
    resolved = resolve_checkpoint(
        model_id_or_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=allow_patterns,
    )
    return build_model_from_checkpoint(
        resolved.local_dir,
        checkpoint_name,
        device=device,
        dtype=dtype,
        architecture=_architecture_for(resolved, architecture),
    )


def load_pretrained(
    model_id_or_path: Union[str, Path],
    *,
    checkpoint_name: str = "final.pt",
    device: str = "cpu",
    dtype: Optional[torch.dtype] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
    architecture: Optional[str] = None,
    quantization: Optional[Any] = None,
) -> PretrainedModel:
    """:func:`from_pretrained`, but returning the full :class:`PretrainedModel`.

    Same resolution pipeline; additionally surfaces the converter-emitted
    tokenizer / feature / decoding specs and the weight-load report, so callers
    (the engine, ``oasr-convert``) never re-derive checkpoint metadata.
    """
    resolved = resolve_checkpoint(
        model_id_or_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=allow_patterns,
    )
    local_dir = resolved.local_dir
    architecture = _architecture_for(resolved, architecture)
    # The bundle's state dict always lands host-side: mapping it onto the GPU
    # would keep a full second weight copy resident (the bundle stays alive
    # for its specs) while the model moves over — an 8.4B-parameter speech-LLM
    # checkpoint then cannot fit at all.  ``instantiate_from_bundle`` moves the
    # weight-loaded model to ``device`` as its final step.
    arch, bundle = load_checkpoint_bundle(
        local_dir, checkpoint_name, map_location="cpu", architecture=architecture
    )
    model, config, report = instantiate_from_bundle(
        arch, bundle, device=device, dtype=dtype, quantization=quantization
    )
    logger.info("Loaded %r model from %s (eval mode)", arch, local_dir)
    return PretrainedModel(
        model=model,
        config=config,
        architecture=arch,
        tokenizer_spec=bundle.tokenizer,
        feature_spec=bundle.features,
        decoding=bundle.decoding,
        load_report=report,
    )
