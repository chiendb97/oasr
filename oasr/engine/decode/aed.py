# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Attention encoder-decoder (AED) decode strategy — incremental greedy.

Everything about driving a label-synchronous decoder within the engine's tick
budget lives in :class:`~oasr.engine.decode.incremental.IncrementalArStrategy`;
this module is only what makes an AED decoder different from the speech-LLM one:

* the prompt is the checkpoint's fixed SOT sequence, identical for every row, so
  the prefill is a plain expand (no per-row padding);
* the checkpoint's suppression lists are applied before selection;
* EOS is a single token id;
* greedy emits finals only — token-streaming partials land with the LLM family.

The decoder must expose ``prefill`` / ``step`` / ``select`` and the model config
must provide generation-control ids.  Per-request options carry a generation cap
and sampling controls; ``task`` and ``language`` replace their corresponding SOT
ids.  A request that names no language has it **detected**, when the checkpoint
leaves the language to the audio (:meth:`AedDecodeStrategy._detect_languages`).
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Optional, Tuple

import torch

from oasr.utils.staging import to_device

from .. import health
from ..request import DecodingOptions, Request
from .alignment import TokenAlignment
from .attention_align import resolve_alignment_heads, token_frame_spans
from .base import register_decode_strategy, wants_speech_activity
from .incremental import ArGroup, ArOptions, IncrementalArStrategy, Prefill
from .options import option

if TYPE_CHECKING:
    from oasr.models.base import BaseAsrModel

    from ..config import EngineConfig
    from .detokenize import Detokenizer

logger = logging.getLogger(__name__)


#: Distinct prompt strings whose tokens are kept (:meth:`_encode_prompt`).
_PROMPT_CACHE_SIZE = 256
#: How a Whisper control token is spelled, for naming one found in a prompt.
_CONTROL_TOKEN = re.compile(r"<\|[^|<>]*\|>")


@dataclass(frozen=True)
class AedOptions(ArOptions):
    """AED options: the AR base's, plus what is the checkpoint's to decide."""

    detect_language: Optional[bool] = option(
        None,
        doc=(
            "Detect the language of a request that names none, from one decoder "
            "position after <|startoftranscript|>.  None (default) follows the "
            "checkpoint: on for a multilingual Whisper whose generation config "
            "leaves the language open, off otherwise.  0 decodes such requests "
            "in the checkpoint's default language (<|en|>) instead."
        ),
    )


@register_decode_strategy("aed")
class AedDecodeStrategy(IncrementalArStrategy):
    """Incremental greedy AED decoding."""

    decode_type: ClassVar[str] = "aed"
    options_cls: ClassVar[type] = AedOptions
    emit_partials: ClassVar[bool] = False
    speech_activity_kind: ClassVar[str] = "aed_no_speech"

    @property
    def selective_options(self) -> Tuple[str, ...]:  # type: ignore[override]
        """``task`` and ``language`` have slots in the SOT sequence; ``prompt``
        is declared from what *this* checkpoint can do with one.

        A text prompt goes ahead of ``<|startoftranscript|>``, introduced by
        ``<|startofprev|>``, so it needs that token and a tokenizer that can
        encode.  A bundle with neither refuses the option, which is what the
        whole family did while the prompt was read and dropped.
        """
        return ("task", "language", "prompt") if self._takes_prompt else ("task", "language")

    @property
    def asr_speech_activity_modes(self) -> Tuple[str, ...]:
        """Offline only, and only when the checkpoint carries the token.

        Whisper is trained to predict ``<|nospeech|>`` at the first generated
        position, so the signal exists — but it is read *once per decoding
        window* and describes the whole 30 s, which is why it is published as
        ``no_speech_prob`` rather than as segments.  A snapshot whose converter
        found no such token declares nothing, and a request asking for speech
        activity is refused rather than answered from an unrelated logit.
        """
        token = getattr(self._mcfg, "no_speech_token_id", None)
        return ("offline",) if token is not None else ()

    def __init__(
        self,
        config: "EngineConfig",
        detok: "Detokenizer",
        model: "BaseAsrModel" = None,
    ) -> None:
        super().__init__(config, detok, model)
        # Surface validation lives in ``build_decode_strategy`` via
        # ``oasr.models.interfaces.CAPABILITIES["aed"]`` — one table, one message.
        # Typed ``Any`` deliberately: the members below are a *duck-typed* AED
        # config surface, declared in that table and checked once at
        # construction, so naming a concrete class here would unnecessarily tie
        # the family to one architecture.
        mcfg: Any = model.config
        self._mcfg = mcfg
        self._prompt = list(mcfg.sot_sequence())
        # ``(task, language) -> prompt ids``.  Substituting a slot never changes
        # the prompt's length, so a batch mixing tasks still prefills as one
        # rectangular tensor — the whole reason this is a substitution rather
        # than a re-templating.
        self._prompt_cache: Dict[Tuple[Optional[str], Optional[str]], List[int]] = {
            (None, None): self._prompt
        }
        self._eos = int(mcfg.eos_token_id)
        self._suppress = sorted({int(t) for t in mcfg.suppress_tokens})
        self._begin_suppress = sorted({int(t) for t in mcfg.begin_suppress_tokens})
        # Remaining decoder positions once the prompt is in place.
        self._cap = int(mcfg.max_target_positions) - len(self._prompt) - 1
        # Suppress-id index tensors, materialised per device on first use: an
        # ``index_fill`` with a cached tensor beats re-building an index from a
        # Python list on every step.
        self._suppress_idx: Dict[torch.device, torch.Tensor] = {}
        self._begin_suppress_idx: Dict[torch.device, torch.Tensor] = {}
        self._begin_suppress_mask: Dict[Tuple[torch.device, int], torch.Tensor] = {}

        # -- word timings ------------------------------------------------
        # Declared from what *this* decoder can do: the alignment is a DTW over
        # cross-attention, so a decoder surface without ``cross_attention`` has
        # no way to produce one, and claiming otherwise would admit the request
        # and then answer it with the field missing.
        decoder = getattr(model, "decoder", None) if model is not None else None
        self._can_align = callable(getattr(decoder, "cross_attention", None))
        self._align_heads: Optional[List[Tuple[int, int]]] = None

        # -- text prompt -------------------------------------------------
        tokenizer = getattr(detok, "tokenizer", None)
        sot_prev = getattr(mcfg, "sot_prev_token_id", None)
        self._sot_prev: Optional[int] = None if sot_prev is None else int(sot_prev)
        self._encoder = (
            tokenizer if tokenizer is not None and bool(tokenizer.supports_encode) else None
        )
        # Whisper keeps the last ``n_ctx // 2 - 1`` tokens of a prompt: half the
        # decoder's context, less the token that introduces it.  Here also half
        # of what a row is budgeted, since the pool gives a prompted row no
        # more positions than any other (``_position_budget``); the two agree
        # at the default ``max_new_tokens``.
        self._max_prompt_tokens = max(
            0,
            min(
                int(mcfg.max_target_positions) // 2 - 1,
                self._position_budget() // 2 - 1 - len(self._prompt),
            ),
        )
        self._takes_prompt = bool(
            self._sot_prev is not None and self._encoder is not None and self._max_prompt_tokens
        )
        # Prompt text -> ``<|startofprev|>`` + its tokens.  A deployment's
        # prompts are a handful of fixed strings (a vocabulary, a style), and
        # each is asked for twice per request: at admission and at prefill.
        self._prefix_cache: "OrderedDict[str, List[int]]" = OrderedDict()

        # -- language ----------------------------------------------------
        # Where the language sits in the prompt, and which token is which
        # language.  A checkpoint with no such slot (English-only) has neither.
        self._language_of: Dict[int, str] = {
            int(tok): code
            for code, tok in (getattr(mcfg, "language_token_ids", None) or {}).items()
        }
        self._language_slot: Optional[int] = next(
            (i for i, tok in enumerate(self._prompt) if int(tok) in self._language_of), None
        )
        self._language_ids = sorted(self._language_of)
        self._language_idx: Dict[torch.device, torch.Tensor] = {}
        wanted = getattr(self.options, "detect_language", None)
        if wanted is None:
            wanted = bool(getattr(mcfg, "detect_language", False))
        # Declared from what this checkpoint and decoder can do, like the word
        # timings above: a prompt with no language slot has nothing to detect
        # into, and a decoder without `peek_logits` cannot look before the slot.
        self._detects_language = bool(
            wanted
            and self._language_slot is not None
            and callable(getattr(decoder, "peek_logits", None))
        )
        if wanted and not self._detects_language:
            logger.warning(
                "aed: language detection was asked for, and this checkpoint has no "
                "language slot to detect into (or its decoder cannot read ahead of "
                "it); requests that name no language decode in the default one"
            )

    # ------------------------------------------------------------------
    # IncrementalArStrategy hooks
    # ------------------------------------------------------------------

    def _prefill(
        self,
        requests: List[Request],
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
    ) -> Prefill:
        del enc_lengths  # Whisper: fixed-window encoder output, no padding mask
        device = enc_out.device
        sot = [self._prompt_for(r) for r in requests]
        prefixes = [self._prefix_for(r) for r in requests]
        # Staged through pinned memory: a pageable ``torch.tensor(..., device=)``
        # synchronises the stream, so the host waited here for the encoder it had
        # just queued -- 23 % of Whisper-tiny's host samples at batch 64.
        if not any(prefixes) and all(row is self._prompt for row in sot):
            # The common case — no request overrode task or language, none
            # brought a prompt — stays a single expand rather than a per-row stack.
            prompt = to_device(self._prompt, dtype=torch.long, device=device)
            prompt_ids = prompt.unsqueeze(0).expand(enc_out.size(0), -1).contiguous()
        else:
            rows = [prefix + row for prefix, row in zip(prefixes, sot)]
            if len({len(row) for row in rows}) != 1:
                # ``begin_offline`` prefills rows of one prompt length together.
                raise ValueError(
                    "aed: the rows of one prefill have prompts of different lengths "
                    f"({sorted({len(row) for row in rows})})"
                )
            prompt_ids = to_device(rows, dtype=torch.long, device=device)
        width = int(prompt_ids.size(1))
        # Where ``<|startoftranscript|>`` sits: 0, or after the text prompt.
        sot_at = width - len(self._prompt)
        max_new = [self._row_cap(r, self._room_after(width)) for r in requests]
        # Only a row that asked pays for the extra slice, and only a checkpoint
        # with the token has the signal.
        has_token = getattr(self._mcfg, "no_speech_token_id", None) is not None
        no_speech = has_token and any(wants_speech_activity(r) for r in requests)
        # capacity → the decoder preallocates its KV buffers and every step
        # writes its own row's slot in place.  It is also what makes the state
        # mergeable: a cat-grown cache has no room to hold rows at different
        # offsets.  One per row, so a paged row reserves its own cap rather than
        # its batch's longest (see ``_row_capacity``).
        capacity = [self._row_capacity(width, m) for m in max_new]
        # A prompt's length is the client's: captured, each would be a graph of
        # its own, warmed up for one request.  Those prefills run eager.
        graphs = self._prefill_cache() if sot_at == 0 else None
        detect = self._rows_to_detect(requests)
        with torch.no_grad():
            if detect is not None:
                logits, state = self._prefill_detecting(
                    graphs, enc_out, prompt_ids, capacity, requests, detect, sot_at
                )
                if not no_speech:
                    logits = logits[:, -1]
            elif graphs is None:
                logits, state = self._decoder().prefill(
                    enc_out,
                    prompt_ids,
                    capacity=capacity,
                    kv_manager=self.kv_manager(),
                    **({"all_positions": True} if no_speech else {}),
                    **self._kv_cache_kwargs(),
                )
            else:
                logits, state = self._prefill_captured(graphs, enc_out, prompt_ids, capacity)
                if not no_speech:
                    logits = logits[:, -1]
        no_speech_logits = None
        if no_speech:
            # Whisper predicts ``<|nospeech|>`` in place of the language token,
            # so it is read at the start-of-transcript position — as OpenAI's
            # ``probs_at_sot`` and HF's no-speech detection both do.  The last
            # prompt position, after ``<|notimestamps|>``, puts ~0 on it even
            # for silence.
            no_speech_logits = logits[:, sot_at]
            logits = logits[:, -1]
        return Prefill(
            state=state, logits=logits, max_new=max_new, no_speech_logits=no_speech_logits
        )

    def _room_after(self, prompt_len: int) -> int:
        """Positions a row may generate into once ``prompt_len`` are taken.

        Bounded by the decoder's position table, as ever, and by what the pool
        budgets a row (``_position_budget``): a text prompt comes out of the
        room for the transcript, not out of a neighbour's pages.
        """
        return min(
            int(self._mcfg.max_target_positions) - prompt_len - 1,
            self._position_budget() - prompt_len,
        )

    def begin_offline(
        self,
        requests: List[Request],
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
    ) -> None:
        """Prefill a micro-batch, the rows of each prompt length together.

        The decoder's positions are absolute and its prompt forward rectangular,
        so rows whose prompts differ in length cannot share one.  Without a text
        prompt they never do (``task`` and ``language`` substitute in place) and
        this is the base class's single prefill.  With one, each length is its
        own prefill, and the groups join as any two do (per-row KV offsets).

        Every part is prefilled before any is queued: the caller rejects the
        whole micro-batch when a prefill cannot reserve its KV.
        """
        lengths: Dict[int, List[int]] = {}
        for row, request in enumerate(requests):
            lengths.setdefault(len(self._prefix_for(request)), []).append(row)
        if len(lengths) <= 1:
            super().begin_offline(requests, enc_out, enc_lengths)
            return
        prefilled: List[Tuple[List[Request], torch.Tensor, Prefill]] = []
        try:
            for rows in lengths.values():
                index = to_device(rows, dtype=torch.long, device=enc_out.device)
                part = [requests[row] for row in rows]
                part_enc = enc_out.index_select(0, index)
                plan = self._prefill_making_room(part, part_enc, enc_lengths.index_select(0, index))
                prefilled.append((part, part_enc, plan))
        except Exception as exc:
            health.raise_if_device_died(exc, "a decoder prefill failed", enc_out.device)
            for _part, _enc, plan in prefilled:
                self._release(plan.state)
            raise
        for part, part_enc, plan in prefilled:
            self._register(part, part_enc, plan)

    def _prefill_captured(
        self,
        graphs: Any,
        enc_out: torch.Tensor,
        prompt_ids: torch.Tensor,
        capacity: List[int],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """``decoder.prefill(..., all_positions=True)`` with the prompt forward replayed.

        The state and the cross-attention K/V are built eagerly; the prompt
        forward replays from a graph keyed by the batch width, or runs eagerly
        when that shape is not served.  The same ops either way, so the same
        logits.
        """
        decoder = self._decoder()
        state = decoder.prefill_state(
            enc_out,
            prompt_ids,
            capacity=capacity,
            kv_manager=self.kv_manager(),
            **self._kv_cache_kwargs(),
        )
        try:
            hidden = graphs.prefill(prompt_ids, state)
            if hidden is None:
                hidden = decoder.prefill_hidden(prompt_ids, state)
            else:
                # The replay committed its twin; this is the host's half.
                state["kv"].commit(prompt_ids.size(1))
            return decoder.project(hidden), state
        except Exception:
            self._release(state)
            raise

    def _rows_to_detect(self, requests: List[Request]) -> Optional[List[bool]]:
        """Which rows have their language detected, or ``None`` when none does."""
        if not self._detects_language:
            return None
        rows = [getattr(r.decoding, "language", None) is None for r in requests]
        return rows if any(rows) else None

    def _prefill_detecting(
        self,
        graphs: Any,
        enc_out: torch.Tensor,
        prompt_ids: torch.Tensor,
        capacity: List[int],
        requests: List[Request],
        detect: List[bool],
        sot_at: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """A prefill that first puts each unlabelled row's language in its prompt.

        Unlabelled audio used to be decoded as English, whatever was spoken.
        Whisper predicts the language at the position after
        ``<|startoftranscript|>``, so one decoder position per row answers it:
        read through :meth:`peek_logits` against the cross-attention K/V this
        prefill has just built, which leaves only that one position to compute.
        A text prompt (``sot_at`` tokens ahead of the SOT sequence) is left out
        of that read, as OpenAI's and HF's detection leave it out.

        The detected token goes into the prompt **on the device**.  Reading it
        back first would make the host wait here for the encoder it has just
        queued, on every batch; the copy for the response is queued instead and
        read when the row finishes (:meth:`row_language`).

        Returns ``(logits (B, P, V), state)``: every position, as the captured
        prefill does.
        """
        decoder = self._decoder()
        assert self._language_slot is not None  # `_detects_language`
        slot = sot_at + self._language_slot
        state = decoder.prefill_state(
            enc_out,
            prompt_ids,
            capacity=capacity,
            kv_manager=self.kv_manager(),
            **self._kv_cache_kwargs(),
        )
        try:
            languages = self._ids(self._language_idx, self._language_ids, enc_out)
            after_sot = decoder.peek_logits(prompt_ids[:, sot_at:slot], state)
            best = after_sot.index_select(1, languages).argmax(dim=1)
            mask = to_device(detect, dtype=torch.bool, device=enc_out.device)
            chosen = torch.where(mask, languages.index_select(0, best), prompt_ids[:, slot])
            prompt_ids = prompt_ids.clone()
            prompt_ids[:, slot] = chosen
            if chosen.is_cuda:
                # -1 until the copy lands, so a read that came too early finds
                # no language rather than whatever the pages held.
                host = torch.full((prompt_ids.size(0),), -1, dtype=torch.long).pin_memory()
                host.copy_(chosen, non_blocking=True)
                copied = torch.cuda.Event()
                copied.record()
                landed: Optional[torch.cuda.Event] = copied
            else:
                # A CPU engine: the value is already on the host.
                host, landed = chosen, None
            for row, request in enumerate(requests):
                if detect[row]:
                    request.language_probe = (host, row, landed)

            hidden = graphs.prefill(prompt_ids, state) if graphs is not None else None
            if hidden is None:
                hidden = decoder.prefill_hidden(prompt_ids, state)
            else:
                # The replay committed its twin; this is the host's half.
                state["kv"].commit(prompt_ids.size(1))
            return decoder.project(hidden), state
        except Exception as exc:
            health.raise_if_device_died(exc, "a decoder prefill failed", enc_out.device)
            self._release(state)
            raise

    def _detected_token(self, request: Request) -> Optional[int]:
        """The language token detected for ``request``, or ``None``.

        The prefill queued its copy and did not wait.  By the time a row is
        finalized its tokens have been read back and the copy has long landed,
        but that is an observation about the order of the work, not a guarantee:
        the event recorded behind the copy is, and waiting on one that has
        fired costs nothing.
        """
        probe = getattr(request, "language_probe", None)
        if probe is None:
            return None
        host, row, landed = probe
        if landed is not None and not landed.query():
            landed.synchronize()
        token = int(host[row])
        return token if token >= 0 else None

    def row_language(self, request: Request) -> Optional[str]:
        """The language this request's transcript was decoded in.

        The one it named; else the one detected for it; else the checkpoint's
        own, which is what its prompt carried.  ``None`` only for a checkpoint
        with no language at all.
        """
        named = getattr(request.decoding, "language", None)
        if named:
            return str(named)
        detected = self._detected_token(request)
        if detected is not None:
            return self._language_of.get(detected)
        if self._language_slot is None:
            return None
        return self._language_of.get(int(self._prompt[self._language_slot]))

    def _prefix_for(self, request: Request) -> List[int]:
        """``<|startofprev|>`` and the request's prompt tokens, or ``[]``.

        Validated at admission (:meth:`validate_options`), so the encode here
        is a cache hit.
        """
        text = getattr(request.decoding, "prompt", None)
        if not text or not self._takes_prompt:
            return []
        return self._encode_prompt(text)

    def _encode_prompt(self, text: str) -> List[int]:
        """Prompt text → ``[<|startofprev|>, *tokens]``, as Whisper conditions on it.

        ``" " + text.strip()``, the last ``n_ctx // 2 - 1`` tokens of it: what
        OpenAI's ``DecodingTask`` and HF's ``get_prompt_ids`` build.  A prompt
        that spells a control token is refused, as both of those refuse it: the
        text is the caller's, and ``<|notimestamps|>`` typed into it would
        otherwise reach the decoder as the token.
        """
        cached = self._prefix_cache.get(text)
        if cached is not None:
            self._prefix_cache.move_to_end(text)
            return cached
        stripped = text.strip()
        assert self._encoder is not None and self._sot_prev is not None  # `_takes_prompt`
        tokens = [int(t) for t in self._encoder.encode(" " + stripped)] if stripped else []
        # Every Whisper control token sits at or above ``<|endoftext|>``.
        control = next((t for t in tokens if t >= self._eos), None)
        if control is not None:
            spelled = _CONTROL_TOKEN.search(stripped)
            raise ValueError(
                "the prompt contains a control token "
                f"({spelled.group(0) if spelled else f'id {control}'}); a prompt is plain text"
            )
        prefix = [self._sot_prev, *tokens[-self._max_prompt_tokens :]] if tokens else []
        self._prefix_cache[text] = prefix
        while len(self._prefix_cache) > _PROMPT_CACHE_SIZE:
            self._prefix_cache.popitem(last=False)
        return prefix

    def _prompt_as_decoded(self, request: Request) -> List[int]:
        """The whole prompt ``request`` was decoded behind.

        The text prompt, then the SOT sequence with the language that was
        *detected* in its slot where one was: a teacher-forced pass behind the
        default language would align a different decode.
        """
        prefix = self._prefix_for(request)
        sot = self._prompt_for(request)
        detected = self._detected_token(request)
        if detected is not None and self._language_slot is not None:
            sot = list(sot)
            sot[self._language_slot] = detected
        return prefix + sot

    def _prompt_for(self, request: Request) -> List[int]:
        """This request's SOT sequence, with its task / language slots applied.

        Validated at admission (:meth:`validate_options`), so a lookup failure
        here would be an engine bug rather than a client error.
        """
        opts = request.decoding
        key = (
            getattr(opts, "task", None) if opts else None,
            getattr(opts, "language", None) if opts else None,
        )
        if key == (None, None):
            return self._prompt
        cached = self._prompt_cache.get(key)
        if cached is None:
            cached = list(self._mcfg.sot_sequence(task=key[0], language=key[1]))
            if len(cached) != len(self._prompt):
                # Substitution must be length-preserving; anything else would
                # need per-row prefill padding, which this path does not do.
                raise ValueError(
                    f"decoder prompt for task={key[0]!r} language={key[1]!r} has "
                    f"{len(cached)} tokens, expected {len(self._prompt)}"
                )
            self._prompt_cache[key] = cached
        return cached

    @property
    def word_timing_modes(self) -> Tuple[str, ...]:
        """Offline only — so is the family — and only for greedy decoding with a
        decoder that can report its cross-attention.

        Beam search runs in an :class:`ArBeamGroup`, which retains no encoder
        output to re-forward against and finalizes through its own path; the
        alignment would silently produce nothing.  Declaring it here is what
        turns that into a refusal at admission.
        """
        return ("offline",) if self._can_align and self._beam <= 1 else ()

    def prefill_no_speech(
        self, requests: List[Request], logits: Optional[torch.Tensor]
    ) -> List[Optional[float]]:
        """``P(<|nospeech|>)`` per row, from the start-of-transcript logits.

        One softmax over ``(B, V)`` and one small device→host copy, and only when
        a row asked — the copy is a stream synchronisation, which is exactly the
        kind of cost that must not land on requests that did not ask for it.
        """
        if logits is None or not any(wants_speech_activity(r) for r in requests):
            return [None] * len(requests)
        detector = self._speech_detector(
            no_speech_token_id=getattr(self._mcfg, "no_speech_token_id", None)
        )
        if detector is None:
            return [None] * len(requests)
        lengths = torch.ones(logits.size(0), dtype=torch.int64, device=logits.device)
        speech, _frames = detector.detect_from_asr(logits, lengths)
        values = speech.squeeze(1).detach().to("cpu", dtype=torch.float32).tolist()
        return [
            (1.0 - float(v)) if wants_speech_activity(r) else None for r, v in zip(requests, values)
        ]

    def validate_options(
        self, options: Optional[DecodingOptions], *, streaming: bool = False
    ) -> None:
        """Resolve ``task`` / ``language`` against *this checkpoint* now.

        The base class only asks whether the family understands the option at
        all.  Whether this Whisper snapshot knows ``<|yue|>`` is a checkpoint
        question, and answering it at admission is what turns "unknown
        language" into a 400 for that request instead of a raise from inside a
        prefill shared with unrelated requests.
        """
        super().validate_options(options, streaming=streaming)
        if options is None:
            return
        if options.task is not None or options.language is not None:
            self._mcfg.sot_sequence(task=options.task, language=options.language)
        if options.prompt and self._takes_prompt:
            # Encoded here, so a prompt that cannot be one is this request's
            # error; the prefill finds the result cached.
            self._encode_prompt(options.prompt)

    def _is_eos(self, token: int) -> bool:
        return token == self._eos

    def _process_logits(self, logits: torch.Tensor, group: ArGroup) -> torch.Tensor:
        """Apply Whisper's suppress lists.

        ``begin_suppress_tokens`` applies only to a row's *first* generated
        position, which the group answers per row (``fresh_rows``) rather than
        per group: a merged group holds rows prefilled this tick next to rows
        forty steps in, and a beam group's ``tokens`` is ``B x k`` *nested* lists
        where ``not tokens[0]`` would be ``False`` from step one.

        Out-of-place (``index_fill`` / ``index_put``) because ``logits`` may alias
        ``group.last_logits``.
        """
        if self._suppress:
            logits = logits.index_fill(
                1, self._ids(self._suppress_idx, self._suppress, logits), -torch.inf
            )
        if not self._begin_suppress:
            return logits
        rows = group.fresh_rows()
        if not rows:
            return logits
        ids = self._ids(self._begin_suppress_idx, self._begin_suppress, logits)
        if len(rows) == logits.size(0):
            return logits.index_fill(1, ids, -torch.inf)
        row_idx = torch.tensor(rows, dtype=torch.long, device=logits.device)
        out = logits.clone()
        out[row_idx.unsqueeze(1), ids.unsqueeze(0)] = -torch.inf
        return out

    def _loop_filter(self) -> Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor]:
        """:meth:`_process_logits` with the fresh rows given as a device mask.

        The same values: the suppress list by ``index_fill``, and the begin list
        on the fresh rows by a ``masked_fill`` over a ``(V,)`` mask where the
        eager path indexes the rows it found on the host.  The index tensor and
        the mask are built by the loop's warm-up, before its capture, and kept
        here for as long as the graph reads them.
        """

        def suppress(logits: torch.Tensor, fresh: Optional[torch.Tensor]) -> torch.Tensor:
            if self._suppress:
                logits = logits.index_fill(
                    1, self._ids(self._suppress_idx, self._suppress, logits), -torch.inf
                )
            if fresh is None or not self._begin_suppress:
                return logits
            begin = self._begin_mask(logits)
            return logits.masked_fill(fresh.unsqueeze(1) & begin.unsqueeze(0), -torch.inf)

        return suppress

    def _begin_mask(self, like: torch.Tensor) -> torch.Tensor:
        """``(V,)`` bool, True at the ``begin_suppress_tokens``; one per device and width."""
        key = (like.device, int(like.size(-1)))
        mask = self._begin_suppress_mask.get(key)
        if mask is None:
            ids = self._ids(self._begin_suppress_idx, self._begin_suppress, like)
            mask = torch.zeros(key[1], dtype=torch.bool, device=like.device)
            mask.index_fill_(0, ids, True)
            self._begin_suppress_mask[key] = mask
        return mask

    @staticmethod
    def _ids(
        cache: Dict[torch.device, torch.Tensor], ids: List[int], like: torch.Tensor
    ) -> torch.Tensor:
        idx = cache.get(like.device)
        if idx is None:
            idx = torch.tensor(ids, dtype=torch.long, device=like.device)
            cache[like.device] = idx
        return idx

    # ------------------------------------------------------------------
    # Word timings (cross-attention DTW)
    # ------------------------------------------------------------------

    def _heads(self) -> List[Tuple[int, int]]:
        """The ``(layer, head)`` set to average, resolved once and cached."""
        if self._align_heads is None:
            heads, declared = resolve_alignment_heads(
                getattr(self._mcfg, "alignment_heads", None),
                int(self._mcfg.decoder_layers),
                int(self._mcfg.decoder_attention_heads),
            )
            if not declared:
                logger.warning(
                    "this checkpoint declares no alignment_heads "
                    "(generation_config.json); word timestamps will average all "
                    "%d heads of the upper %d decoder layers, which is noisier "
                    "and needs more transient memory than the published set",
                    len(heads),
                    int(self._mcfg.decoder_layers) - int(self._mcfg.decoder_layers) // 2,
                )
            self._align_heads = heads
        return self._align_heads

    @torch.no_grad()
    def _align_row(
        self, request: Request, enc_out: torch.Tensor, tokens: List[int]
    ) -> Optional[List[TokenAlignment]]:
        """One teacher-forced pass → per-token spans and posteriors.

        The pass covers ``prompt + tokens`` because the decoder is causal and
        the transcript's attention depends on the prompt preceding it; only the
        transcript's rows are then aligned — the SOT tokens are control, not
        speech, and leaving them in drags the first word's span back to frame 0.
        """
        prompt = self._prompt_as_decoded(request)
        ids = torch.tensor([prompt + tokens], dtype=torch.long, device=enc_out.device)
        heads = self._heads()
        weights, logits = self._decoder().cross_attention(
            enc_out, ids, heads, max_frames=self._real_frames(request, enc_out)
        )
        # Rows ``len(prompt) - 1 .. -2`` of the logits predict ``tokens``: step
        # j's distribution sits at the position of the token *before* it.
        lp = torch.log_softmax(logits[0, len(prompt) - 1 : -1].float(), dim=-1)
        want = torch.tensor(tokens, dtype=torch.long, device=lp.device)
        probs = lp.gather(1, want.unsqueeze(1)).squeeze(1).exp().clamp_(0.0, 1.0).tolist()

        spans = token_frame_spans(
            weights[0, :, len(prompt) :].float().cpu().numpy(),
            num_frames=int(weights.size(-1)),
        )
        if spans is None or len(spans) != len(tokens):
            return None
        return [
            TokenAlignment(
                token=int(tok),
                start_frame=float(start),
                end_frame=float(max(end, start + 1)),
                confidence=float(prob),
            )
            for tok, (start, end), prob in zip(tokens, spans, probs)
        ]

    def _real_frames(self, request: Request, enc_out: torch.Tensor) -> int:
        """Encoder frames that are audio rather than the padded 30 s window.

        Whisper's encoder always emits ``max_source_positions`` frames, so a 4 s
        clip is followed by 26 s of silence the DTW would otherwise walk into.
        The count comes from the request's own feature-frame estimate divided by
        the encoder's subsampling — accurate to a frame, which at 20 ms is far
        finer than the boundary it is protecting.
        """
        total = int(enc_out.size(1))
        # Zero is a clip shorter than one feature frame, not an unknown length:
        # read as unknown, it made the whole window audio and timed words to 30 s.
        frames = int(request.num_frames)
        rate = int(getattr(self._model.encoder, "subsampling_rate", 1) or 1)
        return max(1, min(total, -(-frames // rate)))
