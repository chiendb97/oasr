# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CTC + attention-decoder rescoring (WeNet U2/U2++ ``attention_rescoring``).

Two-stage offline decode for hybrid checkpoints that carry both a CTC head and
an AED (bi)transformer decoder:

1. **CTC n-best** — the GPU prefix beam search
   (:func:`oasr.functionals.ctc_decode.ctc_beam_search_decode`) already returns the full
   beam per utterance (``tokens[b][k]`` + ``scores[b, k]``).
2. **One teacher-forced decoder pass** — every hypothesis of every utterance is
   scored in a single batched forward (left-to-right, plus the right-to-left
   branch when the checkpoint has one), *not* an autoregressive loop.
3. **Score fusion** — WeNet semantics, vectorized::

       score = (1 - rw) * Σ log p_l2r(y_j) + rw * Σ log p_r2l(y_j)
               + ctc_weight * ctc_score          (each Σ includes the eos term)

   and the fused argmax per utterance wins.

``consumes = "both"``: the offline executor feeds an
:class:`~oasr.engine.decode.base.EncodeOutput` (hidden states for the decoder's
cross-attention + CTC log-probs for the beam search) from one encoder forward.
Streaming is rejected at engine construction (final-only streaming rescoring is
a planned follow-up); the streaming entry points below raise defensively.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Optional, Tuple

import torch

from oasr.functionals.ctc_decode import (
    GpuDecoderConfig,
    ctc_beam_search_decode,
    ctc_beam_search_decode_async,
)
from oasr.models.decoders.transformer_decoder import add_sos_eos, reverse_pad_list
from oasr.utils.staging import to_device

from ..request import Request, RequestOutput
from .base import DecodeStrategy, EncodeOutput, register_decode_strategy
from .ctc_align import attach_emission_timings
from .ctc_gpu import _declare_cap
from .options import option, option_factory

if TYPE_CHECKING:
    from oasr.models.base import BaseAsrModel

    from ..config import EngineConfig
    from .detokenize import Detokenizer

logger = logging.getLogger(__name__)

#: Rows per fp32 upcast chunk in :meth:`_gather_scores`.  Bounds the transient
#: to ``rows * L * V`` floats regardless of batch or beam width; large enough
#: that the loop is a handful of iterations at realistic shapes.
_SCORE_CHUNK_ROWS = 32

#: Padding marker for hypothesis tensors (WeNet ``IGNORE_ID``).
_IGNORE_ID = -1


@dataclass(frozen=True)
class RescoringOptions:
    """Options for CTC n-best + attention-decoder rescoring."""

    ctc_weight: float = option(
        0.5,
        legacy="rescoring_ctc_weight",
        doc="Weight of the CTC n-best score in the WeNet fusion.",
    )
    reverse_weight: Optional[float] = option(
        None,
        legacy="rescoring_reverse_weight",
        doc="Right-to-left decoder weight; None uses the checkpoint's trained value.",
    )
    nbest: Optional[int] = option(
        None,
        doc=(
            "Hypotheses rescored per utterance.  None = the full CTC beam.  "
            "Decouples decoder cost from beam width: the decoder pass is "
            "B*nbest rows, so a wide beam need not multiply it."
        ),
    )
    demote_empty_hyps: bool = option(
        False,
        doc=(
            "Rank empty hypotheses last unless every hypothesis is empty.  An "
            "empty prefix scores a bare log p(eos|sos), which can out-rank a "
            "real transcript whose CTC score is very negative.  Off by default: "
            "WeNet's attention_rescoring re-ranks the whole beam including "
            "empty rows, and that is what the parity oracle pins."
        ),
    )
    decoder_config: GpuDecoderConfig = option_factory(
        GpuDecoderConfig,
        legacy="ctc_decoder_config",
        doc="CTC beam config used for stage 1 (shared with decoder_type=ctc_cuda).",
    )

    def __post_init__(self) -> None:
        if self.nbest is not None and self.nbest < 1:
            raise ValueError(f"nbest must be >= 1 or None, got {self.nbest!r}")


@register_decode_strategy("ctc_aed_rescoring")
class CtcAedRescoringStrategy(DecodeStrategy):
    """Offline CTC n-best + attention-decoder rescoring for hybrid models."""

    decode_type = "ctc_aed_rescoring"
    consumes = "both"
    options_cls = RescoringOptions
    speech_activity_kind: ClassVar[str] = "ctc_blank"

    def speech_activity_kwargs(self) -> Dict[str, Any]:
        """The blank id, which is where this family's speech signal lives."""
        return {"blank_id": int(self.options.decoder_config.blank_id)}

    @property
    def asr_speech_activity_modes(self) -> Tuple[str, ...]:
        """Offline-only, like the family.  ``consumes="both"`` means the CTC
        log-probs arrive alongside the hidden states, so the blank posterior
        costs nothing here either."""
        return ("offline",)

    @property
    def word_timing_modes(self) -> Tuple[str, ...]:
        """Offline-only by construction — so is the family.  The alignment runs
        against the CTC log-probs, on whichever hypothesis *won the fusion*,
        which is the one the caller is shown."""
        return ("offline",)

    def __init__(
        self,
        config: "EngineConfig",
        detok: "Detokenizer",
        model: "BaseAsrModel" = None,
    ) -> None:
        super().__init__(config, detok, model)
        # Surface validation lives in ``build_decode_strategy`` via
        # ``oasr.models.interfaces.CAPABILITIES["ctc_aed_rescoring"]``.
        decoder = model.decoder
        decoder_cfg = model.config.decoder
        self._decoder = decoder
        self._sos = int(decoder_cfg.sos_id)
        self._eos = int(decoder_cfg.eos_id)
        self._vocab = int(decoder_cfg.vocab_size)
        self._ctc_weight = float(self.options.ctc_weight)
        # None → rescore the whole CTC beam (previous behaviour).
        self._nbest = self.options.nbest
        self._demote_empty = bool(self.options.demote_empty_hyps)
        # None → the checkpoint's trained reverse weight; explicitly 0.0 (or a
        # decoder without a right-to-left branch) skips the reverse pass.
        rw = self.options.reverse_weight
        self._reverse_weight = float(decoder_cfg.reverse_weight if rw is None else rw)
        if self._reverse_weight > 0.0 and not getattr(decoder, "has_reverse", False):
            logger.warning(
                "rescoring_reverse_weight=%.2f but the decoder has no "
                "right-to-left branch; running left-to-right only",
                self._reverse_weight,
            )
            self._reverse_weight = 0.0

    # ------------------------------------------------------------------
    # Offline
    # ------------------------------------------------------------------

    def decode_offline(
        self,
        enc_out: EncodeOutput,
        enc_lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> List[RequestOutput]:
        assert isinstance(enc_out, EncodeOutput), (
            "ctc_aed_rescoring consumes 'both'; the executor must pass an "
            f"EncodeOutput, got {type(enc_out).__name__}"
        )
        hidden, log_probs = enc_out.hidden, enc_out.log_probs
        assert hidden is not None, "ctc_aed_rescoring needs the encoder's hidden states"
        cfg = self.options.decoder_config

        # ---- stage 1: CTC n-best (GPU prefix beam search) -----------------
        result = ctc_beam_search_decode(
            log_probs,
            enc_lengths,
            beam_size=cfg.beam_size,
            blank_id=cfg.blank_id,
            blank_threshold=cfg.blank_threshold,
            max_seq_len=cfg.max_seq_len,
            use_paged_memory=cfg.use_paged_memory,
            page_size=cfg.page_size,
            want_times=requests is not None,
        )
        B = hidden.size(0)
        device = hidden.device
        beam = self._rescored_width()
        ctc_scores = result.scores[:, :beam].to(device=device, dtype=torch.float32)  # (B, beam)

        # ---- stage 2: one batched teacher-forced decoder pass --------------
        hyps: List[List[int]] = [
            (result.tokens[b][k] if k < len(result.tokens[b]) else [])
            for b in range(B)
            for k in range(beam)
        ]
        max_len = max((len(h) for h in hyps), default=0)
        hyps_pad = self._pad_hypotheses(result, hyps, beam, max(max_len, 1), device)
        fused = self._fused_scores(hidden, enc_lengths, hyps_pad, ctc_scores, B, beam)

        outputs, winners = self._rank(result.tokens, fused.cpu().tolist(), B, beam)
        if requests is not None and log_probs is not None:
            # Time the hypothesis that *won the fusion*, not the CTC-best.
            # Rescoring exists precisely because the two disagree, and the beam
            # recorded a frame list per row — so the winner's timings are an
            # index, not a re-derivation.
            attach_emission_timings(
                self, requests, outputs, result.times, log_probs, beam_index=winners
            )
        if log_probs is not None:
            self.attach_asr_speech_activity(
                outputs, log_probs, enc_lengths, requests, blank_id=cfg.blank_id
            )
        return outputs

    @torch.no_grad()
    def decode_offline_async(
        self,
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> Optional[Callable[[], List[RequestOutput]]]:
        """:meth:`decode_offline` with only the hypothesis lengths read up front.

        The synchronous decode drains the stream twice: once for the whole CTC
        n-best (tokens, frames, scores) before the decoder pass, and once for
        the fused scores after it, so the host's ranking and detokenizing run in
        front of an idle GPU and no decode overlaps the next forward.  Only one
        host value actually gates the decoder -- the longest rescored
        hypothesis, which sizes its width -- so here the lengths are copied
        first and waited on alone, the hypotheses are cut out of the beam's own
        device tokens, the decoder pass and the fusion are queued, and the fused
        scores come back through pinned memory with the n-best behind an event
        the returned call waits on.  The math is :meth:`_fused_scores` in both
        paths, so the result is the same.

        Only for a batch that asked for neither word timings nor speech activity
        (``requests is None``): both read the log-probs after the read-back.
        """
        if requests is not None or not isinstance(enc_out, EncodeOutput):
            return None
        hidden, log_probs = enc_out.hidden, enc_out.log_probs
        if hidden is None or log_probs is None or not log_probs.is_cuda:
            return None
        cfg = self.options.decoder_config
        pending = ctc_beam_search_decode_async(
            log_probs,
            enc_lengths,
            beam_size=cfg.beam_size,
            blank_id=cfg.blank_id,
            blank_threshold=cfg.blank_threshold,
            max_seq_len=cfg.max_seq_len,
            use_paged_memory=cfg.use_paged_memory,
            page_size=cfg.page_size,
            early_lengths=True,
        )
        token_ids = pending.token_ids
        assert token_ids is not None
        B = hidden.size(0)
        device = hidden.device
        beam = self._rescored_width()
        n = B * beam
        width_cap = int(token_ids.size(2))
        # The same clamp ``extract_beam_tokens`` applies to the host lists.
        host_lens = pending.host_lengths()[:, :beam].clamp(0, width_cap)
        max_len = int(host_lens.max()) if host_lens.numel() else 0
        width = max(max_len, 1)
        lens = pending.lengths[:, :beam].clamp(0, width_cap).reshape(n).long()
        rows = token_ids[:, :beam, :width].reshape(n, width).long()
        pos = torch.arange(width, device=device)
        hyps_pad = torch.where(pos.unsqueeze(0) < lens.unsqueeze(1), rows, _IGNORE_ID)
        ctc_scores = pending.scores[:, :beam].to(dtype=torch.float32)
        fused = self._fused_scores(hidden, enc_lengths, hyps_pad, ctc_scores, B, beam)
        fused_host = torch.empty(fused.shape, dtype=fused.dtype, pin_memory=True)
        fused_host.copy_(fused, non_blocking=True)
        landed = torch.cuda.Event()
        landed.record()

        def collect() -> List[RequestOutput]:
            landed.synchronize()
            result = pending.result()
            outputs, _winners = self._rank(result.tokens, fused_host.tolist(), B, beam)
            return outputs

        return collect

    def _rescored_width(self) -> int:
        """Hypotheses rescored per utterance: the beam, or ``nbest`` of it.

        Decoder rows scale with this width, so only the leading CTC candidates
        are rescored when ``nbest`` is set.
        """
        beam = int(self.options.decoder_config.beam_size)
        if self._nbest is not None:
            beam = min(beam, self._nbest)
        return beam

    def _fused_scores(
        self,
        hidden: torch.Tensor,
        enc_lengths: torch.Tensor,
        hyps_pad: torch.Tensor,
        ctc_scores: torch.Tensor,
        B: int,
        beam: int,
    ) -> torch.Tensor:
        """``(B, beam)`` fused scores of ``_IGNORE_ID``-padded hypotheses, on the device."""
        hyps_lens = (hyps_pad != _IGNORE_ID).sum(dim=1)  # (n,)

        # Ids outside the decoder vocab cannot be scored (the CTC head is
        # 8-padded past the raw vocab; its pad logits never win a beam in
        # practice, but stay defensive): clamp for the embedding and force the
        # fused score of any such hypothesis to -inf.
        valid_hyp = (hyps_pad < self._vocab).all(dim=1)
        hyps_pad = torch.where(
            (hyps_pad >= self._vocab) & (hyps_pad != _IGNORE_ID),
            torch.zeros_like(hyps_pad),
            hyps_pad,
        )

        ys_in, ys_out = add_sos_eos(hyps_pad, self._sos, self._eos, _IGNORE_ID)
        ys_in_lens = hyps_lens + 1

        # One memory row per utterance: the decoder projects its cross-attention
        # keys and values once and repeats them over the beam, where repeating
        # the memory itself made every layer of both directions project it
        # ``beam`` times over.
        memory = hidden
        memory_lens = enc_lengths.to(hidden.device)

        r_ys_in = None
        use_reverse = self._reverse_weight > 0.0
        if use_reverse:
            r_hyps_pad = reverse_pad_list(hyps_pad, hyps_lens, _IGNORE_ID)
            r_ys_in, r_ys_out = add_sos_eos(r_hyps_pad, self._sos, self._eos, _IGNORE_ID)

        with torch.no_grad():
            l_logits, r_logits = self._decoder(
                memory, memory_lens, ys_in, ys_in_lens, r_ys_in, memory_repeats=beam
            )

        # ---- stage 3: score fusion (vectorized WeNet math) ------------------
        l_scores = self._gather_scores(l_logits, ys_out)  # (n,)
        if use_reverse and r_logits is not None:
            r_scores = self._gather_scores(r_logits, r_ys_out)
            att_scores = (1.0 - self._reverse_weight) * l_scores + self._reverse_weight * r_scores
        else:
            att_scores = l_scores

        fused = att_scores.view(B, beam) + self._ctc_weight * ctc_scores
        fused = fused.masked_fill(~valid_hyp.view(B, beam), float("-inf"))
        if self._demote_empty:
            # Only where a real alternative exists — an all-empty row is a
            # legitimate result for silence, and -inf-ing it would make the
            # ranking arbitrary rather than empty.
            empty = (hyps_lens == 0).view(B, beam)
            fused = fused.masked_fill(empty & ~empty.all(dim=1, keepdim=True), float("-inf"))
        return fused

    def _rank(
        self,
        tokens: List[List[List[int]]],
        fused_cpu: List[List[float]],
        B: int,
        beam: int,
    ) -> Tuple[List[RequestOutput], List[int]]:
        """Re-rank each utterance's CTC beam by fused score: ``(outputs, winners)``."""
        max_seq_len = self.options.decoder_config.max_seq_len
        outputs: List[RequestOutput] = []
        winners: List[int] = []
        for b in range(B):
            # Re-rank the CTC beam by fused score (stable, so exact ties keep
            # the CTC order); the head of the ranking is the rescored result.
            order = sorted(range(beam), key=lambda k: fused_cpu[b][k], reverse=True)
            token_seqs = [tokens[b][k] for k in order]
            winners.append(order[0])
            out = RequestOutput(
                request_id="",
                text=self._detok.detokenize(token_seqs[0]),
                tokens=token_seqs,
                scores=[fused_cpu[b][k] for k in order],
                finished=True,
            )
            # The first pass stops appending at its token capacity, as the CTC
            # family does; that family reports it, and so must this one.  The
            # winner may be a shorter hypothesis than the CTC-best one, so the
            # longer of the two decides: a capped first pass means the beam the
            # winner was chosen from was cut, whichever row won.
            ctc_best = tokens[b][0] if tokens[b] else []
            outputs.append(_declare_cap(out, max(token_seqs[0], ctc_best, key=len), max_seq_len))
        return outputs, winners

    @staticmethod
    def _pad_hypotheses(
        result, hyps: List[List[int]], beam: int, width: int, device: torch.device
    ) -> torch.Tensor:
        """``(B * beam, width)`` int64 hypotheses, ``_IGNORE_ID``-padded.

        Cut out of the beam search's own device output rather than rebuilt from
        the host lists.  The old loop issued one ``torch.tensor(h, device=...)``
        per hypothesis — 320 per ``B = 32`` batch at beam 10 — and each is a
        *pageable* host-to-device copy, which drains the stream before it
        stages: 2608 synchronisations and 5664 copies per 256 utterances, with
        the GPU 55% busy.  The device already holds exactly these tokens; only
        the lengths come from the host lists (one staged copy), so every row is
        what it was — the positions past a row's length are masked either way.
        """
        n = len(hyps)
        token_ids = getattr(result, "token_ids", None)
        if token_ids is None or token_ids.device != device or token_ids.size(2) < width:
            # Not the offline beam search's result; build it on the host, once.
            host = torch.full((n, width), _IGNORE_ID, dtype=torch.long)
            for i, h in enumerate(hyps):
                if h:
                    host[i, : len(h)] = torch.tensor(h, dtype=torch.long)
            if device.type == "cuda":
                return host.pin_memory().to(device, non_blocking=True)
            return host.to(device)
        lens = to_device([len(h) for h in hyps], dtype=torch.long, device=device)
        rows = token_ids[:, :beam, :width].reshape(n, width).long()
        pos = torch.arange(width, device=device)
        return torch.where(pos.unsqueeze(0) < lens.unsqueeze(1), rows, _IGNORE_ID)

    @staticmethod
    def _gather_scores(logits: torch.Tensor, ys_out: torch.Tensor) -> torch.Tensor:
        """Sum per-token log-probs along each hypothesis (incl. the eos term).

        ``logits``: ``(n, L, V)`` decoder output; ``ys_out``: ``(n, L)`` target
        layout (``hyp + [eos]``, ``_IGNORE_ID``-padded) — position ``j`` of
        ``ys_out`` is scored by decoder step ``j``, which matches WeNet's
        ``decoder_out[i][j][hyp[j]] … + decoder_out[i][len][eos]``.

        Only ``n * L`` scalars are ever read, so materialising a full
        ``(n, L, V)`` fp32 ``log_softmax`` to index into is pure waste: at
        ``B=16, nbest=10, L=50, V=5000`` that is ~160 MB of transient, on top of
        the ~160 MB fp32 upcast feeding it.  ``log p(y) = logit_y - logsumexp``
        reads the same numbers with an ``(n, L)`` result, and the upcast is
        chunked over rows so the peak no longer scales with the beam.

        Numerically identical to the previous form up to fp32 rounding —
        ``log_softmax`` computes exactly this, and both reduce in fp32.
        """
        mask = ys_out != _IGNORE_ID
        idx = ys_out.masked_fill(~mask, 0).unsqueeze(-1)
        n = logits.size(0)
        tok_lp = torch.empty((n, logits.size(1)), dtype=torch.float32, device=logits.device)
        step = max(1, min(n, _SCORE_CHUNK_ROWS))
        for s in range(0, n, step):
            e = min(s + step, n)
            lg = logits[s:e].float()
            tok_lp[s:e] = lg.gather(2, idx[s:e]).squeeze(-1) - lg.logsumexp(dim=-1)
        return (tok_lp * mask).sum(dim=1)

    # ------------------------------------------------------------------
    # Streaming (offline-only strategy; engine rejects at construction)
    # ------------------------------------------------------------------

    def decode_streaming_batch(
        self, requests: List[Request], enc_out_map: Dict[str, torch.Tensor]
    ) -> List[RequestOutput]:
        raise NotImplementedError(
            "ctc_aed_rescoring is offline-only (final-only streaming rescoring "
            "is a planned follow-up)"
        )

    def decode_streaming_chunk(self, request: Request, enc_out: torch.Tensor) -> RequestOutput:
        raise NotImplementedError(
            "ctc_aed_rescoring is offline-only (final-only streaming rescoring "
            "is a planned follow-up)"
        )

    def finalize(self, request: Request) -> RequestOutput:
        raise NotImplementedError(
            "ctc_aed_rescoring is offline-only (final-only streaming rescoring "
            "is a planned follow-up)"
        )
