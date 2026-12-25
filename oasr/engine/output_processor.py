# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Decode + detokenization facade for the ASR engine.

``OutputProcessor`` is a thin facade over a pluggable
:class:`~oasr.engine.decode.DecodeStrategy` (selected by the model's
``decode_type`` + ``config.decoder_type``) and a shared
:class:`~oasr.engine.decode.Detokenizer`.  The executors call the same four
methods regardless of decode family; the strategy owns the algorithm and any
per-request decode state.  Add a decode family by registering a new
``DecodeStrategy`` — no change here.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Union

import torch

from .config import EngineConfig
from .decode import Detokenizer, build_decode_strategy
from .decode.alignment import wants_word_timings
from .decode.base import wants_speech_activity
from .request import Request, RequestOutput

logger = logging.getLogger(__name__)


class OutputProcessor:
    """Routes encoder output to the active :class:`DecodeStrategy`.

    Parameters
    ----------
    config : EngineConfig
        Engine configuration.
    decode_type : str
        The model's decode family (``model.decode_type``); selects the strategy
        together with ``config.decoder_type`` (``"ctc_cuda"`` / ``"ctc_wfst"``
        for CTC).  Defaults to ``"ctc"``.
    """

    def __init__(
        self, config: EngineConfig, decode_type: str = "ctc", model=None, tokenizer=None
    ) -> None:
        self._config = config
        self._decode_type = decode_type
        # ``tokenizer`` (an :class:`oasr.tokenizers.Tokenizer` built from the
        # checkpoint's converter-emitted TokenizerSpec) takes precedence; the
        # config paths are the legacy sniffed fallback.
        self._detok = Detokenizer(
            config.sentencepiece_model, config.unit_table, tokenizer=tokenizer
        )
        # ``model`` is threaded to the strategy so autoregressive families can
        # reach ``model.decoder`` / ``model.joiner`` (CTC strategies ignore it).
        self._strategy = build_decode_strategy(decode_type, config, self._detok, model)

    @property
    def strategy(self):
        """The active :class:`~oasr.engine.decode.DecodeStrategy`."""
        return self._strategy

    # ------------------------------------------------------------------
    # Offline
    # ------------------------------------------------------------------

    def decode_offline(
        self,
        log_probs: torch.Tensor,
        lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> List[RequestOutput]:
        """Decode a batched encoder output → one final output per row.

        ``requests`` rides along in row order for the families that read
        per-request options at decode time (``word_timestamps``,
        ``vad_events``); it is dropped when nothing in the micro-batch asked, so
        the default path hands the strategy exactly what it used to get.
        """
        return self._strategy.decode_offline(log_probs, lengths, self._asking(requests))

    def decode_offline_async(
        self,
        log_probs: torch.Tensor,
        lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> Optional[Callable[[], List[RequestOutput]]]:
        """:meth:`decode_offline`, queued; ``None`` when the family decodes synchronously.

        See :meth:`~oasr.engine.decode.base.DecodeStrategy.decode_offline_async`.
        """
        return self._strategy.decode_offline_async(log_probs, lengths, self._asking(requests))

    @staticmethod
    def _asking(requests: Optional[List[Request]]) -> Optional[List[Request]]:
        """``requests``, or ``None`` when no row asked for anything per-request."""
        if requests is not None and not any(
            wants_word_timings(req) or wants_speech_activity(req) for req in requests
        ):
            return None
        return requests

    # ------------------------------------------------------------------
    # Streaming session lifecycle
    # ------------------------------------------------------------------

    def create_session(self, request: Request) -> None:
        """Allocate the decode strategy's per-request state on admission."""
        self._strategy.create_session(request)

    def free_session(self, request: Request) -> None:
        """Release the decode strategy's per-request state on finalize/abort."""
        self._strategy.free_session(request)

    # ------------------------------------------------------------------
    # Streaming decode
    # ------------------------------------------------------------------

    def decode_streaming_batch(
        self, requests: List[Request], log_probs_map: Dict[str, torch.Tensor]
    ) -> List[RequestOutput]:
        """Advance N ready streams one chunk; return any partial outputs."""
        return self._strategy.decode_streaming_batch(requests, log_probs_map)

    def decode_streaming_chunk(self, request: Request, log_probs: torch.Tensor) -> RequestOutput:
        """Advance a single stream one chunk; return a partial output."""
        return self._strategy.decode_streaming_chunk(request, log_probs)

    def finalize_streaming(self, request: Request) -> RequestOutput:
        """Finalize streaming decoding and return the complete transcript."""
        return self._strategy.finalize(request)

    def finalize_streaming_batch(self, requests: List[Request]) -> List[RequestOutput]:
        """:meth:`finalize_streaming` for every stream ending this tick, in order."""
        return self._strategy.finalize_batch(requests)

    def finalize_streaming_each(
        self, requests: List[Request]
    ) -> List[Union[RequestOutput, Exception]]:
        """:meth:`finalize_streaming_batch`, a failure kept to its own stream.

        Per request, its final output or the exception finalizing it raised
        (:meth:`DecodeStrategy.finalize_each`).
        """
        return self._strategy.finalize_each(requests)

    # ------------------------------------------------------------------
    # Detokenization (kept on the facade for callers/tests)
    # ------------------------------------------------------------------

    def detokenize(self, token_ids: List[int]) -> str:
        """Convert a list of token IDs to text (see :class:`Detokenizer`)."""
        return self._detok.detokenize(token_ids)

    def fill_nbest_texts(self, request: Request, output: RequestOutput) -> None:
        """Detokenize the top-N hypotheses into ``output.nbest_texts``.

        Applies only when the request asked for ``DecodingOptions.n_best > 1``
        and the decode family produced multiple hypothesis rows (CTC / WFST
        beams); greedy families carry a single row and are left untouched.
        Called by the executors on **final** outputs — interim partials always
        carry the best hypothesis only.
        """
        opts = request.decoding
        n = int(opts.n_best) if opts is not None else 1
        if n <= 1 or not output.tokens:
            return
        if len(output.tokens) <= 1:
            # Greedy strategies cannot fill additional alternatives; log the
            # reduced result instead of fabricating empty hypotheses.
            logger.debug(
                "n_best=%d requested but this decode family produced a single "
                "hypothesis; returning one alternative",
                n,
            )
            return
        texts = [output.text]
        for row in output.tokens[1:n]:
            texts.append(self._detok.detokenize(row))
        output.nbest_texts = texts
        # Truncate before crossing the language boundary to avoid marshalling
        # beam rows the serving layer will discard.
        if len(output.tokens) > n:
            output.tokens = output.tokens[:n]
            if output.scores is not None and len(output.scores) > n:
                output.scores = output.scores[:n]
