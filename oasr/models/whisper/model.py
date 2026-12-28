# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Whisper encoder-decoder ASR model (HF-checkpoint-compatible, pure PyTorch).

Module/parameter names mirror the HF ``WhisperModel`` layout with the
``model.`` prefix stripped (``encoder.conv1``, ``encoder.layers.N.self_attn.
k_proj``, ``decoder.embed_tokens``, …) so ``load_weights`` is a 1:1 copy.

Offline-only (``streaming_kind == "none"``): every utterance is a padded 30 s
log-mel window (see :func:`oasr.features.whisper.batched_whisper_logmel`) and
the encoder geometry is fixed at ``max_source_positions`` output frames.  The
decoder exposes the *batched incremental* surface the ``aed`` strategy drives:
:meth:`WhisperDecoder.prefill` (SOT prompt + cross-attention KV, computed
once) and :meth:`WhisperDecoder.step` (one token per active request), with a
per-layer KV cache carried in an opaque state dict and indexed **per row**
(:class:`~oasr.cache.decoder_state.DecoderKv`).
"""

from __future__ import annotations

import logging
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import torch
from torch import nn

if TYPE_CHECKING:  # pragma: no cover - typing only
    from oasr.cache.decoder_kv import DecoderKVCacheManager

from oasr.cache import DecoderKv, build_cross_kv, build_kv
from oasr.cache.decoder_state import consume_cat_rows
from oasr.layers import (
    TORCH_EPS,
    Attention,
    ColumnParallelLinear,
    Conv1d,
    Embedding,
    Gelu,
    LayerNorm,
    LinearActivation,
    RowParallelLinear,
)
from oasr.quantization.layout import GemmChain, QuantLayout, SmoothGroup

from ..base import BaseAsrModel, BaseEncoder, LoadReport
from ..decoders.base import BaseDecoder, DecoderState
from .config import WhisperModelConfig

logger = logging.getLogger(__name__)


class _WhisperAttention(nn.Module):
    """HF-layout MHA (``k_proj`` bias-free) over the shared attention core.

    Projections keep HF's names so the checkpoint loads 1:1; the compute is
    :class:`oasr.layers.Attention`, shared with every other architecture.
    """

    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.h = n_head
        self.d_k = d_model // n_head
        self.q_proj = ColumnParallelLinear(d_model, d_model)
        self.k_proj = ColumnParallelLinear(d_model, d_model, bias=False)
        self.v_proj = ColumnParallelLinear(d_model, d_model)
        self.out_proj = RowParallelLinear(d_model, d_model)
        # Whisper attention is never masked (the 30 s window is real input and
        # generation is causal), so the shared core routes it to SDPA — see the
        # measurement table in ``oasr/layers/attention/core.py``.
        self.attn = Attention(n_head, self.d_k)

    def kv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project keys/values only (cross-attention prefill / cache append)."""
        return self.attn.split_heads(self.k_proj(x)), self.attn.split_heads(self.v_proj(x))

    def forward(
        self,
        query: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
        kv_extent: Optional[int] = None,
        **mask_kwargs: Any,
    ) -> torch.Tensor:
        """``query (B, T_q, D)`` × pre-projected ``k``/``v`` ``(B, h, T_k, d_k)``.

        ``kv_extent`` / ``mask_kwargs`` are the decoder self-attention's per-row
        window (see :class:`~oasr.cache.decoder_state.DecoderKv`); the
        encoder and the cross-attention pass neither.
        """
        q = self.attn.split_heads(self.q_proj(query))
        x = self.attn(q, k, v, is_causal=is_causal, kv_extent=kv_extent, **mask_kwargs)
        return self.out_proj(self.attn.merge_heads(x))


class _EncoderLayer(nn.Module):
    """``fc1``/``fc2`` stay flat rather than becoming a ``FeedForward``: HF puts
    them directly on the layer, and nesting them would add a level to every
    checkpoint key. GELU is the exact-erf form (HF's ``activation_function:
    gelu``), selected explicitly on the fused GEMM epilogue."""

    def __init__(self, cfg: WhisperModelConfig) -> None:
        super().__init__()
        self.self_attn = _WhisperAttention(cfg.d_model, cfg.encoder_attention_heads)
        self.self_attn_layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)
        self.fc1 = LinearActivation(cfg.d_model, cfg.encoder_ffn_dim, activation_type="gelu")
        self.fc2 = RowParallelLinear(cfg.encoder_ffn_dim, cfg.d_model)
        self.final_layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)

    def forward(self, h: torch.Tensor, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return this layer's FFN output and updated residual separately."""
        k, v = self.self_attn.kv(h)
        attn = self.self_attn(h, k, v)
        h, residual = self.final_layer_norm.forward_add_residual(attn, residual)
        return self.fc2(self.fc1(h)), residual


class WhisperEncoder(BaseEncoder):
    """Conv subsampling (×2) + sinusoidal positions + transformer stack."""

    supports_packing = False
    supports_paged_streaming = False

    def __init__(self, cfg: WhisperModelConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self.conv1 = Conv1d(cfg.num_mel_bins, cfg.d_model, kernel_size=3, padding=1)
        self.conv2 = Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=2, padding=1)
        self.gelu = Gelu()
        # HF materializes the sinusoidal table as a real (frozen) weight.
        self.embed_positions = Embedding(cfg.max_source_positions, cfg.d_model)
        self.layers = nn.ModuleList([_EncoderLayer(cfg) for _ in range(cfg.encoder_layers)])
        self.layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)

    def forward(self, xs: torch.Tensor, xs_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(B, 3000, n_mels)`` log-mel → ``(hidden (B, 1500, D), mask (B, 1, 1500))``.

        Whisper consumes the fixed 30 s window as real input — the mask is
        always full (padding is part of the recipe, not attention masking).
        """
        del xs_lens
        x = self.gelu(self.conv1(xs))
        x = self.gelu(self.conv2(x))
        T = x.size(1)
        if T > self._cfg.max_source_positions:
            raise ValueError(
                f"input produces {T} encoder frames > max_source_positions="
                f"{self._cfg.max_source_positions}; audio must be padded/trimmed "
                "to the 30 s Whisper window (feature_type='whisper_logmel')"
            )
        x = x + self.embed_positions.weight[:T].to(x.dtype)
        layers = [cast(_EncoderLayer, layer) for layer in self.layers]
        if layers:
            residual = x
            h = layers[0].self_attn_layer_norm(x)
            for i, layer in enumerate(layers):
                ff, residual = layer(h, residual)
                if i + 1 < len(layers):
                    h, residual = layers[i + 1].self_attn_layer_norm.forward_add_residual(
                        ff, residual
                    )
                else:
                    x = self.layer_norm.forward_add(ff, residual)
        else:
            x = self.layer_norm(x)
        masks = torch.ones(x.size(0), 1, T, dtype=torch.bool, device=x.device)
        return x, masks

    # -- BaseEncoder introspection -----------------------------------------
    @property
    def num_encoder_layers(self) -> int:
        return self._cfg.encoder_layers

    @property
    def output_size(self) -> int:
        return self._cfg.d_model

    @property
    def subsampling_rate(self) -> int:
        return 2


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: WhisperModelConfig) -> None:
        super().__init__()
        self.self_attn = _WhisperAttention(cfg.d_model, cfg.decoder_attention_heads)
        self.self_attn_layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)
        self.encoder_attn = _WhisperAttention(cfg.d_model, cfg.decoder_attention_heads)
        self.encoder_attn_layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)
        self.fc1 = LinearActivation(cfg.d_model, cfg.decoder_ffn_dim, activation_type="gelu")
        self.fc2 = RowParallelLinear(cfg.decoder_ffn_dim, cfg.d_model)
        self.final_layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)

    def forward(
        self,
        h: torch.Tensor,
        residual: torch.Tensor,
        kv: DecoderKv,
        layer_idx: int,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        self_kwargs: Dict[str, Any],
        trim: bool,
        collect: Optional["_CrossAttnCollector"] = None,
        cross_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one decoder layer from an already-normalized input.

        The FFN output remains separate from the residual so the parent can
        fuse their addition into the following layer's ``self_attn_layer_norm``.
        ``kv`` owns the self-attention cache: this layer hands it new K/V and
        gets back whatever the attention should read, at each row's own offset.

        ``cross_k`` / ``cross_v`` are either the group's dense cross-attention
        K/V or, with ``cross_kwargs`` (``kv_lens`` + ``block_table``), the pool
        views that paged cross-attention reads through its block table.
        """
        k_new, v_new = self.self_attn.kv(h)
        k, v, extent = kv.append(layer_idx, k_new, v_new, trim=trim)

        self_attn = self.self_attn(h, k, v, kv_extent=extent, **self_kwargs)
        h, residual = self.encoder_attn_layer_norm.forward_add_residual(self_attn, residual)
        if collect is not None:
            if cross_kwargs:
                raise RuntimeError("cross-attention collection needs the dense K/V, not pages")
            collect.capture(layer_idx, self.encoder_attn, h, cross_k)
        cross_attn = self.encoder_attn(h, cross_k, cross_v, **(cross_kwargs or {}))
        h, residual = self.final_layer_norm.forward_add_residual(cross_attn, residual)
        return self.fc2(self.fc1(h)), residual


class _CrossAttnCollector:
    """Materialises the cross-attention of a declared ``(layer, head)`` set.

    Slices the query to the requested heads **before** the score matmul and
    truncates the key axis to the real audio right after the softmax, so the
    only ``(heads, tokens, frames)`` tensors that ever exist are the ones the
    DTW will read.  Collecting whole layers instead would cost ~200 MB of
    transient on ``large`` with the all-heads fallback, for data that is then
    thrown away.
    """

    def __init__(self, heads: Sequence[Tuple[int, int]], max_frames: Optional[int] = None) -> None:
        self._order = [(int(layer), int(head)) for layer, head in heads]
        by_layer: Dict[int, List[int]] = {}
        for layer, head in self._order:
            by_layer.setdefault(layer, []).append(head)
        #: layer -> its requested heads, sorted and unique: the slots of ``probs``.
        self._by_layer = {layer: sorted(set(hs)) for layer, hs in by_layer.items()}
        self._max_frames = max_frames
        self._got: Dict[Tuple[int, int], torch.Tensor] = {}

    @staticmethod
    def _heads(x: torch.Tensor, heads: List[int]) -> torch.Tensor:
        """``x[:, heads]`` for a ``(B, H, ...)`` tensor, with no index tensor.

        ``torch.tensor(heads, device=...)`` per captured layer was a blocking
        copy from pageable memory: the host waited for every layer queued so far
        before it could queue the next one.  A run of consecutive heads is a
        slice; anything else stacks views.  Either way the result is contiguous,
        as ``index_select``'s is: the heads are a transposed view, and a strided
        operand takes another GEMM path that moves the scores' last bits.
        """
        if heads == list(range(heads[0], heads[-1] + 1)):
            return x[:, heads[0] : heads[-1] + 1].contiguous()
        return torch.stack([x[:, h] for h in heads], dim=1)

    def capture(
        self,
        layer_idx: int,
        attn: "_WhisperAttention",
        query: torch.Tensor,
        cross_k: torch.Tensor,
    ) -> None:
        wanted = self._by_layer.get(layer_idx)
        if not wanted:
            return
        q = self._heads(attn.attn.split_heads(attn.q_proj(query)), wanted)  # (B, n, T, d_k)
        k = self._heads(cross_k, wanted).to(q.dtype)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.attn.softmax_scale
        # Softmax over **all** keys — that is the distribution the model used —
        # then keep only the frames that are real audio rather than 30 s padding.
        probs = scores.softmax(dim=-1)
        if self._max_frames is not None:
            probs = probs[..., : max(1, int(self._max_frames))]
        for slot, head in enumerate(wanted):
            self._got[(layer_idx, head)] = probs[:, slot]

    def stacked(self) -> torch.Tensor:
        """``(B, len(heads), T_tok, F)`` in the order the heads were requested."""
        return torch.stack([self._got[pair] for pair in self._order], dim=1)


class WhisperDecoder(BaseDecoder):
    """Whisper text decoder with a batched incremental (prefill/step) surface.

    The KV state is a dict of a :class:`~oasr.cache.decoder_state.DecoderKv`
    (self-attention, one capacity buffer per layer, **per-row** write offsets and
    position ids) plus the cross-attention K/V, fixed and computed once at
    prefill.  Rows are dropped with :meth:`select` as requests finish
    (continuous batching), and two prefilled states are joined with
    :meth:`merge` so a trickle of arrivals still generates in one forward.

    Two storage modes, chosen by whether ``prefill`` is handed a pool:

    * **dense** — ``{"kv", "cross_k", "cross_v"}``: a capacity buffer per group
      and the cross K/V as per-group tensors;
    * **paged** — ``{"kv", "cross"}``: both halves are
      :class:`~oasr.cache.decoder_state.PagedDecoderKv` in one decoder pool, the
      cross half a fixed-extent region per row (:func:`build_cross_kv`).  Nothing
      a step reads then lives at a per-batch address, which is why this decoder
      can declare :attr:`supports_step_graphs`: a captured step reads the pool's
      pages through block tables copied into its static buffers each step.
    """

    decode_type = "aed"
    supports_paged_kv = True
    #: True for the paged state only — a dense one still carries per-group
    #: cross K/V, and the graph cache refuses such a state (``capturable``).
    supports_step_graphs = True
    #: The prompt is the fixed SOT sequence and the cross window is the fixed
    #: encoder width, so a paged prefill's prompt forward keys on the batch alone.
    supports_prefill_graphs = True
    #: fp8 KV: both halves — the self-attention cache and the cross-attention
    #: K/V, which on a large checkpoint is most of a row's footprint — dense or
    #: paged.  The alignment pass (:meth:`cross_attention`) keeps the served
    #: dtype: it is one forward that stores nothing.
    kv_cache_dtypes = ("fp8_e4m3",)

    def __init__(self, cfg: WhisperModelConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_positions = Embedding(cfg.max_target_positions, cfg.d_model)
        self.layers = nn.ModuleList([_DecoderLayer(cfg) for _ in range(cfg.decoder_layers)])
        self.layer_norm = LayerNorm(cfg.d_model, eps=TORCH_EPS)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> DecoderState:
        del batch_size, device, dtype
        return None  # state is created by prefill()

    # ------------------------------------------------------------------
    # Incremental decode surface (driven by the ``aed`` strategy)
    # ------------------------------------------------------------------

    def _forward_tokens(
        self,
        ids: torch.Tensor,
        state: Dict[str, Any],
        is_prefill: bool,
        collect: Optional["_CrossAttnCollector"] = None,
    ) -> torch.Tensor:
        """Shared prefill/step forward over ``ids (B, T)`` → ``(B, T, V)`` logits."""
        return self.project(self._forward_hidden(ids, state, is_prefill, collect))

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """The tied vocabulary projection: ``(..., D)`` hidden → ``(..., V)`` logits."""
        return hidden @ self.embed_tokens.weight.t()

    def _forward_hidden(
        self,
        ids: torch.Tensor,
        state: Dict[str, Any],
        is_prefill: bool,
        collect: Optional["_CrossAttnCollector"] = None,
    ) -> torch.Tensor:
        """Shared prefill/step forward over ``ids (B, T)`` → final-norm hidden ``(B, T, D)``.

        Each row starts at **its own** position — ``DecoderKv`` derives both the
        position ids and the KV write offsets from the same per-row length — which
        is what lets two decode groups be merged into one forward.

        ``collect`` (word timestamps only) additionally materialises the
        cross-attention probabilities of a declared set of heads.  It is checked
        once per layer and is ``None`` for every decode step, so the generation
        path is unchanged; the alignment pass is a separate teacher-forced
        forward run after a row finishes.
        """
        T = ids.size(1)
        kv: DecoderKv = state["kv"]
        pos = kv.position_ids(T)  # (B, T)
        x = self.embed_tokens(ids) + self.embed_positions(pos).to(self.embed_tokens.weight.dtype)
        # A prefill reads the cache trimmed to the prompt and masks with the
        # causal triangle alone; a step reads the capacity buffer whole and masks
        # with each row's own length (see ``DecoderKv.append``).
        trim = is_prefill
        self_kwargs: Dict[str, Any] = dict(kv.mask_kwargs(T, trimmed=trim))
        self_kwargs["is_causal"] = is_prefill and T > 1
        # Paged cross-attention: every row's key extent and its pages, built once
        # for all layers (the pages are the same block ids in each layer's pool).
        cross = state.get("cross")
        cross_kwargs = cross.mask_kwargs(0) if cross is not None else None

        layers = [cast(_DecoderLayer, layer) for layer in self.layers]
        if not layers:
            kv.commit(T)
            return self.layer_norm(x)

        residual = x
        h = layers[0].self_attn_layer_norm(x)
        for i, layer in enumerate(layers):
            if cross is not None:
                cross_k, cross_v = cross.manager.kv_view(i)
            else:
                cross_k, cross_v = state["cross_k"][i], state["cross_v"][i]
            ff, residual = layer(
                h,
                residual,
                kv,
                i,
                cross_k,
                cross_v,
                self_kwargs,
                trim,
                collect=collect,
                cross_kwargs=cross_kwargs,
            )
            if i + 1 < len(layers):
                h, residual = layers[i + 1].self_attn_layer_norm.forward_add_residual(ff, residual)
            else:
                x = self.layer_norm.forward_add(ff, residual)
        kv.commit(T)
        return x

    @torch.no_grad()
    def cross_attention(
        self,
        enc_out: torch.Tensor,
        token_ids: torch.Tensor,
        heads: Sequence[Tuple[int, int]],
        max_frames: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced pass returning the alignment heads' attention + logits.

        ``(B, len(heads), T_tok, F)`` cross-attention probabilities in the order
        ``heads`` was given, plus the ``(B, T_tok, V)`` logits of the same pass —
        which is where the per-token posteriors for ``confidence`` come from, at
        no extra cost.

        A **second forward** rather than a hook on generation: the decode step is
        the engine's hottest AR path and a request that wants timings is the
        exception, so the cost lands on that request instead of on every step of
        every request.  One prompt-length forward next to the N steps that
        produced the transcript is a small fraction of the work already done.
        """
        n = len(self.layers)
        state: Dict[str, Any] = {
            "kv": DecoderKv.empty(n, token_ids.size(0), token_ids.device),
            "cross_k": [None] * n,
            "cross_v": [None] * n,
        }
        for i, layer in enumerate(self.layers):
            attn = cast(_WhisperAttention, layer.encoder_attn)
            state["cross_k"][i], state["cross_v"][i] = attn.kv(enc_out)
        collector = _CrossAttnCollector(heads, max_frames)
        logits = self._forward_tokens(token_ids, state, is_prefill=True, collect=collector)
        return collector.stacked(), logits

    def prefill(
        self,
        enc_out: torch.Tensor,
        prompt_ids: torch.Tensor,
        capacity: Union[int, Sequence[int], None] = None,
        kv_manager: Optional["DecoderKVCacheManager"] = None,
        all_positions: bool = False,
        kv_cache_dtype: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Start generation: cross-KV once + prompt forward.

        ``enc_out (B, T_enc, D)``, ``prompt_ids (B, P)`` (identical P across
        the batch — the SOT sequence) → ``(logits (B, V) at the last prompt
        position, state)``.

        ``all_positions`` returns ``(B, P, V)`` instead, which the forward has
        already computed: ``<|nospeech|>`` is read at the start-of-transcript
        position, not the last one.

        ``capacity`` (optional): total self-attention KV length this generation
        may reach (prompt + generation cap), for the batch or one per row.  When
        given, the per-layer K/V buffers are preallocated once, as wide as the
        widest row, and each :meth:`step` writes its own row's slot in place —
        which is also what makes the state **mergeable**, since a ``cat``-grown
        cache has no room to hold rows at different offsets.

        ``kv_manager`` (optional, requires ``capacity``): page the decoder KV
        out of a shared pool instead — the self-attention one slot per row that
        grows a page at a time and reserves that row's own capacity, and the
        cross-attention a second, fixed-extent
        slot per row holding the whole encoder window (:func:`build_cross_kv`),
        written here once per layer and only read after.  The prompt's own
        forward already reads the cross K/V back through the pages, so prefill
        and steps take one attention path.

        ``kv_cache_dtype`` (``"fp8_e4m3"``): store both caches as fp8 with
        per-(token, head) scales.  Paged, the pool must have been built fp8 (it
        decides); dense, the self-attention buffer and the cross K/V are
        quantized here.  The prompt attends its own fresh self-attention K/V in
        the served dtype and the cross K/V through the fp8 read, like every step.
        """
        state = self.prefill_state(
            enc_out,
            prompt_ids,
            capacity=capacity,
            kv_manager=kv_manager,
            kv_cache_dtype=kv_cache_dtype,
        )
        logits = self.project(self.prefill_hidden(prompt_ids, state))
        return (logits if all_positions else logits[:, -1]), state

    def prefill_state(
        self,
        enc_out: torch.Tensor,
        prompt_ids: torch.Tensor,
        capacity: Union[int, Sequence[int], None] = None,
        kv_manager: Optional["DecoderKVCacheManager"] = None,
        kv_cache_dtype: Optional[str] = None,
    ) -> Dict[str, Any]:
        """:meth:`prefill` up to the prompt forward: the KV state, cross K/V written.

        The self-attention KV is allocated (its prompt's pages mapped, nothing
        written yet) and the cross-attention K/V projected and stored, so
        :meth:`prefill_hidden` only has to run the prompt.  Split out because the
        engine captures that second half as a CUDA graph when the state is
        paged: everything it reads is then a pool page or a static buffer.
        """
        n = len(self.layers)
        layers = [cast(_DecoderLayer, layer) for layer in self.layers]
        B, P = prompt_ids.shape
        kv = build_kv(
            n,
            B,
            prompt_ids.device,
            prefill_len=P,
            cap=capacity,
            manager=kv_manager,
            kv_cache=kv_cache_dtype,
        )
        state: Dict[str, Any] = {"kv": kv}
        # Cross K/V project the *raw* encoder output (the decoder layer's
        # encoder_attn_layer_norm applies to the query side only).
        if kv_manager is not None:
            t_enc = int(enc_out.size(1))
            try:
                cross = build_cross_kv(kv_manager, B, prompt_ids.device, length=t_enc)
            except Exception:
                kv.free()  # an exhausted pool refuses the batch whole, leaking nothing
                raise
            for i, layer in enumerate(layers):
                k, v = layer.encoder_attn.kv(enc_out)
                cross.append(i, k, v)
                del k, v  # the pool holds them now; free each layer's pair at once
            cross.commit(t_enc)
            state["cross"] = cross
        else:
            state["cross_k"] = [None] * n
            state["cross_v"] = [None] * n
            quantized = kv_cache_dtype not in (None, "auto")
            for i, layer in enumerate(layers):
                k, v = layer.encoder_attn.kv(enc_out)
                if quantized:
                    from oasr.functionals.kv_quant import quantize_kv

                    k, v = quantize_kv(k), quantize_kv(v)
                state["cross_k"][i], state["cross_v"][i] = k, v
        return state

    def prefill_hidden(self, prompt_ids: torch.Tensor, state: Dict[str, Any]) -> torch.Tensor:
        """The prompt forward of a prefill → final-norm hidden ``(B, P, D)``.

        Writes the prompt's self-attention K/V and commits it.  Logits are
        :meth:`project` of this, over every position, as :meth:`prefill` does.
        """
        return self._forward_hidden(prompt_ids, state, is_prefill=True)

    @torch.no_grad()
    def peek_logits(self, prefix_ids: torch.Tensor, state: Dict[str, Any]) -> torch.Tensor:
        """Logits after a prompt *prefix*, read against a prefill state it leaves untouched.

        ``prefix_ids (B, P')`` → ``(B, V)`` at the prefix's last position.  The
        cross-attention K/V are ``state``'s own -- already projected by
        :meth:`prefill_state`, which is nearly all of a prompt forward's cost --
        and the self-attention cache is a throwaway, so ``state`` is exactly as
        it was and :meth:`prefill_hidden` can still run the full prompt.

        What language detection needs: the distribution after
        ``<|startoftranscript|>`` decides the token the rest of the prompt is
        built around, so it has to be known before the prompt is run.
        """
        scratch: Dict[str, Any] = {
            "kv": DecoderKv.empty(len(self.layers), prefix_ids.size(0), prefix_ids.device),
        }
        for key in ("cross", "cross_k", "cross_v"):
            if key in state:
                scratch[key] = state[key]
        return self._forward_tokens(prefix_ids, scratch, is_prefill=True)[:, -1]

    def step(
        self, tokens: torch.Tensor, state: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """One generation step: ``tokens (B,)`` → ``(logits (B, V), state)``."""
        logits = self._forward_tokens(tokens.unsqueeze(1), state, is_prefill=False)
        return logits[:, -1], state

    @staticmethod
    def select(state: Dict[str, Any], keep: torch.Tensor) -> Dict[str, Any]:
        """Drop finished rows: index-select every cached tensor along batch.

        Paged, both halves free the pages of every row not in ``keep``.
        """
        out: Dict[str, Any] = {"kv": state["kv"].select(keep)}
        if "cross" in state:
            out["cross"] = state["cross"].select(keep)
            return out
        for key in ("cross_k", "cross_v"):
            out[key] = [t.index_select(0, keep) for t in state[key]]
        return out

    @staticmethod
    def can_merge(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        """Whether two prefilled states can generate in one forward.

        Beyond the self-attention cache's own conditions, the two must store
        their cross-attention the same way.  Dense, the cross K/V is read
        **unmasked** over the whole encoder window (Whisper's 30 s window is real
        input, not padding), so two groups can only share a forward when their
        windows are the same width — padding the shorter one would change what
        its rows attend to.  Paged, each row's window travels as its own
        ``kv_lens`` entry, so no such condition exists.
        """
        if not a["kv"].can_merge(b["kv"]):
            return False
        if ("cross" in a) != ("cross" in b):
            return False
        if "cross" in a:
            return bool(a["cross"].can_merge(b["cross"]))
        return all(x.shape[1:] == y.shape[1:] for x, y in zip(a["cross_k"], b["cross_k"]))

    @staticmethod
    def merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        """Concatenate ``b``'s rows after ``a``'s into one generating state.

        **Consumes both states** — see :meth:`DecoderKv.merge`.  Dense, the
        cross-attention cache is the larger half (a Whisper row's is the whole
        30 s window, fixed for the run), so releasing it layer by layer is what
        keeps the merge's transient below one extra copy of the result.  Paged,
        both halves merge by concatenating block tables and no K/V moves.
        """
        out: Dict[str, Any] = {"kv": a["kv"].merge(b["kv"])}
        if "cross" in a:
            out["cross"] = a["cross"].merge(b["cross"])
            return out
        for key in ("cross_k", "cross_v"):
            out[key] = consume_cat_rows(a[key], b[key])
        return out


class WhisperModel(BaseAsrModel):
    """Whisper for OASR: offline AED decoding via the incremental protocol."""

    @property
    def default_decode_type(self) -> str:
        return "aed"

    @property
    def capabilities(self) -> frozenset:
        """Declared, not derived: the conformance test in
        ``tests/models/test_contract.py`` checks every registered architecture's
        advertised capabilities against ``oasr.models.interfaces.CAPABILITIES``,
        and can only do that without building the model when it is a constant."""
        return frozenset({"aed"})

    def __init__(self, config: WhisperModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = WhisperEncoder(config)
        self.decoder = WhisperDecoder(config)

    @classmethod
    def from_config(cls, config: WhisperModelConfig, **aux: Any) -> "WhisperModel":
        del aux
        return cls(config)

    @property
    def decoder_cache_spec(self):
        """Per-layer KV geometry of the **decoder**, for admission budgeting (C3).

        Distinct from ``cache_spec``, which describes the *encoder* paged-KV
        layout the streaming backend sizes.  Whisper is offline-only, so it has
        no encoder cache spec at all — but its AR decoder still allocates KV per
        generated token, and that is what bounds how many rows can be in flight.

        ``cross_attention_len`` declares the other half of a row's footprint:
        the cross-attention K/V over the whole encoder window, fixed at
        ``max_source_positions`` and with the self-attention's geometry (same
        heads, same head dim).  It does not grow per token, but it is per row —
        and on a large checkpoint it is most of the row (245 MB of ~320 MB at
        large-v3) — so a budget that left it out would admit rows the device
        cannot hold.
        """
        from oasr.models.base import CacheSpec

        cfg = self.config
        return CacheSpec(
            num_layers=int(cfg.decoder_layers),
            n_kv_head=int(cfg.decoder_attention_heads),
            head_dim=int(cfg.d_model) // int(cfg.decoder_attention_heads),
            hidden_dim=int(cfg.d_model),
            cross_attention_len=int(cfg.max_source_positions),
        )

    def load_weights(
        self, state_dict: Mapping[str, torch.Tensor], *, strict: bool = False
    ) -> LoadReport:
        """Map an HF Whisper state-dict (``model.encoder.*`` / ``model.decoder.*``).

        ``proj_out.weight`` is tied to ``decoder.embed_tokens.weight`` and is a
        declared drop when the checkpoint materializes it.
        """
        sd = {}
        dropped = []
        for k, v in state_dict.items():
            key = k[len("model.") :] if k.startswith("model.") else k
            if key.startswith(("encoder.", "decoder.")):
                sd[key] = v
            else:
                dropped.append(k)
        missing, unexpected = self.load_state_dict(sd, strict=strict)
        if unexpected:
            logger.warning("Unexpected keys in Whisper checkpoint: %s", unexpected[:8])
        if missing:
            logger.warning("Whisper model keys not filled: %s", missing[:8])
        return LoadReport.build(sd, missing, unexpected, dropped)

    # -- quantization ----------------------------------------------------------
    def quantization_layout(self) -> QuantLayout:
        """Encoder and decoder: which norm feeds which GEMM, and where V goes.

        Per layer, read off :class:`_EncoderLayer` / :class:`_DecoderLayer` and the
        loops in :meth:`WhisperEncoder.forward` / :meth:`WhisperDecoder._forward_tokens`:

        * ``self_attn_layer_norm``'s output feeds ``q_proj`` (the query) and
          ``k_proj`` / ``v_proj`` (``_WhisperAttention.kv``) and nothing else --
          the residual travels separately -- so one ``norm_affine`` group with
          three consumers, fusable;
        * V reaches ``out_proj`` only through attention (``v_to_o``, ``v_proj``
          the whole producer); in the decoder the self-attention cache then holds
          V in the smoothed domain, read back only by the same attention, and the
          cross-attention K/V are projections of the encoder output, cached once;
        * ``encoder_attn_layer_norm`` feeds only ``encoder_attn.q_proj`` (the
          word-timing collector projects the same query again);
        * ``final_layer_norm`` feeds only ``fc1``; exact-erf GELU sits between
          ``fc1`` and ``fc2``, so ``fc2`` is smoothed at run time, and nothing but
          ``fc2`` reads ``fc1``'s activated output (a chain);
        * the encoder's final ``layer_norm`` output is read by every decoder
          layer's ``encoder_attn.k_proj`` / ``v_proj`` (prefill, the alignment
          pass) and by nothing else -- no CTC head, no other consumer -- so it is
          one ``norm_affine`` group spanning the encoder/decoder boundary.  Not
          fusable: the encoder output is handed to the engine as a tensor.

        Nothing is kept full precision by declaration: the conv front-end is not
        a quantizable GEMM and the output head is a raw matmul against the tied
        embedding.  No full-precision ``Linear`` sits ahead of a quantized one,
        so nothing needs a batch-invariance pin (the conv front-end cannot take
        one).
        """
        groups: List[SmoothGroup] = []
        chains: List[GemmChain] = []

        def attention(p: str, norm: str, attn: str, qkv: Tuple[str, ...], heads: int) -> None:
            module = cast(_WhisperAttention, self.get_submodule(f"{p}.{attn}"))
            groups.append(
                SmoothGroup(
                    f"{p}.{norm}",
                    tuple(f"{p}.{attn}.{name}" for name in qkv),
                    "norm_affine",
                    fuse_output_quant=True,
                )
            )
            groups.append(
                SmoothGroup(
                    f"{p}.{attn}.v_proj",
                    (f"{p}.{attn}.out_proj",),
                    "v_to_o",
                    v_rows=(0, module.v_proj.out_features),
                    heads=(heads, heads, module.d_k),
                )
            )

        def ffn(p: str) -> None:
            groups.append(SmoothGroup(f"{p}.final_layer_norm", (f"{p}.fc1",), "norm_affine", True))
            groups.append(SmoothGroup(None, (f"{p}.fc2",), "runtime"))
            chains.append(GemmChain(f"{p}.fc1", f"{p}.fc2"))

        cfg = self.config
        for i in range(cfg.encoder_layers):
            p = f"encoder.layers.{i}"
            attention(
                p,
                "self_attn_layer_norm",
                "self_attn",
                ("q_proj", "k_proj", "v_proj"),
                cfg.encoder_attention_heads,
            )
            ffn(p)
        cross: List[str] = []
        for i in range(cfg.decoder_layers):
            p = f"decoder.layers.{i}"
            heads = cfg.decoder_attention_heads
            attention(p, "self_attn_layer_norm", "self_attn", ("q_proj", "k_proj", "v_proj"), heads)
            attention(p, "encoder_attn_layer_norm", "encoder_attn", ("q_proj",), heads)
            ffn(p)
            cross += [f"{p}.encoder_attn.k_proj", f"{p}.encoder_attn.v_proj"]
        if cross:
            groups.append(SmoothGroup("encoder.layer_norm", tuple(cross), "norm_affine"))
        return QuantLayout(groups=tuple(groups), chains=tuple(chains))

    def calibration_forward(
        self, features: torch.Tensor, lengths: torch.Tensor, *, tokenizer: Any = None
    ) -> None:
        """Encoder, then a greedy decode of up to :data:`_CALIBRATION_TOKENS` tokens.

        The decoder is calibrated on its own greedy output from the checkpoint's
        start-of-transcript prompt -- what serving feeds it -- through the same
        ``prefill`` / ``step`` surface the ``aed`` strategy drives.
        """
        del tokenizer
        enc_out, _ = self.encode_offline(features, lengths)
        cfg = self.config
        prompt = torch.tensor([cfg.sot_sequence()], dtype=torch.long, device=enc_out.device)
        prompt = prompt.expand(enc_out.size(0), -1).contiguous()
        budget = min(_CALIBRATION_TOKENS, int(cfg.max_target_positions) - prompt.size(1) - 1)
        decoder = cast(WhisperDecoder, self.decoder)
        logits, state = decoder.prefill(enc_out, prompt)
        for _ in range(max(budget, 0)):
            token = logits.argmax(dim=-1)
            if bool((token == int(cfg.eos_token_id)).all()):
                break
            logits, state = decoder.step(token, state)


#: Greedy tokens a calibration utterance decodes (a LibriSpeech utterance is
#: shorter; the cap only bounds a runaway repetition).
_CALIBRATION_TOKENS = 96
