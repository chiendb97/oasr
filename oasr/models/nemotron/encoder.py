# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Nemotron FastConformer encoder.

A Conformer encoder in the macaron arrangement (FF/2 → attention → conv → FF/2 →
norm) over 8x causally-subsampled features, with two things that are *not* the
WeNet Conformer this repo already has and are the reason this is its own module
rather than a config of that one:

**Transformer-XL relative position, with the shift.**  ``pos_emb`` spans the
``2L - 1`` relative distances ``L-1 … -(L-1)`` and the ``(b) + (d)`` term is
recovered by the classic pad-view-slice shift (:func:`rel_shift`).  WeNet's
rel-pos encoding is indexed per *key position* and needs no shift, which is why
``oasr.layers.RelPositionMultiHeadedAttention`` has none — feeding it this
checkpoint's positional table would silently move the diagonal.

**A ``chunked_limited`` attention mask that applies offline too.**  The model is
trained for streaming: a query sees its own chunk of ``num_lookahead_tokens + 1``
frames plus ``(sliding_window - 1) // chunk`` earlier chunks, and *nothing else*,
whether or not the caller is streaming.  Dropping the mask offline would be
"full attention on a model trained without it" — different arithmetic, not a
better-conditioned version of the same one.

**The window bounds what attention computes, offline too.**  Upstream scores
every query against ``2T - 1`` relative distances and masks almost all of them;
at 400 s that was 2 GiB of transient per layer and the reason long audio ran out
of memory.  Neither path here does:

* where the attention kernel takes a per-row window, it skips the tiles outside
  this one, and a query is scored against the ~70 distances inside it
  (:class:`WindowPlan`).  No mask, no ``(T, T)`` bias and no copy of K or V;
* elsewhere (CPU, fp32, SDPA, the CuTeDSL lane) attention runs in blocks of
  queries, each over its own frames plus the trained history before them, under
  a materialized mask (:class:`BlockPlan`, :class:`AttentionBlocks`):
  ``T * (block + left)`` scores.  Each block is one streaming step with
  ``cache_t1 = left``, run for every block at once.

Layout: ``(B, T, C)`` throughout, including inside the convolution module.
Upstream transposes to ``(B, C, T)`` four times per layer for ``nn.Conv1d``;
OASR's depthwise and pointwise conv1d kernels are channel-last, so those
transposes are simply absent here.
"""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import torch
import torch.nn.functional as F
from torch import nn

from oasr.cache.state import StreamStateSpec
from oasr.functionals.attention import fmha_varlen
from oasr.layers import (
    Attention,
    AttentionWindow,
    ColumnParallelLinear,
    DepthwiseConv1d,
    FeedForward,
    Glu,
    LayerNorm,
    PointwiseConv1d,
    RowParallelLinear,
)
from oasr.layers.attention.attention import _BIAS_ROW_ALIGN, _identity
from oasr.layers.matmul import bmm
from oasr.layers.norm import LayerNormActivation

from ..base import BaseEncoder
from ..conformer.packing import (
    PackedCapacity,
    PackedExtent,
    PackedLayout,
    layout_from_extent,
    packed_capacity,
    packed_extent,
)
from .config import NemotronEncoderConfig
from .subsampling import NemotronSubsampling

if TYPE_CHECKING:
    from oasr.cache.paged_kv import PagedKVCache
    from oasr.cache.state import SlotTensor

__all__ = [
    "MASK_FLOOR",
    "OFFLINE_BLOCK_FRAMES",
    "AttentionBlocks",
    "BlockPlan",
    "NemotronEncoder",
    "NemotronEncoderLayer",
    "PackedPlan",
    "WindowPlan",
    "blocked_window_mask",
    "chunked_limited_mask",
    "offline_attention_blocks",
    "rel_shift",
    "relative_position_embedding",
]

#: Additive bias given to a masked attention key.  A **finite** floor, where
#: upstream writes ``float("-inf")``.
#:
#: Masking is exact either way: this bias is added after the softmax scale, the
#: real logits stay far above this floor, and the masked exponent underflows to
#: zero -- so for any row with at least one unmasked key the two forms are
#: bit-identical.  The floor was introduced to dodge a fused-attention accuracy
#: defect that ``-inf`` triggered next to this architecture's large
#: Transformer-XL bias; that defect is fixed (``oasr/kernels/cute/softmax.py``,
#: pinned by ``tests/kernels/test_fmha.py::TestInfiniteMaskFloorWithALargeBias``), so the
#: floor is now a choice rather than a workaround.  It stays because the WER this
#: architecture is gated on was measured with it, and because it keeps a fully
#: masked query row a finite average instead of leaving the row's value to the
#: backend.
MASK_FLOOR = -1.0e4

#: Query frames per block of the offline attention, before rounding up to whole
#: trained chunks.  A block of ``Q`` queries is scored against ``Q + left`` keys,
#: about twice the ~60 its queries can see on the released window.  From 60 s up,
#: 64 measured 0.3-2% faster than 128 and 4-8% faster than 256 (RTX 5090, fp16).
OFFLINE_BLOCK_FRAMES = 64


#: Output slots between two utterances of a packed row, ahead of the first and
#: after the last.  At its last stage an utterance's zeroed rows -- one past its
#: end, and the two before the next -- take one slot more than its outputs do.
PACKED_GAP = 1


def _round_up(n: int) -> int:
    """``n`` rounded up to elements that fill whole 16-byte vectors."""
    return -(-n // _BIAS_ROW_ALIGN) * _BIAS_ROW_ALIGN


class AttentionBlocks(NamedTuple):
    """How the offline attention splits an utterance into independent query blocks.

    Block ``n`` holds queries ``[n * size, (n + 1) * size)`` and keys
    ``[n * size - left, (n + 1) * size)``: its own frames plus ``left`` frames of
    trained history.  That is one streaming step with ``cache_t1 = left`` (the
    same key window and the same relative distances), so the offline pass is
    every step of a stream computed at once.
    """

    size: int
    left: int
    num: int

    @property
    def keys(self) -> int:
        return self.left + self.size


class BlockPlan(NamedTuple):
    """What the layers' attention shares where no kernel takes the trained window.

    ``pos_emb`` is the relative table for ``blocks.keys`` keys and ``attn_mask``
    the window and key padding as one bool grid.  ``silent (B, T, 1)`` marks the
    query rows it leaves without a key; a streaming step has none.
    """

    blocks: AttentionBlocks
    pos_emb: torch.Tensor
    attn_mask: torch.Tensor
    silent: Optional[torch.Tensor] = None


class WindowPlan(NamedTuple):
    """What the layers' attention shares where the kernel takes the trained window.

    A row's keys are ``[kv_starts, kv_lens)``: short of its padding, and past what a
    young stream's prefilled cache holds in place of history.  Nothing needs
    zeroing: a query left without a key comes back zero from the kernel, and no
    valid frame reads a padded one (its key is past ``kv_lens``, and the
    convolution is causal).
    """

    window: AttentionWindow
    kv_lens: torch.Tensor
    kv_starts: Optional[torch.Tensor] = None


class PackedPlan(NamedTuple):
    """What the layers share over a sequence-packed row: the window, and whose row is whose."""

    window: AttentionWindow
    layout: PackedLayout


AttentionPlan = Union[WindowPlan, BlockPlan, PackedPlan]


class _PositionRows(NamedTuple):
    """The half of a layer's position scores its weights fix, for one window.

    Column ``p`` stands for the relative distance ``reach - p``.
    """

    reach: int
    rel_k: torch.Tensor  # (H, P, D): the projected table, scaled
    key_bias: torch.Tensor  # (H, 1, 1, P): ``(v - u) . rel_k``
    query_bias: torch.Tensor  # (H * D,): ``u``, and the query projection's own bias


def offline_attention_blocks(
    length: int,
    left_context: int,
    right_context: int,
    block_frames: int = OFFLINE_BLOCK_FRAMES,
) -> AttentionBlocks:
    """The blocks for an utterance of ``length`` encoder frames.

    A block is a whole number of trained chunks, so every chunk one of its
    queries may see lies inside the block's key window, and ``left`` is the
    trained history in whole chunks: the furthest back a query's oldest
    visible chunk can start, measured from its block's first frame.

    A window with unlimited history, or an utterance that blocks would not cut
    to at most half the dense scores (``length <= 2 * keys``), is one block
    holding everything, which is exactly the dense attention.  Below that
    point, copying K and V into overlapping blocks costs more than the scores
    it saves: two 64-frame blocks were 6% slower than dense at 126 frames,
    break-even came near 300 and 1500 frames took 0.62x (graph replay, fp16).
    """
    chunk = right_context + 1
    size = chunk * -(-block_frames // chunk)
    left = (left_context // chunk) * chunk
    if left_context < 0 or length <= 2 * (left + size):
        return AttentionBlocks(length, 0, 1)
    return AttentionBlocks(size, left, -(-length // size))


def rel_shift(scores: torch.Tensor) -> torch.Tensor:
    """Transformer-XL relative shift on ``(B, H, T_q, P)`` scores.

    Appendix B of https://arxiv.org/abs/1901.02860: prepend a column, reinterpret
    the ``(T_q, P + 1)`` block as ``(P + 1, T_q)``, drop its first row, and
    reinterpret back.  Row ``i``, column ``j`` ends up holding source column
    ``(L - 1) + j - i``, and since source column ``p`` carries relative distance
    ``(L - 1) - p``, key ``j`` is scored against the embedding of distance
    ``i - j`` — Transformer-XL's ``R_{i-j}``, positive into the past.  Pinned as
    an identity in ``tests/models/arch/test_nemotron.py``.
    """
    b, h, t_q, p = scores.shape
    padded = F.pad(scores, (1, 0))
    shifted: torch.Tensor = padded.view(b, h, -1, t_q)[:, :, 1:].view(b, h, t_q, p)
    return shifted


def _shared_table_bd(
    q: torch.Tensor, bias_v: torch.Tensor, rel_k: torch.Tensor, key_len: int
) -> torch.Tensor:
    """``rel_shift((q + bias_v) @ rel_k^T)[..., :key_len]`` for one table shared by the batch.

    ``q (B, H, T_q, D)``, ``rel_k (P, H, D)``.  The same values, from less traffic:

    * ``q @ rel_k^T`` with a batch-one table makes torch expand the table over
      ``B`` and materialise the copy before its batched GEMM -- ``(B, H, D, P)``,
      the largest tensor of the layer after the bias itself (190-210 us per layer
      at 64 x 4 s on H100).  A per-head GEMM over all ``B * T_q`` query rows reads
      the table as it is; the sum is the dot product it always was.
    * :func:`rel_shift` pads a column and reinterprets, which copies the whole
      ``(B, H, T_q, P)`` score block.  Inside the ``[..., :key_len]`` window it
      reads element ``T_q - 1 - i + j`` of row ``i`` -- an affine index, so the
      shift is a strided *view* of the GEMM's output, and the scaling that
      follows reads it in place.
    """
    b, h, t_q, d = q.shape
    n_pos = rel_k.size(0)
    qv = torch.empty((h, b, t_q, d), dtype=q.dtype, device=q.device)
    torch.add(q, bias_v.unsqueeze(1), out=qv.permute(1, 0, 2, 3))
    # ``bmm`` takes B as ``[..., N, K]``: the table as ``(H, P, D)``, a view.
    bd = bmm(qv.view(h, b * t_q, d), rel_k.permute(1, 0, 2))  # (H, B * T_q, P)
    # shifted[b, h, i, j] = bd[h, b * T_q + i, T_q - 1 - i + j]
    return bd.as_strided(
        (b, h, t_q, key_len),
        (t_q * n_pos, b * t_q * n_pos, n_pos - 1, 1),
        bd.storage_offset() + t_q - 1,
    )


def relative_position_embedding(
    length: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sinusoidal table over the ``2 * length - 1`` relative distances.

    Returns ``(1, 2 * length - 1, dim)`` with **sin and cos interleaved** (upstream
    ``torch.stack([sin, cos], -1).reshape(...)``), positions running from
    ``length - 1`` down to ``-(length - 1)``.  Built in fp32 and cast at the end:
    at ``length`` in the thousands the phase argument is large enough that fp16
    accumulation visibly rounds it.
    """
    positions = torch.arange(length - 1, -length, -1, device=device, dtype=torch.float32)
    return _sinusoid(positions, dim, inv_freq).unsqueeze(0).to(dtype)


def _sinusoid(
    positions: torch.Tensor, dim: int, inv_freq: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``(len(positions), dim)`` fp32 table, sin and cos interleaved."""
    if inv_freq is None:
        exponent = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim
        inv_freq = 1.0 / (10000.0**exponent)
    phase = torch.outer(positions, inv_freq.float())
    return torch.stack([phase.sin(), phase.cos()], dim=-1).reshape(phase.size(0), dim)


def chunked_limited_mask(
    query_len: int,
    key_len: int,
    left_context: int,
    right_context: int,
    device: torch.device,
) -> torch.Tensor:
    """``(1, 1, T_q, T_k)`` bool mask for NeMo's ``chunked_limited`` attention.

    Frames are grouped into chunks of ``right_context + 1``; a query may attend to
    its own chunk (hence up to ``right_context`` frames of *lookahead*) and to the
    ``left_context // chunk`` chunks before it.  ``left_context < 0`` means
    unlimited history.

    The chunk boundaries are absolute frame indices, not relative offsets, so the
    mask is not a band: two adjacent queries can see different amounts of history
    depending on where they sit inside their chunk.  That is the trained
    behaviour — it is what makes one forward pass equal to the concatenation of
    the streaming chunks.
    """
    chunk = right_context + 1
    left_chunks = left_context // chunk if left_context >= 0 else key_len
    q_chunk = torch.arange(query_len, device=device).div(chunk, rounding_mode="trunc")
    k_chunk = torch.arange(key_len, device=device).div(chunk, rounding_mode="trunc")
    diff = q_chunk.unsqueeze(1) - k_chunk.unsqueeze(0)
    return ((diff >= 0) & (diff <= left_chunks)).view(1, 1, query_len, key_len)


def _chunk_window(
    q_abs: torch.Tensor,
    k_abs: torch.Tensor,
    left_context: int,
    right_context: int,
    num_keys: int,
) -> torch.Tensor:
    """:func:`chunked_limited_mask` on broadcastable **absolute** frame positions.

    ``num_keys`` bounds the chunk difference when history is unlimited.
    """
    chunk = right_context + 1
    left_chunks = left_context // chunk if left_context >= 0 else num_keys
    diff = q_abs.div(chunk, rounding_mode="trunc") - k_abs.div(chunk, rounding_mode="trunc")
    # ``k_abs >= 0`` has to be in the conjunction, not merely implied by it:
    # ``trunc`` rounds a negative ``k_abs`` *toward zero*, so a column at absolute
    # -1 would land in chunk 0 and satisfy the window test.
    return (k_abs >= 0) & (diff >= 0) & (diff <= left_chunks)


def blocked_window_mask(
    lengths: torch.Tensor,
    blocks: AttentionBlocks,
    left_context: int,
    right_context: int,
) -> torch.Tensor:
    """``(B * num, 1, size, keys)`` bool mask, True where block ``n``'s query attends.

    :func:`chunked_limited_mask` and key padding, in each block's own
    coordinates: query ``i`` of block ``n`` is frame ``n * size + i`` and key
    ``j`` is frame ``n * size - left + j``.  The first block's ``left`` leading
    keys are padding before the utterance, which ``k_abs >= 0`` masks.
    """
    device = lengths.device
    start = (torch.arange(blocks.num, device=device) * blocks.size).view(-1, 1, 1)
    q_abs = start + torch.arange(blocks.size, device=device).view(1, -1, 1)
    k_abs = start - blocks.left + torch.arange(blocks.keys, device=device).view(1, 1, -1)
    window = _chunk_window(q_abs, k_abs, left_context, right_context, blocks.keys)
    keep = window & (k_abs < lengths.to(torch.long).view(-1, 1, 1, 1))
    return keep.view(-1, 1, blocks.size, blocks.keys)


class NemotronConvolutionModule(nn.Module):
    """``pointwise -> GLU -> [mask] -> causal depthwise -> LN+SiLU -> pointwise``.

    Stays in ``(B, T, C)``.  The depthwise convolution is **causal** (left pad
    ``kernel - 1``, no right pad), so a padded frame can only influence later
    frames — which are padding too.  That is why zeroing the fully-masked rows
    before it is sufficient to keep a mixed-length batch's valid frames clean.

    Streaming replaces the zero left pad with the previous chunk's post-GLU tail
    (:meth:`forward_chunk`).  Unlike the subsampling stack this needs no
    alignment precondition — the convolution has stride 1, so there is no grid to
    fall off.
    """

    def __init__(self, config: NemotronEncoderConfig) -> None:
        super().__init__()
        channels = config.hidden_size
        bias = config.convolution_bias
        self.lorder = config.conv_kernel_size - 1
        self.pointwise_conv1 = PointwiseConv1d(channels, 2 * channels, bias=bias)
        self.glu = Glu()
        self.depthwise_conv = DepthwiseConv1d(
            channels, config.conv_kernel_size, padding=0, bias=bias
        )
        # LayerNorm + SiLU as one fused kernel; the parameter names stay ``norm.*``
        # so the checkpoint loads 1:1 (upstream has a bare ``nn.LayerNorm`` here
        # followed by a separate activation).
        self.norm = LayerNormActivation(channels, eps=1e-5, activation=config.hidden_act)
        self.pointwise_conv2 = PointwiseConv1d(channels, channels, bias=bias)

    def forward(self, x: torch.Tensor, silent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x (B, T, C)``; ``silent (B, T, 1)`` bool marks frames to zero."""
        x = self.glu(self.pointwise_conv1(x))
        if silent is not None:
            x = x.masked_fill_(silent, 0.0)  # the GLU's output: this call's own
        # The causal left context as the convolution's own padding rather than
        # an ``F.pad`` copy of the whole activation; a tap in it reads zero.
        return self._tail(x, padding=(self.lorder, 0))

    def forward_packed(self, x: torch.Tensor, layout: PackedLayout) -> torch.Tensor:
        """:meth:`forward` over a packed row ``(1, N, C)``, zero before each segment's start."""
        x = self.glu(self.pointwise_conv1(x))
        x = self.depthwise_conv.forward_varlen(
            x[0],
            layout.cu_seqlens,
            layout.max_seg_len,
            padding=(self.lorder, 0),
            seq_ids=layout.seq_ids,
        )
        out: torch.Tensor = self.pointwise_conv2(self.norm(x.unsqueeze(0)))
        return out

    def forward_chunk(
        self, x: torch.Tensor, cache: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(out (B, T, C), new_cache (B, lorder, C))`` given the previous tail.

        ``cache`` is the previous chunk's **post-GLU** activation tail, which is
        what the offline path zero-pads — so a stream's first chunk (an all-zero
        cache) computes exactly what an offline pass would.

        The new tail is taken from the *concatenation*, not from ``x``: a chunk
        shorter than ``lorder`` (``conv_kernel_size - 1`` can exceed the encoder
        frames one step produces — 8 against 4 on the released config) must carry
        part of the old cache forward, and slicing the concatenation does that
        without a special case.
        """
        x = self.glu(self.pointwise_conv1(x))
        padded = torch.cat([cache.to(dtype=x.dtype), x], dim=1)
        return self._tail(padded), padded[:, -self.lorder :]

    def _tail(self, x: torch.Tensor, padding: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """Everything after the left context is in place: conv → LN+SiLU → pointwise."""
        x = self.depthwise_conv(x, padding=padding)
        x = self.norm(x)
        out: torch.Tensor = self.pointwise_conv2(x)
        return out


class NemotronEncoderLayer(nn.Module):
    """Macaron Conformer block with Transformer-XL relative-position attention."""

    def __init__(self, config: NemotronEncoderConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        bias = config.attention_bias
        self.feed_forward1 = FeedForward(
            hidden,
            config.intermediate_size,
            activation=config.hidden_act,
            bias=bias,
            names=("linear1", "linear2"),
        )
        self.self_attn = NemotronRelPositionAttention(config)
        self.conv = NemotronConvolutionModule(config)
        self.feed_forward2 = FeedForward(
            hidden,
            config.intermediate_size,
            activation=config.hidden_act,
            bias=bias,
            names=("linear1", "linear2"),
        )
        self.norm_feed_forward1 = LayerNorm(hidden)
        self.norm_self_att = LayerNorm(hidden)
        self.norm_conv = LayerNorm(hidden)
        self.norm_feed_forward2 = LayerNorm(hidden)
        self.norm_out = LayerNorm(hidden)

    def forward(self, x: torch.Tensor, plan: AttentionPlan) -> torch.Tensor:
        residual = x
        x = self.norm_feed_forward1(x)

        ff1 = self.feed_forward1(x)
        x, residual = self.norm_self_att.forward_add_residual(ff1, residual, alpha=0.5)

        attn = self.self_attn(x, plan)
        x, residual = self.norm_conv.forward_add_residual(attn, residual)

        if isinstance(plan, PackedPlan):
            conv = self.conv.forward_packed(x, plan.layout)
        else:
            conv = self.conv(x, plan.silent if isinstance(plan, BlockPlan) else None)
        x, residual = self.norm_feed_forward2.forward_add_residual(conv, residual)

        ff2 = self.feed_forward2(x)
        out: torch.Tensor = self.norm_out.forward_add(ff2, residual, alpha=0.5)
        return out

    def forward_chunk(
        self,
        x: torch.Tensor,
        plan: AttentionPlan,
        att_cache: "PagedKVCache",
        conv_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Streaming counterpart of :meth:`forward` — same arithmetic, cached context.

        No row is ever ``silent`` here: a streaming chunk is real audio across its
        whole width for every row, which is exactly the condition the offline
        path's masking exists to handle.
        """
        residual = x
        x = self.norm_feed_forward1(x)

        ff1 = self.feed_forward1(x)
        x, residual = self.norm_self_att.forward_add_residual(ff1, residual, alpha=0.5)

        attn = self.self_attn.forward_chunk(x, plan, att_cache)
        x, residual = self.norm_conv.forward_add_residual(attn, residual)

        conv_out, new_conv_cache = self.conv.forward_chunk(x, conv_cache)
        x, residual = self.norm_feed_forward2.forward_add_residual(conv_out, residual)

        ff2 = self.feed_forward2(x)
        return self.norm_out.forward_add(ff2, residual, alpha=0.5), new_conv_cache


class NemotronRelPositionAttention(nn.Module):
    """Multi-head attention with a Transformer-XL relative-position bias.

    Projections keep upstream's names (``q_proj`` / ``k_proj`` / ``v_proj`` /
    ``o_proj`` / ``relative_k_proj``, plus the two global bias vectors) and stay
    unfused, so the checkpoint loads 1:1; the *compute* goes through the shared
    :class:`oasr.layers.Attention` core with ``matrix_bd`` as an additive bias,
    which is the kernel-eligible mask form.
    """

    def __init__(self, config: NemotronEncoderConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        bias = config.attention_bias
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.q_proj = ColumnParallelLinear(hidden, hidden, bias=bias)
        self.k_proj = ColumnParallelLinear(hidden, hidden, bias=bias)
        self.v_proj = ColumnParallelLinear(hidden, hidden, bias=bias)
        self.o_proj = RowParallelLinear(hidden, hidden, bias=bias)
        # W_{k,R}: projects the relative-position table into key space.
        self.relative_k_proj = ColumnParallelLinear(hidden, hidden, bias=False)
        # Global content / positional biases (Transformer-XL's u and v).
        self.bias_u = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))
        self.attn = Attention(self.num_heads, self.head_dim, softmax_scale=self.scaling)
        # :meth:`_position_rows`: by ``(reach, columns)``, with what each was built
        # from.  The replaced ones are kept: a graph captured earlier reads them
        # by address.
        self._rows: Dict[Tuple[int, int], Tuple[tuple, _PositionRows]] = {}
        self._retired_rows: List[_PositionRows] = []

    def forward(self, x: torch.Tensor, plan: AttentionPlan) -> torch.Tensor:
        """``x (B, T, C)`` → ``(B, T, C)``; the encoder builds ``plan`` once per forward."""
        if isinstance(plan, WindowPlan):
            return self._windowed(x, plan)
        if isinstance(plan, PackedPlan):
            return self._packed(x, plan)
        blocks, pos_emb, attn_mask, silent = plan
        q = self._blocks(self.q_proj(x), blocks, 0)
        k = self._blocks(self.k_proj(x), blocks, blocks.left)
        v = self._blocks(self.v_proj(x), blocks, blocks.left)
        bias = self._position_bias(q, pos_emb, attn_mask, blocks.keys)
        out = self.attn(q + self.bias_u.unsqueeze(1), k, v, attn_bias=bias)

        # Back to ``(B, T, C)``, dropping the last block's padded queries.
        b, t = x.size(0), x.size(1)
        out = out.view(b, blocks.num, self.num_heads, blocks.size, self.head_dim)
        out = out.permute(0, 1, 3, 2, 4).reshape(b, -1, self.num_heads * self.head_dim)[:, :t]
        if silent is not None:
            # A query row with no unmasked key softmaxes over all ``-inf``: the
            # fused kernel clamps it to zero, SDPA's math backend returns NaN.
            # Force zero so the two backends agree *and* so one padding row cannot
            # poison real rows in the next layer (a masked key still contributes
            # ``0 * NaN``).
            out = out.masked_fill_(silent, 0.0)  # a fresh reshape of fmha's output
        projected: torch.Tensor = self.o_proj(out)
        return projected

    def _windowed(
        self, x: torch.Tensor, plan: WindowPlan, cache: Optional["PagedKVCache"] = None
    ) -> torch.Tensor:
        """:meth:`forward`, or with ``cache`` :meth:`forward_chunk`, by a windowed kernel.

        Query ``i`` scores key ``j`` as ``(q_i + u) . k_j + (q_i + v) . R_{i-j}``.
        ``q + u`` is all that reaches a kernel of the query: ``u`` is the
        projection's bias, and ``(q + v) . R = (q + u) . R + (v - u) . R``, whose
        second term no input changes.
        """
        b, t = x.size(0), x.size(1)
        rows = self._position_rows(plan.window)
        q = self.q_proj(x, bias=rows.query_bias)
        k = self.attn.split_heads(self.k_proj(x))
        v = self.attn.split_heads(self.v_proj(x))
        block_table = None
        if cache is not None:
            cache.write_kv_chunk(k, v, offset=plan.window.offset)
            k, v, block_table = cache.k_cache, cache.v_cache, cache.block_table
        out = q.new_empty((b, t, self.num_heads, self.head_dim))
        self.attn(
            self.attn.split_heads(q),
            k,
            v,
            kv_lens=plan.kv_lens,
            kv_starts=plan.kv_starts,
            block_table=block_table,
            attn_bias=self._window_bias(q, rows, plan.window.offset),
            window=plan.window,
            out=out.transpose(1, 2),
        )
        projected: torch.Tensor = self.o_proj(out.view(b, t, -1))
        return projected

    def _packed(self, x: torch.Tensor, plan: PackedPlan) -> torch.Tensor:
        """:meth:`_windowed` over a packed row ``(1, N, C)``, each segment on its own keys.

        A row's position scores depend on its distance to a key and on nothing of
        its segment, so they are computed once per packed row and the relative
        shift is the same view, started at a segment's first row: plane ``r`` is
        the one a segment starting at row ``r`` reads (``bias_by_row``).  The
        buffer holds ``max_seg_len`` rows past the last, so that every plane of the
        view is inside it.
        """
        layout, window = plan.layout, plan.window
        n, longest = x.size(1), layout.max_seg_len
        h, d = self.num_heads, self.head_dim
        rows = self._position_rows(window)
        q = self.q_proj(x, bias=rows.query_bias).view(n, h, d)
        k, v = self.k_proj(x).view(n, h, d), self.v_proj(x).view(n, h, d)
        p = rows.rel_k.size(1)
        height, width = n + longest, p + 1
        padded = q.new_empty((h, height, width))
        scores = bmm(q.transpose(0, 1), rows.rel_k)
        torch.add(scores, rows.key_bias[:, 0], out=padded[:, :n, :p])
        bias = padded.as_strided(
            (n, h, longest, longest), (width, height * width, width - 1, 1), rows.reach
        )
        out = fmha_varlen(
            q,
            k,
            v,
            softmax_scale=self.scaling,
            cu_seqlens_q=layout.cu_seqlens,
            cu_seqlens_k=layout.cu_seqlens,
            max_seqlen_q=longest,
            max_seqlen_k=longest,
            attn_bias=bias,
            bias_by_row=True,
            window_left=window.left,
            window_right=window.right,
            window_chunk=window.chunk,
        )
        projected: torch.Tensor = self.o_proj(out.view(1, n, h * d))
        return projected

    def _window_bias(self, q: torch.Tensor, rows: _PositionRows, cached: int) -> torch.Tensor:
        """The position scores as the ``(B, H, T, cached + T)`` bias the kernel reads.

        ``q (B, T, C)`` holds ``q + u``.  It is scored against each distance once,
        ``(H, B, T, P)``, and the relative shift is a view of that: row ``i`` finds
        key ``j`` in column ``reach - (cached + i - j)``, so a row of the view starts
        one element before the next row of the scores.  Outside the window the view
        runs into neighbouring rows, which the kernel masks and never uses.

        The scores are copied to rows of ``P + 1`` elements, ``T`` rounded up, as
        their constant term is added: every stride of the view is then a multiple
        of 16 bytes, which is what the attention kernels load a bias by.
        """
        b, t = q.size(0), q.size(1)
        h, p = self.num_heads, rows.rel_k.size(1)
        scores = bmm(q.view(b * t, h, self.head_dim).transpose(0, 1), rows.rel_k)
        height, width = _round_up(t), p + 1
        padded = q.new_empty((h, b, height, width))
        torch.add(scores.view(h, b, t, p), rows.key_bias, out=padded[:, :, :t, :p])
        return padded.as_strided(
            (b, h, t, cached + t),
            (height * width, b * height * width, width - 1, 1),
            rows.reach - cached,
        )

    def _position_rows(self, window: AttentionWindow) -> _PositionRows:
        """This layer's :class:`_PositionRows` for ``window``, built once per weights.

        ``reach`` covers the furthest key a query sees, ``left + chunk - 1`` frames
        back, and the whole cached length, so the view of :meth:`_window_bias` stays
        inside its buffer; it is ``window.offset`` plus a multiple of 8, so the view
        also starts on 16 bytes.  The columns end past the ``chunk - 1`` frames of
        lookahead.  A build inside a CUDA-graph capture raises: it would run only
        when the graph replays.
        """
        furthest = window.left + window.chunk - 1
        reach = window.offset + _round_up(max(furthest - window.offset, 0))
        columns = _round_up(reach + window.chunk)
        u, v, own = self.bias_u, self.bias_v, self.q_proj.bias
        sources = (u, v, self.relative_k_proj.weight) + (() if own is None else (own,))
        built_from = tuple(_identity(t) for t in sources)
        cached = self._rows.get((reach, columns))
        if cached is not None and cached[0] == built_from:
            return cached[1]
        if u.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "NemotronRelPositionAttention: the position rows are built outside a "
                "CUDA-graph capture; run one eager forward before capturing"
            )
        with torch.no_grad():
            distances = torch.arange(
                reach, reach - columns, -1, device=u.device, dtype=torch.float32
            )
            table = _sinusoid(distances, self.relative_k_proj.in_features)
            rel_k = self.relative_k_proj(table.to(u.dtype)).float() * self.scaling
            rel_k = rel_k.view(columns, self.num_heads, self.head_dim).transpose(0, 1)
            key_bias = ((v.float() - u.float()).unsqueeze(1) * rel_k).sum(-1)
            rows = _PositionRows(
                reach,
                rel_k.to(u.dtype).contiguous(),
                key_bias.to(u.dtype).view(self.num_heads, 1, 1, columns),
                u.reshape(-1).clone() if own is None else u.reshape(-1) + own,
            )
        if cached is not None:
            self._retired_rows.append(cached[1])
        self._rows[reach, columns] = (built_from, rows)
        return rows

    def _blocks(self, x: torch.Tensor, blocks: AttentionBlocks, left: int) -> torch.Tensor:
        """``x (B, T, C)`` → ``(B * num, H, left + size, D)``: block ``n``'s rows.

        Block ``n`` takes frames ``[n * size - left, (n + 1) * size)``, zero-padded
        before the utterance and past its end; the mask covers both.  With one
        block and no history this is the head split of the dense attention.
        """
        b, t, _ = x.shape
        tail = blocks.num * blocks.size - t
        if left or tail:
            x = F.pad(x, (0, 0, left, tail))
        rows = left + blocks.size
        windows = x.unfold(1, rows, blocks.size)  # (B, num, C, rows), a view
        windows = windows.view(b, blocks.num, self.num_heads, self.head_dim, rows)
        return windows.permute(0, 1, 2, 4, 3).reshape(-1, self.num_heads, rows, self.head_dim)

    def _position_bias(
        self, q: torch.Tensor, pos_emb: torch.Tensor, attn_mask: torch.Tensor, key_len: int
    ) -> torch.Tensor:
        """Terms (b) + (d), scaled and masked: the ``attn_bias`` for ``q (B, H, T_q, D)``.

        ``pos_emb`` spans ``L = key_len`` and :func:`rel_shift` gives query ``i``
        against key ``j`` the distance ``key_len - T_q + i - j``: the number of
        keys before the queries' own frames, plus ``i - j``.
        """
        rel_k = self.relative_k_proj(pos_emb)  # (1, 2L-1, C)
        rel_k = rel_k.view(rel_k.size(0), -1, self.num_heads, self.head_dim)
        if rel_k.size(0) == 1:
            shifted = _shared_table_bd(q, self.bias_v, rel_k[0], key_len)
        else:
            matrix_bd = (q + self.bias_v.unsqueeze(1)) @ rel_k.permute(0, 2, 3, 1)
            shifted = rel_shift(matrix_bd)[..., :key_len]
        # A large *finite* floor rather than upstream's ``-inf``: the same mask
        # for every row with a live key.  See :data:`MASK_FLOOR`.  In place: the
        # product is this call's own temporary.
        bias: torch.Tensor = (shifted * self.scaling).masked_fill_(
            attn_mask.logical_not(), MASK_FLOOR
        )
        return bias

    def forward_chunk(
        self,
        x: torch.Tensor,
        plan: AttentionPlan,
        cache: "PagedKVCache",
    ) -> torch.Tensor:
        """Streaming attention over ``cache_t1`` cached frames plus this chunk.

        The relative-position arithmetic is the offline one with a different
        length: :func:`rel_shift` over a table built for ``L = cache_t1 + T_q``
        gives query ``i`` against key ``j`` the distance ``cache_t1 + i - j``,
        which is the absolute distance exactly when the cached region is
        right-aligned against the chunk — i.e. when the whole cohort shares
        ``cache_t1``.  That is what ``CacheConfig.prefill_kv_window`` guarantees,
        and why the table can be shared: a per-row table would mean running
        ``relative_k_proj`` per row, which at ``B = 32`` costs more than the layer.
        """
        if isinstance(plan, WindowPlan):
            return self._windowed(x, plan, cache)
        assert isinstance(plan, BlockPlan), "a streaming chunk is not packed"
        blocks, pos_emb, attn_mask, _ = plan
        cache_t1, key_len = blocks.left, blocks.keys
        q = self.attn.split_heads(self.q_proj(x))
        k = self.attn.split_heads(self.k_proj(x))
        v = self.attn.split_heads(self.v_proj(x))

        # Write this chunk's K/V into the paged pool.  ``cache_t1`` rather than the
        # ``cache_seqlens`` tensor: a prefilled window puts every stream at the same
        # committed length, so the homogeneous fast path applies and the
        # heterogeneous gather/scatter is not paid per layer per chunk.
        cache.write_kv_chunk(k, v, offset=cache_t1)

        bias = self._position_bias(q, pos_emb, attn_mask, key_len)
        out = self.attn(
            q + self.bias_u.unsqueeze(1),
            cache.k_cache,
            cache.v_cache,
            attn_bias=bias,
            kv_lens=cache.cache_seqlens + blocks.size,
            block_table=cache.block_table,
        )
        projected: torch.Tensor = self.o_proj(self.attn.merge_heads(out))
        return projected


class NemotronEncoder(BaseEncoder):
    """8x-subsampling FastConformer encoder, offline **and** cache-aware streaming.

    Streaming carries four kinds of state across chunks, and each maps onto a
    declared axis rather than a special case:

    * the **subsampling** stack's per-stage causal-conv tails — three
      :class:`~oasr.cache.StreamStateSpec` entries (:attr:`streaming_state_specs`);
    * the convolution module's per-layer post-GLU tail — the engine's existing
      ``"conv"`` slot cache, whose ``kernel_size - 1`` frames are exactly what this
      encoder needs;
    * attention K/V — the engine's paged pool, with the window **prefilled** at
      admission because :attr:`fixed_attention_window` is a trained constant;
    * the frame grid of the log-mel frontend — declared on the extractor
      (:class:`~oasr.features.StreamingFraming`), not here.

    One precondition ties them together and :meth:`streaming_geometry` enforces it:
    the chunk must be a whole number of trained attention chunks *and* its feature
    window a multiple of the subsampling factor.  Both are alignment conditions on
    a strided grid, and violating either is silent — the transcript stays plausible
    while the arithmetic stops matching the offline pass.
    """

    def __init__(self, config: NemotronEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.subsampling = NemotronSubsampling(config)
        self.layers = nn.ModuleList(
            NemotronEncoderLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.input_scale = math.sqrt(config.hidden_size) if config.scale_input else 1.0
        #: Right attention context in encoder frames.  Settable — the checkpoint
        #: was trained on several values (``supported_num_lookahead_tokens``) and
        #: it trades accuracy against streaming latency.
        self.num_lookahead_tokens = config.default_num_lookahead_tokens
        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, config.hidden_size, 2, dtype=torch.float32) / config.hidden_size)
        )
        # Non-persistent: recomputed from the config, so it never appears in a
        # state dict and needs no ``_computed_buffer_suffixes`` entry.
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    # -- BaseEncoder introspection ------------------------------------------
    @property
    def num_encoder_layers(self) -> int:
        return len(self.layers)

    @property
    def output_size(self) -> int:
        return self.config.hidden_size

    @property
    def conv_kernel_size(self) -> int:
        return self.config.conv_kernel_size

    #: The engine's paged-KV + slot-state runtime serves this encoder.
    supports_paged_streaming: bool = True

    @property
    def streaming_kind(self) -> str:
        return "paged"

    @property
    def n_kv_head(self) -> int:
        return self.config.num_key_value_heads

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def subsampling_rate(self) -> int:
        return self.config.subsampling_factor

    @property
    def fixed_attention_window(self) -> int:
        """Trained attention left-context in encoder frames.

        Part of the mask, not a cache-sizing preference — which is why the engine
        derives the retained window from it and pre-fills it (see
        :class:`~oasr.models.base.CacheSpec`).
        """
        return self.config.sliding_window - 1

    @property
    def streaming_state_specs(self) -> Tuple[StreamStateSpec, ...]:
        """Per-stage subsampling tails; the conv cache comes from ``conv_kernel_size``."""
        return tuple(
            self.subsampling.state_specs(
                self.config.num_mel_bins, self.config.subsampling_conv_channels
            )
        )

    def streaming_geometry(self, chunk_size: int) -> Tuple[int, int]:
        """``(decoding_window, stride)`` in feature frames — equal, and validated.

        The window equals the stride because the subsampling is *causal with a
        cache*: a chunk of ``chunk_size`` encoder frames needs exactly
        ``chunk_size * 8`` input frames and no lookahead, unlike a centred
        subsampling front-end which needs a receptive field beyond its chunk.

        Two alignment conditions are checked here rather than discovered later,
        because both fail silently:

        * ``chunk_size`` must be a whole number of **trained attention chunks**
          (``num_lookahead_tokens + 1``).  The ``chunked_limited`` mask groups
          *absolute* frame positions, so a query in the first half of a
          misaligned step would need keys from the second half — frames that do
          not exist yet.
        * the resulting feature window must be a multiple of the **subsampling
          factor**, so every stage's input length is a multiple of its stride and
          the cached ``kernel - 1`` frames land on the stride grid (see
          ``_CausalPad.stream_left``).
        """
        chunk = int(self.num_lookahead_tokens) + 1
        if chunk_size <= 0 or chunk_size % chunk:
            raise ValueError(
                f"streaming chunk_size must be a positive multiple of "
                f"{chunk} (num_lookahead_tokens + 1 = the trained attention chunk), "
                f"got {chunk_size}. The chunked_limited mask groups absolute frame "
                "positions, so a partial trained chunk would need keys from the "
                "future. Use a multiple: "
                f"{', '.join(str(chunk * m) for m in (1, 2, 4))}, ..."
            )
        window = chunk_size * self.subsampling_rate
        return window, window

    def attention_context(self) -> Tuple[int, int]:
        """``(left, right)`` attention context in encoder frames."""
        return self.config.sliding_window - 1, int(self.num_lookahead_tokens)

    def forward(self, xs: torch.Tensor, xs_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(B, T, n_mels)`` + lengths → ``(hidden (B, T', C), masks (B, 1, T'))``."""
        lengths = xs_lens.to(device=xs.device, dtype=torch.int32)
        hidden, out_lengths = self.subsampling(xs, lengths)
        if self.input_scale != 1.0:
            hidden = hidden * self.input_scale
        assert out_lengths is not None

        # No ``max_position_embeddings`` limit: position scores are computed for the
        # distances the trained window allows, whatever the utterance's length.
        # Refusing past it rejected anything over 400 s that streaming decodes.
        window = self._attention_window(hidden)
        plan: AttentionPlan
        if window is None:
            plan = self._block_plan(hidden, out_lengths)
        else:
            plan = WindowPlan(window, out_lengths)
        for layer in self.layers:
            hidden = layer(hidden, plan)
        frames = torch.arange(hidden.size(1), device=hidden.device)
        return hidden, (frames.unsqueeze(0) < out_lengths.unsqueeze(1)).unsqueeze(1)

    # ------------------------------------------------------------------
    # Sequence packing
    # ------------------------------------------------------------------

    @property
    def supports_packing(self) -> bool:  # type: ignore[override]
        """Whether this encoder, on its device and in its dtype, runs a packed row.

        It needs the attention kernel's per-row window: without one the packed
        forward would score every pair of a segment's frames in the reference
        lane, where the padded forward has its query blocks.
        """
        weight = cast(NemotronEncoderLayer, self.layers[0]).norm_out.weight
        return (
            self.subsampling.packable
            and self.config.num_key_value_heads == self.config.num_attention_heads
            and self._attention_window(weight) is not None
        )

    def packed_extent(self, lengths: Sequence[int], input_width: int) -> PackedExtent:
        """The packed shape of rows of ``lengths`` input frames, on the host."""
        stem = self.subsampling
        return packed_extent(
            lengths,
            input_width,
            self.subsampling_rate,
            stem.output_frames,
            stem.conv_specs,
            gap=PACKED_GAP,
        )

    def packed_capacity(self, tokens: int, rows: int, seg_len: int) -> PackedCapacity:
        """Fixed extents for ``tokens`` packed tokens from at most ``rows`` batch rows."""
        stem = self.subsampling
        return packed_capacity(
            tokens,
            rows,
            seg_len,
            self.subsampling_rate,
            stem.output_frames,
            gap=PACKED_GAP,
            edge_levels=len(stem.conv_specs),
        )

    def packed_layout(
        self,
        extent: PackedExtent,
        device: torch.device,
        capacity: Optional[PackedCapacity] = None,
        into: Optional[torch.Tensor] = None,
    ) -> PackedLayout:
        """Lay ``extent`` out, at its own extents or at ``capacity``."""
        return layout_from_extent(extent, device, capacity, into)

    def forward_packed_row(self, x: torch.Tensor, layout: PackedLayout) -> torch.Tensor:
        """The encoder over one packed input row: ``(1, F, n_mels) -> (1, N, C)``.

        Each segment computes what :meth:`forward` computes for a row of its own,
        and reads no other's frames.  The extents are the layout's host integers,
        so at a fixed capacity this is what a CUDA graph captures.
        """
        hidden = self.subsampling.forward_packed(x, layout)
        if self.input_scale != 1.0:
            hidden = hidden * self.input_scale
        left, right = self.attention_context()
        chunk = right + 1
        if left < 0:
            raise NotImplementedError("a packed row needs a bounded attention window")
        plan = PackedPlan(AttentionWindow(left // chunk * chunk, 0, chunk), layout)
        for layer in self.layers:
            hidden = layer(hidden, plan)
        return hidden

    def forward_packed(
        self,
        xs: torch.Tensor,
        xs_lens: torch.Tensor,
        host_lens: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`forward` as one packed row, at the batch's own extents.

        ``host_lens`` are ``xs_lens`` on the host; without them they are read back.
        """
        if host_lens is None:
            host_lens = [int(t) for t in xs_lens.tolist()]
        layout = self.packed_layout(self.packed_extent(host_lens, xs.size(1)), xs.device)
        hidden = layout.unpack(self.forward_packed_row(layout.pack(xs), layout))
        frames = torch.arange(layout.out_width, device=xs.device)
        return hidden, (frames.unsqueeze(0) < layout.out_lengths.unsqueeze(1)).unsqueeze(1)

    def _attention_window(
        self, hidden: torch.Tensor, cache_t1: Optional[int] = None
    ) -> Optional[AttentionWindow]:
        """The trained window for the attention kernel, or ``None`` where it takes none.

        :func:`chunked_limited_mask`, over keys that start with ``cache_t1`` frames of
        a paged cache when streaming.  Counting chunks from the first query is
        counting them from the first frame: a streaming step starts on a chunk's
        edge (:meth:`streaming_geometry`).
        """
        left, right = self.attention_context()
        chunk = right + 1
        attn = cast(NemotronEncoderLayer, self.layers[0]).self_attn.attn
        if left < 0 or not attn.takes_window(hidden, paged=cache_t1 is not None):
            return None
        return AttentionWindow(left // chunk * chunk, 0, chunk, cache_t1 or 0)

    def _block_plan(self, hidden: torch.Tensor, out_lengths: torch.Tensor) -> BlockPlan:
        """The offline attention's blocks, their mask and their relative table."""
        b, t_out = hidden.size(0), hidden.size(1)
        # The trained window ∧ key padding, per block of queries.
        blocks = offline_attention_blocks(t_out, *self.attention_context(), OFFLINE_BLOCK_FRAMES)
        attn_mask = blocked_window_mask(out_lengths, blocks, *self.attention_context())
        # A row with nothing left to attend to: only reachable in a batch whose
        # rows differ enough in length that a padded query's whole chunk window
        # falls past the end.  Zeroed at the attention and before the depthwise
        # convolution, exactly as upstream does.
        #
        # Passed unconditionally.  The obvious optimisation -- skip the two
        # ``masked_fill`` calls per layer when no row is silent -- has to ask
        # ``bool(silent.any())``, and a host read of a device value is exactly
        # what a CUDA-graph capture cannot survive: it invalidated the capture
        # stream, so this encoder was the one architecture whose offline forward
        # never captured.  Worse than losing the graph, an aborted capture leaves
        # the caching allocator serving out of the capture's private pool, which
        # stranded GiB per engine (see oasr/engine/capture_recovery.py).  An
        # all-false ``masked_fill`` is a numerical no-op, so paying it always is
        # bit-exact -- and it is what buys the capture back.
        silent = attn_mask.logical_not().all(dim=-1).view(b, -1, 1)[:, :t_out]  # (B, T, 1)
        pos_emb = self._position_table(blocks.keys, hidden)
        return BlockPlan(blocks, pos_emb, attn_mask, silent)

    def _position_table(self, length: int, like: torch.Tensor) -> torch.Tensor:
        """:func:`relative_position_embedding` for ``length`` keys, as ``like`` is stored."""
        return relative_position_embedding(
            length,
            self.config.hidden_size,
            like.device,
            like.dtype,
            inv_freq=cast(torch.Tensor, self.inv_freq),
        )

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def forward_chunk_paged(
        self,
        xs: torch.Tensor,
        offset: Union[int, torch.Tensor],
        att_caches: List["PagedKVCache"],
        cnn_cache: "SlotTensor",
        att_mask: torch.Tensor = torch.zeros((0, 0, 0)),
        cache_t1: int = -1,
        states: Optional[Mapping[str, "SlotTensor"]] = None,
        *,
        shared_positions: bool = False,
    ) -> torch.Tensor:
        """One streaming chunk → ``(B, chunk_size, hidden)``.

        ``xs`` is ``(B, chunk_size * 8, n_mels)`` — a **full** window for every row,
        which :meth:`streaming_geometry` is what guarantees.  ``offset`` is the
        per-row count of encoder frames already produced (a device tensor, so the
        whole forward is CUDA-graph capturable); ``cache_t1`` is the *constant*
        number of cached K/V frames the prefilled window reports.

        ``shared_positions`` (``BaseEncoder.paged_shared_positions``) changes
        nothing here: the relative-position table is a function of the key extent
        alone, already one for the whole batch.  Accepted so the signature is the
        base one; this encoder does not declare it, so the runtime never sets it.
        """
        del shared_positions
        if states is None:
            raise ValueError(
                "Nemotron streaming needs its per-stage subsampling caches; the "
                "backend passes them as `states` when the encoder declares "
                "`streaming_state_specs` (a raise rather than an assert because "
                "the failure mode without them is a silently reset front-end)"
            )
        if cache_t1 < 0:
            raise ValueError(
                "Nemotron streaming needs an explicit cache_t1 (the prefilled "
                "window's constant cached-frame count)"
            )
        hidden = self.subsampling.forward_chunk(xs, states)
        if self.input_scale != 1.0:
            hidden = hidden * self.input_scale

        t_q = hidden.size(1)
        offsets = (
            offset
            if isinstance(offset, torch.Tensor)
            else torch.full((hidden.size(0),), int(offset), device=hidden.device)
        )
        plan: AttentionPlan
        window = self._attention_window(hidden, cache_t1)
        if window is None:
            blocks = AttentionBlocks(t_q, cache_t1, 1)
            attn_mask = self._streaming_mask(offsets, t_q, cache_t1)
            plan = BlockPlan(blocks, self._position_table(blocks.keys, hidden), attn_mask)
        else:
            # Every layer caches the same frames.  ``kv_starts`` is the first real
            # one, past the zeros a young stream's window was filled with.
            plan = WindowPlan(
                window,
                kv_lens=att_caches[0].cache_seqlens + t_q,
                kv_starts=(cache_t1 - offsets).clamp_(min=0).to(torch.int32),
            )

        conv_in = cnn_cache.gather()  # (L, B, lorder, C)
        new_conv: List[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            hidden, new_tail = cast(NemotronEncoderLayer, layer).forward_chunk(
                hidden, plan, att_caches[i], conv_in[i]
            )
            new_conv.append(new_tail)
        cnn_cache.scatter(torch.stack(new_conv, dim=0))
        return hidden

    def _streaming_mask(self, offsets: torch.Tensor, t_q: int, cache_t1: int) -> torch.Tensor:
        """``(B, 1, T_q, cache_t1 + T_q)`` bool mask for one streaming chunk.

        Two conditions, both expressed against **absolute** frame positions so the
        result is the same mask the offline pass builds over the whole utterance:

        * ``chunked_limited``: query and key chunk indices come from
          ``pos // (right_context + 1)``, and the difference must lie in
          ``[0, left_context // chunk]``;
        * ``k_abs >= 0``: the leading columns of a *young* stream's prefilled
          window are zero-filled placeholders for history it does not have yet.
          They are masked here rather than by ``cache_seqlens`` because the whole
          point of prefilling is that the reported length is uniform.

        Key column ``j`` sits at absolute ``offsets[b] - cache_t1 + j`` — the cached
        region is right-aligned against the chunk, which is what makes the shared
        relative-position table correct too.
        """
        device = offsets.device
        q_abs = offsets.view(-1, 1, 1) + torch.arange(t_q, device=device).view(1, -1, 1)
        k_abs = (
            offsets.view(-1, 1, 1)
            - cache_t1
            + torch.arange(cache_t1 + t_q, device=device).view(1, 1, -1)
        )
        keep = _chunk_window(q_abs, k_abs, *self.attention_context(), cache_t1 + t_q)
        return keep.unsqueeze(1)
