# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Conformer-style attention layer for OASR streaming inference.

A single inference-only attention class is provided:
:class:`RelPositionMultiHeadedAttention`. The actual attention compute
goes through :func:`oasr.functionals.attention.fmha` (CuteDSL on supported GPUs,
SDPA fallback otherwise) for two cache modes:

* offline (``cache=None``)
* paged streaming (``cache=PagedKVCache``)

WeNet's rel-pos score ``(q + u) . k_j + (q + v) . p_j`` has no ``rel_shift``:
``p_j`` is a function of the key's position alone.  Offline it is computed as
plain attention over ``k_j + p_j`` with a per-key bias (``_forward_offline_folded``);
the streaming path, whose keys are cached and whose positions move with the
window, passes the ``matrix_bd`` term as an ``attn_bias``.

The dense streaming path (``cache=(K_cached, V_cached)``) has been removed;
streaming is paged-only.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Callable, List, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from oasr.cache.paged_kv import PagedKVCache
from oasr.layers.linear import ColumnParallelLinear, RowParallelLinear

if TYPE_CHECKING:
    from oasr.models.conformer.packing import PackedLayout

#: Columns the offline rel-pos bias is built in multiples of: 16 bytes of a
#: 16-bit dtype, so every row starts on a vector boundary (`_forward_offline`).
_BIAS_ROW_ALIGN = 8

#: Offline, compute the rel-pos term as keys plus a per-key bias
#: (`_forward_offline_folded`); ``OASR_RELPOS_FOLD=0`` builds the
#: ``(B, H, T, T)`` ``matrix_bd`` bias instead (A/B, rollback).
_RELPOS_FOLD = os.environ.get("OASR_RELPOS_FOLD", "1") != "0"

#: Positions of a bound table whose folded rows are cached (`_fold_tables`): an
#: offline call of at most this many frames reads them, a longer one folds per
#: call.  2048 frames is 82 s of audio at a 40 ms encoder frame, and the cache
#: 2 MiB a layer at 256 features in fp16.
_FOLD_TABLE_ROWS = 2048


class _FoldTables(NamedTuple):
    """One layer's folded rel-pos rows, from the first ``rows`` of a table."""

    key: tuple  # what they were built from: table and weights, identity and version
    addend: torch.Tensor  # (rows, 2 * H * d_k): ``[u | p_t]``, added to q | k
    key_bias: torch.Tensor  # (H, rows rounded up to 8): ``(v - u) . p_t * scale``


def _identity(t: torch.Tensor) -> tuple:
    """A tensor's storage and contents as of now: where it is and its version."""
    # An inference tensor keeps no version counter (nor can it change outside
    # inference mode); where it lives still identifies it.
    return (t.data_ptr(), 0 if t.is_inference() else t._version, t.dtype, t.device)


def _shared_table_scores(
    q: torch.Tensor, pos_bias: torch.Tensor, table: torch.Tensor, scale: float
) -> torch.Tensor:
    """``((q + pos_bias) @ table^T) * scale`` for one position table shared by the batch.

    ``q (B, H, T_q, D)``, ``pos_bias (H, D)``, ``table (T_p, H, D)``; returns a
    ``(B, H, T_q, T_p)`` view, heads outermost in memory.  ``torch.matmul``
    against a batch-one table expands it over ``B`` and copies it before the
    batched GEMM; a per-head GEMM over all ``B * T_q`` query rows reads it as
    it is, and every score is the same dot product.

    A power-of-two ``scale`` (``1 / sqrt(64)``) is applied as the GEMM's alpha:
    scaling by a power of two is exact, so rounding the scaled accumulator once
    gives the bits of rounding it and then scaling, without a second pass over
    the ``(B, H, T_q, T_p)`` block (measured on H100 at B = 64, T = 430: 157 us
    for bias + attention against 224 with the separate multiply).  Any other
    scale keeps the multiply, so the bias is bit-for-bit what it was.
    """
    b, h, t_q, d = q.shape
    qp = torch.empty((h, b, t_q, d), dtype=q.dtype, device=q.device)
    torch.add(q, pos_bias.unsqueeze(1), out=qp.permute(1, 0, 2, 3))
    lhs, rhs = qp.view(h, b * t_q, d), table.permute(1, 2, 0)
    if math.frexp(scale)[0] == 0.5:
        scores = torch.empty((h, b * t_q, table.size(0)), dtype=q.dtype, device=q.device)
        torch.baddbmm(scores, lhs, rhs, beta=0.0, alpha=scale, out=scores)
    else:
        scores = torch.bmm(lhs, rhs).mul_(scale)  # (H, B * T_q, T_p)
    return scores.view(h, b, t_q, table.size(0)).permute(1, 0, 2, 3)


# ---------------------------------------------------------------------------
# Conformer rel-pos multi-head attention
# ---------------------------------------------------------------------------


class RelPositionMultiHeadedAttention(nn.Module):
    """Self-attention with Transformer-XL relative-position bias.

    Reference: https://arxiv.org/abs/1901.02860.

    Inference-only, self-attention only.  Q/K/V come from one fused linear
    projection on the same input; the actual attention compute goes through
    :func:`oasr.fmha` and the ``matrix_bd`` rel-pos bias is combined with the
    padding / per-stream length mask and passed in as ``attn_bias``.

    Supports MHA / MQA / GQA layouts:

    * ``n_kv_head=None``: standard multi-head (``n_kv_head = n_head``).
    * ``n_kv_head=1``: multi-query attention.
    * ``1 < n_kv_head < n_head``: grouped-query attention.

    Parameters
    ----------
    n_head : int
        Number of query/output attention heads.
    n_feat : int
        Model dimension (input / output size).
    query_bias, key_bias, value_bias : bool
        Whether the corresponding section of the fused QKV projection uses a
        bias term.  If any of the three is ``True`` the fused linear carries
        a bias; sections whose flag was ``False`` are zero-initialised.
    n_kv_head : int, optional
        Number of K/V heads; defaults to ``n_head``. Requires ``head_dim``
        when set explicitly.
    head_dim : int, optional
        Per-head dimension; defaults to ``n_feat // n_head``.
    """

    # Bumped from the default (1) when QKV was fused.  Legacy state-dicts
    # (separate ``linear_q/k/v``) have ``version < 2`` and get migrated by
    # :meth:`_load_from_state_dict`.
    _version = 2

    def __init__(
        self,
        n_head: int,
        n_feat: int,
        query_bias: bool = True,
        key_bias: bool = True,
        value_bias: bool = True,
        n_kv_head: Optional[int] = None,
        head_dim: Optional[int] = None,
    ):
        super().__init__()

        # Inner dimensions for Q/K/V projections.
        self.inner_dim = n_feat if head_dim is None else head_dim * n_head
        if n_kv_head is not None:
            assert head_dim is not None, "head_dim must be set when n_kv_head is not None"
            self.inner_kv_dim = head_dim * n_kv_head
        else:
            self.inner_kv_dim = self.inner_dim
            n_kv_head = n_head

        self.d_k = self.inner_dim // n_head
        assert self.d_k == self.inner_kv_dim // n_kv_head

        self.h = n_head
        self.h_kv = n_kv_head

        # Output sizes used by the head-split below and by the load-time
        # legacy state-dict migration.
        self._qkv_split = (self.inner_dim, self.inner_kv_dim, self.inner_kv_dim)
        self._qkv_bias_flags = (query_bias, key_bias, value_bias)
        qkv_bias = any(self._qkv_bias_flags)

        self.linear_qkv = ColumnParallelLinear(n_feat, sum(self._qkv_split), bias=qkv_bias)
        self.linear_out = RowParallelLinear(self.inner_dim, n_feat, bias=query_bias)

        self.linear_pos = ColumnParallelLinear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.empty(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.empty(self.h, self.d_k))
        nn.init.xavier_uniform_(self.pos_bias_u)
        nn.init.xavier_uniform_(self.pos_bias_v)

        # Derived from the weights and a bound positional table, never saved:
        # see :meth:`bind_position_table`.
        self._position_table: Optional[Callable[[], torch.Tensor]] = None
        self._fold_cache: Optional[_FoldTables] = None
        self._retired_fold_caches: List[_FoldTables] = []

    def bind_position_table(self, table: Optional[Callable[[], torch.Tensor]]) -> None:
        """Name the positional table this layer's offline ``pos_emb`` is cut from.

        ``table()`` returns the ``(1, R, n_feat)`` table, asked at every call so
        that a table its owner replaces is followed (the Conformer encoder binds
        its embed's).  An offline ``pos_emb`` that is a prefix of that table
        then takes the weights-only half of the folded rel-pos term
        (:meth:`_forward_offline_folded`) from rows built once from it, rather
        than projecting the positions again on every call: five launches a
        layer, more than the ``matrix_bd`` GEMM the fold removes.

        Built on the first such call that needs them, from the table's first
        ``_FOLD_TABLE_ROWS`` rows whatever ``T`` the call has, so every length
        reads the same bits, eager or replayed.  Rebuilt when the table or a
        weight changes (identity and version); the rows they replace are kept,
        not freed, because a graph captured earlier reads them by address.
        ``None`` unbinds: every call folds its own rows.
        """
        self._position_table = table

    # ------------------------------------------------------------------
    # Checkpoint migration
    # ------------------------------------------------------------------

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Migrate legacy 3-projection checkpoints (``linear_q/k/v``) to fused."""
        version = local_metadata.get("version", 1)
        if version < 2:
            q_w = state_dict.pop(prefix + "linear_q.weight", None)
            k_w = state_dict.pop(prefix + "linear_k.weight", None)
            v_w = state_dict.pop(prefix + "linear_v.weight", None)
            if q_w is not None and k_w is not None and v_w is not None:
                state_dict[prefix + "linear_qkv.weight"] = torch.cat([q_w, k_w, v_w], dim=0)

                if self.linear_qkv.bias is not None:
                    biases = []
                    for legacy_name, dim in zip(
                        ("linear_q.bias", "linear_k.bias", "linear_v.bias"),
                        self._qkv_split,
                    ):
                        b = state_dict.pop(prefix + legacy_name, None)
                        biases.append(b if b is not None else torch.zeros(dim, dtype=q_w.dtype))
                    state_dict[prefix + "linear_qkv.bias"] = torch.cat(biases, dim=0)
                else:
                    # Drop any legacy biases we don't carry anymore.
                    for legacy_name in (
                        "linear_q.bias",
                        "linear_k.bias",
                        "linear_v.bias",
                    ):
                        state_dict.pop(prefix + legacy_name, None)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = torch.zeros((0, 0, 0)),
        pos_emb: torch.Tensor = torch.empty(0),
        cache: Union[PagedKVCache, None] = None,
        layout: "PackedLayout | None" = None,
        key_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Union[PagedKVCache, None]]:
        """Compute Conformer rel-pos self-attention.

        Three modes are supported:

        * **Offline** (``cache is None``, ``layout is None``).  Full-sequence
          self-attention; ``mask`` is the additive padding bias ``(B, 1, T)``.
          A caller that knows the valid lengths passes them as ``key_lengths``
          (``(B,)`` int32, the padding as a prefix mask): the kernel then masks
          by length and ``mask`` is not read.  With them, one position table
          for the batch and no grouped KV heads, the rel-pos term is folded
          into the keys (:meth:`_forward_offline_folded`); otherwise it is the
          ``matrix_bd`` bias (:meth:`_forward_offline`).
        * **Paged streaming** (:class:`PagedKVCache`).  K/V for this chunk
          are written into the shared block pool; attention spans the full
          per-stream context ``[0, cache_seqlens[b] + T_q)``.
        * **Packed offline** (``layout`` set).  ``x`` is a single gapless
          packed row ``(1, T_total, n_feat)``; each segment attends only to
          itself via the varlen kernel (``cu_seqlens`` + packed block-diagonal
          rel-pos bias, zero attention padding).

        Returns
        -------
        out : Tensor
            ``(B, T_q, n_feat)``.
        cache : same type as input
            Updated cache; ``None`` for the offline / packed paths, the same
            descriptor (pool was updated in place) for paged.
        """
        B, T_q, _ = x.shape

        # Single fused QKV GEMM.  The packed path scatters the *fused* qkv in
        # one shot (one index_copy instead of three), so branch before the
        # per-modality split.
        qkv = self.linear_qkv(x)

        if layout is not None:
            return self._forward_packed(qkv, pos_emb, layout)

        if (
            _RELPOS_FOLD
            and cache is None
            and key_lengths is not None
            and self.h_kv == self.h
            and pos_emb.size(0) == 1
            and pos_emb.size(1) >= T_q
        ):
            return self._forward_offline_folded(qkv, pos_emb, B, T_q, key_lengths)

        q, k, v = qkv.split(self._qkv_split, dim=-1)
        q = q.view(B, T_q, self.h, self.d_k).transpose(1, 2)  # (B, H,    T_q, D)
        k = k.view(B, T_q, self.h_kv, self.d_k).transpose(1, 2)  # (B, H_kv, T_q, D)
        v = v.view(B, T_q, self.h_kv, self.d_k).transpose(1, 2)

        if isinstance(cache, PagedKVCache):
            return self._forward_paged(q, k, v, pos_emb, cache, B, T_q)

        return self._forward_offline(q, k, v, mask, pos_emb, B, T_q, key_lengths)

    # ------------------------------------------------------------------
    # Mode-specific implementations
    # ------------------------------------------------------------------

    def _forward_paged(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_emb: torch.Tensor,
        cache: PagedKVCache,
        B: int,
        T_q: int,
    ) -> Tuple[torch.Tensor, PagedKVCache]:
        # 1. Write the new K/V into the paged pool. The cache descriptor
        #    owns the scatter logic.
        cache.write_kv_chunk(k, v, offset=cache.cache_seqlens)

        # 2. Relative-position bias.  pos_emb: (B_pos, T_kv_max, n_feat)
        #    with T_kv_max == host_seqlen_max + T_q.  ``B_pos`` is 1 when every
        #    stream's keys start at the same position (the encoder's
        #    ``shared_positions``), else one table per stream.
        n_batch_pos = pos_emb.size(0)
        T_kv_max = pos_emb.size(1)
        p = self.linear_pos(pos_emb).view(n_batch_pos, T_kv_max, self.h, self.d_k)

        # pos_bias_{u,v}: (H, d_k) → (H, 1, d_k) broadcasts over T_q without
        # round-tripping q through a (B, T_q, H, d_k) layout.
        q_with_bias_u = q + self.pos_bias_u.unsqueeze(1)  # (B, H, T_q, d_k)

        # 3. The fmha kernel reads paged K/V directly via the block table
        #    and enforces the per-stream length mask from ``cache_seqlens``
        #    (no host-side pad_bias add).  ``attn_bias`` is the pre-scaled
        #    Transformer-XL ``matrix_bd``; ``oasr.fmha`` rounds it up to the
        #    CuTeDSL kernel's CTA tile when that lane serves the call.
        scale = 1.0 / math.sqrt(self.d_k)
        if n_batch_pos == 1:
            # One table for the batch: a per-head GEMM over all B * T_q query
            # rows, no copy of the table per stream (``_shared_table_scores``).
            # A shape branch, so a graph and the eager path take the same one.
            combined_bias = _shared_table_scores(q, self.pos_bias_v, p[0], scale)
        else:
            q_with_bias_v = q + self.pos_bias_v.unsqueeze(1)
            matrix_bd = torch.matmul(q_with_bias_v, p.permute(0, 2, 3, 1))  # (B, H, T_q, T_kv)
            combined_bias = matrix_bd * scale
        # (B,) on GPU; computed once per forward by an encoder that shares it.
        total_kv_lens = cache.key_lens if cache.key_lens is not None else cache.cache_seqlens + T_q

        # Local import to avoid a circular import oasr->layers->attention.
        from oasr.functionals.attention import fmha

        # Written in the (B, T_q, H, d_k) order the output projection reads,
        # so the head merge below is a view rather than a copy of the block.
        merged = torch.empty((B, T_q, self.h, self.d_k), dtype=q.dtype, device=q.device)
        fmha(
            q_with_bias_u,
            cache.k_cache,
            cache.v_cache,
            softmax_scale=scale,
            attn_bias=combined_bias,
            cache_seqlens=total_kv_lens,
            block_table=cache.block_table,
            out=merged.transpose(1, 2),
        )

        # 4. Output projection.
        return self.linear_out(merged.view(B, T_q, self.h * self.d_k)), cache

    def _forward_offline(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
        pos_emb: torch.Tensor,
        B: int,
        T_q: int,
        key_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        """Full-sequence attention with padding bias and rel-pos bias."""
        n_batch_pos = pos_emb.size(0)
        T_pos = pos_emb.size(1)
        p = self.linear_pos(pos_emb).view(n_batch_pos, T_pos, self.h, self.d_k)

        q_with_bias_u = q + self.pos_bias_u.unsqueeze(1)  # (B, H, T_q, d_k)

        # The bias is built `_BIAS_ROW_ALIGN` columns wide at a time: a row of
        # an odd width starts on an odd 2-byte boundary every other row, and
        # the fused kernels then read it element by element instead of in
        # pairs -- measured 3.2x slower on H100 at T = 249 than at T = 248, for
        # what is half of all offline lengths.  The padded columns hold
        # `p`'s zero rows, past every key the kernel attends to, and `fmha`
        # accepts a bias wider than `T_k`.
        T_bias = -(-T_pos // _BIAS_ROW_ALIGN) * _BIAS_ROW_ALIGN
        if T_bias != T_pos:
            p = F.pad(p, (0, 0, 0, 0, 0, T_bias - T_pos))

        scale = 1.0 / math.sqrt(self.d_k)
        if key_lengths is not None and n_batch_pos == 1:
            # The padding is a length, so the kernel masks it and the bias is
            # the scaled ``matrix_bd`` alone: one elementwise pass over the
            # (B, H, T_q, T_bias) block instead of two (``+ mask``, ``* scale``).
            combined_bias = _shared_table_scores(q, self.pos_bias_v, p[0], scale)
            seqlens: Optional[torch.Tensor] = key_lengths
        else:
            q_with_bias_v = q + self.pos_bias_v.unsqueeze(1)
            matrix_bd = torch.matmul(q_with_bias_v, p.permute(0, 2, 3, 1))  # (B, H, T_q, T_bias)
            if mask.numel() > 0:
                if T_bias != T_pos and mask.size(-1) == T_pos:
                    mask = F.pad(mask, (0, T_bias - T_pos))
                combined_bias = (matrix_bd + mask.unsqueeze(1)) * scale
            else:
                combined_bias = matrix_bd * scale
            seqlens = None

        # GQA broadcast happens inside fmha (kernel handles head fan-out),
        # so we pass k/v unexpanded.
        # Local import to avoid a circular import via oasr -> layers -> attention.
        from oasr.functionals.attention import fmha

        # Written in the (B, T_q, H, d_k) order the output projection reads,
        # so the head merge below is a view rather than a copy of the block.
        merged = torch.empty((B, T_q, self.h, self.d_k), dtype=q.dtype, device=q.device)
        fmha(
            q_with_bias_u,
            k,
            v,
            softmax_scale=scale,
            attn_bias=combined_bias,
            cache_seqlens=seqlens,
            out=merged.transpose(1, 2),
        )
        return self.linear_out(merged.view(B, T_q, self.h * self.d_k)), None

    def _forward_offline_folded(
        self,
        qkv: torch.Tensor,
        pos_emb: torch.Tensor,
        B: int,
        T: int,
        key_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        """Offline attention with the rel-pos term folded into the keys.

        WeNet's score has no ``rel_shift``, so the position row ``p_j`` belongs
        to the *key*, and

            ``(q + u) . k_j + (q + v) . p_j = (q + u) . (k_j + p_j) + (v - u) . p_j``

        The first term is attention over the keys ``k_j + p_j``; the second
        depends on the key's position and the weights alone -- one bias row
        per head, broadcast over the query rows.  So nothing ``T x T`` is built:
        no ``matrix_bd`` GEMM, and the kernel reads one bias row per K tile
        instead of a ``(B, H, T, T)`` block.  The same scores as
        :meth:`_forward_offline`, rounded differently: ``k_j + p_j`` is rounded
        to the served dtype once, where that path rounds the ``matrix_bd`` term.

        Needs one table for the batch (``pos_emb`` of batch one), a key head
        per query head (``p_j`` has ``n_head`` heads), and the padding as
        ``key_lengths``; :meth:`forward` sends anything else to
        :meth:`_forward_offline`.
        """
        from oasr.functionals.attention import fmha

        H, D = self.h, self.d_k
        HD = H * D
        scale = 1.0 / math.sqrt(D)
        tables = self._fold_tables(pos_emb, T)
        if tables is None:
            tables = self._fold_rows(pos_emb[:, :T], T)
        addend, key_bias = tables[0][:T], tables[1][:, :T]

        # One pass over the projection's q and k columns: ``q + u`` and ``k + p_t``.
        qk = torch.add(qkv[..., : 2 * HD], addend)  # (B, T, 2 * HD)
        q_u = qk[..., :HD].view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k_p = qk[..., HD:].view(B, T, H, D).transpose(1, 2)
        v = qkv[..., 2 * HD :].view(B, T, H, D).transpose(1, 2)
        bias = key_bias.view(1, H, 1, T).expand(B, H, T, T)

        # Written in the (B, T, H, d_k) order the output projection reads,
        # so the head merge below is a view rather than a copy of the block.
        merged = torch.empty((B, T, H, D), dtype=qkv.dtype, device=qkv.device)
        fmha(
            q_u,
            k_p,
            v,
            softmax_scale=scale,
            attn_bias=bias,
            cache_seqlens=key_lengths,
            out=merged.transpose(1, 2),
        )
        return self.linear_out(merged.view(B, T, HD)), None

    def _fold_rows(self, positions: torch.Tensor, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """The weights-only half of the fold for ``rows`` positions ``(1, rows, n_feat)``.

        ``[u | p_t]``, added to the projection's q and k columns, and the key
        bias ``(v - u) . p_t * scale`` -- a post-scale logit like any
        ``attn_bias`` -- as ``(H, rows)`` rows `_BIAS_ROW_ALIGN` columns apart,
        so the kernel reads them in pairs whatever ``rows`` is.
        """
        H, D = self.h, self.d_k
        HD = H * D
        p = self.linear_pos(positions).view(rows, HD)
        addend = torch.cat((self.pos_bias_u.reshape(1, HD).expand(rows, HD), p), dim=1)
        w = (self.pos_bias_v - self.pos_bias_u).mul(1.0 / math.sqrt(D)).unsqueeze(-1)
        key_bias = torch.bmm(p.view(rows, H, D).transpose(0, 1), w).view(H, rows)
        padded = -(-rows // _BIAS_ROW_ALIGN) * _BIAS_ROW_ALIGN
        if padded != rows:
            key_bias = F.pad(key_bias, (0, padded - rows))
        return addend, key_bias

    def _fold_tables(
        self, pos_emb: torch.Tensor, T: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The cached fold rows (:meth:`bind_position_table`), or ``None``: fold per call.

        Served when ``pos_emb`` is the bound table's first ``T`` rows, ``T`` is
        within the cached ones, and nothing is being differentiated (the cache
        carries no graph back to the weights).  A build cannot happen inside a
        CUDA-graph capture -- the rows would be computed only when the graph
        replays -- so one there raises: an eager forward must come first, as a
        capture's warm-up does.
        """
        if self._position_table is None or torch.is_grad_enabled():
            return None
        pe = self._position_table()
        if (
            not isinstance(pe, torch.Tensor)
            or pos_emb.device != pe.device
            or pos_emb.dtype != pe.dtype
            or pos_emb.data_ptr() != pe.data_ptr()
            or pos_emb.stride() != pe.stride()
        ):
            return None
        rows = min(_FOLD_TABLE_ROWS, pe.size(1))
        if T > rows:
            return None
        key = (rows, _identity(pe)) + tuple(
            _identity(t)
            for t in (
                self.pos_bias_u,
                self.pos_bias_v,
                *self.linear_pos.parameters(),
                *self.linear_pos.buffers(),
            )
        )
        cache = self._fold_cache
        if cache is None or cache.key != key:
            if pe.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "RelPositionMultiHeadedAttention: the folded rel-pos rows are built "
                    "outside a CUDA-graph capture; run one eager forward before capturing"
                )
            with torch.no_grad():
                addend, key_bias = self._fold_rows(pe[:, :rows], rows)
            if cache is not None:
                self._retired_fold_caches.append(cache)
            cache = self._fold_cache = _FoldTables(key, addend, key_bias)
        return cache.addend, cache.key_bias

    def _forward_packed(
        self,
        qkv: torch.Tensor,
        pos_emb: torch.Tensor,
        layout: "PackedLayout",
    ) -> Tuple[torch.Tensor, None]:
        """Gapless varlen packed self-attention (sequence packing).

        ``qkv`` is the *fused* projection ``(1, T_total, Dq+Dk+Dv)`` over the
        gapless packed row.  ``q_u``/``k``/``v`` are reshaped to packed
        ``(T_total, heads, d_k)`` and fed straight to the cute varlen kernel,
        which restricts each query to its own ``cu_seqlens`` segment — zero
        attention padding.  Only the block-diagonal rel-pos bias is assembled
        host-side: a batched per-segment matmul against ``pos_emb[:, :T_max_seg]``
        then one gather (via ``layout.bias_gather_idx`` / ``bias_offsets``) into
        the flat packed buffer.  On non-cute archs ``fmha_varlen`` falls back to
        the per-segment SDPA reference.  Bit-exact to ``B=1`` inference.
        """
        assert qkv.size(0) == 1, "packed attention expects a single packed row (B=1)"
        from oasr.functionals.attention import fmha_varlen

        scale = 1.0 / math.sqrt(self.d_k)
        S, Tm = layout.num_segs, layout.max_seg_len
        T_total = qkv.size(1)

        q, k, v = qkv.split(self._qkv_split, dim=-1)
        q = q.view(1, T_total, self.h, self.d_k).transpose(1, 2)  # (1, H,    T_total, D)
        k = k.view(1, T_total, self.h_kv, self.d_k).transpose(1, 2)
        v = v.view(1, T_total, self.h_kv, self.d_k).transpose(1, 2)

        # Packed (T_total, heads, d_k) — fed to the varlen kernel directly.
        q_u = (q + self.pos_bias_u.unsqueeze(1)).squeeze(0).transpose(0, 1)
        k_p = k.squeeze(0).transpose(0, 1).contiguous()
        v_p = v.squeeze(0).transpose(0, 1).contiguous()

        # Packed block-diagonal rel-pos bias: batched per-segment matmul then
        # gather each segment's valid (H, T_s, T_s) block into the flat buffer.
        q_v = q + self.pos_bias_v.unsqueeze(1)  # (1, H, T_total, d_k)
        q_v_b = q_v.new_zeros(S * Tm, self.h * self.d_k)
        q_v_b.index_copy_(
            0,
            layout.conv_batched_idx,
            q_v.squeeze(0).transpose(0, 1).reshape(T_total, self.h * self.d_k),
        )
        q_v_b = q_v_b.view(S, Tm, self.h, self.d_k).permute(0, 2, 1, 3)
        p = self.linear_pos(pos_emb[:, :Tm, :]).view(1, Tm, self.h, self.d_k)
        matrix_bd = torch.matmul(q_v_b, p.permute(0, 2, 3, 1)) * scale  # (S,H,Tm,Tm)
        packed_bias = matrix_bd.reshape(-1).index_select(0, layout.bias_gather_idx)

        out = fmha_varlen(
            q_u.contiguous(),
            k_p,
            v_p,
            softmax_scale=scale,
            cu_seqlens_q=layout.cu_seqlens,
            cu_seqlens_k=layout.cu_seqlens,
            max_seqlen_q=Tm,
            max_seqlen_k=Tm,
            attn_bias=packed_bias,
            bias_offsets=layout.bias_offsets,
        )  # (T_total, H, d_k)

        out = out.reshape(T_total, self.h * self.d_k).unsqueeze(0)
        return self.linear_out(out), None


__all__ = [
    "RelPositionMultiHeadedAttention",
]
