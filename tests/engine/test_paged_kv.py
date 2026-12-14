# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``PagedKVCache.write_kv_chunk``'s scatter path: a shared index, strided values."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from oasr.cache.paged_kv import PagedKVCache, flat_write_index

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

B, T, H, D, BLOCK, BLOCKS = 3, 5, 2, 8, 4, 16


def _cache(device, dtype):
    gen = torch.Generator().manual_seed(3)
    # Each row owns distinct physical pages, out of order, so a wrong page or a
    # wrong offset within one lands somewhere a comparison sees.
    table = torch.randperm(BLOCKS, generator=gen)[: B * 4].view(B, 4).to(torch.int32)
    return PagedKVCache(
        k_cache=torch.zeros(BLOCKS, BLOCK, H, D, dtype=dtype, device=device),
        v_cache=torch.zeros(BLOCKS, BLOCK, H, D, dtype=dtype, device=device),
        block_table=table.to(device),
        # Offsets that start mid-page and cross a page boundary.
        cache_seqlens=torch.tensor([0, 3, 6], dtype=torch.int32, device=device),
        block_size=BLOCK,
    )


def _fused_kv(device, dtype):
    """K and V as an attention layer hands them over: head-first views of one QKV."""
    qkv = torch.randn(B, T, 3, H, D, generator=torch.Generator().manual_seed(9)).to(device, dtype)
    return qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)  # (B, H, T, D) views


def _reference(cache, k, v):
    """Frame by frame, through the block table."""
    k_ref, v_ref = cache.k_cache.clone(), cache.v_cache.clone()
    for b in range(B):
        for t in range(T):
            pos = int(cache.cache_seqlens[b]) + t
            page = int(cache.block_table[b, pos // BLOCK])
            k_ref[page, pos % BLOCK] = k[b, :, t]
            v_ref[page, pos % BLOCK] = v[b, :, t]
    return k_ref, v_ref


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shared", [False, True], ids=["own_index", "shared_index"])
def test_strided_values_land_frame_by_frame(device, dtype, shared):
    """The scatter reads K/V through their strides: no copy, same placement."""
    if device == "cpu" and dtype is torch.float16:
        pytest.skip("half index_put on CPU is not a served path")
    cache = _cache(device, dtype)
    k, v = _fused_kv(device, dtype)
    assert not k.transpose(1, 2).is_contiguous()  # the case the copy used to cover
    want_k, want_v = _reference(cache, k, v)
    if shared:
        index = flat_write_index(cache.block_table, cache.cache_seqlens, T, BLOCK)
        cache = dataclasses.replace(cache, write_index=index)
    cache.write_kv_chunk(k, v, offset=cache.cache_seqlens)
    assert torch.equal(cache.k_cache, want_k)
    assert torch.equal(cache.v_cache, want_v)


@pytest.mark.parametrize("device", DEVICES)
def test_the_index_is_taken_only_for_a_write_at_cache_seqlens(device):
    """Another offset tensor -- even one holding the same values -- recomputes."""
    cache = _cache(device, torch.float32)
    k, v = _fused_kv(device, torch.float32)
    # Deliberately wrong for every row: were it used, nothing would land right.
    bogus = torch.zeros(B * T, dtype=torch.long, device=device)
    cache = dataclasses.replace(cache, write_index=bogus)
    want_k, _ = _reference(cache, k, v)
    cache.write_kv_chunk(k, v, offset=cache.cache_seqlens.clone())
    assert torch.equal(cache.k_cache, want_k)


@pytest.mark.parametrize("device", DEVICES)
def test_an_index_for_another_chunk_width_is_refused(device):
    cache = _cache(device, torch.float32)
    k, v = _fused_kv(device, torch.float32)
    index = flat_write_index(cache.block_table, cache.cache_seqlens, T - 1, BLOCK)
    cache = dataclasses.replace(cache, write_index=index)
    with pytest.raises(ValueError, match="write_index covers"):
        cache.write_kv_chunk(k, v, offset=cache.cache_seqlens)
