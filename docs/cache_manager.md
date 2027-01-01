# Cache Manager

The cache subsystem (`oasr/cache/`) manages all per-stream GPU state required
for chunk-by-chunk Conformer inference: paged attention KV cache, fixed-size
CNN left-context cache, and per-stream CTC decoder state. It is the
foundation that lets the engine run many concurrent streaming requests on a
single shared GPU memory pool without tearing down or re-allocating buffers
between chunks. The fixed-extent state of the other streaming encoders and the
decoder KV of the autoregressive families live here too (§10).

## 1. Purpose and Responsibilities

The cache manager exists to:

1. **Pre-allocate** all GPU memory needed for streaming KV-cache up front,
   avoiding per-chunk `cudaMalloc` calls.
2. **Page** the attention KV cache so that a fixed pool of physical blocks
   can be shared across many concurrent streams (vLLM-style).
3. **Track per-stream state** (logical block lists, frame counters,
   `block_table` / `cache_seqlens` rows for paged attention) and keep it
   in sync with what the model writes into the pool.
4. **Evict** old context once a stream exceeds its left-context window.
5. **Pool** lightweight CTC decoder states so allocating a new stream does
   not require a fresh GPU buffer.
6. **Expose a single per-stream handle** (`StreamContext`) so a caller
   can interact with a stream's caches without juggling stream IDs.

## 2. High-Level Architecture

```
              ┌────────────────────────────┐          ┌──────────────────────┐
              │        CacheConfig         │          │   GpuDecoderConfig   │
              │   (one shared dataclass)   │          │  (beam, blank, ...)  │
              └─────────────┬──────────────┘          └──────────┬───────────┘
                ┌───────────┴───────────┐                        │
                ▼                       ▼                        ▼
     ┌─────────────────────┐  ┌────────────────────┐  ┌──────────────────────┐
     │      BlockPool      │  │  CnnCacheManager   │  │ CtcStateCacheManager │
     │  (shared K/V pool)  │  │  (a row per slot)  │  │  (1 decoder + pool)  │
     └──────────┬──────────┘  └─────────┬──────────┘  └──────────┬───────────┘
                ▼                       │                        │
     ┌─────────────────────┐            │                        │
     │AttentionCacheManager│            │                        │
     │   (block table and  │            │                        │
     │seqlens rows by slot)│            │                        │
     └──────────┬──────────┘            │                        │
                └───────────────────────┼────────────────────────┘
                                        ▼
                               ┌──────────────────┐
                               │  StreamContext   │
                               │  (one per req)   │
                               └──────────────────┘
```

`BlockPool` is the only object holding the large preallocated K and V
tensors. `AttentionCacheManager` consumes block IDs from it; `CnnCacheManager`
owns one small buffer of its own, with a row per stream slot (the engine builds
its generic form, a `SlotStateCache` that also holds whatever else the encoder
declares, §10.1); `CtcStateCacheManager`
delegates to a single shared `GpuStreamingDecoder` engine and pools per-stream
`StreamState` objects. `StreamContext` is a thin facade that bundles a
`stream_id` with the managers. The CTC one is optional: the engine passes the
two encoder caches, and its CTC decode strategy owns the `CtcStateCacheManager`.

## 3. Internal Structure and Key Classes

| File | Class / Type | Responsibility |
|------|--------------|----------------|
| `types.py` | `CacheConfig` | Master configuration dataclass (layers, heads, dims, chunk size, block size, pool capacity, dtype, device) and derived helpers (`max_logical_blocks`, `blocks_per_stream`, `cnn_cache_frames`). |
| `block_pool.py` | `BlockPool` | Two large GPU tensors (`_k_pool`, `_v_pool`) of shape `(num_layers, max_num_blocks, block_size_frames, n_kv_head, head_dim)` plus a thread-safe free list of physical block IDs. |
| `attention_cache.py` | `AttentionCacheManager`, `_StreamKVState` | Per-stream logical-to-physical block mapping, held in two persistent tensors (`block_table`, `cache_seqlens`) with a row per stream slot; advances one stream (`prepare_chunk` + `commit_chunk_paged`) or a whole cohort (`prepare_chunks_batched` + `commit_chunks_paged_batched`); handles eviction. |
| `paged_kv.py` | `PagedKVCache` | One layer's K/V pool views plus the shared paging tensors; the attention layer writes a chunk's K/V into the pool through `write_kv_chunk`. |
| `state.py` | `StreamStateSpec`, `SlotTensor`, `SlotStateCache` | Fixed-extent state, declared per tensor and addressed by stream slot (§10.1). |
| `cnn_cache.py` | `CnnCacheManager` | The convolution cache as a single-spec `SlotStateCache`: one tensor of shape `(num_layers, max_batch_size, kernel_size - 1, hidden_dim)`, a stream's rows overwritten in place each chunk (no paging needed — fixed size per stream). |
| `slot_cnn.py` | `SlotCnnCache` | Alias of `SlotTensor`: the name the convolution cache's descriptor has in the chunk forwards. |
| `slot_pool.py` | `StreamSlotPool` | Hands out the slot ids `[0, max_batch_size)`. |
| `ctc_state.py` | `CtcStateCacheManager` | Single shared `GpuStreamingDecoder` plus a pool of `StreamState` objects; exposes a `StreamHandle` per call site so callers see the same API as a stand-alone decoder. |
| `stream.py` | `StreamContext` | Per-request facade that ties the managers together using a single `stream_id`. |
| `decoder_kv.py` | `DecoderKVCacheManager` | The pages an autoregressive decoder's rows hold in a `BlockPool` of their own: admission, growth, swap to host memory (§10). |
| `decoder_state.py` | `DecoderKv`, `PagedDecoderKv` | The per-row decoder KV a decode group carries, on dense buffers or on those pages (§10). |
| `recurrent_state.py` | `RecurrentStateCache`, `RecurrentContinuousBatcher` | LSTM/RNN `h` / `c` by stream slot, for `LSTM.step` / `RNN.step`, and a batcher that advances the active rows one timestep at a time. No engine path uses them. |

### `CacheConfig` highlights

```python
@dataclass
class CacheConfig:
    num_layers: int = 12
    n_kv_head: int = 4
    head_dim: int = 64
    hidden_dim: int = 256
    kernel_size: int = 15           # depthwise conv kernel
    chunk_size: int = 16            # encoder output frames per chunk
    num_left_chunks: int = -1       # -1 = unlimited history
    recycle_streaming_history: bool = False  # evict at the ceiling, don't end the stream
    stream_states: tuple = ()       # fixed-extent states beyond the conv cache (§10.1)
    prefill_kv_window: bool = False  # hand out the whole window at admission (§10.2)
    block_size_frames: int = 16     # frames per physical block
    max_num_blocks: int = 1024      # total pool size
    max_batch_size: int = 32        # stream slots
    max_blocks_per_seq: int = 512   # block_table capacity per stream
    device: torch.device = ...
    dtype:  torch.dtype  = torch.bfloat16
```

Derived properties of interest:

- `cnn_cache_frames → kernel_size - 1` — left-context frames stored by the
  causal depthwise conv per layer.
- `max_logical_blocks → ceil(chunk_size * num_left_chunks / block_size_frames)`
  or `None` when history is unlimited (`blocks_per_stream` when it is recycled,
  `recycle_streaming_history=True`).  The cap counts the chunk being
  forwarded: eviction runs before its page is allocated, so a forward attends to
  `max_logical_blocks - 1` pages of history plus its own.  That is why
  `EngineConfig.streaming_cache_geometry` builds this config with
  `num_left_chunks + 1` (the engine knob counts *past* chunks) and pages by
  `min(block_size_frames, chunk_size)` -- one page per chunk, since a wider
  page is half-written when the next is allocated and eviction would then
  retain pages nothing wrote.
- `blocks_per_stream` — how many logical blocks one stream may hold before it is
  **at capacity**: `max_logical_blocks` when eviction is on, else
  `min(max_blocks_per_seq, max_num_blocks // max_batch_size)`.
- `max_stream_frames → blocks_per_stream * block_size_frames` — the encoder-frame
  ceiling per stream.

With eviction enabled (`num_left_chunks ≥ 0`) memory is bounded by construction:
size the pool so `max_num_blocks ≥ max_batch_size * max_logical_blocks`.  It
needs no headroom beyond that, because a stream gives its oldest block back
before it takes the next one.  Or don't
size it at all: `EngineConfig.max_num_blocks=None` derives the block count from
free VRAM at engine construction and, with eviction on, reduces to *checking*
that the retained history fits (see [engine.md §6.1](engine.md#61-vram-aware-capacity-sizing)).

**With unlimited history (`num_left_chunks = -1`, the default) eviction is off,
so every stream has a finite ceiling** — `max_stream_frames`, logged at INFO when
the config is built (at the shipped defaults, on a card whose free VRAM holds the
whole pool: 512 blocks = 8192 encoder frames ≈ 328 s of audio at 4× subsampling).
A stream that reaches it is **finalized
cleanly** with the transcript decoded so far and `finish_reason="length"`:
`AttentionCacheManager.at_capacity(stream_id)` is consulted by the streaming
backend *before* it dispatches a chunk, so the allocator does not raise
`BlockPool exhausted` from inside the encoder forward. The ceiling is
`ASREngine.max_stream_seconds`, in seconds of audio, and the final output's
`audio_read` is where the stream stopped: what was fed past that place can be sent
in a new stream, which is what `/v1/realtime` does. To lift the ceiling, raise the
one of `max_blocks_per_seq` and `max_num_blocks` that sets
`blocks_per_stream`. To keep a stream running instead of ending it, set
`num_left_chunks` to bound history by eviction, or
`recycle_streaming_history=True` to evict only once the ceiling is reached.

`CacheConfig.__post_init__` rejects four configurations outright:

- `prefill_kv_window=True` with `num_left_chunks < 0` — unlimited history has no
  window to prefill.
- `chunk_size > block_size_frames` — one block is allocated per chunk, so a wider
  chunk would spill into the next logical block, which `PagedKVCache`'s two-block
  write path reads as the *following* chunk's page (silent KV corruption).
- `max_blocks_per_seq < max_logical_blocks` — the block table cannot address the
  history the config asks for.
- `max_num_blocks < max_batch_size * blocks_per_stream` with `num_left_chunks ≥ 0`
  — eviction turns the per-stream capacity check off, so the pool must hold every
  stream's retained history.

## 4. Core Algorithms and Workflows

### 4.1 Paged KV-cache lifecycle (per stream)

Two persistent `int32` tensors, `block_table` `(max_batch_size,
max_blocks_per_seq)` and `cache_seqlens` `(max_batch_size,)`, hold a row per
stream slot. A stream's rows are zeroed when it is admitted. For each new chunk:

```
prepare_chunks_batched(stream_ids):             # before the forward
    if max_logical_blocks is not None:          # bounded history
        evict each stream down to max_logical_blocks - 1 blocks
    block_ids = pool.allocate(len(stream_ids))
    for state, block_id in zip(states, block_ids):
        state.logical_blocks.append(block_id)
    block_table[slots, logical_idx] = block_ids # one scatter

# The attention layer writes K/V into the pool through PagedKVCache.write_kv_chunk.

commit_chunks_paged_batched(stream_ids, chunk_frames):
    for state in states:
        state.num_committed_frames += chunk_frames
    cache_seqlens[slots] += chunk_frames        # one scatter
    while a stream holds more than max_logical_blocks blocks:   # bounded history
        pool.free([state.logical_blocks.pop(0)])
        # shift its block_table row left by one column
        # num_committed_frames = cache_seqlens = len(logical_blocks) * block_size
```

`prepare_chunk(stream_id)` and `commit_chunk_paged(stream_id, chunk_frames)` do
the same for one stream, except that `prepare_chunk` does not evict first.

Key invariants:

- The model never sees a physical block ID — it walks the stream's
  `block_table` row, indexed by logical block.
- `cache_seqlens[slot]` is *the* source of truth for paged attention; the
  manager keeps it consistent across commit and eviction.
- Eviction is left-shift, preserving FIFO order. With bounded history a chunk
  attends to the most recent `EngineConfig.num_left_chunks` chunks and itself.

### 4.2 Batched paged forward path

`AttentionCacheManager.prepare_chunks_batched(stream_ids)` performs a
single `BlockPool.allocate(B)` call, then writes the resulting block IDs
into the streams' `block_table` rows with one scatter. The paged streaming
backend (`PagedStreamingBackend._forward_batched_paged`) then selects the active
slots' rows (`get_batched_paged_caches(slot_ids)`) into
batched `(B, max_blocks_per_seq)` and `(B,)` tensors and passes the encoder one
`PagedKVCache` per layer that all `B` streams share. A captured graph does the
same selection into buffers of its own.

This is the most performance-critical path: it amortises ~`num_layers` ×
several kernel launches across all in-flight streams.

### 4.3 CNN cache update

CNN cache is fixed-size per stream and overwritten in place every chunk:

```
allocate_stream(sid, slot_id):
    buffer[:, slot_id] = 0   # (num_layers, max_batch_size, cnn_cache_frames, hidden_dim)

# in the encoder's chunk forward, through the SlotCnnCache descriptor
left_context = cnn_cache.gather()     # (num_layers, B, cnn_cache_frames, hidden_dim)
cnn_cache.scatter(new_tails)          # in-place, once per chunk for all layers
```

### 4.4 CTC state pooling

```
allocate_stream(sid, batch, vocab_size):
    if pool not empty:
        state = pool.pop()
        decoder.reset_state(state, batch, vocab_size)
    else:
        state = decoder.create_state(batch, vocab_size)
    states[sid] = state

free_stream(sid):
    pool.append(states.pop(sid))   # state's GPU buffer is NOT freed
```

`StreamHandle(decoder, state)` lets the caller treat the (decoder, state)
pair as a single object whose `decode_chunk` / `finalize_stream` /
`step` / `config` mirror the stand-alone `GpuStreamingDecoder` API.

## 5. Data Flow and Component Interaction

```
                ┌───────────────── Caller (one stream) ─────────────────┐
                │                                                       │
                │    1. attention.prepare_chunk(sid)                    │
                │    2. att_caches = attention.get_paged_caches(sid)    │
                │    3. cnn_cache  = cnn.views(slot_ids)["conv"]        │
                │    4. log_probs  = model.forward_chunk_paged(         │
                │            xs, offset, att_caches, cnn_cache, ...)    │
                │    5. attention.commit_chunk_paged(sid, frames)       │
                │    6. ctc.get_decoder(sid).decode_chunk(log_probs)    │
                │                                                       │
                └───────────────────────────────────────────────────────┘
                           ▲           ▲                ▲           ▲
                           │           │                │           │
                           │ allocate  │ get_kv_view    │ blocks    │ pool/restore
                           ▼           │                ▼           │
                     ┌──────────────────────────┐  ┌─────────────────────┐
                     │       BlockPool          │  │ GpuStreamingDecoder │
                     │  K/V tensors + freelist  │  │    + StreamState    │
                     └──────────────────────────┘  └─────────────────────┘
```

`StreamContext` wraps these calls for one stream as `prepare_chunk()` /
`get_att_caches()` / `get_cnn_cache()` / `commit_chunk_paged()` /
`get_decoder()`. The engine makes the same calls for a whole cohort through the
managers' batched methods (§4.2) and uses the context only to free the stream.

## 6. Configuration Options

`EngineConfig.build_cache_config(cache_spec)` derives `CacheConfig` from
the loaded model's `CacheSpec` (`model.cache_spec`). The fields you typically
tune:

| Field | Default | When to change |
|-------|---------|----------------|
| `chunk_size` | 16 | Must match training. Longer chunk = higher accuracy, higher per-chunk latency. |
| `num_left_chunks` | -1 | -1 is unlimited; set to a positive value (e.g. 4) to bound memory in long-running streams. Ignored, with a warning, for an encoder that declares a trained attention window (§10.2). |
| `block_size_frames` | 16 | An upper bound on the page: the pool pages by `min(block_size_frames, chunk_size)`, one block per chunk, and rejects a value below `chunk_size` (§3). With a trained attention window it always pages by `chunk_size`. |
| `max_num_blocks` | `None` in `EngineConfig` | Pool capacity. `EngineConfig` derives it from free VRAM by default, capped at `max_batch_size × max_blocks_per_seq`. With bounded history an explicit value must cover `max_batch_size × max_logical_blocks`, or the config is rejected; with unlimited history each stream is capped at `max_num_blocks // max_batch_size` blocks. |
| `max_blocks_per_seq` | 512 | Width of the per-stream `block_table`. Must be ≥ `max_logical_blocks`. |
| `dtype` | `bfloat16` | `float16` takes the same memory with a narrower range. The K/V pool is the dominant memory consumer. |

Pool memory in bytes:

```
2 (K and V) × num_layers × max_num_blocks × block_size_frames
            × n_kv_head × head_dim × bytes_per_element(dtype)
```

For a default Conformer (`num_layers=12, n_kv_head=4, head_dim=64,
block_size=16`) with FP16 this is 192 KiB per block: **384 MiB** for 2048 blocks,
and **3 GiB** for the 16384 a derived pool reaches at `max_batch_size=32` (the
block-table ceiling, `32 × 512`).  `oasr.engine.memory.bytes_per_kv_block` is the same
arithmetic in code, and `tests/engine/test_memory.py` pins it against a real
`BlockPool` allocation — the formula and the allocator must not drift.

## 7. Usage Examples

### 7.1 Full streaming loop (paged mode)

```python
from oasr import GpuDecoderConfig
from oasr.cache import (
    CacheConfig, BlockPool,
    AttentionCacheManager, CnnCacheManager, CtcStateCacheManager,
    StreamContext,
)

cfg = CacheConfig(num_layers=12, n_kv_head=4, head_dim=64, hidden_dim=256,
                  kernel_size=15, chunk_size=16, num_left_chunks=4,
                  block_size_frames=16, max_num_blocks=2048)

pool    = BlockPool(cfg)
att_mgr = AttentionCacheManager(pool, cfg)
cnn_mgr = CnnCacheManager(cfg)
ctc_mgr = CtcStateCacheManager(GpuDecoderConfig(beam_size=10))

sid, slot_id = 42, 0                          # slot ids come from a StreamSlotPool
att_mgr.allocate_stream(sid, slot_id)
cnn_mgr.allocate_stream(sid, slot_id)
ctc_mgr.allocate_stream(sid, batch=1, vocab_size=5000)
ctx = StreamContext(sid, att_mgr, cnn_mgr, ctc_mgr)

offset = 0
for chunk in audio_chunks:                    # produced by feature extractor
    ctx.prepare_chunk()
    att_caches = ctx.get_att_caches()         # List[PagedKVCache]
    cnn_cache  = ctx.get_cnn_cache()
    # cache_t1 is the history the stream *holds*, not its offset: with
    # num_left_chunks=4 the offset grows forever while the cache does not.
    log_probs = model.forward_chunk_paged(
        chunk, offset, att_caches, cnn_cache,
        cache_t1=att_mgr.cached_frames([sid]))
    ctx.commit_chunk_paged(log_probs.size(1))
    ctx.get_decoder().decode_chunk(log_probs)
    offset += log_probs.size(1)

result = ctx.get_decoder().finalize_stream()
ctx.free()
```

### 7.2 Batched paged forward (multi-stream, single encoder call)

```python
from oasr.utils.staging import to_device

# All B streams have a full window ready; their offsets may differ.
sids = [req.stream_id for req in group]
att_mgr.prepare_chunks_batched(sids)

slot_ids = to_device([att_mgr.slot_of(sid) for sid in sids], dtype=torch.long, device=device)
offsets  = to_device([req.offset for req in group], dtype=torch.int32, device=device)

# One PagedKVCache per layer, over the selected rows of the persistent tensors.
batched_caches, _, _ = att_mgr.get_batched_paged_caches(slot_ids)
cnn_cache = cnn_mgr.views(slot_ids)["conv"]

log_probs = model.forward_chunk_paged(
    xs_stacked, offsets, batched_caches, cnn_cache,
    cache_t1=att_mgr.cached_frames(sids))
att_mgr.commit_chunks_paged_batched(sids, log_probs.size(1))
```

## 8. Error Handling and Edge Cases

| Condition | Where | Behaviour |
|-----------|-------|-----------|
| Pool exhausted (`pool.allocate(n)` with `len(free) < n`) | `BlockPool.allocate` | Raises `RuntimeError` with the requested vs. free count. The engine does not let a chunk get that far: it asks `at_capacity` first and finalizes a stream that is full with `finish_reason="length"`. A stream whose admission cannot get its blocks (§10.2) is failed on its own. There is no preemption of a running stream. |
| Duplicate `allocate_stream(sid)` | All three managers | Raises `ValueError`. The attention and CNN managers also raise it for a `slot_id` that is out of range or in use. |
| Operating on a freed / unknown stream id | All three managers | Raises `KeyError`. |
| `prepare_chunk` not called before `get_paged_caches` / `get_paged_state_views` | `AttentionCacheManager` | Not detected: the row's next entry is still 0, so the chunk's K/V go to physical block 0, whoever holds it. |
| Shape mismatch in `update` | `CnnCacheManager.update` | Raises `ValueError` with both expected and actual shapes. |
| Eviction inside batched forward | `evict_oldest_batched` | Runs before the chunk's block is allocated, and again at commit. It shifts each stream's `block_table` row independently — no cross-stream interaction. |

`BlockPool.allocate` / `free` are guarded by a `threading.Lock`. The streaming
managers are **not** thread-safe internally. The engine calls them under its own
lock, from `step()` and `abort_request()`. An offline engine builds none of them.

## 9. Performance Considerations

1. **Pool over-provisioning.** Allocate enough `max_num_blocks` to cover
   peak concurrent demand. With unlimited history a pool that is too small does
   not raise: it lowers every stream's ceiling, and longer streams end early with
   `finish_reason="length"`. The engine only warns, when an explicit value gives a
   stream fewer than 8 blocks.
   `EngineConfig.max_num_blocks=None` removes the hand-computation: it fills
   what free VRAM allows, capped at what the block table can address.
2. **Avoid `cudaMalloc` in the hot loop.** The pool, `block_table`,
   `cache_seqlens` and the CNN cache are allocated once, when the managers are
   built; admitting a stream only zeroes its rows. CTC states are pooled. Giving
   a stream its next block is a freelist popleft inside
   `BlockPool.allocate`.
3. **Use `prepare_chunks_batched`** when stepping a
   `B`-stream cohort. One pool lock, one CPU-side popleft loop and one
   block-table scatter are substantially cheaper than `B` independent prepares.
4. **Cohort admission** (`EngineConfig.streaming_cohort_admit=True`)
   length-sorts the waiting streams, bounded by `max_wait_time` (see
   [scheduler.md §4.2](scheduler.md)). It does not gate on offsets:
   `_forward_batched_paged` batches streams at any offset.
5. **No chunk gathers a stream's pages.** The attention kernel reads the pool
   through the block table. Only a path that cannot page, such as the SDPA
   reference, copies them into dense K/V first
   (`oasr.functionals.attention.gather_paged_kv`).
6. **One block per chunk** is what the engine builds: the page is
   `min(block_size_frames, chunk_size)` frames, so eviction matches chunk
   granularity.
7. **No Python scalar is written through an index into a persistent tensor.**
   `block_table[slot, i] = block_id` and `block_table[slots_t, kept_t] = 0` both
   lower to a pageable 4-byte host-to-device copy, which waits for everything
   queued on the stream (41.6 ms measured behind queued GEMMs). Admission writes
   a row through one staged copy (`to_device`) and `fill_` on a slice, eviction
   blanks the vacated column from a device scalar (`_zero`). On Nemotron — a
   prefilled window, so five block writes per admission and an eviction every
   step — these were most of the 16 synchronisations per tick.
8. **The padding lane.** `BlockPool(config, scratch_blocks=1)` allocates one
   physical block past `max_num_blocks` that is never on the free list (and that
   `free` rejects), and `AttentionCacheManager(pool, config, pad_lanes=1)` adds
   one slot row past `max_batch_size` whose block table points only at it, at the
   cache length every stream starts with. The paged streaming backend pads a
   cohort up to a captured width with that row (`SlotStateCache` gets the extra
   slot too), so padding rows write K/V and conv state only where no stream will
   ever read. `StreamSlotPool` still hands out `[0, max_batch_size)`, so no
   stream can be bound to the lane. See [engine.md §9.8](engine.md).

## 10. Two storage disciplines, and how to add a cache

Every streaming cache here — and every one an encoder has needed so far — is one
of exactly two things. Knowing which one you are adding is the whole design
decision:

| | extent | addressing | eviction | examples |
|---|---|---|---|---|
| **Fixed, slot-addressed** (`oasr/cache/state.py`) | known when the engine is built; never grows | one persistent tensor per declaration, with the stream's `slot_id` as one of its axes | none — overwritten in place each chunk | convolutional left-context, a subsampling stage's tail, per-layer recurrent state |
| **Growing, block-addressed** (`attention_cache.py`, `decoder_kv.py`) | grows with the stream | shared `BlockPool` + per-stream block table | oldest block first (attention K/V), none (AR decoder K/V) | attention K/V, AR decoder K/V |

`StreamSlotPool` is the shared *addressing* primitive for both: the paged
manager's `block_table` and `cache_seqlens` rows are slot-indexed too.

The **decoder** K/V of the autoregressive families is the second growing kind, on
its own pool with its own policy: it grows one token per step and never evicts,
so `DecoderKVCacheManager` allocates a page as a row crosses a boundary and frees
the whole row when the request finishes. Two consequences follow from having no
eviction. Growth must never find the pool empty — a pool that runs out
mid-generation fails a request that is already half-answered. Either admission
reserves each row's declared ceiling (`can_admit`, `kv_admission="ceiling"`), or
an `overcommit` manager admits a row when its prompt's pages are free and the
strategy, which budgets rows by their expected length, swaps the most recently
admitted row's pages to host memory before any launch that would run the pool
out (`export_slot` / `import_slot`; see
[decoding.md](decoding.md#admission-by-expected-length)). A left-padded row maps
its whole pages of padding to the pool's scratch page (`create(lead=...)`), so it
holds its own prompt, not its batch's longest. And a row's pages are its own, so the repeated-index `select` that
expands a beam grid would alias two slots onto one page;
`PagedDecoderKv.select` refuses, and beam search runs on dense per-group buffers
instead. This pool is what `kv_storage="auto"` (the default) selects for a
decoder that captures its steps — a graph needs addresses that outlive a batch,
and a per-group capacity buffer moves with every prefill. See
[decoding.md](decoding.md#decoder-kv-storage).

An AED's **cross-attention** K/V lives in the same pool as a *fixed-extent*
region: a second slot per row created with `prefill_len` equal to the encoder
window and no growth (`decoder_state.build_cross_kv`), so admission reserves
exactly the pages it maps, and `select` / `merge` treat it like the
self-attention's rows. It is block-addressed although it never grows because it
is read by the same paged attention path as the self-attention, and because the
alternative — a dense tensor per decode group — is the one thing that kept a
Whisper step out of a CUDA graph.

### 10.1 Adding a fixed-extent cache — declare it

`CnnCacheManager` is the single-spec instance of `SlotStateCache`. To add more,
an encoder declares them and reads them back by name; nothing in the cache layer
or the engine changes:

```python
# on the encoder
@property
def streaming_state_specs(self):
    return (
        StreamStateSpec("subsample.0", (kernel - 1, freq_bins, channels), slot_axis=0),
        ...
    )

# in its chunk forward
def forward_chunk_paged(self, xs, offset, att_caches, cnn_cache, att_mask, cache_t1, states):
    view = states["subsample.0"]
    cached = view.gather()            # (B, kernel-1, F, C)
    view.scatter(new_tail)            # in place, no per-chunk allocation
```

Three things carry consequences:

- **`slot_axis` is per spec.** It is why the conv cache keeps its historical
  `(layers, slots, frames, dim)` layout — and therefore its buffer *address*,
  which `GraphedEncoderForward` captures by reference. It is also exactly the
  per-kind batch dimension a Zipformer-style recurrent state needs (§10.4).
- **Allocation zeroes the slot, and that is the initial *value*, not hygiene.**
  A zero left-context is precisely the padding an offline pass applies, so a
  stream's first chunk computes what an offline pass would.
- **`persistent=True` marks a state that describes the request, not the
  audio.** Nemotron's per-stream language-prompt id is the one: the paged
  runtime writes it at admission from `BaseAsrModel.stream_conditioning`
  (`SlotStateCache.fill_slot`, a `fill_` with no host-to-device copy), the chunk
  forward gathers it like any other state (so a captured graph reads each
  replay's rows), and `reset_stream` keeps it. A VAD turn reset rewinds what the
  encoder heard; zeroing the prompt with it would decode the next turn under
  slot 0, which is a language too. A runtime that does not write it is refused
  for such a model at construction (`carries_encoder_conditioning`).

### 10.2 A trained fixed attention window — prefill it

`CacheConfig.prefill_kv_window` hands a stream its whole retained K/V window,
zeroed, at admission. This is for an encoder whose attention span is part of the
trained mask (Nemotron's `sliding_window`) rather than "whatever history fits",
and its purpose is **uniformity**: a Transformer-XL relative-position table's
distances are `cache_seqlens + i - j`, and the kernel's per-row window starts at one
key column for the whole batch, so sharing either across a cohort is only correct
when every stream reports the same cached length. A per-row table
would mean running the positional projection per row, which at `B = 32` costs
more than the encoder layer it feeds.

Two things fall out for free, and one obligation:

- `cache_t1` becomes constant, so `GraphedEncoderForward` captures **one** graph
  per batch size instead of one per `(B, cache_t1 bucket)`;
- the pool requirement is `max_batch_size * blocks_per_stream` from admission —
  the invariant `CacheConfig.__post_init__` already enforces when eviction is on;
- the blocks must be **zeroed**, not merely reserved. `oasr.fmha` gives a
  past-the-length column zero softmax weight but still multiplies it into
  `P @ V`, so a `NaN` there propagates where no mask can intercept it.

### 10.3 What is deliberately *not* on the declared axis

- **The per-layer conv cache is not re-declared as a `StreamStateSpec` by each
  encoder.** `conv_kernel_size` is already a declaration, just a compact one, and
  it feeds `CacheConfig.cnn_cache_frames`, the `conv_state_spec` the paged
  backend allocates its buffer from, and the graph cache's *address* capture.
  Rewriting three call sites for uniformity, on the
  one path with a known graph-capture invariant, buys nothing functional.

### 10.4 An encoder whose whole cache is fixed-extent — the slot runtime

Zipformer's streaming state is all fixed-extent: per layer a left-context key,
nonlin-attention and two value caches (a rolling window of `left_context //
downsample` frames, not a growing one), two conv tails, plus the embed's cached
frames and a processed-length counter — 98 tensors for the 16-layer release. It is
not paged because it does not grow, and because each stack's window has its own
width, which one uniform `BlockPool` geometry cannot hold. So it is declared
instead: `ZipformerEncoder.slot_state_specs` is one `StreamStateSpec` per tensor,
**derived from the encoder's own `get_streaming_init_states`** (on the `meta`
device) so its order, shapes and batch axes cannot drift from the list API, and
`streaming_kind="slot"` hands it to
[`SlotStreamingBackend`](../oasr/engine/streaming_backend/slot.py):

- one `SlotStateCache` holds every tensor, the stream slot on the tensor's own
  batch axis (`slot_axis`), zero being every tensor's initial value;
- a tick gathers the active slots into the list, runs one batched chunk forward
  through the list API, and scatters the new list back — bit-identical to the
  `"stateful"` runtime, which `cat`s every stream's lists together each tick.
  `SlotStateCache.gather` / `scatter` move the whole list with one launch per 48
  states (`oasr.slot_state_gather` / `slot_state_scatter`), not an `index_select`
  and an `index_copy_` per state: a Zipformer declares 98 states, so three
  launches each way, and the per-state
  pair was the largest single cost of its step graph.  Each tensor must be
  `[outer, rows, inner]` around its slot axis (`rows_dense`); a new state that
  is not takes `index_copy_`;
- stable addresses make the whole step one CUDA graph per batch width. Every
  window is full (a short final one is padded with `streaming_pad_value`), so the
  width is the only key, and the padding lane (`streaming_graph_pad_batch`, on
  whenever steps are graphed) keeps it to a power-of-two ladder — 6 captures
  instead of 32 at a 32-stream pool, 0.43 GiB of graphs instead of 1.7;
- capture warms up and records the step, scatter included, **against a scratch
  slot** past the streams', so a width captured while streams are live advances
  none of them;
- `reset` (rule 13) zeroes the slot in place and rewinds `offset`.

Measured on the causal release at a 32-stream pool: 5.95× over the stateful
runtime, transcripts unchanged; see `docs/models.md` for the geometry.

### 10.5 Other extension points

- **Custom stream identifiers.** Stream IDs are arbitrary integers — the
  engine assigns them monotonically, but external code can use any
  scheme as long as IDs are unique across active streams.
- **Alternative pool layouts.** `AttentionCacheManager` reaches the tensors
  through `BlockPool.get_kv_view(layer)` and, for a prefilled window,
  `zero_blocks(block_ids)`. A subclass could change the underlying storage (e.g.
  swap K/V into separate per-layer tensors) without touching
  `AttentionCacheManager`.
- **Custom decoders.** `CtcStateCacheManager` is hard-wired to
  `GpuStreamingDecoder`. To plug in a different decoder you would mirror
  the `create_state` / `reset_state` / `decode_chunk` /
  `finalize_stream` interface and either subclass the manager or write a
  parallel one.
- **Per-stream metadata.** `_StreamKVState` is private. If you need to
  carry per-stream data (e.g. user-supplied tags, biasing graph
  pointers) prefer holding it on the engine `Request` object — keep the
  cache layer single-purpose.

### 10.6 FP8 KV for the AR decoders

`EngineConfig(quantization={"kv_cache": "fp8_e4m3"})` (or `oasr-server
--quantization-option kv_cache=fp8_e4m3`) stores the decoder KV — the
self-attention cache **and** an AED's cross-attention K/V — as
`float8_e4m3fn` with one fp32 scale per `(token, kv-head)`.  Both storage
modes:

| | data | scales |
|---|---|---|
| paged (`BlockPool` with `dtype=float8_e4m3fn`) | `(layers, blocks, page, H_kv, D)` fp8 | `(layers, blocks, page, H_kv)` fp32, zeroed like the data |
| dense (`DecoderKv(kv_cache="fp8_e4m3")`) | `(B, H_kv, cap, D)` fp8 per layer | `(B, H_kv, cap)` fp32 per layer |

- **Written by one launch per layer.** `quantize_kv_store` computes each
  vector's scale from that vector alone (the least power of two putting its
  amax inside ±448 — no calibration, batch-invariant) and scatters K and V to
  the row's own positions, paged by flat slot or dense by offset.
- **Read by the attention kernel, never dequantized wholesale.** `append` hands
  the attention `QuantizedKv` (data + scales) where it handed a tensor;
  `oasr.layers.Attention` passes it to the fp8 variants of the C++ lane
  ([kernels.md](kernels.md#fp8-kv-variants-fmha_kv8h)), which dequantize per
  tile in shared memory.
- **A prefill attends its prompt fresh.** The prompt's K/V are quantized into
  the cache as they are written, but an empty quantized cache answers
  `mask_kwargs` / `append` as if trimmed, so the prompt's own causal,
  left-padded attention runs in the served dtype; every later step reads the
  fp8 cache.  (Whisper's prompt still reads the *cross* K/V through the fp8
  path — they are cached.)
- **Bookkeeping is unchanged.** `select` / `merge` move scales with their rows;
  paged pages are freed the same way; a dense cache needs a capacity buffer.
  The pool's format and the decoder's must agree (`build_kv` raises
  otherwise).  Step graphs capture the quantize-and-scatter and the fp8 read
  like any other kernel, and replay is bit-identical to the eager step.
- **Sizing counts it.** `IncrementalArStrategy._kv_bytes_per_token` is
  `2 · layers · H_kv · (D + 4)` bytes instead of `2 · layers · H_kv · D · 2` —
  1.88x fewer at `D = 64`, 1.94x at `D = 128` — so the VRAM-derived
  `decode_kv_budget_gib` affords that many more rows and the pool built from
  a byte budget holds that many more blocks.  Rows actually admitted are still
  capped by `max_decode_slots` (default `max_batch_size`): raise it to spend the
  room.
- **Refused where it cannot be served**, at engine construction, by name: a
  decode family with no AR cache, a decoder that does not list the format in
  `kv_cache_dtypes`, a model that declares no `decoder_cache_spec`, an fp32 model
  on CUDA, a head dim the fp8 gather cannot tile, `OASR_ATTN_BACKEND=cute|sdpa`,
  or `OASR_LAYERS_BACKEND=torch`.  The word-timing alignment pass is one
  teacher-forced forward that stores nothing and keeps the served dtype.

## 11. Quick Reference

```text
allocate_stream(sid, slot_id)             # attention and CNN managers
allocate_stream(sid, batch, vocab_size)   # CTC manager
StreamContext(sid, ...)                   # bundle them

per chunk:
  ctx.prepare_chunk()
  ctx.get_att_caches()
  ctx.get_cnn_cache()
  model.forward_chunk_paged(...)
  ctx.commit_chunk_paged(chunk_frames)
  ctx.get_decoder().decode_chunk(log_probs)

at end:
  ctx.get_decoder().finalize_stream()
  ctx.free()                 # releases blocks and the CNN slot, pools CTC state
```
