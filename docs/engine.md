# ASR Engine

The engine subsystem (`oasr/engine/`) is the top-level inference façade. It
takes waveforms in and produces transcripts out, hiding the complexity of
feature extraction, dynamic batching, streaming-cache management, encoder
forward passes, and decoding behind a small public API.

OASR's engine design is vLLM-inspired: a **step loop** advances a pool of
requests, with length-aware bucketing and CPU/GPU overlap. An engine runs in one
mode for its whole life, offline (single-pass batched) or streaming
(chunk-by-chunk with a per-stream encoder cache); `service_mode` picks it.

## 1. Purpose and Responsibilities

`ASREngine` is responsible for:

1. **Loading the model and its config** from a checkpoint directory in any
   [supported format](checkpoints.md), or a Hugging Face Hub repo id.
2. **Owning shared GPU resources** — the streaming caches through
   `ModelRunner`, the decode state through `OutputProcessor`.
3. **Routing requests** through the scheduler into the one executor its mode
   has, `OfflineExecutor` or `StreamingExecutor`.
4. **Driving the step loop**: schedule → extract features → forward → decode
   → finalise.
5. **Exposing a high-level API**:
   - `transcribe(audio | List[audio])` for one-shot streaming use.
   - `transcribe_offline(audio | List[audio])` for batch-only offline use.
   - `transcribe_outputs(...)` when the strings are not enough — it returns the
     whole `RequestOutput`, which is where `words`, `confidence`, `timestamps`,
     `nbest_texts` and `finish_reason` live.
   - `add_request` / `feed_chunk` / `step` / `run` for explicit control.

The mode belongs to the engine, not to the request. `transcribe_offline`, and
`streaming=False` on `add_request` / `transcribe`, need an engine built with
`service_mode="offline"`, or one that `"auto"` resolved to it; a request for the
other mode raises `ValueError`.

## 2. High-Level Architecture

```
                       ASREngine
   ┌──────────────────────────────────────────────────────────┐
   │                                                          │
   │   ┌───────────────┐   ┌─────────────┐                    │
   │   │ InputProcessor│   │  Scheduler  │                    │
   │   │ (waveforms,   │   │ (admission, │                    │
   │   │  features)    │   │  batching)  │                    │
   │   └───────┬───────┘   └──────┬──────┘                    │
   │           │                  │                           │
   │           │                  ▼                           │
   │           │      one of the two, by service_mode         │
   │           │   ┌──────────────┴────────────┐              │
   │           │   ▼                           ▼              │
   │           │ OfflineExecutor       StreamingExecutor      │
   │           │ (micro-batches,       (per-step batched      │
   │           │  CPU/GPU overlap)      chunk forward)        │
   │           │   │                           │              │
   │           │   ▼                           ▼              │
   │           │  ┌──────────────────────────────┐            │
   │           └─▶│         ModelRunner          │            │
   │              │  (offline forward,           │            │
   │              │   streaming forward+cache)   │            │
   │              └──────────────┬───────────────┘            │
   │                             ▼                            │
   │                  ┌─────────────────────┐                 │
   │                  │   OutputProcessor   │                 │
   │                  │ (DecodeStrategy +   │                 │
   │                  │  detokenization)    │                 │
   │                  └─────────────────────┘                 │
   └──────────────────────────────────────────────────────────┘
```

## 3. Internal Structure

| File | Class | Role |
|------|-------|------|
| `engine.py` | `ASREngine` | Top-level façade.  Owns one of each subsystem and the step loop.  Use `transcribe(...)` for streaming and `transcribe_offline(...)` for batch. |
| `config.py` | `EngineConfig` | Unified dataclass aggregating model / cache / feature / decoding / detokenization settings. Finds the `units.txt` in `ckpt_dir`. |
| `config_rules.py` | `Rule` | The type and range of every `EngineConfig` field, checked when a config is built. |
| `request.py` | `Request`, `DecodingOptions`, `RequestOutput`, `RequestState` | Single-request representation, per-request decoding options, output container, lifecycle enum (`WAITING → RUNNING → FINISHED`). |
| `scheduler.py` | `Scheduler`, `SchedulerOutput` | Dynamic-batching admission control, length bucketing, and offline micro-batch partition (`split_offline_batch`: count/preferred, padded-frame, or sequence-packed). See `scheduler.md`. |
| `batching/` | `BatchingPolicy`, `PartitionPolicy` | The batch-selection and micro-batch partition policies the scheduler delegates to. |
| `input_processor.py` | `InputProcessor` | Waveform checks, page-locked audio buffers, batched GPU feature extraction through the configured frontend, the streaming audio queue and feature ring. CMVN-free (CMVN is in the model). |
| `admission_prep.py` | `AdmissionPrep` | The thread that holds accepted requests while they are prepared (`overlap_admit`) or searched for speech (offline `vad.mode="segment"`). |
| `model_runner.py` | `ModelRunner` | Wraps the loaded `BaseAsrModel`. Runs the offline forwards (`forward_offline`, `encode_offline` and their packed forms) and delegates `forward_streaming_step` to a `StreamingEncoderBackend`. |
| `streaming_backend/` | `StreamingEncoderBackend` | One streaming runtime per `encoder.streaming_kind`, each owning its caches: `PagedStreamingBackend`, `SlotStreamingBackend`, `StatefulStreamingBackend`, `NoStreamingBackend`. |
| `executor/offline.py` | `OfflineExecutor` | Runs each scheduler-partitioned micro-batch (collate → forward → decode → finalise), pipelined across ticks for the one-shot families on CUDA and back-to-back otherwise; sequence-packed forward when `enable_sequence_packing` is set. Advances the AR families a few decoder steps per tick. |
| `executor/streaming.py` | `StreamingExecutor` | Chunk-by-chunk streaming through the backend's encoder cache; partial outputs per tick, final on drain. |
| `output_processor.py` | `OutputProcessor` | Facade over the active `DecodeStrategy` and the `Detokenizer`. |
| `decode/` | `DecodeStrategy`, `Detokenizer` | One strategy per decode family, the word-timing aligners, and detokenization. See `decoding.md`. |
| `generation/` | `StepBudget` | The AR families' per-tick budget and token selection. |
| `vad_stage.py` | `OfflineVadSegmenter`, `StreamingVadStage` | Where a speech detector meets each mode. See `vad.md`. |
| `longform.py` | `LongFormTracker` | Stitches the windows a long request was split into back into one output. |
| `graph_cache.py`, `offline_graph.py`, `packed_graph.py`, `nar_graph.py`, `greedy_graph.py`, `beam_graph.py`, `predictor_graph.py`, `decoder_graph.py` | `GraphedEncoderForward`, `GraphedOfflineForward`, … | The CUDA-graph caches, one module per kind of forward (§9); `capture_recovery.py` undoes an aborted capture. |
| `memory.py` | `MemoryProfile` | The VRAM profile and the capacities derived from it (§6.1). |
| `health.py` | `DeviceProbe`, `EngineDeadError` | Whether the device can still run a kernel (§8). |
| `metrics.py` | `EngineMetrics` | Engine-side counters, gauges and stage timings, drained by the serving dispatcher. |
| `gc_freeze.py` | — | Freezes the constructed Python heap (`gc_freeze`). |

## 4. Core Algorithms and Workflows

### 4.1 Offline transcription (single pass)

```
add_request(audio, streaming=False):
    audio = 1-D float32 CPU waveform      # no scaling, no feature work yet
    num_frames = the frontend's frame count for that many samples
    enqueue Request in scheduler._offline_waiting

OfflineExecutor.step():
    batch = scheduler.schedule_offline(limit, backlog)
    outputs = OfflineExecutor.run(batch)
```

`OfflineExecutor.run` then:

1. Ask the scheduler to partition the batch into micro-batches
   (`Scheduler.split_offline_batch`: length-bucketed / padded-frame / packed).
2. Collate each micro-batch: pad it on the GPU, scale it by `audio_scale`, and
   run one batched feature extraction over it.
3. Run micro-batches back-to-back on the default stream
   (collate → forward → decode → finalise); with `enable_sequence_packing`
   each micro-batch is one gapless row through every layer, stem included
   (see [Sequence packing](models.md#sequence-packing)).
4. Restore the original input order before returning.

That is the serial form. A CPU engine and `offline_collate_prefetch=False` use
it, and so do the AR families, whose `run` ends at the prefill: their requests
park in a pending pool that each `step` advances, within `decode_steps_per_tick`
and `max_tick_ms`, before it admits more. Every other family on CUDA runs the
same stages as a pipeline across ticks: a tick forwards the micro-batch the
previous tick collated, then selects and collates the next one on a side stream
while that forward runs ([§9.2 and §9.4b](#9-performance-considerations)).

**Where the waveform comes from matters to step 2.** A caller that fills
`ASREngine.new_audio_buffer(n)` — page-locked host memory, which is what the
Rust front-end does after the codec — lets `collate` DMA each row straight into
the padded device batch. Anything else is packed into a pinned staging buffer
first, because B separate copies out of pageable memory would each synchronise
the stream before staging themselves. The pack is a second full copy of the
audio, and skipping it measures **1.13–1.19×** on this path;
`max_pinned_audio_seconds` bounds how much the engine will page-lock per
request, and `max_pinned_audio_total_seconds` (default 3600 s, ~230 MB at
16 kHz) how much across requests at once: that memory is process-global, and
PyTorch's host cache keeps every block it frees. Past either cap a request gets
ordinary heap memory, and so does one whose page-lock fails; the next request is
offered pinned memory again. An idle engine also empties the host cache when it holds
more than twice the total cap above its baseline. That happens after bursts of
different lengths, since cached blocks are never reused across power-of-two size
classes. It is never emptied unconditionally: page-locking afresh costs the next
request 0.5-8 ms.

### 4.2 Streaming transcription (chunk-by-chunk)

`add_request(audio, streaming=True)` does **no fbank work**. It cuts the
waveform into the chunks a live feed would have sent:

```
StreamingExecutor.admit(req):
    prepare_streaming(req)                      # sample-rate check, empty queue
    for chunk of stride * frame_shift_samples samples in audio:
        append_streaming_chunk(req, chunk, is_last)
    scheduler.add_request(req)

append_streaming_chunk(req, chunk, is_last):
    audio_chunks.append(chunk)                  # CPU float32, not scaled
    samples_enqueued += len(chunk)
    if is_last:
        queue the closing silence               # finalize_silence_pad
        audio_final = True
    num_frames = frame count of samples_enqueued   # for length bucketing
```

Per step:

```
1. schedule_streaming()
   → newly admitted → ModelRunner.allocate_streams, create_session
2. For every stream with a full encoder window in feature_buffer,
   from the audio earlier steps extracted:
       _forward_batched_paged(all of them)   one forward, offsets may differ
       _forward_single(req)                  only a final window that is short
3. For every running stream with pending audio:
       a waveform detector, if one runs, closes the audio at an endpoint
       extract_streaming_batch  → batched fbank on _feat_stream
       (one GPU kernel call across all streams)
       main stream waits before it appends to feature_buffer
4. For every stream forwarded in 2:
       decode_streaming_batch   → partial outputs
5. For every stream whose audio is exhausted and feature_buffer is drained,
   whose cache is full, or that an endpoint in the decoder's output ended:
       output = OutputProcessor.finalize_streaming_each
       free_session + free_stream + scheduler.finish_request
```

Extracting behind the forward costs a chunk one step of latency and hides the
host's packing work. `streaming_feature_lookahead=False`, and a CPU engine, run
3 before 2 instead, so a chunk is forwarded in the step that extracted it. The
two forwards named in 2 are the paged runtime's; the other runtimes have their
own `forward_step`.

### 4.3 Batched paged forward (`_forward_batched_paged`)

Pre-condition: every request in `group` has a full `window` of features and a
slot. Offsets may differ: cache lengths, masks and positions are per row.

```
1. att_mgr.prepare_chunks_batched(stream_ids)
       # evict past a capped history, one BlockPool.allocate(B), one scatter
       # into the persistent block_table

2. B_run    = the captured width that holds B    # the rest is the padding lane
   cache_t1 = the ladder rung that holds the longest cached history

3. xs       = torch.stack(feature_chunk_per_req)  # (B_run, window, F)
   offsets  = each stream's encoder-frame offset  # (B_run,)
   slot_ids = each stream's row of block_table, cache_seqlens and conv state

4. out = graph_cache.replay(B_run, window, cache_t1, ...)
         or, for a shape with no graph,
         model.forward_chunk_paged | encode_chunk_paged at the same widths
       # K/V and conv state are written in place

5. att_mgr.commit_chunks_paged_batched(stream_ids, actual_frames)
   For each stream in group:
       offset += actual_frames; feature_cursor += stride
       results[req.request_id] = out[b:b+1]
```

This is the single biggest streaming throughput lever — the per-layer
matmuls were launch-bound at `B=1`. Batching every ready stream
amortises ~`num_layers × (linear + attention + conv + ffn)` kernel
launches across all in-flight streams.

### 4.4 Chunk-by-chunk streaming with `feed_chunk`

For real-time serving where audio is produced incrementally:

```python
rid = engine.add_streaming_request()
eof = False
while not eof:
    chunk, eof = mic.read(...)
    engine.feed_chunk(rid, chunk, is_last=eof)
    outs = engine.step()       # may return partial RequestOutput
finals = engine.run()          # steps until every stream has drained
```

`feed_chunk`:

- Looks up the request via `scheduler.find_request(rid)` (O(1)); an unknown or
  finished id raises `KeyError`.
- Appends to `req.audio_chunks` and updates `samples_enqueued`.
- On `is_last=True`, queues the closing silence (`finalize_silence_pad`) and sets
  `req.audio_final`, so the engine knows when to flush. A chunk fed after that
  raises `RuntimeError`.

The engine tolerates feed-before-admission (chunks queue up) and
feed-after-admission (consumed by the next step).

Chunk size is the client's choice. Each step, a stream takes queued chunks
until it has one encoder stride of new audio (`stride × frame_shift` samples,
640 ms at the defaults) or its queue is empty, because the encoder advances
every stream by one stride per step. At one chunk per step, a client sending
20 ms frames would need 32 steps per encoder stride, and would fall behind real
time for good once a step took longer than 20 ms.

### 4.5 Step loop (annotated)

`ASREngine.step` holds the engine lock around one call into its executor:

```python
def step(self) -> List[RequestOutput]:
    with self._lock:
        self._raise_if_dead()                  # EngineDeadError, see §8
        outputs = []

        # 1. offline vad.mode="segment": fan out what the detector classified
        if self._vad_worker is not None:
            outputs += self._drain_vad()
        # 2. overlap_admit: admit what the prep thread has finished preparing
        if self._overlap_admit:
            outputs += self._drain_prepared()

        # 3. one tick of the mode's executor
        outputs += self._executor.step()

        # 4. replace the windows of a split request with one stitched output
        if self._longform:
            outputs = self._longform.absorb(outputs)

        # 5. a failure was answered per request: is the device still alive?
        if any(o.finish_reason == "error" for o in outputs):
            self._check_device("a step that failed a request")
        return outputs
```

`OfflineExecutor.step` is [§4.1](#41-offline-transcription-single-pass).
`StreamingExecutor.step`, in its default order:

```python
def step(self) -> List[RequestOutput]:
    newly_admitted, running = self._scheduler.schedule_streaming()
    outputs = []

    # 1. encoder caches and decoder state for newly admitted streams
    self._open_streams(newly_admitted, outputs)

    # 2. for every stream with a full encoder window, run forward, on the
    #    features the previous step extracted.  Enqueued, not waited for.
    ready = [r for r in running if r.has_ready_encoder_chunk(window)]
    if ready:
        enc_out_map = self._mr.forward_streaming_step(ready)

    # 3. a waveform detector reads the audio that arrived, and closes a
    #    stream's audio at an endpoint before any past it is extracted.  (One
    #    that gates the encoder runs ahead of 2 instead.)
    if not self._audio_vad_gates:
        self._advance_audio_vad(running)

    #    Then batched fbank across every active stream with pending audio, on
    #    the dedicated _feat_stream so it overlaps the forward just issued.
    #    extract_streaming_batch orders the producer->consumer hand-off
    #    itself: it appends into feature_buffer on *this* stream, after
    #    waiting for _feat_stream.
    needs_feat = [r for r in running if r.has_pending_audio]
    if needs_feat:
        self._inp.extract_streaming_batch(needs_feat, cuda_stream=self._feat_stream)

    # 4. decode the forwarded chunks: the device->host read-back
    if ready:
        outputs += self._op.decode_streaming_batch(ready, enc_out_map)

    # 5. finalise streams whose audio is exhausted and feature buffer drained
    #    (may happen the same step as the last forward), whose cache is full,
    #    or that reached an endpoint the detector read off the decoder's output
    ending = [
        r for r in running
        if (r.audio_final and not r.has_pending_audio
            and not r.has_ready_encoder_chunk(window))
        or r.cache_exhausted
        or endpointed(r)
    ]
    for req, final in zip(ending, self._op.finalize_streaming_each(ending)):
        outputs.append(final)
        self._op.free_session(req)
        self._mr.free_stream(req)
        self._scheduler.finish_request(req.request_id)

    return outputs
```

Left out here: metrics, the trim of idle page-locked memory
([§4.1](#41-offline-transcription-single-pass)), the speech detector and its gate
(see `vad.md`), the narrower forwards that follow an out-of-memory one, and the
handlers that fail one cohort or one stream ([§8](#failure-isolation)).

## 5. Data Flow

The engine is **waveform-only** — file decoding happens at the entry point
(the serving front-end via `oasr-asr`, or the bench/test harness), never in
the engine. `audio_scale` is applied on the **GPU**, to a whole batch at once:
after padding in `collate` (offline), after the packed copy in
`extract_streaming_batch` (streaming).

```
Request.audio = waveform (Tensor / ndarray, at the model sample rate, or None)
        │
   (offline engine)                 (streaming engine)
        │                                │
        ▼                                ▼
prepare_offline                    prepare_streaming + append_streaming_chunk
  → canonicalises Request.audio      → Request.audio_chunks (1-D f32 CPU)
    in place (1-D f32 CPU)           → Request.num_frames
  → Request.num_frames
        │                                │
        └──────────────── Scheduler ─────┘
                              │
            ┌─────────────────┴──────────────────┐
            ▼                                    ▼
     OfflineExecutor                    StreamingExecutor
       collate  → _collate_stream         forward_streaming_step
         (pad + scale + fbank)              _forward_batched_paged | _forward_single
       forward_offline |                  extract_streaming_batch  → _feat_stream
         encode_offline                     (scale + fbank, writes feature_buffer)
       decode_offline |                   decode_streaming_batch
         decode_offline_async             finalize_streaming_each
            │                                    │
            ▼                                    ▼
                       RequestOutput
                       (text, tokens, scores, finished, …)
```

## 6. Configuration Options

`EngineConfig` aggregates every knob. Key groups below.

**A config is checked when it is built**, before any weight is loaded. Every
field has a rule in `oasr/engine/config_rules.py`: its type, and for a number
its range. A value of the wrong type is a `TypeError` and one out of range a
`ValueError`, and either names the field and what it accepts
(`EngineConfig.max_batch_size must be an integer >= 1; got str '32'`). A switch
takes `True` or `False` only: the string `"false"` is not one. `dtype` may be
named as the server's `--dtype` names it (`"bfloat16"`). A field added without
a rule fails `tests/engine/test_config_rules.py`.

### Model and runtime

| Field | Default | Description |
|-------|---------|-------------|
| `ckpt_dir` | `""` | A directory in any supported checkpoint format, or a Hugging Face Hub repo id. See [checkpoints.md](checkpoints.md). |
| `checkpoint_name` | `"final.pt"` | Weights file inside `ckpt_dir`. WeNet loads this name; for FunASR the default means `model.pt`; an icefall directory without the file is searched for the names icefall uses. Hugging Face and native checkpoints do not read it. |
| `architecture` | `None` | Registry key to load the checkpoint as, skipping format detection. Needed for a directory that sniffs as another architecture, such as an icefall pruned-transducer one (`"transducer"`; it sniffs as `zipformer`). See [checkpoints.md](checkpoints.md#resolution-precedence). |
| `device` | `"cuda"` | Target device. |
| `dtype` | `torch.bfloat16` | Model + cache precision: `float16`, `bfloat16` or `float32`, as a `torch.dtype` or by name. |
| `quantization` | `None` | Online quantization of the model's GEMM layers: a scheme name (`"int8_w8a8"`) or `{"scheme": ..., "ignore": "glob,...", "module_types": "linear,pointwise_conv", "kv_cache": ...}` (`QuantizationConfig`; `module_types` picks the layer kinds, and a convolution kind needs `oasr quantize`). `None` follows the checkpoint — one written by `oasr quantize` is served quantized with no flag; naming one of its schemes is a no-op, and another scheme, `ignore` or `module_types` raises (they select layers for *online* quantization, so they also need a `scheme`). `kv_cache="fp8_e4m3"` stores an AR decoder's KV cache in fp8 with per-(token, head) scales, independently of `scheme` ([cache_manager.md §10.6](cache_manager.md#106-fp8-kv-for-the-ar-decoders)). See [quantization.md](quantization.md). |
| `audio_scale` | `32768.0` | Multiplied into the float waveform. **Per framework** — adopted from `FeatureSpec.audio_scale` unless set explicitly. See [features.md](features.md). |
| `service_mode` | `"auto"` | Pins the engine to `"streaming"` or `"offline"` for its whole lifecycle; mismatched requests are rejected at admission. `"offline"` builds no streaming backend and no paged pool. `"auto"` chooses when the checkpoint is loaded: `"streaming"` when its encoder and the decode family can stream, `"offline"` otherwise (Whisper, Paraformer, a speech-LLM, attention rescoring). `engine.service_mode` reads back the mode it chose. |
| `use_cuda_graphs` | `True` | Capture the steady-state streaming encoder forward, one graph per shape key (`GraphedEncoderForward`; the slot runtime keeps its own). Also the master gate for the other `use_*_cuda_graphs` switches below. The graphs of an AR decoder have a separate switch, the `step_graphs` decode option ([decoding.md](decoding.md#decoder-step-cuda-graphs)). |
| `use_feature_cuda_graphs` | `False` | Capture the batched streaming fbank / MFCC extraction, one graph per batch bucket. Off because every replay first copies its input into the graph's own staging buffer, which can cost more than the launches it saves. |
| `feature_graph_batch_buckets` | `None` | Batch buckets for the feature graphs. `None` takes `preferred_batch_size` when set, else powers of two up to `max_batch_size`. A wider step extracts eager. |
| `use_ctc_cuda_graphs` | `False` | Capture the streaming GPU CTC beam-search step. |
| `use_transducer_cuda_graphs` | `True` | Capture the transducer's predictor step, greedy loop and beam-search loop ([decoding.md](decoding.md#the-transducer-greedy-loop-is-replayed-not-issued)). |
| `streaming_graph_cache_growth` | `1.5` | Growth ratio of the streaming `cache_t1` graph-key ladder above 512 frames. `1.0` is a flat 64-frame ladder instead: under `num_left_chunks=-1`, one rung for every 64 frames a stream can cache, which is 129 at the default 8192 against 16. See [§9.7](#9-performance-considerations). |
| `streaming_graph_batch_ladder` | `None` | Batch widths streaming encoder graphs are captured and pre-warmed at. `None` = powers of two up to `max_batch_size` with the padding lane on, **every** width `1..max_batch_size` with it off. |
| `streaming_graph_pad_batch` | `None` (auto) | Pad a cohort up to the next ladder width through the padding lane ([§9.8](#9-performance-considerations)). Auto = on wherever streaming steps are captured, except under a trained fixed window, whose cache has a single length. |
| `streaming_graph_max_shapes` | `512` | Ceiling on `widths x cache rungs` pre-warmed at construction (~25 ms and a few MiB each), and on live captures. Past it the ladder is truncated to the low widths plus the cap, and the rest capture lazily. |
| `use_offline_cuda_graphs` | `True` | Capture the **offline** encoder forward by `(B_bucket, T_bucket)` (`GraphedOfflineForward`). See [§9.7](#9-performance-considerations). |
| `offline_graph_batch_buckets` | `None` | Batch widths to capture at. `None` takes `preferred_batch_size` when set, else powers of two up to `max_batch_size` (`"startup"` capture: powers of two and the widths half-way between, `1, 2, 3, 4, 6, 8, … 48, 64`, up to 64 at most). Set it *below* `max_batch_size` to exclude the widest batches, where capture is a small net loss. |
| `offline_graph_frame_granularity` | `64` | Time-axis rounding, in feature frames. Overridden to `1` — exact, so no padding — for a fixed-window frontend. |
| `offline_graph_max_frames` | `4096` | Refuse to capture past this padded width; longer requests run eager. With `offline_graph_frame_buckets` set, the largest bucket is the limit instead. |
| `offline_graph_frame_buckets` | `None` | Explicit time-axis buckets in feature frames (100 per second at a 10 ms hop), replacing the `offline_graph_frame_granularity` ladder: a batch pads up to the smallest bucket holding its longest row, on the graph and eager paths alike, and a longer one runs eager unpadded. Fewer buckets mean fewer graphs and more padded compute. Ignored, with a warning, by a fixed-window frontend. |
| `offline_graph_capture` | `"lazy"` | When the offline forward is captured. `"lazy"` captures a shape the first time traffic brings it. `"startup"` captures the whole plan at construction (offline service mode) and never at run time. The plan is the batch buckets (the dense ladder to 64 unless set) × the frame buckets (`offline_graph_frame_buckets`, else the ladder to `offline_graph_prewarm_seconds` of audio). A batch pads up to the nearest captured shape; one wider or longer than any, or whose planned shape did not fit in memory, runs eager and is counted ([§9.7](#9-performance-considerations)). `oasr-server --service-mode offline` defaults to `"startup"`; in process the default stays `"lazy"`, where a one-file transcription would pay for the whole plan. |
| `offline_graph_max_padded_frames` | `None` | A batch narrower than its graph bucket replays it only while bucket width × padded length is at most this; a larger one runs eager at its own width, counted `fallback_padding`. A batch exactly as wide as its bucket always replays. Alone, a U2++ / H100 forward turned GPU-bound past about 57k frames, where 49 rows replayed at width 64 took 1.26× eager at 49. Under the dense ladder and the backlogged padding guard a limit of 64k or 96k frames changed nothing measurable, so it is off by default: where a forward turns GPU-bound depends on the model and the GPU. |
| `offline_graph_max_captures` | `1024` | Live captures, and the start-up plan's shapes: the default plan at `max_batch_size` 64 is 660, which a cap of 512 cut short. Past this, a new shape evicts the least recently replayed capture (`offline_graph_evict`), or runs eager and is counted. At `64`, live traffic filled the cache with wide shapes within seconds and every lightly loaded batch afterwards ran eager: U2++ at 4 clients went from 323 to 1,106 req/s with 512 plus eviction. This caps the count only. Bytes are bounded separately: a capture is kept only if the device still has `1.5 ×` the largest forward measured so far free afterwards, and a shape refused for memory is asked again after 60 s ([§9.7](#9-performance-considerations)). |
| `offline_graph_evict` | `True` | At the capture cap, evict the least recently replayed capture rather than leaving the new shape eager. |
| `offline_graph_defer_when_backlogged` | `True` | While a full batch (`max_batch_size` requests) waits behind the forward being run — the queue, the rows selected but not yet collated, the batch read back behind it, and under `oasr-server` the requests still uploading or decoding in the front-end (`ASREngine.set_upstream_waiting`) — a shape with no capture yet runs eager instead of capturing, and captures when next seen without a backlog. Captured shapes keep replaying. On `oasr-server` from cold this was worth 1.29× at 256 closed-loop clients and 1.45× on a burst of 1000; the deferred shapes are captured later, under lighter load ([§9.7](#9-performance-considerations)). |
| `offline_graph_capture_after` | `1` | Capture a shape on its N-th sighting; earlier sightings run eager. `2` keeps one-off shapes out of the cache, but measured worse on live traffic (U2++ at 4 clients 676 vs 1,106 req/s). |
| `offline_graph_prewarm_seconds` | `35.0` | Seconds of audio a start-up capture covers: the frame ladder of the `"startup"` plan (`offline_graph_frame_buckets` are captured as given) and of `offline_graph_prewarm_batches`. |
| `offline_graph_prewarm_batches` | `None` | Lazy mode only: batch widths to pre-capture at construction, at every frame bucket up to `offline_graph_prewarm_seconds`; the rest still capture lazily. Refused with `offline_graph_capture="startup"`, which captures every width. `oasr-server` keeps the lazy mode for a config that sets it. |
| `cuda_expandable_segments` | `True` | Set the caching allocator to expandable segments before the weights load, unless `PYTORCH_CUDA_ALLOC_CONF` already says. Measured peak reserved vs allocated fell from 30.4 to 20.5 GiB on Zipformer under mixed traffic, and capture refusals from 535 to 3. |
| `torch_num_threads` | `None` | Intra-op CPU threads. `None` caps torch's default (one per core) at 8 unless `OMP_NUM_THREADS` is set: host-bound engines ran ~14× slower under host load with 64. |
| `precompile_attention` | `True` | Compile, at construction, every CuTeDSL attention variant the tuning table can route the model's attention signatures to (and warm one decode for an incremental family), within `precompile_attention_budget_s` (120 s). A variant compiles in ~1.3 s on first use, which otherwise lands on a live request: Whisper-tiny's first request took 2.58 s instead of 17 ms. Each compiled variant is kept in the kernel cache ([kernels](kernels.md#cutedsl-kernels-oasrkernels)), so only a machine's first start compiles them; later ones load them, and this is what records the set an ahead-of-time build packages. |
| `precompile_attention_budget_s` | `120.0` | Seconds `precompile_attention` may spend compiling variants. One it does not reach compiles on first use. |
| `tuning` | `None` (`mode="off"`) | `TuningConfig` or a mapping of its fields: `mode="prewarm"` measures the kernel shapes the tuning database does not cover on this GPU before any graph is captured, within `budget_s`; `strict=True` refuses to start while one is left uncovered. See [autotuning.md](autotuning.md). |
| `vad` | `None` (`mode="off"`) | `VadConfig` or a mapping of its fields: voice activity detection, segmentation and endpointing. See [vad.md](vad.md#configuration). |
| `long_form` | `None` (on for a fixed-window frontend) | Fan a request longer than a fixed-window frontend's window out into consecutive windows, decode them through the normal batched path **in parallel**, and stitch one output. The caller sees one request id, so HTTP/gRPC need no change. Each window is at most the frontend's window long and is **cut in a pause**: the longest one the `energy` detector hears in the second half of the window (it has no weights, so nothing else needs configuring), or its quietest frame when it hears none. A pause longer than twice the `segment` preset's `speech_pad_ms` keeps that padding on each side and its middle is left out; nothing else is dropped, unlike `vad.mode="segment"`, which also leaves out what it reads as non-speech and supersedes this splitter when both are set. Cutting every 30 s wherever that fell started and ended windows in the middle of words, and Whisper answers such a window with a word or two: on 150 s recordings, Whisper large-v3 scored 9.4 % WER that way, against 1.8 % cut in pauses. `long_form_overlap_seconds` is deprecated and ignored, because the windows share no audio. `None`, the default, turns this on for an offline engine whose frontend has a fixed window (Whisper, Qwen2-Audio), so a file longer than the window is transcribed rather than refused; `False` refuses it at admission. |
| `long_form_overlap_seconds` | `None` | Deprecated and ignored; setting it logs a warning. |
| `recycle_streaming_history` | `False` | At the streaming cache ceiling, recycle the oldest KV block instead of finalising the request with `finish_reason="length"`. |
| `overlap_admit` | `False` | Offline only (`oasr-server --overlap-admit`): run each request's admission prep (waveform canonicalisation, frame-count stamp) on a daemon thread, so it overlaps `step()`. The caller gets its id back before the prep runs, so a prep failure comes back as an output with `error_stage="offline_prep"`, and `abort_request` also withdraws requests still being prepared. GIL-bound: it helps only with a deep admission backlog, and can cost a little at low concurrency. |
| `offline_collate_prefetch` | `True` | Offline, on CUDA, for the one-shot families: collate the next micro-batch on a side stream while the current one is in the encoder ([§4.1](#41-offline-transcription-single-pass)). Keeps one more batch of features in memory. |
| `offline_decode_overlap` | `True` | Collect a micro-batch's queued decode read-back on the next tick, behind that tick's forward ([§9.4b](#9-performance-considerations)). Needs `offline_collate_prefetch`; families without `decode_offline_async` are unaffected. |
| `gc_freeze` | `True` | Freeze the Python heap after construction so full collections skip it ([§9.5](#9-performance-considerations)). Process-global and refcounted. |
| `max_pinned_audio_seconds` | `300.0` | Longest request `ASREngine.new_audio_buffer` offers page-locked memory for ([§4.1](#41-offline-transcription-single-pass)); a longer one uses heap memory. `0` turns the offer off. |
| `max_pinned_audio_total_seconds` | `3600.0` | Audio held in page-locked memory at once, across every request. Past it a request uses heap memory. |

### Autoregressive decode

`decode_method` and `decode_options` apply to every decode family; the rest are read
only by the `incremental` ones — see [decoding.md](decoding.md).

| Field | Default | Description |
|-------|---------|-------------|
| `decode_method` | model default | Selects among `model.capabilities`; validated at construction. |
| `decode_options` | `{}` | Per-family knobs, resolved against the strategy's `options_cls`. An unknown key raises. |
| `decode_steps_per_tick` | 32 | Batched decoder steps allowed per engine tick. |
| `max_tick_ms` | 25 | Wall-clock cap per tick. **This is the knob that bounds latency**, not the step count. `0` disables. |
| `max_decode_slots` | `max_batch_size` | In-flight AR requests before admission pauses. |
| `decode_admit_window_ms` | 0 | Coalesce near-simultaneous arrivals into one decode group. Costs up to one window of first-token latency for an isolated request, so it is off by default. |
| `decode_kv_budget_gib` | derived | Byte ceiling for AR decoder KV. `0` disables the budget; `None` derives it — see [§6.1](#61-vram-aware-capacity-sizing). Admission waits while the budget affords no further row and a row is in flight to free one; with nothing in flight it admits one regardless. With paged KV and the AR families' default `kv_admission="expected"`, rows in flight are counted by their expected footprint instead of their ceiling ([decoding.md](decoding.md#admission-by-expected-length)), and the budget caps one prefill at the rows it affords at their ceilings. |
| `max_new_tokens` | 448 | Tokens one request may generate: the default, and the ceiling of `DecodingOptions.max_new_tokens`. |
| `llm_prompt` | `None` | Speech-LLM user prompt. `None` uses the checkpoint's; `DecodingOptions.prompt` overrides it per request. |

### Streaming chunking

| Field | Default | Description |
|-------|---------|-------------|
| `chunk_size` | 16 | Encoder output frames per chunk. Must match training. |
| `num_left_chunks` | -1 | Past chunks kept in attention cache (-1 = unlimited). |
| `finalize_silence_pad` | `True` | Close a stream with at least one window of silence, so its last window of real audio is a full one. |
| `streaming_feature_lookahead` | `True` | On CUDA, extract the next chunk's features while the current one is in the encoder, at the cost of one step of latency. `False` extracts and forwards within the same step ([§4.2](#42-streaming-transcription-chunk-by-chunk)). |
| `partial_decode_interval` | 1 | GPU CTC and transducer: emit partials every N decode steps. `0` or less emits finals only. The WFST decoder emits one per chunk whatever this says. |
| `overlap_partial_readback` | `False` | GPU CTC: read a partial back without blocking and emit it one interval late; finals are unaffected. Refused with streaming `vad.mode="segment"`. |

### Batching

| Field | Default | Description |
|-------|---------|-------------|
| `max_batch_size` | 32 | Encoder forward `B`. In streaming mode caps the running pool; in offline mode is the GPU forward width. Offline admission per `step()` is one length-bucketed batch of up to `max_batch_size`, run as a single forward. |
| `preferred_batch_size` | `None` | When set, scheduler snaps streaming admission and offline micro-batches to one of these sizes; `offline_graph_batch_buckets` and `feature_graph_batch_buckets` default to it, and an offline engine on CUDA runs one silent batch at each size before it serves. `max_wait_time` is the escape valve. See [scheduler.md §4.6](scheduler.md). |
| `max_batch_frames` | `None` | Padded feature frames (width × longest row, before subsampling) one offline forward may hold; a request past it runs alone. `None` sets no such bound. |
| `enable_sequence_packing` | `False` | Offline only: encode each micro-batch as one gapless row instead of a padded batch, where the encoder and the decode family allow it. See [models.md](models.md#sequence-packing). |
| `max_packed_frames` | 8192 | Encoder frames (after subsampling) one packed row may hold. |
| `length_bucket_ratio` | 0.0 | Length-aware policies (`window`, `bucket`, `sjf`): floor on `min_len/max_len` in an offline batch. |
| `max_offline_pad_ratio` | 4.0 | Length-aware policies: hard cap on padded/useful compute. |
| `max_offline_pad_ratio_backlogged` | 1.25 | The same cap while `offline_backlog_requests` offline requests are held, for a batch padded past `offline_backlog_pad_free_frames`, when it is tighter: then the GPU is the bottleneck, and a narrower batch does the same work in less GPU time. `None` turns it off. See [scheduler.md §4.1](scheduler.md). |
| `offline_backlog_requests` | 32 | Offline requests held (waiting, selected, in the forward or its read-back, and in a front-end's intake) from which `max_offline_pad_ratio_backlogged` applies. |
| `offline_backlog_pad_free_frames` | 32768 | Under a backlog, a selection whose batch under `max_offline_pad_ratio` pads to at most this many frames (width × longest row) ships it, because a forward that small is host-bound. Past it, the selection narrows to `max_offline_pad_ratio_backlogged`. `None` narrows every selection under a backlog. |
| `max_wait_time` | 0.2 | Starvation bound (seconds). |
| `schedule_policy` | `"window"` | `fcfs` / `window` / `bucket` / `sjf`. See [scheduler.md §4.1.1](scheduler.md). |
| `length_window_factor` | 4 | `window` policy: batches are chosen from the oldest `max_batch_size × factor` requests. |
| `streaming_cohort_admit` | `True` | Length-sort waiting streams before admission. Streams that have waited `max_wait_time` go first, oldest first; without that bound the sort is last-in, first-out under load, because a waiting stream's length is the audio it has buffered. See [scheduler.md §4.2](scheduler.md). |

### Paged KV cache

| Field | Default | Description |
|-------|---------|-------------|
| `max_num_blocks` | `None` (derived) | Total physical blocks in the shared pool. `None` derives it from free VRAM, capped at what the block table can address — see [§6.1](#61-vram-aware-capacity-sizing). An explicit value caps each stream at `max_num_blocks // max_batch_size` blocks with unlimited history; 2048 blocks end every stream at ~41 s at `max_batch_size=32`. Inert in `service_mode="offline"` and for an encoder on the slot runtime (Zipformer): neither builds a pool. |
| `gpu_memory_utilization` | 0.90 | Share of the device the engine may occupy in total (weights + caches + activations) when it derives a capacity. Read only when something is left to derive. |
| `block_size_frames` | 16 | Upper bound on the frames per block. A block never holds more than one chunk: the pool pages by `min(block_size_frames, chunk_size)`, and by `chunk_size` under a trained attention window. |
| `max_blocks_per_seq` | 512 | Block-table width. With unlimited history this, times `max_batch_size`, is also the ceiling a derived pool is capped at — blocks past it cannot be addressed. |

### 6.1 VRAM-aware capacity sizing

Two capacities are memory rather than compute, and both can be left to the
engine (`oasr/engine/memory.py`):

| Left unset | Derived as |
|---|---|
| `max_num_blocks=None` (streaming) | `(available − graph reserve) / bytes_per_block`, capped at `max_batch_size × blocks_per_seq` |
| `decode_kv_budget_gib=None` (AR families) | `available`, narrowed until the prefill of every row it admits fits beside their KV, and clamped up to one row so a tight card still admits work; a row's bytes follow `quantization.kv_cache` (fp8 + scales ≈ 0.52x of fp16), counted in whole pages when the KV is paged |

where

```
available = total × gpu_memory_utilization − resident − activation_reserve
```

`resident` is read from the driver (`torch.cuda.mem_get_info`) after the model
is on the device, so it covers the weights, the CUDA context **and** anything
another process holds — there is no separate "weights" term to get wrong.
`activation_reserve` is `1.5 ×` a *measured* probe forward at the widest shape
the engine will run (one chunk window at `max_batch_size` in streaming mode; the
frontend's fixed window, else 30 s, in offline mode), floored at 256 MiB. The
unspent `1 − utilization` is the headroom for what the probe cannot see: CUDA
graph capture pools and allocator fragmentation.

The streaming pre-warm's graph pool is not left to that headroom, because it
grows with the slot count and the headroom does not: at `max_batch_size=512`
U2++'s pre-warm needed 2.3 GiB, the derived pool left 0.6, a capture ran out of
memory mid-way and the card ended full. Its graphs read the pool's addresses, so
it cannot be measured before the pool exists; it is priced from the plan it will
follow instead (`streaming_graph_reserve_bytes`): every capture keeps its input
window and output alive (the probe's per-row I/O, times the widths it captures
summed over the cache ladder of a stream at its block-table ceiling), plus two
activation peaks (at least 768 MiB) of shared intermediates, and that is held
back from the pool. The pre-warm captures widest and longest first, so later
captures carve their intermediates from blocks earlier ones freed: narrowest
first, the pool kept the sum of their transients (0.80 GiB at 512 slots, against
0.11 widest first). As a backstop, a streaming capture is declined -- that shape
runs eager and is asked again after 60 s -- when the device would be left with
less than the eager path's reserve; and an out-of-memory streaming forward,
which fails the cohort it was running, halves the forward width for the ticks
after it (rotating which streams wait a tick) until 100 clean ticks pass.

An AR family's prefill is measured too, because it is the one transient that
grows with the decoder-KV budget. It is one decoder forward over every row's
whole prompt, and admission prefills the rows it lets in together, so a budget
that admits more rows also makes their prefill wider. A second probe prefills
two rows, takes the decoder KV it wrote off the peak, and charges what is left
per row (113 MiB on Qwen2-Audio, linear from 1 to 16 rows). The budget for `R`
rows of `k` bytes, each with a prefill of `p` bytes, then satisfies:

```
R × k + 1.5 × max(encoder peak, R × p) ≤ total × gpu_memory_utilization − resident
```

Without it, int8 weights on Qwen2-Audio freed 6.6 GiB, and the budget admitted
26 rows instead of 15. Their 2.9 GiB prefill no longer fitted. On LibriSpeech
test-clean at `max_batch_size=32`, the int8 and fp8 runs had 133 prefills
rejected for OOM between them, and WER read 55 % and 30 %. The prefill reserve
(115 MiB per row) takes that budget to 23 rows, and nothing is rejected. bf16
stays at 15, because its prefill already fitted. The cost is concurrency: a
1,000-request int8 backlog that happened to fit without the reserve runs 2–3 %
slower at 23 rows.

The derivation is logged in full (`paged KV pool derived from VRAM: … | total=…
resident=… cap=… activation_reserve=… → available=… | streaming graph reserve …`)
so the numbers are auditable. Nothing is measured — and no probe forward runs —
unless a capacity was actually left unset. Both are unset by default.

`bytes_per_block` and `blocks_per_seq` are in the geometry the pool is built
with (`EngineConfig.streaming_cache_geometry`). For most encoders that is
`min(block_size_frames, chunk_size)` frames per page and, with unlimited history,
`max_blocks_per_seq` pages per stream. An encoder with a trained attention window
(Nemotron) instead pages by `chunk_size` and retains
`ceil(window / chunk_size) + 1` pages, so its derived pool is exactly that per
stream: 160 pages (0.23 GiB) at 32 streams, where sizing from the raw config gave
16384 (24 GiB).

On a non-CUDA device there is nothing to measure, so `max_num_blocks=None` sizes
the pool to its ceiling, `max_batch_size × blocks_per_seq`. On CUDA, when not even
the minimum viable pool fits, construction fails with the arithmetic and the
levers (`max_batch_size`, `num_left_chunks`, `gpu_memory_utilization`, or an
explicit `max_num_blocks`) rather than deriving a pool that OOMs at allocation
or degrades every transcript. `decode_kv_budget_gib=0` turns the byte budget off
outright; `None` derives it.

Worth knowing: on a large card the pool is usually capped by
`max_blocks_per_seq × max_batch_size`, not by VRAM (a 32 GiB card had 27 GiB
available and took 3 GiB). The engine logs when that happens — the remaining
lever is then the *per-stream* ceiling, not the pool size.

### Feature extraction

| Field | Default | Description |
|-------|---------|-------------|
| `feature_config` | `None` | The frontend and its parameters. `None` takes the checkpoint's `FeatureSpec`, else `FeatureConfig(dither=0.0)`: 80-dim log-mel FBANK at 16 kHz, deterministic. An explicit config wins over the spec, with a warning where the two disagree. See [features.md](features.md). |

### Decoding and detokenization

| Field | Default | Description |
|-------|---------|-------------|
| `decoder_type` | `"ctc_cuda"` | `ctc_cuda` (GPU CTC beam) / `ctc_wfst` (in-tree GPU WFST). |
| `ctc_decoder_config` | `None` (`GpuDecoderConfig()`) | GPU CTC config (beam, blank ID, thresholds). |
| `wfst_decoder_config` | `None` (`DecoderConfig(search_type="wfst")`) | GPU WFST decoder config. |
| `fst_path` | `None` | Required for `ctc_wfst`: a prebuilt `.img`, or a k2 `HLG.pt`, which is exported to an `.img` beside it on first use (that needs `k2`). |
| `rescoring_ctc_weight` | 0.5 | Attention rescoring: weight of the CTC score. |
| `rescoring_reverse_weight` | `None` | Attention rescoring: weight of the right-to-left decoder. `None` uses the checkpoint's trained weight; `0` skips the reverse pass. |
| `transducer_max_sym_per_frame` | 10 | Transducer: non-blank tokens one encoder frame may emit. |
| `unit_table` | `None` | Unit table to turn ids into text with. `None` uses the checkpoint's `TokenizerSpec`, else the `units.txt` / `words.txt` found in `ckpt_dir`. |
| `sentencepiece_model` | `None` | SentencePiece `.model` to turn ids into text with, for a checkpoint that ships without one or with the wrong one. Its piece ids have to be the ids the checkpoint emits. Where the checkpoint's own tokenizer says they are not, as WeNet's `units.txt` and Whisper's vocabulary do, that one decodes and a warning says so. A file that cannot be loaded stops the engine. |

`ctc_decoder_config`, `wfst_decoder_config`, `fst_path`, the two `rescoring_*` fields,
`transducer_max_sym_per_frame`, `max_new_tokens` and `llm_prompt` are aliases of
options the decode family declares, which `decode_options` sets as well and with
precedence ([decoding.md](decoding.md#per-family-options)).

### Derived properties

```python
subsampling_rate = 4              # Conv2dSubsampling
right_context    = 6
decoding_window  = (chunk_size - 1) * 4 + right_context + 1   # input frames per chunk
stride           = subsampling_rate * chunk_size              # frame advance
```

These are the values of a config on its own; once the checkpoint is loaded, the
engine replaces them with the encoder's and the streaming runtime's. The window
formula describes a **centred** subsampling front-end, which needs a
receptive field beyond its chunk. An encoder whose front-end it does not describe
overrides `BaseEncoder.streaming_geometry(chunk_size)` and returns its own
`(decoding_window, stride)` — for a *cached causal* subsampling those are equal,
because a chunk consumes exactly `chunk_size * subsampling_rate` frames with no
lookahead. That hook is also where an encoder **refuses** a chunk size it cannot
serve; the backend calls it once, at construction, so an unserviceable
`chunk_size` fails there rather than drifting silently at request time.

`build_cache_config(cache_spec)` derives a `CacheConfig` from the
loaded encoder's `CacheSpec` — including, when the encoder declares a trained
`fixed_attention_window`, the retained cache itself (see
`docs/cache_manager.md` §10.2: how much history the model may attend to is part of
its mask, not an operator preference, so `num_left_chunks` is ignored there and a
warning says so).

## 7. Usage Examples

### 7.1 Offline batch transcription

```python
import soundfile as sf            # soundfile and soxr: pip install "oasr-server[audio]"
import soxr
from oasr.engine import ASREngine, EngineConfig

engine = ASREngine(EngineConfig(ckpt_dir="/path/to/ckpt", service_mode="offline"))

# The engine is waveform-only — decode files yourself (here in the harness;
# in serving, oasr-asr does this at the entry point). It takes mono float32
# at the model's rate and does not resample.
def wav(p):
    x, rate = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return x if rate == engine.sample_rate else soxr.resample(x, rate, engine.sample_rate)

text  = engine.transcribe_offline(wav("audio.wav"))
texts = engine.transcribe_offline([wav(p) for p in ("a.wav", "b.wav", "c.wav")])

# Everything a decode produces, not just the string:
from oasr.engine import DecodingOptions

(out,) = engine.transcribe_outputs(
    [wav("audio.wav")], streaming=False, decoding=DecodingOptions(word_timestamps=True)
)
for w in out.words or ():
    print(f"{w.start:6.2f}-{w.end:6.2f}  {w.confidence:.2f}  {w.word}")
```

### 7.2 Streaming, attached audio

```python
import soundfile as sf
import soxr
from oasr.engine import ASREngine, EngineConfig

engine = ASREngine(EngineConfig(ckpt_dir="/path/to/ckpt"))

def wav(p):
    x, rate = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return x if rate == engine.sample_rate else soxr.resample(x, rate, engine.sample_rate)

# All audio handed in up-front; engine splits it into chunks and runs to
# completion (real-time clients instead use add_streaming_request + feed_chunk).
texts = engine.transcribe([wav(p) for p in ("a.wav", "b.wav", "c.wav")], streaming=True)
```

### 7.3 Streaming, chunk-by-chunk feed (real-time serving)

```python
rid = engine.add_streaming_request()
for chunk in mic_chunks(samples_per_chunk=4000):
    engine.feed_chunk(rid, chunk, is_last=False)
    outputs = engine.step()           # may return partial transcripts
    for o in outputs:
        if o.request_id == rid and not o.finished:
            print("partial:", o.text)

engine.feed_chunk(rid, last_chunk, is_last=True)
final = engine.run()                  # drain until finalised
```

### 7.4 Offline and streaming side by side

An engine serves one mode; a request of the other kind raises `ValueError`.
Both modes in one process take two engines, each with its own weights and
caches:

```python
offline = ASREngine(EngineConfig(ckpt_dir=..., service_mode="offline"))
streaming = ASREngine(EngineConfig(ckpt_dir=..., service_mode="streaming", max_batch_size=8))

offline_texts   = offline.transcribe_offline([wav(p) for p in offline_paths])
streaming_texts = streaming.transcribe([wav(p) for p in streaming_paths])
```

Served, they are separate processes: `oasr-server --replica-set` puts both modes
behind one port ([serving.md](serving.md#both-modes-behind-one-port)).

### 7.5 Selecting GPU CTC

```python
from oasr import GpuDecoderConfig

engine = ASREngine(EngineConfig(
    ckpt_dir=...,
    decoder_type="ctc_cuda",
    ctc_decoder_config=GpuDecoderConfig(beam_size=10, blank_threshold=0.95),
))
```

## 8. Error Handling and Edge Cases

| Situation | Behaviour |
|-----------|-----------|
| `feed_chunk` for unknown / finalised id | `KeyError` from `Scheduler.find_request → None`. |
| A stream fills its share of the paged pool | With unlimited history, the backend marks it `cache_exhausted` before its next forward, and the executor finalizes it with the transcript so far, `finish_reason="length"`, and the place it stopped at in `audio_read`. `ASREngine.max_stream_seconds` is where that will be. Audio fed past it can go into a new stream, which is what `/v1/realtime` does. The share is `min(max_blocks_per_seq, max_num_blocks // max_batch_size)` blocks ([§6.1](#61-vram-aware-capacity-sizing)). `recycle_streaming_history=True` drops the stream's oldest block instead. With a bounded history (`num_left_chunks >= 0`) the oldest block is always recycled, and `CacheConfig` refuses at construction a pool that cannot hold every stream's window. |
| A stream ends with less than one window of audio left | The closing silence (`finalize_silence_pad`) fills the window, so it is forwarded like any other; a tail of that silence shorter than a window is skipped. With the padding off, `_forward_single` forwards the short window as it is, and drops one shorter than the encoder's minimum (`right_context + 1` frames; a whole window for an encoder that declares its geometry). |
| Less than one window buffered, more audio to come | The stream is not forwarded in this step; it waits for more audio. |
| First chunk of a paged stream | Admission has zeroed the stream's row of the persistent `block_table` and `cache_seqlens` and its slot of the convolution cache, so the first forward needs no special case. |
| `ckpt_dir` missing required files | Fails fast inside `load_pretrained` (out of engine scope). |
| Unsupported `decoder_type` | `EngineConfig` raises `ValueError` when it is built. |
| Aborting a running stream | `abort_request` removes it from the scheduler and frees its decode state (`OutputProcessor.free_session`) and its cache (`ModelRunner.free_stream`). |
| Audio sample-rate mismatch | `ValueError` at admission: the engine does not resample. The `oasr-server` front-end does, before the audio reaches it. |
| The oldest offline request has waited `max_wait_time` | The next batch contains it, and ships at whatever size it has rather than wait for a `preferred_batch_size`. `bucket` and `sjf` fill that batch oldest first without their padding guards, so it may be highly padded. Acceptable to bound starvation. `window` keeps its guards. |
| More waiting streams than free slots | Admission is bounded by `max_wait_time`: overdue streams are admitted first, oldest first, and only the rest are length-sorted. |

### Thread safety

`ASREngine` is thread-safe. Every public entry — `add_request`,
`add_streaming_request`, `feed_chunk`, `abort_request`, `step`, `run`,
`num_running` / `num_waiting`, and `transcribe` (which composes them) — acquires
the engine's **re-entrant** lock (`run()` re-enters to call `step()`).
Uncontended cost is negligible next to GPU work. Two entries need no lock:
`new_audio_buffer`, which holds only `cuda_work()`, and `set_upstream_waiting`,
which writes one integer. Under `overlap_admit`, `add_request` returns without
it: a daemon thread prepares the request and the next `step()` admits it. In
that mode, and with offline `vad.mode="segment"`, `run()` takes the lock once
per step rather than for the whole run, so other threads can submit meanwhile.

That lock is a `CudaWorkLock`: holding it also holds the *shared* side of the
process-wide capture guard (`oasr/utils/capture_guard.py`), whose *exclusive*
side every CUDA-graph capture takes. Torch captures in global mode, where an
allocation, a pinned-memory request or a sync from any other thread fails and
invalidates the capture. The guard therefore keeps every capture apart from
every other thread's CUDA work: another engine's steps, its weight loading, the
offline VAD detector's batches (`cuda_work()`), and `new_audio_buffer` from a
decoding thread. Shared holders still overlap each other. A capture that starts
inside a step upgrades in place. A waiting capture holds back new shared
holders, so busy workers cannot starve it. New CUDA work on a new thread must
hold `cuda_work()`.

It guards two pieces of mutable state:

1. the scheduler queues — `_streaming_waiting`, `_offline_waiting`, `_running`,
   `_index` in `oasr/engine/scheduler.py`;
2. per-request audio — `request.audio_chunks` and `request.audio_final`, mutated
   by `feed_chunk` and concurrently read and popped by `step()`.

**The lock is coarse on purpose.** `step()` holds it for the full step, so a
concurrent `feed_chunk` from another thread waits up to one step. That is
acceptable because the GIL serializes Python anyway and CUDA releases it during
the forward — the lock makes data-structure consistency explicit rather than
buying parallelism. A finer split (scheduler-only lock, per-request audio locks,
dropping the lock during forward/decode) is possible but has never been the
bottleneck.

**Do not add threads inside one engine to gain throughput** — CPython's GIL means
it cannot work, and the engine is GPU-bound and already batching. Horizontal
scale is more processes: `oasr-server --gpus` starts one per GPU
(`--processes-per-gpu` for more, which streaming can use) and routes to them;
see [serving.md](serving.md#multi-gpu-topology).

Under serving, the PyO3 dispatcher is the only Python caller and runs
single-threaded; HTTP and gRPC handlers stay on tokio and never touch the GIL.

Concurrency tests live in `tests/engine/test_concurrent.py` behind the
`concurrent` marker and cover a 16-thread stress on `add_streaming_request`,
feeders racing aborters on a shared request-id pool, and concurrent readers of
the queue-depth properties:

```bash
pytest tests/engine/test_concurrent.py -m concurrent -v
```

### Failure isolation

An exception escaping `step()` becomes an INTERNAL error for **every** in-flight
request, so both executors contain it instead.

| Executor | Policy | Why |
|---|---|---|
| `OfflineExecutor` | Re-runs a failed micro-batch **one request at a time**, so only the culprit is rejected. An **out-of-memory** batch is instead run again as two halves, once: a half that fits is answered and one that does not is rejected. The next batches are then formed at half that width, doubling back after 100 clean ones. An AR family's prefill that cannot reserve its decoder KV rejects its micro-batch whole | Retrying a row at a time under memory pressure is how one over-large request cascades; rejecting the batch whole and forming the next at the same width failed batch after batch on a server at the edge of its memory |
| `StreamingExecutor`, feature extraction, forward and decode | Fails the whole cohort of the call that raised. An out-of-memory forward also halves the width forwarded per tick, doubling back after 100 clean ticks | The batched forward has no per-stream boundary, and retrying per stream would double-commit the chunk for streams that already advanced |
| `StreamingExecutor`, opening a stream, closing a turn, finalizing | Fails **that stream** | Each has a per-stream boundary. A cohort's caches are allocated in one call; when it raises, what it had given out is taken back and each stream is opened on its own, so the one the pool cannot hold is the one that fails. Finalization asks the family once for every stream ending in the tick (`DecodeStrategy.finalize_each`), and per stream when that batched read-back raises |
| AR decode (`IncrementalArStrategy.advance`) | Fails the **decode group** whose step raised, returns its decoder KV, and keeps advancing the others; rows that finished before the failure keep their finals | A group's rows share one batched forward, and its partly-written step cannot be replayed. A dense merge that fails part-way fails the group it was merging into, whose cache it had begun to release |

Terminal outputs carry `finish_reason="error"` plus `RequestOutput.error_stage`,
which becomes the `stage` label on the `oasr_requests_failed_total` metric
(`offline_prep`, `vad`, `offline_forward`, `offline_oom`, `prefill_oom`, `decode_step`,
`decode_oom`, `streaming_forward`, `streaming_features`, `streaming_allocate`,
`streaming_turn`, `streaming_finalize`) — see [serving.md](serving.md).
`offline_prep` needs `overlap_admit` or offline `vad.mode="segment"`. Without
them, a waveform that cannot be prepared raises to the admitting caller. With
them, the caller already has the request id, so the failure is answered as an
output. `vad` is the same for a detector call that raised. That detector runs
batched, off the admitting thread unless the engine is idle
([vad.md](vad.md)); a request it holds counts as waiting and can be aborted.

#### A device that has died

Isolation assumes the next request can succeed. After a sticky CUDA error -- a
device-side assert, an illegal address, a lost GPU -- none can: the context is
unusable for the life of the process, and isolating each failure would answer
every later request with an error from an engine that keeps ticking.

So the engine asks the device (`oasr/engine/health.py`). After any step that
failed a request, and as the first statement of each handler in the table
above, it runs one kernel on a tensor it owns and waits for it. A live device
answers in tens of microseconds and the handler carries on. A dead one makes
`step()` raise `EngineDeadError`, and from then on every entry point refuses:
`step`, the admissions, `feed_chunk`. `ASREngine.dead_reason` says why, and
`ASREngine.health_check()` runs the same probe on demand (the serving
dispatcher calls it while idle). The error's text only names what happened;
whether the engine is dead is the probe's answer. Out of memory is not death:
the probe allocates nothing, so a full device still answers.

Two engines in one process share the device's context, so the death one finds
stops both.

The check comes *first* in each handler for a reason that is PyTorch's:
freeing a page-locked host tensor on a dead context throws inside a destructor
and ends the process (`std::terminate`). The engine frees such tensors
constantly -- a request's audio, a collate's lengths. Raising before the
clean-up, and keeping the failing exception and its frames alive, is what lets
the server answer the requests in flight before it exits. `abort_request` and
`shutdown` release nothing on a dead device, and `new_audio_buffer` offers no
page-locked memory. A program that embeds the engine should leave with
`os._exit` after `EngineDeadError`, for the same reason. None of this is a
guarantee: a buffer released on the ordinary path between the fault and the
first call that reports it still ends the process the hard way. That is an
exit with a failure status too.

`ASREngine.last_step_failed_everything` is the softer signal: the step
finished at least one request and failed all of them for an engine reason (not
`*_oom`, and not `offline_prep` or `vad`, which are the request's). One such
step proves nothing. The serving dispatcher counts a run of them
([serving.md § When the engine fails](serving.md#when-the-engine-fails)).

## 9. Performance Considerations

1. **Streaming throughput is dominated by `_forward_batched_paged`.**
   Pick `max_batch_size` to fit the GPU. Larger batches amortise launch overhead but spread per-step
   latency.
2. **A second CUDA stream overlaps features with the forward.** Streaming,
   `_feat_stream` runs the fbank kernel, and the default stream waits for it
   before the next forward reads `feature_buffer`. Offline, `_collate_stream`
   collates the next micro-batch (padding and fbank) while the current one is
   in its forward (`offline_collate_prefetch`, one-shot families), and that
   batch's own forward waits on the event the collate recorded.
3. **Per-step host→device metadata goes through `oasr.utils.staging.to_device`.**
   Slot ids, block ids and per-row offsets are built host-side every step, and
   CUDA synchronises the stream before staging a *pageable* copy — so the
   obvious `torch.tensor(ids, device="cuda")` costs whatever is queued, not the
   40 bytes it moves. One sat immediately after the streaming encoder forward,
   which meant the host waited out that forward on every step and could never
   run a step ahead of the device. `to_device` builds the tensor in pinned
   memory and copies it `non_blocking=True`; readers on the same stream need no
   further ordering, readers on another stream need the usual `wait_stream`.
4. **Offline batches are length-sorted within a window** (`schedule_policy`
   `"window"`, the default; [scheduler §4.1.1](scheduler.md)). With the forward
   graph-captured, a batch's padding is GPU time: FIFO batches of 32 LJSpeech
   utterances computed ~1.48× the useful frames. Choosing each batch as the
   least-padded length-run that contains the oldest request, from the oldest
   `4 × max_batch_size`, measured **1.27×** offline Conformer throughput (1.32× on
   the transducer, whose greedy loop also runs to the batch's longest row) with
   the accuracy gate unchanged. `max_batch_frames`, `max_offline_pad_ratio` and
   `length_bucket_ratio` bound its runs as they bound the other policies'
   batches.
4a. **A Python scalar written through an index into a CUDA tensor blocks the host.**
   `t[i, j] = 0` and `t[idx_t] = 0` both lower to a *pageable* 4-byte
   host-to-device copy, which waits for everything queued on the stream —
   measured 41.6 ms of host blocked behind queued GEMMs, against 0.04 ms for the
   same write with a device scalar, `fill_` on a slice, or a staged index. The
   cache manager's admission and eviction paths did this once per admitted
   stream and once per step for every capped-history stream; see
   `AttentionCacheManager._zero`.
4b. **The offline decode read-back is collected a tick late**
   (`offline_decode_overlap`, with `offline_collate_prefetch`). A blocking
   read-back ends a tick with the GPU's queue empty, so its host tail — token
   extraction, detokenization, finalisation — ran in front of an idle GPU (~1.1 ms
   of a ~9.3 ms Conformer tick at `B = 32`). A family that implements
   `DecodeStrategy.decode_offline_async` (GPU CTC, the transducer's fused greedy
   decode, attention rescoring) queues its read-back into pinned memory behind an
   event; the executor collects it on the next tick, after that tick's forward and
   decode are queued. **1.09–1.17×** on Conformer offline
   (`B = 64 … 1`), transcripts unchanged. Two details carry it: the CTC offline
   launcher no longer reads the selected-frame count back to size its tile loop
   (the fused kernels mask per row, so it loops to the input length), and a batch
   with nothing staged behind it is collected in its own tick — otherwise a lone
   request's result would wait a tick and an issue-only tick would read as idle
   to the serving dispatcher.
   The GPU CTC family also *issues* the beam search on a side stream
   (`CtcGpuOptions.side_stream`, default on): it keeps one CTA per row while it
   walks the frames, and with the narrow batches a backlog forms it held the
   next forward back from most of the GPU. Beside it, that forward fills the
   idle SMs: **1.13×** at 64 clients and **1.06–1.10×** at 256 (U2++, H100,
   dev-clean in process), neutral at 4 and 16 and 1–1.5 % slower at one
   client, transcripts bit-identical. The transducer's fused greedy decode has the
   same option (`TransducerOptions.side_stream`), for a stateless predictor.
   See [decoding.md](decoding.md#the-offline-ctc-beam-search-runs-beside-the-next-forward).
5. **The Python heap is frozen after construction** (`gc_freeze`). A full
   garbage collection over the constructed engine's ~440k tracked objects stops
   the step loop for **162–170 ms**, a tick in which every stream stalls; frozen,
   collections walk only what was allocated since. Refcounted across engines in
   one process (`oasr.engine.gc_freeze`); a dropped engine still returns its
   device memory through reference counting.
6. **NVTX profiling.** With `OASR_NVTX=1` the step loop emits NVTX ranges:
   `engine.step`, and inside it `streaming.schedule` / `allocate_stream` /
   `forward_streaming` / `extract_fbank` / `decode_streaming` /
   `finalize_streams`, or offline `offline.collate` / `offline.forward` /
   `offline.decode` (`offline.prefill` for an AR family) / `offline.finalize`.
   Capture with `nsys profile`/`ncu` to get per-stage timing without touching
   code.
7. **The offline forward is CUDA-graph captured too** (`use_offline_cuda_graphs`,
   `oasr/engine/offline_graph.py`). It was not, for a long time, and the gap was
   large: at `B=1` one offline forward issued ~437 kernel launches for **0.99 ms**
   of GPU work and took ~9.7 ms, so eager wall time stayed flat from `B=1` to
   `B=32` — the signature of a host-issue-bound path. Capture is worth
   **7.1x / 3.1x / 1.3x** at `B=1 / 8 / 32` on the u2++ Conformer and
   **6.7x / 3.4x / 1.5x** on Zipformer-large, transcripts unchanged. At `B=64` it
   is a ~2% *loss*: the host already keeps up there, so the copy into the static
   input buffer and the clone out are pure additions. Exclude the widest widths
   with `offline_graph_batch_buckets` if you serve them.

   Three things about the shape space are worth knowing before tuning it:

   * **One backlog needs few shapes.** 200 mixed-length utterances at
     `max_batch_size=32` produce **3** captured shapes, not hundreds, because the
     scheduler length-sorts and bucket-fills before the forward ever sees a
     batch. A server under changing load meets many more (below).
   * **`preferred_batch_size` is not the lever it looks like.** It changes the
     captured shape count not at all (the B axis was already 2 wide), and a
     *single* preferred value costs a `max_wait_time` stall on every queue drain
     — measured 3.4x slower end-to-end, recovered entirely by lowering
     `max_wait_time`. Use it for admission shaping, not for capture control.
   * **Sequence packing has a space of its own.** A packed micro-batch is one
     gapless row, so its shape is a token count and a longest segment, not a
     `(B, T)` pair: no key here describes it. An engine that packs captures
     it by token count instead (*The packed forward is captured by token
     count*, below).

   Padding is applied on **both** paths, not just the captured one. An encoder
   need not be invariant to trailing padding and the shipped ones are not —
   Zipformer's `SimpleDownsample` fills its last window by replicating the final
   frame — so if only the graph padded to a bucket, an utterance would decode
   differently depending on whether its shape happened to be captured. See
   `GraphedOfflineForward.pad_time`.

   **Captures are bounded in bytes, not only in count.** An eager forward cannot
   use a byte of a capture pool, and every shape the cache does not serve runs
   eager. So a capture is kept only if the device still has `1.5 ×` the largest
   forward measured so far (and at least 256 MiB) free afterwards. Otherwise that
   shape runs eager and is counted under `fallback_budget`, as is every shape at
   least as wide and as long, without another warm-up. A refusal lasts a minute;
   after it a lazy cache measures the shape again. The cost comes from a
   measurement: the capture's warm-up forward, run from an emptied cache, takes
   from the driver what the capture then adds to the pool, to 0.01 GiB at the
   sizes that matter (Nemotron, `B=64`: 6.21 / 7.17 / 9.11 GiB vs
   6.21 / 7.17 / 9.10 GiB).

   Without the bound, Nemotron at `max_batch_size=64` on LibriSpeech test-clean
   grew the pool to 24.3 GiB in four shapes, and the fifth capture ran out of
   memory. Every eager micro-batch after that was rejected, and 2,229 of 2,620
   transcripts came back empty. With the bound, the pool stops at 15.3 GiB and
   nothing is rejected. A capture that runs out of memory anyway turns the cache
   off, and then releases the captures it already holds, because a cache that is
   off never replays them. The packed, NAR and decoder caches do the same, the AR
   decoder's and the transducer's through one function
   (`capture_recovery.release_after_capture_oom`). The streaming encoder's caches
   stop capturing too, but keep replaying the shapes they hold. The bound reads free
   VRAM at capture time. Memory an AR family's decoder-KV budget has promised but
   not yet allocated therefore looks free to it.

   **Captures share their static inputs and outputs.** A graph replays the
   addresses it was captured with, so its inputs and outputs cannot move. They
   need not be its own, though. Replays run one at a time on one stream, each
   one rewrites its whole input view first, and its outputs are cloned out
   right after. So every capture views the same buffer per role, from offset
   0: the features, the lengths, and each forward's two outputs. The graph
   writes the forward's outputs into those buffers. The CTC head puts its
   log-probs there itself (`forward_offline(..., out=)`, declared by
   `BaseHead.takes_out`), and any other forward's outputs are copied. The
   blocks the forward allocated are then free once its capture ends, and the
   next capture reuses them. When each capture kept its own outputs, they were
   98 % of the pool: U2++'s 330-shape start-up plan held a 14.6 GiB pool and
   0.9 GiB of per-shape inputs, for a largest forward of 1.6 GiB. Shared, the
   same plan holds a 1.6 GiB pool and 0.3 GiB of buffers. Transcripts were
   identical on dev-clean and on 1000 LJSpeech clips at 1–4096 clients.
   Throughput was unchanged: within 1 % on dev-clean, and within run-to-run
   spread on LJSpeech. The buffers are sized at start-up for the plan's widest
   batch at its longest length. A lazy cache at least doubles them when a
   longer shape arrives, and that growth counts against the memory bound.

   **Captures wait out a backlog** (`offline_graph_defer_when_backlogged`). A
   capture holds the step it lands on for ~100 ms (20–218 ms by shape on U2++,
   H100) against 1–27 ms for the forward it replaces, and every request waiting
   behind that step waits too. Under a backlog the engine is throughput-bound,
   where the host issue time a graph removes is the least of what limits it. A
   cold `oasr-server` measured it: 256 closed-loop clients spent 10–45 % of
   each 10 s window capturing (the default ladder has 448 keys per forward, so
   new ones kept arriving for minutes), and a burst of 1000 requests most of its
   span. So while `max_batch_size` requests wait behind the forward, a shape
   with no capture yet runs eager and is counted under `fallback_deferred`; it
   captures the next time it is seen without a backlog. Over two A/B pairs,
   256 clients went from 16.4k/16.8k to 21.1k/21.9k RTFx (offline graphs off:
   22.5k/22.9k) and the burst from 5.2k/5.5k to 6.9k/8.7k. The waiting count
   includes the batch read back behind the forward. Without it, 256 clients
   reached a full batch at only a third of the forwards, because the pipeline
   holds the rest, and the rule changed nothing.

   Under `oasr-server` the count also includes the requests the front-end has
   accepted and not yet submitted, whose bodies are still uploading or whose
   audio is still decoding (`ASREngine.set_upstream_waiting`;
   [`serving.md`](serving.md) § The dispatcher). The engine cannot see them,
   so without them the first request of a burst found an idle engine. Its
   shape was captured while the rest of the burst queued behind the GIL. Each
   of six measured 1000-request reps opened with a 35–100 ms capture, against
   one in six with the count. The count still misses a burst whose first
   requests arrive on connections already open while the rest are still
   connecting, because the front-end counts a request only once its handler
   runs. The first rep after a 32-request warm-up saw 31–69 at its first
   forward and captured in three runs of four. The third rep of each run, by
   which the burst's other shapes are warm, went from 13.8k/14.0k to
   20.9k/20.3k RTFx (offline graphs off: 20.4k). The first two reps did not
   move; eager is as slow there, and the first opens ~970 new connections. The burst as a whole gained 1.10× (1.19× and 1.02× over two A/B
   pairs). 256 clients and the 1–128-client sweep were unchanged, and in the
   sweep deferral engaged no more often (0–2 of ~30,000 forwards).

   This moves captures rather than removing them. Under sustained backlog the
   engine runs nearly eager: 14–20 graphs were live after 50 s at 256 clients,
   against 118–133 without deferral. The lighter load that follows then
   captures those shapes. Over one server's life (the burst, 256 clients, then
   1–128 clients), 271–277 captures took 17–21 s against 284–286 and 23–25 s,
   but the 1–128-client sweep paid 15–17 s of them against 8. At 16–64 clients
   it ran 7–8 % slower, with a 2–3× p99. From a fresh server, below a full
   batch in flight, the rule never engages (0–1 of ~23,000 forwards), and
   throughput at 1–128 clients was within run-to-run spread.

   **Or capture at start-up only** (`offline_graph_capture="startup"`). The
   engine then captures the whole plan, every batch bucket times every frame
   bucket, before it reports ready, and never captures again. A batch pads up
   to the nearest captured shape. A batch wider than the widest bucket or
   longer than the longest runs eager, and so does a planned shape that did
   not fit in memory. Each is counted (`fallback_oversized`,
   `fallback_budget`, `fallback_unplanned`). Nothing is left to defer, no
   request waits on a capture, and the graph pool has its final size from the
   first request. The widths are `offline_graph_batch_buckets`, by default a
   dense ladder to 64: powers of two and the widths half-way between
   (`1, 2, 3, 4, 6, 8, … 48, 64`), up to `max_batch_size`. A width costs
   start-up time here, not a capture on live traffic, so a batch of 33 pads to
   48 rather than 64. The lengths are `offline_graph_frame_buckets`, by
   default the 64-frame ladder up to `offline_graph_prewarm_seconds` (35 s)
   of audio and never past `offline_graph_max_frames`. `oasr-server` runs
   this mode by default in offline mode;
   `--offline-graph-capture lazy` turns it off.

   The plan captures the narrowest width first, and each width's longest
   frame bucket first. When memory runs short, the widest batches, which gain
   least from a graph, are the ones left eager. Each width's shorter shapes
   still reuse the pool its longest one grew. An AR family's decoder-KV
   budget is left free on top of the eager reserve, because that pool is
   built later. Under sequence packing the plan is the packed cache's token
   ladder instead, captured largest first.

   Measured on U2++ / H100 under `oasr-server`, two start-up runs against one
   lazy run, all three interleaved. The start-up plan was widths 1–32 by the
   64-frame ladder to 35.2 s: 330 shapes, captured in 9.5 s, with a 14.6 GiB
   pool, 1.6 GiB since the captures share their outputs. Against lazy capture:

   * 64 clients: 15.3k/15.2k RTFx against 12.1k, p99 46 ms against 127 ms.
   * 128 clients: 18.2k/17.3k against 16.4k.
   * 4 clients: +4–6 %.
   * 16 clients: p99 23 ms against 42 ms.
   * A 1000-request burst: 14.6k/14.4k against 13.7k.
   * 256 clients and 1–2 clients: equal.

   The 1000 transcripts were identical in every run.

   **The widths go to 64 now, with the backlogged padding guard.** Width 64
   once lost 13 % at 64 clients under `oasr-server`, where batches of about 40
   rows padded up to it. The dense ladder pads them to 48 instead. Under a
   backlog the padding guard (`max_offline_pad_ratio_backlogged`,
   [scheduler.md §4.1](scheduler.md)) narrows a GPU-bound batch to 1.25×
   padding, and the dense ladder then pads the narrow batches it forms by
   little. Neither does much alone. In process, the ladder to 32 changed
   nothing measurable at 64 clients, and the guard with widths to 32 gained
   only 4 % at 256 clients, whose ~41-row batches ran eager past 32. Together, on U2++ / H100
   under `oasr-server` at `--max-batch-size 64`, two lifetimes against four:

   * 64 clients: 24.5k RTFx against 15.4k (+58 %), p99 36 ms against 46 ms.
   * 128 clients: 31.9k against 17.9k (+78 %).
   * 256 clients: 38.1k against 21.5k (+77 %), p99 97 ms against 132 ms.
   * A 1000-request burst: 20.2k against 15.1k (+34 %).
   * 1–16 clients: within −1 % to +5 %.

   No graph fallback was counted, against 10,891 batches run eager as
   `oversized` before, and the 1000 transcripts were identical. In process,
   Zipformer gained 51 % at 64 clients, the pruned transducer 79 %, Nemotron
   13 %, Paraformer 10 % and Whisper 10 % (on LJSpeech, inside its 30 s
   window), each within 3 % at 16 clients.

   The cost is start-up and pool. U2++ captures 660 shapes in about 21 s with
   a 3.2 GiB pool, against 330 in 10 s with 1.6 GiB. The larger encoders double
   too: Zipformer 20 → 42 s and 3.1 → 6.1 GiB, Nemotron 19 → 44 s and
   4.5 → 9.0 GiB. `offline_graph_batch_buckets` and
   `offline_graph_prewarm_seconds` trade them back.

   `offline_graph_max_padded_frames` sends a batch to eager at its own width
   when the bucket it would replay is padded past that many frames (bucket
   width × padded length), counted as `fallback_padding`. Alone, a replay of
   this forward turns GPU-bound at ~57k frames: 49 rows replayed at width 64 took
   1.26× eager at 49. Under the guard and the dense ladder, limits of 64k and
   96k changed nothing measurable. Eager also costs the host about 7 ms per
   forward, which the step loop needs, so the limit is off by default.

   Fewer frame buckets now save only start-up time. Nine buckets
   (`256,512,768,1024,1536,2048,2560,3072,3520`, 54 shapes) took 2.1 s, and a
   2.8 GiB pool while each capture kept its own outputs. Shared, their pool is
   1.6 GiB, the same as the full ladder's, because a pool holds about one
   forward however many shapes reuse it. They matched the ladder at 1–16
   clients but lost 5–7 % at 32–64, 9 % on the burst, and
   13 % at 256 (19.0k against 22.0k). Padding to a bucket applies on the eager
   path too. That is the likely reason the 256-client case lost most: nearly
   all of its batches are wider than 32 and run eager.

   **Paraformer's decode is captured too** (`oasr/engine/nar_graph.py`). Behind
   the captured encoder, the CIF predictor and the 16-layer NAR decoder issued
   about 340 launches per request, which held a single request at ~10 ms
   whatever its length. The decoder's width is the token count, which only the
   predictor knows, so the decode is two graphs. The predictor's weights replay
   at `(B, T)`. The host reads back the per-row token counts, the one read the
   eager path made as well. Then CIF integration, the decoder and the greedy
   pick replay at `(B, T, U)`, with `U` rounded up to a multiple of 8. A graph
   at a fixed `U` would not do: at `B=64` the decoder's GPU time grows with `U`
   (2.33 / 3.10 / 4.79 ms at 17 / 32 / 64 tokens), and rounding to 8 costs
   about 1 %. The rounding applies on the eager fallback too, for the same
   reason as the frame padding above. The rows past a row's count are masked,
   but the width changes the decoder's GEMM shapes.

   Measured on `paraformer-zh` (bf16, AISHELL-1, four interleaved rounds):
   single-request p50 10.0–11.5 → 3.8–4.0 ms, and a 512-request backlog
   2,028–2,149 → 2,354–2,454 req/s. All 6,920 test-set transcripts are
   unchanged. A new shape costs its first request about 20 ms of capture, once.
   The whole test set needed 16 shapes and a 0.19 GiB pool. The cache follows
   the encoder cache's switches and bounds (`use_offline_cuda_graphs`,
   `offline_graph_max_frames`, `offline_graph_max_captures`,
   `offline_graph_evict`) and its memory rule. It stages the encoder output in
   one shared buffer rather than one copy per shape. Deferring the decode's
   read-back behind the next micro-batch (`decode_offline_async`) gained
   nothing: the count read-back already waits for each batch's encoder.

   **The packed forward is captured by token count**
   (`oasr/engine/packed_graph.py`). Under `enable_sequence_packing` a
   micro-batch is one gapless row, so the key is the row's token count, rounded
   up a ladder of eight buckets per octave: 4 to 32 in steps of 4, then steps of
   an eighth, to `max_packed_frames` (72 buckets to 8,192). A bucket runs at a
   fixed *capacity* (`PackedCapacity`): its tokens, `max_batch_size` rows, a
   segment count and a longest segment. The tokens that fill a batch up to its
   bucket are segments of their own, at positions from zero, so attention and
   the convolution keep them apart from every utterance. The host-planned
   layout reaches the device in one pinned copy and is rewritten whole on every
   replay, so a graph serves any batch its bucket holds.

   A replay is the eager forward at the same capacity, bit for bit, and a miss
   runs that eager forward, not the batch's own extents. The miss can be a cold,
   deferred or saturated bucket, or one memory could not hold. On U2++ the two
   extents round differently below about five rows, because a GEMM's
   configuration follows its row count, and an utterance must not decode
   differently for having had a graph. Only a batch no bucket holds runs the
   exact packed forward, counted as `fallback_oversized`: more tokens than
   `max_packed_frames`, or a segment longer than `offline_graph_max_frames`
   gives.

   For a family that decodes from the hidden states, the same cache captures the
   encoder alone (`encoder_only`). A batch with per-row conditioning (a request
   that names Nemotron's language) runs its capacity eagerly, as the padded
   cache runs it eagerly.

   The capture modes, the cap, eviction, deferral, `capture_after` and the
   memory rule are the padded cache's. `stats()` reports the same counters, so
   the metrics are unchanged. The start-up plan is the whole ladder, captured
   largest first so that the shared buffers are sized once. On U2++ / H100 at
   `max_batch_size=16` that is 72 buckets in 2.2 s with a 0.54 GiB pool. The
   scheduler drops its padding guards for a packing engine, since no padded
   frame is computed, and the executor caps a packed selection at its share of
   the pipeline instead, which keeps the prefetched tick from draining under a
   closed loop (see `scheduler.md`).

   End to end, in process on an H100 (U2++ fp16, LibriSpeech dev-clean, closed
   loop, `max_batch_size=64`, start-up capture), packing with these graphs
   against the padded graphs: +4 % RTFx at one client, +12 % at 4, +37 % at 16,
   +36 % at 64, +26 % at 128 and +12 % at 256, at the same word error rate.
   At 256 clients both arms keep the GPU busy. Packing took 22 % off the
   encoder's GPU time there, but the CTC beam search took 18 % more: it decodes
   a row's frames in sequence, so a batch costs it about its longest row, and
   the token budget cut the load into 77 batches to the padded path's 61. A
   wider budget, which makes fewer, was no faster (`max_packed_frames=16384`:
   +1 % at 128 clients, −8 % at 256). Start-up captures 72 buckets in 2.4 s
   against the padded plan's 660 shapes in 21 s, and the engine peaked at
   2.5 GiB reserved against 7.0 GiB.

   Through `oasr-server` a burst gains 36 %, but a closed loop below saturation
   gains less than in process: +18 % at 16 clients, +40 % at 32, +11 % at 64.
   The dispatcher ticks back to back and each tick takes what has arrived,
   about 10 rows at 64 clients against 21 in process. At that width a tick
   costs about 3 ms in either arm, so its fixed cost, not the forward, sets the
   throughput.

8. **The streaming graph ladder is pre-warmed exhaustively, and that is what
   flattens the tail.** The paged runtime's graph is keyed
   `(B, T_input, cache_t1_bucket, shared_positions)` (the last: whether one
   position table serves the whole batch) and a miss captures a graph *on a live
   tick*, at ~30 ms. The cache and batch axes used to be under-covered:

   * `cache_t1` was rounded to a flat 64 frames. With the default
     `num_left_chunks=-1` that axis is **unbounded**, so a long stream reached a
     new bucket every 64 encoder frames and captured a graph for as long as it
     ran — measured on a 120 s stream, 48 captures over 191 ticks, a capture on a
     **quarter of all ticks**, and it never settled (24 in each half of the run).
     `streaming_graph_cache_growth` makes the rungs geometric above 512 frames,
     turning that into 11–16 rungs that cover a stream's whole life. The trade is
     a wider over-read of the paged K/V, measured at **~1 %** of streaming
     throughput, because a replay only grows 1.04 → 1.41 ms from an empty cache
     to 82 s of history while an eager forward is flat at ~12 ms.
   * with history eviction (`num_left_chunks >= 0`, or
     `recycle_streaming_history`) the axis was unbounded for a different reason:
     `cache_t1` was the stream's *offset*, which keeps growing after the cache
     stops. It is the cached length now (`AttentionCacheManager.cached_frames`),
     which eviction holds at `max_logical_blocks - 1` blocks, and an evicting
     stream's ladder is built to exactly that, so it is a handful of rungs the
     pre-warm covers. Positions are unaffected: they start at
     `offset - cache_seqlens` per row.
   * the batch axis was pre-warmed at `{1, max_batch_size}` only, so every active
     width between them captured on first appearance. It now covers every width a
     step can run at: the padding ladder below, or every width with padding off.

   The rung is also the width the eager fallback runs at (a saturated cache, a
   failed capture, graphs off): it is chosen before the graph/eager branch, like
   the offline padding above. The fallback used to run at the exact cached length,
   which sizes the positional projection and the bias matmul differently, and in
   fp32 a 2.5-minute stream then differed from its graph replay on 909 of 991
   chunks.

   Together: **p99 31.4 → 3.2 ms** on long streams and **max 32.6 → 4.0 ms** at
   sustained concurrency 16, with zero live-tick captures in both. The cost is
   startup — ~25 ms and a few MiB per shape — bounded by
   `streaming_graph_max_shapes`. Transcripts are unchanged.

   **The width axis is a ladder, not every width**
   (`streaming_graph_pad_batch`, auto). Every width × every cache rung is 576
   shapes at `max_batch_size=64` — over the 512 budget, so the draining tail ran
   eager. A cohort is now padded up to the next power-of-two width through a
   **padding lane**: one slot row past `max_batch_size` whose block table points
   only at a scratch block outside the free list (`BlockPool(scratch_blocks=1)`,
   `AttentionCacheManager(pad_lanes=1)`), fed zeros from the lane's own cache
   length. Every encoder op is row-local, so padding rows compute garbage only for
   themselves; padding happens before the graph/eager branch, so a shape that
   falls back decodes exactly as one that replays. At `max_batch_size=64`:
   **1.59×** streaming throughput, p99 18.2 → 6.1 ms, 512 → 63 shapes, startup
   22 → 7.6 s, graph VRAM 3.0 → 0.8 GiB, transcripts byte-identical. Auto pads
   wherever steps are captured, except under a trained fixed window (Nemotron): that
   cache has exactly one rung, so its exact widths are cheap captures and padding
   would only add compute. The slot runtime (Zipformer) has no cache axis, one graph
   per width, and pads up the same ladder through a scratch slot.

   **A stream's last full window is batched.** It used to take the per-stream
   fallback, and for an encoder with a declared geometry the finalize pad makes
   *every* stream's last window exactly one window long — one serial `B=1`
   forward per finishing stream (~400 ms of a 664 ms Nemotron backlog). Batched,
   and consumed whole as the fallback consumed it: Nemotron streaming **1.78×**.

9. **Pool sizing.** By default (`max_num_blocks=None`) the pool is derived from
   free VRAM at construction ([§6.1](#61-vram-aware-capacity-sizing)), which is
   what makes one config portable across card sizes. An explicit pool must cover
   `max_batch_size × max_logical_blocks` plus headroom: with unlimited history
   each stream is capped at its share, `max_num_blocks // max_batch_size`, and
   ends there with `finish_reason="length"`. The pool's size does not cost
   throughput: freeing a stream's blocks costs its own blocks, not the pool's.

## 10. Extension Points

Every extension lands through a registry — subclass a base, register under a
name, and the engine picks it up by configuration. **Never edit the engine
core to add a variant.** `docs/architecture.md` is the authoritative map
(seams table + cookbook); the summary:

- **New model architecture** → model package under `oasr/models/<arch>/`
  (`BaseAsrModel` / `BaseEncoder`) + a `CheckpointConverter`, registered via
  `register_model`. The engine touches models only through the base-class
  surface (`forward_offline` / `encode_offline` / `forward_chunk_paged` /
  `encode_chunk_paged` / `cache_spec` / `capabilities` /
  `encoder.streaming_kind`, ...). See `docs/checkpoints.md` for the converter
  contract and native format.
- **New decode family** → `DecodeStrategy` + `@register_decode_strategy`.
  Declare `consumes` (`"log_probs"` / `"hidden"` / `"both"`) and, for
  label-synchronous AR families, `incremental = True` with the bounded
  `begin_offline` / `advance(StepBudget)` / `has_pending` protocol. Selected
  per deployment by `EngineConfig.decode_method` (validated against
  `model.capabilities`); per-family knobs go on the strategy's `options_cls`
  and per-request knobs ride on `DecodingOptions` (`Request.decoding`). Full
  axis: `docs/decoding.md`.
- **New streaming runtime** → `StreamingEncoderBackend` +
  `@register_streaming_backend`, keyed by the encoder's `streaming_kind`.
  Implement `allocate` / `forward_step` / `free` + window geometry. An encoder
  whose whole cache is fixed-extent needs no new runtime: declare it
  (`slot_state_specs`, `streaming_chunk_frames` and `streaming_pad_value`,
  `streaming_kind="slot"`) and the slot runtime owns the state and
  graph-captures the step. Without the
  declaration, `stack_streaming_states` / `unstack_streaming_states` still get
  batched (one `B = N` forward) stateful streaming.
- **New batching policy** → `@register_batching_policy`; select via
  `EngineConfig.schedule_policy`. The partition policy has no name of its own in
  the config: `enable_sequence_packing` picks `packing`, `max_batch_frames`
  picks `frames`, anything else `count`, so `@register_partition_policy` under
  one of those names replaces that policy.
- **New tokenizer kind** → `Tokenizer` subclass + `register_tokenizer`,
  selected by the converter-emitted `TokenizerSpec.kind`. See
  `docs/tokenizers.md`.
- **Feature extraction** is checkpoint-derived: converters emit a
  `FeatureSpec` the engine materializes into `FeatureConfig`; an explicit
  `EngineConfig.feature_config` still overrides (with a loud mismatch
  warning). A new frontend is an `ExtractorSpec` + `register_extractor`,
  selected by `FeatureConfig.feature_type`. See `docs/features.md`.
- **New speech detector** → `SpeechDetector` + `register_vad(VadSpec(...))`,
  selected by `VadConfig.backend` (`EngineConfig.vad`). See `docs/vad.md`.
- **New quantization scheme** → `QuantMethod` + `@register_quant_method`, with
  `register_lane` for a kernel lane and `@register_quant_algorithm` for a
  calibration step; selected by the checkpoint's `QuantizationSpec`, else
  `EngineConfig.quantization`. See `docs/quantization.md`.
- **Streaming preemption.** Currently absent. To add it, extend the
  scheduler to evict a low-priority running stream, then have
  `ASREngine` save its encoder cache and decode state, free them
  (`ModelRunner.free_stream`, `OutputProcessor.free_session`) and re-queue the
  request. A live stream cannot be replayed instead: the audio it has consumed
  is not kept. No public API changes required.

## 11. Quick Reference

```text
# construction
engine = ASREngine(EngineConfig(ckpt_dir=..., **knobs))

# request submission (`streaming` must match the engine's service_mode)
rid = engine.add_request(audio, streaming=True/False, priority=0)
rid = engine.add_streaming_request()       # then feed_chunk
engine.feed_chunk(rid, chunk, is_last=False)

# per-request decoding options (n-best, AR generation cap, sampling, LLM prompt)
from oasr.engine import DecodingOptions
rid = engine.add_request(audio, streaming=False,
                         decoding=DecodingOptions(n_best=3, max_new_tokens=64))

# stepping
outputs = engine.step()                    # one tick, returns partials+finals
finals  = engine.run()                     # drain until empty

# convenience
texts = engine.transcribe(audio_or_list, streaming=...)

# mid-flight control
engine.abort_request(rid)

# observability
engine.num_running    # int
engine.num_waiting    # int

# how much audio one stream can take, in seconds; None when nothing limits it
engine.max_stream_seconds
```
