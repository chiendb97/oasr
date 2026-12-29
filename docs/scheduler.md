# Scheduler

The scheduler (`oasr/engine/scheduler.py`) is the admission-control and
batching policy module of the ASR engine. An engine serves one mode, and that
mode's executor asks the scheduler for work in its `step()`: `OfflineExecutor`
calls `schedule_offline()`, which returns the offline requests to forward as one
batch, and `StreamingExecutor` calls `schedule_streaming()`, which returns the
streaming requests promoted from waiting to running and all that are currently
active.

## 1. Purpose and Responsibilities

The scheduler:

1. **Holds two waiting queues** — one for streaming, one for offline — and
   one running pool of admitted streaming requests.
2. **Decides per step** which requests to admit, applying length-aware
   bucketing for offline batches and a cohort-admission policy for
   streaming.
3. **Bounds starvation** via `max_wait_time`: any request that has waited
   too long becomes a forced-flush anchor regardless of policy.
4. **Manages priorities** so urgent requests bypass FIFO ordering.
5. **Provides O(1) request lookup** so the engine's `feed_chunk` does not
   pay an O(N) scan per audio chunk on backlog workloads.

The scheduler is *purely* a policy and bookkeeping object — it never
allocates GPU memory, never runs feature extraction, and never touches the
model.

## 2. High-Level Architecture

```
                add_request(req)
                       │
        ┌──────────────┴───────────────┐
   streaming?                       offline?
        ▼                              ▼
  _streaming_waiting (deque)      _offline_waiting (deque)
        │                              │
  schedule_streaming()            schedule_offline()
        │                              │  promote_overdue()  ─── §4.5
        ▼                              ▼
  _admit_streaming()              BatchingPolicy.select_offline_batch()
        │                              │
        ▼                              ▼
  _running                        batch (List[Request])
  (OrderedDict<id, Request>)           │
                                       ▼
                                  split_offline_batch() → micro-batches
```

`_streaming_waiting`, `_offline_waiting`, and `_running` are kept consistent
via `_index: Dict[str, Request]` so `find_request(rid)` is O(1) regardless of
which queue the request is in. `abort_request(rid)` is O(1) for a running
stream and scans the waiting queues for anything else.

## 3. Internal Structure

### Data structures

| Field | Type | Role |
|-------|------|------|
| `_streaming_waiting` | `Deque[Request]` | Streaming requests not yet admitted. Priority-aware insertion; FIFO within the same priority (§4.4). |
| `_offline_waiting` | `Deque[Request]` | Offline requests awaiting a batched forward pass. |
| `_running` | `OrderedDict[str, Request]` | Admitted streaming requests with allocated KV cache. Iteration order = admission order. |
| `_index` | `Dict[str, Request]` | O(1) lookup across all three queues. Kept in sync on every add / offline selection / finish / abort: an offline request leaves it when it is selected. |
| `_next_stream_id` | `int` | Monotonic stream ID counter assigned during streaming admission. |
| `_offline_promote_at` | `float` | When the offline wait bound next has work (§4.5). |
| `_batching_policy`, `_partition_policy` | `BatchingPolicy`, `PartitionPolicy` | The configured policies from `oasr/engine/batching/`: which offline requests form a batch, and how it splits into micro-batches. |

### `SchedulerOutput`

```python
@dataclass
class SchedulerOutput:
    running_streams: List[Request]   # all currently-active streaming requests
    newly_admitted:  List[Request]   # promoted to RUNNING, offline batch included
    offline_batch:   List[Request]   # one length-bucketed offline batch
```

`schedule()` returns it, for tests that drive both queues through one
scheduler. The executors call the two halves:

- `schedule_offline()` → the batch `OfflineExecutor` splits into
  micro-batches, forwards and finalises.
- `schedule_streaming()` → `(newly_admitted, running_streams)`.
  `StreamingExecutor` allocates caches for the first
  (`ModelRunner.allocate_streams`) and drives the second through the per-step
  fbank-extract / forward / decode passes; the executor, not the scheduler,
  decides per request whether to run feature extraction, an encoder chunk, or
  finalisation.

## 4. Core Algorithms

### 4.1 Offline batching: `schedule_offline`

`schedule_offline(limit, backlog)` moves overdue requests to the head of the
queue, then hands it to the `BatchingPolicy` registered under
`schedule_policy`. `limit` is the executor's own cap for the call: the decode
slots and KV budget an autoregressive family has left, the width it backs off to
after an out-of-memory batch, or the pipeline share below. The two steps in one
listing:

```
q = _offline_waiting
if now >= _offline_promote_at:               # §4.5: only when the bound has work
    _offline_promote_at = promote_overdue(q) # overdue requests to the head

if q empty: return []
cap = max(1, min(max_batch_size, limit))
policy = config.schedule_policy
force_flush = q[0].waited_for >= max_wait_time
cost(r) = r.num_frames                       # a fixed-window frontend: the window

if policy == "fcfs":
    batch = [popleft() up to cap]

if policy == "window":                       # the default; see §4.1.1
    window = up to cap * length_window_factor requests from the head:
             the overdue ones (any priority), then the best class waiting
    sort window by cost; among the contiguous runs of cap that contain
    q[0] and pass the guards below (and max_batch_frames), take the one
    with the least padding (max_len * cap - sum_len); if none passes,
    cap -= 1 and look again (the anchor alone always ships)
    batch = that run, in arrival order

if policy == "sjf" and not force_flush:
    sort q by (priority, num_frames)         # ascending length

if policy in ("bucket", "sjf"):              # length-aware selection
    anchor = q.popleft()                     # oldest (or shortest if SJF)
    batch  = [anchor]
    min_len = max_len = cost(anchor)

    if force_flush:
        fill_batch_fifo(batch, q, cap)       # strict FIFO refill, no guards
    else:
        for cand in q, until len(batch) == cap:
            new_min = min(min_len, cost(cand))
            new_max = max(max_len, cost(cand))
            padded  = new_max * (len(batch) + 1)
            useful  = sum(cost(r) for r in batch) + cost(cand)

            # bucket guard: shortest / longest row of the batch
            if length_bucket_ratio > 0 and new_min/new_max < length_bucket_ratio:
                continue
            # padded-frame budget
            if max_batch_frames is not None and padded > max_batch_frames:
                continue
            # pad-waste guard: reject if padded/useful would exceed max_offline_pad_ratio
            if max_offline_pad_ratio > 0 and padded/useful > max_offline_pad_ratio:
                continue

            batch.append(cand)
            min_len, max_len = new_min, new_max

return snap_offline_batch(batch)             # every policy: preferred sizes, §4.6
```

Two independent guards bound padded-compute waste, in every length-aware
policy (`"window"`, `"bucket"`, `"sjf"`):

- **`length_bucket_ratio`** — soft floor on `min_len / max_len` within a
  batch. Disabled (`0`) by default because splitting one bursty
  `transcribe(list_of_N)` call into sub-batches multiplies CPU
  feature-extraction cost while saving only a few percent of GPU
  compute on real workloads with moderate length spread.
- **`max_offline_pad_ratio`** — hard cap on `(max_len × B) / sum_len`.
  Default `4.0` admits LJSpeech-scale spreads in one batch but rejects
  pathological mixes of ~1 s and ~30 s clips.
- **`max_offline_pad_ratio_backlogged`** — the same cap, tighter (default
  `1.25`), applied under a backlog to a batch that is GPU-bound. Both
  conditions are checked:
  - *A backlog*: the engine holds at least `offline_backlog_requests` (32)
    offline requests. They are counted waiting, selected, in the forward or
    its read-back, and accepted by a front-end but not yet submitted
    (`ASREngine.set_upstream_waiting`). The batch in its forward is counted
    because the next batch is selected while it runs.
  - *A GPU-bound batch*: the batch `max_offline_pad_ratio` would form pads past
    `offline_backlog_pad_free_frames` (32,768 frames, width × longest row).
    Within that line the batch ships as formed. Past it, the selection is made
    again under the tighter ratio.

  A configured `max_offline_pad_ratio` tighter than it is kept. `None` turns
  it off.
- **Neither padding ratio applies under sequence packing.** When the packed forward
  serves the engine (`enable_sequence_packing`, a family that reads log-probs or
  decodes the hidden states in one shot, an encoder that packs), no layer computes a padded frame, so the engine switches the
  scheduler to padding-free selection (`Scheduler.set_offline_padding_free`):
  the policy sees `max_offline_pad_ratio = 0` and no backlog guard, and a batch
  is as wide as `max_batch_size`, the partitioner's `max_packed_frames` and the
  pipeline share below allow. `length_bucket_ratio`, `max_batch_frames` and every
  other bound still apply, and the policy reads the rest of the configuration
  live.
- **A packed selection takes its share of the pipeline.** The pipelined offline
  tick forwards the batch staged last tick, stages the next and collects the one
  before, so a closed loop's requests sit in three groups that move up a stage
  each tick. A selection that takes the whole queue keeps whatever split the
  groups had, and once one is empty the pipeline drains: every request returns
  together and the next tick collates with the GPU idle. The padded guards
  happen to prevent that by leaving requests queued; without them, the token
  budget's uneven split of a drained queue (64 requests into 46 + 18 at 8192
  tokens) empties a group again. So under packing the executor passes
  `ceil(load / stages)` rows as the selection's `limit`
  (`OfflineExecutor._pipeline_share`): three stages with the decode read-back
  overlapped, two without, and the load is every offline request the engine
  holds, a front-end's intake included. A share under 8 rows is not applied, and
  a lighter load runs one batch at a time. U2++ on an H100 at 64 closed-loop
  clients drained 17 times in 112 ticks without it, and once in 129 with it, at
  1.21x the throughput.

Padding costs little while the host is the bottleneck, because a step's host
cost does not depend on how many rows are padding. Once the GPU is the
bottleneck, every padded row costs as much as a real one. Then a narrower batch
of similar lengths does the same work in less GPU time, and the rows it leaves
out run in the next step. The two conditions are how the scheduler tells the
cases apart:

- **The backlog alone is not enough.** On U2++ / H100, 32 clients on LJSpeech
  (1–10 s) form 31-row batches of about 31k frames, padded 1.49×. A forward
  that size is host-bound, and narrowing it to 9 rows ran 3.4× the steps for
  no GPU time saved: 13 % slower. Within the line, those batches are left
  alone.
- **The line decides once per selection.** A batch past it narrows all the
  way to the tighter ratio, not merely until it fits under the line. Stopping
  there left dev-clean batches padded about 2×, which a saturated GPU still
  pays for: a line applied per candidate batch kept only 25 % of the gain at
  64 clients, against 54 % this way.

Measured on U2++ / H100 in process, as closed loops on LibriSpeech dev-clean
(0–35 s) and LJSpeech (1–10 s), with `max_batch_size` 64 and the start-up graph
plan ([engine.md §9.7](engine.md)), against neither:

| clients | dev-clean | LJSpeech |
|---|---|---|
| 16 | +2 % (guard not engaged) | ±1 % (guard not engaged) |
| 32 | +4 % | ±1 % (no batch changes) |
| 48 | +27 % | −2 % (within run-to-run spread) |
| 64 | +54 % | +8 % |
| 256 | +39 % | +43 % |

At 64 clients on dev-clean, batches fell from 59 rows to 14, padded/useful
compute from 2.99 to 1.28, and p99 latency from 38 to 33 ms. Transcripts were
unchanged except for one word in one utterance, which already changes with
the batch it lands in, eager or captured.

Both defaults were chosen on this one model and GPU. The count is a proxy for
a GPU that cannot keep up, and where a load lands on it depends on what holds
the rest of each client's request. Under `oasr-server` with a threshold of 48,
64 clients gained nothing, against 61 % at 32. Part of each request is in the
front-end and the network there, not in the engine. The line
is a proxy for a forward that is not host-bound, and it moves with the model
and the GPU. A heavier encoder turns GPU-bound at fewer frames, so the line
leaves some of the gain unclaimed. A lighter one turns GPU-bound at more, so it
may narrow batches the host could have run for free. Measure both settings
before relying on them for another architecture.

The scheduler passes the guard (a `PadGuard`) only to a policy that declares
`takes_pad_guard`. The three length-aware built-ins declare it. `"fcfs"` has no
padding guard, and a policy that does not declare it keeps its own at every
load.

#### 4.1.1 Why `"window"` is the default

A padded batch costs its **longest** row times its width, and once the offline
forward is graph-captured that padding is GPU time, not a host-side detail.
Arrival-order batching therefore pays for the length spread of whatever arrived
together: on LJSpeech (1.5–10 s) FIFO batches of 32 compute ~1.48× the useful
frames. Sorting the whole queue (`"sjf"`) removes nearly all of it, but under
continuous arrivals a long request loses to every newer short one until
`max_wait_time` forces a FIFO flush — which brings the padding back.

`"window"` bounds the reordering instead. It sorts only the oldest
`max_batch_size × length_window_factor` requests and always ships the oldest,
choosing the least-padded length-run of `max_batch_size` that contains it:

- **no starvation by construction** — the anchor always ships, so the policy
  needs no flush to guarantee progress, and a request can be passed over only
  while it is still inside the window;
- **a no-op below capacity** — with fewer than `max_batch_size` requests
  waiting there is nothing to choose, so light load sees FIFO unless a guard
  below narrows the batch;
- **one priority class at a time** — the window is the best class waiting,
  plus any request that has waited out `max_wait_time`, whatever its class.

With the default factor of 4 the padding falls to ~1.11× (simulated on 2048
LJSpeech arrivals; no request delayed more than 8 batches). The five offline
entries the accuracy gate had when this was measured were error-for-error
identical under it. `max_batch_frames`, `max_offline_pad_ratio` (or
`max_offline_pad_ratio_backlogged`, under a backlog) and `length_bucket_ratio`
bound its runs as they bound the other policies' batches: a run that breaks one
is not a candidate, and the batch narrows until one fits. Below the backlog
threshold none of them changes a batch on the LJSpeech benchmark workloads at
their defaults.

### 4.2 Streaming admission: `_admit_streaming`

```
budget = max_batch_size - len(_running)
if budget <= 0: return []

# Length bucketing only — no offset gate (heterogeneous-offset batching).
if streaming_cohort_admit or policy == "sjf":
    # overdue streams first, oldest first, whatever their priority;
    # the rest by priority, then length
    sort _streaming_waiting by
        (0, arrival_time)            if waited_for >= max_wait_time
        (1, priority, num_frames)    otherwise
else:
    promote_overdue(_streaming_waiting)      # §4.5

admitted = []
while _streaming_waiting and len(admitted) < budget:
    req = _streaming_waiting.popleft()
    req.stream_id = _next_stream_id; _next_stream_id += 1
    req.state = RUNNING
    admitted.append(req)
return admitted
```

### 4.3 Heterogeneous-offset batching

`PagedStreamingBackend._forward_batched_paged` (in
`oasr/engine/streaming_backend/paged.py`) runs one encoder forward over every
stream that has a full window. Its attention is `oasr.fmha` over the paged KV
pool: the kernel finds each row's pages through `block_table`, masks the keys
past that row's own length, and adds the Conformer rel-pos bias
`matrix_bd / sqrt(d_k)`. Because both per-stream lengths and per-stream
positions are inputs of that one call, streams with **different**
`(offset, cache_seqlens)` batch into a single forward — there is no
cohort-admit gate.

Practical consequences:

- New requests join an in-flight pool at any time: the next step fills a
  freed slot under every policy, unless `preferred_batch_size` holds it
  back (§4.6).
- `streaming_cohort_admit=True` only sorts the waiting queue by length so
  each batched forward sees length-similar utterances (less padded-compute
  waste from a single very-long stream stretching the chunk-attention
  context for the rest of the cohort).
- That sort is bounded by `max_wait_time`, like every offline policy. A
  waiting stream's `num_frames` is the audio it has buffered so far, so
  it grows for as long as the stream waits. Sorted by length alone, the
  stream that had waited longest came last: once more streams waited than
  there were free slots, every newer arrival overtook it on every tick
  and its backlog grew for as long as the load lasted.
- A row's keys start at position `offset - cache_seqlens`, which is 0 until
  the stream has evicted history. A pool that never evicts therefore shares
  one position table across the batch, whatever the offsets. With bounded or
  recycled history the encoder builds one per stream
  (`RelPositionalEncoding.position_encoding` with a `(B,)` tensor of starts).

### 4.4 Priority handling

Lower `Request.priority` is sooner. `0` is the default and the most urgent
class: `Request` clamps a priority to at least `0`, so a caller can defer its
own work but cannot move it ahead of everyone else's. The front-ends pass the
wire's `priority` (an `i32`) straight through, so the clamp is what stops one
client with a negative value from overtaking all the others.

Both queues use `_insert_ordered` on `add_request`, which files a request
behind every request of the same or a better class:

- When every request has the same priority (the default) this is an
  `append` (O(1)).
- Otherwise it scans from the back for the last request whose priority is
  not worse, O(N). From the back, because the head may hold overdue requests
  (§4.5) in arrival order rather than priority order; a scan from the front
  could stop at a deferred one there and file the request ahead of better
  ones behind it.

Priority is the leading key of the length sorts: SJF orders by
`(priority, num_frames)`, and cohort admission sorts the streams that are not
overdue by `(priority, num_frames)`.

### 4.5 Forced flush (starvation bound)

```
promote_overdue(q)        # every request with waited_for >= max_wait_time,
                          # oldest first, moves to the head
force_flush = q[0].waited_for >= cfg.max_wait_time
```

The bound outranks priority. The queue is otherwise in priority order, so its
head is the best class's oldest request, and a flush read off the head alone
never fired for a deferred request while better work kept arriving: it waited
for as long as the better load lasted. `promote_overdue` runs before every
offline selection that can need it and before every unsorted streaming
admission (cohort admission's sort puts overdue streams first itself), so the
head is the request that has waited longest whenever any is overdue. A
consequence: under sustained overload every waiting request is soon overdue,
and service falls back to arrival order across classes. Priority orders work
within `max_wait_time`; it cannot defer a request past it.

An offline selection skips the bound until it can have work, since re-reading
every waiting request's arrival time was most of a selection's cost on a deep
queue. `promote_overdue` returns the instant the next waiting request turns
overdue, and `add_request` brings that forward to the new request's own
deadline, or to now when the request was filed ahead of others (it may be
ahead of an overdue one). Nothing else can put an overdue request out of
place: removing a request never does, and while the head is overdue every
policy leaves what it does not take in order (the `BatchingPolicy` contract;
`sjf` sorts only when nothing is overdue).

When the oldest offline request has been waiting too long, `"bucket"` and
`"sjf"`:

- Skip the SJF re-sort (it would push this request back).
- Skip bucket and pad-waste guards — fill the batch via FIFO from the
  current head.

`"window"` keeps its guards, because its anchor is that head and always ships
(§4.1.1). Every policy skips the preferred-size trim (§4.6).

This guarantees that once a request is overdue, the one that has waited
longest is in the next batch, whatever its length or priority. It does not
bound the wait itself: under overload a request still waits for the overdue
ones ahead of it. The default `max_wait_time=0.2s` keeps that point early
while still letting normal-load batches collect ideal length-similar peers.

### 4.6 Preferred batch sizes (Triton-style)

`preferred_batch_size: Optional[List[int]]` constrains both queues to
admit batches only at the listed B values. The smallest preferred value
is the *minimum* batch size the scheduler will emit; the largest is the
effective ceiling (must be `<= max_batch_size`, which remains the hard
cap on KV / slot-pool resources).

```
# Streaming admission:
n_avail   = min(budget, len(_streaming_waiting))
candidate = len(_running) + n_avail
target    = largest preferred <= candidate          # 0 if candidate < min preferred
n_admit   = max(0, target - len(_running))
if n_admit == 0:
    if oldest waiting >= max_wait_time: n_admit = n_avail   # force-flush
    else: n_admit = 0

# Offline batch (snap_offline_batch, the last step of every built-in policy):
if force_flush: return batch
target = largest preferred <= len(batch)            # 0 if below min preferred
if target == 0:          requeue everything, return []
if target < len(batch):  requeue overflow to head of queue
```

`max_wait_time` is the escape valve: when no preferred grouping is
reachable but the oldest request has waited too long, the scheduler
ships whatever is available even if the resulting size is not preferred.
Force-flushed batches bypass the preferred-size trim too — the wait
deadline outranks the size constraint.

When set, `preferred_batch_size` also:

- Sets the widths an offline engine warms up in `ASREngine.__init__`
  (`_prewarm_offline`, one silent batch per value), and the batch widths its
  encoder graphs are captured at unless `offline_graph_batch_buckets` is set,
  so a preferred batch is never padded up to a wider graph. A streaming
  engine takes its pre-warm widths from its graph batch ladder instead.
- Defaults `feature_graph_batch_buckets` to the same list: the widths a streaming
  engine captures its feature graphs at under `use_feature_cuda_graphs`.
- Snaps `Scheduler.split_offline_batch` to the preferred sizes — each
  micro-batch is the largest preferred value `<= remaining`, falling
  back to the remainder for the (rare) trailing odd chunk. Under
  `max_batch_frames` or sequence packing the split follows that frame budget
  instead.

## 5. Data Flow

```
                 add_request                    step()
                     │                            │
                     ▼                            ▼
          ┌─────────────────────┐     ┌───────────────────────┐
streaming → _streaming_waiting  │     │ schedule_streaming()  │
offline   → _offline_waiting    │ ──▶ │          or           │
          │ _running            │     │ schedule_offline()    │
          │ _index              │     └───────────┬───────────┘
          └─────────────────────┘                 │
                                                  ▼
                              newly_admitted, running_streams  or  batch
                                                  │
                                                  ▼
                                      ┌───────────────────────┐
                                      │     Executor step     │
                                      │  (allocate / fbank /  │
                                      │   forward / decode)   │
                                      └───────────┬───────────┘
                                                  │
                                                  ▼
                              finish_request (streaming) | abort_request
                                                  │
                                                  ▼
                                       _running.pop, _index.pop
```

## 6. Configuration Options

All scheduler-relevant knobs live on `EngineConfig`:

| Option | Default | Effect |
|--------|---------|--------|
| `max_batch_size` | 32 | Encoder forward batch size — caps the running streaming pool **and** is the GPU forward width of the offline batch. An offline selection is capped at `max_batch_size` rows. Remains the hard cap on resources when `preferred_batch_size` is set. |
| `preferred_batch_size` | `None` | Triton-style preferred B values. When set, streaming admission and offline batch construction snap to one of these sizes; `max_wait_time` is the escape valve. Also sets the offline warm-up and encoder-graph batch widths and defaults `feature_graph_batch_buckets` (§4.6). All values must be `<= max_batch_size`. `None` admits greedily. |
| `length_bucket_ratio` | 0.0 | Soft floor on `min_len/max_len` inside a bucket. `0` disables. |
| `max_offline_pad_ratio` | 4.0 | Hard cap on `(max_len × B) / sum_len`. `0` disables. |
| `max_offline_pad_ratio_backlogged` | 1.25 | The same cap while `offline_backlog_requests` offline requests are held, for a batch padded past `offline_backlog_pad_free_frames`, when it is tighter (§4.1). `None` keeps `max_offline_pad_ratio` at every load. |
| `offline_backlog_requests` | 32 | Offline requests held (waiting, selected, in the forward or its read-back, and still in a front-end's intake) from which `max_offline_pad_ratio_backlogged` applies. |
| `offline_backlog_pad_free_frames` | 32768 | Under a backlog, a selection whose batch under `max_offline_pad_ratio` pads to at most this many frames (width × longest row) ships it: a forward that small is host-bound. Past it, the selection narrows to `max_offline_pad_ratio_backlogged`. `None` narrows every selection under a backlog. |
| `max_batch_frames` | `None` | Cap on `max_len × B`, in feature frames before subsampling, for a selected batch and for each micro-batch of the split. A request longer than it runs alone. `"fcfs"` applies it in the split only. `None` disables. |
| `enable_sequence_packing` | `False` | Offline: each micro-batch runs as one gapless row, the padding ratios above do not apply (§4.1), and the split follows `max_packed_frames`. |
| `max_packed_frames` | 8192 | Encoder frames (after subsampling) in one packed micro-batch. |
| `max_wait_time` | 0.2 s | Starvation bound: oldest offline request triggers forced flush, and a streaming request waiting this long is admitted ahead of the length-sorted rest. |
| `schedule_policy` | `"window"` | One of `"fcfs"`, `"window"`, `"bucket"`, `"sjf"`, or a registered one (§10). It selects offline batches; streaming admission reads it only for `"sjf"` (§4.2). |
| `length_window_factor` | 4 | `"window"`: batches are chosen from the oldest `max_batch_size × factor` requests. Larger removes more padding and reorders more. |
| `streaming_cohort_admit` | `True` | Length-bucket the waiting queue before admission so each batched paged forward sees length-similar utterances; streams past `max_wait_time` go first, oldest first. It does not gate on offset alignment (§4.3). `False` admits by priority, then arrival, unless `schedule_policy="sjf"`. |

### Choosing a policy

| Workload | Recommended policy |
|----------|-------------------|
| Ordering matters (real-time pipelines) | `fcfs`; for streams, `streaming_cohort_admit=False` |
| Mixed length, throughput-sensitive (default) | `window` |
| Anchor plus first-fit peers from the whole queue | `bucket` |
| Heavy backlog of mixed lengths, latency-tolerant for outliers | `sjf` |

`sjf` can starve long requests indefinitely without `max_wait_time` —
keep it ≤ a few hundred ms unless you explicitly want long-tail
latency.

## 7. Usage Examples

The scheduler is owned by `ASREngine`; users do not construct it
directly. Direct interaction is mostly useful in tests or in a custom
engine.

### 7.1 Inside the executors' steps

```python
# StreamingExecutor.step
newly_admitted, running = self._scheduler.schedule_streaming()
if newly_admitted:
    self._open_streams(newly_admitted, outputs)   # caches, decoder state, VAD
# ... extract, forward and decode `running`; then, for each stream that ended:
self._scheduler.finish_request(req.request_id)

# OfflineExecutor
batch = self._scheduler.schedule_offline(limit=limit, backlog=self._offline_backlog())
chunks, orig_indices = self._scheduler.split_offline_batch(batch)
# ... collate, forward and decode each chunk; orig_indices restores arrival order
```

### 7.2 Aborting a request

`ASREngine.abort_request(rid)` reaches a request wherever it is held. For a
stream it ends in:

```python
req = self._scheduler.abort_request(request_id)
if req is not None and req.stream_id is not None:   # it had been admitted
    self._op.free_session(req)                      # decoder state
    self._mr.free_stream(req)                       # encoder caches
```

### 7.3 Looking up a request by id (e.g. for `feed_chunk`)

```python
req = self._scheduler.find_request(request_id)   # O(1)
if req is None:
    raise KeyError(f"feed_chunk: unknown or finished request_id {request_id!r}")
self._inp.append_streaming_chunk(req, chunk, is_last=is_last)
```

### 7.4 Custom direct usage (test scenarios)

```python
sched = Scheduler(EngineConfig(max_batch_size=4, schedule_policy="sjf"))
for r in requests:
    sched.add_request(r)

while sched.has_pending():
    out = sched.schedule()
    # ... drive the forward, then retire the streams that finished.  An offline
    # request has already left the scheduler: it does when it is selected.
    for req in finished_streams:
        sched.finish_request(req.request_id)
```

## 8. Error Handling and Edge Cases

| Condition | Behaviour |
|-----------|-----------|
| `finish_request(rid)` for an id not in `_running` | `KeyError` from `OrderedDict.pop`. The engine ensures finishes only target running streams. |
| `abort_request(rid)` for an unknown id | Returns `None` — caller decides whether to raise. |
| Empty waiting queues | `schedule_offline()` returns `[]` and `schedule_streaming()` admits nothing. `running_streams` may still be non-empty. |
| `max_batch_size == len(_running)` | No streaming admission this step (`budget <= 0`). |
| No preferred size reachable (§4.6) | Nothing is admitted or selected although requests wait — until more arrive or the oldest has waited `max_wait_time`. |
| `length_bucket_ratio=0` and `max_offline_pad_ratio=0` | `"bucket"` then behaves like FCFS within each selection but still respects cap. Under a backlog `max_offline_pad_ratio_backlogged` still applies unless it is `None`. |
| Forced flush fires | `"bucket"` and `"sjf"` skip every guard; the resulting batch may be highly padded. `"window"` keeps them. |
| Priority insert into already long queue | O(N) walk from the back, but only when priorities differ. |
| Negative `priority` | Clamped to `0` by `Request`. |

## 9. Performance Considerations

1. **`add_request` is O(1)** when the new request's priority is no better
   than the queue's last, which includes the all-default case; O(N) otherwise.
2. **The offline wait bound is O(N), and runs rarely.** When it runs it reads
   every waiting request's arrival time, sorts those times if any request is
   overdue (linear on a queue already in arrival order), and rebuilds the
   queue only when the overdue requests are not already at the head. It runs
   only when a request has turned overdue or was filed ahead of others
   (§4.5): once per burst of one class, not once per selection. Unsorted
   streaming admission runs it every time; SJF and cohort admission add one
   O(N log N) sort.
3. **`find_request` is O(1)** thanks to `_index`, and so is `abort_request`
   for a running stream. Aborting a waiting request scans the queues.
4. **No GPU work.** The scheduler is pure Python on dataclasses; it is
   rarely the bottleneck. Profile a streaming engine with NVTX
   (`engine.step → streaming.schedule`) to confirm; an offline selection has
   no range of its own.
5. **Cohort admission is an order, not a wait.** It decides which waiting
   streams take the free slots, so it matters only when more wait than there
   are slots. It then groups streams of similar length, and can hold a longer
   one back for up to `max_wait_time`.
6. **An offline selection is one batch of at most `max_batch_size`.**
   `OfflineExecutor` runs it as one offline forward (GPU fbank → forward →
   decode), or as one per micro-batch where `split_offline_batch` divides it
   (preferred sizes, `max_batch_frames`, sequence packing). For larger
   batches, raise `max_batch_size`.

## 10. Extension Points

- **Custom policy.** Subclass `BatchingPolicy`, implement
  `select_offline_batch(queue, config, limit)`, and register it with
  `@register_batching_policy("<name>")` (`oasr/engine/batching/`); that name is
  then a `schedule_policy` value. An unregistered name raises
  `NotImplementedError` when the engine is built. Keep the queue in order while
  its head is overdue (§4.5) so starvation stays bounded. A package outside
  the repository registers through the `oasr.batching` entry-point group. The
  split has its own base, `PartitionPolicy`; which one runs follows from
  `enable_sequence_packing` and `max_batch_frames`, not from a name.
- **Custom priorities.** Replace `_insert_ordered` with a heap if you
  need many priority levels and large queues. Keep the `_index`
  invariant — `feed_chunk` depends on it — and hand the batching policies a
  deque in priority order, which is what they read.
- **Multi-tenant fairness.** Add a per-tenant `Request` field and group
  the offline batch by tenant before length bucketing. Cohort admission
  could be scoped per tenant similarly.
- **Preemption.** The current scheduler has no preempt path for streams: one
  that has used its share of the block pool is finalized with
  `finish_reason="length"`. A real preemption policy would
  swap a low-priority running stream out of `_running`, free its
  blocks, and reinsert it into `_streaming_waiting` — implementable
  here without touching the engine if you also expose a hook for
  releasing the cache.

## 11. Quick Reference

```text
add_request(req)        # route to streaming/offline waiting queue
schedule_offline(limit=None, backlog=0)   # select one batch, drop it from index
split_offline_batch(batch)                # → (micro-batches, original indices)
schedule_streaming()                      # → (newly_admitted, running)
schedule() → output     # both halves in one call (tests)
finish_request(rid)     # running → finished, drop from index
abort_request(rid)      # remove from any queue, return req or None
find_request(rid)       # O(1) lookup across all queues
has_pending()           # any waiting or running?
oldest_offline_wait()   # seconds, or None when no offline request waits
num_waiting / num_waiting_streaming / num_waiting_offline / num_running
```
