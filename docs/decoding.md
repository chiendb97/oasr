# Decode Families

The decode stage is a registry axis: a `DecodeStrategy` turns encoder output into
text, and the engine selects one per deployment. Adding a paradigm is a subclass
plus a `@register_decode_strategy` — no engine edit, and no new CLI flag.

Code lives in `oasr/engine/decode/`. The registry seam is described in
[architecture.md](architecture.md); this document is the axis itself.

## Selection

```
EngineConfig.decode_method   (validated against model.capabilities)
      └─ else model.default_decode_type
             └─ CTC further splits on EngineConfig.decoder_type
                    ("ctc_cuda" | "ctc_wfst")
```

`build_decode_strategy` calls `require_capability` once, so a checkpoint
advertising a family it cannot serve fails **at engine construction**, naming the
missing model members — see [models.md § Capabilities](models.md#capabilities).

## What a strategy declares

| Declaration | Meaning |
|---|---|
| `consumes` | `"log_probs"` — the fused encoder+head CTC fast path; `"hidden"` — the strategy drives `model.decoder` itself; `"both"` — hidden **and** log-probs |
| `incremental` | `True` for label-synchronous AR families driven by the bounded tick protocol |
| `options_cls` | The family's own options dataclass (see [Per-family options](#per-family-options)) |
| `selective_options` | The per-request options that change what is decoded and that the family can act on (see [Two classes of option](#two-classes-of-option)) |
| `word_timing_modes` | The modes (`"offline"`, `"streaming"`) it can time words in (see [Word timings](#word-timings)) |
| `speech_activity_kind`, `asr_speech_activity_modes` | The speech detector its own output can feed, and in which modes (see [vad.md](vad.md#detectors)) |

`consumes` is orthogonal to every optimisation: a streaming backend reads it to
pick the matching chunk forward (`forward_chunk_paged` → log-probs, or
`encode_chunk_paged` → hidden) and everything downstream, CUDA-graph capture
included, treats the result as an opaque `(B, chunk, C)` tensor.

## The built-in families

| Name | File | `consumes` | Mode | Notes |
|---|---|---|---|---|
| `ctc_cuda` | `ctc_gpu.py` — `CtcGpuDecodeStrategy` | `log_probs` | offline + streaming | Owns the GPU prefix-beam state. See [ctc_decoder_gpu.md](ctc_decoder_gpu.md). |
| `ctc_wfst` | `ctc_wfst.py` — `CtcWfstDecodeStrategy` | `log_probs` | offline + streaming | Same checkpoints, in-tree GPU WFST decoder. See [wfst_decoder_gpu.md](wfst_decoder_gpu.md). |
| `transducer` | `transducer.py` — `TransducerDecodeStrategy` | `hidden` | offline + streaming | Vectorized frame-synchronous search, greedy or beam; per-request sessions (predictor state + its projection + hypothesis) threaded across chunks. |
| `ctc_aed_rescoring` | `rescoring.py` — `CtcAedRescoringStrategy` | `both` | offline | U2++: CTC n-best + one teacher-forced bitransformer pass + WeNet score fusion. Options: `ctc_weight` and `reverse_weight` (flat names `rescoring_ctc_weight`, `rescoring_reverse_weight`), `nbest`, `demote_empty_hyps`, `decoder_config`. |
| `aed` | `aed.py` — `AedDecodeStrategy` | `hidden` | offline | Incremental AR over the batched decoder protocol (Whisper). |
| `paraformer` | `paraformer.py` — `ParaformerDecodeStrategy` | `hidden` | offline | One-shot NAR: `model.predict_weights` (CIF weights and token counts) → `model.integrate` → `model.nar_decode` → argmax, each half a CUDA graph on CUDA (`oasr/engine/nar_graph.py`). CIF fire positions become `RequestOutput.timestamps`. |
| `llm` | `llm.py` — `LlmDecodeStrategy` | `hidden` | offline | Speech-LLM. Encodes the checkpoint's ChatML template through the tokenizer axis, splices projected audio embeddings into a **left-padded** embedded prompt, and emits token-streaming partials. |

The two incremental families share `decode/incremental.py::IncrementalArStrategy`,
which owns the group bookkeeping, the budget loop and row retirement — so `aed.py`
and `llm.py` carry only their prefill, logit filtering, EOS predicate and
partial-emission policy, and `aed.py` its language detection, word alignment and
no-speech probability.

`OutputProcessor` is a thin facade over whichever strategy is active.

### Optional hooks the executors use when a family provides them

Each has a default that keeps a family that ignores it exactly as it was.

| Hook | Default | Implemented by | What it buys |
|---|---|---|---|
| `decode_offline_async(enc, lens, requests)` | `None` (decode synchronously) | `ctc_cuda`, `ctc_aed_rescoring`, `transducer` (fused greedy) | The read-back is queued into pinned memory behind an event; the offline executor collects it next tick, behind that tick's forward. 1.09–1.17× on Conformer offline. A batch asking for word timings or speech activity decodes synchronously. |
| `finalize_batch(requests)` | a loop over `finalize` | `ctc_cuda`, `transducer` (beam search) | Every stream that ends in one tick is read back together — one batched kernel and one device→host copy instead of three synchronising copies per stream. |
| `prewarm_streaming(batch_sizes, frames)` | nothing | `transducer` | Loads the fused decode kernel at every cohort width at construction, or captures the loop graph where that kernel cannot serve, so neither lands on a live tick. |
| `kv_bytes_per_row()`, `kv_admissible_rows()` | `None` (admit by request count alone) | `aed`, `llm` | Offline admission by decoder-KV bytes (see [Admission by expected length](#admission-by-expected-length)). |

### The offline CTC beam search runs beside the next forward

`CtcGpuOptions.side_stream` (default on; `--decode-option side_stream=false`
turns it off). `decode_offline_async` issues the beam search and its read-back
on a side stream that waits for the main one. The search keeps one 256-thread
CTA per row resident while it walks the frames, and under a backlog the
offline padding guard keeps batches narrow -- about 14 rows at 64 clients on
U2++ -- so on the main stream most of an H100 idled behind it. On the side
stream the executor's next forward, queued a tick later, runs on those SMs; the
fp16 → fp32 widening of the log-probs moves across with the search.

The side stream reads the log-probs and lengths after the call returns, so both
are `record_stream`-ed. They are always fresh tensors: the offline graph returns
clones of its static outputs, so nothing the main stream rewrites in place is
read. `tests/decoders/test_ctc_gpu.py::TestCtcStrategySideStream` congests the
main stream on purpose to keep both orderings honest, and fails without either.

Transcripts are bit-identical -- the search reads the same fp32 log-probs.
Measured on U2++ on H100 (LibriSpeech dev-clean, in process, closed loop):
**1.13×** at 64 clients and **1.06–1.10×** at 256 (Zipformer CR-CTC: 1.15× and
1.07×); neutral at 4 and 16, and 1–1.5 % slower at one client, where one batch
is in flight and nothing waits to run beside it -- the stream switch and the
cross-stream wait, about 40 µs a batch, are all it adds there. The
transducer's fused greedy decode does the same (`TransducerOptions.side_stream`,
below).

### The transducer greedy loop is replayed, not issued

`TransducerOptions.loop_graphs` (default on; gated by `use_cuda_graphs` and
`use_transducer_cuda_graphs`) captures **16 iterations** of the greedy loop —
the frame gather, the joiner, `argmax`, the masks, the predictor step and the
`t`/`sym` updates — into one CUDA graph (`oasr/engine/greedy_graph.py`). The
host comes back once per replay to ask whether any row is still inside its
utterance, which is the eager loop's own termination check at its own stride, so
the two run exactly the same iterations. Keys are the exact batch width (padding
rows would change the joiner GEMMs' `M`) and a power-of-two frame capacity (a
padded frame is only ever read by a row that is already past its end). The
result is **bit-identical** to the eager loop — hypotheses, predictor state and
projection — and **3.46×** on the icefall transducer offline, 1.51× on Nemotron
(whose encoder is a larger share), 1.16× on Nemotron streaming. Word timings
(`track=True`, a per-iteration host decision) keep the eager loop, whose
predictor step is still captured by `PredictorStepGraphCache`; beam search has
loop graphs of its own (`oasr/engine/beam_graph.py`, below).

### The transducer greedy decode is one kernel

When the model's surface declares the tensors it reads, greedy decoding skips the
loop entirely: `oasr.transducer_greedy_decode`
(`include/oasr/transducer/greedy_decode.cuh`) runs the whole frame-synchronous
search in **one launch per batch** — one CTA per row (two rows a CTA once the
batch outnumbers the SMs), the joiner GEMV, `argmax`, the emit/advance
bookkeeping and the predictor step all on the device, with one device→host copy
at the end. The predictor declares itself through
`TransducerPredictor.stateless_tensors()` (a label-window embedding + grouped
conv, as icefall's stateless decoder) and the joiner through
`Joiner.additive_tensors()` (`output(act(enc_proj + dec_proj))`, tanh or ReLU);
either returning `None` — a non-additive joint, say — keeps the loop above (an
LSTM predictor has a kernel of its own, below). Half precision only. `lengths`
are clamped to `[0, T]` on the device, as the beam kernel clamps them, and
`supports()` asks the kernel whether its shared memory (static included) fits the
device, so an oversized model takes the loop instead of failing its launch.

* `TransducerOptions.fused` (default on). Offline, streaming and
  `decode_offline_async` all take it; a batch whose emissions overflow the
  kernel's buffer (`2 * frames + 32` tokens per row) is re-decoded by the loop
  rather than truncated. Word timings and speech activity ride along (`track`).
  Hypotheses, frames and final predictor state are **bit-identical** to the
  loop on data whose sums are exact (`tests/helpers/transducer.py`); on real
  weights the GEMVs accumulate in a different order, so a near-tie can flip —
  the LJSpeech WER is unchanged.
* `TransducerOptions.side_stream` (default on). The kernel keeps one CTA per row
  resident for the whole decode, so at `B=64` on a 170-SM card most of the GPU
  idles behind it. `decode_offline_async` issues it on a side stream that waits
  for the main one, and the executor's next forward fills the idle SMs. The
  side stream reads `enc_proj` and the lengths after the call returns, so both
  are `record_stream`-ed; `tests/decoders/test_transducer_fused.py` congests the
  main stream on purpose to keep both orderings honest. It only pays when a
  second batch is waiting — neutral with one batch in flight.
* **A small batch is decoded by a cluster per row** (sm_90+,
  `include/oasr/transducer/greedy_cluster.cuh`). One CTA per row is bound by how
  fast one SM pulls the two decode weights out of L2 — 1 MB on the icefall
  transducer, ~8 µs a step, 70 % of a batch-1 request's GPU time on one SM of
  170. For a batch up to 32 the launcher instead gives each row a thread-block
  cluster of up to 16 CTAs: both GEMVs' outputs are dealt to the cluster in
  blocks of 32, a CTA keeps its share of the weights in shared memory when it
  fits, and the candidates and decoder-projection slices cross the cluster with
  `st.async` into each CTA's shared memory, completing on an mbarrier. (A cluster
  barrier that orders those stores compiles to a GPU-scope `MEMBAR` on sm_120 and
  cost 0.58 µs a round with a global store in flight, against 0.22 µs.) Every CTA
  reduces the same candidates the same way, so all of them take the same
  decision without another exchange. An output's arithmetic is the one-CTA
  kernel's own fmaf chain — the same 16 K slices, summed in the same order — so
  tokens, frames and predictor state are **bit-identical** to it on any weights,
  and a row's result does not depend on the batch it came in or the kernel its
  batch got; a tracked posterior may move in its last bits. On real LibriSpeech
  decode inputs the kernel is 5.7× at batch 1–8 (16 CTAs), 3.1× at 16, 2.0× at
  32; a batch-1 Zipformer request goes from 4.59 to 3.08 ms p50. Past batch 32
  the one-CTA kernel stays, leaving the next batch's encoder the rest of the GPU.
  `oasr.transducer_greedy_decode(..., cluster=C)` pins a size (`1` = one CTA).

### An LSTM predictor's greedy decode is one cooperative launch

NeMo's RNN-T (Nemotron) carries recurrent state, so the kernel above does not
apply; its loop, even replayed from graphs, runs a dozen small kernels a step. A
predictor that declares its layers (`TransducerPredictor.recurrent_tensors()`: an
embedding and a stacked LSTM, gates i, f, g, o, prediction = the top layer's `h`)
with an additive ReLU joint (`Joiner.additive_tensors()`, declined when the head
or the decoder projection is quantized) is decoded instead by
`oasr.transducer_lstm_greedy_decode`
(`include/oasr/transducer/lstm_greedy.cuh`): up to 64 rows a launch, a wider
batch in several, offline and streaming.

A step there reads the 16.75 MB vocabulary head, and an emission also the two
LSTM layers (13.1 MB), far more than one SM -- or one cluster -- streams quickly.
So the kernel is one cooperative launch, one CTA an SM, its rows in lockstep:
each CTA owns a share of the vocabulary, of the hidden units (all four gates of
each, so the cell update stays local) and of the decoder projection, and the CTAs
meet at a grid-wide barrier after each LSTM layer, the projection and the joint.
The weights are the tensor cores' A operand and the batch its B, so one read of a
weight serves eight columns and a step costs the weights rather than the rows.
The columns need not be different rows, either: a row evaluates its next frames
together, up to eight, and the first of them that is not blank decides. The ones
before it were blank under that very predictor state, so this is the
frame-by-frame loop's decision exactly, in ~40 % of its rounds on read speech
(0.62 a frame against 1.59, Nemotron on LibriSpeech dev-clean).

Every rounding point of the loop is kept (fp32 gates, the cell stored rounded
while `h = round(o · tanh(c))` uses the unrounded cell, the joiner input rounded
before its ReLU, logits rounded before the argmax). The dot products accumulate
in an order of their own, but a fixed one, so a row's tokens, frames and carried
state are the same bits whatever batch it shares, however many frames a round
takes and whichever of the plans below runs it.

**One kernel, a plan per GPU.** What differs between GPUs is how many 16-output
blocks of the weights a CTA owns and how much shared memory it has to stream them
through, so `lstmGreedyPlan` sizes every launch from those two:

| GPU | CTAs | head blocks a CTA owns | stage ring | resident head blocks |
|---|---|---|---|---|
| T4 (sm_75, 64 KB) | 40 | 21 | 46 KB | 0 |
| A10G (sm_86, 100 KB) | 80 | 11 | 81 KB | 0 |
| L4 (sm_89, 100 KB) | 58 | 15 | 81 KB | 0 |
| A100 (sm_80, 164 KB) | 108 | 8 | 89 KB | 3 |
| H100 (sm_90, 228 KB) | 132 | 7 | 74 KB | 7 (all) |
| B200 (sm_100, 228 KB) | 148 | 6 | 94 KB | 6 (all) |
| RTX 5090 (sm_120, 100 KB) | 170 | 5 | 81 KB | 0 |

(Nemotron, 64 rows.) `oasr.functionals.transducer.lstm_greedy_plan(..., sms=, smem=)`
returns any GPU's plan on any other, and `grid=` / `smem=` on the decode run a
smaller GPU's plan on a larger one, which is how the tests hold every plan to the
same bits. A GPU that cannot hold a batch at all takes it in narrower launches.

**Two things are compiled in instead.** Below sm_80 the instruction is the 8-wide one,
the loads are plain and only fp16 is served; its sums round in other places, so a
Turing GPU's last bits are its own. And a pass is cut among a CTA's warps by the rate
of the architecture's tensor cores, which changes no bit. `-DOASR_LSTM_TARGET_SM=<sm>`
builds another architecture's code for the GPU at hand, and the tests run all of it.

The launch takes every SM, so `decode_offline_async` queues it on the forward's
own stream, not the side stream, and a streaming engine's pre-warm loads it
instead of capturing a loop graph per cohort width.

Every utterance starts from the same state, a step of the LSTM on blank. The
strategy computes it for one row, repeats it, and keeps it until a weight changes:
at the batch's own width a GEMM picks its kernel by its rows, and the start would
carry the batch into the transcript.

## Per-family options

**Do not add a field to `EngineConfig` for one family.** Each strategy declares an
options dataclass and points `options_cls` at it (`decode/options.py`), then reads
`self.options`.

```python
@dataclass
class MyOptions:
    beam_size: int = option(4, legacy="my_beam_size", doc="Beam width.")
```

`legacy=` names a deprecated flat `EngineConfig` attribute carrying the same
default — that is how the existing families keep their public API and their
`oasr-server` flags working.

Resolution order: **defaults → the legacy field → `EngineConfig.decode_options`**.
An unknown key in `decode_options` **raises at engine construction**, naming the
valid ones.

Operators reach every knob through the generic `oasr-server --decode-option k=v`,
typed from the field's declared type, so a new family needs no new flag. The
annotation, not the default, decides: `nbest: Optional[int] = None` takes
`nbest=4` as the int 4 (it used to stay the string `"4"`), and `none` / `null`
as `None`. A field a string cannot spell, such as a decoder sub-config, is
refused by name. From Python, JSON or YAML, a sub-config is given as an instance
or as a mapping of the fields to change —
`decode_options={"decoder_config": {"wfst_search_beam": 30.0}}`, or
`asrbench -o 'decode_options={decoder_config: {wfst_search_beam: 30}}'`. The
mapping overlays the legacy field if one was set, else the family's own default
(so `ctc_wfst` keeps `search_type="wfst"`). Its string values are typed the way
`--decode-option` values are, and an unknown field, or a value that is neither
an instance nor a mapping, raises at engine construction. This is what
stopped `EngineConfig` growing a field per family, and what stopped a Whisper
engine constructing a CTC beam config and a WFST config it would never read.

Knobs that govern the *tick loop* rather than one family — `max_tick_ms`,
`decode_steps_per_tick`, `max_decode_slots`, `decode_kv_budget_gib`,
`decode_admit_window_ms` — stay on `EngineConfig`: the executor owns those, not
the strategy.

## The incremental AR protocol

A strategy with `incremental = True` implements three methods:

| Method | Called when |
|---|---|
| `begin_offline(requests, enc_out, enc_lengths)` | the offline executor has encoded a micro-batch; it runs the prefill |
| `advance(budget: StepBudget)` | once per engine tick, while rows remain |
| `has_pending()` | the executor asks whether to keep ticking |

Prefilled requests are parked `RUNNING` in a pending pool and advanced within a
**dual** per-tick budget (`StepBudget.for_tick`):

- at most `EngineConfig.decode_steps_per_tick` batched decoder steps, **and**
- at most `EngineConfig.max_tick_ms` of wall clock,

whichever binds first. Call `budget.take()` before every batched decoder step and
stop when it returns `False`. A launch that runs several steps calls
`budget.take_up_to(n)` instead, which returns how many of them it may run, `0`
once the tick is spent.

**A step count alone does not bound tick time.** Step cost is model-dependent by
an order of magnitude between a tiny AED decoder and a 7B LM, and the dispatcher
holds the GIL for a whole tick, so the deadline is what actually bounds cancel
latency, admission latency and inter-partial cadence
(`.artifacts/engine_perf.md` §3).

A tick that spends its decode budget does not also prefill — bounded by
`_MAX_SKIPPED_ADMITS` so admission cannot starve. Admission is additionally gated
by `max_decode_slots`, by the decoder-KV budget (`decode_kv_budget_gib`) and,
optionally, by `decode_admit_window_ms`: a coalescing window that holds a thin
waiting queue so near-simultaneous arrivals are *encoded and prefilled* together.

### Groups merge, so arrival order stops mattering

An AR decoder step is **weight-read bound**: its cost barely depends on how many
rows it carries, so total forwards is the sum over groups of each group's step
count and two groups cost about twice one group of the same total rows. A freshly
prefilled micro-batch is therefore *absorbed* into a group already generating
(`IncrementalArStrategy._absorb`).

What used to make that impossible was a **shared scalar** generation offset on
both decoder surfaces. Both now index their KV per row
([`oasr/cache/decoder_state.py`](../oasr/cache/decoder_state.py)):

| Vector | Meaning |
|---|---|
| `lens` | keys cached per row — and so the row's next **write index** |
| `starts` | first valid key per row, i.e. left padding (`None` for a fixed prompt) |
| `positions` | *derived*, `lens - starts` — a fourth vector could disagree with the other two |

`lens`/`starts` are exactly the `kv_lens` / `kv_starts` window pair
`oasr.layers.Attention` already takes as two length vectors, so per-row offsets
cost no materialized mask and reach the fused kernel on the same terms the
uniform case did.

Merging is declared, not assumed: `can_merge` refuses a cache grown by
`torch.cat` (no room for a second offset) and a *dense* AED state whose encoder
window has a different width (dense cross-attention is read unmasked over the
whole window; paged, each row's window is its own `kv_lens` entry, so any two
merge). A beam group is never offered to it (its slot grid advances by one
group-wide `steps` counter). `merge_groups=0` turns merging off for an A/B.

### Decoder-KV storage

`kv_storage` picks where the decoder KV lives — the self-attention and, for an
AED, the cross-attention over the encoder window. Both modes are row-indexed and
present the same self-attention surface, so neither decoder branches on the choice
there; Whisper's cross-attention reads the pool's pages or its group's own
tensors.

| | Where | Merge costs | Notes |
|---|---|---|---|
| `dense` | a `(B, H_kv, cap, D)` buffer per group | a copy of both caches | what beam search uses regardless |
| `paged` | one persistent `BlockPool`, one block table per row | nothing — the tables concatenate | a row holds only the pages it filled; required for step graphs and for admission by expected length |
| `auto` (default) | whichever of the two the family can *use* | — | paged exactly when steps will be captured |

**`auto` is a trade, not a preference.** Paged storage costs **3%** on
Qwen2-Audio-7B and **9%** on whisper-tiny — the block-table indirection, one
gather per layer per step plus a paged loader that gathers rows where the dense
one reads a run. What it buys is a pool allocated once for the
process instead of a capacity buffer per prefill, a merge that moves no K/V,
addresses stable enough to capture a step into a CUDA graph, and admission by
expected rather than maximum length (below), since only a row of a pool can be
swapped out and back. The first of those
does flatten the peak — a dense `select` `index_select`s the whole capacity
buffer, so its transient grows with rows × capacity (2804 MiB at 8 rows on the
7B, against 323 MiB paged plus a fixed 2120 MiB pool) — but the one that pays for
the indirection is the captured step, so `auto` resolves to `paged` on CUDA when
`step_graphs` is on *and* the decoder declares `supports_step_graphs`, and to
`dense` otherwise. Either value can be named explicitly, which is what makes the
A/B possible.

**An AED pages both halves.** Paged, Whisper's cross-attention K/V is a second,
fixed-extent slot per row in the same pool (`decoder_state.build_cross_kv`):
prefilled with the whole encoder window, reserved at exactly that size, written
once per layer at prefill and read after through the same paged attention path
as the self-attention (`kv_lens` = the window, the row's block table). That is
what leaves a step with nothing at a per-batch address, so Whisper declares
`supports_step_graphs` and `auto` pages it. Its per-row footprint is declared
(`decoder_cache_spec.cross_attention_len`) and counted in `kv_bytes_per_row` and
in the pool, dense or paged — at large-v3 the cross half is ~245 MB of a ~320 MB
row, so a budget without it admits rows by a fraction of their size. The paged
read goes through the fused kernel where dense went through SDPA: whisper-tiny's
gate moved 3.73 → 3.67 (two fewer errors), `kv_storage="dense"` still gives 3.73
exactly, and paged eager equals paged replayed.

Beam search stays dense: a paged row's pages are its own, so the repeated-index
`select` that expands and reorders a beam grid would alias two slots onto one
page, and `PagedDecoderKv.select` refuses rather than corrupting.

### Admission by expected length

A row's position budget is its prompt plus `max_new_tokens`, and a transcript
is a few dozen tokens against a cap of hundreds. Reserving the whole budget at
admission (`kv_admission="ceiling"`, `DecoderKVCacheManager.can_admit` checking
every live row's ceiling) means growth can never fail, and it means most of the
pool is reserved and never written: Qwen2-Audio-7B held about 10 rows of
`max_batch_size=32`, on a decode that is weight-bandwidth bound and wants rows.

`kv_admission="expected"` (the default) admits by what rows actually reach, and
makes room when they outgrow it:

- **The expectation.** Once 8 rows have finished, a new row is charged the mean
  pool pages the last 256 finished rows held at their end, plus one, and a live
  row what it holds plus its expected remaining growth (the mean tokens generated,
  less what it has) plus a page for its next launch. Before that, every row is
  charged its ceiling, as before. `IncrementalArStrategy.kv_admissible_rows`
  answers the executor with that count; one prefill is still held to the rows the
  `decode_kv_budget_gib` affords at their ceilings, because that is how many rows'
  prefill transient the budget reserved.
- **Preemption.** Before each launch, the strategy checks that the pages the
  launch will map are free. While they are not, the **most recently admitted**
  row anywhere is swapped out: its pages are copied to host memory
  (`PagedDecoderKv.export_row`) and freed, and its tokens, detokenizer state and
  pending logits move with it. The oldest rows therefore always make progress.
  The last row in flight is never swapped out: alone, it would come back to the
  same pool and swap itself out again. It also cannot outgrow a pool the budget
  sized for at least one row at its ceiling. A prefill whose prompts do not fit
  makes room the same way instead of rejecting the batch.
- **Resumption.** At the start of each `advance`, swapped-out rows come back
  oldest first while their pages and expected growth fit beside what the live rows
  are committed to (`PagedDecoderKv.restore`), and merge into a running group. The
  K/V come back byte for byte, so a resumed row decodes the tokens it would have.
  No new row is admitted while one waits.
- **Left padding.** A speech-LLM prefill left-pads every row to its batch's
  longest prompt. A row's whole pages of padding map to the pool's one scratch
  page instead of pages of its own (`DecoderKVCacheManager.create(lead=...)`),
  so a 2 s clip batched with a 30 s one holds its own footprint. The padding is
  never read unmasked (it lies before the row's `kv_starts`), and the logits are
  bit-identical.

Dense storage and beam search keep `"ceiling"`: only a paged row can be swapped
out and back. `kv_admission="ceiling"` is the A/B.

Measured on Qwen2-Audio-7B (bf16, RTX 5090, a 1,000-utterance LibriSpeech
backlog, `max_batch_size=32`): rows in flight went from 10.9 to 20.8 on average,
and backlog throughput rose 1.14×. Single-request latency is unchanged, and the
LJSpeech-200 WER gate is identical (5.67 %). After this change the pool no longer
sets the width: at least a third of its pages stayed free. What sets it is
admission itself: one prefill per admitting tick, capped at the rows the budget
fits at their ceilings, because that is how much prefill memory it reserved.
Preemption is the safety net for traffic that outgrows the expectation: a backlog
sorted shortest first, whose long clips arrive after short ones set a small
expectation, swapped 2 rows and finished every request.

### Decoder-step CUDA graphs

`step_graphs` (**on** by default) replays each decoder step from a
`torch.cuda.CUDAGraph` captured per `(rows, block-table width bucket)` — see
[`oasr/engine/decoder_graph.py`](../oasr/engine/decoder_graph.py). Paged storage
is the prerequisite, which `kv_storage="auto"` selects: a graph records the
addresses it reads, and a capacity buffer is allocated per decode group. A family
whose decoder does not declare `supports_step_graphs` runs eager, and that is not
an error — `auto` then keeps it on dense storage too, so it pays nothing.

Rows are an **exact** key and the width is bucketed, so a server can reach
`max_decode_slots` row counts times the buckets its rows span. That is hundreds
of shapes, not a handful: Qwen2-Audio-7B at 64 slots spans seven buckets, and one
server held 197 shapes after 2,000 requests. The cache has to hold the shapes in
use, because a step whose shape it does not hold runs eager, at about twice a
replay's cost. `step_graph_max_captures` (1024) is how many each cache keeps;
single steps, loops and prefills count separately.

Two things make that many affordable and keep the limit from becoming a cliff:

* **The logits are one buffer every shape writes.** A captured shape used to keep
  its own `(rows, V)` output, 0.30 MiB a row at a 156k vocabulary, which was all
  the tensor memory it held: 1.5 GiB over those 197 shapes. The step's logits
  are now an ordinary block of the graph pool, copied inside the graph into a
  buffer the whole cache shares and reused by the next capture. `step` clones
  that buffer before returning, as it always did; the loop graphs share theirs
  the same way. What a shape still holds is its small static inputs and the
  driver's copy of the graph.
* **A full cache keeps the shapes in use, not the first ones it met.** At the
  limit, a new shape replaces the least recently replayed one, but only once it
  has been asked for `REPLACE_AFTER_MISSES` (8) times while that one sat unused;
  until then it steps eager. Replacing on the first miss would capture on every
  step whenever more shapes are live than the cache holds, and a capture costs
  several eager steps. When the shapes in use simply take turns, each capture
  replays between two misses of any other shape, nothing is replaced, and the
  cache behaves as one that only refuses.

Every call a cache does not serve is counted under one cause
(`DecoderStepGraphCache.stats()`: `fallback_saturated`, `fallback_failed`,
`fallback_disabled`, `fallback_uncapturable`), next to its replays, captures and
evictions. A capture that fails is remembered rather than retried — each attempt
costs a warm-up forward and then runs eager anyway — and an out-of-memory during
capture turns the cache off for the engine and releases the graphs it held,
because that is a fact about the process rather than about the shape.

**The win is a small-batch win.** A decoder step is weight-read bound, so what a
graph removes is the *launch* half: at one row that is most of the step, and by
eight rows the GPU has enough work per step to hide it. Qwen2-Audio-7B, bf16,
burst arrivals through `engine.step()`, σ over 3 runs:

| rows | dense | paged | paged + graphs |
|---|---|---|---|
| 1 | 0.747 s ±0.032 | 0.752 s (1.01×) | **0.483 s ±0.003 (0.65×)** |
| 8 | 0.920 s ±0.004 | 0.976 s (1.06×) | 0.974 s ±0.001 (1.06×) |

Eight simultaneous rows is a **wash** — repeats put the pair between 0.99× and
1.06×, and what it is paying there is the *paging*, not the graphs: paged alone
costs the same 1.06×.

What decides the default is the working point a caller actually hits. Every batch
**ends** small — rows finish at different steps, so the tail of any decode runs at
one to three rows — and utterance lengths in a real corpus vary far more than in
a synthetic burst. On the 200-utterance LJSpeech manifest at `max_batch_size 16`,
through `transcribe_offline`, encoder and prefill included, σ over 3 interleaved
rounds:

| arm | wall | RTFx | p50 | p99 |
|---|---|---|---|---|
| dense | 16.88 s ±0.05 | 76.3 | 66.1 ms | 160.8 ms |
| paged | 17.59 s ±0.24 (1.042×) | 73.3 | 67.6 ms | 112.5 ms |
| **paged + graphs** | **15.17 s ±0.11 (0.899×)** | **85.0** | **55.3 ms** | **84.7 ms** |

Transcripts byte-identical across all three arms, all 200 utterances; that rate
is pinned in `ci/wer-reference.json`. So: **+11% throughput and −47% p99 where a
caller actually is, and a wash on a wide synchronous burst.**
`--decode-option step_graphs=0` is the A/B if your load is the second shape.

So it is **on by default**, and `kv_storage="auto"` follows it into paged storage.
What earned that is coverage rather than a better number: replayed steps are
bit-identical to eager across head dims 32/64/128 and 8- and 16-token pages —
the geometry axis is what a different checkpoint really varies, and both of this
repo's capture defects lived in the paged loader at particular
`(head_dim, block_size)` pairs — plus a corpus-scale run saying the transcripts do
not move, plus the failure handling above. What is still thin, and worth knowing
before trusting it on a new model: **one** real checkpoint, and no long-running
soak on the serving path.

Not everything is capturable, and the parts that are not are declared rather than
discovered (`BaseDecoder.supports_step_graphs`), then checked per state: the
graph cache captures a state only when every component a step reads is paged on
its pool (`capturable`). A paged AED state is `{"kv", "cross"}`; the cross half
is only a key-length vector and a block table, copied into static buffers like
the self-attention's, and the shape key gains its (bucketed) table width. A
*dense* AED state still carries per-group cross K/V and is refused. Measured on
whisper-tiny offline: paged + graphs **1.96×** at `B = 32` and **3.08×** at
`B = 8` against dense eager (paged eager alone is 0.75-0.80×: the indirection
without the capture). Beam search does not page its KV at all, so it never
reaches this path.

### Several steps per launch, read one launch behind

A captured step still leaves the host one round trip per token: filter the
logits, `argmax`, read the token back, decide which rows finished, copy the next
step's inputs in. Profiled on Whisper-tiny at 64 rows, the GPU waited on the host
for about two thirds of every step. The decoder loop graph
(`DecoderLoopGraphCache`) replays `loop_steps` (8) greedy steps per launch, with
the family's logits filter, the `argmax` and the token feedback on the device. The
host reads the tokens once per launch, and with `loop_readahead` (on) it reads
each launch's tokens while the GPU runs the next one.

Three rules keep this the same decode:

* **No row runs past its cap.** The cap is a step count, known before a launch, so
  a launch never has more steps than the row with the least room has left,
  counting the tokens still in flight.
* **A row ends at its first EOS.** Whatever it chose after that is dropped, and
  its extra K/V lands in pages it owns, freed when the row is retired one launch
  later.
* **A row is fresh for one launch only.** Whisper's `begin_suppress_tokens` hold
  EOT, so treating a row as fresh again because its first tokens are still in
  flight forbade EOS on its next launch, and rows ran on past their end ("…
  Xavier. You"). The mask comes from the launches, not from the tokens read.

**It pays only where a step is host-bound,** so a batch-width bucket starts on
single steps and the first 8 are timed. A bucket loops from then on only if the
median step's host time is at least a quarter of its GPU time. Once one bucket is
decided, the undecided ones follow the nearest decided one. Measured medians:
Whisper-tiny 0.43–0.62, Whisper large-v3 0.03–0.14, Qwen2-Audio-7B 0.02. Two
simpler designs were measured and dropped. A fixed eight steps for every model
cost large-v3 30 % of single-request latency (72 → 94 ms), because each finishing
row wastes up to a launch of ~2 ms steps. A width tuned from timings kept
capturing new `(rows, width)` shapes on live traffic and halved Whisper-tiny's
backlog. Timing the loops themselves, instead of single steps, captured loop
graphs that a GPU-bound model then never used: Qwen2-Audio's warm-up took 10 s
instead of 4.5. `loop_steps=0` is the A/B (single steps throughout).

The AED prefill's prompt forward is captured too (`DecoderPrefillGraphCache`,
for a decoder that declares `supports_prefill_graphs`). The state is allocated
and the cross-attention K/V written eagerly, then the prompt forward replays,
keyed by the batch width, since Whisper's prompt and encoder window are fixed. It
outputs the final-norm hidden rather than logits, so a capture holds `B × P × D`
instead of `B × P × V`.

Measured on an RTX 5090, in process, LibriSpeech test-clean under 30 s, two
interleaved rounds against the previous release:

| Model | backlog req/s | single request p50 |
|---|---|---|
| Whisper-tiny (fp16, 64 rows) | 795–826 → **1,085–1,089** | 8.8–9.0 → **6.3–6.4 ms** |
| Whisper large-v3 (fp16, 32 rows) | 36.5 → 36.1 | 71.6 → 71.6 ms |
| Qwen2-Audio-7B (bf16, 16 rows) | 13.1 → 13.1 | 209–210 → 209–210 ms |

Large-v3 and Qwen2-Audio decide not to loop, and their transcripts are
unchanged. Whisper-tiny's first-pass transcripts are identical to the
single-step path's on all 256 utterances and on 64 single requests. Later passes
differ on at most two utterances, by a punctuation mark or a capital. A row
that ends stays in the batch until a later launch reads it, which changes the
shapes its neighbours run at, and the single-step path already moves one of the
two between its own passes.


Both AR shapes have beam search, and the two implementations differ for a reason
worth understanding before adding a third.

| | File | Hypotheses live | Why |
|---|---|---|---|
| Frame-synchronous (transducer) | `decode/transducer_beam.py` | scores and label windows on the **device**; per-frame back-pointers, walked once per chunk (on the device by the fused kernel) | one beam step per encoder frame, so a host-side list-of-lists reorder would be Θ(T²) |
| Label-synchronous (AED, LLM) | `decode/incremental_beam.py` — `ArBeamGroup` | as host lists | an AR step is a full decoder forward, so `k` list copies are free next to it |

The label-synchronous one needs **no new model method**: on dense decoder KV
`select(state, idx)` is an `index_select`, so repeated indices both *expand* a
prefilled batch into a `B × k` grid and reorder it onto each slot's parent. Paged
KV refuses a repeated index, so a beam runs on dense KV. A slot emitting EOS is
banked as a completed candidate rather than retiring its request; a request
retires when `beam_size` candidates are banked, no live slot is left, or its
token cap binds.

Options: `beam_size`, `length_penalty`.

Both are gated by the same property — **beam width 1 must reproduce greedy
token-for-token** — which is the only exactness oracle available without a
reference implementation.

The transducer strategy is the exception that says so: `beam_size > 1` is refused
at construction for a *recurrent* predictor, because modified beam search
gather-reorders states in one `(B, k, ctx)` buffer, which only expresses a label
window. See [models.md](models.md#the-transducer-predictor-state-is-opaque).

The transducer beam records, per frame and slot, only the slot it extended and the
label it took; `walk_chunk` walks those back-pointers once per chunk (offline: once
per utterance) into the tokens each final slot emitted and the slot it grew from. A frame is therefore the same handful
of `(B, k)` writes at any utterance length, where the previous `(B, k, cap)` token
buffer was gathered onto the new parents, scattered into and masked every frame.

Streaming keeps every live stream's beam as one row of a `BeamSlotPool`: a tick
gathers its cohort's rows by slot, runs the chunk and scatters the rows home, so a
stream's device state is one `(k, ctx)` row however long it runs, and a cohort whose
membership changes every tick costs one gather and one scatter rather than a stack
and a split of per-stream states. Tokens stay on the host, split at the beam's
common prefix: what every hypothesis agrees on is committed -- final, since every
later hypothesis extends one of today's -- so a chunk costs `O(k x suffix)` per
stream rather than `O(k x transcript)`. Slot `j` always holds the `j`-th best
hypothesis (each frame's top-k comes back sorted, and a finished row keeps its
order), so a partial reads slot 0 without reading a score back, and the scores of
every stream that ends in a tick are read back in one copy (`finalize_batch`).

Every op of a step is fixed-shape for a given `(B, k)` and no step needs a host
decision, so `TransducerOptions.loop_graphs` replays the frame loop from CUDA graphs
16 frames at a time (`oasr/engine/beam_graph.py`), with the same exact-width keys and
power-of-two frame capacities as the greedy loop graphs. Replay and eager are
bit-identical in every hypothesis and score. The batch is padded to the next power
of two **before** the graph/eager branch, with rows that get no frames and so leave
the real rows untouched: a streaming cohort's width walks `1..max_batch_size`, and
one capture per exact width overran the 48-capture budget, so every wider tick ran
the eager loop; padded, `max_batch_size = 64` is seven captures. The eager loop was host-bound: 33
launches per frame, the GPU 10% busy, and the wall time flat from `B = 64` to
`B = 256`. Measured on the icefall transducer (RTX 5090, `B = 64`, `k = 4`, 256
frames), the decode went from 118 ms to 15 ms. In-process on LJSpeech-200, `k = 4`
went from 533x to 2,059x real time against greedy's 2,414x, with WER unchanged.

Everything a frame does after the joiner -- `log_softmax` of the float-cast logits,
the score add, the `top-k` over the beam's `k * V` candidates, the `(parent, label)`
split, the masks for finished rows and the label-window reorder -- runs as one kernel,
`oasr.transducer_beam_topk` (`TransducerOptions.fused`; about fourteen torch launches
otherwise). Its scores are **bit-identical** to the torch composition: it reproduces
torch's warp log-softmax (the kernel torch dispatches for a row of at most 1024
floats) element for element, and calls libdevice's precise `__nv_expf` / `__nv_logf`
by name because `--use_fast_math` maps `expf` / `logf` to approximate intrinsics.
Candidates are ranked by score, then by lower `j * V + v`; `torch.topk` keeps the
same set but sorts ties with an unstable network, so two hypotheses with *equal*
scores can come out in the other slot order -- on 2,000 LJSpeech utterances at
`k = 4` and `k = 8`, no transcript changed. A vocabulary over 1024 or a beam over 32
is the declared `transducer-beam-topk` kernel gap; fp32 and CPU are out of scope.
Measured per frame at `B = 64, k = 4, V = 500`: 8 us against 45 us; the graphed
decode 15.5 ms to 8.1 ms.

With `fused` on (the default) a whole chunk is **one launch**,
`oasr.transducer_beam_decode` (`include/oasr/transducer/beam_decode.cuh`), the beam
counterpart of the greedy kernel and built on the same tensors (`stateless_tensors()`,
`additive_tensors()`). A CTA holds one utterance's `k` hypotheses and runs every frame
on the device: the joiner over all `k` rows (the head read once per frame for all of
them), the selection above, and the predictor for the hypotheses that took a label --
a hypothesis that took blank keeps its parent's window, so its decoder projection is
copied rather than recomputed. After the last frame it walks the back-pointers itself,
so the host reads each hypothesis's tokens instead of the history: the host walk had
grown to a quarter of the decode once the frames were fast.

A frame is then bounded by how fast one SM pulls the two weights (512 KB each here)
out of L2, so while the batch leaves an SM for each, an utterance is served by a
thread-block **cluster pair** (sm_90+): the two CTAs take alternate GEMV passes,
exchange logits and projections through distributed shared memory, and run the
selection on the same data. The pair, a lone CTA and any batch width produce the same
bits -- an output's arithmetic is one fixed fp32 chain whoever computes it -- so
padding a cohort, or crossing the width where pairs stop fitting, cannot move a
stream's result. Against the frame loop the GEMVs keep every rounding point but
accumulate in their own order (the library GEMMs also round split-K partials to the
activation dtype at some shapes), so a logit can move by an ulp; on data where every
sum is exact the two agree bit for bit (`tests/kernels/test_transducer_beam_decode.py`).

A beam over 8 (the hypotheses' accumulators are registers), a vocabulary over 1024, a
dtype other than fp16/bf16, or a working set past the device's shared memory runs the
frame loop instead, counted in `fused_stats`; so does a model that does not declare the
tensors, which is found out once and not counted.
Measured on the icefall transducer (RTX 5090, 256 frames, against the replayed frame
loop with the fused selection): the decode at `B = 64` went from 7.9 ms to 4.3 ms at
`k = 4` and from 9.6 ms to 5.9 ms at `k = 8`; on 2,000 LJSpeech utterances in-process,
`k = 4` went from 13.7K to 15.6K times real time with every transcript unchanged.

Transducer greedy is `beam_size=1` by construction and caps per-frame emissions
with `EngineConfig.transducer_max_sym_per_frame`.

## Per-request options

`oasr.engine.DecodingOptions` rides on `Request.decoding` and is dict-coercible
at the PyO3 boundary.

| Field | Applies to |
|---|---|
| `n_best` | beam families — the executor detokenizes the top N into `RequestOutput.nbest_texts` on finals. **Rejected** above 1 on a stream under `vad.mode="segment"` |
| `max_new_tokens` | AR families. Lowers the engine's `max_new_tokens`, never raises it: the decoder-KV pool and the admission budget are sized for the engine's value, so a larger request is clamped, and ends with `finish_reason="length"` if it reaches the clamp |
| `temperature`, `top_k`, `top_p` | AR families, via `generation/sampling.py::select_next_tokens`; greedy stays a batched argmax fast path. A sampled row is filtered and drawn on the device and lands with one `index_copy_`, so sampling adds no host sync to a step; the draws are made per row, as before, so a seeded run draws the same tokens. AR beam search ignores all three |
| `prompt` | LLM (memoized suffix re-encode; also settable deployment-wide as `EngineConfig.llm_prompt`) and AED (Whisper), where the checkpoint has `<|startofprev|>`. **Rejected** elsewhere — see [Whisper's text prompt](#whispers-text-prompt) |
| `task` (`"transcribe"` / `"translate"`) | families with a task token — AED (Whisper). **Rejected** elsewhere |
| `language` (ISO-639 primary subtag) | families with a language token — AED (Whisper) — and models that condition their encoder on it — Nemotron's language prompt, under the transducer family. **Rejected** elsewhere |
| `word_timestamps` | families that can align, in the mode the request runs in. **Rejected** elsewhere — see [Word timings](#word-timings) |
| `vad_events`, `single_utterance`, `endpoint_silence_ms` | an engine with `vad.mode` set and a detector for the mode the request runs in; the last two streaming only. **Rejected** elsewhere — see [vad.md](vad.md#what-clients-see) |

AR finals carry `RequestOutput.finish_reason` — `"stop"` or `"length"`. The other
families leave it `None` on an ordinary final. They set `"length"` when a CTC
beam filled its token buffer (`ctc_cuda`, `ctc_aed_rescoring`) or a stream
exhausted its encoder cache, and `"stop"` when an endpoint ended the stream. A
request that failed carries `"error"`, with the stage in `error_stage`, in every
family.

### Two classes of option

Most options describe *how thoroughly* to decode. A family that ignores one
returns the same transcript, so ignoring is a performance surprise at worst.

`task`, `language`, `prompt`, `word_timestamps` and the speech-activity options
are different: they describe *what is decoded*, or a field the caller will look
for. A family without the control that silently ignored them would return a
transcript of something else — a different task, a different language — with
nothing in the response to say the request was not honoured; or a response whose
missing `words` array is indistinguishable from an utterance that had no words in
it.

So a strategy declares what it can act on:

```python
class LlmDecodeStrategy(IncrementalArStrategy):
    selective_options: ClassVar[Tuple[str, ...]] = ("prompt",)
```

and `DecodeStrategy.validate_options` rejects a `task`, `language` or `prompt` set
outside that list, `word_timestamps` outside `word_timing_modes`, and a
speech-activity option the engine's `vad` configuration cannot serve. The
declaration can be a property where the answer is the checkpoint's: the AED
family lists `prompt` only for a checkpoint that has the token a prompt is
introduced by. `ASREngine.request_options` is the list for the loaded model,
and `GET /v1/models` publishes it. It
runs at admission — from *every* entry point, the batched serving one and the
single-request `add_request` the Python API uses — so the rejection is scoped to
its own request rather than to the admit batch it was coalesced into. A family
that *can* act on an option overrides the method to add the checkpoint-level
check — whether *this* Whisper snapshot knows `<|yue|>` is a checkpoint question,
and answering it at admission is what keeps an unknown language out of a prefill
shared with unrelated requests.

Adding a selective option to a family means listing it and, if the answer depends
on the checkpoint, overriding `validate_options`. Nothing else changes.

An option can also belong to the *model* rather than the family. Nemotron fuses
a language prompt into its encoder output, so `language` decides what the
transducer family is handed rather than anything it does. The model declares it
in `BaseAsrModel.encoder_options`, and `validate_options` treats that list as
supported next to `selective_options` and asks the model to resolve the value
(`validate_encoder_options`). The same family therefore admits `language` on a
prompted Nemotron checkpoint and refuses it on an icefall transducer. The value
then reaches the forward per row: through `encoder_conditioning` offline, and
streaming through a `persistent` slot state the streaming runtime fills at
admission (`stream_conditioning`).

## Word timings

`word_timestamps` fills `RequestOutput.words` with
`WordTiming(word, start, end, confidence)`, plus per-token
`RequestOutput.timestamps` and an utterance-level `confidence`. Code lives in
`decode/alignment.py` (the shared half), `decode/ctc_align.py` and
`decode/attention_align.py` (the two aligners).

### Where the spans come from

Alignment is genuinely per family; only the *second* half is shared.

**The rule is: ask the decoder, do not re-derive.** A frame-synchronous decoder
already knows *when* it emitted each token at the moment it emits it, and
recovering that afterwards costs far more than recording it — the CTC path was
briefly a forced-alignment pass and measured **ten times the cost of the decode
it decorated**, for information the beam had already had.

| Family | Where the frame comes from | What a span means |
|---|---|---|
| `ctc_cuda` | the beam **records the emitting frame beside the token** as it decodes (`ctc_decoder.cuh`: `ctime` flat, `time_storage` paged); reading it out is a copy | the frames between two emissions; spans tile |
| `ctc_aed_rescoring` | the same, indexed at the beam row that **won the fusion** | as above |
| `transducer` | the encoder frame each label was emitted at, recorded by the greedy decode | as above — the two frame-synchronous families share `emission_fields` so they cannot describe a span differently |
| `paraformer` | CIF fire boundaries — free, the predictor computes them to produce the acoustic embeddings at all. Handed over as lists through `span_fields`, the span counterpart of `emission_fields`, so no per-token object is built | the integration window that fired that token |
| `aed` | cross-attention DTW over the checkpoint's published `alignment_heads` (`attention_align.py`) — a label-synchronous decoder has no frame index, so this is the one family where deriving is the only option | where the decoder looked while producing the token |
| `ctc_wfst`, `llm` | **none**, declared | — |

`ctc_align.py`'s `forced_align` is retained as a **test oracle**, not a decode
path: it is an independent implementation of the same question, checkable
bit-for-bit against `torchaudio.functional.forced_align`, and the kernel's
frames are validated against it. The beam commits at the *leading edge* of a
label's posterior peak — on the peak frame for about three quarters of tokens
and one frame before it for the rest, never later — which is why the confidence
lookup takes the max over `[t, t+1]` rather than reading `t` alone.

### Frames, not seconds, cross the boundary

A strategy reports `TokenAlignment` in *encoder frames*; `FrameClock` converts
using `frame_shift_ms × lfr_n × encoder.subsampling_rate` — three numbers every
architecture already declares (Conformer 40 ms, Whisper 20 ms, Paraformer 60 ms,
Nemotron 80 ms). When the geometry cannot be resolved the clock is `None` and the
request is **refused**, because a wrong seconds-per-frame produces spans that are
uniformly wrong by a constant factor and look entirely plausible.

### Words are cut out of the transcript

The word pass asks the tokenizer for `token_pieces(ids)` — whose contract is
that the pieces concatenate to exactly what `decode` returns — and splits the
resulting string. So every emitted `word` is a literal substring of
`RequestOutput.text`, in order. Reassembling words from tokenizer pieces instead
would break for every kind in the tree: sentencepiece `▁`, byte-BPE `Ġ`,
FunASR's `@@` merges and CJK spacing all depend on neighbouring tokens. Runs of
space-less scripts (CJK, kana, Hangul) split per character, the convention both
FunASR and Whisper use.

`token_pieces` is a tokenizer-axis method with a default (drive
`decode_incremental` one id at a time) that is correct where a longer prefix's
rendering extends the shorter one's, and a one-pass override in `symbol_table`
and `funasr_char`. It exists because this grouping is **on the decode path**: the
default is quadratic in tokens for any tokenizer that has not also overridden
`decode_incremental`, and the character-by-character scan that used to sit around
it profiled larger than the CTC decode it was decorating.

### Where the pass runs

In C++ — `csrc/alignment/word_timings.cc`, bound as `oasr._C.alignment`. Emission
frames go in and words, per-token timestamps and the utterance confidence come
out in **one call per row**, so a frame-synchronous family builds no per-token
Python object at all. The step loop holds the GIL for every request the engine
finishes, and this pass used to spend it one interpreter operation per token and
per rendered character.

There is **no Python implementation and no switch to select one**. A fallback is
a slow path a deployment can land on without noticing — here, one costing more
per request than the decode itself, on the GIL-holding thread — so
`oasr/engine/decode/alignment.py` is marshalling only. The same applies to the
beam read-back and to `SymbolTableTokenizer.token_pieces`, the one tokenizer
method the grouping calls.

Nor is the extension's absence guarded against: `csrc/alignment/word_timings.cc`
is in `OASR_SOURCES`, so a `pip install -e .` that succeeded has it, and there is
no state where `oasr._C` imports but `oasr._C.alignment` does not. The one
configuration without it is `test-cpu.yml`, which compiles nothing — the module
resolves to `None` there so `import oasr` keeps working, and the tests that
exercise the pass skip.

The rule is still checked against a Python statement of itself, but that oracle
lives in `tests/decoders/test_alignment.py`, where nothing at runtime can reach it:
randomised input through both, and every Unicode code point for the whitespace
and space-less classifications, required to agree **exactly**.
Changing the C++ means changing the oracle in the same commit.

Two things had to be pinned rather than approximated to make that equality hold:
whitespace is Python's own `str.isspace()` (29 code points, not ASCII and not
`std::isspace`), and the confidence mean is an explicit accumulation on both
sides rather than `sum()`, which is Neumaier-compensated on CPython 3.12 and not
on 3.10 — the oracle must not agree only on the interpreter it happens to run
under.

The pass runs on the step loop. A batch that asks for word timings decodes
synchronously (`decode_offline_async` returns `None` for it), so neither its
read-back nor this pass overlaps the next micro-batch's encoder forward, as an
ordinary batch's read-back does.

Word confidence is the mean of its tokens' posteriors, and
`RequestOutput.confidence` the mean over all of them. The mean rather than the
product: a joint sequence probability decays geometrically with length, which
ranks a long correct transcript below a short uncertain one.

### Declared per family **and per mode**

```python
@property
def word_timing_modes(self) -> Tuple[str, ...]:
    return () if self._beam > 1 else ("offline", "streaming")
```

A property rather than a class attribute, for the same reason
`BaseEncoder.streaming_kind` is one: the honest answer can depend on the
configuration. A transducer times both modes under greedy and **neither** under
beam search (walking the beam's back-pointers returns each hypothesis's labels,
not their frames). An AED engine times offline only, and only with a decoder
exposing `cross_attention` — under beam search its group retains no encoder row
to re-forward against, so it declares nothing.

CTC times **both** modes, which is the direct consequence of recording rather
than deriving: a stream's log-probs are gone by the time its transcript is
final, so a forced-alignment design could not have served streaming at all.

`validate_options` refuses at admission with a message naming the modes that do
work, so the request fails rather than returning a response with the field
silently absent.

### Cost, and who pays it

Nothing runs unless a request asked. `OutputProcessor.decode_offline` drops the
request list entirely when no row in the micro-batch set the option, so an
ordinary batch takes exactly the path it took before. Paraformer fills per-token
`timestamps` and `confidence` for every request, since its CIF boundaries exist
either way; only its word pass is opt-in.

The frames themselves are recorded unconditionally — one `int` write per beam
extension, and one more load/store in the copy-on-write loop that already
computes those addresses. Measured on a Conformer at batch 16, that is **within
noise** (1.710 ms → 1.704 ms over interleaved arms) and the transcripts are
identical. What is opt-in is the device→host copy and the word pass: asking for
timings costs ~4 ms on that batch, most of it the token→word grouping rather
than the timing.

The AED path is the exception: it costs one extra teacher-forced decoder forward
per finished row — deliberately *not* a hook on generation, which would put the
cost on every step of every request.

### How `task` / `language` reach the prompt

Whisper's SOT sequence is `[<|startoftranscript|>, <|lang|>, <|task|>,
<|notimestamps|>]`, built from `forced_decoder_ids` — i.e. **fixed when the
checkpoint was converted**. `WhisperModelConfig.sot_sequence(task=, language=)`
substitutes the corresponding slot, identifying it by the forced token *being* one
of the checkpoint's known task/language ids (recorded by the converter from the
tokenizer). Positions and ids move between Whisper releases — large-v3 added a
language and shifted every id after it — so anything pinned to a number would
select the neighbouring language, silently.

A multilingual snapshot lists the language slot as `null` in
`generation_config.json` (OpenAI and HF fill it by detecting the language) and
adds `<|notimestamps|>` in `generate` rather than listing it. The converter
fills the slot with `<|en|>` so the prompt has its length, appends
`<|notimestamps|>`, and records that the language was left open
(`WhisperModelConfig.detect_language`). A request's `language` replaces the
slot. Dropping the slot instead decoded every request from
`<|startoftranscript|> <|transcribe|>`, and refused every `language`.

### Language detection

A request that names no language has it detected, when the checkpoint leaves it
open. Whisper predicts the language at the position after
`<|startoftranscript|>`, so the prefill reads that one position
(`WhisperDecoder.peek_logits`, against the cross-attention K/V it has just
built), takes the most likely language token and writes it into the prompt
**on the device**. Nothing is read back there: the token for the response is
copied to page-locked memory without waiting and read when the row finishes.
A text prompt is left out of that read, as OpenAI's and HF's detection leave it
out.

The answer is `RequestOutput.language`: the language the request named, else
the one detected, else the checkpoint's own. A long file is decoded in windows,
each detecting for itself; the file reports the language most of its tokens
are in. `--decode-option detect_language=0` turns detection off, and unlabelled
audio is then decoded in the checkpoint's default (`<|en|>`), as it was before
detection existed. A native bundle written before the field existed has it
off: convert it again to turn it on.

### Whisper's text prompt

`prompt` is the text OpenAI's API describes: spellings, names and style to
carry into the transcript. It is encoded as `" " + prompt.strip()`, cut to its
last `max_target_positions // 2 - 1` tokens (223; fewer when `max_new_tokens` is
lowered) and placed ahead of the SOT sequence behind `<|startofprev|>`, which is
what OpenAI's `DecodingTask` and HF's `get_prompt_ids` build. A prompt that
spells a control token (`<|notimestamps|>`) is refused, as both of those refuse
it.

Three things follow from a prompt having a length of its own:

- **Rows are prefilled by prompt length.** The decoder's positions are absolute
  and its prompt forward rectangular, so `AedDecodeStrategy.begin_offline`
  prefills the rows of each length together and the groups join as any two do
  (per-row KV offsets). Every part is prefilled before any is queued, so a
  prefill that cannot reserve its KV still rejects the micro-batch whole.
- **A prompt comes out of the room for the transcript.** A prompted row gets
  the positions every row is budgeted and no more: `_room_after` bounds its
  generation by the position table and by `_position_budget`.
- **Positions move.** `<|nospeech|>` and the language are read at
  `<|startoftranscript|>`, wherever the prompt puts it, and word timings are
  aligned behind the prompt the row was decoded behind (the detected language
  included). A prompted prefill runs eager: its length is the client's, so a
  captured graph would serve one request.

On a long file every window is decoded behind the same prompt: the windows are
decoded in parallel and have no previous text to condition on.

Substituting a task or a language is **length-preserving**, which is what lets
a batch mixing tasks prefill as one rectangular tensor;
`AedDecodeStrategy._prefill` keeps the single `expand` when no request overrode
anything.

`DecodingOptions` is mirrored by `oasr_wire::DecodingParams` on the Rust side, and
the two key sets are asserted equal at engine startup
(`DecodingOptions.assert_matches_wire_keys`) — adding one on a single side used
to give an option that was accepted and silently ignored.

## Detokenization

`decode/detokenize.py::Detokenizer` is a thin adapter over the
[tokenizer axis](tokenizers.md). It also exposes `detokenize_incremental(new_ids,
state)` for the append-only families: `symbol_table` renders piece-locally, and
`huggingface`, `whisper` and `sentencepiece` use an anchored window (byte-BPE
fragments cannot be decoded alone), so a partial does not re-decode its whole
prefix.

## Adding a family

1. Implement the model-side decoder surface in `oasr/models/decoders/` — see
   [models.md](models.md#autoregressive-decoder-contracts).
2. Declare the required model surface in `oasr/models/interfaces.py::CAPABILITIES`.
3. `@register_decode_strategy("foo")` on a `DecodeStrategy`. Frame-synchronous:
   implement `decode_offline`, `decode_streaming_batch`, `decode_streaming_chunk`
   and `finalize`; an offline-only family raises from the last three.
   Label-synchronous AR: subclass `IncrementalArStrategy`, which has
   `incremental = True` and `begin_offline` / `advance` / `has_pending`, and
   implement `_prefill` and `_is_eos`.
4. Declare the family's knobs in an options dataclass and point `options_cls` at
   it.

Working references: `transducer.py` (frame-sync greedy, offline + streaming
sessions), `rescoring.py` (`consumes="both"`), `aed.py` / `llm.py` (incremental).
