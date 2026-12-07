# Shipped tuning database (system tier)

One JSON file per `(arch family, kernel family)`: `sm120/gemm.json`,
`sm120/conv1d.json`, `sm120/scaled_mm.json` (the int8 W8A8 GEMM of quantized
layers), `sm120/scaled_mm_fp8.json` (the fp8 e4m3 one), `sm90/gemm.json` (the
fp16/bf16 GEMM on H100), … Read by `oasr.tune.database`; the format, the tier rules and the
validator policy are documented there. The user tier
(`~/.cache/oasr/tune/v2/…`, written by tuning runs on the machine that measured
them) wins over these files per signature.

These files change **only by review**, like `ci/wer-reference.json`. Produce a
new one with `oasr tune build` on the target card and review the diff with
`oasr tune diff`; do not hand-edit timings.

## Provenance of the files here

### `sm90/gemm.json` — Conformer widths on H100 (2026-12-06)

The first sm_90 file (lane `sm90_wgmma`). Without it, H100 runs every fp16/bf16 GEMM
the shape heuristic sends to the native lane on one fixed config (`default`:
128×128×128, cluster 1×2, ping-pong), and the cost-model tier has no device model.

It was built by `oasr tune build --family gemm` (protocol 3, cover partition, 29.8 s)
on an otherwise idle H100 80GB HBM3 (132 SMs, `provenance.contended` false). Inputs
were two bf16 censuses of the WeNet U2++ Conformer (`$CKPT_DIR`):
- offline: LJSpeech-200 durations through the length-sorted batching replay,
  `max_batch_size=64`;
- streaming: chunk 16, widths 1–64.

That gives seven signatures and 135 points. The entries are `dt=half`, so they serve
fp16 and bf16 alike.

What the file selects (looked up per region, against the untuned arm at each point):

| Signature `(N, K)` | Regions | Against untuned |
|---|---|---|
| `(256, 256)` | `torch` to M = 12224, then `default` | 1.00–1.89× |
| `(256, 2048)` | `torch` | 1.06–2.54× |
| `(256, 4864)` | `torch` ≤ 724, `b64x64x64` ping-pong ≤ 2048, then `torch` | 1.19–3.96× |
| `(512, 256)` | `torch` to M = 16384, then `b192x128x128` (cluster 1×2) | 1.05–1.88× |
| `(768, 256)` | `torch` to M = 9152, then `b128x192x128` (cluster 1×2) | 1.03–1.85× |
| swish FF `(2048, 256)` | `b128x64x64` / `b128x128x64` cooperative ≤ 1024, then `default` | 1.00–1.43× |
| CTC head `(5008, 256)` | `b64x256x64` ping-pong ≤ 1024, then `default` | 0.95–1.08× |

Over all 135 points, 108 are ≥ 1.05× faster than untuned, 12 are within 1.00–1.05×,
and 15 are slower:
- All 15 slower points are the CTC head's GEMM + log-softmax at M = 16–362, at
  0.95–0.99× of the fused kernel.
- The partition weights points by census traffic, and the declared streaming mix puts
  most of its weight on widths 32–64. A separate small-M region did not buy back its
  boundary.
- A floor that never serves a config slower than the fallback at a measured point
  would recover these.

cuBLAS (`torch`) wins most of the small and middle M range. A 128-wide wgmma tile
leaves most of the 132 SMs idle there, and at M = 128 the K-deep projections run 2.5×
and 4.0× faster on cuBLAS.

End to end, `OASR_TUNE_USER_DB=off` against the file, U2++ in bf16, ABBA ×2, n = 4 per
arm:

| Workload | Speed-up |
|---|---|
| Engine bench, streaming, 10 streams, chunk 8 / 16 / 32 | **1.074× / 1.158× / 1.154×** |
| Engine bench, offline, batch 64 (host-bound) | 1.017× |
| Accuracy harness, streaming, chunk 16, width 1 / 4 | **1.044× / 1.051×** |

In streaming, every tuned run beat every untuned one. LJSpeech-200 transcripts are
identical with and without the file (0/200 differ): WER 4.055 offline and 3.585
streaming. `tests/kernels/tune` passes with the file shipped.

Regenerate in one go:

```bash
set -a; source .env; set +a
export CUDA_VISIBLE_DEVICES=0 OASR_TUNE_USER_DB=off
WORK=$(mktemp -d)
oasr tune census --ckpt-dir $CKPT_DIR --service-mode offline --max-batch-size 64 \
    --dtype bfloat16 --manifest benchmarks/manifests/ljspeech_200.jsonl \
    --audio-root $WAV_DIR --out $WORK/census_offline.json
oasr tune census --ckpt-dir $CKPT_DIR --service-mode streaming --max-batch-size 64 \
    --chunk-size 16 --dtype bfloat16 --out $WORK/census_streaming.json
oasr tune build --census $WORK/census_offline.json --census $WORK/census_streaming.json \
    --family gemm --out system --fresh --log $WORK/gemm_measurements.jsonl
```

### `sm120/scaled_mm_fp8.json` — Conformer fp8 widths (2026-10-21)

The fp8 family's first file (lane `sm89_fp8_mma`), built by `oasr tune build
--family scaled_mm_fp8` on an otherwise idle RTX 5090 from the same four census
shapes as `scaled_mm.json` below, in fp8: the U2++ Conformer quantized online
with `fp8_w8a8`, and the `smoothquant_fp8_w8a8_fused` checkpoint, each offline
(`max_batch_size=32`) and streaming (chunk 16, widths 1–64).  Every fp8 variant
computes the same bits (one summation order for every tile), so the bitwise
numerics gate holds as for int8.  The heuristic keeps small and mid M; at large M
(above M = 2040–7136 depending on the width) `b64x64x64_w32x32x64_s6_e4m3` wins
every signature where the heuristic picks a 128-wide tile -- the 64×64 tile keeps
two CTAs per SM at fp8's half-rate fp32 accumulation.  Regenerate as below with
`--quantization fp8_w8a8`, `--recipe smoothquant_fp8_w8a8_fused` and
`--family scaled_mm_fp8`.

### `sm120/scaled_mm.json` — Conformer int8 widths (2026-10-20; re-measured 2026-10-21, 2026-10-23)

Re-measured on 2026-10-23 for the new int8 production set and its ladder
heuristic (`oasr/jit/scaled_mm.py`, `_INT8_LADDER`).  The new set has seven
data-parallel tiles; the shallow-K ones keep two CTAs resident per SM.  It
replaced six tiles sized for one CTA per SM.  It was measured as below, from the
same four census configurations, with the SmoothQuant checkpoint recalibrated
by the current `oasr quantize` (156 layers).  Every region of all six signatures
now keeps the heuristic: no variant beats it by 1.05x over a region.  The one
override of the old file is gone: `(768, 256)` above M = 7136, where the old
heuristic's 128×256 tile spilled into a second wave.  At census points the
heuristic's tile is 1.26x faster than the old one at `(768, 256)`, M = 8160
(11.7 vs 14.7 us), and 1.32x at the quantizing `w_1`, M = 3552 (13.2 vs
17.4 us).  The paragraphs below describe the 2026-10-20 file and its tile set.

Re-measured on 2026-10-21 after the scaled-mm headers became element-generic
(the `impl_hash` validator marked the file stale): the same decisions, region
for region.

The int8 `scaled_mm` family's first file, built by `oasr tune build --family
scaled_mm` on an otherwise idle RTX 5090 (`provenance.contended` false) from four
censuses of the WeNet U2++ Conformer (`$CKPT_DIR`): quantized online with
`int8_w8a8`, and the `smoothquant_w8a8_fused` checkpoint (whose FFN `w_1` is a
quantizing `scaled_mm_quant` launch feeding `w_2`), each offline (LJSpeech-200
durations through the length-sorted batching replay, `max_batch_size=32`) and
streaming (chunk 16, widths 1–64) -- the same censuses `gemm.json`'s Conformer
rows were measured from.  Six signatures: `op=scaled_mm` at `(N, K)` = `(256,
256)`, `(256, 2048)`, `(512, 256)`, `(768, 256)`, `(2048, 256)`, and
`op=scaled_mm_quant` at `(2048, 256)`; census points plus ladder fill, M = 16–8608,
every production variant measured at every point (protocol 3; the quant op
data-parallel only), numerics gated bitwise against the heuristic's variant.

Five signatures are `[[null, "heuristic"]]`: the shape heuristic stays the pick
in every region (an entry still records that it was measured, so `tuning.strict`
passes and the report can tell measured from unseen).  `(768, 256)` takes
`b128x128x64_w64x64x64_s5` above M = 7136, where the heuristic's 128×256 tile
spills into a second wave (192 CTAs on 170 SMs; 1.09–1.10× at M = 8160).  No
Stream-K tile won anywhere (K ≤ 2048: 16 int8 K-tiles, too few to amortise the
barrier memset and the partial-tile fixup).  Regenerate in one go:

```bash
set -a; source .env; set +a
export CUDA_VISIBLE_DEVICES=0 OASR_TUNE_USER_DB=off
WORK=$(mktemp -d)
oasr quantize $CKPT_DIR $WORK/u2pp_fused --recipe smoothquant_w8a8_fused \
    --calib-manifest $LIBRISPEECH_DEV_DIR/manifest.jsonl
for CK in "--ckpt-dir $CKPT_DIR --quantization int8_w8a8" "--ckpt-dir $WORK/u2pp_fused"; do
  oasr tune census $CK --service-mode offline --max-batch-size 32 \
      --manifest benchmarks/manifests/ljspeech_200.jsonl --audio-root $WAV_DIR \
      --out $WORK/census_$((n++))_offline.json
  oasr tune census $CK --service-mode streaming --max-batch-size 64 --chunk-size 16 \
      --out $WORK/census_$((n++))_streaming.json
done
oasr tune build $(printf -- '--census %s ' $WORK/census_*.json) --family scaled_mm \
    --out system --fresh --log $WORK/scaled_mm_measurements.jsonl
oasr tune diff <previous scaled_mm.json> oasr/tune/db/sm120/scaled_mm.json
```

(`oasr tune …` / `oasr quantize …` are `python -m oasr.tune.cli …` /
`python -m oasr.cli quantize …` where the console script is not installed.)
`--family scaled_mm` leaves `gemm.json` alone; `--note "…"` records free text in
the file's provenance.  A census records its checkpoint by `model_name` (a Hub
repo id, or the checkpoint directory's basename) and its manifest relative to the
repository, never by an absolute path, so a shipped file carries no trace of the
machine that measured it.

### `sm120/gemm.json` — Conformer widths re-measured (2026-09-29)

The seven Conformer-CTC signatures (`(256,256)`, `(256,2048)`, `(256,4864)`,
`(512,256)`, `(768,256)`, the swish FF `(2048,256)` and the CTC head
`(5008,256)`) were re-measured with `oasr tune build` (protocol 2, top-16 +
cross-evaluation, cover partition) from an offline census (LJSpeech-200 durations
through the length-sorted batching replay, `max_batch_size=32`) and a streaming
census (chunk 16, widths 1–64). Regret against the measured oracle on those 149
points: converted table 8.8% geomean / 41% p95, re-measured 3.0% / 13.9%. End to
end (RTX 5090): offline Conformer 400 utterances **1.023×** over the converted
table (3 interleaved rounds, disjoint ranges), streaming neutral (~1.009×,
overlapping), LJSpeech-200 WER identical (4.085%, 108S 21D 10I). The file also
carries the device model (`model`) the resolver's model tier ranks uncovered
widths with, and a data-derived coverage basis.

### `sm120/gemm.json` (other signatures), `sm120/conv1d.json`

Converted on 2026-09-29 from the Python literals `_GEMM_HEURISTIC_RULES_SM120`
(`oasr/jit/gemm.py`) and `_CONV1D_HEURISTIC_RULES_SM120` /
`_CONV1D_ACTIVATION_HEURISTIC_RULES_SM120` (`oasr/jit/conv.py`) at `3a06738`.
The conversion is lossless: all 161,448 GEMM selections (7 SM families × 4 ops ×
62 `(N, K)` × 31 M × 3 dtypes) and 1,890 Conv1D selections were compared against
the literal selectors and are identical, including `GEMM_DEFAULT` identity and
the miss / inactive-arch counters. Comments that sat inside the literals are
each entry's `notes`.

Measured on an RTX 5090 (sm_120, 170 SMs) with `scripts/tune_asr_gemm.py`
(protocol 1: 64-call CUDA-graph loop, single-replay self-overlap gate,
`--min-speedup 1.05`), across several sweeps:

- Conformer-CTC widths — the original table; later re-tuned over the expanded
  candidate space (thin-N tiles, working serial split-K, parallel split-K,
  Stream-K).
- whisper-tiny `K=384` widths (2026-08-03): +2.2–3.8% encoder at batch ≥ 4, WER
  identical. The `(384, 1536)` small-M rows deliberately avoid cuBLAS: the
  encoder is CPU-issue-bound at batch 1–2 and the cuBLAS branch costs ~4.9 µs
  more per call to issue.
- The LSTM/RNN gate projection `(2560, 640)` (2026-08-23), measured GPU-only in a
  captured 100-call loop — a back-to-back launch loop cannot resolve it.
- **The 2026-08-24 capture-driven Zipformer sweep** (165 representative shapes
  captured from real checkpoints). A coverage census found Zipformer running
  `GEMM_DEFAULT` on 49 distinct `(op, N, K)` keys against 1 for Conformer; these
  are those keys. Every arm cleared the self-overlap gate (faster both
  back-to-back in one graph *and* on a single replay). Kernel-level 1.07–8.63×;
  end-to-end offline batch 64, 64 LJSpeech utterances, 6 interleaved arms of 25
  reps: 1.0192× min / 1.0151× median, transcripts identical. The sweep's other
  16 keys were measured and **not** kept (conformer 1.003×, paraformer 1.006×,
  whisper 1.002×, nemotron 0.993–1.004×, all inside their own σ).
- The Zipformer ConvNeXt pointwise contraction `(128, 384)`: a `block_n=16` rule
  once returned an empty transcript (CUTLASS's epilogue cannot address the tile);
  see that entry's notes.

Conv1D: exact production shapes only (Whisper's fixed-window frontend, widths 384
and 1280, and the Paraformer predictor conv), per dtype.
