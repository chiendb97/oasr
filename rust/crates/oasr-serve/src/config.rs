// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! CLI / runtime config.
//!
//! One engine per process, one process per GPU: the engine config is read like
//! `engine_worker.py` did (optional JSON file + flag overrides), and `--gpus`
//! has this same command line start one replica per GPU (`crate::launcher`).
//!
//! Every flag is also an environment variable, named after it: `--max-batch-size`
//! is `OASR_MAX_BATCH_SIZE`.  A flag on the command line wins over its variable,
//! and the variable over the default, so a container or a chart configures the
//! server without composing an argv.  [`Cli::try_from_argv`] is the parser both
//! entry points use; a test holds every flag to the naming rule.

use std::ffi::OsString;
use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches, Parser};
use oasr_asr::DecodePool;
use serde_json::{Map, Number, Value};

#[derive(Debug, Parser)]
#[command(
    name = "oasr-server",
    version,
    about = "OASR HTTP + gRPC frontend with in-process Python engine"
)]
pub struct Cli {
    // ---- Engine config (mirror EngineConfig essentials) ----
    /// Required: WeNet checkpoint directory.
    #[arg(long, env = "OASR_CKPT_DIR")]
    pub ckpt_dir: Option<PathBuf>,
    /// torch.dtype string ("float16" | "bfloat16" | "float32").
    #[arg(long, env = "OASR_DTYPE", default_value = "bfloat16")]
    pub dtype: String,
    /// Service mode — the engine runs in exactly one mode per lifecycle.
    /// "streaming" accepts chunk-by-chunk requests via the gRPC
    /// `StreamingRecognize` RPC; "offline" accepts full-audio requests via
    /// `POST /v1/speech:recognize` and the gRPC `Recognize` RPC.  The
    /// mismatched RPC returns `FAILED_PRECONDITION` at the service layer.
    /// "auto" (default) lets the checkpoint decide: streaming when its encoder
    /// and the decode family can stream, offline otherwise (Whisper, Paraformer,
    /// a speech-LLM, attention rescoring).  The mode chosen is logged at start-up.
    #[arg(long, env = "OASR_SERVICE_MODE", default_value = "auto")]
    pub service_mode: String,
    /// Optional: max batch size override.
    #[arg(long, env = "OASR_MAX_BATCH_SIZE")]
    pub max_batch_size: Option<u32>,
    /// Number of engine workers to run behind the request router — each a full
    /// `ASREngine` with its own scheduler, KV pool and CUDA graphs.  Requests are
    /// routed to the least-loaded worker and a streaming request stays sticky to
    /// the one that admitted it (`EnginePool`).
    ///
    /// Costs: each worker is a full copy of the weights, KV pool and graph pools,
    /// so VRAM scales with the count, as does startup time.  A derived pool is
    /// sized from what the card has free when *that* worker starts, so later
    /// workers get what earlier ones left.  An explicit `--max-num-blocks` is
    /// for **one** worker's `--max-batch-size`; it is not divided for you, and a
    /// pool too small for its batch truncates every stream (see the engine's
    /// startup warning).
    #[arg(long, env = "OASR_ENGINE_WORKERS", default_value = "1")]
    pub engine_workers: u32,
    /// Encoder chunk size (frames).
    #[arg(long, env = "OASR_CHUNK_SIZE")]
    pub chunk_size: Option<u32>,
    /// Streaming: physical blocks in the shared paged KV pool.  Unset (or `0`)
    /// **derives it from free VRAM** at startup (the engine's default,
    /// `max_num_blocks=None`), capped at what `--max-batch-size` streams can
    /// address, instead of hand-computing it from layers x heads x head_dim x
    /// dtype.
    ///
    /// With unlimited history an explicit count caps each stream at its share,
    /// `max_num_blocks / max_batch_size` blocks of 16 frames, where it ends with
    /// `finish_reason="length"`: the old default of 2048 cut every stream at
    /// ~41 s at a batch of 32.  An oversized pool OOMs at startup, so deriving is
    /// how one config moves between a 24 GB and an 80 GB card.  Inert in
    /// `--service-mode offline`, which allocates no pool.
    #[arg(long, env = "OASR_MAX_NUM_BLOCKS")]
    pub max_num_blocks: Option<u32>,
    /// Share of the device the engine may occupy in total — weights, caches and
    /// activations together — when it derives a capacity from VRAM
    /// (`--max-num-blocks 0`, or an AR decode family with no
    /// `--decode-kv-budget-gib`).  Engine default 0.90; the unspent remainder is
    /// headroom for CUDA-graph pools, AR prefill transients and allocator
    /// fragmentation.
    #[arg(long, env = "OASR_GPU_MEMORY_UTILIZATION")]
    pub gpu_memory_utilization: Option<f64>,
    /// Decoder type: `ctc_cuda` (GPU CTC beam, engine default) or `ctc_wfst`
    /// (in-tree GPU WFST beam search). Forwarded verbatim to the Python
    /// `EngineConfig.decoder_type`.
    #[arg(long, env = "OASR_DECODER_TYPE")]
    pub decoder_type: Option<String>,
    /// WFST decoding graph for `--decoder-type ctc_wfst`: a prebuilt `.img`
    /// image or a k2 `HLG.pt` (exported + cached on first use). Forwarded to
    /// `EngineConfig.fst_path`.
    #[arg(long, env = "OASR_FST_PATH")]
    pub fst_path: Option<String>,
    /// Decode-method selection among the checkpoint's capabilities (e.g.
    /// `ctc_aed_rescoring` on a U2++ hybrid, `llm` on a speech-LLM).  Unset
    /// runs the model's default decode family.  Forwarded to
    /// `EngineConfig.decode_method`; the engine validates the name against
    /// `model.capabilities` at startup.
    #[arg(long, env = "OASR_DECODE_METHOD")]
    pub decode_method: Option<String>,
    /// Speech-LLM only: the user prompt placed in the checkpoint's chat
    /// template next to the audio.  Unset uses the checkpoint's default ASR
    /// prompt.  Forwarded to `EngineConfig.llm_prompt`; per-request `prompt`
    /// decoding options override it.
    #[arg(long, env = "OASR_LLM_PROMPT")]
    pub llm_prompt: Option<String>,
    /// AR generation length cap per request (AED / LLM decode families).
    /// Engine default 448.  Per-request `max_new_tokens` decoding options can
    /// lower it, not raise it: the decoder-KV pool and the admission budget
    /// are sized for this value.
    #[arg(long, env = "OASR_MAX_NEW_TOKENS")]
    pub max_new_tokens: Option<u32>,
    /// Ceiling on total decoder-KV bytes across in-flight AR requests, in GiB.
    ///
    /// `--max-decode-slots` bounds admission by request *count*, which does not
    /// bound memory: a row's KV footprint is its position budget (prompt +
    /// generation cap) times the model's per-token rate, and prefill
    /// preallocates all of it.  Unset **derives** the ceiling from free device memory
    /// (see `--gpu-memory-utilization`); pass `0` to turn the byte budget off
    /// and leave the slot cap as the only limit.
    #[arg(long, env = "OASR_DECODE_KV_BUDGET_GIB")]
    pub decode_kv_budget_gib: Option<f64>,
    /// Streaming: recycle the oldest KV block when a stream reaches its cache
    /// ceiling, instead of finalising it with `finish_reason="length"`.
    ///
    /// Makes streaming memory bounded by construction and lets a stream run
    /// indefinitely.  Off by default because it changes the attention span of
    /// long streams.
    #[arg(long, env = "OASR_RECYCLE_STREAMING_HISTORY", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new())]
    pub recycle_streaming_history: bool,
    /// Decode audio longer than a fixed-window frontend supports by splitting
    /// it into windows and stitching the transcripts instead of rejecting it.
    ///
    /// Windows decode in parallel, so a long file costs about one window of
    /// wall clock rather than N sequential decodes.  Each window is at most
    /// the frontend's window long and is cut in a pause, so no window starts
    /// or ends in the middle of a word.
    ///
    /// On by default for a model with a fixed window (Whisper, Qwen2-Audio),
    /// where a longer file used to be refused; `--long-form false` restores
    /// the refusal.  `--long-form` alone means `true`.
    #[arg(long, env = "OASR_LONG_FORM", num_args = 0..=1, default_missing_value = "true", value_parser = clap::builder::BoolishValueParser::new())]
    pub long_form: Option<bool>,
    /// Deprecated and ignored: long-form windows are cut in pauses and share
    /// no audio.  Still accepted, so an existing command line keeps working;
    /// the engine logs a warning when it is given.
    #[arg(long, env = "OASR_LONG_FORM_OVERLAP_SECONDS")]
    pub long_form_overlap_seconds: Option<f64>,
    /// Repeatable `--decode-option k=v`, typed and validated against the active
    /// family's declared options during engine construction.
    #[arg(
        long = "decode-option",
        env = "OASR_DECODE_OPTION",
        value_name = "KEY=VALUE"
    )]
    pub decode_option: Vec<String>,
    /// Voice activity: `off` (default), `observe`, `endpoint` or `segment`.
    ///
    /// `observe` reports speech spans and events; `endpoint` additionally ends a
    /// streaming turn on silence, which is what makes the proto's
    /// `single_utterance` mean something; `segment` cuts audio at speech
    /// boundaries so the silence between them never reaches the encoder —
    /// offline by fanning the file out, streaming by skipping encoder chunks and
    /// resetting the stream across the gap.  `segment` needs a detector that can
    /// run ahead of the encoder (`--vad-backend silero` or `energy`); the engine
    /// refuses the combination at construction otherwise rather than silently
    /// labelling.
    #[arg(long, env = "OASR_VAD_MODE")]
    pub vad_mode: Option<String>,
    /// Which detector to run.  Unset means "the running decode family's own"
    /// — a CTC head already produces a per-frame blank posterior, so the common
    /// case needs no second model.  Named detectors are registry keys:
    /// `silero` (the neural one, needs `--vad-model-dir`), `energy` (the
    /// dependency-free baseline), `ctc_blank`, ...
    #[arg(long, env = "OASR_VAD_BACKEND")]
    pub vad_backend: Option<String>,
    /// Checkpoint directory for a detector that has weights — `silero` is the
    /// one that has them, and it is refused at construction without this rather
    /// than run with an uninitialised network.
    #[arg(long, env = "OASR_VAD_MODEL_DIR")]
    pub vad_model_dir: Option<String>,
    /// Where the detector runs; unset follows the engine, except for the offline
    /// splitter, which stays on the CPU so it does not synchronise the device on
    /// the admitting thread.
    #[arg(long, env = "OASR_VAD_DEVICE")]
    pub vad_device: Option<String>,
    /// Repeatable `--vad-option k=v` for the tuning knobs (`threshold`,
    /// `min_silence_ms`, `speech_pad_ms`, ...), typed by the engine from the
    /// declared field.  Same split as `--decode-method` / `--decode-option`:
    /// flags select, options tune, so a new knob never adds a flag.
    #[arg(long = "vad-option", env = "OASR_VAD_OPTION", value_name = "KEY=VALUE")]
    pub vad_option: Vec<String>,
    /// Quantize the model's GEMMs at load: a scheme name such as `int8_w8a8`
    /// or `fp8_w8a8` (online round-to-nearest W8A8 on an fp checkpoint; fp8
    /// needs sm89+). Omit to follow the
    /// checkpoint: a checkpoint written by `oasr quantize` is served quantized
    /// without this flag.
    #[arg(long, env = "OASR_QUANTIZATION")]
    pub quantization: Option<String>,
    /// Extra quantization setting, `key=value`, repeatable (e.g.
    /// `ignore=ctc.*`, `module_types=linear,pointwise_conv`,
    /// `kv_cache=fp8_e4m3`). Values are passed as strings and typed by the
    /// engine. `ignore` and `module_types` choose the layers online
    /// quantization quantizes, so they need `--quantization` and a
    /// full-precision checkpoint; `kv_cache` stands alone. Convolutions
    /// (`conv1d` / `conv2d`) need a calibrated checkpoint from
    /// `oasr quantize --module-types`.
    #[arg(
        long = "quantization-option",
        env = "OASR_QUANTIZATION_OPTION",
        value_name = "KEY=VALUE"
    )]
    pub quantization_option: Vec<String>,
    /// Maximum incremental decoder steps per tick; bounds dispatcher starvation.
    #[arg(long, env = "OASR_DECODE_STEPS_PER_TICK")]
    pub decode_steps_per_tick: Option<u32>,
    /// Incremental (AED / LLM) decode: wall-clock cap on one tick's decode phase,
    /// in milliseconds.  The step cap above bounds work, not time, and step cost
    /// varies across architectures, so this is what actually bounds
    /// cancel latency, admission latency and the streaming-partial interval —
    /// the dispatcher holds the GIL for a whole tick.  Engine default 25;
    /// 0 disables (step cap only).
    #[arg(long, env = "OASR_MAX_TICK_MS")]
    pub max_tick_ms: Option<f64>,
    /// Incremental (AED / LLM) decode: hold a thin waiting queue this many
    /// milliseconds so near-simultaneous arrivals prefill as **one** decode
    /// batch.  Groups can merge after prefill, so this window primarily avoids
    /// the merge copy and an extra encoder/prefill pass.  Trades first-token
    /// latency for throughput; engine default 0 (off).
    #[arg(long, env = "OASR_DECODE_ADMIT_WINDOW_MS")]
    pub decode_admit_window_ms: Option<f64>,
    /// Incremental (AED / LLM) decode: max AR requests in flight before
    /// new-batch admission pauses.  Unset defaults to the engine's
    /// max_batch_size.
    #[arg(long, env = "OASR_MAX_DECODE_SLOTS")]
    pub max_decode_slots: Option<u32>,
    /// Offline only: overlap per-request admission prep (waveform load, scale,
    /// frame stamp) with the GPU ``step()`` on a daemon prep thread.  Helps at
    /// high concurrency (a deep backlog to pipeline); can slightly regress at
    /// low concurrency due to GIL contention, so it is opt-in.  No effect in
    /// streaming mode.
    #[arg(long, env = "OASR_OVERLAP_ADMIT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new())]
    pub overlap_admit: bool,
    /// Preferred batch sizes (comma-separated, e.g. `1,4,16,32,64`).  Drives
    /// the encoder CUDA-Graph pre-warm so the first request at each B value
    /// replays a captured graph instead of triggering capture mid-traffic.
    /// Values must be <= max_batch_size; the engine dedupes/sorts internally.
    #[arg(long, env = "OASR_PREFERRED_BATCH_SIZES", value_delimiter = ',', num_args = 1..)]
    pub preferred_batch_sizes: Option<Vec<u32>>,
    /// Offline scheduling policy.  ``"window"`` (engine default) length-sorts
    /// batches within the oldest ``max_batch_size * 4`` requests, always
    /// including the oldest; ``"bucket"`` groups by audio length using
    /// ``max_offline_pad_ratio`` as the safety cap; ``"fcfs"`` is strict FIFO
    /// with no bucketing (bigger batches under HTTP-trickle admission but more
    /// padded compute waste); ``"sjf"`` is shortest-job-first.
    #[arg(long, env = "OASR_SCHEDULE_POLICY")]
    pub schedule_policy: Option<String>,
    /// Padded-waste ratio cap for the length-aware policies (window, bucket,
    /// sjf): a candidate is rejected if adding it would push
    /// ``(max_len * batch_size) / sum_len`` above this value.  Engine default
    /// is 4.0; raise to 8-16 for service workloads where the per-batch padding
    /// cost is much smaller than the per-batch dispatch overhead — directly
    /// grows per-step batches from 10-20 to 30-60 on mixed-length traffic.
    #[arg(long, env = "OASR_MAX_OFFLINE_PAD_RATIO")]
    pub max_offline_pad_ratio: Option<f64>,
    /// Offline length-aware batching: hard cap on **padded** input frames per
    /// micro-batch (``max_len * batch_size`` in pre-subsampling frames).  Unset
    /// bounds each micro-batch solely by ``max_batch_size``.  Exact-equivalent
    /// to the padded forward — only batch composition changes — so it trims
    /// padded GPU waste on mixed-length offline traffic without accuracy drift.
    #[arg(long, env = "OASR_MAX_BATCH_FRAMES")]
    pub max_batch_frames: Option<u32>,
    /// Offline length-bucket tolerance: group requests so ``min_len/max_len >=
    /// this`` within a batch.  ``0`` disables (engine default), relying solely
    /// on ``max_offline_pad_ratio``.
    #[arg(long, env = "OASR_LENGTH_BUCKET_RATIO")]
    pub length_bucket_ratio: Option<f64>,
    /// Max seconds a waiting request may sit before it is force-admitted even
    /// without an ideal length-bucket peer (starvation bound).  Engine default
    /// 0.2.
    #[arg(long, env = "OASR_MAX_WAIT_TIME")]
    pub max_wait_time: Option<f64>,
    /// Streaming: when true (engine default) admission length-sorts the waiting
    /// queue so each batched paged forward is length-similar.  Pass ``false``
    /// for ``schedule_policy``-ordered admission (lower per-stream latency, more
    /// padded compute).
    #[arg(long, env = "OASR_STREAMING_COHORT_ADMIT", value_parser = clap::builder::BoolishValueParser::new())]
    pub streaming_cohort_admit: Option<bool>,
    /// Streaming: capture the CTC decode step into a per-state CUDA graph.
    /// Engine default false (the per-non-blank D2H of log-prob slices outweighs
    /// the launch saving at production scale); enable for small-B / many-short-
    /// utterance deployments.
    #[arg(long, env = "OASR_USE_CTC_CUDA_GRAPHS", value_parser = clap::builder::BoolishValueParser::new())]
    pub use_ctc_cuda_graphs: Option<bool>,
    /// Streaming: capture the batched fbank/mfcc feature extraction into a CUDA
    /// graph per B bucket.  Engine default false; enable for fixed preferred-B
    /// deployments where the launch saving beats the per-replay copy.
    #[arg(long, env = "OASR_USE_FEATURE_CUDA_GRAPHS", value_parser = clap::builder::BoolishValueParser::new())]
    pub use_feature_cuda_graphs: Option<bool>,
    /// Offline: when the encoder forward is captured into CUDA graphs.
    /// `startup` (the server's default in offline mode) captures the whole plan
    /// -- the batch sizes times the frame buckets below, by default powers of two
    /// to 32 and lengths to 35 s -- before serving and never while serving: a
    /// batch pads up to the nearest captured shape, or runs eager when none
    /// holds it.  `lazy` captures a shape the first time traffic brings it.
    #[arg(long, env = "OASR_OFFLINE_GRAPH_CAPTURE", value_parser = ["lazy", "startup"])]
    pub offline_graph_capture: Option<String>,
    /// Offline graph batch widths (comma-separated, e.g. `1,2,4,8,16,32`).  A
    /// batch pads up to the next one; a wider batch runs eager.  Engine
    /// default: `--preferred-batch-sizes`, else powers of two up to
    /// max_batch_size (under `startup` capture, also the widths half-way
    /// between, `1, 2, 3, 4, 6, 8, ... 48, 64`, and at most 64).
    #[arg(long, env = "OASR_OFFLINE_GRAPH_BATCH_SIZES", value_delimiter = ',', num_args = 1..)]
    pub offline_graph_batch_sizes: Option<Vec<u32>>,
    /// Offline graph lengths in feature frames, 100 per second at the usual
    /// 10 ms hop (comma-separated, e.g. `500,1000,2000,3500`).  A batch pads up
    /// to the smallest that holds its longest row; a longer one runs eager.
    /// Engine default: every 64 frames, up to `--offline-graph-max-frames`
    /// (lazy) or 35 s of audio (startup).
    #[arg(long, env = "OASR_OFFLINE_GRAPH_FRAME_BUCKETS", value_delimiter = ',', num_args = 1..)]
    pub offline_graph_frame_buckets: Option<Vec<u32>>,
    /// Longest offline graph, in feature frames, for the default 64-frame
    /// ladder of lengths (engine default 4096; the startup plan also stops at
    /// 35 s of audio).
    #[arg(long, env = "OASR_OFFLINE_GRAPH_MAX_FRAMES")]
    pub offline_graph_max_frames: Option<u32>,
    /// Streaming interim-partial cadence: ``1`` (engine default) emits a partial
    /// every step (one batched D2H read-back), ``N>1`` every N-th step, ``<=0``
    /// disables interim partials (final transcript only) for throughput.
    #[arg(long, env = "OASR_PARTIAL_DECODE_INTERVAL")]
    pub partial_decode_interval: Option<i64>,
    /// Streaming: issue the interim-partial read-back non-blocking and emit the
    /// previous step's partial (one-chunk lag) so the blocking sync leaves the
    /// critical path.  Engine default false (lowest first-token latency).
    #[arg(long, env = "OASR_OVERLAP_PARTIAL_READBACK", value_parser = clap::builder::BoolishValueParser::new())]
    pub overlap_partial_readback: Option<bool>,
    /// Streaming: extract the next step's features after issuing this step's
    /// encoder forward, so the host-side feature pack runs against the GPU
    /// instead of ahead of it.  Engine default true; costs one step of pipeline
    /// depth (~10 ms per 640 ms chunk).  Pass `false` to get the strictly
    /// serial order back.
    #[arg(long, env = "OASR_STREAMING_FEATURE_LOOKAHEAD", value_parser = clap::builder::BoolishValueParser::new())]
    pub streaming_feature_lookahead: Option<bool>,
    /// Offline: collate the next micro-batch on a side CUDA stream while the
    /// current one's encoder forward runs, so batch selection and the fbank stop
    /// sitting in front of an idle GPU.  Engine default true; one extra
    /// micro-batch of features is in flight.  Pass `false` for the serial tick.
    #[arg(long, env = "OASR_OFFLINE_COLLATE_PREFETCH", value_parser = clap::builder::BoolishValueParser::new())]
    pub offline_collate_prefetch: Option<bool>,
    /// Offline: longest single request the front-end may hand over in
    /// **page-locked** host memory, in seconds of audio.  Engine default 300.
    ///
    /// Pinning is what lets the engine DMA each row of a micro-batch straight
    /// into the padded device batch instead of packing it into staging first —
    /// one copy of the waveform after the codec instead of two.  Page-locked
    /// memory is process-global and the allocator keeps what it takes, so what
    /// is pinned at once is bounded by `--max-pinned-audio-total-seconds`; `0`
    /// turns the hand-off off entirely and everything falls back to ordinary
    /// heap buffers, which is the older, slower, still-correct path.
    #[arg(long, env = "OASR_MAX_PINNED_AUDIO_SECONDS")]
    pub max_pinned_audio_seconds: Option<f64>,
    /// Offline: most audio held in page-locked memory at once, across every
    /// request, in seconds.  Engine default 3600 (~230 MB at 16 kHz).  A request
    /// past it gets ordinary heap memory, and an idle engine returns the host
    /// cache's pages when it holds more than this cap could need.  `0` turns the
    /// hand-off off, like `--max-pinned-audio-seconds 0`.
    #[arg(long, env = "OASR_MAX_PINNED_AUDIO_TOTAL_SECONDS")]
    pub max_pinned_audio_total_seconds: Option<f64>,
    /// Offline: pack several utterances into one gapless varlen encoder forward
    /// instead of padding each micro-batch.  Requires ``service_mode=offline``.
    #[arg(long, env = "OASR_ENABLE_SEQUENCE_PACKING", value_parser = clap::builder::BoolishValueParser::new())]
    pub enable_sequence_packing: Option<bool>,
    /// Token budget (post-subsampling encoder frames) for one packed row when
    /// ``enable_sequence_packing`` is set.  Engine default 8192.
    #[arg(long, env = "OASR_MAX_PACKED_FRAMES")]
    pub max_packed_frames: Option<u32>,
    /// Full EngineConfig JSON file; values override individual flags above.
    #[arg(long, env = "OASR_ENGINE_CONFIG")]
    pub engine_config: Option<PathBuf>,
    /// Display label for tracing / logs (defaults to "engine").
    #[arg(long, env = "OASR_ENGINE_LABEL", default_value = "engine")]
    pub engine_label: String,

    // ---- Several GPUs behind one port ----
    /// Serve from several GPUs behind this server's ports: start one replica
    /// `oasr-server` per listed GPU (`--processes-per-gpu` for more), each with
    /// `CUDA_VISIBLE_DEVICES` set to its device and bound to a private loopback
    /// port, and route every request, stream and realtime session to the ready
    /// replica with the fewest in flight.  A comma list of device ordinals --
    /// read the way CUDA would read them in this process, so through an
    /// inherited `CUDA_VISIBLE_DEVICES` -- or `all`.  Every other flag is passed
    /// to each replica and applies to it alone (`--max-concurrent-requests`,
    /// `--max-batch-size`, ...).  A replica that exits, or stops answering
    /// `/readyz` for a minute, is restarted.  Unset: one engine in this process,
    /// as before.
    #[arg(long, env = "OASR_GPUS", value_name = "LIST|all")]
    pub gpus: Option<String>,
    /// Replica processes per GPU behind the router; implies `--gpus 0` when
    /// `--gpus` is unset.  Offline serving wants one (the batched forward fills
    /// the GPU); streaming is host-bound, and a second process is a second GIL.
    /// Replicas sharing a GPU start one after another, each sizing its pools
    /// from what the last left free.
    #[arg(long, env = "OASR_PROCESSES_PER_GPU", default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub processes_per_gpu: u32,
    /// Start replicas that differ, behind the same ports: each `--replica-set`
    /// is a group of replicas with flags of its own, written as
    /// space-separated `flag=value` pairs.  `gpus=` and `processes-per-gpu=`
    /// place the set (default: `--gpus` and `--processes-per-gpu`); any other
    /// pair is a server flag the set's replicas are started with, which must
    /// not also be on the command line.  The use it exists for is both modes
    /// behind one port: `--replica-set 'gpus=0 service-mode=offline'
    /// --replica-set 'gpus=1 service-mode=streaming'` sends uploads to the
    /// offline replicas and realtime sessions and gRPC streams to the
    /// streaming ones.  A set may not change the model (`ckpt-dir`,
    /// `served-model-name`, ...): requests are not routed by `model` yet.
    /// Repeat the flag for each set; in the variable, separate sets with `;`.
    #[arg(long, env = "OASR_REPLICA_SET", value_name = "FLAG=VALUE ...")]
    pub replica_set: Vec<String>,
    /// The flags given on the command line itself (not through a variable or
    /// a default), by field name.  A `--replica-set` reads it: what is on the
    /// command line is passed to every replica and wins there.
    #[arg(skip)]
    pub command_line_flags: Vec<String>,
    /// Set by the launcher on each replica: write the addresses this process
    /// bound to this file (JSON), once both listeners are up.
    #[arg(long, hide = true)]
    pub report_bound_addrs: Option<PathBuf>,

    // ---- Server ----
    /// Address of the HTTP listener.  The default answers this machine only:
    /// the server has no access control unless `--api-key` is set, so
    /// listening on every interface is a choice (`0.0.0.0:8080`), not what a
    /// first run does.  The container image makes that choice, through
    /// `OASR_HTTP_BIND`, because a container's loopback reaches nobody.
    #[arg(long, env = "OASR_HTTP_BIND", default_value = "127.0.0.1:8080")]
    pub http_bind: SocketAddr,
    /// Address of the gRPC listener; as `--http-bind`.
    #[arg(long, env = "OASR_GRPC_BIND", default_value = "127.0.0.1:50051")]
    pub grpc_bind: SocketAddr,
    /// Require this key on every request: `Authorization: Bearer <key>` over
    /// HTTP and the realtime WebSocket (or the `openai-insecure-api-key.<key>`
    /// subprotocol from a browser), `authorization` metadata over gRPC.
    /// `/healthz`, `/readyz` and the gRPC health service stay open, for
    /// probes.  Prefer the `OASR_API_KEY` environment variable: a flag is
    /// visible to every user of the machine.  Unset, the server answers
    /// anyone who can reach its address.
    #[arg(long, env = "OASR_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Accept-queue depth of both listeners (the `listen(2)` backlog; the
    /// kernel caps it at `net.core.somaxconn`).  tokio's and std's `bind` use
    /// 128, and a burst of new connections past that drops SYNs, which a client
    /// retries only after Linux's 1 s initial retransmission timeout: 256
    /// clients connecting at once cost ~200 of their requests a full second.
    #[arg(long, env = "OASR_LISTEN_BACKLOG", default_value_t = 4096)]
    pub listen_backlog: u32,
    #[arg(long, env = "OASR_MAX_CONCURRENT_REQUESTS", default_value_t = 256)]
    pub max_concurrent_requests: u32,
    /// Streaming: live streams one engine worker holds beyond its slots
    /// (`--max-batch-size`) before it refuses new ones with `RESOURCE_EXHAUSTED`
    /// (HTTP 503).  A stream past the slots waits for one to free, and live audio
    /// does not wait: measured with 512 sessions on a 256-slot pool, the overflow
    /// saw its first partial after 3.9 s (p50) and nothing told the client why.
    /// A refusal lets a load balancer place the stream elsewhere.  The effective
    /// cap is `min(--max-concurrent-requests, slots + this)`; inert offline.
    #[arg(long, env = "OASR_MAX_WAITING_STREAMS", default_value_t = 16)]
    pub max_waiting_streams: u32,
    /// Largest audio payload one request may carry, in MiB.  Drives **both**
    /// the HTTP body cap and the gRPC `max_decoding_message_size`, because
    /// tonic's undeclared 4 MiB default against HTTP's 256 MiB meant the same
    /// audio was accepted on one surface and rejected on the other — and the
    /// docs recommend gRPC as the higher-throughput offline path.
    #[arg(long, env = "OASR_MAX_AUDIO_MIB", default_value_t = 256)]
    pub max_audio_mib: usize,
    /// Longest **decoded** audio one request may carry, in seconds of audio
    /// whatever its sample rate.  0 disables.
    ///
    /// `--max-audio-mib` bounds the *encoded* body, and once compressed
    /// containers are accepted the two stop being related: a few MiB of MP3 is
    /// hours of waveform, allocated before anything could notice.  The default
    /// is generous — this is a backstop against a decode bomb, not a product
    /// limit.
    #[arg(long, env = "OASR_MAX_AUDIO_SECONDS", default_value_t = 4 * 3600)]
    pub max_audio_seconds: u64,
    /// Most audio the server holds at once, in MiB, across every request:
    /// uploads being received plus decoded waveforms waiting for the engine.
    /// 0 disables.
    ///
    /// The two limits above bound one request; this bounds their sum.  Without
    /// it the defaults admit 256 requests of 256 MiB uploaded and 0.9 GiB
    /// decoded each.  An upload reserves its `Content-Length` before its body
    /// is read, and a request that does not fit is answered `503` with
    /// `Retry-After` (gRPC: `RESOURCE_EXHAUSTED`) instead of being read and
    /// then refused.  A single request larger than the budget is still served,
    /// alone.
    #[arg(long, env = "OASR_MAX_BUFFERED_AUDIO_MIB", default_value_t = 4096)]
    pub max_buffered_audio_mib: u64,
    /// Most unary requests (HTTP `speech:recognize`, the OpenAI upload routes,
    /// gRPC `Recognize`) decoding and resampling their audio at once; the rest
    /// wait for a slot.  Defaults to the number of CPUs this process may use.
    ///
    /// Decoding runs on tokio's blocking pool, not on the async workers: an
    /// hour of MP3 is seconds of CPU, and inline it held a worker -- and the
    /// health checks, metrics scrapes and stream forwards queued behind it --
    /// for all of them.  The bound is on CPU and on memory, since each decode
    /// holds its waveform at both the source and the model rate until done.
    #[arg(long, env = "OASR_MAX_CONCURRENT_DECODES", value_parser = clap::value_parser!(u32).range(1..))]
    pub max_concurrent_decodes: Option<u32>,
    /// Names this server answers to on the OpenAI surface's `model` field.
    /// Repeatable.
    ///
    /// Unset (the default) accepts **any** name, which is what keeps a client
    /// pointed at `whisper-1` working after nothing but a base-URL change. Set
    /// it and an unrecognised name is a 404, as OpenAI does — worth turning on
    /// behind a router that fans out to several models.
    #[arg(long, env = "OASR_SERVED_MODEL_NAME")]
    pub served_model_name: Vec<String>,
    /// Origin allowed to call the HTTP API from a browser, repeatable; `*`
    /// allows any.
    ///
    /// Off by default: a browser cannot call this API cross-origin without it,
    /// and whether an inference endpoint should be callable from any page is an
    /// operator's decision. Needed for the `examples/web` demo, which talks to
    /// the server directly.
    #[arg(long, env = "OASR_CORS_ALLOW_ORIGIN")]
    pub cors_allow_origin: Vec<String>,
    /// Deadline for a single **unary** request (HTTP `speech:recognize` and
    /// the OpenAI upload routes, `stream=true` included; gRPC `Recognize`), in
    /// seconds, time queued for an in-flight permit included.  0 disables.
    /// Streaming RPCs are bounded by `--stream-idle-timeout-secs` instead: a
    /// blanket deadline would kill healthy long-lived streams.
    #[arg(long, env = "OASR_REQUEST_TIMEOUT_SECS", default_value_t = 300)]
    pub request_timeout_secs: u64,
    /// Abort a streaming RPC or realtime WebSocket session that has gone this
    /// long without an inbound message (before half-close / commit) or a decode
    /// event (after), in seconds.  0 disables.  Without it a client that opens
    /// a stream and vanishes without closing the connection holds an engine
    /// slot indefinitely.
    #[arg(long, env = "OASR_STREAM_IDLE_TIMEOUT_SECS", default_value_t = 300)]
    pub stream_idle_timeout_secs: u64,
    /// Max requests the process handles concurrently, one budget shared by
    /// both listeners; excess unary ones queue (and are eventually cut off by
    /// the timeouts above) rather than each parking a multi-MiB body.  An HTTP
    /// request holds its permit until its response has been sent, so a
    /// streamed (`stream=true`) upload holds it until its last event.  A
    /// realtime WebSocket session or a gRPC `StreamingRecognize` holds one for
    /// its whole life and is refused (503 / RESOURCE_EXHAUSTED) when none is
    /// free.  0 disables.  Defaults to 4x `--max-concurrent-requests`, i.e.
    /// deep enough that the engine's own admission cap is what clients
    /// actually see.
    #[arg(long, env = "OASR_MAX_INFLIGHT_CONNECTIONS")]
    pub max_inflight_connections: Option<usize>,
    /// How long to let in-flight requests, streams and realtime sessions
    /// finish after a shutdown signal before what is left is cut, in seconds.
    /// The engines are stopped and joined after that.
    #[arg(long, env = "OASR_SHUTDOWN_GRACE_SECS", default_value_t = 10)]
    pub shutdown_grace_secs: u64,
    /// How long one engine step may run before the engine is treated as hung,
    /// in seconds.  A hung engine is not ready, and is sent nothing.  Keep it
    /// longer than the slowest step you expect: the first use of a kernel
    /// family on a cold cache compiles it inside a step, which takes minutes.
    #[arg(long, env = "OASR_ENGINE_STALL_SECS", default_value_t = 300)]
    pub engine_stall_secs: u64,
    /// Exit, with a failure status, once no engine has been able to serve for
    /// this long, in seconds: every step it took failed, or one step has hung.
    /// Whatever supervises the server then starts a fresh process.  0 keeps a
    /// server in that state running, answering 503.  An engine whose device
    /// has stopped running kernels (a device-side assert, a lost GPU) never
    /// waits for this: the server drains and exits as soon as it is found.
    #[arg(long, env = "OASR_ENGINE_UNREADY_EXIT_SECS", default_value_t = 60)]
    pub engine_unready_exit_secs: u64,
    /// While no request is running, run one kernel on the engine's device
    /// this often, in seconds, so that a GPU lost between requests is found
    /// before the next client finds it.  0 turns the check off.
    #[arg(long, env = "OASR_HEALTH_CHECK_INTERVAL_SECS", default_value_t = 10)]
    pub health_check_interval_secs: u64,
    /// Dispatcher admission coalescing window in milliseconds.  After the
    /// first envelope arrives in a tick, wait up to this long for siblings
    /// to land before stepping.  ``0`` disables (step ASAP).  Default 3 ms
    /// — empirically grows per-step batches from 10-20 to 32-64 under
    /// `asyncio.gather` HTTP bursts without a measurable p50 hit.
    #[arg(long, env = "OASR_ADMIT_WINDOW_MS", default_value_t = 3)]
    pub admit_window_ms: u64,
    /// Close the admission window once no admission has arrived for this many
    /// microseconds, so a lone request pays this gap rather than the whole
    /// window while a burst still coalesces.  ``0`` keeps the full window
    /// (the behaviour before this flag).  Default 500 µs.
    #[arg(long, env = "OASR_ADMIT_GAP_US", default_value_t = 500)]
    pub admit_gap_us: u64,
    /// Coalescing target — stop waiting early once this many envelopes
    /// have been drained.  Default 64 (matches the typical max_batch_size).
    #[arg(long, env = "OASR_ADMIT_THRESHOLD", default_value_t = 64)]
    pub admit_threshold: usize,
    /// Diagnostics: log a rolling per-tick dispatcher sub-stage timing
    /// breakdown (intake / admit / step / extract / route) + effective batch
    /// every ~2 s at INFO.  Off by default.  Used to decompose the
    /// service↔engine gap; needs `--log-level info`.
    #[arg(long, env = "OASR_TRACE_DISPATCH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new())]
    pub trace_dispatch: bool,
    #[arg(long, env = "OASR_LOG_LEVEL", default_value = "info")]
    pub log_level: String,
    /// Log output format: ``text`` (default, human-readable) or ``json``
    /// (one JSON object per line, including span fields such as ``rid``, for
    /// ingestion by log aggregators).  Unknown values fall back to ``text``.
    #[arg(long, env = "OASR_LOG_FORMAT", default_value = "text")]
    pub log_format: String,
    /// Write each transcript into the log line that reports its request.
    /// Off by default: the log then carries a transcript's length and none of
    /// its text, so reading the logs is not reading what was said.  Turn it on
    /// to debug a deployment whose logs are as private as its audio.
    #[arg(long, env = "OASR_LOG_TRANSCRIPTS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new())]
    pub log_transcripts: bool,
}

/// The flags that take `KEY=VALUE` and may be given more than once.
const PAIR_FLAGS: &[&str] = &["decode_option", "vad_option", "quantization_option"];
/// The other flags that may be given more than once.
const LIST_FLAGS: &[&str] = &["served_model_name", "cors_allow_origin"];
/// The flags whose every value is itself a list of pairs: `;` separates them
/// in the variable.
const SET_FLAGS: &[&str] = &["replica_set"];

/// The environment variable a flag is read from: `--max-batch-size` is
/// `OASR_MAX_BATCH_SIZE`.
pub(crate) fn env_name(flag: &str) -> String {
    let flag = flag.trim_start_matches('-');
    let mut name = String::from("OASR_");
    name.extend(flag.chars().map(|c| match c {
        '-' => '_',
        c => c.to_ascii_uppercase(),
    }));
    name
}

/// Several `KEY=VALUE` pairs out of one environment variable.
///
/// A comma ends a pair only where a `KEY=` follows it, so a value may hold
/// commas of its own: `beam_size=8,suppress=1,2,blank_penalty=0.5` is three
/// pairs.  Repeating a flag has no such rule to learn, which is why this is
/// applied to the variable alone.
fn split_env_pairs(value: &str) -> Vec<String> {
    fn starts_a_pair(rest: &str) -> bool {
        let rest = rest.trim_start();
        let key = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')))
            .unwrap_or(rest.len());
        key > 0 && rest[key..].starts_with('=')
    }
    let mut pairs = Vec::new();
    let mut start = 0;
    for (i, c) in value.char_indices() {
        if c == ',' && starts_a_pair(&value[i + 1..]) {
            pairs.push(&value[start..i]);
            start = i + 1;
        }
    }
    pairs.push(&value[start..]);
    pairs
        .into_iter()
        .map(str::trim)
        .filter(|pair| !pair.is_empty())
        .map(str::to_string)
        .collect()
}

/// Several plain values out of one environment variable, comma-separated.
fn split_env_list(value: &str) -> Vec<String> {
    split_env_on(value, ',')
}

/// A variable holding several replica sets: `;` between them, since a set is
/// space-separated and its values hold commas (`gpus=0,1`).
fn split_env_sets(value: &str) -> Vec<String> {
    split_env_on(value, ';')
}

fn split_env_on(value: &str, separator: char) -> Vec<String> {
    value
        .split(separator)
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_string)
        .collect()
}

impl Cli {
    /// Parse a command line as the server does: a flag, else its `OASR_*`
    /// environment variable, else its default.
    ///
    /// `clap` reads one value from a variable.  A flag that may be repeated
    /// takes several from its variable here: comma-separated, and for the
    /// `KEY=VALUE` flags split only where the next pair begins
    /// ([`split_env_pairs`]).  On the command line each of them is repeated
    /// instead, and nothing is split.
    pub fn try_from_argv<I, T>(argv: I) -> std::result::Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString> + Clone,
    {
        let mut command = Self::command();
        let matches = command.try_get_matches_from_mut(argv)?;
        let mut cli = Self::from_arg_matches(&matches).map_err(|e| e.format(&mut command))?;
        let from_env = |flag: &str| matches.value_source(flag) == Some(ValueSource::EnvVariable);
        for (flag, values, split) in [
            (
                PAIR_FLAGS[0],
                &mut cli.decode_option,
                split_env_pairs as fn(&str) -> Vec<String>,
            ),
            (PAIR_FLAGS[1], &mut cli.vad_option, split_env_pairs),
            (PAIR_FLAGS[2], &mut cli.quantization_option, split_env_pairs),
            (LIST_FLAGS[0], &mut cli.served_model_name, split_env_list),
            (LIST_FLAGS[1], &mut cli.cors_allow_origin, split_env_list),
            (SET_FLAGS[0], &mut cli.replica_set, split_env_sets),
        ] {
            if from_env(flag) {
                *values = values.iter().flat_map(|v| split(v)).collect();
            }
        }
        cli.command_line_flags = command
            .get_arguments()
            .map(|arg| arg.get_id().as_str())
            .filter(|id| matches.value_source(id) == Some(ValueSource::CommandLine))
            .map(str::to_string)
            .collect();
        Ok(cli)
    }

    /// Whether this process is the launcher: it starts replicas and routes to
    /// them instead of building an engine.
    pub fn launches_replicas(&self) -> bool {
        self.gpus.is_some() || self.processes_per_gpu > 1 || !self.replica_set.is_empty()
    }

    /// Largest accepted audio payload in bytes (shared by both front-ends).
    pub fn max_audio_bytes(&self) -> usize {
        self.max_audio_mib.saturating_mul(1024 * 1024)
    }

    /// Ceiling on the decoded waveform in samples at `model_sample_rate`, or
    /// `None` when disabled.
    ///
    /// The model's rate is the one every consumer counts in: a unary decode
    /// applies the cap after converting to it (`DecodeOptions::max_samples`),
    /// and the streaming surfaces buffer audio already converted.
    pub fn max_audio_samples(&self, model_sample_rate: u32) -> Option<usize> {
        (self.max_audio_seconds > 0)
            .then(|| (self.max_audio_seconds as usize).saturating_mul(model_sample_rate as usize))
    }

    /// The shared decode pool both front-ends run unary audio decodes in,
    /// counting what it decodes against `--max-buffered-audio-mib`.
    pub fn decode_pool(&self) -> DecodePool {
        let pool = match self.max_concurrent_decodes {
            Some(n) => DecodePool::new(n as usize),
            None => DecodePool::per_cpu(),
        };
        pool.with_budget(self.audio_budget())
    }

    /// The bound on audio the front-ends hold at once.
    pub fn audio_budget(&self) -> oasr_asr::AudioBudget {
        match self.max_buffered_audio_mib {
            0 => oasr_asr::AudioBudget::unlimited(),
            mib => oasr_asr::AudioBudget::new(mib.saturating_mul(1024 * 1024)),
        }
    }

    /// One worker's admission cap: `--max-concurrent-requests`, and in
    /// streaming mode no more than the worker's slots plus
    /// `--max-waiting-streams`.  `slots` is the engine's `max_batch_size`, which
    /// is `None` only when the engine did not report one.
    pub fn admission_cap(&self, streaming: bool, slots: Option<u32>) -> u32 {
        match (streaming, slots) {
            (true, Some(slots)) => self
                .max_concurrent_requests
                .min(slots.saturating_add(self.max_waiting_streams)),
            _ => self.max_concurrent_requests,
        }
    }

    /// The process's in-flight budget, defaulted from the admission cap.
    pub fn inflight_limit(&self) -> Option<usize> {
        let n = self
            .max_inflight_connections
            .unwrap_or_else(|| (self.max_concurrent_requests as usize).saturating_mul(4));
        (n > 0).then_some(n)
    }

    /// Per-request deadline for the unary surfaces, if enabled.
    pub fn request_timeout(&self) -> Option<std::time::Duration> {
        (self.request_timeout_secs > 0)
            .then(|| std::time::Duration::from_secs(self.request_timeout_secs))
    }

    /// The API key, if one is set and not empty.
    pub fn api_key(&self) -> Option<oasr_wire::auth::ApiKey> {
        self.api_key
            .as_deref()
            .and_then(oasr_wire::auth::ApiKey::new)
    }

    /// Whether either listener answers addresses other than this machine's.
    pub fn binds_beyond_loopback(&self) -> bool {
        !(self.http_bind.ip().is_loopback() && self.grpc_bind.ip().is_loopback())
    }

    /// How long a server with no engine able to serve keeps running, if bounded.
    pub fn engine_unready_exit(&self) -> Option<std::time::Duration> {
        (self.engine_unready_exit_secs > 0)
            .then(|| std::time::Duration::from_secs(self.engine_unready_exit_secs))
    }

    /// Idle bound for the streaming RPCs, if enabled.
    pub fn stream_idle_timeout(&self) -> Option<std::time::Duration> {
        (self.stream_idle_timeout_secs > 0)
            .then(|| std::time::Duration::from_secs(self.stream_idle_timeout_secs))
    }

    /// Workers to build, validated against the rest of the configuration.
    ///
    /// Replication is refused with sequence packing on.  Packing is
    /// offline-only, and offline is the mode replication has least to offer:
    /// the forward is already ~88% GPU-busy, so the second worker competes for
    /// a GPU that is not idle.  Packing also re-partitions the batch by
    /// `max_packed_frames` rather than by count, which makes the per-worker
    /// `max_batch_size` — the thing being replicated — no longer the unit of
    /// work.  Refusing beats silently doing one of the two badly.
    pub fn engine_worker_count(&self) -> Result<usize> {
        let n = self.engine_workers as usize;
        if n == 0 {
            return Err(anyhow!("--engine-workers must be >= 1, got 0"));
        }
        Ok(n)
    }

    /// Reject replication combined with sequence packing.
    ///
    /// Reads the **merged** engine config rather than the flag: packing can
    /// arrive through `--engine-config` JSON, and a gate that only sees the flag
    /// would wave that through.
    fn check_workers_vs_packing(&self, obj: &Map<String, Value>, workers: usize) -> Result<()> {
        let packing = obj
            .get("enable_sequence_packing")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if workers > 1 && packing {
            return Err(anyhow!(
                "--engine-workers {workers} cannot be combined with \
                 enable_sequence_packing: packing is offline-only, and an offline \
                 forward is already ~88% GPU-busy, so extra workers contend for a \
                 GPU that is not idle rather than filling it. Packing also \
                 re-partitions the batch by max_packed_frames instead of by count, \
                 so per-worker max_batch_size stops being the unit of work. Run one \
                 worker with packing, or several without it."
            ));
        }
        Ok(())
    }

    /// Build the full EngineConfig JSON object handed to `PyEngine::new`.
    pub fn build_engine_config_json(&self) -> Result<String> {
        let workers = self.engine_worker_count()?;
        let mut obj: Map<String, Value> = if let Some(p) = &self.engine_config {
            let bytes = std::fs::read(p).with_context(|| format!("read engine_config {p:?}"))?;
            let parsed: Value = serde_json::from_slice(&bytes)?;
            match parsed {
                Value::Object(m) => m,
                _ => return Err(anyhow!("engine_config JSON must be an object")),
            }
        } else {
            Map::new()
        };

        if !obj.contains_key("ckpt_dir") {
            let ck = self.ckpt_dir.as_ref().ok_or_else(|| {
                anyhow!(
                    "no checkpoint: give --ckpt-dir, set OASR_CKPT_DIR, or put ckpt_dir \
                         in the --engine-config file"
                )
            })?;
            obj.insert(
                "ckpt_dir".into(),
                Value::String(ck.to_string_lossy().into_owned()),
            );
        }
        if !obj.contains_key("dtype") {
            obj.insert("dtype".into(), Value::String(self.dtype.clone()));
        }
        if !obj.contains_key("service_mode") {
            obj.insert(
                "service_mode".into(),
                Value::String(self.service_mode.clone()),
            );
        }
        if let Some(v) = self.max_batch_size {
            obj.entry("max_batch_size")
                .or_insert(Value::Number(v.into()));
        }
        if let Some(v) = self.chunk_size {
            obj.entry("chunk_size").or_insert(Value::Number(v.into()));
        }
        if let Some(v) = self.max_num_blocks {
            // `0` is the CLI spelling of "derive from VRAM": clap cannot pass a
            // three-state Option<Option<u32>>, and the engine's sentinel for
            // derive is `null`.
            obj.entry("max_num_blocks").or_insert(if v == 0 {
                Value::Null
            } else {
                Value::Number(v.into())
            });
        }
        if let Some(v) = self.gpu_memory_utilization {
            if let Some(num) = serde_json::Number::from_f64(v) {
                obj.entry("gpu_memory_utilization")
                    .or_insert(Value::Number(num));
            }
        }
        if let Some(s) = &self.decoder_type {
            obj.entry("decoder_type")
                .or_insert(Value::String(s.clone()));
        }
        if let Some(s) = &self.fst_path {
            obj.entry("fst_path").or_insert(Value::String(s.clone()));
        }
        if let Some(s) = &self.decode_method {
            obj.entry("decode_method")
                .or_insert(Value::String(s.clone()));
        }
        if let Some(s) = &self.llm_prompt {
            obj.entry("llm_prompt").or_insert(Value::String(s.clone()));
        }
        if let Some(v) = self.max_new_tokens {
            obj.entry("max_new_tokens")
                .or_insert(Value::Number(v.into()));
        }
        if self.recycle_streaming_history {
            obj.entry("recycle_streaming_history")
                .or_insert(Value::Bool(true));
        }
        if let Some(on) = self.long_form {
            obj.entry("long_form").or_insert(Value::Bool(on));
        }
        if let Some(v) = self.long_form_overlap_seconds {
            if let Some(num) = serde_json::Number::from_f64(v) {
                obj.entry("long_form_overlap_seconds")
                    .or_insert(Value::Number(num));
            }
        }
        if let Some(v) = self.decode_kv_budget_gib {
            if let Some(num) = serde_json::Number::from_f64(v) {
                obj.entry("decode_kv_budget_gib")
                    .or_insert(Value::Number(num));
            }
        }
        if !self.decode_option.is_empty() {
            // Pass the raw `k=v` strings through; the engine types each value
            // from the active family's declared default and rejects unknown
            // keys.  Doing the typing here would mean this crate tracking every
            // family's option table, which would duplicate the engine registry.
            let mut opts = serde_json::Map::new();
            for pair in &self.decode_option {
                let (k, v) = pair.split_once('=').ok_or_else(|| {
                    anyhow::anyhow!("--decode-option expects KEY=VALUE, got {pair:?}")
                })?;
                opts.insert(k.trim().to_string(), Value::String(v.to_string()));
            }
            obj.entry("decode_options").or_insert(Value::Object(opts));
        }
        // One `vad` object rather than a flat field per knob, mirroring the
        // engine's own single `EngineConfig.vad`.  Values go over as strings and
        // the engine types them from the declared field — the same reason
        // `--decode-option` does, so this crate needs no copy of the table.
        let mut vad = serde_json::Map::new();
        for (key, value) in [
            ("mode", self.vad_mode.as_ref()),
            ("backend", self.vad_backend.as_ref()),
            ("model_dir", self.vad_model_dir.as_ref()),
            ("device", self.vad_device.as_ref()),
        ] {
            if let Some(v) = value {
                vad.insert(key.to_string(), Value::String(v.clone()));
            }
        }
        for pair in &self.vad_option {
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("--vad-option expects KEY=VALUE, got {pair:?}"))?;
            vad.insert(k.trim().to_string(), Value::String(v.to_string()));
        }
        if !vad.is_empty() {
            // A `--vad-option` without a `--vad-mode` would configure a detector
            // that never runs, and silently: say so instead.
            if !vad.contains_key("mode") {
                anyhow::bail!(
                    "voice-activity settings were given but --vad-mode is unset, so                      nothing would run; pass --vad-mode observe|endpoint|segment"
                );
            }
            obj.entry("vad").or_insert(Value::Object(vad));
        }
        // One `quantization` object, mirroring the engine's single
        // `EngineConfig.quantization` (`QuantizationConfig.coerce`).  `scheme`
        // is sent only when asked for: without it the engine follows the
        // checkpoint, so one written by `oasr quantize` is served quantized with
        // no flag at all.  Option values cross as strings, typed by the engine,
        // for the same reason `--vad-option` / `--decode-option` do.
        let mut quantization = serde_json::Map::new();
        if let Some(scheme) = &self.quantization {
            quantization.insert("scheme".to_string(), Value::String(scheme.clone()));
        }
        for pair in &self.quantization_option {
            let (k, v) = pair.split_once('=').ok_or_else(|| {
                anyhow::anyhow!("--quantization-option expects KEY=VALUE, got {pair:?}")
            })?;
            quantization.insert(k.trim().to_string(), Value::String(v.to_string()));
        }
        if !quantization.is_empty() {
            obj.entry("quantization")
                .or_insert(Value::Object(quantization));
        }
        if let Some(v) = self.decode_steps_per_tick {
            obj.entry("decode_steps_per_tick")
                .or_insert(Value::Number(v.into()));
        }
        if let Some(v) = self.max_decode_slots {
            obj.entry("max_decode_slots")
                .or_insert(Value::Number(v.into()));
        }
        if let Some(v) = self.max_tick_ms {
            if let Some(num) = serde_json::Number::from_f64(v) {
                obj.entry("max_tick_ms").or_insert(Value::Number(num));
            }
        }
        if let Some(v) = self.decode_admit_window_ms {
            if let Some(num) = serde_json::Number::from_f64(v) {
                obj.entry("decode_admit_window_ms")
                    .or_insert(Value::Number(num));
            }
        }
        if self.overlap_admit {
            obj.entry("overlap_admit").or_insert(Value::Bool(true));
        }
        if let Some(sizes) = &self.preferred_batch_sizes {
            let arr: Vec<Value> = sizes.iter().map(|&v| Value::Number(v.into())).collect();
            obj.entry("preferred_batch_size")
                .or_insert(Value::Array(arr));
        }
        if let Some(s) = &self.schedule_policy {
            obj.entry("schedule_policy")
                .or_insert(Value::String(s.clone()));
        }
        if let Some(r) = self.max_offline_pad_ratio {
            if let Some(n) = serde_json::Number::from_f64(r) {
                obj.entry("max_offline_pad_ratio")
                    .or_insert(Value::Number(n));
            }
        }
        if let Some(v) = self.max_batch_frames {
            obj.entry("max_batch_frames")
                .or_insert(Value::Number(v.into()));
        }
        if let Some(r) = self.length_bucket_ratio {
            if let Some(n) = serde_json::Number::from_f64(r) {
                obj.entry("length_bucket_ratio").or_insert(Value::Number(n));
            }
        }
        if let Some(r) = self.max_wait_time {
            if let Some(n) = serde_json::Number::from_f64(r) {
                obj.entry("max_wait_time").or_insert(Value::Number(n));
            }
        }
        if let Some(b) = self.streaming_cohort_admit {
            obj.entry("streaming_cohort_admit")
                .or_insert(Value::Bool(b));
        }
        if let Some(b) = self.use_ctc_cuda_graphs {
            obj.entry("use_ctc_cuda_graphs").or_insert(Value::Bool(b));
        }
        if let Some(b) = self.use_feature_cuda_graphs {
            obj.entry("use_feature_cuda_graphs")
                .or_insert(Value::Bool(b));
        }
        // Offline serving captures its graphs before it reports ready, so no
        // request waits on a capture; an in-process engine keeps capturing
        // lazily, where a one-file transcription would pay for the whole plan.
        // A config that asks for the lazy mode's pre-warm keeps the lazy mode.
        // Under "auto" the mode is not known until the engine has loaded the
        // checkpoint, so ask for the start-up capture there too: an engine that
        // resolves to streaming builds no offline executor and never reads it.
        let offline = matches!(
            obj.get("service_mode").and_then(Value::as_str),
            Some("offline" | "auto")
        );
        let lazy_prewarm = obj
            .get("offline_graph_prewarm_batches")
            .is_some_and(|v| !v.is_null());
        let capture = match &self.offline_graph_capture {
            Some(mode) => Some(mode.clone()),
            None if offline && !lazy_prewarm => Some("startup".to_string()),
            None => None,
        };
        if let Some(mode) = capture {
            obj.entry("offline_graph_capture")
                .or_insert(Value::String(mode));
        }
        if let Some(sizes) = &self.offline_graph_batch_sizes {
            let arr: Vec<Value> = sizes.iter().map(|&v| Value::Number(v.into())).collect();
            obj.entry("offline_graph_batch_buckets")
                .or_insert(Value::Array(arr));
        }
        if let Some(frames) = &self.offline_graph_frame_buckets {
            let arr: Vec<Value> = frames.iter().map(|&v| Value::Number(v.into())).collect();
            obj.entry("offline_graph_frame_buckets")
                .or_insert(Value::Array(arr));
        }
        if let Some(v) = self.offline_graph_max_frames {
            obj.entry("offline_graph_max_frames")
                .or_insert(Value::Number(v.into()));
        }
        if let Some(v) = self.partial_decode_interval {
            obj.entry("partial_decode_interval")
                .or_insert(Value::Number(v.into()));
        }
        if let Some(b) = self.overlap_partial_readback {
            obj.entry("overlap_partial_readback")
                .or_insert(Value::Bool(b));
        }
        if let Some(b) = self.streaming_feature_lookahead {
            obj.entry("streaming_feature_lookahead")
                .or_insert(Value::Bool(b));
        }
        if let Some(b) = self.offline_collate_prefetch {
            obj.entry("offline_collate_prefetch")
                .or_insert(Value::Bool(b));
        }
        if let Some(v) = self.max_pinned_audio_seconds {
            if let Some(n) = Number::from_f64(v) {
                obj.entry("max_pinned_audio_seconds")
                    .or_insert(Value::Number(n));
            }
        }
        if let Some(v) = self.max_pinned_audio_total_seconds {
            if let Some(n) = Number::from_f64(v) {
                obj.entry("max_pinned_audio_total_seconds")
                    .or_insert(Value::Number(n));
            }
        }
        if let Some(b) = self.enable_sequence_packing {
            obj.entry("enable_sequence_packing")
                .or_insert(Value::Bool(b));
        }
        if let Some(v) = self.max_packed_frames {
            obj.entry("max_packed_frames")
                .or_insert(Value::Number(v.into()));
        }
        // device defaults to "cuda" — EngineConfig falls back if absent.

        self.check_workers_vs_packing(&obj, workers)?;
        Ok(serde_json::to_string(&Value::Object(obj))?)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn cli(extra: &[&str]) -> Cli {
        let mut argv = vec!["oasr-server", "--ckpt-dir", "/tmp/ckpt"];
        argv.extend_from_slice(extra);
        Cli::try_parse_from(argv).expect("parse")
    }

    /// Every flag is an environment variable too, and its name follows from
    /// the flag's, so nobody has to look one up.  A flag added without one is
    /// a setting a container cannot reach; one added under another name is a
    /// rule with an exception.  (`tests/env_flags.rs` reads values through
    /// them, in a process of its own.)
    #[test]
    fn every_flag_reads_the_environment_variable_named_after_it() {
        let command = Cli::command();
        let mut checked = 0;
        for arg in command.get_arguments() {
            let Some(long) = arg.get_long() else {
                continue;
            };
            if matches!(long, "help" | "version") {
                continue;
            }
            let env = arg.get_env().and_then(|e| e.to_str());
            if arg.is_hide_set() {
                // Set by the launcher on a replica's command line, and by
                // nothing else.
                assert_eq!(env, None, "--{long} is internal");
                continue;
            }
            assert_eq!(env, Some(env_name(long).as_str()), "--{long}");
            checked += 1;
        }
        assert!(checked > 80, "only {checked} flags were found");
        assert_eq!(env_name("--max-batch-size"), "OASR_MAX_BATCH_SIZE");
    }

    /// A flag that may be repeated needs a rule for several values in one
    /// variable; the two lists in this file are where each gets one.
    #[test]
    fn every_repeatable_flag_has_a_rule_for_its_variable() {
        let command = Cli::command();
        for arg in command.get_arguments() {
            let repeatable = matches!(arg.get_action(), clap::ArgAction::Append)
                && arg.get_value_delimiter().is_none();
            let id = arg.get_id().as_str();
            assert_eq!(
                repeatable,
                PAIR_FLAGS.contains(&id) || LIST_FLAGS.contains(&id) || SET_FLAGS.contains(&id),
                "--{id}"
            );
        }
    }

    #[test]
    fn a_variable_holds_several_pairs_and_a_value_keeps_its_commas() {
        assert_eq!(
            split_env_pairs("beam_size=8,blank_penalty=0.5"),
            ["beam_size=8", "blank_penalty=0.5"]
        );
        // A comma inside a value is not followed by `KEY=`.
        assert_eq!(
            split_env_pairs("beam_size=8, suppress=1,2,3 ,prompt=Hello, world"),
            ["beam_size=8", "suppress=1,2,3", "prompt=Hello, world"]
        );
        assert_eq!(split_env_pairs("kv_cache=fp8_e4m3"), ["kv_cache=fp8_e4m3"]);
        assert_eq!(split_env_pairs("a.b-c=1,d=2,"), ["a.b-c=1", "d=2,"]);
        assert!(split_env_pairs("").is_empty());
        // Not a pair at all: left whole, for the flag's own check to refuse.
        assert_eq!(split_env_pairs("beam_size"), ["beam_size"]);
        // A set holds spaces and commas, so sets are parted by `;`.
        assert_eq!(
            split_env_sets("gpus=0,1 service-mode=offline; gpus=2 service-mode=streaming ;"),
            [
                "gpus=0,1 service-mode=offline",
                "gpus=2 service-mode=streaming"
            ]
        );
        assert_eq!(
            split_env_list("whisper, large-v3 ,,turbo"),
            ["whisper", "large-v3", "turbo"]
        );
    }

    /// One knob feeds both surfaces.  They used to disagree by 64x — tonic's
    /// undeclared 4 MiB default against HTTP's explicit 256 MiB — so the same
    /// audio was accepted on one and rejected on the other, on the surface the
    /// docs recommend for offline throughput.
    #[test]
    fn a_streaming_worker_refuses_past_its_slots_and_a_short_queue() {
        let c = cli(&[]);
        assert_eq!(c.admission_cap(true, Some(32)), 48);
        // The request cap still binds when it is the lower one.
        assert_eq!(c.admission_cap(true, Some(1024)), 256);
        // Offline batches whatever is queued; an unreported slot count is not
        // guessed at.
        assert_eq!(c.admission_cap(false, Some(32)), 256);
        assert_eq!(c.admission_cap(true, None), 256);
        let wide = cli(&["--max-waiting-streams", "4096"]);
        assert_eq!(wide.admission_cap(true, Some(32)), 256);
    }

    #[test]
    fn the_audio_cap_is_one_number_for_both_front_ends() {
        assert_eq!(cli(&[]).max_audio_bytes(), 256 * 1024 * 1024);
        assert_eq!(
            cli(&["--max-audio-mib", "8"]).max_audio_bytes(),
            8 * 1024 * 1024
        );
    }

    /// Voice-activity flags land in one `vad` object, mirroring the engine's
    /// own single `EngineConfig.vad` field rather than a flat knob per setting.
    #[test]
    fn vad_flags_become_one_object() {
        let json = cli(&[
            "--vad-mode",
            "endpoint",
            "--vad-option",
            "min_silence_ms=1500",
            "--vad-option",
            "threshold=0.6",
        ])
        .build_engine_config_json()
        .expect("build");
        let value: Value = serde_json::from_str(&json).expect("json");
        let vad = value.get("vad").expect("vad object");
        assert_eq!(vad["mode"], "endpoint");
        // Values cross as strings; the engine types them from the declared
        // field, the same way `--decode-option` works, so this crate needs no
        // copy of the table.
        assert_eq!(vad["min_silence_ms"], "1500");
        assert_eq!(vad["threshold"], "0.6");
    }

    /// An engine with no VAD settings must serialize no `vad` key at all, so
    /// `EngineConfig.vad` stays `None` and every transcript is unchanged.
    #[test]
    fn no_vad_flags_means_no_vad_key() {
        let json = cli(&[]).build_engine_config_json().expect("build");
        let value: Value = serde_json::from_str(&json).expect("json");
        assert!(value.get("vad").is_none());
    }

    /// Tuning a detector that was never switched on would configure nothing,
    /// silently.  Saying so beats a server that starts and ignores the flags.
    #[test]
    fn vad_options_without_a_mode_are_rejected() {
        let err = cli(&["--vad-option", "threshold=0.6"])
            .build_engine_config_json()
            .expect_err("should refuse");
        assert!(err.to_string().contains("--vad-mode"), "{err}");
    }

    /// Quantization flags land in one `quantization` object, mirroring the
    /// engine's single `EngineConfig.quantization` field, and `scheme` is only
    /// there when `--quantization` was given: an option alone (an fp8 KV cache)
    /// leaves the weights to the checkpoint rather than inventing a scheme.
    #[test]
    fn quantization_flags_become_one_object() {
        let json = cli(&[
            "--quantization",
            "int8_w8a8",
            "--quantization-option",
            "ignore=ctc.*,decoder.*",
        ])
        .build_engine_config_json()
        .expect("build");
        let value: Value = serde_json::from_str(&json).expect("json");
        let quant = value.get("quantization").expect("quantization object");
        assert_eq!(quant["scheme"], "int8_w8a8");
        // Values cross as strings; the engine types them, as with `--vad-option`.
        assert_eq!(quant["ignore"], "ctc.*,decoder.*");
        assert_eq!(quant.as_object().map(Map::len), Some(2));

        let options_only: Value = serde_json::from_str(
            &cli(&["--quantization-option", "kv_cache=fp8_e4m3"])
                .build_engine_config_json()
                .expect("build"),
        )
        .expect("json");
        let quant = options_only
            .get("quantization")
            .expect("quantization object");
        assert!(quant.get("scheme").is_none(), "{quant}");
        assert_eq!(quant["kv_cache"], "fp8_e4m3");
    }

    /// The offline graph shape flags land under the engine's own field names,
    /// and none of them is sent when not given, so the engine keeps its
    /// defaults (lazy capture, its own buckets).
    #[test]
    fn offline_graph_flags_become_engine_fields() {
        let json = cli(&[
            "--offline-graph-capture",
            "startup",
            "--offline-graph-batch-sizes",
            "1,2,4,8,16,32",
            "--offline-graph-frame-buckets",
            "500,1000,2000,3500",
            "--offline-graph-max-frames",
            "3500",
        ])
        .build_engine_config_json()
        .expect("build");
        let value: Value = serde_json::from_str(&json).expect("json");
        assert_eq!(value["offline_graph_capture"], "startup");
        assert_eq!(
            value["offline_graph_batch_buckets"],
            serde_json::json!([1, 2, 4, 8, 16, 32])
        );
        assert_eq!(
            value["offline_graph_frame_buckets"],
            serde_json::json!([500, 1000, 2000, 3500])
        );
        assert_eq!(value["offline_graph_max_frames"], 3500);

        let none: Value =
            serde_json::from_str(&cli(&[]).build_engine_config_json().expect("build"))
                .expect("json");
        for key in [
            "offline_graph_batch_buckets",
            "offline_graph_frame_buckets",
            "offline_graph_max_frames",
        ] {
            assert!(none.get(key).is_none(), "{key} sent without its flag");
        }
    }

    /// Offline serving captures at start-up unless told otherwise; streaming
    /// sends no capture mode, and an `--engine-config` value wins over both.
    #[test]
    fn offline_serving_defaults_to_startup_capture() {
        let mode = |argv: &[&str]| -> Option<String> {
            let json = cli(argv).build_engine_config_json().expect("build");
            let value: Value = serde_json::from_str(&json).expect("json");
            value["offline_graph_capture"].as_str().map(str::to_string)
        };
        assert_eq!(
            mode(&["--service-mode", "offline"]).as_deref(),
            Some("startup")
        );
        assert_eq!(
            mode(&[
                "--service-mode",
                "offline",
                "--offline-graph-capture",
                "lazy"
            ])
            .as_deref(),
            Some("lazy")
        );
        assert_eq!(mode(&["--service-mode", "streaming"]), None);

        let dir = std::env::temp_dir().join(format!("oasr-cfg-capture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("engine.json");
        std::fs::write(&path, r#"{"offline_graph_capture": "lazy"}"#).expect("write");
        let from_file = mode(&[
            "--service-mode",
            "offline",
            "--engine-config",
            path.to_str().expect("utf-8 path"),
        ]);
        std::fs::write(&path, r#"{"offline_graph_prewarm_batches": [1, 2]}"#).expect("write");
        let with_prewarm = mode(&[
            "--service-mode",
            "offline",
            "--engine-config",
            path.to_str().expect("utf-8 path"),
        ]);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(from_file.as_deref(), Some("lazy"));
        assert_eq!(with_prewarm, None, "a lazy pre-warm keeps the lazy mode");
    }

    /// A capture mode the engine does not know is refused by the parser.
    #[test]
    fn an_unknown_offline_graph_capture_mode_is_refused() {
        assert!(Cli::try_parse_from(["oasr-server", "--offline-graph-capture", "eager"]).is_err());
    }

    /// No quantization flags must serialize no `quantization` key at all — not
    /// a `null` — so the engine follows the checkpoint: an fp one stays fp, and
    /// one written by `oasr quantize` is still served quantized.
    #[test]
    fn no_quantization_flags_means_no_quantization_key() {
        let json = cli(&[]).build_engine_config_json().expect("build");
        let value: Value = serde_json::from_str(&json).expect("json");
        assert!(value.get("quantization").is_none());
    }

    /// A `quantization` object in `--engine-config` wins over the flags, whole,
    /// the same `entry().or_insert()` precedence every other flag has.
    #[test]
    fn the_engine_config_file_wins_over_quantization_flags() {
        let dir = std::env::temp_dir().join(format!("oasr-cfg-quant-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("engine.json");
        std::fs::write(
            &path,
            br#"{"ckpt_dir": "/tmp/ckpt", "quantization": {"scheme": "int8_w8a8", "ignore": "ctc.*"}}"#,
        )
        .unwrap();
        let json = cli(&[
            "--engine-config",
            path.to_str().unwrap(),
            "--quantization",
            "other_scheme",
            "--quantization-option",
            "ignore=decoder.*",
        ])
        .build_engine_config_json()
        .expect("build");
        std::fs::remove_dir_all(&dir).ok();
        let value: Value = serde_json::from_str(&json).expect("json");
        assert_eq!(
            value["quantization"],
            serde_json::json!({"scheme": "int8_w8a8", "ignore": "ctc.*"})
        );
    }

    /// A malformed `--quantization-option` is refused exactly as a malformed
    /// `--vad-option` is, naming the flag, rather than dropped.
    #[test]
    fn malformed_quantization_options_are_rejected_like_vad_ones() {
        let err = cli(&[
            "--quantization",
            "int8_w8a8",
            "--quantization-option",
            "ignore",
        ])
        .build_engine_config_json()
        .expect_err("should refuse");
        assert!(
            err.to_string()
                .contains("--quantization-option expects KEY=VALUE"),
            "{err}"
        );
        let vad_err = cli(&["--vad-mode", "observe", "--vad-option", "threshold"])
            .build_engine_config_json()
            .expect_err("should refuse");
        assert!(
            vad_err
                .to_string()
                .contains("--vad-option expects KEY=VALUE"),
            "{vad_err}"
        );
    }

    /// The connection bound defaults above the engine's admission cap so the
    /// engine's own `Busy` is what clients see, not a queue in the listener.
    #[test]
    fn the_inflight_limit_defaults_above_the_admission_cap() {
        let c = cli(&["--max-concurrent-requests", "256"]);
        assert_eq!(c.inflight_limit(), Some(1024));
        assert!(c.inflight_limit().unwrap() > c.max_concurrent_requests as usize);
    }

    /// Decodes are bounded by the CPUs unless told otherwise, and never by
    /// zero, which would queue every unary request forever.
    #[test]
    fn the_decode_bound_defaults_to_the_cpu_count() {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        assert_eq!(cli(&[]).decode_pool().max_concurrent(), cpus);
        let c = cli(&["--max-concurrent-decodes", "3"]);
        assert_eq!(c.decode_pool().max_concurrent(), 3);
        let argv = [
            "oasr-server",
            "--ckpt-dir",
            "/ckpt",
            "--max-concurrent-decodes",
            "0",
        ];
        assert!(Cli::try_parse_from(argv).is_err());
    }

    /// The pinned-audio cap must be **absent** from the JSON when the flag is
    /// unset, or the CLI silently pins the engine default in place and a later
    /// change to it never reaches a served process (the `--dtype` /
    /// `--service-mode` drift channel, which this flag deliberately avoids by
    /// being `Option`).  `0` is a real operator choice — "stop page-locking" —
    /// so it has to survive as `0`, not be read as "unset".
    #[test]
    fn the_pinned_audio_cap_is_only_forwarded_when_asked_for() {
        let unset: Value =
            serde_json::from_str(&cli(&[]).build_engine_config_json().unwrap()).unwrap();
        assert_eq!(unset.get("max_pinned_audio_seconds"), None);
        assert_eq!(unset.get("max_pinned_audio_total_seconds"), None);

        let total: Value = serde_json::from_str(
            &cli(&["--max-pinned-audio-total-seconds", "600"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            total
                .get("max_pinned_audio_total_seconds")
                .and_then(|v| v.as_f64()),
            Some(600.0)
        );

        let off: Value = serde_json::from_str(
            &cli(&["--max-pinned-audio-seconds", "0"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            off.get("max_pinned_audio_seconds").and_then(|v| v.as_f64()),
            Some(0.0)
        );

        let set: Value = serde_json::from_str(
            &cli(&["--max-pinned-audio-seconds", "12.5"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            set.get("max_pinned_audio_seconds").and_then(|v| v.as_f64()),
            Some(12.5)
        );
    }

    #[test]
    fn limits_are_individually_disablable() {
        assert_eq!(
            cli(&["--max-inflight-connections", "0"]).inflight_limit(),
            None
        );
        assert_eq!(
            cli(&["--request-timeout-secs", "0"]).request_timeout(),
            None
        );
        assert_eq!(
            cli(&["--stream-idle-timeout-secs", "0"]).stream_idle_timeout(),
            None
        );
    }

    /// `--max-num-blocks 0` is the CLI spelling of the engine's `None` sentinel
    /// ("derive the paged KV pool from free VRAM").  A `0` forwarded literally
    /// would be rejected by `EngineConfig` as an empty pool, and an omitted flag
    /// must leave the engine default alone rather than deriving behind the
    /// operator's back.
    #[test]
    fn zero_blocks_asks_the_engine_to_derive_the_pool() {
        let derive: Value = serde_json::from_str(
            &cli(&["--max-num-blocks", "0"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(derive.get("max_num_blocks"), Some(&Value::Null));

        let explicit: Value = serde_json::from_str(
            &cli(&["--max-num-blocks", "4096"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(explicit["max_num_blocks"], 4096);

        let untouched: Value =
            serde_json::from_str(&cli(&[]).build_engine_config_json().unwrap()).unwrap();
        assert!(untouched.get("max_num_blocks").is_none());
        assert!(untouched.get("gpu_memory_utilization").is_none());
    }

    #[test]
    fn utilization_reaches_the_engine() {
        let cfg: Value = serde_json::from_str(
            &cli(&["--gpu-memory-utilization", "0.75"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cfg["gpu_memory_utilization"], 0.75);
    }

    #[test]
    fn one_worker_is_the_default_and_needs_no_gate() {
        let c = cli(&[]);
        assert_eq!(c.engine_worker_count().unwrap(), 1);
        // Packing with a single worker is the supported offline configuration.
        assert!(cli(&["--enable-sequence-packing", "true"])
            .build_engine_config_json()
            .is_ok());
    }

    #[test]
    fn zero_workers_is_refused() {
        assert!(cli(&["--engine-workers", "0"])
            .engine_worker_count()
            .is_err());
    }

    #[test]
    fn workers_are_refused_with_packing_from_the_flag() {
        let err = cli(&["--engine-workers", "2", "--enable-sequence-packing", "true"])
            .build_engine_config_json()
            .unwrap_err()
            .to_string();
        assert!(err.contains("enable_sequence_packing"), "{err}");
    }

    #[test]
    fn workers_are_refused_with_packing_from_the_config_file() {
        // The gate reads the *merged* config: packing can arrive through
        // --engine-config, and a flag-only check would wave that through.
        let dir = std::env::temp_dir().join(format!("oasr-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("engine.json");
        std::fs::write(
            &path,
            br#"{"ckpt_dir": "/tmp/ckpt", "enable_sequence_packing": true}"#,
        )
        .unwrap();
        let c = cli(&[
            "--engine-workers",
            "2",
            "--engine-config",
            path.to_str().unwrap(),
        ]);
        let err = c.build_engine_config_json().unwrap_err().to_string();
        assert!(err.contains("enable_sequence_packing"), "{err}");
        // ... and one worker with the same file is fine.
        let ok = cli(&["--engine-config", path.to_str().unwrap()]);
        assert!(ok.build_engine_config_json().is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn workers_do_not_leak_into_the_engine_config() {
        // `engine_workers` is a serving-side count, not an EngineConfig field —
        // an engine that received it would fail on an unknown key.
        let cfg: Value = serde_json::from_str(
            &cli(&["--engine-workers", "3"])
                .build_engine_config_json()
                .unwrap(),
        )
        .unwrap();
        assert!(cfg.get("engine_workers").is_none());
    }

    /// Sized for a client fleet reconnecting at once rather than std's 128,
    /// and a serving-side knob the engine never sees.
    #[test]
    fn the_listen_backlog_outsizes_a_connection_burst() {
        assert_eq!(cli(&[]).listen_backlog, 4096);
        assert_eq!(cli(&["--listen-backlog", "512"]).listen_backlog, 512);
        let cfg: Value =
            serde_json::from_str(&cli(&[]).build_engine_config_json().unwrap()).unwrap();
        assert!(cfg.get("listen_backlog").is_none());
    }

    #[test]
    fn timeouts_parse_into_durations() {
        assert_eq!(
            cli(&["--request-timeout-secs", "30"]).request_timeout(),
            Some(std::time::Duration::from_secs(30))
        );
        assert_eq!(
            cli(&["--stream-idle-timeout-secs", "45"]).stream_idle_timeout(),
            Some(std::time::Duration::from_secs(45))
        );
    }
}
