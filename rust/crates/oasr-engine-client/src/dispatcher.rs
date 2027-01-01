// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Per-engine dispatcher: one dedicated OS thread that owns the GIL and
//! drives `ASREngine.step()`.
//!
//! Async HTTP / gRPC handlers push commands across a `tokio::mpsc` channel.
//! The dispatcher thread drains the channel each iteration (up to a per-tick
//! budget), enters `Python::with_gil` **once**, replays all drained commands
//! plus `engine.step()` in the same GIL scope, and routes any resulting
//! events back via a [`crate::router::RouterActor`] keyed by `request_id`.
//!
//! When the engine is fully idle and the inbound channel is empty, the
//! thread blocks on `cmd_rx.blocking_recv()` instead of polling — this
//! removes the historical ~1 ms idle-sleep floor on latency-to-first-byte.
//!
//! The thread runs until it is stopped ([`crate::EngineClient::stop`]) or its
//! command channel closes, and however it ends — a panic included — it fails
//! every request still registered, aborts them, and calls the engine's
//! `shutdown()` before it exits, so the server can join it.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use bytes::Bytes;
use oasr_metrics as om;
use oasr_wire::{Cmd, ErrorCode, Event, ModelInfo};
use parking_lot::Mutex;
use pyo3::prelude::*;
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::engine_metrics::{replay, EngineLabels, TickHandles, DRAIN_INTERVAL};
use crate::intake::IntakeShare;
use crate::pyengine::{engine_error_event, AdmitRejection, AdmitSpec, PyEngine};
use crate::router::RouterActor;

/// Maximum time the dispatcher blocks waiting for a command on an idle tick.
/// Bounded so the heartbeat (`last_event_at_ms`) refreshes regularly enough
/// that `/readyz` doesn't go stale under pure-idle conditions.  When a sender
/// lands an envelope inside the window, `recv()` returns immediately.
const IDLE_RECV_TIMEOUT: Duration = Duration::from_millis(500);

/// How long the dispatcher waits on the command channel after a tick that did
/// no work while the engine still has requests in flight.
///
/// Without this the loop spun: the idle block below only engages when
/// `running == 0 && waiting == 0`, so a single open streaming session — which
/// spends most of its life waiting for the *client's* next 640 ms chunk — kept
/// the thread stepping an engine with nothing to do, pinning a core and
/// thrashing the GIL for the whole session.  This is a `recv` with a timeout,
/// not a sleep: an arriving `FeedChunk` wakes it in ~10 µs, so the streaming
/// path pays nothing.
const NO_WORK_BACKOFF: Duration = Duration::from_millis(2);

/// A tick faster than this, that produced nothing and received nothing, is
/// treated as a no-op and backs off.
///
/// Gating on tick *duration* is what keeps the backoff off the working paths: a
/// tick that is genuinely computing — an autoregressive decode group grinding
/// through `decode_steps_per_tick`, a paged streaming forward — costs far more
/// than this and never qualifies, even when it emits no output that tick.
const NO_WORK_TICK_MAX: Duration = Duration::from_millis(1);

/// Consecutive `engine.step()` failures after which this process stops
/// advertising readiness.  A single failure is recoverable (the offending
/// requests are errored and aborted); a run of them means the engine is wedged,
/// and staying "ready" would turn every arriving request into an INTERNAL error.
const MAX_CONSECUTIVE_STEP_FAILURES: u32 = 3;

// Metric names, kinds, help text and buckets are declared once in
// `oasr-metrics` and imported here as `om::*`.  The tick histogram is the
// load-bearing one: one engine tick holds the GIL for admit + step + extract,
// so its p99 *is* the worst-case latency a cancel, a new admission, or a
// streaming partial can experience.  Autoregressive decode makes that number
// model-dependent (a batched 7B decoder step is orders of magnitude slower than
// a CTC chunk), so it has to be observable rather than assumed.

/// One outbound command + optional binary payload.
pub struct CmdEnvelope {
    pub cmd: Cmd,
    pub payload: Option<Bytes>,
}

impl CmdEnvelope {
    pub fn new(cmd: Cmd, payload: Option<Bytes>) -> Self {
        Self { cmd, payload }
    }
}

/// Shared state — cloned (via Arc) between the dispatcher thread and the
/// async client facade.
pub(crate) struct DispatcherShared {
    pub(crate) load: AtomicU32,
    /// Admissions sent into the command channel that the dispatcher has not
    /// taken in yet.  `load` is refreshed only when a tick ends, so a burst of
    /// submits between two ticks all saw the same figure and the pool sent the
    /// whole burst to one worker; the pool compares `load + submitted`.
    pub(crate) submitted: AtomicU32,
    /// Set to make the thread exit at the top of its next iteration.  The
    /// channel closing does the same, but a server cannot drop every sender:
    /// each live handle holds one.
    pub(crate) stop: AtomicBool,
    pub(crate) last_event_at_ms: AtomicU64,
    /// Anchor for [`Self::busy_since_ms`].
    pub(crate) epoch: Instant,
    /// Why this worker can never serve again: its engine's device stopped
    /// running kernels, or its dispatcher thread ended on its own.  Set once.
    /// A dead worker takes no requests, and the server exits.
    pub(crate) dead: OnceLock<String>,
    /// The failed-step streak has reached its limit and no step has succeeded
    /// since.  A wedged worker takes no new requests; a step that succeeds
    /// (one of its streams is still running) clears it.
    pub(crate) wedged: AtomicBool,
    /// When the dispatcher entered the engine for the tick in progress, in
    /// milliseconds since `epoch` plus one; zero between ticks.  A tick is
    /// allowed to be long -- a cold kernel compile is minutes -- so readiness
    /// follows the age of the tick in progress against a stall bound, not how
    /// long ago the last one ended.
    pub(crate) busy_since_ms: AtomicU64,
    pub(crate) model_info: Mutex<Option<ModelInfo>>,
    pub(crate) router: RouterActor,
    pub(crate) label: String,
    /// `{engine, model, decode_method}` for every engine-scope series.
    pub(crate) metric_labels: EngineLabels,
    /// The pool's count of requests its front-ends hold and have not submitted
    /// yet; set once, when the pool is built.  Unset (a client on its own, as
    /// in tests) reads as none.
    pub(crate) intake: OnceLock<IntakeShare>,
}

impl DispatcherShared {
    /// One submitted admission taken in by the dispatcher (or abandoned by
    /// its sender).  Saturating: never wraps below zero.
    pub(crate) fn release_submitted(&self) {
        let _ = self
            .submitted
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }

    /// Requests upstream of this worker: see [`crate::intake`].
    pub(crate) fn upstream(&self) -> u32 {
        self.intake.get().map_or(0, IntakeShare::upstream)
    }

    /// Record why this worker is dead.  Returns whether this call was the
    /// first to say so.
    pub(crate) fn mark_dead(&self, reason: String) -> bool {
        self.dead.set(reason).is_ok()
    }

    /// The dispatcher is about to call into the engine.
    fn enter_engine(&self) {
        let now = self.epoch.elapsed().as_millis() as u64;
        self.busy_since_ms.store(now + 1, Ordering::Release);
    }

    /// The dispatcher is back from the engine.
    fn leave_engine(&self) {
        self.busy_since_ms.store(0, Ordering::Release);
    }

    /// How long the tick in progress has been inside the engine, if one is.
    pub(crate) fn busy_for(&self) -> Option<Duration> {
        match self.busy_since_ms.load(Ordering::Acquire) {
            0 => None,
            since => {
                let now = self.epoch.elapsed().as_millis() as u64;
                Some(Duration::from_millis(now.saturating_sub(since - 1)))
            }
        }
    }

    pub(crate) fn new(label: String, model: Option<&ModelInfo>) -> Self {
        let metric_labels = EngineLabels::new(&label, model);
        Self {
            load: AtomicU32::new(0),
            submitted: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            last_event_at_ms: AtomicU64::new(0),
            epoch: Instant::now(),
            dead: OnceLock::new(),
            wedged: AtomicBool::new(false),
            busy_since_ms: AtomicU64::new(0),
            model_info: Mutex::new(model.cloned()),
            router: RouterActor::new(metric_labels.clone()),
            label,
            metric_labels,
            intake: OnceLock::new(),
        }
    }
}

fn now_millis(epoch: Instant) -> u64 {
    epoch.elapsed().as_millis() as u64
}

/// Configurable per-dispatcher knobs.
#[derive(Debug, Clone)]
pub struct DispatcherConfig {
    pub max_inbound_per_tick: usize,
    pub overload_emit_interval: Duration,
    pub max_concurrent_requests: u32,
    /// Per-step admission window: after the first envelope arrives in a
    /// tick, wait up to this long for siblings to accumulate before
    /// stepping.  Trades a small p50 latency floor for much fuller batches
    /// under HTTP-driven trickle admission.  Set to ``Duration::ZERO`` to
    /// disable (revert to the previous "step ASAP" behavior).
    pub admit_window: Duration,
    /// Close the admission window early once no admission has arrived for
    /// this long.  A burst of closed-loop clients lands within a few hundred
    /// microseconds, so it still coalesces; a lone request pays this gap
    /// instead of the whole window.  ``Duration::ZERO`` keeps the full window.
    /// While clients answered in the last tick have not all come back, the gap
    /// does not apply (see `window_open`); and the window holds nothing while
    /// the engine has work in flight (see `holds_admissions`).
    ///
    /// Measured on U2++ with one request in flight, the full 3 ms window took
    /// p50 from 3.3 to 7.5 ms (tokio rounds the deadline up to whole
    /// milliseconds) and cut throughput 2.2x at 1 in flight and 1.5x at 16;
    /// turning it off instead cost Paraformer and Whisper 15 % at 4 in flight,
    /// whose fixed per-batch cost needs those arrivals in one batch.
    pub admit_gap: Duration,
    /// Coalescing target.  Stop waiting early once this many envelopes
    /// have been drained.  Should be <= ``max_inbound_per_tick`` and
    /// roughly match the engine's ``max_batch_size``.
    pub admit_threshold: usize,
    /// When true, accumulate per-tick sub-stage timings (intake, admit incl.
    /// audio→numpy, step, output extract, route) + effective batch size and
    /// log a rolling summary every ~2 s at INFO.  Off by default — pure
    /// diagnostics for the service↔engine gap decomposition.
    pub trace_dispatch: bool,
    /// How long the device may go unexercised before an idle dispatcher asks
    /// the engine to run one kernel on it (`ASREngine.health_check`).  A GPU
    /// lost between requests is then found by this check rather than by the
    /// next client.  ``Duration::ZERO`` turns the check off.
    pub health_check_interval: Duration,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            max_inbound_per_tick: 4096,
            overload_emit_interval: Duration::from_secs(1),
            max_concurrent_requests: 256,
            // 3 ms is enough to catch the bulk of an `asyncio.gather` burst
            // on a loopback HTTP server (1 RTT ≈ 30-100 µs).  Empirically
            // turns 10-22-deep service batches into 32-64-deep ones at
            // concurrency=64 without a visible p50 hit.
            admit_window: Duration::from_millis(3),
            admit_gap: Duration::from_micros(500),
            admit_threshold: 64,
            trace_dispatch: false,
            health_check_interval: Duration::from_secs(10),
        }
    }
}

/// Rolling accumulator for per-tick dispatcher sub-stage timings.  Only
/// touched on ticks that actually stepped the engine; logged + reset every
/// ~2 s when `DispatcherConfig::trace_dispatch` is set.  All `*_us` are
/// summed microseconds over the window.
#[derive(Debug)]
struct DispatchTrace {
    ticks: u64,
    n_admit: u64,
    n_out: u64,
    intake_us: u64,
    admit_us: u64,
    step_us: u64,
    extract_us: u64,
    route_us: u64,
    last_log: Instant,
}

impl DispatchTrace {
    fn new() -> Self {
        Self {
            ticks: 0,
            n_admit: 0,
            n_out: 0,
            intake_us: 0,
            admit_us: 0,
            step_us: 0,
            extract_us: 0,
            route_us: 0,
            last_log: Instant::now(),
        }
    }

    fn reset(&mut self) {
        // Start a fresh ~2 s window from *now* (Self::new() stamps last_log).
        *self = Self::new();
    }

    /// Log a rolling summary every ~2 s, then reset the window.  Reports
    /// per-tick means (the natural unit — each tick is one `engine.step()`)
    /// plus the effective batch (outputs/tick) and the share of wall time the
    /// dispatcher thread spends *outside* the GPU step (intake+admit+extract+
    /// route) — i.e. the serial overhead that starves the GPU.
    fn maybe_log(&mut self, label: &str) {
        if self.last_log.elapsed() < Duration::from_secs(2) || self.ticks == 0 {
            return;
        }
        let t = self.ticks as f64;
        let intake = self.intake_us as f64 / t / 1000.0;
        let admit = self.admit_us as f64 / t / 1000.0;
        let step = self.step_us as f64 / t / 1000.0;
        let extract = self.extract_us as f64 / t / 1000.0;
        let route = self.route_us as f64 / t / 1000.0;
        let overhead = intake + admit + extract + route;
        let total = overhead + step;
        let overhead_pct = if total > 0.0 {
            100.0 * overhead / total
        } else {
            0.0
        };
        info!(
            label = %label,
            ticks = self.ticks,
            batch = format!("{:.1}", self.n_out as f64 / t),
            admit_per_tick = format!("{:.1}", self.n_admit as f64 / t),
            "dispatch[ms/tick]: intake={intake:.2} admit={admit:.2} step={step:.2} \
             extract={extract:.2} route={route:.2} | non-step overhead={overhead:.2}ms \
             ({overhead_pct:.0}% of {total:.2}ms/tick)"
        );
        self.reset();
    }
}

/// Spawn the dispatcher thread.  Returns the shared state, the command tx
/// for the client facade to clone and use, and the thread to join.
///
/// Must be called from within a tokio runtime — the dispatcher uses the
/// captured `Handle` to bound its idle waits with `tokio::time::timeout`
/// (so the heartbeat keeps refreshing even when no traffic is arriving).
/// That is also why the thread has to be joined before the runtime is dropped.
pub(crate) fn spawn(
    engine: PyEngine,
    label: String,
    cfg: DispatcherConfig,
    cmd_channel_cap: usize,
) -> (
    Arc<DispatcherShared>,
    mpsc::Sender<CmdEnvelope>,
    thread::JoinHandle<()>,
) {
    // The model has to be known *before* the shared state is built: it
    // supplies two of the three engine-scope label values, and a handle
    // resolved without them would publish into a different series than every
    // later sample.
    let model_info = engine.model_info();
    let shared = Arc::new(DispatcherShared::new(label.clone(), Some(&model_info)));
    let (cmd_tx, cmd_rx) = mpsc::channel::<CmdEnvelope>(cmd_channel_cap);
    let rt_handle = Handle::current();

    let shared_for_thread = Arc::clone(&shared);
    let thread = thread::Builder::new()
        .name(format!("oasr-dispatcher[{label}]"))
        .spawn(move || {
            run_dispatcher(engine, shared_for_thread, cfg, cmd_rx, rt_handle);
        })
        .expect("spawn dispatcher thread");

    (shared, cmd_tx, thread)
}

fn run_dispatcher(
    engine: PyEngine,
    shared: Arc<DispatcherShared>,
    cfg: DispatcherConfig,
    mut cmd_rx: mpsc::Receiver<CmdEnvelope>,
    rt_handle: Handle,
) {
    info!(label = %shared.label, "dispatcher thread started");

    // Enter the tokio runtime context for this thread so `tokio::time::timeout`
    // (which constructs a Sleep eagerly) can find a reactor.  The guard is
    // held for the lifetime of the thread.
    let _rt_guard = rt_handle.enter();
    // Dropped last, after `wind_down` has used the GIL for the final time.
    let _tstate = ThreadStateKeeper::new();

    let ended = panic::catch_unwind(AssertUnwindSafe(|| {
        dispatch_loop(&engine, &shared, &cfg, &mut cmd_rx, &rt_handle)
    }));
    // Nothing is admitted past this point: the receiver goes with the thread,
    // so a later send fails at once instead of parking in the channel.
    drop(cmd_rx);
    let (code, reason) = match ended {
        Ok(()) => (ErrorCode::Shutdown, "the engine is shutting down"),
        Err(_) => {
            error!(label = %shared.label, "dispatcher loop panicked; failing its requests");
            shared.mark_dead("the engine dispatcher thread panicked".to_owned());
            (ErrorCode::WorkerLost, "the engine dispatcher failed")
        }
    };
    wind_down(engine, &shared, code, reason);
}

/// This thread's Python thread state, kept alive (with the GIL released) for
/// the dispatcher's life.
///
/// `Python::with_gil` on a thread Python did not create calls
/// `PyGILState_Ensure`, which creates a `PyThreadState` when the thread has
/// none, and `PyGILState_Release` deletes it again when the thread's count
/// returns to zero -- so the dispatcher built and tore one down on every tick,
/// up to a thousand times a second.  One outer `Ensure` held for the thread's
/// life keeps the count above zero, and each tick's `with_gil` then only takes
/// and drops the GIL on the state that already exists.
struct ThreadStateKeeper {
    gstate: pyo3::ffi::PyGILState_STATE,
    saved: *mut pyo3::ffi::PyThreadState,
}

impl ThreadStateKeeper {
    fn new() -> Self {
        // SAFETY: the interpreter is initialised -- the engine this thread
        // drives is a Python object -- and a freshly spawned thread holds no
        // GIL.  `PyEval_SaveThread` releases the GIL `Ensure` took, keeping the
        // thread state; `drop` restores it before the matching release.
        unsafe {
            let gstate = pyo3::ffi::PyGILState_Ensure();
            let saved = pyo3::ffi::PyEval_SaveThread();
            Self { gstate, saved }
        }
    }
}

impl Drop for ThreadStateKeeper {
    fn drop(&mut self) {
        // SAFETY: the pair `new` opened, closed in reverse on the same thread.
        unsafe {
            pyo3::ffi::PyEval_RestoreThread(self.saved);
            pyo3::ffi::PyGILState_Release(self.gstate);
        }
    }
}

/// Leave nothing behind: tell every request still registered that it is over,
/// abort it in the engine, and let the engine release what it holds.
///
/// Before this the thread simply returned (or was cut off by the process
/// exiting): a handler still waiting on a request heard nothing, and
/// `ASREngine.shutdown()` — which returns the CUDA-graph pools, the pinned
/// staging buffers and any parked decoder KV — was never called by the server
/// at all.  That matters wherever the interpreter outlives the server, as it
/// does under `oasr._core`.
fn wind_down(engine: PyEngine, shared: &DispatcherShared, code: ErrorCode, reason: &str) {
    let rids = shared.router.all_request_ids();
    if Python::with_gil(|py| PyEngine::dead_reason_locked(&engine.bind_engine(py))).is_some() {
        // The device is gone.  Nothing the engine holds may be released on it:
        // PyTorch ends the process, inside a destructor, at the first
        // page-locked buffer freed on a dead CUDA context.  Tell the requests,
        // and leave the engine exactly as it is.
        let n_failed = rids.len();
        for rid in rids {
            shared.router.route_blocking(Event::Error {
                request_id: rid,
                code,
                message: reason.to_owned(),
            });
        }
        shared.load.store(0, Ordering::Relaxed);
        std::mem::forget(engine);
        info!(label = %shared.label, n_failed, "dispatcher stopped; dead engine left in place");
        return;
    }
    let shut = Python::with_gil(|py| {
        let bound = engine.bind_engine(py);
        for rid in &rids {
            if let Err(e) = PyEngine::abort_locked(&bound, rid) {
                debug!(label = %shared.label, rid = %rid, "abort at shutdown failed: {e}");
            }
        }
        PyEngine::shutdown_locked(&bound)
    });
    // Routed with the GIL released, and before the engine object goes: a
    // handler waiting on one of these can answer its client now.
    let n_failed = rids.len();
    for rid in rids {
        shared.router.route_blocking(Event::Error {
            request_id: rid,
            code,
            message: reason.to_owned(),
        });
    }
    shared.load.store(0, Ordering::Relaxed);
    if let Err(e) = shut {
        warn!(label = %shared.label, "engine shutdown failed: {e}");
    }
    // Under the GIL, so the engine is released here rather than whenever
    // something next takes the GIL in this process.
    Python::with_gil(|_py| drop(engine));
    info!(label = %shared.label, n_failed, "dispatcher stopped");
}

fn dispatch_loop(
    engine: &PyEngine,
    shared: &DispatcherShared,
    cfg: &DispatcherConfig,
    cmd_rx: &mut mpsc::Receiver<CmdEnvelope>,
    rt_handle: &Handle,
) {
    let epoch = Instant::now();
    let mut last_overload_emit: Option<Instant> = None;

    // Reusable per-tick buffers — avoid re-allocating each loop iteration.
    // `envs` is left non-empty across iterations only when an idle blocking
    // recv hands us one envelope to carry forward.
    let mut envs: Vec<CmdEnvelope> = Vec::with_capacity(cfg.max_inbound_per_tick.min(1024));
    let mut tick_events: Vec<Event> = Vec::new();
    let mut admit_batch: Vec<AdmitSpec> = Vec::with_capacity(64);

    let trace_enabled = cfg.trace_dispatch;
    let mut trace = DispatchTrace::new();
    // Run of consecutive `engine.step()` failures; see the step-failure block
    // below.  Reaching MAX_CONSECUTIVE_STEP_FAILURES stops the readiness
    // heartbeat so this process is drained instead of erroring every request.
    let mut consecutive_step_failures: u32 = 0;
    // Resolved once: an engine's labels never change, and the loop below
    // records into these handles up to a thousand times a second on the thread
    // that owns the GIL.
    let h = TickHandles::new(&shared.metric_labels);
    let mut next_drain = Instant::now();
    // Requests finished whose clients have not sent another yet, and when the
    // last of them finished; see `window_open`.
    let mut awaited: usize = 0;
    let mut awaited_at = Instant::now();
    // What the front-ends hold for this engine and have not submitted, as last
    // handed to it, and whether it takes the count at all.
    let mut upstream_reports =
        Python::with_gil(|py| PyEngine::reports_upstream_waiting(&engine.bind_engine(py)));
    let mut upstream_sent: u32 = 0;
    // The idle device check, and when the device last proved itself: a step
    // that ran and failed nothing, or the check itself.
    let has_health_check =
        Python::with_gil(|py| PyEngine::has_health_check(&engine.bind_engine(py)));
    let mut device_ok_at = Instant::now();

    loop {
        if shared.stop.load(Ordering::Acquire) {
            info!(label = %shared.label, "stop requested; dispatcher exit");
            return;
        }
        // ---- Drain inbound commands (non-blocking up to per-tick budget) ----
        let intake_t0 = Instant::now();
        while envs.len() < cfg.max_inbound_per_tick {
            match cmd_rx.try_recv() {
                Ok(env) => envs.push(env),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    info!(label = %shared.label, "command channel closed; dispatcher exit");
                    return;
                }
            }
        }

        // Briefly wait for sibling admissions when below threshold and lightly
        // loaded. Never coalesce other commands because their latency takes priority.
        if awaited_at.elapsed() > REPLACEMENT_HORIZON {
            // Nobody came back: these clients are gone, not thinking.
            awaited = 0;
        }
        let load_now = shared.load.load(Ordering::Relaxed);
        if should_coalesce(&envs, cfg, load_now) && holds_admissions(cfg, load_now) {
            if cfg.admit_gap.is_zero() {
                let deadline = Instant::now() + cfg.admit_window;
                while envs.len() < cfg.admit_threshold {
                    let remaining = match deadline.checked_duration_since(Instant::now()) {
                        Some(r) if !r.is_zero() => r,
                        _ => break,
                    };
                    match rt_handle.block_on(tokio::time::timeout(remaining, cmd_rx.recv())) {
                        Ok(Some(env)) => {
                            // A non-admission command ends the window immediately.
                            let admit = is_admit(&env.cmd);
                            envs.push(env);
                            if !admit {
                                break;
                            }
                        }
                        Ok(None) => {
                            info!(label = %shared.label, "command channel closed; dispatcher exit");
                            return;
                        }
                        Err(_) => break, // window elapsed
                    }
                }
            } else {
                // Adaptive: keep the window open only while admissions keep
                // arriving.  Polled with a short sleep rather than a tokio
                // timer, which rounds every deadline up to whole milliseconds.
                // No GIL is held here.
                let opened = Instant::now();
                let mut last_arrival = opened;
                loop {
                    if envs.len() >= cfg.admit_threshold
                        || !window_open(
                            opened,
                            last_arrival,
                            Instant::now(),
                            envs.len(),
                            awaited,
                            cfg,
                        )
                    {
                        break;
                    }
                    match cmd_rx.try_recv() {
                        Ok(env) => {
                            let admit = is_admit(&env.cmd);
                            envs.push(env);
                            last_arrival = Instant::now();
                            if !admit {
                                break;
                            }
                        }
                        Err(mpsc::error::TryRecvError::Empty) => {
                            std::thread::sleep(ADMIT_POLL);
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            info!(label = %shared.label, "command channel closed; dispatcher exit");
                            return;
                        }
                    }
                }
            }
            // Top up with any siblings that landed during the wait but
            // weren't pulled by the recv loop above.
            while envs.len() < cfg.max_inbound_per_tick {
                match cmd_rx.try_recv() {
                    Ok(env) => envs.push(env),
                    Err(_) => break,
                }
            }
        }

        let t_intake = intake_t0.elapsed();
        let received_any = !envs.is_empty();
        // Count admit commands this tick *before* they're drained (effective
        // batch trace).  Cheap O(n) scan, skipped unless tracing.
        let n_admit = envs.iter().filter(|e| is_admit(&e.cmd)).count();
        awaited = awaited.saturating_sub(n_admit);
        let n_admit = n_admit as u64;

        // ---- ONE Python::with_gil for replay + step ----
        tick_events.clear();
        admit_batch.clear();
        let tick_t0 = Instant::now();
        shared.enter_engine();
        #[allow(clippy::type_complexity)]
        let (
            running,
            waiting,
            t_admit,
            t_step,
            t_extract,
            n_out,
            stepped,
            step_failed,
            engine_dead,
        ): (
            u32,
            u32,
            Duration,
            Duration,
            Duration,
            u64,
            bool,
            bool,
            Option<String>,
        ) = Python::with_gil(|py| {
            let bound = engine.bind_engine(py);

            // Replay drained envelopes in FIFO order, coalescing contiguous
            // admission commands into one bulk `add_requests_batch` call on
            // the Python side.  Non-admit cmds (FeedChunk, Cancel, Ping)
            // force a flush first so request_id ordering across the
            // CreateStreaming → FeedChunk boundary is preserved.
            let admit_t0 = Instant::now();
            coalesce_feed_chunks(&mut envs);
            for env in envs.drain(..) {
                match &env.cmd {
                    Cmd::CreateOffline { .. } | Cmd::CreateStreaming { .. } => {
                        enqueue_admit_locked(
                            env,
                            cfg.max_concurrent_requests,
                            shared,
                            &mut admit_batch,
                            &mut tick_events,
                        );
                    }
                    _ => {
                        flush_admit_batch_locked(
                            py,
                            &bound,
                            &mut admit_batch,
                            shared,
                            &mut tick_events,
                        );
                        handle_nonadmit_cmd_locked(py, &bound, env, shared, &mut tick_events);
                    }
                }
            }
            // Drain any remaining admits before stepping.
            flush_admit_batch_locked(py, &bound, &mut admit_batch, shared, &mut tick_events);
            let t_admit = admit_t0.elapsed();

            // Before the step reads it: the requests still uploading or
            // decoding for this engine (see `crate::intake`).  Sent only when
            // it changed.
            if upstream_reports {
                let upstream = shared.upstream();
                if upstream != upstream_sent {
                    match PyEngine::set_upstream_waiting_locked(&bound, upstream) {
                        Ok(()) => upstream_sent = upstream,
                        Err(e) => {
                            warn!(
                                label = %shared.label,
                                "engine.set_upstream_waiting failed, so it is no longer told: {e}"
                            );
                            upstream_reports = false;
                        }
                    }
                }
            }

            // Decide whether to step.  `engine.step()` is fast when there's
            // nothing running, but skipping it saves a Python call on each
            // truly-idle tick.
            let (running, waiting) = PyEngine::load_locked(&bound);
            // A dead engine is not stepped again.  It still counts the
            // requests it held -- nothing of theirs may be released on a dead
            // device -- and every one of them was answered when it died, so
            // stepping would only raise the same error a few hundred times a
            // second until the server has drained.
            let pending = (running > 0 || waiting > 0) && shared.dead.get().is_none();
            let mut t_step = Duration::ZERO;
            let mut t_extract = Duration::ZERO;
            let mut n_out = 0u64;
            let mut step_failed = false;
            if pending {
                let step_t0 = Instant::now();
                match PyEngine::step_raw(&bound) {
                    Ok(list) => {
                        t_step = step_t0.elapsed();
                        n_out = list.len() as u64;
                        let extract_t0 = Instant::now();
                        match PyEngine::extract_events(&list, &shared.metric_labels) {
                            Ok(events) => {
                                // Each request was answered by the engine, so
                                // nothing is aborted here.  But a step that
                                // failed every request it finished, for a
                                // reason that is the engine's, served nobody:
                                // it counts toward the wedged-engine streak
                                // exactly as a step that raised.  Asked only
                                // when a request did fail.
                                if events.iter().any(failed_final)
                                    && PyEngine::failed_everything_locked(&bound)
                                {
                                    step_failed = true;
                                }
                                tick_events.extend(events)
                            }
                            Err(e) => {
                                let rids = shared.router.all_request_ids();
                                error!(label = %shared.label, n_affected = rids.len(), "engine.step extract failed: {e}");
                                // Every client is told its request failed, so the
                                // engine must stop running it, as after a failed
                                // step: left alive, a stream whose client is gone
                                // never gets its last chunk and holds its decode
                                // slot and cache pages for the life of the process.
                                for rid in rids {
                                    if let Err(abort_err) = PyEngine::abort_locked(&bound, &rid) {
                                        warn!(
                                            label = %shared.label,
                                            rid = %rid,
                                            "abort after extract failure did not succeed: {abort_err}"
                                        );
                                    }
                                    tick_events.push(Event::Error {
                                        request_id: rid,
                                        code: ErrorCode::Internal,
                                        message: format!("engine.step extract error: {e}"),
                                    });
                                }
                                // To its clients this tick failed exactly as a
                                // failed step does, so it counts toward the
                                // wedged-engine streak.  An engine whose outputs
                                // can never be read otherwise stays "ready" while
                                // failing every request it is sent.
                                step_failed = true;
                            }
                        }
                        t_extract = extract_t0.elapsed();
                    }
                    Err(e) => {
                        t_step = step_t0.elapsed();
                        let rids = shared.router.all_request_ids();
                        error!(label = %shared.label, n_affected = rids.len(), "engine.step failed: {e}");
                        // Surface a synthetic Error to every in-flight request so
                        // callers don't hang, **and abort them in Python**.
                        // Without the abort the offending state survives — an
                        // incremental strategy's failing decode group stays in its
                        // pending pool and raises again on the next tick, so every
                        // newly admitted request inherits the same error forever.
                        // Aborting is also what the error we just sent implies.
                        for rid in rids {
                            if let Err(abort_err) = PyEngine::abort_locked(&bound, &rid) {
                                warn!(
                                    label = %shared.label,
                                    rid = %rid,
                                    "abort after step failure did not succeed: {abort_err}"
                                );
                            }
                            tick_events.push(Event::Error {
                                request_id: rid,
                                code: ErrorCode::Internal,
                                message: format!("engine.step error: {e}"),
                            });
                        }
                        step_failed = true;
                    }
                }
            }

            // Refresh load after step (terminal events drop in-flight count).
            let (running, waiting) = PyEngine::load_locked(&bound);
            // A failed step is either a step that failed or an engine that is
            // gone; the engine knows which (it probed its device).
            let engine_dead = if step_failed {
                PyEngine::dead_reason_locked(&bound)
            } else {
                None
            };

            (
                running,
                waiting,
                t_admit,
                t_step,
                t_extract,
                n_out,
                pending,
                step_failed,
                engine_dead,
            )
        });
        shared.leave_engine();
        if let Some(reason) = engine_dead {
            report_dead(shared, reason);
        }

        let t_tick = tick_t0.elapsed();

        // ---- Route events outside the GIL ----
        let route_t0 = Instant::now();
        // A client that just got its answer usually sends the next request:
        // the adaptive window waits for that many before it closes.
        // The last tick's finals, not a running sum: summed, admissions only
        // ever took it down to zero while finals kept adding, so under steady
        // load it drifted to the cap and every admission waited the full window.
        let finished = route_tick_events(shared, &mut tick_events);
        if finished > 0 {
            awaited = finished.min(cfg.admit_threshold);
            awaited_at = Instant::now();
        }
        let t_route = route_t0.elapsed();

        // ---- Metrics ----
        //
        // Recorded on every non-idle tick.  A tick that did nothing (no admits,
        // no step, no outputs) would otherwise flood the tick histogram with
        // near-zero samples and hide the p99 that matters.
        if t_step > Duration::ZERO || n_admit > 0 || n_out > 0 {
            h.tick.record(t_tick.as_secs_f64());
            h.admit.record(t_admit.as_secs_f64());
            h.extract.record(t_extract.as_secs_f64());
            h.route.record(t_route.as_secs_f64());
            if t_step > Duration::ZERO {
                h.step.record(t_step.as_secs_f64());
            }
            if n_out > 0 {
                h.outputs.increment(n_out);
            }
        }
        h.running.set(running as f64);
        h.waiting.set(waiting as f64);

        // ---- Drain the engine's own metrics ----
        //
        // Every DRAIN_INTERVAL, not every tick: at a kilohertz tick rate the
        // Python call would be the expensive part, and a Prometheus scrape
        // arrives three orders of magnitude less often.  Taken after the
        // events are routed, so no reply waits behind it, in a GIL scope of
        // its own; replayed with the GIL released, since pushing a few
        // hundred samples into the exporter is pure Rust.
        if tick_t0 >= next_drain {
            next_drain = tick_t0 + DRAIN_INTERVAL;
            let snapshot =
                Python::with_gil(|py| PyEngine::metrics_snapshot_locked(&engine.bind_engine(py)));
            if let Some(snapshot) = snapshot {
                replay(&snapshot, &shared.metric_labels);
            }
        }

        // ---- Dispatch trace accounting (diagnostics; gated by flag) ----
        if trace_enabled && (t_step > Duration::ZERO || n_out > 0) {
            trace.ticks += 1;
            trace.n_admit += n_admit;
            trace.n_out += n_out;
            trace.intake_us += t_intake.as_micros() as u64;
            trace.admit_us += t_admit.as_micros() as u64;
            trace.step_us += t_step.as_micros() as u64;
            trace.extract_us += t_extract.as_micros() as u64;
            trace.route_us += t_route.as_micros() as u64;
            trace.maybe_log(&shared.label);
        }

        // ---- Step-failure tracking ----
        //
        // A single failure is errored + aborted above and the engine usually
        // recovers.  A *run* of failures means the engine is wedged (a corrupt
        // CUDA context, an OOM we cannot unwind), and continuing to accept
        // traffic just converts every arriving request into an INTERNAL error.
        // Stop refreshing the heartbeat so `/readyz` and the gRPC health check
        // go NotServing and the load balancer drains this process.
        //
        // Only a step that *ran* and succeeded ends a run.  A failed step
        // aborts every request it held, so the tick after it is idle; counting
        // that as a success reset the streak after every failure, and an
        // engine that failed every step it took stayed "ready" forever.
        if step_failed {
            consecutive_step_failures += 1;
            h.step_failures.increment(1);
            if consecutive_step_failures == MAX_CONSECUTIVE_STEP_FAILURES {
                error!(
                    label = %shared.label,
                    failures = consecutive_step_failures,
                    "engine.step failed {consecutive_step_failures} times in a row; \
                     marking this process not-ready (restart required)"
                );
            }
        } else if stepped {
            if consecutive_step_failures >= MAX_CONSECUTIVE_STEP_FAILURES {
                info!(label = %shared.label, "engine.step recovered; marking ready again");
            }
            consecutive_step_failures = 0;
            device_ok_at = Instant::now();
        }
        let wedged = consecutive_step_failures >= MAX_CONSECUTIVE_STEP_FAILURES;
        shared.wedged.store(wedged, Ordering::Release);
        let healthy = !wedged && shared.dead.get().is_none();

        // ---- Refresh load + heartbeat ----
        shared.load.store(running + waiting, Ordering::Relaxed);
        if healthy {
            shared
                .last_event_at_ms
                .store(now_millis(epoch), Ordering::Relaxed);
        }

        // ---- Optional overload signal ----
        if running + waiting >= cfg.max_concurrent_requests {
            let due = match last_overload_emit {
                Some(t) => t.elapsed() >= cfg.overload_emit_interval,
                None => true,
            };
            if due {
                last_overload_emit = Some(Instant::now());
                warn!(
                    label = %shared.label,
                    running,
                    waiting,
                    cap = cfg.max_concurrent_requests,
                    "engine overloaded"
                );
            }
        }

        // Block on the channel when idle or when an in-flight tick did no work.
        // Timeouts refresh the heartbeat and bound backoff; `NO_WORK_TICK_MAX`
        // prevents compute-heavy ticks with no output from qualifying.
        let idle = !received_any && ((running == 0 && waiting == 0) || shared.dead.get().is_some());
        let spinning = did_nothing(received_any, n_out, t_tick);
        // ---- Idle device check ----
        //
        // A step is what shows that the device still runs kernels, and an idle
        // engine takes none: a GPU lost overnight is otherwise found by the
        // first client of the morning, on a server that reported ready all
        // night.  One kernel, on the thread and under the lock a step uses.
        if idle
            && has_health_check
            && !cfg.health_check_interval.is_zero()
            && shared.dead.get().is_none()
            && device_ok_at.elapsed() >= cfg.health_check_interval
        {
            shared.enter_engine();
            let failure =
                Python::with_gil(|py| PyEngine::health_check_locked(&engine.bind_engine(py)));
            shared.leave_engine();
            device_ok_at = Instant::now();
            if let Some(reason) = failure {
                report_dead(shared, reason);
            }
        }
        if idle || spinning {
            let wait = if idle {
                IDLE_RECV_TIMEOUT
            } else {
                NO_WORK_BACKOFF
            };
            match rt_handle.block_on(tokio::time::timeout(wait, cmd_rx.recv())) {
                Ok(Some(env)) => envs.push(env),
                Ok(None) => {
                    info!(label = %shared.label, "command channel closed; dispatcher exit");
                    return;
                }
                Err(_) => {
                    // Timeout — loop back, refresh heartbeat next tick.
                }
            }
            // Loop back — the next iteration's try_recv drain will top up
            // `envs` with any siblings already in the channel.
        }
    }
}

/// Whether `event` ends a request with an engine error.
fn failed_final(event: &Event) -> bool {
    matches!(event, Event::Final { finish_reason: Some(reason), .. } if reason == "error")
}

/// The engine has said it can never serve again.  Logged once; from here the
/// pool sends this worker nothing and the server's watcher takes the process
/// down, so a supervisor can start one with a device that works.
fn report_dead(shared: &DispatcherShared, reason: String) {
    if shared.mark_dead(reason.clone()) {
        error!(
            label = %shared.label,
            "engine is dead and takes no more requests; the server will exit: {reason}"
        );
    }
}

/// Hand this tick's events to their requests.
///
/// The load is left alone.  It used to drop by one per terminal event, but
/// not every terminal is for an admitted request: a `BUSY` refusal, an empty
/// payload, a rejected option and the step-failure fan-out (which reaches
/// requests still queued in the channel) were never counted in, so from a
/// low count the decrement wrapped to `u32::MAX`, and
/// [`crate::EnginePool::pick_least_loaded`] saw the most loaded worker in the
/// pool.  The engine's own `running + waiting`, stored at the end of every
/// tick, is the count.
/// Route this tick's events; returns how many of them ended a request.
fn route_tick_events(shared: &DispatcherShared, events: &mut Vec<Event>) -> usize {
    let mut finished = 0;
    for evt in events.drain(..) {
        finished += usize::from(evt.is_terminal());
        shared.router.route_blocking(evt);
    }
    finished
}

/// Is this an admission command (as opposed to chunk / cancel / ping)?
fn is_admit(cmd: &Cmd) -> bool {
    matches!(cmd, Cmd::CreateOffline { .. } | Cmd::CreateStreaming { .. })
}

/// How often the adaptive admission window polls the command channel.
const ADMIT_POLL: Duration = Duration::from_micros(50);

/// How long a finished request's client is expected back, at most.  A closed
/// loop answers in about a millisecond (response, parse, next request); past
/// this the clients are gone and a new arrival is treated as a lone one.
const REPLACEMENT_HORIZON: Duration = Duration::from_millis(20);

/// Whether the adaptive admission window is still open at `now`.
///
/// Never past `admit_window`.  Within it, `awaited` decides: requests finished
/// since the last admission whose clients have not come back yet (`awaited -
/// arrived`).  While some are outstanding the window stays open, since a
/// client that just got its answer usually sends the next request -- that is
/// what batches four closed-loop Paraformer clients, whose arrivals spread
/// over more than the gap.  Once they are all in it closes at once, so a lone
/// client's next request is not held at all.  With none awaited (the first
/// request after idle, open-loop traffic) it stays open only while admissions
/// keep arriving within `admit_gap`.
fn window_open(
    opened: Instant,
    last_arrival: Instant,
    now: Instant,
    arrived: usize,
    awaited: usize,
    cfg: &DispatcherConfig,
) -> bool {
    if now.saturating_duration_since(opened) >= cfg.admit_window {
        return false;
    }
    if awaited > 0 {
        return arrived < awaited;
    }
    now.saturating_duration_since(last_arrival) < cfg.admit_gap
}

/// Whether the adaptive window may hold admissions at all: only while the
/// engine has nothing in flight.  With work in flight the engine steps again
/// at once and a new arrival joins that step anyway, so holding it only adds
/// its wait -- measured on U2++ at 16 in flight, 806 req/s with the window
/// against 1,085 without.  An idle engine is where batching pays: four
/// closed-loop Paraformer clients come back to an empty engine, and starting
/// the first alone made the other three wait out its whole batch.  The legacy
/// fixed window (`admit_gap` zero) keeps its old rule.
fn holds_admissions(cfg: &DispatcherConfig, load: u32) -> bool {
    cfg.admit_gap.is_zero() || load == 0
}

/// Should the dispatcher hold this tick's envelopes open for siblings?
///
/// The window is a *throughput* knob for admissions, so it only applies to a
/// batch that is nothing but admissions.  It used to be entered on envelope
/// count alone, which taxed the two most latency-sensitive commands there are:
/// a lone `Cancel` or `FeedChunk` waited the full `--admit-window-ms` before the
/// dispatcher even entered the GIL.
fn should_coalesce(envs: &[CmdEnvelope], cfg: &DispatcherConfig, load: u32) -> bool {
    !envs.is_empty()
        && envs.len() < cfg.admit_threshold
        && cfg.admit_window > Duration::ZERO
        // Past ~25% of the cap admission is no longer the bottleneck; step the
        // queue instead of growing it.
        && load * 4 < cfg.max_concurrent_requests
        && envs.iter().all(|e| is_admit(&e.cmd))
}

/// Did this tick accomplish nothing, so the loop should wait on the channel
/// rather than immediately step again?
///
/// The engine having requests in flight is not the same as the engine having
/// something to do: an open streaming session spends most of its life waiting
/// for the client's next chunk.  `NO_WORK_TICK_MAX` is what keeps this off the
/// working paths — a tick that is genuinely computing costs far more than a
/// millisecond even when it emits nothing that tick (an AR decode group
/// grinding through its per-tick step budget), so it never qualifies.
fn did_nothing(received_any: bool, n_out: u64, t_tick: Duration) -> bool {
    !received_any && n_out == 0 && t_tick < NO_WORK_TICK_MAX
}

/// Run cap-check + validate audio for one admit envelope.  On success, bump
/// the in-flight load atomic, push an `AdmitSpec` into `out_admits` for
/// later bulk replay, and queue an `Accepted` event.  On rejection (cap,
/// missing audio, unknown cmd) emit the matching error event and skip.
///
/// Does **not** touch Python — runs without the GIL.  Centralising the
/// pre-flight here keeps the bulk-replay path simple: every spec that
/// reaches `add_requests_batch_locked` has already passed admission.
fn enqueue_admit_locked(
    env: CmdEnvelope,
    max_concurrent: u32,
    shared: &DispatcherShared,
    out_admits: &mut Vec<AdmitSpec>,
    out_events: &mut Vec<Event>,
) {
    // Taken in: from here it counts in `load` (or is refused) instead.
    shared.release_submitted();
    let payload = env.payload;
    match env.cmd {
        Cmd::CreateOffline {
            request_id,
            sample_rate,
            priority,
            decoding,
        } => {
            let load = shared.load.load(Ordering::Relaxed);
            if load >= max_concurrent {
                warn!(
                    label = %shared.label,
                    rid = %request_id,
                    load,
                    cap = max_concurrent,
                    "admission rejected: at capacity"
                );
                metrics::counter!(om::REQUESTS_BUSY, shared.metric_labels.iter()).increment(1);
                out_events.push(Event::Error {
                    request_id: request_id.clone(),
                    code: ErrorCode::Busy,
                    message: format!("in-flight {load} >= cap {max_concurrent}"),
                });
                return;
            }
            let audio = payload.unwrap_or_default();
            if audio.is_empty() {
                debug!(label = %shared.label, rid = %request_id, "rejected: empty audio payload");
                out_events.push(Event::Error {
                    request_id: request_id.clone(),
                    code: ErrorCode::InvalidCmd,
                    message: "CreateOffline requires audio payload".into(),
                });
                return;
            }
            shared.load.fetch_add(1, Ordering::Relaxed);
            out_admits.push(AdmitSpec::Offline {
                rid: request_id.clone(),
                audio,
                sample_rate,
                priority,
                decoding,
            });
            out_events.push(Event::Accepted { request_id });
        }
        Cmd::CreateStreaming {
            request_id,
            sample_rate,
            priority,
            decoding,
        } => {
            let load = shared.load.load(Ordering::Relaxed);
            if load >= max_concurrent {
                warn!(
                    label = %shared.label,
                    rid = %request_id,
                    load,
                    cap = max_concurrent,
                    "admission rejected: at capacity"
                );
                metrics::counter!(om::REQUESTS_BUSY, shared.metric_labels.iter()).increment(1);
                out_events.push(Event::Error {
                    request_id: request_id.clone(),
                    code: ErrorCode::Busy,
                    message: format!("in-flight {load} >= cap {max_concurrent}"),
                });
                return;
            }
            shared.load.fetch_add(1, Ordering::Relaxed);
            out_admits.push(AdmitSpec::Streaming {
                rid: request_id.clone(),
                sample_rate,
                priority,
                decoding,
            });
            out_events.push(Event::Accepted { request_id });
        }
        other => {
            // Defensive — only Create* should reach here.  If we got
            // something else, treat as InvalidCmd against any rid we can
            // recover from the cmd shape; otherwise drop silently.
            if let Some(rid) = match &other {
                Cmd::FeedChunk { request_id, .. } | Cmd::Cancel { request_id } => {
                    Some(request_id.clone())
                }
                _ => None,
            } {
                out_events.push(Event::Error {
                    request_id: rid,
                    code: ErrorCode::InvalidCmd,
                    message: "internal: non-admit cmd routed through enqueue_admit_locked".into(),
                });
            }
        }
    }
}

/// Replay the accumulated `admit_batch` via a single Python call.
///
/// The Python side validates and admits **per spec**, so the common failure
/// (one client's out-of-range option) comes back as a per-spec message and only
/// that request's `Accepted` is rewritten into an `Error`.  An `Err` from the
/// call itself is batch-wide and rewrites every spec in the batch.
///
/// Empties `admit_batch` on every call.
fn flush_admit_batch_locked<'py>(
    py: Python<'py>,
    bound: &Bound<'py, PyAny>,
    admit_batch: &mut Vec<AdmitSpec>,
    shared: &DispatcherShared,
    out_events: &mut Vec<Event>,
) {
    if admit_batch.is_empty() {
        return;
    }
    match PyEngine::add_requests_batch_locked(py, bound, admit_batch) {
        Ok(per_spec) => {
            rewrite_rejected_admits(admit_batch, shared, out_events, &per_spec);
        }
        Err(e) => {
            // The call itself failed, so no spec was judged: that is the
            // engine's fault, never the requests'.
            let all = vec![
                Some(AdmitRejection {
                    message: format!("{e}"),
                    code: ErrorCode::Internal,
                });
                admit_batch.len()
            ];
            rewrite_rejected_admits(admit_batch, shared, out_events, &all);
        }
    }
}

/// Turn per-spec rejection messages into `Error` events for the matching rids.
///
/// Replace rejected specs' accepted events by request id and drain the batch.
/// Load is decremented later by the common terminal-event routing path.
fn rewrite_rejected_admits(
    admit_batch: &mut Vec<AdmitSpec>,
    shared: &DispatcherShared,
    out_events: &mut Vec<Event>,
    errors: &[Option<AdmitRejection>],
) {
    let n = admit_batch.len();
    let mut n_rejected = 0usize;
    for (i, spec) in admit_batch.drain(..).enumerate() {
        let Some(rejection) = errors.get(i).and_then(Option::as_ref) else {
            continue; // admitted; its Accepted event stands
        };
        n_rejected += 1;
        let rid = spec.request_id();
        // InvalidCmd maps to INVALID_ARGUMENT / 400 on both front-ends -- a
        // rejected option is a client error; Internal to 500 / INTERNAL -- the
        // engine failed to admit a request it had no reason to refuse.
        let ev = Event::Error {
            request_id: rid.to_owned(),
            code: rejection.code,
            message: rejection.message.clone(),
        };
        match out_events
            .iter()
            .rposition(|e| matches!(e, Event::Accepted { request_id } if request_id == rid))
        {
            Some(pos) => out_events[pos] = ev,
            // No Accepted to replace (shouldn't happen): append so the client
            // still gets a terminal event instead of hanging.
            None => out_events.push(ev),
        }
    }
    if n_rejected > 0 {
        metrics::counter!(om::REQUESTS_REJECTED, shared.metric_labels.iter())
            .increment(n_rejected as u64);
        warn!(
            label = %shared.label,
            n_rejected,
            n_batch = n,
            "engine rejected admits (per-request; batch-mates unaffected)"
        );
    }
    let admitted = n.saturating_sub(n_rejected);
    if admitted > 0 {
        metrics::counter!(om::REQUESTS_ADMITTED, shared.metric_labels.iter())
            .increment(admitted as u64);
    }
}

/// Merge each stream's audio frames that arrived within one tick into one
/// `FeedChunk`, so the GIL-holding replay makes one `feed_chunk` call per stream
/// per tick instead of one per client frame (20 ms browser frames on 256 streams
/// are ~12,800 calls a second).
///
/// A stream's frames stay in arrival order, merged into its first frame's place;
/// other streams' commands are independent of it, so moving a later frame ahead
/// of them changes nothing they can observe.  A `Cancel` or `Create*` for the
/// same id, or its `is_last` frame, closes the merge, so nothing is ever moved
/// across a command that could change what the audio belongs to.  Payloads are
/// little-endian f32 and a ragged tail is dropped per call
/// (`audio_bytes_to_numpy`), so a frame that is not whole samples is never
/// merged: concatenated, its tail would shift every later sample.
fn coalesce_feed_chunks(envs: &mut Vec<CmdEnvelope>) {
    if envs.len() < 2 {
        return;
    }
    let mut out: Vec<CmdEnvelope> = Vec::with_capacity(envs.len());
    // Per output position, the payloads merged into it after its own.
    let mut extra: Vec<Vec<Bytes>> = Vec::with_capacity(envs.len());
    let mut open: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut merged = false;
    for env in envs.drain(..) {
        let key = match &env.cmd {
            Cmd::FeedChunk {
                request_id,
                is_last,
            } => Some((request_id.clone(), *is_last)),
            Cmd::Cancel { request_id }
            | Cmd::CreateStreaming { request_id, .. }
            | Cmd::CreateOffline { request_id, .. } => {
                open.remove(request_id);
                None
            }
            Cmd::Ping { .. } => None,
        };
        if let Some((rid, last)) = key {
            let whole =
                env.payload.as_ref().map_or(0, Bytes::len) % std::mem::size_of::<f32>() == 0;
            if !whole {
                open.remove(&rid);
                out.push(env);
                extra.push(Vec::new());
                continue;
            }
            if let Some(&i) = open.get(&rid) {
                extra[i].push(env.payload.unwrap_or_default());
                if last {
                    if let Cmd::FeedChunk { is_last, .. } = &mut out[i].cmd {
                        *is_last = true;
                    }
                    open.remove(&rid);
                }
                merged = true;
                continue;
            }
            if !last {
                open.insert(rid, out.len());
            }
        }
        out.push(env);
        extra.push(Vec::new());
    }
    if merged {
        for (env, parts) in out.iter_mut().zip(extra) {
            if parts.is_empty() {
                continue;
            }
            let head = env.payload.take().unwrap_or_default();
            let len = head.len() + parts.iter().map(Bytes::len).sum::<usize>();
            let mut buf = bytes::BytesMut::with_capacity(len);
            buf.extend_from_slice(&head);
            for p in parts {
                buf.extend_from_slice(&p);
            }
            env.payload = Some(buf.freeze());
        }
    }
    *envs = out;
}

fn handle_nonadmit_cmd_locked<'py>(
    py: Python<'py>,
    bound: &Bound<'py, PyAny>,
    env: CmdEnvelope,
    shared: &DispatcherShared,
    out_events: &mut Vec<Event>,
) {
    let payload = env.payload;
    match env.cmd {
        Cmd::Ping { seq } => {
            // Ping has no per-rid channel; consumers poll `last_pong_at`
            // via the client facade.  The heartbeat update happens
            // unconditionally each tick, so the next Ping wakeup suffices.
            let _ = seq;
        }
        Cmd::FeedChunk {
            request_id,
            is_last,
        } => {
            let chunk = payload.unwrap_or_default();
            // An engine that ends a stream itself ends it while its audio is
            // still coming, so a chunk sent before the client read the final
            // arrives after the request is gone.  Nobody is left to tell, and
            // nothing went wrong.
            if !shared.router.contains(&request_id) {
                debug!(
                    label = %shared.label,
                    rid = %request_id,
                    bytes = chunk.len(),
                    "audio for a request that is over"
                );
                return;
            }
            if let Err(e) = PyEngine::feed_chunk_locked(py, bound, &request_id, &chunk, is_last) {
                warn!(label = %shared.label, rid = %request_id, "feed_chunk failed: {e}");
                out_events.push(engine_error_event(&request_id, &e));
            }
        }
        Cmd::Cancel { request_id } => {
            // Logged because the usual source is a client disconnect, which is
            // otherwise invisible: the request simply stops producing events and
            // an operator has no way to tell that from an engine that dropped it.
            debug!(label = %shared.label, rid = %request_id, "cancelling request");
            if let Err(e) = PyEngine::abort_locked(bound, &request_id) {
                warn!(label = %shared.label, rid = %request_id, "abort failed: {e}");
            }
            shared.router.remove(&request_id);
            metrics::counter!(om::REQUESTS_CANCELLED, shared.metric_labels.iter()).increment(1);
        }
        // Create* should never reach here — the dispatcher routes them to
        // enqueue_admit_locked.  If one slips through, fall back to the
        // single-shot admit so behaviour is preserved.
        Cmd::CreateOffline { .. } | Cmd::CreateStreaming { .. } => {
            error!(label = %shared.label, "internal: Create* cmd reached handle_nonadmit_cmd_locked");
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn admit(rid: &str) -> CmdEnvelope {
        CmdEnvelope::new(
            Cmd::CreateOffline {
                request_id: rid.into(),
                sample_rate: 16_000,
                priority: 0,
                decoding: None,
            },
            Some(Bytes::from_static(b"\0\0\0\0")),
        )
    }

    fn chunk(rid: &str) -> CmdEnvelope {
        CmdEnvelope::new(
            Cmd::FeedChunk {
                request_id: rid.into(),
                is_last: false,
            },
            Some(Bytes::from_static(b"\0\0\0\0")),
        )
    }

    fn cancel(rid: &str) -> CmdEnvelope {
        CmdEnvelope::new(
            Cmd::Cancel {
                request_id: rid.into(),
            },
            None,
        )
    }

    fn cfg() -> DispatcherConfig {
        DispatcherConfig::default()
    }

    fn feed(rid: &str, bytes: &[u8], last: bool) -> CmdEnvelope {
        CmdEnvelope::new(
            Cmd::FeedChunk {
                request_id: rid.into(),
                is_last: last,
            },
            Some(Bytes::copy_from_slice(bytes)),
        )
    }

    fn shape(envs: &[CmdEnvelope]) -> Vec<(String, Option<bool>, Vec<u8>)> {
        envs.iter()
            .map(|e| {
                let last = match &e.cmd {
                    Cmd::FeedChunk { is_last, .. } => Some(*is_last),
                    _ => None,
                };
                let rid = e.cmd.request_id().unwrap_or("").to_string();
                (rid, last, e.payload.as_deref().unwrap_or(&[]).to_vec())
            })
            .collect()
    }

    /// Interleaved frames of two streams become one call each, in order.
    #[test]
    fn a_streams_frames_in_one_tick_are_one_feed() {
        let mut envs = vec![
            feed("a", &[1; 4], false),
            feed("b", &[9; 4], false),
            feed("a", &[2; 8], false),
            feed("b", &[8; 4], true),
            feed("a", &[4; 4], false),
        ];
        coalesce_feed_chunks(&mut envs);
        let mut a = vec![1; 4];
        a.extend([2; 8]);
        a.extend([4; 4]);
        let mut b = vec![9; 4];
        b.extend([8; 4]);
        assert_eq!(
            shape(&envs),
            vec![("a".into(), Some(false), a), ("b".into(), Some(true), b)]
        );
    }

    /// A frame that is not whole f32 samples is passed through on its own.
    #[test]
    fn a_ragged_frame_is_never_merged() {
        let mut envs = vec![
            feed("a", &[1, 1, 1, 1], false),
            feed("a", &[2, 2, 2], false),
            feed("a", &[3, 3, 3, 3], false),
            feed("a", &[4, 4, 4, 4], false),
        ];
        coalesce_feed_chunks(&mut envs);
        assert_eq!(
            shape(&envs),
            vec![
                ("a".into(), Some(false), vec![1, 1, 1, 1]),
                ("a".into(), Some(false), vec![2, 2, 2]),
                ("a".into(), Some(false), vec![3, 3, 3, 3, 4, 4, 4, 4]),
            ]
        );
    }

    /// A cancel, or the last frame, ends the merge: nothing moves across it.
    #[test]
    fn a_cancel_or_the_last_frame_closes_the_merge() {
        let mut envs = vec![
            feed("a", &[1; 4], false),
            CmdEnvelope::new(
                Cmd::Cancel {
                    request_id: "a".into(),
                },
                None,
            ),
            feed("a", &[2; 4], false),
            feed("c", &[5; 4], true),
            feed("c", &[6; 4], false),
        ];
        coalesce_feed_chunks(&mut envs);
        assert_eq!(
            shape(&envs),
            vec![
                ("a".into(), Some(false), vec![1; 4]),
                ("a".into(), None, vec![]),
                ("a".into(), Some(false), vec![2; 4]),
                ("c".into(), Some(true), vec![5; 4]),
                ("c".into(), Some(false), vec![6; 4]),
            ]
        );
    }

    fn streaming_spec(rid: &str) -> AdmitSpec {
        AdmitSpec::Streaming {
            rid: rid.into(),
            sample_rate: 16_000,
            priority: 0,
            decoding: None,
        }
    }

    /// Each refusal keeps the code the engine gave it: a bad option is the
    /// client's (400), a fault while admitting is the engine's (500).
    #[test]
    fn a_refusal_keeps_whose_fault_it_was() {
        let shared = DispatcherShared::new("t".into(), None);
        let mut batch = vec![
            streaming_spec("bad"),
            streaming_spec("fault"),
            streaming_spec("ok"),
        ];
        let mut events: Vec<Event> = ["bad", "fault", "ok"]
            .iter()
            .map(|rid| Event::Accepted {
                request_id: (*rid).into(),
            })
            .collect();
        let errors = vec![
            Some(AdmitRejection {
                message: "ValueError: top_p".into(),
                code: ErrorCode::InvalidCmd,
            }),
            Some(AdmitRejection {
                message: "RuntimeError: CUDA error".into(),
                code: ErrorCode::Internal,
            }),
            None,
        ];
        rewrite_rejected_admits(&mut batch, &shared, &mut events, &errors);
        assert!(batch.is_empty());
        assert!(matches!(
            &events[0],
            Event::Error { request_id, code: ErrorCode::InvalidCmd, .. } if request_id == "bad"
        ));
        assert!(matches!(
            &events[1],
            Event::Error { request_id, code: ErrorCode::Internal, .. } if request_id == "fault"
        ));
        assert!(matches!(&events[2], Event::Accepted { request_id } if request_id == "ok"));
    }

    /// A refusal is terminal but was never counted in.  Taking one off a low
    /// count wrapped it to `u32::MAX`, so the least-loaded pick saw this
    /// worker as the most loaded in the pool until the end of the tick.
    #[tokio::test]
    async fn routing_a_refusal_leaves_the_load_alone() {
        let shared = DispatcherShared::new("t".into(), None);
        let mut events = vec![
            Event::Error {
                request_id: "never-admitted".into(),
                code: ErrorCode::Busy,
                message: "full".into(),
            },
            Event::Error {
                request_id: "empty-payload".into(),
                code: ErrorCode::InvalidCmd,
                message: "CreateOffline requires audio payload".into(),
            },
        ];
        route_tick_events(&shared, &mut events);
        assert!(events.is_empty());
        assert_eq!(shared.load.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_thin_batch_of_admissions_coalesces() {
        assert!(should_coalesce(&[admit("a"), admit("b")], &cfg(), 0));
    }

    /// The regression this predicate exists for: a cancel or a chunk must reach
    /// the engine on the next tick, not after `--admit-window-ms`.  Cancels are
    /// what free a decode slot, and chunks are the streaming critical path.
    #[test]
    fn a_latency_sensitive_command_skips_the_window() {
        assert!(!should_coalesce(&[cancel("a")], &cfg(), 0));
        assert!(!should_coalesce(&[chunk("a")], &cfg(), 0));
        // Even mixed in with admissions — one delayed cancel is worse than one
        // under-full admission batch.
        assert!(!should_coalesce(&[admit("a"), chunk("b")], &cfg(), 0));
        assert!(!should_coalesce(&[chunk("b"), admit("a")], &cfg(), 0));
    }

    #[test]
    fn nothing_to_coalesce_or_already_full_skips_the_window() {
        assert!(!should_coalesce(&[], &cfg(), 0));
        let full: Vec<CmdEnvelope> = (0..cfg().admit_threshold).map(|_| admit("a")).collect();
        assert!(!should_coalesce(&full, &cfg(), 0));
    }

    #[test]
    fn a_loaded_engine_skips_the_window() {
        let c = cfg();
        assert!(!should_coalesce(
            &[admit("a")],
            &c,
            c.max_concurrent_requests / 4
        ));
    }

    #[test]
    fn the_adaptive_window_holds_nothing_while_the_engine_is_busy() {
        let c = cfg();
        assert!(holds_admissions(&c, 0));
        assert!(!holds_admissions(&c, 3));
        let fixed = DispatcherConfig {
            admit_gap: Duration::ZERO,
            ..cfg()
        };
        assert!(holds_admissions(&fixed, 3));
    }

    #[test]
    fn the_adaptive_window_closes_after_a_quiet_gap() {
        let c = cfg();
        let t0 = Instant::now();
        // Still inside the gap: keep waiting.
        assert!(window_open(t0, t0, t0 + c.admit_gap / 2, 1, 0, &c));
        // A lone request: nothing came within the gap, so the window closes
        // long before the full window would have.
        assert!(!window_open(t0, t0, t0 + c.admit_gap, 1, 0, &c));
        assert!(c.admit_gap < c.admit_window);
    }

    /// Four clients just got their answers: wait for all four to come back,
    /// past the gap, and close the moment the fourth is in.
    #[test]
    fn the_window_waits_for_the_clients_it_just_answered() {
        let c = cfg();
        let t0 = Instant::now();
        let later = t0 + c.admit_gap * 3;
        assert!(later < t0 + c.admit_window);
        assert!(window_open(t0, t0, later, 2, 4, &c));
        assert!(!window_open(t0, t0, t0, 4, 4, &c));
        // A lone client's next request is not held at all.
        assert!(!window_open(t0, t0, t0, 1, 1, &c));
        // Never past the window, however many are awaited.
        assert!(!window_open(t0, t0, t0 + c.admit_window, 1, 4, &c));
    }

    #[test]
    fn arrivals_keep_the_window_open_up_to_its_cap() {
        let c = cfg();
        let t0 = Instant::now();
        // Each arrival restarts the gap...
        let late = t0 + c.admit_window - Duration::from_micros(10);
        assert!(window_open(t0, late - c.admit_gap / 2, late, 3, 0, &c));
        // ...but never past the window itself.
        let past = t0 + c.admit_window;
        assert!(!window_open(t0, past, past, 3, 0, &c));
    }

    #[test]
    fn a_zero_window_disables_coalescing() {
        let c = DispatcherConfig {
            admit_window: Duration::ZERO,
            ..cfg()
        };
        assert!(!should_coalesce(&[admit("a")], &c, 0));
    }

    /// The spin this guards against: an open streaming session leaves
    /// `running > 0` for its whole life, so the idle block never engaged and the
    /// loop stepped an engine with nothing to do until the client's next chunk.
    #[test]
    fn an_empty_fast_tick_backs_off() {
        assert!(did_nothing(false, 0, Duration::from_micros(50)));
    }

    /// ...and the three ways a tick earns the right to loop straight back.
    #[test]
    fn a_tick_that_did_something_does_not_back_off() {
        // Commands arrived — more may be queued behind them.
        assert!(!did_nothing(true, 0, Duration::from_micros(50)));
        // Outputs were produced — the engine is mid-stride.
        assert!(!did_nothing(false, 3, Duration::from_micros(50)));
        // Slow tick with no output: an AR decode group grinding through its
        // per-tick step budget.  Backing off here would directly slow
        // generation, which is why the gate is tick *duration* and not
        // "running > 0".
        assert!(!did_nothing(false, 0, Duration::from_millis(48)));
    }
}
