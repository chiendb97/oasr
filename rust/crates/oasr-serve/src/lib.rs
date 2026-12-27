// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! OASR serving core.
//!
//! Builds one in-process Python `ASREngine` (via PyO3) and serves it over
//! HTTP + gRPC.  This logic is shared by two front-ends:
//!
//!   * the `oasr-server` binary, which embeds Python (`pyo3/auto-initialize`)
//!     and calls [`run`] from `fn main`; and
//!   * the `oasr._core` extension module, which is imported into a running
//!     interpreter (`pyo3/extension-module`) and calls [`run`] under
//!     `Python::allow_threads`.
//!
//! Several GPUs: `--gpus` turns the process into a launcher, which starts one
//! replica of itself per GPU and routes to them from this process's ports
//! ([`launcher`]).

mod config;
mod launcher;

pub use config::Cli;

use std::ffi::OsString;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::future::{FusedFuture, FutureExt};
use oasr_engine_client::{
    client::EngineClientConfig, dispatcher::DispatcherConfig, EngineClient, EnginePool, PyEngine,
};
use oasr_server_grpc::pb::speech_server::SpeechServer;
use oasr_server_grpc::{ServiceMode as GrpcServiceMode, SpeechService, SPEECH_SERVICE_NAME};
use oasr_server_http::{
    build_router, RouterLimits, ServerState, ServiceMode as HttpServiceMode, SessionTracker,
};
use tokio::signal;
use tokio::sync::Semaphore;
use tonic_health::ServingStatus;
use tracing::{debug, error, info, warn};
use tracing_subscriber::EnvFilter;

/// How often the health watcher re-evaluates engine readiness.
const HEALTH_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// How often the server looks for an engine that can no longer serve.
const FAILURE_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// The process's exit status when its engine failed and a dispatcher thread
/// could not be stopped: the same status an error return gives.
const EXIT_ENGINE_FAILED: i32 = 1;

/// After the drain deadline, how long a cut realtime session gets to tell its
/// client why, and how long the listeners get to send the `SHUTDOWN` errors the
/// engine stop produces.
const CUT_GRACE: Duration = Duration::from_secs(2);

/// How long each dispatcher gets to finish its tick, fail what it still holds
/// and run the engine's `shutdown()`.  Separate from `--shutdown-grace-secs`,
/// which is spent by then: a stop that is not waited for is cut by the process
/// exiting, which is the failure this bound exists to avoid.
const ENGINE_STOP_TIMEOUT: Duration = Duration::from_secs(15);

/// How to start this program again: what the launcher runs for each replica.
///
/// The two front-ends differ.  The binary is its own executable; the extension
/// module runs inside an interpreter, whose executable is Python, and its
/// `argv[0]` is a console script that is only sometimes executable
/// (`python -m oasr._server_cli` gives a `.py` path).
#[derive(Clone, Debug)]
pub struct SelfCommand {
    pub program: OsString,
    /// Arguments placed before the server's own (`-m oasr._server_cli`).
    pub prefix_args: Vec<OsString>,
}

impl SelfCommand {
    /// This process's executable, for the standalone binary.
    pub fn current_exe() -> Result<Self> {
        let exe = std::env::current_exe().context("locate the oasr-server executable")?;
        Ok(Self {
            program: exe.into_os_string(),
            prefix_args: Vec::new(),
        })
    }

    /// `python -m oasr._server_cli`, for the extension module.
    pub fn python_module(python: impl Into<OsString>) -> Self {
        Self {
            program: python.into(),
            prefix_args: vec!["-m".into(), "oasr._server_cli".into()],
        }
    }
}

/// Run the server to completion: build the engine, start the HTTP + gRPC
/// listeners, and block until a shutdown signal arrives.  With `--gpus` (or
/// `--processes-per-gpu` above one) it is the launcher instead: it starts
/// replicas of itself with `relaunch` and routes to them.  `argv` is the
/// command line `cli` was parsed from, program name first; the replicas get
/// it back, less the launcher's own flags.
///
/// Builds its own multi-threaded tokio runtime so it can be driven from a
/// synchronous entry point (`fn main` or an extension-module function).
pub fn run(cli: Cli, argv: Vec<OsString>, relaunch: SelfCommand) -> Result<()> {
    init_tracing(&cli.log_level, &cli.log_format);
    oasr_wire::privacy::set_log_transcripts(cli.log_transcripts);
    warn_if_debug_build();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;
    if cli.launches_replicas() {
        anyhow::ensure!(
            cli.report_bound_addrs.is_none(),
            "a replica started by the launcher cannot launch replicas itself"
        );
        return runtime.block_on(launcher::run(cli, argv, relaunch));
    }
    runtime.block_on(serve(cli))
}

/// Say so when this serving core was compiled without optimisation.
///
/// Request ingest runs per sample in Rust, so an unoptimised core costs time in
/// proportion to the audio (a 10 s request was ~4x slower to serve), and
/// nothing else about the server looks different. Editable installs used to get
/// one by default -- setuptools-rust builds in-place extensions in debug mode
/// unless the extension says otherwise -- and served latency was measured on it.
/// `cfg!(debug_assertions)` follows the profile the whole build used, so this
/// covers the extension and a `cargo build` of the standalone binary alike.
fn warn_if_debug_build() {
    if cfg!(debug_assertions) {
        warn!(
            "this oasr-server is a debug build of the Rust serving core: request \
             ingest is several times slower, so its served latency is not \
             representative. Build it in release: `pip install -e .`, \
             `python setup.py build_rust --inplace --release`, or \
             `cargo build --release` for the binary"
        );
    }
}

/// Install tracing without replacing an existing host subscriber. `json`
/// emits structured lines; other values use text formatting.
fn init_tracing(log_level: &str, log_format: &str) {
    let filter = EnvFilter::try_new(log_level)
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("info"));
    match log_format.to_ascii_lowercase().as_str() {
        "json" => {
            let _ = tracing_subscriber::fmt()
                .json()
                .with_env_filter(filter)
                .try_init();
        }
        "text" => {
            let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
        }
        other => {
            let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
            warn!(log_format = %other, "unknown --log-format; falling back to text");
        }
    }
}

async fn serve(cli: Cli) -> Result<()> {
    // `oasr_metrics::install_recorder` rather than `PrometheusBuilder::new()`
    // directly: the builder defaults `buckets: None`, and a histogram with no
    // buckets is not exported as a histogram at all — it becomes a rolling
    // summary with fixed quantiles, no `_bucket` series, and quantiles that
    // cannot be aggregated across replicas.  The bucket table lives beside the
    // metric declarations so a new histogram cannot arrive without one.
    let prometheus = match oasr_metrics::install_recorder() {
        Ok(h) => Some(h),
        Err(e) => {
            error!("prometheus recorder install failed: {e}");
            None
        }
    };
    if let Some(handle) = prometheus.clone() {
        spawn_metrics_upkeep(handle);
    }

    // Validate the flag early (a typo should fail before we load a model), but
    // the *authoritative* mode comes from the engine once it is built — see below.
    if cli.service_mode != "auto" {
        let _: GrpcServiceMode = cli
            .service_mode
            .parse()
            .map_err(|e: String| anyhow::anyhow!("invalid --service-mode: {e} or 'auto'"))?;
    }

    info!(
        label = %cli.engine_label,
        service_mode = %cli.service_mode,
        max_concurrent_requests = cli.max_concurrent_requests,
        http_bind = %cli.http_bind,
        grpc_bind = %cli.grpc_bind,
        "starting oasr-server"
    );

    let api_key = cli.api_key();
    warn_if_open_to_the_network(&cli);

    // ---- Bind first ----
    //
    // Before the engine, which takes from seconds to minutes to load: a port
    // already in use used to be reported only after that wait, and until the
    // listeners existed no probe could tell a loading server from a dead one.
    let http_bind = cli.http_bind;
    let http_listener = bind_listener(http_bind, cli.listen_backlog)
        .with_context(|| format!("bind http {http_bind}"))?;
    // Bound here rather than in the gRPC task, so that a port in use fails the
    // start as the HTTP one does (it used to leave an HTTP-only server running
    // behind an error line), and so both addresses are known below.  gRPC
    // connections made while the engine loads wait in the listen backlog.
    let grpc_bind = cli.grpc_bind;
    let grpc_listener = bind_listener(grpc_bind, cli.listen_backlog)
        .with_context(|| format!("bind grpc {grpc_bind}"))?;
    let http_addr = http_listener.local_addr().context("http local address")?;
    let grpc_addr = grpc_listener.local_addr().context("grpc local address")?;
    // The probes answer while the engine loads: alive, and not ready.
    let (http_listener, loading) =
        LoadingResponder::start(http_listener).context("start the loading responder")?;
    info!("HTTP listening on http://{http_addr} (probes only until the engine has loaded)");

    // ---- Build the in-process engine ----
    let engine_cfg_json = cli
        .build_engine_config_json()
        .context("build engine config")?;
    info!(label = %cli.engine_label, "loading ASREngine");
    let load_t0 = Instant::now();
    let engine = PyEngine::new(&engine_cfg_json).context("build PyEngine")?;
    let model = engine.model_info();
    info!(
        label = %cli.engine_label,
        load_ms = load_t0.elapsed().as_millis() as u64,
        device = ?model.device,
        dtype = ?model.dtype,
        chunk_size = ?model.chunk_size,
        max_batch_size = ?model.max_batch_size,
        decoder_type = ?model.decoder_type,
        decode_method = ?model.decode_method,
        capabilities = ?model.capabilities,
        service_mode = ?model.service_mode,
        vocab_size = ?model.vocab_size,
        sample_rate = ?model.sample_rate,
        quantization = ?model.quantization,
        "ASREngine loaded"
    );

    // The rate every handler resamples client audio to.  An engine that did not
    // report one (an older/stubbed engine object) falls back to 16 kHz, which is
    // what every checkpoint in tree uses — but say so, because getting this
    // wrong is silent: the transcript comes back confident and wrong.
    let engine_sample_rate = match model.sample_rate {
        Some(sr) => sr,
        None => {
            warn!(
                label = %cli.engine_label,
                "engine did not report a sample rate; assuming 16000 Hz for client resampling"
            );
            16_000
        }
    };

    // Engine configuration and decode capabilities may override the CLI mode;
    // frontends must follow the engine's authoritative value.
    let effective_mode = match model.service_mode.as_deref() {
        Some(m) => {
            if cli.service_mode == "auto" {
                info!(label = %cli.engine_label, service_mode = %m, "--service-mode auto resolved");
            } else if m != cli.service_mode {
                warn!(
                    label = %cli.engine_label,
                    flag = %cli.service_mode,
                    engine = %m,
                    decode_method = ?model.decode_method,
                    "--service-mode disagrees with the engine (engine-config JSON or an \
                     offline-only decode family); using the engine's mode"
                );
            }
            m.to_string()
        }
        None => cli.service_mode.clone(),
    };
    let grpc_mode: GrpcServiceMode = effective_mode
        .parse()
        .map_err(|e: String| anyhow::anyhow!("engine reported an unknown service_mode: {e}"))?;
    let http_mode: HttpServiceMode = effective_mode
        .parse()
        .expect("validated by GrpcServiceMode parse above");

    let admission_cap = cli.admission_cap(
        grpc_mode == GrpcServiceMode::Streaming,
        model.max_batch_size,
    );
    if admission_cap < cli.max_concurrent_requests {
        info!(
            label = %cli.engine_label,
            slots = ?model.max_batch_size,
            max_waiting_streams = cli.max_waiting_streams,
            admission_cap,
            "streaming admission capped at the engine's slots plus --max-waiting-streams"
        );
    }
    let mut client_cfg = EngineClientConfig::new(cli.engine_label.clone());
    client_cfg.dispatcher = DispatcherConfig {
        max_concurrent_requests: admission_cap,
        admit_window: Duration::from_millis(cli.admit_window_ms),
        admit_gap: Duration::from_micros(cli.admit_gap_us),
        admit_threshold: cli.admit_threshold,
        trace_dispatch: cli.trace_dispatch,
        health_check_interval: Duration::from_secs(cli.health_check_interval_secs),
        ..DispatcherConfig::default()
    };
    // The command channel buffers whole audio payloads, so its depth has to
    // follow the admission cap rather than sit at an unrelated constant.
    client_cfg.sync_cmd_channel_cap();
    // One decode bound for both listeners: it limits CPU and resident waveforms
    // in the process, and neither surface can see the other's share of those.
    let decode_pool = cli.decode_pool();
    info!(
        label = %cli.engine_label,
        max_concurrent_requests = cli.max_concurrent_requests,
        cmd_channel_cap = client_cfg.cmd_channel_cap,
        max_audio_mib = cli.max_audio_mib,
        max_concurrent_decodes = decode_pool.max_concurrent(),
        request_timeout_secs = cli.request_timeout_secs,
        stream_idle_timeout_secs = cli.stream_idle_timeout_secs,
        max_inflight_connections = ?cli.inflight_limit(),
        shutdown_grace_secs = cli.shutdown_grace_secs,
        "serving limits"
    );
    // Worker 0 is the engine already built above (its `model_info` is what the
    // front-ends are configured from); `--engine-workers` adds the rest.  They
    // are identical by construction — same config JSON — so the router can treat
    // them as interchangeable and only the load differs.
    let mut workers: Vec<Arc<EngineClient>> =
        Vec::with_capacity(cli.engine_workers.max(1) as usize);
    workers.push(Arc::new(EngineClient::start(engine, client_cfg.clone())));
    for i in 1..cli.engine_workers.max(1) {
        let t0 = Instant::now();
        let extra = PyEngine::new(&engine_cfg_json)
            .with_context(|| format!("build PyEngine for worker {i}"))?;
        info!(
            label = %cli.engine_label,
            worker = i,
            load_ms = t0.elapsed().as_millis() as u64,
            "additional ASREngine loaded"
        );
        workers.push(Arc::new(EngineClient::start(extra, client_cfg.clone())));
    }
    if workers.len() > 1 {
        // Each worker is a full copy — weights, KV pool, graph pools — so this is
        // the line that explains the VRAM.  `--max-num-blocks` is per worker and
        // is *not* divided for you.
        info!(
            label = %cli.engine_label,
            workers = workers.len(),
            max_batch_size = ?model.max_batch_size,
            "running multiple engine workers: VRAM, weights and graph pools are              replicated per worker; --max-num-blocks applies to each"
        );
    }

    // Wait briefly for each dispatcher to take its first tick so /readyz
    // doesn't flap on startup.
    for (i, w) in workers.iter().enumerate() {
        match w.ping(Duration::from_secs(10)).await {
            Ok(_) => debug!(label = %cli.engine_label, worker = i, "dispatcher ready"),
            Err(e) => {
                warn!(label = %cli.engine_label, worker = i, "dispatcher not ready within 10s: {e}")
            }
        }
    }

    let pool = Arc::new(
        EnginePool::new(workers).with_stall_after(Duration::from_secs(cli.engine_stall_secs)),
    );

    // The id the OpenAI surface reports and echoes: the checkpoint's public
    // name, never its path on this host.  `--served-model-name` is how an
    // operator gives it the one their clients already send.
    let model_id = model
        .ckpt_dir
        .as_deref()
        .map(public_model_name)
        .unwrap_or_else(|| cli.engine_label.clone());
    let max_audio_samples = cli.max_audio_samples(engine_sample_rate);
    // One in-flight budget for the process, drawn on by both listeners.
    let inflight_permits = cli.inflight_limit().map(|n| Arc::new(Semaphore::new(n)));
    let sessions = SessionTracker::default();
    let state = Arc::new(ServerState {
        pool: Arc::clone(&pool),
        prometheus,
        service_mode: http_mode,
        sample_rate: engine_sample_rate,
        max_body_bytes: cli.max_audio_bytes(),
        max_audio_samples,
        decode_pool: decode_pool.clone(),
        served_model_names: cli.served_model_name.clone(),
        model_id,
        model: model.clone(),
    });

    // One broadcast of the shutdown signal to both listeners; each stops
    // accepting and lets its in-flight requests finish.
    let (shutdown_tx, mut http_shutdown_rx) = tokio::sync::broadcast::channel::<()>(1);
    let mut grpc_shutdown_rx = shutdown_tx.subscribe();

    // ---- HTTP server ----
    let http_router = build_router(
        Arc::clone(&state),
        RouterLimits {
            request_timeout: cli.request_timeout(),
            inflight_permits: inflight_permits.clone(),
            sessions: sessions.clone(),
            stream_idle_timeout: cli.stream_idle_timeout(),
            cors_allow_origins: cli.cors_allow_origin.clone(),
            api_key: api_key.clone(),
        },
    );
    // The engine is loaded: hand the port from the loading responder to the
    // real routes.  Both hold the same socket, so it never closes in between.
    loading.stop().await;
    info!("HTTP serving on http://{http_addr}");
    if let Some(path) = &cli.report_bound_addrs {
        // A replica binds port 0; the launcher learns the ports from this file.
        write_bound_addrs(path, http_addr, grpc_addr, effective_mode.parse().ok())
            .with_context(|| format!("report bound addresses to {}", path.display()))?;
    }
    let http_handle = tokio::spawn(async move {
        // Nagle off, as gRPC already has it: an SSE token or a realtime event is
        // its own small write, and with Nagle on the second of two back-to-back
        // writes waits for the client's (delayed) ACK of the first.
        let serve = axum::serve(http_listener, http_router)
            .tcp_nodelay(true)
            .with_graceful_shutdown(async move {
                let _ = http_shutdown_rx.recv().await;
            });
        if let Err(e) = serve.await {
            error!("axum serve: {e}");
        }
        debug!("HTTP listener drained");
    });

    // ---- gRPC server (Speech + standard Health) ----
    let grpc_pool = Arc::clone(&pool);
    let grpc_idle = cli.stream_idle_timeout();
    let grpc_request_timeout = cli.request_timeout();
    let grpc_max_message = cli.max_audio_bytes();
    let grpc_permits = inflight_permits;
    let grpc_max_audio_samples = max_audio_samples;
    let grpc_decode_pool = decode_pool;

    let (mut health_reporter, health_service) = tonic_health::server::health_reporter();
    // Start NOT_SERVING and let the watcher below promote us: the reporter has
    // to track the *engine*, not the process.  It used to be set once at
    // startup and once at shutdown, so after the dispatcher gave up on a wedged
    // engine — at which point `/readyz` correctly 503s — `grpc.health.v1
    // Health/Check` still answered SERVING forever, and a deployment following
    // this doc's `grpc-health-probe` advice would never drain the pod.
    health_reporter
        .set_service_status(SPEECH_SERVICE_NAME, ServingStatus::NotServing)
        .await;
    let health_pool = Arc::clone(&pool);
    let mut health_shutdown_rx = shutdown_tx.subscribe();
    let health_handle = tokio::spawn(async move {
        let mut reporter = health_reporter;
        let mut serving: Option<bool> = None;
        loop {
            // Same signal `/readyz` reads, on the same staleness bound, so the
            // two probes cannot disagree about this process.
            let ready = health_pool.any_ready();
            if serving != Some(ready) {
                let status = if ready {
                    ServingStatus::Serving
                } else {
                    ServingStatus::NotServing
                };
                if serving.is_some() {
                    warn!(ready, "engine readiness changed; updating gRPC health");
                }
                reporter
                    .set_service_status(SPEECH_SERVICE_NAME, status)
                    .await;
                // The empty service name is the overall-process health that
                // Kubernetes and gRPC load balancers probe by default.
                reporter.set_service_status("", status).await;
                serving = Some(ready);
            }
            tokio::select! {
                _ = tokio::time::sleep(HEALTH_POLL_INTERVAL) => {}
                _ = health_shutdown_rx.recv() => {
                    reporter
                        .set_service_status(SPEECH_SERVICE_NAME, ServingStatus::NotServing)
                        .await;
                    reporter.set_service_status("", ServingStatus::NotServing).await;
                    return;
                }
            }
        }
    });

    let grpc_handle = tokio::spawn(async move {
        let svc = SpeechService::new(grpc_pool, grpc_mode, engine_sample_rate)
            .with_stream_idle_timeout(grpc_idle)
            .with_request_timeout(grpc_request_timeout)
            .with_inflight_permits(grpc_permits)
            .with_max_audio_samples(grpc_max_audio_samples)
            .with_decode_pool(grpc_decode_pool);
        info!("gRPC listening on {grpc_addr}");
        // Both message-size limits are set explicitly.  tonic's default
        // decoding cap is 4 MiB, which silently rejected any unary `Recognize`
        // carrying more than ~2 minutes of 16 kHz PCM while HTTP accepted
        // 256 MiB of the same audio — a 64x asymmetry on the surface the docs
        // recommend for offline throughput.
        let speech = SpeechServer::new(svc)
            .max_decoding_message_size(grpc_max_message)
            .max_encoding_message_size(grpc_max_message);
        // The key is asked for on the Speech service only: the health service
        // answers the probes that decide whether this process is restarted.
        // `tonic::Status` is the error type an interceptor has to return.
        #[allow(clippy::result_large_err)]
        let speech = tonic::service::interceptor::InterceptedService::new(
            speech,
            move |request: tonic::Request<()>| require_api_key(&api_key, request),
        );
        // The in-flight budget is applied in the Speech handlers, from the
        // semaphore the HTTP listener shares, not as tonic's
        // `concurrency_limit_per_connection`: that gives each connection its own
        // budget, so more connections meant more budget, and it would also have
        // queued the health checks behind a saturated server.
        let builder = tonic::transport::Server::builder();
        // An incoming stream drops the builder's TCP options, so they are
        // restated: `Server::builder()` sets nodelay and no keepalive.
        let incoming =
            match tonic::transport::server::TcpIncoming::from_listener(grpc_listener, true, None) {
                Ok(incoming) => incoming,
                Err(e) => {
                    error!("grpc listener {grpc_addr}: {e}");
                    return;
                }
            };
        let serve = builder
            // An `x-request-id` in the call's metadata comes back in the
            // response's, and names the call in the log; one is made up for a
            // caller who sent none.  The same layer as the HTTP listener's.
            .layer(oasr_wire::request_id::RequestIdLayer)
            .add_service(speech)
            .add_service(health_service)
            .serve_with_incoming_shutdown(incoming, async move {
                let _ = grpc_shutdown_rx.recv().await;
            });
        if let Err(e) = serve.await {
            error!("tonic serve: {e}");
        }
        debug!("gRPC listener drained");
    });

    // ---- Wait for shutdown: a signal, or an engine that can no longer serve ----
    //
    // It used to be the signal alone.  A server whose engine was gone stayed
    // up, answering every request with an error, until someone noticed.
    let failure = tokio::select! {
        _ = wait_for_signal() => None,
        reason = engine_failure(Arc::clone(&pool), cli.engine_unready_exit()) => Some(reason),
    };
    let grace = Duration::from_secs(cli.shutdown_grace_secs);
    match &failure {
        None => info!(
            grace_secs = cli.shutdown_grace_secs,
            "shutdown signal received; draining"
        ),
        Some(reason) => error!(
            grace_secs = cli.shutdown_grace_secs,
            "the engine can no longer serve; draining and exiting with a failure status \
             so a supervisor can start a fresh process: {reason}"
        ),
    }

    // Tell every listener to stop accepting.  Both then finish their in-flight
    // requests; the health watcher flips to NOT_SERVING on the same signal, so
    // a load balancer sees the transition while the drain is still running.
    // Realtime sessions are not HTTP requests any more once upgraded, so the
    // HTTP listener cannot wait for them; the tracker does.
    let _ = shutdown_tx.send(());
    sessions.drain();

    // Wait for the drain, bounded.  Fused so the listeners can be waited on
    // again below after the deadline has dropped this wait.
    let mut listeners = Box::pin(
        async move {
            let _ = tokio::join!(http_handle, grpc_handle, health_handle);
        }
        .fuse(),
    );
    let drained = tokio::time::timeout(grace, async {
        tokio::join!(&mut listeners, sessions.wait());
    })
    .await
    .is_ok();
    if drained {
        info!("listeners and realtime sessions drained cleanly");
    } else {
        warn!(
            grace_secs = cli.shutdown_grace_secs,
            realtime_sessions = sessions.len(),
            "drain deadline elapsed with work still in flight; cutting it"
        );
        sessions.cut();
        let _ = tokio::time::timeout(CUT_GRACE, sessions.wait()).await;
    }

    if let (Some(reason), true) = (&failure, pool.fatal().is_some()) {
        // A device that has died cannot be torn down.  Stopping the engines
        // releases their page-locked buffers, and so does the interpreter's
        // own exit; PyTorch ends the process, inside a destructor, at the
        // first one freed on a dead CUDA context.  What was in flight has been
        // answered, so leave now, and leave everything as it is.
        error!("exiting without teardown: {reason}");
        hard_exit(EXIT_ENGINE_FAILED);
    }

    // Stop the engines last: everything above needs them running.  Each
    // dispatcher fails what it still holds with SHUTDOWN, aborts it, releases
    // its engine and exits, and is joined here -- before the runtime it waits
    // on is dropped.  Neither happened before: the threads were never joined,
    // and `ASREngine.shutdown()` was never called by the server.
    let engines_stopped = pool.shutdown(ENGINE_STOP_TIMEOUT).await;
    if engines_stopped {
        info!("engine dispatchers stopped");
    } else {
        warn!(
            timeout_secs = ENGINE_STOP_TIMEOUT.as_secs(),
            "an engine dispatcher did not stop in time; exiting anyway"
        );
    }
    if !listeners.is_terminated() {
        // The requests still in flight have just been answered SHUTDOWN; give
        // the listeners a moment to send those answers.  Checked first: a
        // finished `Fuse` stays pending, so waiting on listeners that drained
        // before the deadline would sit out the whole bound.
        let _ = tokio::time::timeout(CUT_GRACE, &mut listeners).await;
    }

    let Some(reason) = failure else {
        info!("bye");
        return Ok(());
    };
    if !engines_stopped {
        // A dispatcher is still inside the engine -- hung in a kernel that will
        // not return -- and may hold the interpreter's lock.  Returning would
        // wait for that lock, and an ordinary exit would run the CUDA
        // libraries' own teardown against the call that is stuck: neither ends.
        error!("exiting without teardown: an engine step is still running ({reason})");
        hard_exit(EXIT_ENGINE_FAILED);
    }
    Err(anyhow::anyhow!("the engine can no longer serve: {reason}"))
}

/// Let a Speech RPC through only if its `authorization` metadata carries the
/// server's API key, when one is set.
// `tonic::Status` is the error type an interceptor has to return.
#[allow(clippy::result_large_err)]
fn require_api_key(
    key: &Option<oasr_wire::auth::ApiKey>,
    request: tonic::Request<()>,
) -> Result<tonic::Request<()>, tonic::Status> {
    let Some(key) = key else { return Ok(request) };
    let presented = request
        .metadata()
        .get("authorization")
        .and_then(|value| value.to_str().ok());
    if key.permits_authorization(presented) {
        Ok(request)
    } else {
        Err(tonic::Status::unauthenticated(
            "missing or incorrect API key: send it as 'authorization: Bearer <key>' metadata",
        ))
    }
}

/// Say so when the server answers the network with no key.
///
/// It has no other access control, and the routes it exposes read audio,
/// return transcripts and spend the GPU.  Not an error: behind a proxy that
/// authenticates, or on a private network, it is how the server is meant to
/// run.  But it should be a decision, and the default bind is loopback so that
/// it is one.
pub(crate) fn warn_if_open_to_the_network(cli: &Cli) {
    if cli.api_key().is_none() && cli.binds_beyond_loopback() {
        warn!(
            http_bind = %cli.http_bind,
            grpc_bind = %cli.grpc_bind,
            "listening beyond this machine with no API key: anyone who can reach these \
             addresses can use the server.  Set OASR_API_KEY (or --api-key), or keep it \
             behind a proxy or network policy that authenticates"
        );
    }
}

/// Resolves, with the reason, once the server should give up on its engines:
/// one of them can never serve again, or none has been able to for `give_up`.
///
/// The first is a fact about the process -- a CUDA context does not come
/// back -- so it is acted on at once.  The second is a judgement: a wedged or
/// hung engine *might* recover, and `give_up` is how long it is given
/// (`--engine-unready-exit-secs`; `None` waits for ever).
async fn engine_failure(pool: Arc<EnginePool>, give_up: Option<Duration>) -> String {
    let mut unready_since: Option<Instant> = None;
    loop {
        if let Some(reason) = pool.fatal() {
            return reason;
        }
        match pool.not_ready_reason() {
            None => unready_since = None,
            Some(reason) => {
                let since = *unready_since.get_or_insert_with(Instant::now);
                if give_up.is_some_and(|limit| since.elapsed() >= limit) {
                    return format!(
                        "no engine has been able to serve for {} s ({reason})",
                        since.elapsed().as_secs()
                    );
                }
            }
        }
        tokio::time::sleep(FAILURE_POLL_INTERVAL).await;
    }
}

/// End the process now, with `code`, running no exit handlers.
fn hard_exit(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: `_exit` has no preconditions; it does not return.
    unsafe { libc::_exit(code) }
}

/// What answers on the HTTP port while the engine loads.
///
/// `/healthz` says the process is alive and `/readyz` that it is not ready;
/// every other route is told to come back.  It serves a second handle of the
/// socket the real server will use, so the port is never closed between the
/// two, and a connection that arrives during the hand-over waits in the
/// backlog for the real routes.
struct LoadingResponder {
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl LoadingResponder {
    /// Start answering on `listener`; returns the handle the real server takes.
    fn start(
        listener: tokio::net::TcpListener,
    ) -> std::io::Result<(tokio::net::TcpListener, Self)> {
        use axum::http::{header::RETRY_AFTER, StatusCode};
        use axum::routing::get;

        let kept = listener.into_std()?;
        let lent = tokio::net::TcpListener::from_std(kept.try_clone()?)?;
        let kept = tokio::net::TcpListener::from_std(kept)?;
        let router = axum::Router::new()
            .route("/healthz", get(|| async { (StatusCode::OK, "ok") }))
            .route(
                "/readyz",
                get(|| async {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "not ready: the engine is loading\n",
                    )
                }),
            )
            .fallback(|| async {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    [(RETRY_AFTER, "5")],
                    axum::Json(serde_json::json!({
                        "error": {
                            "message": "the engine is still loading; try again shortly",
                            "type": "server_error",
                            "code": "loading",
                        }
                    })),
                )
            });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let serve = axum::serve(lent, router).with_graceful_shutdown(async move {
                let _ = stopped.await;
            });
            if let Err(e) = serve.await {
                warn!("loading responder: {e}");
            }
        });
        Ok((kept, Self { stop, task }))
    }

    /// Stop answering and release the borrowed handle.  A client that holds
    /// its connection open past the grace is cut rather than waited for.
    async fn stop(self) {
        let _ = self.stop.send(());
        let mut task = self.task;
        if tokio::time::timeout(CUT_GRACE, &mut task).await.is_err() {
            task.abort();
        }
    }
}

/// Write this process's bound addresses for the launcher, atomically: a
/// launcher polling `path` reads either nothing or the whole file.
/// The name a checkpoint is published under: what `/v1/models` and the realtime
/// handshake show to every client.
///
/// A Hub repository id (`openai/whisper-tiny`) is already a public name.  A
/// directory is not: its absolute path tells a client the host's layout and
/// often an account name, so it is reduced to its last component -- or, for a
/// Hub snapshot directory (`.../models--openai--whisper-tiny/snapshots/<rev>`),
/// to the repository id the snapshot is of.
fn public_model_name(ckpt_dir: &str) -> String {
    let trimmed = ckpt_dir.trim_end_matches('/');
    if trimmed.is_empty() {
        return ckpt_dir.to_string();
    }
    let path = Path::new(trimmed);
    let looks_like_a_path =
        path.is_absolute() || trimmed.starts_with('.') || trimmed.starts_with('~') || path.exists();
    if !looks_like_a_path {
        return trimmed.to_string();
    }
    let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if let [.., repo, "snapshots", _rev] = parts.as_slice() {
        if let Some(id) = repo.strip_prefix("models--") {
            return id.replacen("--", "/", 1);
        }
    }
    parts.last().copied().unwrap_or(trimmed).to_string()
}

fn write_bound_addrs(
    path: &Path,
    http: SocketAddr,
    grpc: SocketAddr,
    mode: Option<launcher::Mode>,
) -> Result<()> {
    let report = launcher::BoundAddrs {
        pid: std::process::id(),
        http,
        grpc,
        mode,
    };
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec(&report)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Bind `addr` with an explicit accept backlog (`--listen-backlog`).
///
/// `tokio::net::TcpListener::bind` (through mio) and tonic's
/// `serve_with_shutdown(addr)` (through std) both listen with a backlog of 128.
/// Past it the kernel drops a connection's SYN, and the client resends it only
/// after the 1 s initial retransmission timeout -- so a burst of new
/// connections, which a client fleet reconnecting at once produces, turned into
/// a second of latency for whichever requests did not fit.
fn bind_listener(addr: SocketAddr, backlog: u32) -> std::io::Result<tokio::net::TcpListener> {
    let socket = match addr {
        SocketAddr::V4(_) => tokio::net::TcpSocket::new_v4()?,
        SocketAddr::V6(_) => tokio::net::TcpSocket::new_v6()?,
    };
    // What std and mio set before binding: a restarted server rebinds at once
    // rather than waiting out the previous process's TIME_WAIT sockets.
    #[cfg(unix)]
    socket.set_reuseaddr(true)?;
    socket.bind(addr)?;
    socket.listen(backlog)
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use signal::unix::{signal as unix_signal, SignalKind};
        let mut sigterm = unix_signal(SignalKind::terminate()).expect("install SIGTERM");
        let mut sigint = unix_signal(SignalKind::interrupt()).expect("install SIGINT");
        tokio::select! {
            _ = sigterm.recv() => {}
            _ = sigint.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = signal::ctrl_c().await;
    }
}

/// How often the histogram samples are drained when nobody scrapes `/metrics`.
const METRICS_UPKEEP_INTERVAL: Duration = Duration::from_secs(5);

/// Drain the recorder's histogram samples on a timer.
///
/// The recorder keeps every raw histogram sample until something folds it into
/// its distribution, and a recorder installed without the exporter's own
/// listener leaves that to its owner: nothing else does it but a scrape of
/// `/metrics`.  An unscraped server therefore grew without bound: measured
/// about 0.38 KB per request (+35 MB over 92,000 U2++ requests), flat once
/// scraped.  The upkeep runs on a blocking thread, so its cost never lands on
/// a worker that is serving requests.
fn spawn_metrics_upkeep(handle: metrics_exporter_prometheus::PrometheusHandle) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(METRICS_UPKEEP_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await; // the first tick fires immediately
        loop {
            tick.tick().await;
            let h = handle.clone();
            if tokio::task::spawn_blocking(move || h.run_upkeep())
                .await
                .is_err()
            {
                debug!("metrics upkeep panicked");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, TcpStream};

    /// More connections than a 128-deep queue holds, none of them accepted yet.
    /// Past the backlog the kernel drops the SYN and the client retries it a
    /// second later, so a 128-deep listener fails the timeout below.
    #[tokio::test]
    async fn a_connection_burst_fits_the_accept_queue() {
        let listener = bind_listener((Ipv4Addr::LOCALHOST, 0).into(), 512).expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let streams: Vec<TcpStream> = (0..300)
            .map(|i| {
                TcpStream::connect_timeout(&addr, Duration::from_millis(500))
                    .unwrap_or_else(|e| panic!("connection {i} was not queued: {e}"))
            })
            .collect();
        assert_eq!(streams.len(), 300);
    }

    /// `/v1/models` used to answer with the checkpoint's absolute path.
    #[test]
    fn a_checkpoint_is_published_by_name_not_by_path() {
        assert_eq!(
            public_model_name("openai/whisper-tiny"),
            "openai/whisper-tiny"
        );
        assert_eq!(
            public_model_name("/srv/models/u2pp_conformer/"),
            "u2pp_conformer"
        );
        assert_eq!(public_model_name("./models/zipformer"), "zipformer");
        assert_eq!(
            public_model_name(
                "/cache/huggingface/hub/models--openai--whisper-tiny/snapshots/169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
            ),
            "openai/whisper-tiny"
        );
        assert_eq!(public_model_name("/"), "/");
    }
}
