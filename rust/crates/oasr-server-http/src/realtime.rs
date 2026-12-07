// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! `GET /v1/realtime` — streaming transcription over a WebSocket.
//!
//! This is the surface OASR was actually missing.  The gRPC
//! `StreamingRecognize` RPC has always existed and is the better transport for
//! a server-to-server client, but a browser cannot open a gRPC bidi stream, and
//! neither can most script-level clients — which is why `examples/web` shipped
//! a FastAPI process whose entire job was to relay between a WebSocket and
//! gRPC.  That bridge is deleted by this file.
//!
//! ## Protocol
//!
//! Event names follow OpenAI's realtime *transcription* session, so a client
//! written against that API needs a URL change and nothing else.  Two OASR
//! additions, both strictly optional:
//!
//! * **binary frames** carry raw audio directly, skipping base64 (a third of
//!   the bytes, and no JSON parse of a multi-MiB string).  `input_audio_buffer.append`
//!   with base64 works identically for clients that cannot send binary.
//! * `session.update` may set `sample_rate`, `encoding`, `language`, `task` and
//!   `prompt`; anything unset keeps the server's default.
//!
//! Client → server:
//!
//! | Message | Meaning |
//! |---|---|
//! | `{"type":"session.update","session":{…}}` | Configure. Only honoured before the first audio. |
//! | `{"type":"input_audio_buffer.append","audio":"<base64>"}` | One audio chunk. |
//! | *binary frame* | One audio chunk (same thing, unwrapped). |
//! | `{"type":"input_audio_buffer.commit"}` | End of utterance — the half-close. |
//!
//! Server → client:
//!
//! | Message | Meaning |
//! |---|---|
//! | `{"type":"transcription_session.created","session":{…}}` | Handshake, echoing the resolved config. |
//! | `{"type":"conversation.item.input_audio_transcription.delta","delta":"…"}` | Interim transcript: the increment. A partial that revises what was sent instead carries `"delta":""` and `"text"`, the whole transcript so far (an OASR extension), which replaces it. |
//! | `{"type":"conversation.item.input_audio_transcription.completed","transcript":"…"}` | Final. Carries `"finish_reason"` (an OASR extension) when the engine set one — `"length"` means the transcript is a prefix, `"error"` that the engine failed the request. |
//! | `{"type":"error","error":{…}}` | Terminal failure. |
//!
//! ## Both service modes
//!
//! A `streaming` engine consumes chunks as they arrive.  An `offline` engine
//! cannot (its decode families need the whole utterance), so the audio is
//! buffered and submitted on commit, and the *text* streams back — the same
//! trade the gRPC surface makes, and the reason a speech-LLM still feels
//! incremental here.
//!
//! ## Bounds
//!
//! The route's HTTP layers see only the upgrade, which returns at once, so a
//! session carries its own: one in-flight permit for its whole life (`503` on
//! connect when none is free), an engine stream opened at the first audio
//! rather than at the handshake, and `--stream-idle-timeout-secs` on every wait
//! — for a client message before commit, for an engine event after.  Without
//! them a socket that configured and went quiet held an engine slot forever.
//!
//! ## Shutdown
//!
//! An upgraded socket leaves the HTTP server's connection accounting at the
//! upgrade, so the listener's graceful shutdown cannot wait for it.  Each
//! session is counted in a [`SessionTracker`] instead: the server waits for
//! them up to its grace period, refuses new ones meanwhile, and ends whatever
//! is left with an `error` event and a `1001 going away` close.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::ws::{close_code, CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::Response;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use bytes::{Bytes, BytesMut};
use oasr_asr::{parse_encoding, AudioError, PcmEncoding, PcmStream, SourceEncoding};
use oasr_engine_client::handle::{OfflineStreamHandle, StreamingHandle};
use oasr_metrics as om;
use oasr_wire::{normalize_language, DecodingParams, Event};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;
use tokio_stream::StreamExt;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::{debug, info, info_span, warn, Instrument};

use crate::http_metrics::realtime_streaming;
use crate::router::{AppState, ServiceMode};

/// What bounds a realtime session; set from [`crate::RouterLimits`].
#[derive(Clone, Debug, Default)]
pub struct SessionLimits {
    /// The in-flight budget the recognition routes draw on.  `None` disables.
    pub permits: Option<Arc<Semaphore>>,
    /// End a session idle this long.  `None` disables.
    pub idle: Option<Duration>,
    /// Where the session is counted for the shutdown drain.
    pub sessions: SessionTracker,
}

/// The realtime sessions in flight, for the server's shutdown drain.
///
/// The listener's graceful shutdown waited only for HTTP requests, and a
/// WebSocket stops being one at the upgrade: the server stopped accepting,
/// found nothing left to wait for, and exited under every open session,
/// mid-utterance.  Cheap to clone; every clone is the same set.
#[derive(Clone, Debug, Default)]
pub struct SessionTracker {
    tasks: TaskTracker,
    /// Cancelled once the drain begins: new sessions are refused.
    draining: CancellationToken,
    /// Cancelled when the drain's deadline passes: sessions still open end.
    cut: CancellationToken,
}

impl SessionTracker {
    /// Begin the drain: refuse new sessions, and let [`Self::wait`] resolve
    /// once the open ones have ended.
    pub fn drain(&self) {
        self.draining.cancel();
        self.tasks.close();
    }

    /// End every session still open, telling each client why.
    pub fn cut(&self) {
        self.cut.cancel();
    }

    /// Resolves once [`Self::drain`] has been called and every session has
    /// ended.
    pub async fn wait(&self) {
        self.tasks.wait().await
    }

    /// Sessions currently open.
    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    fn is_draining(&self) -> bool {
        self.draining.is_cancelled()
    }
}

/// `GET /v1/realtime` — upgrade and run one transcription session.
pub async fn handle_realtime(
    State(s): State<AppState>,
    Extension(limits): Extension<SessionLimits>,
    ws: WebSocketUpgrade,
) -> Response {
    if limits.sessions.is_draining() {
        return crate::openai::api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            None,
            "the server is shutting down",
        );
    }
    // Refused rather than queued: a WebSocket client handles a 503 on connect,
    // and an upgrade parked for a permit would sit outside every timeout.
    let permit = match &limits.permits {
        Some(permits) => match Arc::clone(permits).try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return crate::openai::api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    None,
                    "too many requests in flight",
                )
            }
        },
        None => None,
    };
    // Counted from here, not from the upgrade: between this handler returning
    // and the upgrade completing, the connection is in neither the listener's
    // accounting nor the tracker's.
    let counted = limits.sessions.tasks.token();
    ws.on_upgrade(move |socket| async move {
        let _permit = permit;
        let _counted = counted;
        supervise(s, socket, limits).await;
    })
}

/// Run one session until it ends or the shutdown drain's deadline cuts it.
///
/// A cut drops the session — its engine handle cancels the request — and then
/// tells the client, on the socket the session was borrowing, why it ended:
/// `1001 going away` is the close a client takes as "reconnect elsewhere".
///
/// Every other ending closes the socket here, in one place: a session that
/// returned early -- on a message it could not use, or before it had an engine
/// stream -- used to drop the connection without a close frame, which a client
/// sees as an abnormal closure (1006) rather than the end of its session.
async fn supervise(s: AppState, mut socket: WebSocket, limits: SessionLimits) {
    let ended = tokio::select! {
        ended = run_session(s, &mut socket, limits.idle) => {
            let _ = socket.send(Message::Close(None)).await;
            ended
        }
        _ = limits.sessions.cut.cancelled() => {
            let message = "the server is shutting down";
            info!("realtime session cut at the shutdown deadline");
            let _ = send_json(&mut socket, error_event(message, "server_error")).await;
            let _ = socket
                .send(Message::Close(Some(CloseFrame {
                    code: close_code::AWAY,
                    reason: message.into(),
                })))
                .await;
            Err(message.into())
        }
    };
    if let Err(e) = ended {
        debug!(reason = %e, "realtime session ended");
    }
}

/// Per-session configuration, from `session.update`.
#[derive(Debug, Deserialize, Default)]
struct SessionUpdate {
    /// Rate of the audio the client will send.  Unset means the model's own.
    #[serde(default)]
    sample_rate: Option<u32>,
    /// Encoding name, in the same spelling the REST surface uses
    /// (`LINEAR16` — the default — `LINEAR32F`, `MULAW`, `ALAW`).
    #[serde(default)]
    encoding: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    task: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    /// Suppress interim results and send only the final transcript.
    #[serde(default)]
    interim_results: Option<bool>,
    #[serde(default)]
    model: Option<String>,
    /// Server-side turn detection, in OpenAI's shape.  Absent or `null` keeps
    /// the session on manual `input_audio_buffer.commit`, which is what it did
    /// before server VAD existed — so an existing client is unaffected.
    #[serde(default)]
    turn_detection: Option<TurnDetection>,
}

/// OpenAI's `turn_detection` object.
///
/// Only `server_vad` is accepted.  `semantic_vad` decides a turn is over from
/// *what was said*, which needs a model trained to predict end-of-utterance;
/// there is no such head in this engine, and accepting the value would mean
/// silently doing acoustic detection under a name that promises otherwise.
///
/// `threshold` and `prefix_padding_ms` are rejected rather than ignored. They
/// are engine-level segmenter settings here (`--vad-option threshold=...`), and
/// a client that sets one per request and sees no change would reasonably
/// conclude it had tuned something.
#[derive(Debug, Clone, Deserialize)]
struct TurnDetection {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    prefix_padding_ms: Option<u32>,
    #[serde(default)]
    silence_duration_ms: Option<u32>,
}

impl TurnDetection {
    fn validate(&self) -> Result<(), SessionError> {
        match self.kind.as_deref() {
            None | Some("server_vad") => {}
            Some(other) => {
                return Err(SessionError::new(
                    Some("turn_detection.type"),
                    format!(
                        "{other:?} is not supported; this engine detects turns \
                         acoustically, so only \"server_vad\" is available"
                    ),
                ))
            }
        }
        // `param` is `&'static str`, so the field names are literals rather
        // than formatted — which also keeps the error's `param` a value a client
        // can match on instead of a sentence.
        for (param, name, set) in [
            (
                "turn_detection.threshold",
                "threshold",
                self.threshold.is_some(),
            ),
            (
                "turn_detection.prefix_padding_ms",
                "prefix_padding_ms",
                self.prefix_padding_ms.is_some(),
            ),
        ] {
            if set {
                return Err(SessionError::new(
                    Some(param),
                    format!(
                        "{name} is an engine-level setting on this server; start it \
                         with --vad-option {name}=... instead of sending it per session"
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// The resolved session: what the handshake echoes back.
struct Session {
    pcm: PcmStream,
    decoding: Option<DecodingParams>,
    interim_results: bool,
}

/// Per-session metric state for the streaming SLIs.
///
/// Time to first partial is measured from the **first inbound audio byte**, not
/// from the socket upgrade. A client may hold an open realtime socket for
/// minutes before it starts speaking, and timing from the upgrade would report
/// that silence as latency — a p99 that tracks user behaviour instead of
/// server behaviour, and moves when nothing about the server has changed.
struct SessionMetrics {
    started: Instant,
    first_audio_at: Option<Instant>,
    partial_recorded: bool,
    /// Accumulated so the per-request duration can be recorded at the end.
    /// A live stream has no total until it closes, while the RTFx denominator
    /// has to accrue as audio arrives — so the two are counted separately
    /// rather than one being derived from the other.
    audio_seconds: f64,
}

impl SessionMetrics {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            first_audio_at: None,
            partial_recorded: false,
            audio_seconds: 0.0,
        }
    }

    /// Note `bytes` of engine-rate f32 PCM arriving from the client.
    fn audio(&mut self, bytes: usize, sample_rate: u32) {
        self.first_audio_at.get_or_insert_with(Instant::now);
        let seconds = om::f32_pcm_seconds(bytes, sample_rate);
        self.audio_seconds += seconds;
        realtime_streaming().audio_ingested(seconds);
    }

    /// Record TTFP, once, on the first partial that follows some audio.
    fn partial(&mut self) {
        if self.partial_recorded {
            return;
        }
        if let Some(t0) = self.first_audio_at {
            self.partial_recorded = true;
            realtime_streaming().first_partial(t0.elapsed());
        }
    }

    fn finished(&self, outcome: om::Outcome) {
        realtime_streaming().audio_duration(self.audio_seconds);
        realtime_streaming().finished(outcome, self.started.elapsed());
    }
}

/// A session that failed to configure — reported to the client, then closed.
struct SessionError {
    param: Option<&'static str>,
    message: String,
}

impl SessionError {
    fn new(param: Option<&'static str>, message: impl Into<String>) -> Self {
        Self {
            param,
            message: message.into(),
        }
    }
}

fn resolve_session(s: &AppState, update: &SessionUpdate) -> Result<Session, SessionError> {
    if let Some(model) = update.model.as_deref() {
        if !s.serves_model(model) {
            return Err(SessionError::new(
                Some("model"),
                format!("the model {model:?} does not exist on this server"),
            ));
        }
    }
    // A container header arrives once, at the front of a stream whose chunks
    // are decoded independently — so, as on the gRPC surface, the realtime
    // session takes headerless PCM only.
    let encoding = match update.encoding.as_deref() {
        None => PcmEncoding::I16Le,
        Some(name) => match parse_encoding(name) {
            Ok((SourceEncoding::Pcm(p), _)) => p,
            Ok((SourceEncoding::Container, _)) => {
                return Err(SessionError::new(
                    Some("encoding"),
                    format!(
                        "{name} is a container; a realtime session takes headerless \
                         PCM (LINEAR16, LINEAR32F, MULAW, ALAW). Post containers to \
                         /v1/audio/transcriptions."
                    ),
                ))
            }
            Err(e) => return Err(SessionError::new(Some("encoding"), e.to_string())),
        },
    };
    let source_rate = update.sample_rate.unwrap_or(s.sample_rate);
    // Built before anything is admitted, so an implausible rate is rejected at
    // open rather than after the client has streamed a minute of audio.
    let pcm = PcmStream::new(encoding, source_rate, s.sample_rate)
        .map_err(|e| SessionError::new(Some("sample_rate"), e.to_string()))?;

    let language = match update
        .language
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty())
    {
        None => None,
        Some(tag) => Some(normalize_language(tag).ok_or_else(|| {
            SessionError::new(Some("language"), format!("{tag:?} is not a language tag"))
        })?),
    };
    let turn = update.turn_detection.as_ref();
    if let Some(t) = turn {
        t.validate()?;
    }
    let decoding = DecodingParams {
        n_best: None,
        max_new_tokens: None,
        temperature: None,
        top_k: None,
        top_p: None,
        prompt: update.prompt.clone().filter(|p| !p.is_empty()),
        task: update
            .task
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| t.to_ascii_lowercase()),
        language,
        // A realtime session has no place to put word timings: the transcript
        // arrives as deltas, and the alignment (where a family has one) is a
        // property of the finished utterance.
        word_timestamps: None,
        // Server-side turn detection, in OpenAI's own shape: `turn_detection`
        // absent or null keeps this session on manual `input_audio_buffer.commit`,
        // which is what it has always done.
        single_utterance: turn.as_ref().map(|_| true),
        vad_events: turn.as_ref().map(|_| true),
        endpoint_silence_ms: turn.as_ref().and_then(|t| t.silence_duration_ms),
    }
    .validated()
    .map_err(|msg| SessionError::new(None, msg))?;

    Ok(Session {
        pcm,
        decoding,
        interim_results: update.interim_results.unwrap_or(true),
    })
}

/// Anything that ends a session; only reported at DEBUG, since a client
/// hanging up mid-stream is the normal case.
type SessionEnd = String;

async fn run_session(
    s: AppState,
    socket: &mut WebSocket,
    idle: Option<Duration>,
) -> Result<(), SessionEnd> {
    // Configuration is optional: a client that opens the socket and starts
    // sending 16 kHz LINEAR16 immediately gets the defaults.  So the first
    // message is *peeked*, not required — unlike the gRPC RPC, whose first
    // message must carry the config.
    let mut update = SessionUpdate::default();
    let mut pending_audio: Option<Bytes> = None;
    let mut committed = false;
    loop {
        match next_message_within(socket, idle).await? {
            ClientMessage::Configure(u) => {
                update = u;
                break;
            }
            ClientMessage::Audio(bytes) => {
                pending_audio = Some(bytes);
                break;
            }
            ClientMessage::Commit => {
                committed = true;
                break;
            }
            ClientMessage::Ignored => continue,
            ClientMessage::Invalid(message) => return Err(reject_input(socket, message).await),
        }
    }

    let session = match resolve_session(&s, &update) {
        Ok(sess) => sess,
        Err(e) => {
            let _ = send_json(
                socket,
                json!({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "param": e.param,
                        "message": e.message,
                    }
                }),
            )
            .await;
            return Err(e.message);
        }
    };
    send_json(
        socket,
        json!({
            "type": "transcription_session.created",
            "session": {
                "model": s.model_id,
                "sample_rate": session.pcm.source_rate(),
                "model_sample_rate": session.pcm.target_rate(),
                "interim_results": session.interim_results,
                "mode": match s.service_mode {
                    ServiceMode::Streaming => "streaming",
                    ServiceMode::Offline => "offline",
                },
            }
        }),
    )
    .await?;

    let span = info_span!("ws.realtime");
    match s.service_mode {
        ServiceMode::Streaming => {
            chunked_session(s, socket, session, pending_audio, committed, idle)
                .instrument(span)
                .await
        }
        ServiceMode::Offline => {
            buffered_session(s, socket, session, pending_audio, committed, idle)
                .instrument(span)
                .await
        }
    }
}

/// One inbound message, already classified.
#[derive(Debug)]
enum ClientMessage {
    Configure(SessionUpdate),
    Audio(Bytes),
    Commit,
    /// A ping, an empty frame, or a control message this server does not act
    /// on — read and dropped.
    Ignored,
    /// A message that cannot be used: malformed JSON, invalid base64 audio, a
    /// `session.update` that does not parse.  The session ends on it, and the
    /// consumer tells the client why ([`reject_input`]).  Returned as a message
    /// rather than an `Err`, because `Err` means the socket is gone and there
    /// is nobody to tell -- which is how these used to end the session without
    /// a word, indistinguishable from a dropped network.
    Invalid(String),
}

/// The next client message.  `Err` only when the socket itself is gone.
async fn next_client_message(socket: &mut WebSocket) -> Result<ClientMessage, SessionEnd> {
    loop {
        let msg = socket
            .recv()
            .await
            .ok_or_else(|| "client closed the socket".to_string())?
            .map_err(|e| format!("websocket receive: {e}"))?;
        return Ok(match msg {
            // The fast path: audio as it comes off the wire.
            Message::Binary(b) if !b.is_empty() => ClientMessage::Audio(Bytes::from(b)),
            Message::Binary(_) => ClientMessage::Ignored,
            Message::Text(t) => match serde_json::from_str::<Value>(&t) {
                Ok(v) => classify_text(v).unwrap_or_else(ClientMessage::Invalid),
                Err(e) => ClientMessage::Invalid(format!("malformed JSON message: {e}")),
            },
            Message::Close(_) => return Err("client closed the socket".into()),
            Message::Ping(_) | Message::Pong(_) => continue,
        });
    }
}

/// [`next_client_message`], ending the session if none arrives within `idle`.
async fn next_message_within(
    socket: &mut WebSocket,
    idle: Option<Duration>,
) -> Result<ClientMessage, SessionEnd> {
    let Some(limit) = idle else {
        return next_client_message(socket).await;
    };
    match tokio::time::timeout(limit, next_client_message(socket)).await {
        Ok(msg) => msg,
        Err(_) => Err(end_idle(socket, limit, false).await),
    }
}

/// Tell the client why its session is over, and return that as the session end.
///
/// Before commit the silence is the client's; after it, the engine's.
async fn end_idle(socket: &mut WebSocket, limit: Duration, committed: bool) -> SessionEnd {
    let (message, kind) = if committed {
        (
            format!("no transcription event for {}s", limit.as_secs()),
            "server_error",
        )
    } else {
        (
            format!("no client message for {}s", limit.as_secs()),
            "invalid_request_error",
        )
    };
    warn!(reason = %message, "realtime session idle");
    let _ = send_json(socket, error_event(&message, kind)).await;
    message
}

/// Report an engine refusal to the client before the session closes.  It used
/// to close without a word, which a client cannot tell from a dropped network.
async fn refuse(socket: &mut WebSocket, message: String) -> SessionEnd {
    let _ = send_json(socket, error_event(&message, "server_error")).await;
    message
}

/// Report a client message the session cannot use, then end the session on it.
async fn reject_input(socket: &mut WebSocket, message: String) -> SessionEnd {
    debug!(reason = %message, "realtime session ended on a client error");
    let _ = send_json(socket, error_event(&message, "invalid_request_error")).await;
    message
}

/// Decode one inbound chunk to engine-rate f32, or tell the client why it
/// could not be.  A chunk that is not a whole number of samples is the
/// client's error; a resampler failure is ours.
async fn decode_or_reject(
    socket: &mut WebSocket,
    session: &mut Session,
    chunk: &[u8],
) -> Result<Bytes, SessionEnd> {
    let e = match session.pcm.decode_chunk(chunk) {
        Ok(decoded) => return Ok(decoded),
        Err(e) => e,
    };
    let kind = match e {
        AudioError::Resample(_) => "server_error",
        _ => "invalid_request_error",
    };
    let message = format!("pcm decode: {e}");
    debug!(reason = %message, "realtime session ended on undecodable audio");
    let _ = send_json(socket, error_event(&message, kind)).await;
    Err(message)
}

/// A timer for a `select!` arm that never fires when the bound is off.
async fn sleep_opt(d: Option<Duration>) {
    match d {
        Some(d) => tokio::time::sleep(d).await,
        None => std::future::pending::<()>().await,
    }
}

fn classify_text(v: Value) -> Result<ClientMessage, SessionEnd> {
    match v.get("type").and_then(Value::as_str).unwrap_or_default() {
        "session.update" | "transcription_session.update" => {
            let inner = v.get("session").cloned().unwrap_or(Value::Null);
            let update = if inner.is_null() {
                SessionUpdate::default()
            } else {
                serde_json::from_value(inner)
                    .map_err(|e| format!("malformed session.update: {e}"))?
            };
            Ok(ClientMessage::Configure(update))
        }
        "input_audio_buffer.append" => {
            let b64 = v.get("audio").and_then(Value::as_str).unwrap_or_default();
            let bytes = BASE64
                .decode(b64)
                .map_err(|e| format!("input_audio_buffer.append carries invalid base64: {e}"))?;
            Ok(ClientMessage::Audio(Bytes::from(bytes)))
        }
        "input_audio_buffer.commit" | "input_audio_buffer.end" => Ok(ClientMessage::Commit),
        // `input_audio_buffer.clear`, `response.create`, … — accepted and
        // ignored on purpose: they have no meaning for a transcription-only
        // session, and erroring would break clients that send them by habit.
        _ => Ok(ClientMessage::Ignored),
    }
}

async fn send_json(socket: &mut WebSocket, value: Value) -> Result<(), SessionEnd> {
    socket
        .send(Message::Text(value.to_string()))
        .await
        .map_err(|e| format!("websocket send: {e}"))
}

/// Tracks what the client has already been told, so each event can carry a
/// true increment.
///
/// Converts cumulative engine partials into protocol increments.
#[derive(Default)]
struct Emitted(String);

impl Emitted {
    /// The event for one cumulative partial, or `None` when it added nothing.
    ///
    /// A partial that extends what was sent is its suffix and nothing else.  A
    /// revision has no append-only form, so it carries the corrected transcript
    /// as `text` (an OASR extension) with an empty delta, and a client replaces
    /// what it holds.  `text` used to ride on every delta, which made a
    /// session's traffic quadratic in its transcript: 15.5 MB of events for a
    /// 17 KB transcript over 30 minutes, and on a streaming CTC model not one
    /// of those partials was a revision.
    fn event(&mut self, partial: &str) -> Option<Value> {
        let event = match partial.strip_prefix(self.0.as_str()) {
            Some("") => return None,
            Some(suffix) => json!({
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": suffix,
            }),
            None => json!({
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": "",
                "text": partial,
            }),
        };
        self.0 = partial.to_string();
        Some(event)
    }
}

/// The final transcript, with the engine's `finish_reason` when it set one.
///
/// `"length"` says the transcript is a prefix: the streaming encoder's cache
/// filled, a CTC beam hit its token capacity, an AED/LLM hit
/// `max_new_tokens`.  `"error"` says the request failed inside the engine (its
/// executor isolates a failed forward by finalizing the requests in it).
/// Dropped here, a 60-minute stream that stopped decoding at 30 read as
/// complete, and a failed one as an empty success -- gRPC and the OpenAI unary
/// routes already passed it on.  An OASR extension, like `text` on a revising
/// delta, and absent rather than `null` when unset, so the event is OpenAI's
/// shape unless there is something to say.
fn completed_event(text: &str, finish_reason: Option<&str>) -> Value {
    let mut event = json!({
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": text,
    });
    if let Some(reason) = finish_reason {
        event["finish_reason"] = Value::from(reason);
    }
    event
}

fn error_event(message: &str, kind: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// Streaming engine: feed chunks as they arrive, forward events as they come.
async fn chunked_session(
    s: AppState,
    socket: &mut WebSocket,
    mut session: Session,
    mut pending_audio: Option<Bytes>,
    mut already_committed: bool,
    idle: Option<Duration>,
) -> Result<(), SessionEnd> {
    // The engine stream opens at the first audio, not at the handshake: a
    // client that configured and went quiet used to hold an engine slot for as
    // long as it kept the socket, and enough of them held every slot.
    while pending_audio.is_none() && !already_committed {
        match next_message_within(socket, idle).await? {
            ClientMessage::Audio(bytes) => pending_audio = Some(bytes),
            ClientMessage::Commit => already_committed = true,
            ClientMessage::Configure(_) => {
                debug!("ignoring session.update after the session has started")
            }
            ClientMessage::Ignored => {}
            ClientMessage::Invalid(message) => return Err(reject_input(socket, message).await),
        }
    }
    let mut handle: StreamingHandle = match s
        .pool
        .open_streaming(s.sample_rate, 0, session.decoding.clone())
        .await
    {
        Ok(handle) => handle,
        Err(e) => {
            warn!(%e, "realtime open rejected");
            return Err(refuse(socket, format!("submit failed: {e}")).await);
        }
    };
    let rid = handle.request_id.clone();
    let mut emitted = Emitted::default();
    let mut metrics = SessionMetrics::new();
    info!(rid = %rid, resampling = session.pcm.is_resampling(), "realtime stream opened");

    // One block, so that every way the stream ends -- an early `?` included --
    // records the session's outcome below.
    let result: Result<(), SessionEnd> = async {
    if let Some(chunk) = pending_audio {
        feed(socket, &mut session, &handle, &chunk, &mut metrics, s.sample_rate).await?;
    }
    let mut inbound_done = already_committed;
    if inbound_done {
        let tail = session.pcm.flush().unwrap_or_default();
        let _ = handle.flush_last(tail).await;
    }

    loop {
        tokio::select! {
            ev = handle.events.next() => match ev {
                Some(Event::Partial { text, speech_events, .. }) => {
                    // Timed on the engine's partial, before the interim-results
                    // filter: the SLI is how fast the engine produced a
                    // transcript, not whether this client asked to see it.
                    metrics.partial();
                    for ev in speech_activity_events(speech_events) {
                        send_json(socket, ev).await?;
                    }
                    if session.interim_results {
                        if let Some(ev) = emitted.event(&text) {
                            send_json(socket, ev).await?;
                        }
                    }
                }
                Some(Event::Final { text, speech_events, endpoint_reason, finish_reason, .. }) => {
                    handle.finish();
                    for ev in speech_activity_events(speech_events) {
                        send_json(socket, ev).await?;
                    }
                    // A turn the endpointer closed is *committed* — the buffer
                    // became a conversation item without the client asking.
                    // A turn the audio closed was already committed by the
                    // client's own `input_audio_buffer.commit`, so re-announcing
                    // it would double-count the item.
                    if endpoint_reason.is_some() {
                        send_json(socket, json!({"type": "input_audio_buffer.committed"}))
                            .await?;
                    }
                    send_json(socket, completed_event(&text, finish_reason.as_deref())).await?;
                    info!(
                        rid = %rid,
                        transcript = %text,
                        endpoint = endpoint_reason.as_deref().unwrap_or("audio_end"),
                        finish_reason = finish_reason.as_deref().unwrap_or("stop"),
                        "realtime final"
                    );
                    break Ok(());
                }
                Some(Event::Error { code, message, .. }) => {
                    handle.finish();
                    let _ = send_json(socket, error_event(&message, &format!("{code:?}"))).await;
                    break Err(message);
                }
                Some(_) => {}
                None => {
                    let _ = send_json(socket, error_event("event stream closed", "server_error")).await;
                    break Err("event stream closed".into());
                }
            },
            msg = next_client_message(socket), if !inbound_done => match msg {
                Ok(ClientMessage::Audio(bytes)) => {
                    feed(socket, &mut session, &handle, &bytes, &mut metrics, s.sample_rate).await?
                }
                Ok(ClientMessage::Commit) => {
                    inbound_done = true;
                    // The resampler's tail rides out on the final chunk;
                    // dropping it cuts the last word.
                    let tail = session.pcm.flush().unwrap_or_else(|e| {
                        warn!(reason = %e, "resampler flush failed; dropping tail");
                        Bytes::new()
                    });
                    let _ = handle.flush_last(tail).await;
                }
                // A client that hangs up without committing gets its request
                // cancelled by `CancelOnDrop`, which is the right answer: there
                // is nothing to transcribe and nobody to send it to.
                Ok(ClientMessage::Configure(_)) => {
                    debug!("ignoring session.update after audio has started");
                }
                Ok(ClientMessage::Ignored) => {}
                Ok(ClientMessage::Invalid(message)) => {
                    break Err(reject_input(socket, message).await)
                }
                Err(end) => break Err(end),
            },
            // Rearmed every pass, so anything above -- a client message, or an
            // engine event -- counts as activity.
            _ = sleep_opt(idle) => {
                let limit = idle.expect("an idle arm fires only with a bound");
                break Err(end_idle(socket, limit, inbound_done).await);
            }
        }
    }
    }
    .await;
    metrics.finished(outcome_of(&result));
    result
}

/// Map engine speech-activity transitions onto OpenAI's realtime events.
///
/// The engine already names them `speech_started` / `speech_stopped` — the
/// kinds are OpenAI's, chosen there precisely so this is a prefix and not a
/// translation table that can drift.  `audio_start_ms` / `audio_end_ms` carry
/// the transition time in **audio** milliseconds, which is what the client can
/// seek to; wall clock would move with the uplink.
fn speech_activity_events(events: Option<Vec<oasr_wire::SpeechEvent>>) -> Vec<serde_json::Value> {
    let Some(events) = events else {
        return Vec::new();
    };
    events
        .into_iter()
        .filter_map(|e| {
            let ms = (e.time.max(0.0) * 1000.0).round() as i64;
            match e.kind.as_str() {
                "speech_started" => Some(json!({
                    "type": "input_audio_buffer.speech_started",
                    "audio_start_ms": ms,
                })),
                "speech_stopped" => Some(json!({
                    "type": "input_audio_buffer.speech_stopped",
                    "audio_end_ms": ms,
                })),
                _ => None,
            }
        })
        .collect()
}

/// Classify a session's end for the `outcome` label.
///
/// A realtime session that ends without a final transcript is almost always a
/// client that hung up, which is a cancellation rather than a server error —
/// and counting every browser tab close as an error would make the error-rate
/// panel useless on exactly the surface where disconnects are normal.
fn outcome_of(result: &Result<(), SessionEnd>) -> om::Outcome {
    match result {
        Ok(()) => om::Outcome::Ok,
        Err(_) => om::Outcome::Cancelled,
    }
}

async fn feed(
    socket: &mut WebSocket,
    session: &mut Session,
    handle: &StreamingHandle,
    chunk: &[u8],
    metrics: &mut SessionMetrics,
    sample_rate: u32,
) -> Result<(), SessionEnd> {
    let decoded = decode_or_reject(socket, session, chunk).await?;
    // A resampling stream can hold a chunk back inside the filter; feeding an
    // empty one would just cost the engine a step.
    if decoded.is_empty() {
        return Ok(());
    }
    // Counted on the *decoded* bytes, at the engine's rate: a client sending
    // 8 kHz µ-law and one sending 48 kHz f32 have wildly different byte counts
    // for the same second of speech, and RTFx has to be about the speech.
    metrics.audio(decoded.len(), sample_rate);
    if handle.push_chunk(decoded).await.is_err() {
        return Err(refuse(socket, "audio channel dropped".to_string()).await);
    }
    Ok(())
}

/// Offline engine: buffer the audio, submit on commit, stream the text back.
///
/// The constraint is on *audio in*, not on *text out* — the AR families emit a
/// partial per engine tick, which is the token-streaming UX a speech-LLM client
/// expects.  Identical to what the gRPC surface does for the same reason.
async fn buffered_session(
    s: AppState,
    socket: &mut WebSocket,
    mut session: Session,
    pending_audio: Option<Bytes>,
    already_committed: bool,
    idle: Option<Duration>,
) -> Result<(), SessionEnd> {
    let mut metrics = SessionMetrics::new();
    // One block, so that every way the session ends -- an early `?` included --
    // records its outcome below.
    let result: Result<(), SessionEnd> = async {
        let mut buffered = BytesMut::new();
        if let Some(chunk) = pending_audio {
            let decoded = decode_or_reject(socket, &mut session, &chunk).await?;
            metrics.audio(decoded.len(), s.sample_rate);
            buffered.extend_from_slice(&decoded);
        }
        let mut committed = already_committed;
        while !committed {
            match next_message_within(socket, idle).await? {
                ClientMessage::Audio(chunk) => {
                    let decoded = decode_or_reject(socket, &mut session, &chunk).await?;
                    metrics.audio(decoded.len(), s.sample_rate);
                    buffered.extend_from_slice(&decoded);
                    if let Some(cap) = s.max_audio_samples {
                        if buffered.len() / 4 > cap {
                            let msg = format!("audio exceeds the {cap}-sample limit");
                            let _ =
                                send_json(socket, error_event(&msg, "invalid_request_error")).await;
                            return Err(msg);
                        }
                    }
                }
                ClientMessage::Commit => committed = true,
                ClientMessage::Configure(_) => {
                    debug!("ignoring session.update after the session has started")
                }
                ClientMessage::Ignored => {}
                ClientMessage::Invalid(message) => return Err(reject_input(socket, message).await),
            }
        }
        match session.pcm.flush() {
            Ok(tail) => buffered.extend_from_slice(&tail),
            Err(e) => warn!(reason = %e, "resampler flush failed; dropping tail"),
        }
        if buffered.is_empty() {
            let msg = "no audio received before input_audio_buffer.commit";
            let _ = send_json(socket, error_event(msg, "invalid_request_error")).await;
            return Err(msg.into());
        }

        let mut handle: OfflineStreamHandle = match s
            .pool
            .submit_offline_streaming(
                buffered.freeze(),
                s.sample_rate,
                0,
                session.decoding.clone(),
            )
            .await
        {
            Ok(handle) => handle,
            Err(e) => {
                warn!(%e, "realtime (offline) submit rejected");
                return Err(refuse(socket, format!("submit failed: {e}")).await);
            }
        };
        let rid = handle.request_id.clone();
        let mut emitted = Emitted::default();

        loop {
            // The same bound after commit: an engine that stops producing events
            // for this request must not park the session indefinitely.
            let next = match idle {
                None => handle.events.next().await,
                Some(limit) => match tokio::time::timeout(limit, handle.events.next()).await {
                    Ok(ev) => ev,
                    Err(_) => break Err(end_idle(socket, limit, true).await),
                },
            };
            match next {
                Some(Event::Partial { text, .. }) => {
                    metrics.partial();
                    if session.interim_results {
                        if let Some(ev) = emitted.event(&text) {
                            send_json(socket, ev).await?;
                        }
                    }
                }
                Some(Event::Final {
                    text,
                    finish_reason,
                    ..
                }) => {
                    handle.finish();
                    send_json(socket, completed_event(&text, finish_reason.as_deref())).await?;
                    info!(
                        rid = %rid,
                        transcript = %text,
                        finish_reason = finish_reason.as_deref().unwrap_or("stop"),
                        "realtime final"
                    );
                    break Ok(());
                }
                Some(Event::Error { code, message, .. }) => {
                    handle.finish();
                    let _ = send_json(socket, error_event(&message, &format!("{code:?}"))).await;
                    break Err(message);
                }
                Some(_) => {}
                None => {
                    let _ =
                        send_json(socket, error_event("event stream closed", "server_error")).await;
                    break Err("event stream closed".into());
                }
            }
        }
    }
    .await;
    metrics.finished(outcome_of(&result));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_and_base64_audio_are_the_same_message() {
        let audio = [1u8, 2, 3, 4];
        let msg = classify_text(json!({
            "type": "input_audio_buffer.append",
            "audio": BASE64.encode(audio),
        }))
        .unwrap();
        match msg {
            ClientMessage::Audio(b) => assert_eq!(&b[..], &audio[..]),
            _ => panic!("expected audio"),
        }
    }

    #[test]
    fn commit_ends_the_utterance_under_either_spelling() {
        for t in ["input_audio_buffer.commit", "input_audio_buffer.end"] {
            assert!(matches!(
                classify_text(json!({"type": t})).unwrap(),
                ClientMessage::Commit
            ));
        }
    }

    /// Control messages a realtime *conversation* client sends by habit must
    /// not fail a transcription session.
    #[test]
    fn unknown_control_messages_are_ignored_not_fatal() {
        for t in ["response.create", "input_audio_buffer.clear", "nonsense"] {
            assert!(matches!(
                classify_text(json!({"type": t})).unwrap(),
                ClientMessage::Ignored
            ));
        }
    }

    #[test]
    fn session_update_parses_both_spellings_and_an_absent_body() {
        for t in ["session.update", "transcription_session.update"] {
            let msg = classify_text(json!({
                "type": t,
                "session": {"sample_rate": 8000, "encoding": "MULAW", "language": "fr-FR"},
            }))
            .unwrap();
            match msg {
                ClientMessage::Configure(u) => {
                    assert_eq!(u.sample_rate, Some(8000));
                    assert_eq!(u.encoding.as_deref(), Some("MULAW"));
                    assert_eq!(u.language.as_deref(), Some("fr-FR"));
                }
                _ => panic!("expected configure"),
            }
        }
        // No `session` object at all: defaults, not an error.
        assert!(matches!(
            classify_text(json!({"type": "session.update"})).unwrap(),
            ClientMessage::Configure(_)
        ));
    }

    /// Base64 that does not decode has to fail loudly: silently dropping the
    /// chunk would produce a transcript with a hole in it.
    #[test]
    fn invalid_base64_audio_fails_the_session() {
        let err = classify_text(json!({
            "type": "input_audio_buffer.append",
            "audio": "not base64!!",
        }))
        .unwrap_err();
        assert!(err.contains("base64"), "{err}");
    }

    #[test]
    fn events_use_the_openai_realtime_names() {
        let mut emitted = Emitted::default();
        assert_eq!(
            emitted.event("hi").unwrap()["type"],
            "conversation.item.input_audio_transcription.delta"
        );
        assert_eq!(
            completed_event("hi there", None)["type"],
            "conversation.item.input_audio_transcription.completed"
        );
        assert_eq!(completed_event("hi there", None)["transcript"], "hi there");
    }

    /// A transcript the engine cut short must say so: without it a stream whose
    /// encoder cache filled half-way through read as complete.  And a final that
    /// was not cut keeps OpenAI's shape, with no `finish_reason` key at all.
    #[test]
    fn the_completed_event_carries_the_finish_reason() {
        let cut = completed_event("the first half", Some("length"));
        assert_eq!(cut["finish_reason"], "length", "{cut}");
        assert_eq!(cut["transcript"], "the first half");

        let whole = completed_event("all of it", None);
        assert!(whole.get("finish_reason").is_none(), "{whole}");
    }

    /// The engine's partials are cumulative and the protocol's `delta` is an
    /// increment.  Forwarding the cumulative text as a delta makes a client
    /// that concatenates render every prefix again — "he", "hehe llo", …
    #[test]
    fn deltas_are_increments_of_the_cumulative_partials() {
        let mut emitted = Emitted::default();
        let ev = emitted.event("he").unwrap();
        assert_eq!(ev["delta"], "he");

        let ev = emitted.event("hello").unwrap();
        assert_eq!(ev["delta"], "llo", "only what the partial added");
        // Not the transcript so far as well: carried on every delta, that made
        // a session's traffic quadratic in its transcript.
        assert!(ev.get("text").is_none(), "{ev}");

        // An unchanged partial says nothing rather than sending an empty event.
        assert!(emitted.event("hello").is_none());
    }

    /// A frame-synchronous family can re-rank its beam, so a partial may
    /// *revise* rather than extend.  There is no increment to send; the event
    /// has to carry the corrected text or the client keeps the wrong words
    /// until the final.
    #[test]
    fn a_revised_partial_carries_the_corrected_text_with_an_empty_delta() {
        let mut emitted = Emitted::default();
        emitted.event("their").unwrap();
        let ev = emitted.event("there are").unwrap();
        assert_eq!(ev["delta"], "");
        assert_eq!(ev["text"], "there are");
        // And the next extension is relative to the corrected text.
        let ev = emitted.event("there are two").unwrap();
        assert_eq!(ev["delta"], " two");
        assert!(ev.get("text").is_none(), "{ev}");
        // A retraction is a revision too, down to nothing.
        let ev = emitted.event("there").unwrap();
        assert_eq!((&ev["delta"], &ev["text"]), (&json!(""), &json!("there")));
        let ev = emitted.event("").unwrap();
        assert_eq!(ev["text"], "");
    }
}
