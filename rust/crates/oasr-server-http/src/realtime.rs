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
//! OpenAI's realtime *transcription* session, so a client written against that
//! API needs a URL change and nothing else: LiveKit's and Pipecat's OpenAI
//! speech-to-text clients are the two this is checked against, message for
//! message.  A session is any number of turns on one socket.
//!
//! Two OASR additions, both strictly optional:
//!
//! * **binary frames** carry raw audio directly, skipping base64 (a third of
//!   the bytes, and no JSON parse of a multi-MiB string).  `input_audio_buffer.append`
//!   with base64 works identically for clients that cannot send binary.
//! * `session.update` also takes this server's own flat keys: `sample_rate`,
//!   `encoding`, `language`, `task`, `prompt`, `interim_results`.
//!
//! Client → server:
//!
//! | Message | Meaning |
//! |---|---|
//! | `{"type":"session.update","session":{…}}` | Configure, in OpenAI's nested shape (`audio.input.format`, `.transcription`, `.turn_detection`), its flat one (`input_audio_format`, `input_audio_transcription`) or this server's keys. A key that is not understood is refused, not ignored. Between turns it applies at once; during one, from the next. |
//! | `{"type":"input_audio_buffer.append","audio":"<base64>"}` | One audio chunk. The first of a turn opens it. |
//! | *binary frame* | One audio chunk (same thing, unwrapped). |
//! | `{"type":"input_audio_buffer.commit"}` | End of the turn. The session stays open for the next. |
//! | `{"type":"input_audio_buffer.clear"}` | Discard the turn in progress, and all audio not transcribed yet. |
//!
//! Server → client.  Every event carries an `event_id`, and every event about
//! a turn its `item_id`:
//!
//! | Message | Meaning |
//! |---|---|
//! | `{"type":"session.created","session":{…}}` | On connect: what the session is configured to before the client says anything. |
//! | `{"type":"session.updated","session":{…}}` | After each `session.update`: what is in effect now. |
//! | `{"type":"input_audio_buffer.speech_started"}` / `.speech_stopped` | With server-side turn detection: `audio_start_ms` / `audio_end_ms` from the start of the session. |
//! | `{"type":"input_audio_buffer.committed","item_id":…,"previous_item_id":…}` | The turn's audio is closed, by the client's commit or by the detector. |
//! | `{"type":"input_audio_buffer.cleared"}` | The answer to `clear`. |
//! | `{"type":"conversation.item.input_audio_transcription.delta","delta":"…"}` | Interim transcript: the increment. A partial that revises what was sent instead carries `"delta":""` and `"text"`, the whole transcript so far (an OASR extension), which replaces it. |
//! | `{"type":"conversation.item.input_audio_transcription.completed","transcript":"…"}` | The turn's final transcript. Carries `"finish_reason":"length"` (an OASR extension) when the engine stopped before the turn's audio did. |
//! | `{"type":"error","error":{…}}` | A failure, which ends the session -- except `code: "input_audio_buffer_commit_empty"`, the answer to a commit with no audio behind it. |
//!
//! A client that connects as OpenAI's do (`?intent=transcription`, or the
//! `OpenAI-Beta` header) starts from OpenAI's default format, 16-bit PCM at
//! 24 kHz, and with the header gets the beta event names
//! (`transcription_session.created` / `.updated`).  Any other starts from the
//! model's own rate.  Either way `session.created` says which.
//!
//! ## Both service modes
//!
//! A `streaming` engine consumes chunks as they arrive.  An `offline` engine
//! cannot (its decode families need the whole utterance), so the audio is
//! buffered and submitted on commit, and the *text* streams back — the same
//! trade the gRPC surface makes, and the reason a speech-LLM still feels
//! incremental here.
//!
//! ## Turns, and the pace of the audio
//!
//! The client ends a turn with a commit, or a streaming engine does: at a pause
//! (server-side turn detection, or a server started with `--vad-mode endpoint`),
//! or where its cache for the stream is full (`ModelInfo::max_stream_seconds`).
//! An engine ends one at a place in the audio, and a client that sends faster
//! than real time has sent more by then: a recording sent at once holds several
//! turns.  The session keeps what the engine has not read and opens the next
//! turn with it (`InputAudio`), so the turns are the same at any pace.
//!
//! A commit therefore lasts until the audio before it is used up, as one turn or
//! as several, each with its own `committed` and `completed`.  The messages
//! after it wait for that, so the `cleared` that answers a `clear` sent behind a
//! commit says that all of it has been transcribed.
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
//! One message is bounded too: 16 MiB, or 64 MiB in several frames.  A larger
//! one ends the session with an `error` event and a `1009 message too big` close.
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

use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::Response;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use bytes::Bytes;
use oasr_asr::{parse_encoding, AudioError, PcmEncoding, PcmStream, SourceEncoding};
use oasr_engine_client::handle::{OfflineStreamHandle, StreamingHandle};
use oasr_metrics as om;
use oasr_wire::{normalize_language, privacy, DecodingParams, Event};
use serde_json::{json, Value};
use tokio::sync::Semaphore;
use tokio_stream::StreamExt;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::{debug, info, info_span, warn, Instrument};

use crate::http_metrics::realtime_streaming;
use crate::input_audio::{InputAudio, Piece};
use crate::router::{AppState, ServiceMode};
use crate::websocket::{CapacityError, CloseCode, CloseFrame, Error, Message, Socket, Upgrade};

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
    axum::extract::RawQuery(query): axum::extract::RawQuery,
    headers: axum::http::HeaderMap,
    ws: Upgrade,
) -> Response {
    let dialect = Dialect::of(query.as_deref(), &headers);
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
    // A browser offers subprotocols -- it is how it presents an API key -- and
    // fails the connection unless the server picks one of them.
    ws.protocol("realtime")
        .on_upgrade(move |socket| async move {
            let _permit = permit;
            let _counted = counted;
            supervise(s, socket, limits, dialect).await;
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
async fn supervise(s: AppState, socket: Socket, limits: SessionLimits, dialect: Dialect) {
    let mut socket = Wire::new(socket);
    let ended = tokio::select! {
        ended = run_session(s, &mut socket, limits.idle, dialect) => {
            let close = match &ended {
                Err(message) if socket.ws.overrun() => Some(CloseFrame {
                    code: CloseCode::Size,
                    reason: message.clone().into(),
                }),
                _ => None,
            };
            let _ = socket.send(Message::Close(close)).await;
            ended
        }
        _ = limits.sessions.cut.cancelled() => {
            let message = "the server is shutting down";
            info!("realtime session cut at the shutdown deadline");
            let _ = send_json(&mut socket, error_event(message, "server_error")).await;
            let _ = socket
                .send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Away,
                    reason: message.into(),
                })))
                .await;
            Err(message.into())
        }
    };
    if let Err(e) = ended {
        debug!(reason = %e, "realtime session ended");
    }
    linger(&mut socket).await;
}

/// How long a closed session goes on reading what its client is still sending.
const CLOSE_LINGER: Duration = Duration::from_secs(2);

/// Finish the closing handshake: read what the client sends until its own
/// close arrives, or [`CLOSE_LINGER`] has passed.  Nothing can be read as a
/// message after one that was too large, so then it is until nothing comes.
///
/// A client that is told its session is over is usually in the middle of
/// sending audio.  Dropping the socket with those frames unread makes the
/// kernel reset the connection, and a reset discards what the client had not
/// read yet -- the error event that said why.  It saw a dropped network, which
/// is exactly what telling it was for.
async fn linger(socket: &mut Wire) {
    let drained = async {
        while let Some(Ok(message)) = socket.recv().await {
            if matches!(message, Message::Close(_)) {
                break;
            }
        }
    };
    let _ = tokio::time::timeout(CLOSE_LINGER, drained).await;
    if socket.ws.overrun() {
        socket.ws.discard(CLOSE_LINGER).await;
    }
}

/// The socket, and what every event sent on it is stamped with.
///
/// OpenAI's clients correlate by `event_id` and `item_id`; no event here used
/// to carry either.  The ids live with the socket so that every send -- the
/// error paths included -- gets one without having to ask for it.
struct Wire {
    ws: Socket,
    session_id: String,
    events: u64,
    items: u64,
}

impl Wire {
    fn new(ws: Socket) -> Self {
        static SESSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SESSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        Self {
            ws,
            session_id: format!("sess_{:016x}", salt.rotate_left(17) ^ n),
            events: 0,
            items: 0,
        }
    }

    async fn recv(&mut self) -> Option<Result<Message, Error>> {
        self.ws.recv().await
    }

    async fn send(&mut self, message: Message) -> Result<(), Error> {
        self.ws.send(message).await
    }

    fn next_item_id(&mut self) -> String {
        self.items += 1;
        format!("item_{}_{}", &self.session_id[5..], self.items)
    }
}

/// Which conventions a connection follows, decided when it connects.
///
/// An OpenAI client says so in its URL (`?intent=transcription`) or with the
/// `OpenAI-Beta` header.  It matters before the first message: such a client
/// may send audio ahead of its `session.update`, relying on OpenAI's default
/// format, 16-bit PCM at 24 kHz.  This server's own default is the model's
/// rate, and audio read at the wrong rate still decodes -- to a confident,
/// wrong transcript.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Dialect {
    /// Start from OpenAI's default audio format rather than the model's rate.
    openai_defaults: bool,
    /// Name the handshake events `transcription_session.*` (the beta API).
    beta_names: bool,
}

impl Dialect {
    pub(crate) fn of(query: Option<&str>, headers: &axum::http::HeaderMap) -> Self {
        let beta_names = headers.contains_key("openai-beta");
        let intent = query.is_some_and(|q| {
            q.split('&')
                .any(|pair| pair == "intent=transcription" || pair.starts_with("intent="))
        });
        Self {
            openai_defaults: intent || beta_names,
            beta_names,
        }
    }
}

/// OpenAI's default input format: 16-bit PCM, mono, 24 kHz.
const OPENAI_PCM_RATE: u32 = 24_000;
/// The rate of both G.711 formats.
const G711_RATE: u32 = 8_000;

/// Server-side turn detection, as OpenAI's `turn_detection` object.
///
/// Only `server_vad` is accepted.  `semantic_vad` decides a turn is over from
/// *what was said*, which needs a model trained to predict end-of-utterance;
/// there is no such head in this engine, and accepting the value would mean
/// doing acoustic detection under a name that promises otherwise.
///
/// `silence_duration_ms` is applied per session.  `threshold` and
/// `prefix_padding_ms` are engine-level here (`--vad-option`): they are
/// accepted, because every OpenAI client sends them, and the session object
/// sent back says what is in effect -- which is where the protocol puts the
/// answer to "what did the server actually configure".  They used to be
/// refused, and with them every session a stock LiveKit agent opens.
#[derive(Debug, Clone, PartialEq)]
struct TurnDetection {
    silence_duration_ms: Option<u32>,
}

/// What a session is configured to, across its turns.
#[derive(Debug, Clone, PartialEq)]
struct SessionConfig {
    encoding: PcmEncoding,
    source_rate: u32,
    language: Option<String>,
    task: Option<String>,
    prompt: Option<String>,
    interim_results: bool,
    turn_detection: Option<TurnDetection>,
}

/// A session that failed to configure -- reported to the client, then closed.
#[derive(Debug)]
struct SessionError {
    param: Option<String>,
    message: String,
}

impl SessionError {
    fn new(param: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            param: param.map(str::to_owned),
            message: message.into(),
        }
    }
}

/// Keys of a session object that say nothing this server acts on, and that a
/// client may send without being told so: what a session it was handed back
/// contains, and audio processing whose absence does not change what is asked.
const IGNORED_SESSION_KEYS: &[&str] = &[
    "id",
    "object",
    "expires_at",
    "client_secret",
    "modalities",
    "input_audio_noise_reduction",
    // Read back from the session this server describes.
    "model_sample_rate",
    "mode",
];

fn as_str<'a>(value: &'a Value, param: &str) -> Result<Option<&'a str>, SessionError> {
    match value {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(s.as_str())),
        other => Err(SessionError::new(
            Some(param),
            format!("{param} must be a string, not {other}"),
        )),
    }
}

fn as_object<'a>(
    value: &'a Value,
    param: &str,
) -> Result<Option<&'a serde_json::Map<String, Value>>, SessionError> {
    match value {
        Value::Null => Ok(None),
        Value::Object(map) => Ok(Some(map)),
        other => Err(SessionError::new(
            Some(param),
            format!("{param} must be an object, not {other}"),
        )),
    }
}

fn unknown_key(scope: &str, key: &str) -> SessionError {
    let param = if scope.is_empty() {
        key.to_owned()
    } else {
        format!("{scope}.{key}")
    };
    SessionError {
        message: format!(
            "{param:?} is not a session setting this server knows; it is refused rather \
             than ignored, because a setting that is dropped silently reads as one that \
             was applied"
        ),
        param: Some(param),
    }
}

impl SessionConfig {
    /// What a session starts from, before any `session.update`.
    fn initial(s: &AppState, dialect: Dialect) -> Self {
        Self {
            encoding: PcmEncoding::I16Le,
            source_rate: if dialect.openai_defaults {
                OPENAI_PCM_RATE
            } else {
                s.sample_rate
            },
            language: None,
            task: None,
            prompt: None,
            interim_results: true,
            turn_detection: None,
        }
    }

    /// This configuration with one `session.update` applied.
    ///
    /// Three spellings are read, and each key is either understood or
    /// refused: this server's own flat keys (`sample_rate`, `encoding`, ...),
    /// OpenAI's flat transcription session (`input_audio_format`,
    /// `input_audio_transcription`), and OpenAI's nested one
    /// (`audio.input.format`, `.transcription`, `.turn_detection`).  The struct
    /// this replaces ignored every key it did not know, so the nested shape was
    /// accepted whole and none of it applied: 24 kHz audio read at 16 kHz.
    fn apply(&self, s: &AppState, session: &Value) -> Result<Self, SessionError> {
        let mut next = self.clone();
        let Some(map) = as_object(session, "session")? else {
            return Ok(next);
        };
        for (key, value) in map {
            match key.as_str() {
                // ---- this server's own keys ----
                "sample_rate" => {
                    let rate = value
                        .as_u64()
                        .and_then(|r| u32::try_from(r).ok())
                        .ok_or_else(|| {
                            SessionError::new(Some("sample_rate"), "sample_rate must be an integer")
                        })?;
                    next.source_rate = rate;
                }
                "encoding" => {
                    if let Some(name) = as_str(value, "encoding")? {
                        next.encoding = pcm_encoding(name, "encoding")?;
                    }
                }
                "language" => next.set_language(as_str(value, "language")?, "language")?,
                "task" => {
                    next.task = as_str(value, "task")?
                        .map(str::trim)
                        .filter(|t| !t.is_empty())
                        .map(str::to_ascii_lowercase)
                }
                "prompt" => next.prompt = as_str(value, "prompt")?.map(str::to_owned),
                "interim_results" => {
                    next.interim_results = value.as_bool().ok_or_else(|| {
                        SessionError::new(
                            Some("interim_results"),
                            "interim_results must be a boolean",
                        )
                    })?
                }
                "model" => check_model(s, as_str(value, "model")?, "model")?,
                "turn_detection" => next.turn_detection = turn_detection(value, "turn_detection")?,
                // ---- OpenAI, flat ----
                "input_audio_format" => {
                    if let Some(name) = as_str(value, "input_audio_format")? {
                        (next.encoding, next.source_rate) = match name {
                            "pcm16" => (PcmEncoding::I16Le, OPENAI_PCM_RATE),
                            "g711_ulaw" => (PcmEncoding::MuLaw, G711_RATE),
                            "g711_alaw" => (PcmEncoding::ALaw, G711_RATE),
                            other => {
                                return Err(SessionError::new(
                                    Some("input_audio_format"),
                                    format!(
                                        "{other:?} is not an input format; use \"pcm16\" (24 kHz), \
                                         \"g711_ulaw\" or \"g711_alaw\" (8 kHz)"
                                    ),
                                ))
                            }
                        };
                    }
                }
                "input_audio_transcription" => {
                    next.set_transcription(s, value, "input_audio_transcription")?
                }
                "include" => refuse_include(value)?,
                // ---- OpenAI, nested ----
                "type" => match as_str(value, "type")? {
                    None | Some("transcription") => {}
                    Some(other) => {
                        return Err(SessionError::new(
                            Some("type"),
                            format!(
                                "a {other:?} session is not available; this server runs \
                                 transcription sessions only"
                            ),
                        ))
                    }
                },
                "audio" => next.set_audio(s, value)?,
                other if IGNORED_SESSION_KEYS.contains(&other) => {}
                other => return Err(unknown_key("", other)),
            }
        }
        next.check(s)?;
        Ok(next)
    }

    fn set_language(&mut self, tag: Option<&str>, param: &str) -> Result<(), SessionError> {
        self.language = match tag.map(str::trim).filter(|t| !t.is_empty()) {
            None => None,
            Some(tag) => Some(normalize_language(tag).ok_or_else(|| {
                SessionError::new(Some(param), format!("{tag:?} is not a language tag"))
            })?),
        };
        Ok(())
    }

    /// `audio.input` of the nested shape.
    fn set_audio(&mut self, s: &AppState, value: &Value) -> Result<(), SessionError> {
        let Some(audio) = as_object(value, "audio")? else {
            return Ok(());
        };
        for (key, value) in audio {
            match key.as_str() {
                "input" => {
                    let Some(input) = as_object(value, "audio.input")? else {
                        continue;
                    };
                    for (key, value) in input {
                        match key.as_str() {
                            "format" => self.set_format(value)?,
                            "transcription" => {
                                self.set_transcription(s, value, "audio.input.transcription")?
                            }
                            "turn_detection" => {
                                self.turn_detection =
                                    turn_detection(value, "audio.input.turn_detection")?
                            }
                            "noise_reduction" => {}
                            other => return Err(unknown_key("audio.input", other)),
                        }
                    }
                }
                // A transcription session produces no audio; a client that
                // describes the output it will not get is not asking for anything.
                "output" => {}
                other => return Err(unknown_key("audio", other)),
            }
        }
        Ok(())
    }

    /// `audio.input.format`: `{"type": "audio/pcm", "rate": 24000}` and the two
    /// G.711 types, which carry their rate in their name.
    fn set_format(&mut self, value: &Value) -> Result<(), SessionError> {
        const PARAM: &str = "audio.input.format";
        let Some(format) = as_object(value, PARAM)? else {
            return Ok(());
        };
        let kind = format
            .get("type")
            .map_or(Ok(None), |v| as_str(v, "audio.input.format.type"))?;
        let rate =
            match format.get("rate") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_u64().and_then(|r| u32::try_from(r).ok()).ok_or_else(
                    || {
                        SessionError::new(
                            Some("audio.input.format.rate"),
                            "rate must be an integer",
                        )
                    },
                )?),
            };
        if let Some(other) = format
            .keys()
            .find(|k| !matches!(k.as_str(), "type" | "rate"))
        {
            return Err(unknown_key(PARAM, other));
        }
        (self.encoding, self.source_rate) = match kind {
            None | Some("audio/pcm") => (PcmEncoding::I16Le, rate.unwrap_or(OPENAI_PCM_RATE)),
            Some("audio/pcmu") => (PcmEncoding::MuLaw, rate.unwrap_or(G711_RATE)),
            Some("audio/pcma") => (PcmEncoding::ALaw, rate.unwrap_or(G711_RATE)),
            Some(other) => {
                return Err(SessionError::new(
                    Some("audio.input.format.type"),
                    format!(
                        "{other:?} is not an input format; use \"audio/pcm\", \"audio/pcmu\" \
                         or \"audio/pcma\""
                    ),
                ))
            }
        };
        Ok(())
    }

    /// The transcription object of either OpenAI shape.
    fn set_transcription(
        &mut self,
        s: &AppState,
        value: &Value,
        param: &str,
    ) -> Result<(), SessionError> {
        let Some(transcription) = as_object(value, param)? else {
            return Ok(());
        };
        for (key, value) in transcription {
            let name = format!("{param}.{key}");
            match key.as_str() {
                "model" => check_model(s, as_str(value, &name)?, &name)?,
                "language" => self.set_language(as_str(value, &name)?, &name)?,
                "prompt" => self.prompt = as_str(value, &name)?.map(str::to_owned),
                // One language is a language; several are a choice this engine
                // cannot be given, and taking the first would be a guess.
                "languages" => {
                    match value.as_array().map(Vec::as_slice) {
                        None if value.is_null() => {}
                        Some([]) => {}
                        Some([only]) => self.set_language(as_str(only, &name)?, &name)?,
                        _ => return Err(SessionError::new(
                            Some(&name),
                            "this server takes one language per session, not a list of candidates",
                        )),
                    }
                }
                // Biasing toward keywords is not something any decode family
                // here does: an empty list asks for nothing, a full one is refused.
                "keywords" => match value.as_array() {
                    None if value.is_null() => {}
                    Some(list) if list.is_empty() => {}
                    _ => {
                        return Err(SessionError::new(
                            Some(&name),
                            "keyword biasing is not available on this server",
                        ))
                    }
                },
                // A latency preference; nothing here trades latency for it.
                "delay" => {}
                other => return Err(unknown_key(param, other)),
            }
        }
        Ok(())
    }

    /// Whatever the keys said, together: a rate the resampler takes, options
    /// the engine validates, and a turn detector this engine can run.
    fn check(&self, s: &AppState) -> Result<(), SessionError> {
        self.pcm(s)?;
        self.decoding()?;
        if self.turn_detection.is_some() && s.service_mode == ServiceMode::Offline {
            return Err(SessionError::new(
                Some("turn_detection"),
                "this server runs an offline engine, which transcribes a turn when it is \
                 committed: send \"turn_detection\": null and input_audio_buffer.commit. \
                 Server-side turn detection needs a checkpoint that can stream",
            ));
        }
        Ok(())
    }

    /// A fresh decoder for one turn's audio.  Built per turn: the resampler
    /// carries filter state, and a turn starts from silence.
    fn pcm(&self, s: &AppState) -> Result<PcmStream, SessionError> {
        PcmStream::new(self.encoding, self.source_rate, s.sample_rate)
            .map_err(|e| SessionError::new(Some("sample_rate"), e.to_string()))
    }

    fn decoding(&self) -> Result<Option<DecodingParams>, SessionError> {
        let turn = self.turn_detection.as_ref();
        DecodingParams {
            n_best: None,
            max_new_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            prompt: self.prompt.clone().filter(|p| !p.is_empty()),
            task: self.task.clone(),
            language: self.language.clone(),
            // A realtime session has no place to put word timings: the transcript
            // arrives as deltas, and the alignment (where a family has one) is a
            // property of the finished utterance.
            word_timestamps: None,
            // Server-side turn detection, in OpenAI's own shape: `turn_detection`
            // absent or null keeps the session on manual `input_audio_buffer.commit`.
            single_utterance: turn.map(|_| true),
            vad_events: turn.map(|_| true),
            endpoint_silence_ms: turn.and_then(|t| t.silence_duration_ms),
        }
        .validated()
        .map_err(|msg| SessionError::new(None, msg))
    }

    /// The session object of `session.created` and `session.updated`: what is
    /// in effect, in OpenAI's nested shape, its flat one, and this server's own
    /// keys -- so a client of any of the three finds the fields it reads.
    fn describe(&self, s: &AppState, session_id: &str) -> Value {
        let (format, flat_format) = match self.encoding {
            PcmEncoding::I16Le => (
                json!({"type": "audio/pcm", "rate": self.source_rate}),
                "pcm16",
            ),
            PcmEncoding::MuLaw => (json!({"type": "audio/pcmu"}), "g711_ulaw"),
            PcmEncoding::ALaw => (json!({"type": "audio/pcma"}), "g711_alaw"),
            PcmEncoding::F32Le => (
                json!({"type": "audio/pcm-f32le", "rate": self.source_rate}),
                "pcm_f32le",
            ),
        };
        let encoding = match self.encoding {
            PcmEncoding::I16Le => "LINEAR16",
            PcmEncoding::F32Le => "LINEAR32F",
            PcmEncoding::MuLaw => "MULAW",
            PcmEncoding::ALaw => "ALAW",
        };
        let transcription = json!({
            "model": s.model_id,
            "language": self.language,
            "prompt": self.prompt,
        });
        // Only what is applied per session: the detector's own threshold and
        // padding are the engine's, whatever the client sent.
        let turn_detection = self
            .turn_detection
            .as_ref()
            .map(|t| json!({"type": "server_vad", "silence_duration_ms": t.silence_duration_ms}));
        json!({
            "id": session_id,
            "object": "realtime.transcription_session",
            "type": "transcription",
            "model": s.model_id,
            "audio": {"input": {
                "format": format,
                "transcription": transcription,
                "turn_detection": turn_detection,
                "noise_reduction": Value::Null,
            }},
            "input_audio_format": flat_format,
            "input_audio_transcription": transcription,
            "turn_detection": turn_detection,
            "sample_rate": self.source_rate,
            "encoding": encoding,
            "model_sample_rate": s.sample_rate,
            "interim_results": self.interim_results,
            "language": self.language,
            "task": self.task,
            "mode": match s.service_mode {
                ServiceMode::Streaming => "streaming",
                ServiceMode::Offline => "offline",
            },
        })
    }
}

/// A headerless PCM encoding, by the name the REST surface uses.
fn pcm_encoding(name: &str, param: &str) -> Result<PcmEncoding, SessionError> {
    // A container header arrives once, at the front of a stream whose chunks
    // are decoded independently -- so, as on the gRPC surface, the realtime
    // session takes headerless PCM only.
    match parse_encoding(name) {
        Ok((SourceEncoding::Pcm(p), _)) => Ok(p),
        Ok((SourceEncoding::Container, _)) => Err(SessionError::new(
            Some(param),
            format!(
                "{name} is a container; a realtime session takes headerless \
                 PCM (LINEAR16, LINEAR32F, MULAW, ALAW). Post containers to \
                 /v1/audio/transcriptions."
            ),
        )),
        Err(e) => Err(SessionError::new(Some(param), e.to_string())),
    }
}

fn check_model(s: &AppState, model: Option<&str>, param: &str) -> Result<(), SessionError> {
    match model {
        Some(model) if !s.serves_model(model) => Err(SessionError::new(
            Some(param),
            format!("the model {model:?} does not exist on this server"),
        )),
        _ => Ok(()),
    }
}

/// `include` asks for more in each event (log-probabilities).  Nothing here
/// produces it, and dropping the request would leave a client waiting for
/// fields that never come: refused, as the upload routes refuse it.
fn refuse_include(value: &Value) -> Result<(), SessionError> {
    match value.as_array() {
        None if value.is_null() => Ok(()),
        Some(list) if list.is_empty() => Ok(()),
        _ => Err(SessionError::new(
            Some("include"),
            "include is not supported: this server has no additional fields to add to its events",
        )),
    }
}

fn turn_detection(value: &Value, param: &str) -> Result<Option<TurnDetection>, SessionError> {
    let Some(turn) = as_object(value, param)? else {
        return Ok(None);
    };
    let mut silence_duration_ms = None;
    for (key, value) in turn {
        let name = format!("{param}.{key}");
        match key.as_str() {
            "type" => match as_str(value, &name)? {
                None | Some("server_vad") => {}
                Some(other) => {
                    return Err(SessionError::new(
                        Some(&name),
                        format!(
                            "{other:?} is not supported; this engine detects turns \
                             acoustically, so only \"server_vad\" is available"
                        ),
                    ))
                }
            },
            "silence_duration_ms" => {
                silence_duration_ms = match value {
                    Value::Null => None,
                    v => Some(
                        v.as_u64()
                            .and_then(|ms| u32::try_from(ms).ok())
                            .ok_or_else(|| {
                                SessionError::new(
                                    Some(&name),
                                    "silence_duration_ms must be an integer",
                                )
                            })?,
                    ),
                }
            }
            // The engine's own, or about a response a transcription session
            // never makes: accepted, and absent from the session sent back.
            "threshold" | "prefix_padding_ms" | "create_response" | "interrupt_response"
            | "idle_timeout_ms" => {}
            other => return Err(unknown_key(param, other)),
        }
    }
    Ok(Some(TurnDetection {
        silence_duration_ms,
    }))
}

/// Per-turn metric state for the streaming SLIs.
///
/// Time to first partial is measured from the **first audio**, not from the
/// socket upgrade. A client may hold an open realtime socket for minutes before
/// it starts speaking, and timing from the upgrade would report that silence as
/// latency — a p99 that tracks user behaviour instead of server behaviour, and
/// moves when nothing about the server has changed.
struct SessionMetrics {
    /// When the turn opened, which takes audio: the client's, or what the last
    /// turn left unread.
    started: Instant,
    /// When the session last sent audio: what its next final is timed from.
    last_audio_at: Option<Instant>,
    partial_recorded: bool,
}

impl SessionMetrics {
    /// For a turn that is opening, with its first audio.
    fn new() -> Self {
        let now = Instant::now();
        Self {
            started: now,
            last_audio_at: Some(now),
            partial_recorded: false,
        }
    }

    /// Note more of the turn's audio arriving from the client.
    fn audio(&mut self) {
        self.last_audio_at = Some(Instant::now());
    }

    /// Record TTFP, once, on the turn's first partial.
    fn partial(&mut self) {
        if !self.partial_recorded {
            self.partial_recorded = true;
            realtime_streaming().first_partial(self.started.elapsed());
        }
    }

    /// Record a final transcript: how long after the audio it is of.  Taken,
    /// so a turn that ends without new audio is not timed from an older one.
    fn final_transcript(&mut self) {
        if let Some(last) = self.last_audio_at.take() {
            realtime_streaming().final_transcript(last.elapsed());
        }
    }

    /// Record how the turn ended, and the audio it took.
    fn finished(&self, outcome: om::Outcome, audio_seconds: f64) {
        realtime_streaming().audio_duration(audio_seconds);
        realtime_streaming().finished(outcome, self.started.elapsed());
    }
}

/// Anything that ends a session; only reported at DEBUG, since a client
/// hanging up mid-stream is the normal case.
type SessionEnd = String;

/// One utterance: what its events are filed under.
struct Turn {
    item_id: String,
    previous_item_id: Option<String>,
    /// Where in the session's audio the turn begins, in milliseconds: the
    /// engine times each turn from zero, the protocol from the session's first
    /// sample.
    audio_offset_ms: i64,
}

impl Turn {
    fn committed(&self) -> Value {
        json!({
            "type": "input_audio_buffer.committed",
            "previous_item_id": self.previous_item_id,
            "item_id": self.item_id,
        })
    }
}

/// How a turn ended, when the session goes on.
enum TurnEnd {
    /// Transcribed: a `completed` event was sent.
    Completed,
    /// Discarded by `input_audio_buffer.clear`.
    Cleared,
}

/// One session: any number of turns on one socket.
///
/// It used to be one.  The socket closed after the first final transcript, so
/// a voice agent -- which holds one connection for a conversation -- got its
/// first utterance and nothing after it.
async fn run_session(
    s: AppState,
    socket: &mut Wire,
    idle: Option<Duration>,
    dialect: Dialect,
) -> Result<(), SessionEnd> {
    // Counted as open (`oasr_sessions_active`) for the life of the socket, not
    // of a turn: a session holds its place while its caller says nothing.
    let _open = realtime_streaming().session();
    let mut config = SessionConfig::initial(&s, dialect);
    // On connect, before the client has said anything: OpenAI's clients wait
    // for it, and it says what audio the session will take if they send none
    // of their own configuration.
    let created = if dialect.beta_names {
        "transcription_session.created"
    } else {
        "session.created"
    };
    let session = config.describe(&s, &socket.session_id);
    send_json(socket, json!({"type": created, "session": session})).await?;

    let span = info_span!("ws.realtime");
    let mut previous_item_id: Option<String> = None;
    let mut input = InputAudio::new(s.sample_rate);
    loop {
        // Between turns nothing is open in the engine.  The next turn opens on
        // what the last one left unread, if that is enough to be one, and
        // otherwise on the client's next audio.
        while !input.opens_turn() {
            match next_message_within(socket, idle).await? {
                ClientMessage::Audio(chunk) => {
                    take_in(socket, &config, &mut input, &chunk).await?;
                    break;
                }
                ClientMessage::Configure { session, beta_name } => {
                    reconfigure(&s, socket, &mut config, &session, beta_name).await?;
                }
                // Nothing to commit, or next to it.  OpenAI answers this with an
                // error a client can tell from a failure, and so does this: a
                // client that commits at the end of its input, after server-side
                // detection has already closed the last turn, sends exactly this
                // and expects exactly that.
                ClientMessage::Commit { event_id } => {
                    input.commit();
                    if !input.opens_turn() {
                        input.clear();
                        send_json(socket, commit_empty_event(event_id.as_deref())).await?;
                    }
                }
                ClientMessage::Clear => {
                    input.clear();
                    send_json(socket, json!({"type": "input_audio_buffer.cleared"})).await?;
                }
                ClientMessage::Ignored => {}
                ClientMessage::Invalid(message) => return Err(reject_input(socket, message).await),
            }
        }
        let turn = Turn {
            item_id: socket.next_item_id(),
            previous_item_id: previous_item_id.clone(),
            audio_offset_ms: input.position_ms(),
        };
        let ended = match s.service_mode {
            ServiceMode::Streaming => {
                chunked_turn(&s, socket, &mut config, &turn, &mut input, idle)
                    .instrument(span.clone())
                    .await?
            }
            ServiceMode::Offline => {
                buffered_turn(&s, socket, &mut config, &turn, &mut input, idle)
                    .instrument(span.clone())
                    .await?
            }
        };
        if let TurnEnd::Completed = ended {
            previous_item_id = Some(turn.item_id);
        }
    }
}

/// Apply a `session.update`, and say what is now in effect.  An update that
/// cannot be applied ends the session: going on with the configuration the
/// client did not ask for is how audio comes to be read at the wrong rate.
async fn reconfigure(
    s: &AppState,
    socket: &mut Wire,
    config: &mut SessionConfig,
    session: &Value,
    beta_name: bool,
) -> Result<(), SessionEnd> {
    match config.apply(s, session) {
        Ok(next) => {
            *config = next;
            let updated = if beta_name {
                "transcription_session.updated"
            } else {
                "session.updated"
            };
            let session = config.describe(s, &socket.session_id);
            send_json(socket, json!({"type": updated, "session": session})).await
        }
        Err(e) => {
            let event = json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": Value::Null,
                    "param": e.param,
                    "message": e.message,
                }
            });
            let _ = send_json(socket, event).await;
            Err(e.message)
        }
    }
}

/// A `session.update` that arrives while a turn is open.  It takes effect at
/// the next turn -- except for the audio format, which cannot change under
/// audio the engine has already been given at the old one.
async fn reconfigure_mid_turn(
    s: &AppState,
    socket: &mut Wire,
    config: &mut SessionConfig,
    session: &Value,
    beta_name: bool,
) -> Result<(), SessionEnd> {
    // Looked at before anything is said: a client is not told its session was
    // updated and then that it was not.
    if let Ok(next) = config.apply(s, session) {
        if (next.encoding, next.source_rate) != (config.encoding, config.source_rate) {
            let message = "the audio format cannot change while a turn is open: commit or \
                           clear the buffered audio first"
                .to_string();
            let _ = send_json(socket, error_event(&message, "invalid_request_error")).await;
            return Err(message);
        }
    }
    reconfigure(s, socket, config, session, beta_name).await
}

/// One inbound message, already classified.
#[derive(Debug)]
enum ClientMessage {
    /// `session.update`, or `transcription_session.update` (`beta_name`).
    Configure {
        session: Value,
        beta_name: bool,
    },
    Audio(Bytes),
    /// End of the turn.  `event_id` is the client's own, echoed in the error
    /// that answers a commit with nothing to commit.
    Commit {
        event_id: Option<String>,
    },
    /// Discard the audio of the turn in progress.
    Clear,
    /// A ping, an empty frame, or a control message this server does not act
    /// on — read and dropped.
    Ignored,
    /// A message that cannot be used: malformed JSON, invalid base64 audio, a
    /// `session.update` that does not parse, more than one message may hold.
    /// The session ends on it, and the consumer tells the client why
    /// ([`reject_input`]).  Returned as a message rather than an `Err`, because
    /// `Err` means the socket is gone and there is nobody to tell -- which is
    /// how these used to end the session without a word, indistinguishable from
    /// a dropped network.
    Invalid(String),
}

/// The next client message.  `Err` only when the socket itself is gone.
async fn next_client_message(socket: &mut Wire) -> Result<ClientMessage, SessionEnd> {
    loop {
        let msg = match socket.recv().await {
            Some(Ok(msg)) => msg,
            Some(Err(Error::Capacity(CapacityError::MessageTooLong { size, max_size }))) => {
                return Ok(ClientMessage::Invalid(format!(
                    "message of {size} bytes exceeds the {max_size}-byte limit; send the audio \
                     in smaller messages"
                )))
            }
            Some(Err(e)) => return Err(format!("websocket receive: {e}")),
            None => return Err("client closed the socket".into()),
        };
        return Ok(match msg {
            // The fast path: audio as it comes off the wire.
            Message::Binary(b) if !b.is_empty() => ClientMessage::Audio(Bytes::from(b)),
            Message::Binary(_) => ClientMessage::Ignored,
            Message::Text(t) => match serde_json::from_str::<Value>(&t) {
                Ok(v) => classify_text(v).unwrap_or_else(ClientMessage::Invalid),
                Err(e) => ClientMessage::Invalid(format!("malformed JSON message: {e}")),
            },
            Message::Close(_) => return Err("client closed the socket".into()),
            Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
        });
    }
}

/// [`next_client_message`], ending the session if none arrives within `idle`.
async fn next_message_within(
    socket: &mut Wire,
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
async fn end_idle(socket: &mut Wire, limit: Duration, committed: bool) -> SessionEnd {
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
async fn refuse(socket: &mut Wire, message: String) -> SessionEnd {
    let _ = send_json(socket, error_event(&message, "server_error")).await;
    message
}

/// Report a client message the session cannot use, then end the session on it.
async fn reject_input(socket: &mut Wire, message: String) -> SessionEnd {
    debug!(reason = %message, "realtime session ended on a client error");
    let _ = send_json(socket, error_event(&message, "invalid_request_error")).await;
    message
}

/// Decode one inbound chunk and hold it, or tell the client why it could not
/// be.  A chunk that is not a whole number of samples is the client's error; a
/// resampler failure is ours.
async fn take_in(
    socket: &mut Wire,
    config: &SessionConfig,
    input: &mut InputAudio,
    chunk: &[u8],
) -> Result<(), SessionEnd> {
    let e = match input.append(chunk, config.encoding, config.source_rate) {
        // Counted on the *decoded* audio, at the engine's rate: a client sending
        // 8 kHz µ-law and one sending 48 kHz f32 have wildly different byte
        // counts for the same second of speech, and RTFx has to be about the
        // speech.
        Ok(seconds) => {
            realtime_streaming().audio_ingested(seconds);
            return Ok(());
        }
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
    sleep_until_opt(d.map(|d| tokio::time::Instant::now() + d)).await
}

/// [`sleep_opt`] to a time rather than for one.
async fn sleep_until_opt(at: Option<tokio::time::Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending::<()>().await,
    }
}

fn classify_text(v: Value) -> Result<ClientMessage, SessionEnd> {
    let kind = v.get("type").and_then(Value::as_str).unwrap_or_default();
    match kind {
        "session.update" | "transcription_session.update" => Ok(ClientMessage::Configure {
            session: v.get("session").cloned().unwrap_or(Value::Null),
            beta_name: kind == "transcription_session.update",
        }),
        "input_audio_buffer.append" => {
            let b64 = v.get("audio").and_then(Value::as_str).unwrap_or_default();
            let bytes = BASE64
                .decode(b64)
                .map_err(|e| format!("input_audio_buffer.append carries invalid base64: {e}"))?;
            Ok(ClientMessage::Audio(Bytes::from(bytes)))
        }
        "input_audio_buffer.commit" | "input_audio_buffer.end" => Ok(ClientMessage::Commit {
            event_id: v.get("event_id").and_then(Value::as_str).map(str::to_owned),
        }),
        "input_audio_buffer.clear" => Ok(ClientMessage::Clear),
        // `response.create`, … — accepted and ignored on purpose: they have no
        // meaning for a transcription-only session, and erroring would break
        // clients that send them by habit.
        _ => Ok(ClientMessage::Ignored),
    }
}

/// Send one event, stamped with the next `event_id` of its session.
async fn send_json(socket: &mut Wire, mut value: Value) -> Result<(), SessionEnd> {
    if let Value::Object(event) = &mut value {
        socket.events += 1;
        let id = format!("event_{}_{}", &socket.session_id[5..], socket.events);
        // A reply that already names an event -- the client's own, in an error
        // about it -- keeps that inside `error`; this is the event's own id.
        event.entry("event_id").or_insert(Value::from(id));
    }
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
    fn event(&mut self, partial: &str, item_id: &str) -> Option<Value> {
        let event = match partial.strip_prefix(self.0.as_str()) {
            Some("") => return None,
            Some(suffix) => json!({
                "type": "conversation.item.input_audio_transcription.delta",
                "item_id": item_id,
                "content_index": 0,
                "delta": suffix,
            }),
            None => json!({
                "type": "conversation.item.input_audio_transcription.delta",
                "item_id": item_id,
                "content_index": 0,
                "delta": "",
                "text": partial,
            }),
        };
        self.0 = partial.to_string();
        Some(event)
    }
}

/// The final transcript of one turn, with the engine's `finish_reason` when it
/// set one.
///
/// `"length"` says the engine stopped before the turn's audio did: the
/// streaming encoder's cache filled, and the rest of the audio is the next turn,
/// or a CTC beam hit its token capacity or an AED/LLM `max_new_tokens`, and the
/// rest is missing.  Dropped here, a transcript with its end cut off read as
/// complete.  An OASR extension, like `text` on a revising delta, and absent
/// rather than `null` when unset, so the event is OpenAI's shape unless there is
/// something to say.  A request the engine *failed* is not a `completed` event at
/// all: see [`engine_failure_message`].
fn completed_event(text: &str, finish_reason: Option<&str>, item_id: &str) -> Value {
    let mut event = json!({
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": item_id,
        "content_index": 0,
        "transcript": text,
    });
    if let Some(reason) = finish_reason {
        event["finish_reason"] = Value::from(reason);
    }
    event
}

fn error_event(message: &str, kind: &str) -> Value {
    json!({
        "type": "error",
        "error": {"type": kind, "code": Value::Null, "param": Value::Null, "message": message},
    })
}

/// The answer to a commit with no audio behind it: an error, in OpenAI's
/// words and with its code, that leaves the session open.  `event_id` is the
/// client's, so it can tell which of its commits this is about.
fn commit_empty_event(event_id: Option<&str>) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": "input_audio_buffer_commit_empty",
            "param": Value::Null,
            "message": "Error committing input audio buffer: the buffer is empty.",
            "event_id": event_id,
        },
    })
}

/// What a session is told when the engine failed its request.
///
/// The engine answers a request it failed with a terminal output rather than
/// an error (`docs/engine.md` § Failure isolation): an empty transcript whose
/// `finish_reason` is `"error"`.  Sent on as a `completed` event that is a
/// session that succeeded with nothing said -- and after a device fault it is
/// what every session got.
fn engine_failure_message(rid: &str, finish_reason: Option<&str>) -> Option<String> {
    (finish_reason == Some("error"))
        .then(|| format!("the engine failed request {rid}; the server log has the cause"))
}

/// One turn on a streaming engine: feed chunks as they arrive, forward events
/// as they come, until the turn's final transcript.
///
/// The client ends it with a commit, or the engine does: at the end of an
/// utterance, or with its cache full.  What the engine had not read by then
/// stays in `input`, for the next turn.
async fn chunked_turn(
    s: &AppState,
    socket: &mut Wire,
    config: &mut SessionConfig,
    turn: &Turn,
    input: &mut InputAudio,
    idle: Option<Duration>,
) -> Result<TurnEnd, SessionEnd> {
    // What this turn runs with, whatever a `session.update` during it changes
    // for the next one.
    let interim_results = config.interim_results;
    // What of the turn the engine reads before it may end it by itself: it does
    // at any pause, or where its cache for the stream is full.
    let may_end_after = if config.turn_detection.is_some() || s.model.ends_streams() {
        Some(0.0)
    } else {
        s.model.max_stream_seconds
    };
    let decoding = config.decoding().map_err(|e| e.message)?;
    // The engine stream opens at a turn's first audio, not at the handshake: a
    // client that configured and went quiet used to hold an engine slot for as
    // long as it kept the socket, and enough of them held every slot.
    let mut handle: StreamingHandle = match s.pool.open_streaming(s.sample_rate, 0, decoding).await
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
    let resampling = config.source_rate != s.sample_rate;
    info!(rid = %rid, item = %turn.item_id, resampling, "realtime turn opened");

    // One block, so that every way the turn ends -- an early `?` included --
    // records its outcome below.
    let result: Result<TurnEnd, SessionEnd> = async {
        input.begin_turn(may_end_after);
        let mut committed = false;
        loop {
            feed(socket, &handle, input).await?;
            // A commit is of everything sent before it, so a turn that opens on
            // what an earlier one left of that is committed from the start.
            if input.is_committed() && !committed {
                committed = true;
                send_json(socket, turn.committed()).await?;
            }
            tokio::select! {
                ev = handle.events.next() => match ev {
                    Some(Event::Partial { text, speech_events, audio_read_s, .. }) => {
                        if let Some(seconds) = audio_read_s {
                            input.read_to(seconds);
                        }
                        // Timed on the engine's partial, before the interim-results
                        // filter: the SLI is how fast the engine produced a
                        // transcript, not whether this client asked to see it.
                        metrics.partial();
                        for ev in speech_activity_events(speech_events, turn) {
                            send_json(socket, ev).await?;
                        }
                        if interim_results {
                            if let Some(ev) = emitted.event(&text, &turn.item_id) {
                                send_json(socket, ev).await?;
                            }
                        }
                    }
                    Some(Event::Final {
                        text, speech_events, endpoint_reason, finish_reason, audio_read_s, ..
                    }) => {
                        handle.finish();
                        for ev in speech_activity_events(speech_events, turn) {
                            send_json(socket, ev).await?;
                        }
                        if let Some(message) = engine_failure_message(&rid, finish_reason.as_deref()) {
                            warn!(rid = %rid, "realtime turn failed in the engine");
                            let _ = send_json(socket, error_event(&message, "server_error")).await;
                            break Err(message);
                        }
                        metrics.final_transcript();
                        // A turn the endpointer closed is committed here: the
                        // buffer became an item without the client asking.  One
                        // the client committed was acknowledged when it did.
                        if !committed {
                            send_json(socket, turn.committed()).await?;
                        }
                        send_json(
                            socket,
                            completed_event(&text, finish_reason.as_deref(), &turn.item_id),
                        )
                        .await?;
                        info!(
                            rid = %rid,
                            item = %turn.item_id,
                            transcript_chars = privacy::chars(&text),
                            transcript = %privacy::Transcript(&text),
                            endpoint = endpoint_reason.as_deref().unwrap_or("audio_end"),
                            finish_reason = finish_reason.as_deref().unwrap_or("stop"),
                            "realtime final"
                        );
                        input.end_turn(audio_read_s);
                        break Ok(TurnEnd::Completed);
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
                // After a commit the client's messages wait for its audio to be
                // done with: they are about what comes next.
                msg = next_client_message(socket), if !input.is_committed() => match msg {
                    Ok(ClientMessage::Audio(chunk)) => {
                        take_in(socket, config, input, &chunk).await?;
                        metrics.audio();
                    }
                    Ok(ClientMessage::Commit { .. }) => input.commit(),
                    // Dropping the handle cancels the engine request: nothing
                    // of this turn is transcribed.
                    Ok(ClientMessage::Clear) => {
                        input.clear();
                        send_json(socket, json!({"type": "input_audio_buffer.cleared"})).await?;
                        break Ok(TurnEnd::Cleared);
                    }
                    // A client that hangs up without committing gets its request
                    // cancelled by `CancelOnDrop`, which is the right answer: there
                    // is nothing to transcribe and nobody to send it to.
                    Ok(ClientMessage::Configure { session, beta_name }) => {
                        reconfigure_mid_turn(s, socket, config, &session, beta_name).await?;
                    }
                    Ok(ClientMessage::Ignored) => {}
                    Ok(ClientMessage::Invalid(message)) => {
                        break Err(reject_input(socket, message).await)
                    }
                    Err(end) => break Err(end),
                },
                // The engine has as much as it may have unread, and has not said
                // it read any more of it.
                _ = sleep_until_opt(input.overdue_at()) => input.send_further(),
                // Rearmed every pass, so anything above -- a client message, or an
                // engine event -- counts as activity.
                _ = sleep_opt(idle) => {
                    let limit = idle.expect("an idle arm fires only with a bound");
                    break Err(end_idle(socket, limit, input.is_committed()).await);
                }
            }
        }
    }
    .await;
    finish_turn(&metrics, input, &result);
    result
}

/// Record how a turn ended, and how much of the session's audio it took.
fn finish_turn(
    metrics: &SessionMetrics,
    input: &mut InputAudio,
    result: &Result<TurnEnd, SessionEnd>,
) {
    if result.is_err() {
        // The session is over: what it held was this turn's, and is no one's.
        input.clear();
    }
    metrics.finished(outcome_of(result), input.turn_seconds());
}

/// Map engine speech-activity transitions onto OpenAI's realtime events.
///
/// The engine already names them `speech_started` / `speech_stopped` — the
/// kinds are OpenAI's, chosen there precisely so this is a prefix and not a
/// translation table that can drift.  `audio_start_ms` / `audio_end_ms` carry
/// the transition time in **audio** milliseconds from the start of the session,
/// which is what the client can seek to; wall clock would move with the uplink.
/// The engine counts from the start of the turn, so the turn's offset is added.
fn speech_activity_events(
    events: Option<Vec<oasr_wire::SpeechEvent>>,
    turn: &Turn,
) -> Vec<serde_json::Value> {
    let Some(events) = events else {
        return Vec::new();
    };
    events
        .into_iter()
        .filter_map(|e| {
            let ms = (e.time.max(0.0) * 1000.0).round() as i64 + turn.audio_offset_ms;
            match e.kind.as_str() {
                "speech_started" => Some(json!({
                    "type": "input_audio_buffer.speech_started",
                    "audio_start_ms": ms,
                    "item_id": turn.item_id,
                })),
                "speech_stopped" => Some(json!({
                    "type": "input_audio_buffer.speech_stopped",
                    "audio_end_ms": ms,
                    "item_id": turn.item_id,
                })),
                _ => None,
            }
        })
        .collect()
}

/// Classify a turn's end for the `outcome` label.
///
/// A realtime turn that ends without a final transcript is almost always a
/// client that hung up, which is a cancellation rather than a server error —
/// and counting every browser tab close as an error would make the error-rate
/// panel useless on exactly the surface where disconnects are normal.
fn outcome_of(result: &Result<TurnEnd, SessionEnd>) -> om::Outcome {
    match result {
        Ok(TurnEnd::Completed) => om::Outcome::Ok,
        Ok(TurnEnd::Cleared) | Err(_) => om::Outcome::Cancelled,
    }
}

/// Hand the engine what it is due of the turn's audio.
async fn feed(
    socket: &mut Wire,
    handle: &StreamingHandle,
    input: &mut InputAudio,
) -> Result<(), SessionEnd> {
    while let Some(piece) = input.next_piece() {
        match piece {
            Piece::More(audio) => {
                if handle.push_chunk(audio).await.is_err() {
                    return Err(refuse(socket, "audio channel dropped".to_string()).await);
                }
            }
            // If this does not arrive, the event stream says how the turn went.
            Piece::Last(audio) => {
                let _ = handle.flush_last(audio).await;
            }
        }
    }
    Ok(())
}

/// One turn on an offline engine: buffer the audio, submit on commit, stream
/// the text back.
///
/// The constraint is on *audio in*, not on *text out* — the AR families emit a
/// partial per engine tick, which is the token-streaming UX a speech-LLM client
/// expects.  Identical to what the gRPC surface does for the same reason.
async fn buffered_turn(
    s: &AppState,
    socket: &mut Wire,
    config: &mut SessionConfig,
    turn: &Turn,
    input: &mut InputAudio,
    idle: Option<Duration>,
) -> Result<TurnEnd, SessionEnd> {
    let interim_results = config.interim_results;
    let decoding = config.decoding().map_err(|e| e.message)?;
    let mut metrics = SessionMetrics::new();
    // One block, so that every way the turn ends -- an early `?` included --
    // records its outcome below.
    let result: Result<TurnEnd, SessionEnd> = async {
        input.begin_turn(None);
        loop {
            // The limit is on all the audio held, so it is checked here and not
            // as each message arrives: the one that opened the turn was taken in
            // before the loop, and a commit adds what the resampler held back.
            if let Some(cap) = s.max_audio_samples.filter(|&cap| input.waiting() > cap) {
                let message = format!("audio exceeds the {cap}-sample limit");
                return Err(reject_input(socket, message).await);
            }
            if input.is_committed() {
                break;
            }
            match next_message_within(socket, idle).await? {
                ClientMessage::Audio(chunk) => {
                    take_in(socket, config, input, &chunk).await?;
                    metrics.audio();
                }
                ClientMessage::Commit { .. } => input.commit(),
                ClientMessage::Clear => {
                    input.clear();
                    send_json(socket, json!({"type": "input_audio_buffer.cleared"})).await?;
                    return Ok(TurnEnd::Cleared);
                }
                ClientMessage::Configure { session, beta_name } => {
                    reconfigure_mid_turn(s, socket, config, &session, beta_name).await?
                }
                ClientMessage::Ignored => {}
                ClientMessage::Invalid(message) => return Err(reject_input(socket, message).await),
            }
        }
        send_json(socket, turn.committed()).await?;

        let mut handle: OfflineStreamHandle = match s
            .pool
            .submit_offline_streaming(input.take(), s.sample_rate, 0, decoding)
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
                    if interim_results {
                        if let Some(ev) = emitted.event(&text, &turn.item_id) {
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
                    if let Some(message) = engine_failure_message(&rid, finish_reason.as_deref()) {
                        warn!(rid = %rid, "realtime turn failed in the engine");
                        let _ = send_json(socket, error_event(&message, "server_error")).await;
                        break Err(message);
                    }
                    metrics.final_transcript();
                    send_json(
                        socket,
                        completed_event(&text, finish_reason.as_deref(), &turn.item_id),
                    )
                    .await?;
                    info!(
                        rid = %rid,
                        item = %turn.item_id,
                        transcript_chars = privacy::chars(&text),
                        transcript = %privacy::Transcript(&text),
                        finish_reason = finish_reason.as_deref().unwrap_or("stop"),
                        "realtime final"
                    );
                    break Ok(TurnEnd::Completed);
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
    finish_turn(&metrics, input, &result);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use oasr_engine_client::EnginePool;

    fn state(mode: ServiceMode) -> AppState {
        Arc::new(crate::ServerState {
            pool: Arc::new(EnginePool::new(Vec::new())),
            prometheus: None,
            service_mode: mode,
            sample_rate: 16_000,
            max_body_bytes: 1 << 20,
            max_audio_samples: None,
            decode_pool: oasr_asr::DecodePool::new(1),
            served_model_names: Vec::new(),
            model_id: "u2pp-conformer".into(),
            model: oasr_wire::ModelInfo::default(),
        })
    }

    const OASR: Dialect = Dialect {
        openai_defaults: false,
        beta_names: false,
    };
    const OPENAI: Dialect = Dialect {
        openai_defaults: true,
        beta_names: false,
    };

    fn applied(session: Value) -> Result<SessionConfig, SessionError> {
        let s = state(ServiceMode::Streaming);
        SessionConfig::initial(&s, OASR).apply(&s, &session)
    }

    fn refused(session: Value) -> SessionError {
        applied(session).expect_err("the session update was accepted")
    }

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
    fn commit_ends_the_turn_under_either_spelling_and_keeps_the_clients_event_id() {
        for t in ["input_audio_buffer.commit", "input_audio_buffer.end"] {
            assert!(matches!(
                classify_text(json!({"type": t})).unwrap(),
                ClientMessage::Commit { event_id: None }
            ));
        }
        match classify_text(
            json!({"type": "input_audio_buffer.commit", "event_id": "stt_commit_1"}),
        )
        .unwrap()
        {
            ClientMessage::Commit { event_id } => {
                assert_eq!(event_id.as_deref(), Some("stt_commit_1"))
            }
            other => panic!("expected a commit, got {other:?}"),
        }
    }

    #[test]
    fn clear_discards_the_turn_rather_than_being_ignored() {
        assert!(matches!(
            classify_text(json!({"type": "input_audio_buffer.clear"})).unwrap(),
            ClientMessage::Clear
        ));
    }

    /// Control messages a realtime *conversation* client sends by habit must
    /// not fail a transcription session.
    #[test]
    fn unknown_control_messages_are_ignored_not_fatal() {
        for t in ["response.create", "conversation.item.create", "nonsense"] {
            assert!(matches!(
                classify_text(json!({"type": t})).unwrap(),
                ClientMessage::Ignored
            ));
        }
    }

    #[test]
    fn session_update_is_read_under_both_names_and_with_no_body() {
        for (t, beta) in [
            ("session.update", false),
            ("transcription_session.update", true),
        ] {
            match classify_text(json!({"type": t, "session": {"sample_rate": 8000}})).unwrap() {
                ClientMessage::Configure { session, beta_name } => {
                    assert_eq!(session["sample_rate"], 8000);
                    assert_eq!(beta_name, beta);
                }
                other => panic!("expected configure, got {other:?}"),
            }
        }
        // No `session` object at all: nothing changes, and that is not an error.
        match classify_text(json!({"type": "session.update"})).unwrap() {
            ClientMessage::Configure { session, .. } => {
                let s = state(ServiceMode::Streaming);
                let before = SessionConfig::initial(&s, OASR);
                assert_eq!(before.apply(&s, &session).unwrap(), before);
            }
            other => panic!("expected configure, got {other:?}"),
        }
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

    // ---- what a session is configured to ----

    #[test]
    fn this_servers_own_keys_still_configure_a_session() {
        let config = applied(json!({
            "sample_rate": 8000, "encoding": "MULAW", "language": "fr-FR",
            "task": " Translate ", "prompt": "names: Ada", "interim_results": false,
        }))
        .unwrap();
        assert_eq!(
            (config.encoding, config.source_rate),
            (PcmEncoding::MuLaw, 8000)
        );
        assert_eq!(config.language.as_deref(), Some("fr"));
        assert_eq!(config.task.as_deref(), Some("translate"));
        assert_eq!(config.prompt.as_deref(), Some("names: Ada"));
        assert!(!config.interim_results);
    }

    /// What LiveKit's OpenAI speech-to-text client sends, key for key.  The
    /// struct this replaced ignored every key it did not know, so all of this
    /// was accepted and none of it applied: 24 kHz audio was read at 16 kHz.
    #[test]
    fn the_nested_openai_session_is_applied_not_just_accepted() {
        let config = applied(json!({
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "gpt-4o-mini-transcribe", "language": "en"},
                "turn_detection": {
                    "type": "server_vad", "threshold": 0.5,
                    "prefix_padding_ms": 600, "silence_duration_ms": 350,
                },
            }},
        }))
        .unwrap();
        assert_eq!(
            (config.encoding, config.source_rate),
            (PcmEncoding::I16Le, 24_000)
        );
        assert_eq!(config.language.as_deref(), Some("en"));
        assert_eq!(
            config.turn_detection,
            Some(TurnDetection {
                silence_duration_ms: Some(350)
            })
        );
        let decoding = config.decoding().unwrap().unwrap();
        assert_eq!(decoding.endpoint_silence_ms, Some(350));
        assert_eq!(decoding.single_utterance, Some(true));
    }

    /// Pipecat's: the same shape, with turn detection turned off.
    #[test]
    fn a_null_turn_detection_keeps_the_session_on_manual_commit() {
        let config = applied(json!({
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "gpt-realtime-whisper", "language": "en"},
                "turn_detection": null,
            }},
        }))
        .unwrap();
        assert_eq!(config.turn_detection, None);
        assert_eq!(config.source_rate, 24_000);
    }

    #[test]
    fn the_flat_openai_session_names_its_rate_by_its_format() {
        for (format, encoding, rate) in [
            ("pcm16", PcmEncoding::I16Le, 24_000),
            ("g711_ulaw", PcmEncoding::MuLaw, 8_000),
            ("g711_alaw", PcmEncoding::ALaw, 8_000),
        ] {
            let config = applied(json!({
                "input_audio_format": format,
                "input_audio_transcription": {"model": "whisper-1", "language": "de", "prompt": "p"},
                "turn_detection": null,
                "input_audio_noise_reduction": {"type": "near_field"},
            }))
            .unwrap();
            assert_eq!(
                (config.encoding, config.source_rate),
                (encoding, rate),
                "{format}"
            );
            assert_eq!(config.language.as_deref(), Some("de"));
            assert_eq!(config.prompt.as_deref(), Some("p"));
        }
        assert_eq!(
            refused(json!({"input_audio_format": "opus"}))
                .param
                .as_deref(),
            Some("input_audio_format")
        );
    }

    #[test]
    fn the_g711_formats_of_the_nested_shape_carry_their_rate() {
        for (kind, encoding) in [
            ("audio/pcmu", PcmEncoding::MuLaw),
            ("audio/pcma", PcmEncoding::ALaw),
        ] {
            let config = applied(json!({"audio": {"input": {"format": {"type": kind}}}})).unwrap();
            assert_eq!((config.encoding, config.source_rate), (encoding, 8_000));
        }
    }

    /// A key that is dropped silently reads as one that was applied.
    #[test]
    fn a_key_this_server_does_not_know_is_refused_by_name() {
        for (session, param) in [
            (json!({"voice": "alloy"}), "voice"),
            (json!({"instructions": "be brief"}), "instructions"),
            (json!({"audio": {"input": {"gain": 2}}}), "audio.input.gain"),
            (
                json!({"audio": {"input": {"format": {"type": "audio/pcm", "channels": 2}}}}),
                "audio.input.format.channels",
            ),
            (
                json!({"audio": {"input": {"transcription": {"temperature": 0.2}}}}),
                "audio.input.transcription.temperature",
            ),
            (
                json!({"turn_detection": {"type": "server_vad", "eagerness": "high"}}),
                "turn_detection.eagerness",
            ),
        ] {
            let err = refused(session);
            assert_eq!(err.param.as_deref(), Some(param), "{}", err.message);
            assert!(
                err.message.contains("refused rather than ignored"),
                "{}",
                err.message
            );
        }
    }

    #[test]
    fn what_a_client_was_handed_back_may_be_sent_back() {
        let s = state(ServiceMode::Streaming);
        let config = SessionConfig::initial(&s, OPENAI);
        let described = config.describe(&s, "sess_1");
        assert_eq!(config.apply(&s, &described).unwrap(), config);
    }

    #[test]
    fn settings_that_ask_for_what_is_not_here_are_refused() {
        // A conversation session, semantic turn detection, extra event fields,
        // keyword biasing, a list of candidate languages, a container.
        for (session, param) in [
            (json!({"type": "realtime"}), "type"),
            (
                json!({"turn_detection": {"type": "semantic_vad"}}),
                "turn_detection.type",
            ),
            (
                json!({"include": ["item.input_audio_transcription.logprobs"]}),
                "include",
            ),
            (
                json!({"input_audio_transcription": {"keywords": ["Ada"]}}),
                "input_audio_transcription.keywords",
            ),
            (
                json!({"input_audio_transcription": {"languages": ["en", "fr"]}}),
                "input_audio_transcription.languages",
            ),
            (json!({"encoding": "WAV"}), "encoding"),
            (json!({"language": "not a tag!"}), "language"),
            (json!({"sample_rate": "fast"}), "sample_rate"),
        ] {
            assert_eq!(refused(session).param.as_deref(), Some(param));
        }
        // ... and the empty forms of the same keys ask for nothing.
        applied(json!({
            "include": [],
            "input_audio_transcription": {"keywords": [], "languages": ["en"], "delay": "low"},
        }))
        .unwrap();
    }

    /// An offline engine transcribes a turn when it is committed.  A client
    /// that waits for server-side detection on one would wait for ever.
    #[test]
    fn server_side_turn_detection_is_refused_by_an_offline_engine() {
        let s = state(ServiceMode::Offline);
        let update = json!({"turn_detection": {"type": "server_vad"}});
        let err = SessionConfig::initial(&s, OASR)
            .apply(&s, &update)
            .unwrap_err();
        assert_eq!(err.param.as_deref(), Some("turn_detection"));
        assert!(
            err.message.contains("input_audio_buffer.commit"),
            "{}",
            err.message
        );
        SessionConfig::initial(&s, OASR)
            .apply(&s, &json!({"turn_detection": null}))
            .unwrap();
    }

    /// An OpenAI client may send audio ahead of its `session.update`, relying
    /// on OpenAI's default format.  Read at this server's own default instead,
    /// that audio still decodes -- to the wrong transcript.
    #[test]
    fn an_openai_connection_starts_from_openais_default_format() {
        let s = state(ServiceMode::Streaming);
        assert_eq!(SessionConfig::initial(&s, OPENAI).source_rate, 24_000);
        assert_eq!(SessionConfig::initial(&s, OASR).source_rate, 16_000);

        let headers = axum::http::HeaderMap::new();
        assert_eq!(
            Dialect::of(Some("intent=transcription&model=x"), &headers),
            OPENAI
        );
        assert_eq!(Dialect::of(Some("model=x"), &headers), OASR);
        assert_eq!(Dialect::of(None, &headers), OASR);
        let mut beta = axum::http::HeaderMap::new();
        beta.insert("openai-beta", "realtime=v1".parse().unwrap());
        assert!(Dialect::of(None, &beta).beta_names && Dialect::of(None, &beta).openai_defaults);
    }

    #[test]
    fn the_session_sent_back_says_what_is_in_effect_in_all_three_spellings() {
        let s = state(ServiceMode::Streaming);
        let config = SessionConfig::initial(&s, OASR)
            .apply(&s, &json!({"audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"language": "en"},
                "turn_detection": {"type": "server_vad", "threshold": 0.9, "silence_duration_ms": 350},
            }}}))
            .unwrap();
        let session = config.describe(&s, "sess_abc");
        assert_eq!(session["id"], "sess_abc");
        assert_eq!(session["type"], "transcription");
        assert_eq!(
            session["audio"]["input"]["format"],
            json!({"type": "audio/pcm", "rate": 24000})
        );
        assert_eq!(session["audio"]["input"]["transcription"]["language"], "en");
        assert_eq!(session["input_audio_format"], "pcm16");
        assert_eq!(
            (&session["sample_rate"], &session["model_sample_rate"]),
            (&json!(24000), &json!(16000))
        );
        // The detector's threshold is the engine's: what was sent is not echoed
        // as though it had been applied.
        let turn = &session["audio"]["input"]["turn_detection"];
        assert_eq!(
            turn,
            &json!({"type": "server_vad", "silence_duration_ms": 350})
        );
        assert_eq!(&session["turn_detection"], turn);
    }

    // ---- events ----

    #[test]
    fn events_use_the_openai_realtime_names_and_carry_their_item() {
        let mut emitted = Emitted::default();
        let delta = emitted.event("hi", "item_1").unwrap();
        assert_eq!(
            delta["type"],
            "conversation.item.input_audio_transcription.delta"
        );
        assert_eq!(
            (&delta["item_id"], &delta["content_index"]),
            (&json!("item_1"), &json!(0))
        );

        let done = completed_event("hi there", None, "item_1");
        assert_eq!(
            done["type"],
            "conversation.item.input_audio_transcription.completed"
        );
        assert_eq!(
            (&done["transcript"], &done["item_id"]),
            (&json!("hi there"), &json!("item_1"))
        );
    }

    /// LiveKit's client indexes `item_id` on this event without a default.
    #[test]
    fn a_committed_turn_names_its_item_and_the_one_before() {
        let first = Turn {
            item_id: "item_1".into(),
            previous_item_id: None,
            audio_offset_ms: 0,
        };
        let second = Turn {
            item_id: "item_2".into(),
            previous_item_id: Some("item_1".into()),
            audio_offset_ms: 1_500,
        };
        assert_eq!(first.committed()["item_id"], "item_1");
        assert!(first.committed()["previous_item_id"].is_null());
        assert_eq!(second.committed()["previous_item_id"], "item_1");
    }

    /// The engine times each turn from zero; the protocol counts from the
    /// session's first sample.
    #[test]
    fn speech_events_are_timed_from_the_start_of_the_session() {
        let turn = Turn {
            item_id: "item_2".into(),
            previous_item_id: None,
            audio_offset_ms: 1_500,
        };
        let events = speech_activity_events(
            Some(vec![
                oasr_wire::SpeechEvent {
                    kind: "speech_started".into(),
                    time: 0.25,
                },
                oasr_wire::SpeechEvent {
                    kind: "speech_stopped".into(),
                    time: 1.0,
                },
            ]),
            &turn,
        );
        assert_eq!(events[0]["audio_start_ms"], 1_750);
        assert_eq!(events[1]["audio_end_ms"], 2_500);
        assert!(events.iter().all(|e| e["item_id"] == "item_2"));
    }

    /// A client that commits at the end of its input, after server-side
    /// detection already closed the last turn, sends a commit with nothing
    /// behind it.  LiveKit's tells this answer from a failure by its code and
    /// by its own event id, and treats any other `error` as fatal.
    #[test]
    fn a_commit_with_nothing_to_commit_is_answered_in_openais_words() {
        let event = commit_empty_event(Some("stt_commit_9"));
        assert_eq!(event["type"], "error");
        assert_eq!(event["error"]["code"], "input_audio_buffer_commit_empty");
        assert_eq!(event["error"]["event_id"], "stt_commit_9");
        assert!(commit_empty_event(None)["error"]["event_id"].is_null());
    }

    /// A transcript the engine cut short must say so: without it a stream whose
    /// encoder cache filled half-way through read as complete.  And a final that
    /// was not cut keeps OpenAI's shape, with no `finish_reason` key at all.
    #[test]
    fn the_completed_event_carries_the_finish_reason() {
        let cut = completed_event("the first half", Some("length"), "item_1");
        assert_eq!(cut["finish_reason"], "length", "{cut}");
        assert_eq!(cut["transcript"], "the first half");

        let whole = completed_event("all of it", None, "item_1");
        assert!(whole.get("finish_reason").is_none(), "{whole}");
    }

    /// A request the engine failed comes back as an empty transcript whose
    /// `finish_reason` is `"error"`.  Sent on as a `completed` event, that is a
    /// session that succeeded with nothing said: what every session got after
    /// a device fault.  It is an `error` event, and any other reason is not.
    #[test]
    fn an_engine_failure_is_an_error_not_an_empty_transcript() {
        let message = engine_failure_message("rid-7", Some("error")).expect("a failure");
        assert!(message.contains("rid-7"), "{message}");
        let event = error_event(&message, "server_error");
        assert_eq!(event["type"], "error", "{event}");
        assert_eq!(event["error"]["type"], "server_error");

        for reason in [None, Some("stop"), Some("length")] {
            assert!(
                engine_failure_message("rid-7", reason).is_none(),
                "{reason:?}"
            );
        }
    }

    /// The engine's partials are cumulative and the protocol's `delta` is an
    /// increment.  Forwarding the cumulative text as a delta makes a client
    /// that concatenates render every prefix again — "he", "hehe llo", …
    #[test]
    fn deltas_are_increments_of_the_cumulative_partials() {
        let mut emitted = Emitted::default();
        let ev = emitted.event("he", "i").unwrap();
        assert_eq!(ev["delta"], "he");

        let ev = emitted.event("hello", "i").unwrap();
        assert_eq!(ev["delta"], "llo", "only what the partial added");
        // Not the transcript so far as well: carried on every delta, that made
        // a session's traffic quadratic in its transcript.
        assert!(ev.get("text").is_none(), "{ev}");

        // An unchanged partial says nothing rather than sending an empty event.
        assert!(emitted.event("hello", "i").is_none());
    }

    /// A frame-synchronous family can re-rank its beam, so a partial may
    /// *revise* rather than extend.  There is no increment to send; the event
    /// has to carry the corrected text or the client keeps the wrong words
    /// until the final.
    #[test]
    fn a_revised_partial_carries_the_corrected_text_with_an_empty_delta() {
        let mut emitted = Emitted::default();
        emitted.event("their", "i").unwrap();
        let ev = emitted.event("there are", "i").unwrap();
        assert_eq!(ev["delta"], "");
        assert_eq!(ev["text"], "there are");
        // And the next extension is relative to the corrected text.
        let ev = emitted.event("there are two", "i").unwrap();
        assert_eq!(ev["delta"], " two");
        assert!(ev.get("text").is_none(), "{ev}");
        // A retraction is a revision too, down to nothing.
        let ev = emitted.event("there", "i").unwrap();
        assert_eq!((&ev["delta"], &ev["text"]), (&json!(""), &json!("there")));
        let ev = emitted.event("", "i").unwrap();
        assert_eq!(ev["text"], "");
    }
}
