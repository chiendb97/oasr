// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! `/v1/realtime` over a real socket.
//!
//! A WebSocket session outlives the upgrade request, so the route's HTTP layers
//! (the concurrency limit, the request timeout) never saw it: a client that
//! configured and went quiet held an engine stream forever.  These drive the
//! router over TCP, because the bounds they check live on the socket.
//!
//! The pool has no workers, as in `routes.rs`, so opening an engine stream
//! fails at once — which is how these tell *when* the server tried.  In the
//! last section the test is the engine.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use oasr_asr::DecodePool;
use oasr_engine_client::dispatcher::CmdEnvelope;
use oasr_engine_client::{EngineClient, EngineClientConfig, EnginePool};
use oasr_server_http::{build_router, RouterLimits, ServerState, ServiceMode, SessionTracker};
use oasr_wire::{Cmd, Event, ModelInfo};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, Semaphore};
use tokio_tungstenite::tungstenite::protocol::frame::coding::{Data, OpCode};
use tokio_tungstenite::tungstenite::protocol::frame::Frame;
use tokio_tungstenite::tungstenite::{self, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

type Client = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Long enough for any reply on loopback, short against the test timeout.
const REPLY: Duration = Duration::from_secs(5);

/// `--max-audio-seconds`, in samples at the model's rate: two seconds.
const AUDIO_LIMIT: usize = 2 * RATE;

async fn serve(mode: ServiceMode, limits: RouterLimits) -> SocketAddr {
    let nobody = EnginePool::new(Vec::new());
    serve_on(nobody, ModelInfo::default(), mode, limits).await
}

async fn serve_on(
    pool: EnginePool,
    model: ModelInfo,
    mode: ServiceMode,
    limits: RouterLimits,
) -> SocketAddr {
    let state = Arc::new(ServerState {
        pool: Arc::new(pool),
        prometheus: None,
        service_mode: mode,
        sample_rate: 16_000,
        max_body_bytes: 1024 * 1024,
        max_audio_samples: Some(AUDIO_LIMIT),
        decode_pool: DecodePool::new(2),
        served_model_names: Vec::new(),
        model_id: "/ckpt/test".into(),
        model,
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state, limits);
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    addr
}

/// Connect, and read the `session.created` the server sends before the client
/// has said anything.  Boxed: tungstenite's error is 136 bytes, past clippy's
/// `result_large_err`.
async fn connect(addr: SocketAddr) -> Result<Client, Box<tungstenite::Error>> {
    connect_to(addr, "/v1/realtime").await.map(|(ws, _)| ws)
}

/// [`connect`] to `path`, returning the session the server described.
async fn connect_to(
    addr: SocketAddr,
    path: &str,
) -> Result<(Client, Value), Box<tungstenite::Error>> {
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}{path}"))
        .await
        .map_err(Box::new)?;
    let created = next_event(&mut ws)
        .await
        .expect("nothing was sent on connect");
    assert_eq!(created["type"], "session.created", "{created}");
    assert!(created["event_id"].is_string(), "{created}");
    Ok((ws, created["session"].clone()))
}

/// Open a session and configure it.
async fn configured(addr: SocketAddr) -> Client {
    let mut ws = connect(addr).await.expect("the upgrade was refused");
    ws.send(Message::text(r#"{"type":"session.update","session":{}}"#))
        .await
        .unwrap();
    let updated = next_event(&mut ws)
        .await
        .expect("no reply to session.update");
    assert_eq!(updated["type"], "session.updated", "{updated}");
    ws
}

/// The next JSON event, or `None` once the server has closed the session.
async fn next_event(ws: &mut Client) -> Option<Value> {
    loop {
        match tokio::time::timeout(REPLY, ws.next()).await {
            Err(_) => panic!("the server neither replied nor closed within {REPLY:?}"),
            Ok(Some(Ok(Message::Text(t)))) => return Some(serde_json::from_str(&t).unwrap()),
            Ok(Some(Ok(Message::Close(_)))) | Ok(Some(Err(_))) | Ok(None) => return None,
            Ok(Some(Ok(_))) => continue,
        }
    }
}

/// Assert the server sends nothing and keeps the socket open for `quiet`.
async fn assert_quiet(ws: &mut Client, quiet: Duration) {
    if let Ok(msg) = tokio::time::timeout(quiet, ws.next()).await {
        panic!("expected the session to wait, got {msg:?}");
    }
}

fn idle_limits(idle: Duration) -> RouterLimits {
    RouterLimits {
        stream_idle_timeout: Some(idle),
        ..Default::default()
    }
}

#[tokio::test]
async fn a_configured_session_that_goes_quiet_is_ended() {
    for mode in [ServiceMode::Streaming, ServiceMode::Offline] {
        let addr = serve(mode, idle_limits(Duration::from_millis(200))).await;
        let mut ws = configured(addr).await;
        let err = next_event(&mut ws).await.expect("ended without saying why");
        assert_eq!(err["type"], "error", "{mode:?}: {err}");
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no client message"),
            "{mode:?}: {err}"
        );
        assert!(next_event(&mut ws).await.is_none(), "{mode:?}: still open");
    }
}

#[tokio::test]
async fn a_socket_that_never_speaks_is_ended() {
    let addr = serve(
        ServiceMode::Streaming,
        idle_limits(Duration::from_millis(200)),
    )
    .await;
    let mut ws = connect(addr).await.unwrap();
    let err = next_event(&mut ws).await.expect("ended without saying why");
    assert_eq!(err["type"], "error", "{err}");
}

/// A handshake alone must not take an engine stream; the first audio does.
#[tokio::test]
async fn the_engine_stream_opens_at_the_first_audio() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    let mut ws = configured(addr).await;
    // The pool refuses every open, so a session that opened at the handshake
    // would already be over.
    assert_quiet(&mut ws, Duration::from_millis(300)).await;

    ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
    let err = next_event(&mut ws)
        .await
        .expect("refused without saying why");
    assert_eq!(err["type"], "error", "{err}");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("submit failed"),
        "{err}"
    );
}

/// The upgrade returns at once, so the session itself has to hold the permit.
#[tokio::test]
async fn a_session_holds_an_inflight_permit_for_its_life() {
    let addr = serve(
        ServiceMode::Streaming,
        RouterLimits {
            inflight_permits: Some(Arc::new(Semaphore::new(1))),
            ..Default::default()
        },
    )
    .await;
    let mut first = configured(addr).await;

    match connect(addr).await.map_err(|e| *e) {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status(), 503),
        other => panic!("a second session got past a budget of one: {other:?}"),
    }

    first.close(None).await.unwrap();
    while next_event(&mut first).await.is_some() {}
    // The permit returns when the server's session task ends, a moment after
    // the close is acknowledged.
    let deadline = tokio::time::Instant::now() + REPLY;
    loop {
        match connect(addr).await {
            Ok(_) => break,
            Err(_) if tokio::time::Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(20)).await
            }
            Err(e) => panic!("the permit was never returned: {e:?}"),
        }
    }
}

/// Limits whose session tracker the test keeps, to drive a shutdown drain.
fn tracked() -> (RouterLimits, SessionTracker) {
    let sessions = SessionTracker::default();
    let limits = RouterLimits {
        sessions: sessions.clone(),
        ..Default::default()
    };
    (limits, sessions)
}

/// The close frame that ends the session, skipping any events before it.
async fn close_code(ws: &mut Client) -> Option<u16> {
    loop {
        match tokio::time::timeout(REPLY, ws.next()).await {
            Err(_) => panic!("the server neither closed nor hung up within {REPLY:?}"),
            Ok(Some(Ok(Message::Close(frame)))) => return frame.map(|f| f.code.into()),
            Ok(Some(Ok(_))) => continue,
            Ok(Some(Err(_))) | Ok(None) => return None,
        }
    }
}

/// An upgraded socket is not an HTTP request any more, so the listener's
/// graceful shutdown never waited for one: the process exited under every open
/// session, mid-utterance.  The drain waits for it, and lets it finish.
#[tokio::test]
async fn a_drain_waits_for_an_open_session_and_refuses_new_ones() {
    let (limits, sessions) = tracked();
    let addr = serve(ServiceMode::Offline, limits).await;
    let mut ws = configured(addr).await;
    ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
    assert_quiet(&mut ws, Duration::from_millis(100)).await;
    assert_eq!(sessions.len(), 1);

    sessions.drain();
    assert!(
        tokio::time::timeout(Duration::from_millis(300), sessions.wait())
            .await
            .is_err(),
        "the drain finished with a session still open"
    );
    match connect(addr).await.map_err(|e| *e) {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status(), 503),
        other => panic!("a new session was opened during the drain: {other:?}"),
    }

    // The open session runs to its own end: more audio, then the commit,
    // which a pool with no workers refuses.
    ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
    ws.send(Message::text(r#"{"type":"input_audio_buffer.commit"}"#))
        .await
        .unwrap();
    // The commit is acknowledged as the turn's, with the item it became ...
    let committed = next_event(&mut ws).await.expect("no reply to the commit");
    assert_eq!(
        committed["type"], "input_audio_buffer.committed",
        "{committed}"
    );
    assert!(committed["item_id"].is_string(), "{committed}");
    // ... and then refused by the pool.
    let err = next_event(&mut ws)
        .await
        .expect("the refusal was not reported");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("submit failed"),
        "{err}"
    );
    tokio::time::timeout(REPLY, sessions.wait())
        .await
        .expect("the drain never finished after the session ended");
}

/// At the drain's deadline what is left is ended, and the client is told:
/// `1001 going away` is the close a client takes as "reconnect elsewhere".
#[tokio::test]
async fn a_cut_session_is_told_the_server_is_going_away() {
    let (limits, sessions) = tracked();
    let addr = serve(ServiceMode::Offline, limits).await;
    let mut ws = configured(addr).await;
    ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
    assert_quiet(&mut ws, Duration::from_millis(100)).await;

    sessions.drain();
    sessions.cut();
    let err = next_event(&mut ws).await.expect("cut without saying why");
    assert_eq!(err["type"], "error", "{err}");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("shutting down"),
        "{err}"
    );
    assert_eq!(close_code(&mut ws).await, Some(1001));
    tokio::time::timeout(REPLY, sessions.wait())
        .await
        .expect("the cut session never ended");
}

/// Whether the session ends with a close frame (`true`) or a dropped
/// connection (`false`), skipping any events before it.
async fn ends_with_a_close_frame(ws: &mut Client) -> bool {
    loop {
        match tokio::time::timeout(REPLY, ws.next()).await {
            Err(_) => panic!("the server neither closed nor hung up within {REPLY:?}"),
            Ok(Some(Ok(Message::Close(_)))) => return true,
            Ok(Some(Ok(_))) => continue,
            Ok(Some(Err(_))) | Ok(None) => return false,
        }
    }
}

/// Send `msg` -- as the session's first message, or after the handshake -- and
/// assert the session ends on it with an `invalid_request_error` naming
/// `needle`, then a close frame.
async fn assert_rejected(mode: ServiceMode, handshake: bool, msg: Message, needle: &str) {
    let addr = serve(mode, RouterLimits::default()).await;
    let mut ws = if handshake {
        configured(addr).await
    } else {
        connect(addr).await.unwrap()
    };
    let case = format!("{mode:?}, handshake {handshake}, {needle}");
    ws.send(msg).await.unwrap();
    let err = next_event(&mut ws)
        .await
        .unwrap_or_else(|| panic!("{case}: the session ended without saying why"));
    assert_eq!(err["type"], "error", "{case}: {err}");
    assert_eq!(
        err["error"]["type"], "invalid_request_error",
        "{case}: {err}"
    );
    assert!(
        err["error"]["message"].as_str().unwrap().contains(needle),
        "{case}: {err}"
    );
    assert!(
        ends_with_a_close_frame(&mut ws).await,
        "{case}: the connection was dropped without a close frame"
    );
}

/// A message the session cannot use ends it, and the client is told why.  It
/// used to drop the connection without an event or a close frame -- to the
/// client, an abnormal closure indistinguishable from a network failure.
#[tokio::test]
async fn an_unusable_client_message_is_reported_before_the_session_ends() {
    let cases = [
        (Message::text("{not json"), "malformed JSON"),
        (
            Message::text(r#"{"type":"input_audio_buffer.append","audio":"!!"}"#),
            "base64",
        ),
        (
            Message::text(r#"{"type":"session.update","session":{"sample_rate":"fast"}}"#),
            "sample_rate must be an integer",
        ),
    ];
    for mode in [ServiceMode::Streaming, ServiceMode::Offline] {
        for handshake in [false, true] {
            for (msg, needle) in cases.clone() {
                assert_rejected(mode, handshake, msg, needle).await;
            }
        }
    }
}

/// Audio that is not a whole number of samples is the client's error.  Checked
/// on the offline surface, which decodes each chunk as it arrives; the
/// streaming one decodes through the same helper, but only once an engine
/// stream is open, which this worker-less pool refuses.
#[tokio::test]
async fn audio_that_is_not_whole_samples_is_reported() {
    for handshake in [false, true] {
        // Three bytes of the default LINEAR16: a sample and a half.
        assert_rejected(
            ServiceMode::Offline,
            handshake,
            Message::binary(vec![0u8; 3]),
            "pcm decode",
        )
        .await;
    }
}

// ---------------------------------------------------------------------------
// The session, as OpenAI's clients drive it
// ---------------------------------------------------------------------------

async fn send(ws: &mut Client, event: Value) {
    ws.send(Message::text(event.to_string())).await.unwrap();
}

/// What LiveKit's OpenAI speech-to-text client sends on connect.
fn livekit_session_update() -> Value {
    serde_json::json!({
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "gpt-4o-mini-transcribe", "language": "en"},
                "turn_detection": {
                    "type": "server_vad", "threshold": 0.5,
                    "prefix_padding_ms": 600, "silence_duration_ms": 350,
                },
            }},
        },
    })
}

/// Nothing was sent until the client's first message, and then under a name of
/// this server's own.  OpenAI's clients are told what the session is on connect.
#[tokio::test]
async fn the_session_is_described_on_connect() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    let (_ws, session) = connect_to(addr, "/v1/realtime").await.unwrap();
    assert_eq!(session["type"], "transcription");
    assert_eq!(session["model"], "/ckpt/test");
    // No word from the client: this server's own default, the model's rate.
    assert_eq!(session["audio"]["input"]["format"]["rate"], 16_000);
    assert_eq!(session["mode"], "streaming");
    assert!(session["id"].as_str().unwrap().starts_with("sess_"));
}

/// A client that connects as OpenAI's do may send audio before it configures
/// anything, at OpenAI's default rate.  Read at 16 kHz, that audio still
/// decodes: to the wrong words.
#[tokio::test]
async fn an_openai_client_starts_at_openais_rate() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    for path in [
        "/v1/realtime?intent=transcription",
        "/v1/realtime?intent=transcription&model=m",
    ] {
        let (_ws, session) = connect_to(addr, path).await.unwrap();
        assert_eq!(
            session["audio"]["input"]["format"]["rate"], 24_000,
            "{path}"
        );
        assert_eq!(session["input_audio_format"], "pcm16", "{path}");
    }
}

#[tokio::test]
async fn livekits_session_update_is_applied_and_echoed() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    let (mut ws, _) = connect_to(addr, "/v1/realtime?intent=transcription")
        .await
        .unwrap();
    send(&mut ws, livekit_session_update()).await;
    let updated = next_event(&mut ws)
        .await
        .expect("no reply to session.update");
    assert_eq!(updated["type"], "session.updated", "{updated}");
    let input = &updated["session"]["audio"]["input"];
    assert_eq!(
        input["format"],
        serde_json::json!({"type": "audio/pcm", "rate": 24000})
    );
    assert_eq!(input["transcription"]["language"], "en");
    assert_eq!(input["turn_detection"]["silence_duration_ms"], 350);
}

/// The beta API's names, for a client that says it speaks the beta.
#[tokio::test]
async fn a_beta_client_gets_the_beta_event_names() {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    let mut request = format!("ws://{addr}/v1/realtime?intent=transcription")
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("OpenAI-Beta", "realtime=v1".parse().unwrap());
    let (mut ws, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    let created = next_event(&mut ws).await.unwrap();
    assert_eq!(
        created["type"], "transcription_session.created",
        "{created}"
    );

    send(
        &mut ws,
        serde_json::json!({
            "type": "transcription_session.update",
            "session": {
                "input_audio_format": "g711_ulaw",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": null,
            },
        }),
    )
    .await;
    let updated = next_event(&mut ws).await.unwrap();
    assert_eq!(
        updated["type"], "transcription_session.updated",
        "{updated}"
    );
    assert_eq!(updated["session"]["input_audio_format"], "g711_ulaw");
    assert_eq!(updated["session"]["sample_rate"], 8_000);
}

/// A browser presents its API key as a subprotocol, and fails the connection
/// unless the server picks one of those it offers.  Asked without a WebSocket
/// client, each of which has its own idea of the answer.
#[tokio::test]
async fn the_realtime_subprotocol_is_picked_when_it_is_offered() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    for (offered, picked) in [
        ("realtime, openai-insecure-api-key.k", true),
        ("openai-insecure-api-key.k, realtime", true),
        ("openai-insecure-api-key.k", false),
    ] {
        let mut conn = BufReader::new(TcpStream::connect(addr).await.unwrap());
        let request = format!(
            "GET /v1/realtime HTTP/1.1\r\nHost: {addr}\r\nConnection: Upgrade\r\n\
             Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\n\
             Sec-WebSocket-Protocol: {offered}\r\n\r\n"
        );
        conn.write_all(request.as_bytes()).await.unwrap();
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            let read = conn.read_line(&mut head).await.unwrap();
            assert_ne!(read, 0, "{offered}: the connection ended after {head}");
        }
        let head = head.to_ascii_lowercase();
        assert!(head.starts_with("http/1.1 101 "), "{offered}: {head}");
        let named = "\r\nsec-websocket-protocol: realtime\r\n";
        assert_eq!(head.contains(named), picked, "{offered}: {head}");
    }
}

/// A setting that is dropped silently reads as one that was applied.
#[tokio::test]
async fn an_unknown_session_key_ends_the_session_naming_it() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    let mut ws = connect(addr).await.unwrap();
    send(
        &mut ws,
        serde_json::json!({"type": "session.update", "session": {"voice": "alloy"}}),
    )
    .await;
    let err = next_event(&mut ws)
        .await
        .expect("the session ended without saying why");
    assert_eq!(err["type"], "error", "{err}");
    assert_eq!(err["error"]["param"], "voice", "{err}");
    assert!(ends_with_a_close_frame(&mut ws).await);
}

/// LiveKit commits once more at the end of its input, after server-side
/// detection has closed the last turn, and clears.  It reads the answer to the
/// commit by its code and its own event id, and takes any other `error` as the
/// end of the stream.
#[tokio::test]
async fn a_commit_with_no_audio_is_an_error_the_session_survives() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    let (mut ws, _) = connect_to(addr, "/v1/realtime?intent=transcription")
        .await
        .unwrap();
    send(&mut ws, livekit_session_update()).await;
    next_event(&mut ws).await.unwrap(); // session.updated

    send(
        &mut ws,
        serde_json::json!({"type": "input_audio_buffer.commit", "event_id": "stt_commit_ab"}),
    )
    .await;
    let err = next_event(&mut ws).await.expect("no reply to the commit");
    assert_eq!(err["type"], "error", "{err}");
    assert_eq!(
        err["error"]["code"], "input_audio_buffer_commit_empty",
        "{err}"
    );
    assert_eq!(err["error"]["event_id"], "stt_commit_ab", "{err}");

    send(
        &mut ws,
        serde_json::json!({"type": "input_audio_buffer.clear"}),
    )
    .await;
    let cleared = next_event(&mut ws)
        .await
        .expect("the session did not survive the commit");
    assert_eq!(cleared["type"], "input_audio_buffer.cleared", "{cleared}");
    assert_ne!(cleared["event_id"], err["event_id"], "event ids repeat");
}

/// An offline engine transcribes a turn when it is committed: a client waiting
/// for server-side detection on one would wait for ever.
#[tokio::test]
async fn an_offline_engine_refuses_server_side_turn_detection() {
    let addr = serve(ServiceMode::Offline, RouterLimits::default()).await;
    let (mut ws, _) = connect_to(addr, "/v1/realtime?intent=transcription")
        .await
        .unwrap();
    send(&mut ws, livekit_session_update()).await;
    let err = next_event(&mut ws).await.unwrap();
    assert_eq!(err["type"], "error", "{err}");
    assert_eq!(err["error"]["param"], "turn_detection", "{err}");
}

/// Discarding a turn leaves the session open for the next one.
#[tokio::test]
async fn clear_discards_the_turn_and_keeps_the_session() {
    let addr = serve(ServiceMode::Offline, RouterLimits::default()).await;
    let mut ws = configured(addr).await;
    for _ in 0..2 {
        ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
        send(
            &mut ws,
            serde_json::json!({"type": "input_audio_buffer.clear"}),
        )
        .await;
        let cleared = next_event(&mut ws)
            .await
            .expect("the session ended on clear");
        assert_eq!(cleared["type"], "input_audio_buffer.cleared", "{cleared}");
    }
}

/// The audio of an offline turn is held to the limit however it is sent.  The
/// message that opens a turn was not: a recording over the limit was refused in
/// pieces, and transcribed whole as one message.
#[tokio::test]
async fn an_offline_turn_is_held_to_the_audio_limit() {
    // 16-bit samples to a message, at the session's rate; and when the turn is
    // refused: as the audio arrives, at the commit, or never.
    #[derive(Debug, PartialEq)]
    enum Refused {
        AtOnce,
        AtCommit,
        Never,
    }
    let cases: [(usize, &[usize], Refused); 7] = [
        (RATE, &[AUDIO_LIMIT + 1], Refused::AtOnce),
        (RATE, &[AUDIO_LIMIT, 1], Refused::AtOnce),
        (RATE, &[AUDIO_LIMIT], Refused::Never),
        (RATE, &[1, AUDIO_LIMIT - 1], Refused::Never),
        // At another rate it is the audio at the model's that counts.  The
        // resampler holds the end of it back until the commit.
        (RATE / 2, &[AUDIO_LIMIT], Refused::AtOnce),
        (RATE / 2, &[AUDIO_LIMIT / 2 + 1], Refused::AtCommit),
        (RATE / 2, &[AUDIO_LIMIT / 2], Refused::Never),
    ];
    let addr = serve(ServiceMode::Offline, RouterLimits::default()).await;
    for (rate, messages, refused) in cases {
        let case = format!("{messages:?} samples at {rate} Hz");
        let mut ws = connect(addr).await.unwrap();
        send(
            &mut ws,
            json!({"type": "session.update", "session": {"sample_rate": rate}}),
        )
        .await;
        next_event(&mut ws).await.unwrap(); // session.updated

        // A turn that was discarded does not count towards the next.
        ws.send(Message::binary(vec![0u8; AUDIO_LIMIT]))
            .await
            .unwrap();
        send(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
        next_event(&mut ws).await.unwrap(); // input_audio_buffer.cleared

        for samples in messages {
            ws.send(Message::binary(vec![0u8; samples * 2]))
                .await
                .unwrap();
        }
        if refused != Refused::AtOnce {
            assert_quiet(&mut ws, Duration::from_millis(50)).await;
            commit(&mut ws).await;
        }
        let event = next_event(&mut ws).await.expect(&case);
        if refused == Refused::Never {
            assert_eq!(
                event["type"], "input_audio_buffer.committed",
                "{case}: {event}"
            );
            continue;
        }
        assert_eq!(
            event["error"]["type"], "invalid_request_error",
            "{case}: {event}"
        );
        assert_eq!(
            event["error"]["message"], "audio exceeds the 32000-sample limit",
            "{case}: {event}"
        );
        assert!(ends_with_a_close_frame(&mut ws).await, "{case}");
    }
}

/// The audio format cannot change under audio already taken at the old one.
#[tokio::test]
async fn a_format_change_during_a_turn_ends_the_session() {
    let addr = serve(ServiceMode::Offline, RouterLimits::default()).await;
    let mut ws = configured(addr).await;
    ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
    // Anything but the format is taken, for the next turn.
    send(
        &mut ws,
        serde_json::json!({"type": "session.update", "session": {"language": "fr"}}),
    )
    .await;
    let updated = next_event(&mut ws).await.unwrap();
    assert_eq!(updated["type"], "session.updated", "{updated}");
    assert_eq!(updated["session"]["language"], "fr");

    send(
        &mut ws,
        serde_json::json!({"type": "session.update", "session": {"sample_rate": 8000}}),
    )
    .await;
    let err = next_event(&mut ws)
        .await
        .expect("the session went on at a new rate");
    assert_eq!(
        err["type"], "error",
        "told it was updated, then that it was not: {err}"
    );
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("cannot change while a turn is open"));
}

/// A client told its session is over is usually still sending audio.  The
/// socket used to be dropped with those frames unread, which resets the
/// connection: the client's next send failed, and a client that is sending
/// finds out from that failure, not from the error event that said why.
#[tokio::test]
async fn a_client_still_sending_is_told_why_its_session_ended() {
    let addr = serve(ServiceMode::Streaming, RouterLimits::default()).await;
    for _ in 0..10 {
        let mut ws = connect(addr).await.unwrap();
        // The first chunk opens a turn, which a pool with no workers refuses;
        // the rest are sent while, and after, the refusal comes back.
        for n in 0..300 {
            ws.send(Message::binary(vec![0u8; 3200]))
                .await
                .unwrap_or_else(|e| panic!("send {n} failed under the closing session: {e}"));
            tokio::time::sleep(Duration::from_micros(200)).await;
        }
        let mut told = false;
        while let Some(event) = next_event(&mut ws).await {
            told |= event["type"] == "error";
        }
        assert!(told, "the session ended and the client never read why");
    }
}

// ---------------------------------------------------------------------------
// A message that is too large
// ---------------------------------------------------------------------------

/// The most one WebSocket frame may hold, and the most a message may in all.
const FRAME_LIMIT: usize = 16 << 20;
const MESSAGE_LIMIT: usize = 64 << 20;

/// Send all of `message` before reading a word, as a client with a blocking
/// socket does.
async fn send_whole(ws: &mut Client, message: Message, case: &str) {
    ws.send(message)
        .await
        .unwrap_or_else(|e| panic!("{case}: the connection failed under the client's write: {e}"));
}

/// Assert the session ends saying that a message of `size` bytes is over
/// `limit`, in the error event and in the close.
async fn assert_too_large(ws: &mut Client, size: usize, limit: usize, case: &str) {
    let err = next_event(ws)
        .await
        .unwrap_or_else(|| panic!("{case}: the session ended without saying why"));
    assert_eq!(
        err["error"]["type"], "invalid_request_error",
        "{case}: {err}"
    );
    let message = err["error"]["message"].as_str().unwrap();
    for named in [size, limit] {
        assert!(message.contains(&named.to_string()), "{case}: {err}");
    }
    assert_eq!(close_code(ws).await, Some(1009), "{case}");
}

/// The session used to end without a word, and the connection with it: the
/// client, still sending the message, was told only that its write had failed.
#[tokio::test]
async fn a_message_that_is_too_large_ends_the_session_saying_so() {
    for mode in [ServiceMode::Streaming, ServiceMode::Offline] {
        for during_a_turn in [false, true] {
            let case = format!("{mode:?}, during a turn {during_a_turn}");
            let addr = match mode {
                ServiceMode::Streaming => serve_engine(&[], false, ModelInfo::default()).await.0,
                ServiceMode::Offline => serve(mode, RouterLimits::default()).await,
            };
            let mut ws = connect(addr).await.unwrap();
            if during_a_turn {
                ws.send(Message::binary(vec![0u8; 3200])).await.unwrap();
            }
            let size = FRAME_LIMIT + 2;
            send_whole(&mut ws, Message::binary(vec![0u8; size]), &case).await;
            assert_too_large(&mut ws, size, FRAME_LIMIT, &case).await;
        }
    }
}

/// A message its client splits into frames is held to a limit of its own, and
/// one of exactly the limit is read.
#[tokio::test]
async fn a_message_in_several_frames_has_a_limit_of_its_own() {
    for frames in [MESSAGE_LIMIT / FRAME_LIMIT, MESSAGE_LIMIT / FRAME_LIMIT + 1] {
        let case = format!("{frames} frames");
        let addr = serve(ServiceMode::Offline, RouterLimits::default()).await;
        let mut ws = connect(addr).await.unwrap();
        for n in 0..frames {
            let kind = if n == 0 { Data::Binary } else { Data::Continue };
            let last = n + 1 == frames;
            let frame = Frame::message(vec![0u8; FRAME_LIMIT], OpCode::Data(kind), last);
            send_whole(&mut ws, Message::Frame(frame), &case).await;
        }
        let size = frames * FRAME_LIMIT;
        if size > MESSAGE_LIMIT {
            assert_too_large(&mut ws, size, MESSAGE_LIMIT, &case).await;
        } else {
            // Read, and then too long as audio.
            let err = next_event(&mut ws).await.expect("nothing came back");
            let message = err["error"]["message"].as_str().unwrap();
            assert!(message.contains("sample limit"), "{case}: {err}");
        }
    }
}

/// A session that ended for another reason is still being sent audio, which may
/// be too large as well.
#[tokio::test]
async fn a_message_that_is_too_large_does_not_hide_an_earlier_refusal() {
    let addr = serve(ServiceMode::Offline, RouterLimits::default()).await;
    let mut ws = connect(addr).await.unwrap();
    ws.send(Message::text("{not json")).await.unwrap();
    send_whole(
        &mut ws,
        Message::binary(vec![0u8; FRAME_LIMIT + 2]),
        "after a refusal",
    )
    .await;
    let err = next_event(&mut ws)
        .await
        .expect("the session ended without saying why");
    let message = err["error"]["message"].as_str().unwrap();
    assert!(message.contains("malformed JSON"), "{err}");
    assert!(ends_with_a_close_frame(&mut ws).await);
}

// ---------------------------------------------------------------------------
// Turns the engine ends, with the test for an engine
// ---------------------------------------------------------------------------

const RATE: usize = 16_000;

/// An engine that hears sample numbers.  Every sample of a session is its own
/// index, and a transcript is the range its stream read: `0..40000`.
///
/// It reads 0.64 s of each stream a tick.  The n-th it is given it ends after
/// `ends[n]` samples, as a speech detector would; one past those, with its
/// audio.
struct Engine {
    client: Arc<EngineClient>,
    ends: VecDeque<usize>,
    /// Whether it sends partials, which say how far it has read.
    partials: bool,
    streams: Vec<Stream>,
    fed: Arc<Fed>,
}

struct Stream {
    request_id: String,
    end: usize,
    audio: Vec<f32>,
    read: usize,
    closed: bool,
}

/// What an [`Engine`] was given.
#[derive(Default)]
struct Fed {
    streams: AtomicUsize,
    samples: AtomicUsize,
    /// The most of one stream it held unread.
    most_unread: AtomicUsize,
}

impl Engine {
    async fn run(mut self, mut commands: mpsc::Receiver<CmdEnvelope>) {
        let mut tick = tokio::time::interval(Duration::from_millis(2));
        loop {
            tokio::select! {
                command = commands.recv() => match command {
                    Some(command) => self.take(command),
                    None => return,
                },
                _ = tick.tick() => self.step().await,
            }
        }
    }

    fn take(&mut self, command: CmdEnvelope) {
        match command.cmd {
            Cmd::CreateStreaming { request_id, .. } => {
                self.fed.streams.fetch_add(1, Ordering::Relaxed);
                self.streams.push(Stream {
                    request_id,
                    end: self.ends.pop_front().unwrap_or(usize::MAX),
                    audio: Vec::new(),
                    read: 0,
                    closed: false,
                });
            }
            Cmd::FeedChunk {
                request_id,
                is_last,
            } => {
                let audio = command.payload.unwrap_or_default();
                let audio = audio.as_chunks::<4>().0.iter().copied();
                // One it has ended already may still be fed.
                let mut live = self.streams.iter_mut();
                if let Some(stream) = live.find(|s| s.request_id == request_id) {
                    let before = stream.audio.len();
                    stream.audio.extend(audio.map(f32::from_le_bytes));
                    stream.closed |= is_last;
                    let new = stream.audio.len() - before;
                    self.fed.samples.fetch_add(new, Ordering::Relaxed);
                    self.fed
                        .most_unread
                        .fetch_max(stream.audio.len() - stream.read, Ordering::Relaxed);
                }
            }
            Cmd::Cancel { request_id } => self.streams.retain(|s| s.request_id != request_id),
            other => panic!("not for a streaming engine: {other:?}"),
        }
    }

    async fn step(&mut self) {
        for mut stream in std::mem::take(&mut self.streams) {
            let before = stream.read;
            stream.read = (before + RATE * 64 / 100)
                .min(stream.end)
                .min(stream.audio.len());
            let whole = stream.closed && stream.read == stream.audio.len();
            let seconds = stream.read as f64 / RATE as f64;
            let over = whole || stream.read == stream.end;
            if over {
                self.say(json!({
                    "type": "Final",
                    "request_id": stream.request_id,
                    "text": range(&stream.audio[..stream.read]),
                    "tokens": [],
                    "speech_events": [
                        {"kind": "speech_started", "time": 0.0},
                        {"kind": "speech_stopped", "time": seconds},
                    ],
                    "audio_read_s": seconds,
                }))
                .await;
                continue;
            }
            if self.partials && stream.read > before {
                self.say(json!({
                    "type": "Partial",
                    "request_id": stream.request_id,
                    "text": "",
                    "tokens": [],
                    "audio_read_s": seconds,
                }))
                .await;
            }
            self.streams.push(stream);
        }
    }

    async fn say(&self, event: Value) {
        let event: Event = serde_json::from_value(event).unwrap();
        self.client.router().route(event).await;
    }
}

/// The sample numbers of `audio`, as the range they are if they are one.
fn range(audio: &[f32]) -> String {
    let first = audio.first().map_or(0, |&v| v as usize);
    match (first..).zip(audio).find(|(i, &v)| *i != v as usize) {
        None => format!("{first}..{}", first + audio.len()),
        Some((i, v)) => format!("{v} where {i} should be"),
    }
}

/// A streaming server on an [`Engine`], and what that was given.
async fn serve_engine(ends: &[usize], partials: bool, model: ModelInfo) -> (SocketAddr, Arc<Fed>) {
    let (client, commands) = EngineClient::without_engine(EngineClientConfig::new("t"));
    let client = Arc::new(client);
    let fed = Arc::new(Fed::default());
    let engine = Engine {
        client: Arc::clone(&client),
        ends: ends.iter().copied().collect(),
        partials,
        streams: Vec::new(),
        fed: Arc::clone(&fed),
    };
    tokio::spawn(engine.run(commands));
    let pool = EnginePool::new(vec![client]);
    let limits = RouterLimits::default();
    let addr = serve_on(pool, model, ServiceMode::Streaming, limits).await;
    (addr, fed)
}

/// A session that sends sample numbers.
async fn numbered(addr: SocketAddr, turn_detection: Value) -> Client {
    let mut ws = connect(addr).await.unwrap();
    send(
        &mut ws,
        json!({"type": "session.update", "session": {
            "encoding": "LINEAR32F", "sample_rate": RATE, "turn_detection": turn_detection,
        }}),
    )
    .await;
    let updated = next_event(&mut ws).await.unwrap();
    assert_eq!(updated["type"], "session.updated", "{updated}");
    ws
}

fn server_vad() -> Value {
    json!({"type": "server_vad"})
}

/// An engine whose cache for a stream is full after `seconds` of its audio.
fn holds(seconds: f64) -> ModelInfo {
    ModelInfo {
        max_stream_seconds: Some(seconds),
        ..Default::default()
    }
}

/// Send the session's samples `range`, `chunk` to a message.
async fn send_samples(ws: &mut Client, range: Range<usize>, chunk: usize) {
    for start in range.clone().step_by(chunk) {
        let samples = start..(start + chunk).min(range.end);
        let bytes: Vec<u8> = samples.flat_map(|i| (i as f32).to_le_bytes()).collect();
        ws.send(Message::binary(bytes)).await.unwrap();
    }
}

async fn commit(ws: &mut Client) {
    send(ws, json!({"type": "input_audio_buffer.commit"})).await;
}

/// The session's next `n` transcripts.  Each must be of the item committed last
/// before it, and its speech must be where in the session its samples were.
async fn transcripts(ws: &mut Client, n: usize) -> Vec<String> {
    let mut heard = Vec::new();
    let (mut item, mut speech) = (Value::Null, (Value::Null, Value::Null));
    while heard.len() < n {
        let event = next_event(ws).await.expect("the session ended");
        match event["type"].as_str().unwrap() {
            "input_audio_buffer.speech_started" => speech.0 = event["audio_start_ms"].clone(),
            "input_audio_buffer.speech_stopped" => speech.1 = event["audio_end_ms"].clone(),
            "input_audio_buffer.committed" => item = event["item_id"].clone(),
            "conversation.item.input_audio_transcription.completed" => {
                assert_eq!(event["item_id"], item, "{event}");
                let text = event["transcript"].as_str().unwrap();
                let (from, to) = text.split_once("..").unwrap_or_else(|| panic!("{text}"));
                let ms = |sample: &str| json!((sample.parse::<f64>().unwrap() / 16.0).round());
                assert_eq!(speech.0.as_f64(), ms(from).as_f64(), "{text}");
                assert_eq!(speech.1.as_f64(), ms(to).as_f64(), "{text}");
                heard.push(text.to_owned());
            }
            _ => panic!("after {heard:?}: {event}"),
        }
    }
    heard
}

/// Assert a commit now has nothing behind it.
async fn assert_nothing_left(ws: &mut Client) {
    commit(ws).await;
    let err = next_event(ws).await.unwrap();
    assert_eq!(
        err["error"]["code"], "input_audio_buffer_commit_empty",
        "{err}"
    );
}

/// The engine ends a turn with more of the recording in its hands, and what it
/// had not read went with it: a recording sent at once came back as its first
/// utterance, or as much as fits in the engine's cache.
#[tokio::test]
async fn a_recording_is_heard_whole_at_any_pace() {
    let total = 12 * RATE + 7;
    let by_default = ModelInfo {
        vad_mode: Some("endpoint".into()),
        ..Default::default()
    };
    // Turns end at a pause for a session that asks for it, and on a server set
    // to; and on any whose cache is full, be that earlier or later than it said.
    for (model, detection) in [
        (ModelInfo::default(), server_vad()),
        (by_default, Value::Null),
        (holds(5.0), Value::Null),
    ] {
        for partials in [true, false] {
            for chunk in [total, RATE, 320] {
                // The second is longer than the audio sent ahead of an engine
                // that does not say how far it has read.
                let ends = [40_000, 140_000, 8_000];
                let (addr, _) = serve_engine(&ends, partials, model.clone()).await;
                let mut ws = numbered(addr, detection.clone()).await;
                send_samples(&mut ws, 0..total, chunk).await;
                commit(&mut ws).await;
                assert_eq!(
                    transcripts(&mut ws, 4).await,
                    [
                        "0..40000",
                        "40000..180000",
                        "180000..188000",
                        "188000..192007"
                    ],
                    "{detection}, partials {partials}, {chunk} samples to a message"
                );
                assert_nothing_left(&mut ws).await;
            }
        }
    }
}

/// What is sent past the end of a turn is sent again in the next.  With nothing
/// to bound it, sixty turns of two minutes sent at once are an hour of audio.
#[tokio::test]
async fn a_long_recording_is_not_sent_again_with_every_turn() {
    let (turns, turn) = (60, 2 * RATE);
    for (model, detection) in [
        (ModelInfo::default(), server_vad()),
        (holds(2.0), Value::Null),
    ] {
        // What a turn on a full cache is sure to read is sent besides.
        let ahead = 8 * RATE;
        let unread = ahead + model.max_stream_seconds.map_or(0, |_| turn);
        let (addr, fed) = serve_engine(&vec![turn; turns], true, model).await;
        let mut ws = numbered(addr, detection).await;
        send_samples(&mut ws, 0..turns * turn, RATE).await;
        let heard = transcripts(&mut ws, turns).await;
        assert_eq!(heard[turns - 1], "1888000..1920000");

        assert!(fed.most_unread.load(Ordering::Relaxed) <= unread);
        let samples = fed.samples.load(Ordering::Relaxed);
        assert!(samples <= turns * (turn + ahead), "{samples} samples");
    }
}

/// Only its commit ends such a turn, or an engine whose cache it does not fill,
/// so there is nothing to wait for.
#[tokio::test]
async fn a_turn_only_the_client_ends_is_sent_to_the_engine_at_once() {
    for model in [ModelInfo::default(), holds(60.0)] {
        let (addr, fed) = serve_engine(&[], false, model).await;
        let mut ws = numbered(addr, Value::Null).await;
        send_samples(&mut ws, 0..30 * RATE, 30 * RATE).await;
        commit(&mut ws).await;
        assert_eq!(transcripts(&mut ws, 1).await, ["0..480000"]);
        assert_eq!(fed.most_unread.load(Ordering::Relaxed), 30 * RATE);
    }
}

/// At real time a turn ends inside the client's last chunk.  What is left of
/// that is the start of the next turn, which waits for the client: one opened on
/// it would hold an engine stream for a client that may have said its last.
#[tokio::test]
async fn the_end_of_a_chunk_past_a_turn_begins_the_next() {
    for (model, detection) in [
        (ModelInfo::default(), server_vad()),
        (holds(2.5), Value::Null),
    ] {
        let (addr, fed) = serve_engine(&[40_000, 10_000], true, model).await;
        let mut ws = numbered(addr, detection).await;
        send_samples(&mut ws, 0..38_400, 320).await;
        send_samples(&mut ws, 38_400..44_000, 5_600).await;
        assert_eq!(transcripts(&mut ws, 1).await, ["0..40000"]);
        assert_quiet(&mut ws, Duration::from_millis(100)).await;
        assert_eq!(fed.streams.load(Ordering::Relaxed), 1);

        send_samples(&mut ws, 44_000..52_000, 320).await;
        assert_eq!(transcripts(&mut ws, 1).await, ["40000..50000"]);
        // A commit asks for what there is, short or not.
        commit(&mut ws).await;
        assert_eq!(transcripts(&mut ws, 1).await, ["50000..52000"]);
        assert_nothing_left(&mut ws).await;
    }
}

/// `clear` is of everything the client sent, whoever holds it.
#[tokio::test]
async fn clear_drops_what_no_finished_turn_has_read() {
    let (addr, _) = serve_engine(&[40_000], true, ModelInfo::default()).await;
    let mut ws = numbered(addr, server_vad()).await;
    send_samples(&mut ws, 0..30 * RATE, RATE).await;
    assert_eq!(transcripts(&mut ws, 1).await, ["0..40000"]);
    send(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
    let cleared = next_event(&mut ws).await.unwrap();
    assert_eq!(cleared["type"], "input_audio_buffer.cleared", "{cleared}");
    assert_nothing_left(&mut ws).await;

    // The session's clock went on.
    send_samples(&mut ws, 30 * RATE..32 * RATE, RATE).await;
    commit(&mut ws).await;
    assert_eq!(transcripts(&mut ws, 1).await, ["480000..512000"]);
}
