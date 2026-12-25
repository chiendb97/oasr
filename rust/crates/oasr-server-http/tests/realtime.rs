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
//! fails at once — which is how these tell *when* the server tried.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use oasr_asr::DecodePool;
use oasr_engine_client::EnginePool;
use oasr_server_http::{build_router, RouterLimits, ServerState, ServiceMode, SessionTracker};
use serde_json::Value;
use tokio::net::TcpStream;
use tokio::sync::Semaphore;
use tokio_tungstenite::tungstenite::{self, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

type Client = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Long enough for any reply on loopback, short against the test timeout.
const REPLY: Duration = Duration::from_secs(5);

async fn serve(mode: ServiceMode, limits: RouterLimits) -> SocketAddr {
    let state = Arc::new(ServerState {
        pool: Arc::new(EnginePool::new(Vec::new())),
        prometheus: None,
        service_mode: mode,
        sample_rate: 16_000,
        max_body_bytes: 1024 * 1024,
        max_audio_samples: Some(16_000 * 60),
        decode_pool: DecodePool::new(2),
        served_model_names: Vec::new(),
        model_id: "/ckpt/test".into(),
        model: oasr_wire::ModelInfo::default(),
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
