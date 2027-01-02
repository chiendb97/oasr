// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Route-level tests against the real axum router.
//!
//! The engine needs a Python interpreter, so these run against an [`EnginePool`]
//! with **no workers**: everything up to the submit is exercised for real —
//! routing, multipart parsing, model validation, audio decode, body limits,
//! response and error shapes — and the submit itself fails with
//! `RESOURCE_EXHAUSTED`.  That boundary is exactly right for what is being
//! checked: a request that reaches the submit is a request whose upload was
//! parsed and whose audio decoded, which is what the two new endpoints add.
//!
//! Reaching 503 is therefore the *success* condition in several tests below,
//! and the tests that assert 4xx prove the request was rejected before it ever
//! got there.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use futures::StreamExt; // `chain`
use oasr_asr::{AudioBudget, DecodePool};
use oasr_engine_client::EnginePool;
use oasr_server_http::{build_router, RouterLimits, ServerState, ServiceMode};
use oasr_wire::auth::ApiKey;
use serde_json::Value;
use tower::ServiceExt; // `oneshot`

const BOUNDARY: &str = "----oasrtestboundary";

fn state(mode: ServiceMode, served: &[&str]) -> Arc<ServerState> {
    Arc::new(ServerState {
        pool: Arc::new(EnginePool::new(Vec::new())),
        prometheus: None,
        service_mode: mode,
        sample_rate: 16_000,
        max_body_bytes: 1024 * 1024,
        max_audio_samples: Some(16_000 * 60),
        decode_pool: DecodePool::new(2),
        served_model_names: served.iter().map(|s| (*s).to_owned()).collect(),
        model_id: "/ckpt/u2pp-conformer".into(),
        model: oasr_wire::ModelInfo::default(),
    })
}

fn router(mode: ServiceMode, served: &[&str]) -> axum::Router {
    build_router(state(mode, served), RouterLimits::default())
}

/// A valid 16 kHz mono 16-bit WAV of `n` samples, built by hand so the test
/// needs no encoder and no fixture path.
fn wav(n: usize) -> Vec<u8> {
    wav_at(n, 16_000)
}

/// [`wav`] at `rate` Hz.
fn wav_at(n: usize, rate: u32) -> Vec<u8> {
    let data_len = (n * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(2 * rate).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n {
        out.extend_from_slice(&(((i % 100) as i16) * 100).to_le_bytes());
    }
    out
}

/// Build a multipart body from `(name, value)` text parts plus an optional file.
fn multipart(parts: &[(&str, &str)], file: Option<(&str, &str, &[u8])>) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in parts {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    if let Some((filename, content_type, bytes)) = file {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
                 Content-Type: {content_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

/// A raw-body request for the Google-shaped route (config in the query string).
fn raw_body(path: &str, bytes: &[u8]) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .body(Body::from(bytes.to_vec()))
        .expect("build request")
}

fn upload(path: &str, parts: &[(&str, &str)], file: Option<(&str, &str, &[u8])>) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(multipart(parts, file)))
        .expect("build request")
}

async fn send(router: axum::Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = router.oneshot(req).await.expect("router response");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

fn json(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("expected JSON, got {body:?}: {e}"))
}

// ---------------------------------------------------------------------------
// Operability + models
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_answers_while_the_engine_is_down() {
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        Request::builder()
            .uri("/healthz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, "ok");

    // Readiness tracks the *engine*, which has no workers here.
    let (status, _) = send(
        router(ServiceMode::Offline, &[]),
        Request::builder()
            .uri("/readyz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

/// A long upload's decode must not hold the worker the probes run on.  A
/// current-thread runtime has exactly one: decoded inline, the upload kept
/// `/healthz` waiting until it was done, which is how a few long uploads
/// stalled a server's own health checks.
#[tokio::test(flavor = "current_thread")]
async fn health_answers_while_an_upload_decodes() {
    let app = router(ServiceMode::Offline, &[]);
    // Half a MiB of 8 kHz LINEAR16, resampled to the model's 16 kHz.
    let audio: Vec<u8> = (0..256 * 1024)
        .flat_map(|i| (((i % 200) as i16) * 100).to_le_bytes())
        .collect();
    let upload = tokio::spawn(send(
        app.clone(),
        Request::builder()
            .method("POST")
            .uri("/v1/speech:recognize?encoding=LINEAR16&sample_rate=8000")
            .body(Body::from(audio))
            .unwrap(),
    ));
    // Let the upload run until it waits on something.
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let (status, body) = send(
        app,
        Request::builder()
            .uri("/healthz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, "ok"));
    assert!(
        !upload.is_finished(),
        "the probe was answered only after the upload's decode had finished"
    );
    // Decoded, then refused by the engine pool, which has no workers here.
    let (status, body) = upload.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
}

#[tokio::test]
async fn models_lists_the_checkpoint_and_its_aliases() {
    let (status, body) = send(
        router(ServiceMode::Offline, &["whisper-1"]),
        Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let v = json(&body);
    assert_eq!(v["object"], "list", "OpenAI clients branch on this");
    let ids: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["/ckpt/u2pp-conformer", "whisper-1"]);
    assert_eq!(v["data"][0]["object"], "model");
}

// ---------------------------------------------------------------------------
// POST /v1/audio/transcriptions
// ---------------------------------------------------------------------------

/// The whole point of the endpoint: a plain multipart upload is parsed, its
/// audio decoded, and the request handed to the engine.  With no workers the
/// engine leg fails — reaching *that* failure is the assertion.
#[tokio::test]
async fn a_wav_upload_is_decoded_and_submitted() {
    let audio = wav(16_000);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[("model", "whisper-1"), ("response_format", "json")],
            Some(("speech.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "upload parsed and decoded; only the engine leg should fail: {body}"
    );
    assert_eq!(json(&body)["error"]["type"], "server_error");
}

#[tokio::test]
async fn a_missing_file_part_is_a_400_naming_the_param() {
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload("/v1/audio/transcriptions", &[("model", "whisper-1")], None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let v = json(&body);
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "file");
}

/// Undecodable bytes must be rejected before admission, not turned into a
/// transcript of noise.
#[tokio::test]
async fn an_undecodable_upload_is_rejected() {
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[],
            Some(("notes.txt", "text/plain", b"this is not audio")),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json(&body)["error"]["param"], "file");
}

/// `--served-model-name` turns an unknown `model` into a 404, as OpenAI does.
#[tokio::test]
async fn an_unknown_model_is_404_when_names_are_declared() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &["whisper-1"]),
        upload(
            "/v1/audio/transcriptions",
            &[("model", "gpt-4o-transcribe")],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json(&body)["error"]["param"], "model");
}

/// With no names declared — the single-model default — *any* `model` is
/// accepted, which is what makes "change one base URL" true for a client
/// hardcoded to `whisper-1`.
#[tokio::test]
async fn any_model_name_is_accepted_by_default() {
    let audio = wav(1_600);
    let (status, _) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[("model", "gpt-4o-transcribe")],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "reached the engine"
    );
}

/// A worker-less pool returns 503 after `word` granularity reaches submission,
/// proving the route does not reject it.  Whether the active decode family can
/// align is decided at engine admission.
#[tokio::test]
async fn word_granularity_reaches_the_engine() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
            ],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
}

/// A router whose engine says it can time words offline.
fn timing_router() -> axum::Router {
    let mut st = state(ServiceMode::Offline, &[]);
    Arc::get_mut(&mut st).unwrap().model.word_timings = vec!["offline".into()];
    build_router(st, RouterLimits::default())
}

/// Timed segments are cut from word timings.  On an engine that has none the
/// request used to be answered with one segment spanning the file, which is
/// not what was asked for.
#[tokio::test]
async fn segment_granularity_is_served_from_word_timings_or_refused() {
    let audio = wav(1_600);
    let request = || {
        upload(
            "/v1/audio/transcriptions",
            &[
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "segment"),
            ],
            Some(("a.wav", "audio/wav", &audio)),
        )
    };
    let (status, body) = send(timing_router(), request()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    let (status, body) = send(router(ServiceMode::Offline, &[]), request()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let error = &json(&body)["error"];
    assert_eq!(error["param"], "timestamp_granularities");
    assert!(error["message"].as_str().unwrap().contains("word timings"));
}

/// Every field of OpenAI's transcription request, and what this server does
/// with it: acts on it (the request reaches the engine, which this harness
/// refuses with 503), or refuses it by name (400).  Nothing is read and dropped.
#[tokio::test]
async fn every_request_field_is_acted_on_or_refused() {
    let audio = wav(1_600);
    let file = Some(("a.wav", "audio/wav", &audio[..]));
    const ACTED_ON: StatusCode = StatusCode::SERVICE_UNAVAILABLE;
    const REFUSED: StatusCode = StatusCode::BAD_REQUEST;
    /// The form fields sent, the status wanted, and the field a refusal names.
    type Case<'a> = (&'a [(&'a str, &'a str)], StatusCode, &'a str);
    let cases: &[Case] = &[
        (&[], ACTED_ON, ""),
        (&[("model", "whisper-1")], ACTED_ON, ""),
        (&[("language", "en")], ACTED_ON, ""),
        (&[("prompt", "Ada Lovelace")], ACTED_ON, ""),
        (&[("temperature", "0.2")], ACTED_ON, ""),
        (&[("temperature", "0")], ACTED_ON, ""),
        (&[("response_format", "json")], ACTED_ON, ""),
        (&[("response_format", "text")], ACTED_ON, ""),
        (&[("response_format", "srt")], ACTED_ON, ""),
        (&[("response_format", "vtt")], ACTED_ON, ""),
        (&[("response_format", "verbose_json")], ACTED_ON, ""),
        (&[("stream", "true")], ACTED_ON, ""),
        (&[("stream", "True")], ACTED_ON, ""),
        (&[("stream", "false")], ACTED_ON, ""),
        (&[("include[]", "")], ACTED_ON, ""),
        (
            &[
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
            ],
            ACTED_ON,
            "",
        ),
        (
            &[
                ("response_format", "verbose_json"),
                ("chunking_strategy", "auto"),
            ],
            ACTED_ON,
            "",
        ),
        // ---- refused, each by its own name ----
        (&[("stream", "maybe")], REFUSED, "stream"),
        (&[("temperature", "warm")], REFUSED, "temperature"),
        (&[("temperature", "-1")], REFUSED, "temperature"),
        (&[("temperature", "NaN")], REFUSED, "temperature"),
        (&[("temperature", "101")], REFUSED, "temperature"),
        (
            &[("response_format", "diarized_json")],
            REFUSED,
            "response_format",
        ),
        (&[("include[]", "logprobs")], REFUSED, "include"),
        (
            &[("known_speaker_names[]", "ada")],
            REFUSED,
            "known_speaker_names",
        ),
        (
            &[("known_speaker_references[]", "data:...")],
            REFUSED,
            "known_speaker_references",
        ),
        (
            &[("timestamp_granularities[]", "word")],
            REFUSED,
            "timestamp_granularities",
        ),
        (
            &[("chunking_strategy", "auto")],
            REFUSED,
            "chunking_strategy",
        ),
        (&[("language", "not a tag!")], REFUSED, "language"),
        (&[("voice", "alloy")], REFUSED, "voice"),
        (&[("beam_size", "5")], REFUSED, "beam_size"),
    ];
    for (fields, want, param) in cases {
        let (status, body) = send(
            router(ServiceMode::Offline, &[]),
            upload("/v1/audio/transcriptions", fields, file),
        )
        .await;
        assert_eq!(status, *want, "{fields:?}: {body}");
        if *want == REFUSED {
            assert_eq!(json(&body)["error"]["param"], *param, "{fields:?}: {body}");
        }
    }
}

/// The parameter only means something for `verbose_json`; the other formats
/// have nowhere to render an array.  Saying so beats accepting it and returning
/// `{"text": ...}`, which a client cannot distinguish from "no words found".
#[tokio::test]
async fn granularities_outside_verbose_json_are_rejected() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[
                ("response_format", "json"),
                ("timestamp_granularities[]", "word"),
            ],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json(&body)["error"]["param"], "timestamp_granularities");
}

#[tokio::test]
async fn an_unknown_granularity_is_rejected() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "phoneme"),
            ],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json(&body)["error"]["param"], "timestamp_granularities");
}

/// The Google-shaped route carries the same request through its own spelling.
#[tokio::test]
async fn enable_word_time_offsets_reaches_the_engine() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        raw_body(
            "/v1/speech:recognize?encoding=WAV&enable_word_time_offsets=true",
            &audio,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
}

/// `include[]` asks for response fields -- OpenAI's `logprobs` -- this server
/// never produces.  A caller that sent it will look for them, so it is refused
/// rather than read and dropped.
#[tokio::test]
async fn include_is_refused_rather_than_dropped() {
    let audio = wav(1_600);
    for name in ["include[]", "include"] {
        let (status, body) = send(
            router(ServiceMode::Offline, &[]),
            upload(
                "/v1/audio/transcriptions",
                &[(name, "logprobs")],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {body}");
        let v = json(&body);
        assert_eq!(v["error"]["param"], "include");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("logprobs"),
            "{body}"
        );
    }
}

/// An empty `include[]` asks for nothing, so it is no reason to refuse.
#[tokio::test]
async fn an_empty_include_is_not_a_request_for_anything() {
    let audio = wav(16_000);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[("include[]", "")],
            Some(("speech.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "parsed and decoded; only the engine leg should fail: {body}"
    );
}

#[tokio::test]
async fn an_unknown_response_format_is_rejected() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[("response_format", "yaml")],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json(&body)["error"]["param"], "response_format");
}

#[tokio::test]
async fn streaming_rejects_the_formats_that_need_a_total_duration() {
    let audio = wav(1_600);
    for format in ["srt", "vtt", "verbose_json"] {
        let (status, body) = send(
            router(ServiceMode::Offline, &[]),
            upload(
                "/v1/audio/transcriptions",
                &[("stream", "true"), ("response_format", format)],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{format}");
        assert_eq!(json(&body)["error"]["param"], "stream", "{format}");
    }
}

/// A language the server cannot parse must fail the request: dropping it would
/// transcribe in the checkpoint's own language while the client believes
/// otherwise, and nothing in the response would say so.
#[tokio::test]
async fn an_unparseable_language_is_rejected() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[("language", "!!")],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("language"), "{body}");
}

/// The decoded-length ceiling has to fire on the *decoded* waveform, and
/// report a size status rather than a generic 400.
#[tokio::test]
async fn audio_longer_than_the_ceiling_is_413() {
    let mut st = state(ServiceMode::Offline, &[]);
    Arc::get_mut(&mut st).unwrap().max_audio_samples = Some(8_000);
    let audio = wav(16_000); // one second at 16 kHz
    let (status, body) = send(
        build_router(st, RouterLimits::default()),
        upload(
            "/v1/audio/transcriptions",
            &[],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(body.contains("too long"), "{body}");
}

/// `max_audio_samples` is `--max-audio-seconds` at the model's 16 kHz, and an
/// upload is held to it after conversion: one second is one second whatever
/// rate it arrives at.  Counted at the upload's rate, as it was, a 48 kHz
/// second was three seconds and an 8 kHz one half a second.
#[tokio::test]
async fn the_duration_ceiling_holds_whatever_rate_the_upload_has() {
    for (rate, cap, want) in [
        (48_000, 16_000, StatusCode::SERVICE_UNAVAILABLE), // one second under a one-second cap
        (8_000, 8_000, StatusCode::PAYLOAD_TOO_LARGE),     // one second under a half-second cap
    ] {
        let mut st = state(ServiceMode::Offline, &[]);
        Arc::get_mut(&mut st).unwrap().max_audio_samples = Some(cap);
        let audio = wav_at(rate as usize, rate);
        let (status, body) = send(
            build_router(st, RouterLimits::default()),
            upload(
                "/v1/audio/transcriptions",
                &[],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        )
        .await;
        assert_eq!(status, want, "{rate} Hz under a {cap}-sample cap: {body}");
    }
}

/// axum's own multipart default is 2 MiB — an order of magnitude under
/// `--max-audio-mib`, so without the explicit layer the upload route would
/// reject audio the raw-body route on the same server accepts.
#[tokio::test]
async fn the_body_limit_follows_max_audio_mib() {
    let mut st = state(ServiceMode::Offline, &[]);
    Arc::get_mut(&mut st).unwrap().max_body_bytes = 4 * 1024;
    let audio = wav(16_000); // ~32 KiB, well over the 4 KiB cap
    let (status, _) = send(
        build_router(st, RouterLimits::default()),
        upload(
            "/v1/audio/transcriptions",
            &[],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert!(
        status == StatusCode::PAYLOAD_TOO_LARGE || status == StatusCode::BAD_REQUEST,
        "an over-sized body must be refused, got {status}"
    );
}

/// The translations route exists and is distinct from transcriptions.
#[tokio::test]
async fn the_translations_route_is_served() {
    let audio = wav(1_600);
    let (status, _) = send(
        router(ServiceMode::Offline, &[]),
        upload(
            "/v1/audio/translations",
            &[],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "reached the engine"
    );
}

/// A streaming-mode server cannot serve a buffered upload; it must say what to
/// use instead.
#[tokio::test]
async fn a_streaming_engine_points_uploads_at_the_websocket() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Streaming, &[]),
        upload(
            "/v1/audio/transcriptions",
            &[],
            Some(("a.wav", "audio/wav", &audio)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("/v1/realtime"), "{body}");
}

// ---------------------------------------------------------------------------
// The Google-shaped route still works
// ---------------------------------------------------------------------------

#[tokio::test]
async fn the_google_shaped_route_is_unchanged() {
    let audio = wav(1_600);
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        Request::builder()
            .method("POST")
            .uri("/v1/speech:recognize?encoding=WAV")
            .body(Body::from(audio))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    // Google's envelope, not OpenAI's — the two surfaces keep their own shapes.
    assert_eq!(json(&body)["error"]["status"], "RESOURCE_EXHAUSTED");
}

/// Zero is "not set"; every other value is range-checked.  A negative value or
/// NaN was taken for zero, and the request decoded greedily with nothing said.
#[tokio::test]
async fn the_google_shaped_route_refuses_a_sampling_option_out_of_range() {
    const REFUSED: StatusCode = StatusCode::BAD_REQUEST;
    const ACTED_ON: StatusCode = StatusCode::SERVICE_UNAVAILABLE;
    let audio = wav(1_600);
    for (options, want, named) in [
        ("temperature=0&top_p=0", ACTED_ON, ""),
        ("temperature=0.5&top_p=0.9", ACTED_ON, ""),
        ("temperature=-0.5", REFUSED, "temperature"),
        ("temperature=NaN", REFUSED, "temperature"),
        ("top_p=-0.5", REFUSED, "top_p"),
        ("top_p=NaN", REFUSED, "top_p"),
        ("top_p=1.5", REFUSED, "top_p"),
    ] {
        let path = format!("/v1/speech:recognize?encoding=WAV&{options}");
        let (status, body) = send(router(ServiceMode::Offline, &[]), raw_body(&path, &audio)).await;
        assert_eq!(status, want, "{options}: {body}");
        assert!(body.contains(named), "{options}: {body}");
    }
}

/// New codecs must be reachable from the query-string surface too, not only
/// from the uploads.
#[tokio::test]
async fn the_google_shaped_route_accepts_the_new_encodings() {
    for (encoding, body) in [
        ("MULAW", vec![0xFFu8; 800]),
        ("ALAW", vec![0xD5u8; 800]),
        ("AUTO", wav(800)),
    ] {
        let (status, text) = send(
            router(ServiceMode::Offline, &[]),
            Request::builder()
                .method("POST")
                .uri(format!(
                    "/v1/speech:recognize?encoding={encoding}&sample_rate=8000"
                ))
                .body(Body::from(body))
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{encoding} should decode and reach the engine: {text}"
        );
    }
}

/// A codec no build decodes is named as unimplemented, not as a decode failure.
#[tokio::test]
async fn a_codec_nothing_decodes_reports_unimplemented_rather_than_a_decode_failure() {
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        Request::builder()
            .method("POST")
            .uri("/v1/speech:recognize?encoding=AMR_WB")
            .body(Body::from(vec![0u8; 64]))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(json(&body)["error"]["status"], "UNIMPLEMENTED");
}

/// Opus was on that list: a browser's recording (WebM/Opus) was answered 501.
/// It decodes now, declared by name or found in the container.
#[tokio::test]
async fn opus_decodes_and_reaches_the_engine() {
    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../oasr-asr/tests/fixtures");
    for (encoding, file) in [
        ("WEBM_OPUS", "tone.webm"),
        ("OGG_OPUS", "tone.opus"),
        ("AUTO", "tone_48k_stereo.webm"),
    ] {
        let audio = std::fs::read(format!("{FIXTURES}/{file}")).unwrap();
        let (status, text) = send(
            router(ServiceMode::Offline, &[]),
            Request::builder()
                .method("POST")
                .uri(format!("/v1/speech:recognize?encoding={encoding}"))
                .body(Body::from(audio))
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{encoding} ({file}) should decode and reach the engine: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// CORS
// ---------------------------------------------------------------------------

/// A browser cannot call the API cross-origin without this, which is the whole
/// reason `examples/web` needed a same-origin bridge process.
#[tokio::test]
async fn cors_headers_appear_only_when_configured() {
    let preflight = || {
        Request::builder()
            .method("OPTIONS")
            .uri("/v1/audio/transcriptions")
            .header("origin", "http://localhost:5173")
            .header("access-control-request-method", "POST")
            .body(Body::empty())
            .unwrap()
    };

    let off = build_router(state(ServiceMode::Offline, &[]), RouterLimits::default());
    let resp = off.oneshot(preflight()).await.unwrap();
    assert!(
        resp.headers().get("access-control-allow-origin").is_none(),
        "no CORS layer unless an operator asked for one"
    );

    let on = build_router(
        state(ServiceMode::Offline, &[]),
        RouterLimits {
            cors_allow_origins: vec!["*".into()],
            ..Default::default()
        },
    );
    let resp = on.oneshot(preflight()).await.unwrap();
    assert_eq!(
        resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );
}

// ---------------------------------------------------------------------------
// Intake: what the engine is told is on its way
// ---------------------------------------------------------------------------

/// A request whose body arrives as `head`, then — once released — `tail`.
fn trickled(
    path: &str,
    content_type: &str,
    head: Vec<u8>,
    tail: Vec<u8>,
) -> (Request<Body>, tokio::sync::oneshot::Sender<()>) {
    let (release, released) = tokio::sync::oneshot::channel::<()>();
    let chunks = futures::stream::once(async move { Ok::<_, std::io::Error>(head) }).chain(
        futures::stream::once(async move {
            let _ = released.await;
            Ok::<_, std::io::Error>(tail)
        }),
    );
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from_stream(chunks))
        .expect("build request");
    (req, release)
}

async fn intake_reaches(pool: &EnginePool, want: u32) {
    for _ in 0..200 {
        if pool.intake() == want {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!("intake stayed at {}, expected {want}", pool.intake());
}

/// The engine cannot see a request while its body uploads, so the front-end
/// counts it from the moment the handler starts until it is submitted -- and
/// counts it out on the way to the engine's refusal as well.
#[tokio::test]
async fn an_upload_counts_as_intake_until_it_is_submitted() {
    let st = state(ServiceMode::Offline, &[]);
    let pool = Arc::clone(&st.pool);
    let app = build_router(st, RouterLimits::default());

    let body = multipart(&[], Some(("speech.wav", "audio/wav", &wav(16_000))));
    let (head, tail) = body.split_at(body.len() / 2);
    let (req, release) = trickled(
        "/v1/audio/transcriptions",
        &format!("multipart/form-data; boundary={BOUNDARY}"),
        head.to_vec(),
        tail.to_vec(),
    );
    let upload = tokio::spawn(send(app.clone(), req));
    intake_reaches(&pool, 1).await;

    let (raw_req, raw_release) = trickled(
        "/v1/speech:recognize?encoding=LINEAR16&sample_rate=16000",
        "application/octet-stream",
        vec![0u8; 3200],
        vec![0u8; 3200],
    );
    let raw = tokio::spawn(send(app, raw_req));
    intake_reaches(&pool, 2).await;

    release.send(()).unwrap();
    raw_release.send(()).unwrap();
    // Decoded, then refused by the pool, which has no workers here.
    let (status, body) = upload.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let (status, body) = raw.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(pool.intake(), 0, "a submitted request still counted");
}

/// Refused before the submit, for a bad form: counted out on that path too.
#[tokio::test]
async fn a_request_refused_before_its_submit_leaves_no_intake() {
    let st = state(ServiceMode::Offline, &[]);
    let pool = Arc::clone(&st.pool);
    let app = build_router(st, RouterLimits::default());
    let (status, _) = send(
        app,
        upload("/v1/audio/transcriptions", &[("model", "whisper-1")], None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(pool.intake(), 0);
}

// ---------------------------------------------------------------------------
// The API key
// ---------------------------------------------------------------------------

const KEY: &str = "s3cret-key";

fn keyed_router() -> axum::Router {
    build_router(
        state(ServiceMode::Offline, &[]),
        RouterLimits {
            api_key: ApiKey::new(KEY),
            ..RouterLimits::default()
        },
    )
}

fn get(path: &str, authorization: Option<&str>) -> Request<Body> {
    let mut request = Request::builder().method("GET").uri(path);
    if let Some(value) = authorization {
        request = request.header(header::AUTHORIZATION, value);
    }
    request.body(Body::empty()).expect("build request")
}

/// A body that records whether anything asked for it, with a length declared.
fn unread_body(len: usize) -> (Body, Arc<std::sync::atomic::AtomicBool>) {
    let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = Arc::clone(&polled);
    let chunks = futures::stream::once(async move {
        seen.store(true, std::sync::atomic::Ordering::Release);
        Ok::<_, std::io::Error>(axum::body::Bytes::from(vec![0u8; len]))
    });
    (Body::from_stream(chunks), polled)
}

/// Everything that reads audio, returns a transcript or describes the
/// deployment.  The server had no access control at all: whoever could reach
/// the port could use the GPU and read the model's name and the host's metrics.
/// Every route the router serves.  A route added to the router is added here,
/// to the key test below, and to `src/openapi.json`.
const ROUTES: [&str; 9] = [
    "/healthz",
    "/metrics",
    "/openapi.json",
    "/readyz",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/models",
    "/v1/realtime",
    "/v1/speech:recognize",
];

/// A client generated from the description keeps the first described body that
/// fits.  A `verbose_json` answer fits the plain one as well, which asks only
/// for `text`: the detailed one comes first or its `words` are lost, and under
/// `oneOf` an answer that fits both is not valid at all.
#[test]
fn a_verbose_answer_is_not_described_as_a_plain_one() {
    let doc = json(oasr_server_http::router::openapi_document());
    for path in ["/v1/audio/transcriptions", "/v1/audio/translations"] {
        let answer = &doc["paths"][path]["post"]["responses"]["200"]["content"]["application/json"];
        let bodies = answer["schema"]["anyOf"].as_array().expect("anyOf");
        let first_that_fits = |fields: &[&str]| {
            bodies
                .iter()
                .map(|b| b["$ref"].as_str().unwrap().rsplit('/').next().unwrap())
                .find(|name| {
                    let required = &doc["components"]["schemas"][name]["required"];
                    let mut required = required.as_array().unwrap().iter();
                    required.all(|r| fields.contains(&r.as_str().unwrap()))
                })
        };
        assert_eq!(first_that_fits(&["text"]), Some("Transcription"), "{path}");
        assert_eq!(
            first_that_fits(&["task", "duration", "text", "segments", "request_id"]),
            Some("VerboseTranscription"),
            "{path}"
        );
    }
}

/// OpenAPI defines what a media type may hold, and a `description` is not in
/// it: a strict reader refused the document for four of them.  The schema has one.
#[test]
fn the_described_media_types_hold_only_what_openapi_defines() {
    fn check(node: &Value, at: &str) {
        if let Some(media) = node.get("content").and_then(Value::as_object) {
            for (name, body) in media {
                for key in body.as_object().expect("a media type").keys() {
                    assert!(
                        ["schema", "example", "examples", "encoding"].contains(&key.as_str()),
                        "{at}: {name} holds {key:?}"
                    );
                }
            }
        }
        for (key, child) in node.as_object().into_iter().flatten() {
            check(child, &format!("{at}/{key}"));
        }
    }
    let doc = json(oasr_server_http::router::openapi_document());
    check(&doc["paths"], "paths");
}

/// `GET /openapi.json` describes the routes this server has: each of them, and
/// no other.  A description nobody checks goes the way of the GPU table.
#[tokio::test]
async fn the_api_description_names_every_route_and_only_those() {
    let (status, body) = send(
        router(ServiceMode::Offline, &[]),
        Request::builder()
            .uri("/openapi.json")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let doc = json(&body);
    assert_eq!(doc["openapi"], "3.1.0");
    assert_eq!(doc["info"]["version"], env!("CARGO_PKG_VERSION"));
    let mut described: Vec<&str> = doc["paths"]
        .as_object()
        .expect("paths")
        .keys()
        .map(String::as_str)
        .collect();
    described.sort_unstable();
    assert_eq!(described, ROUTES);

    // Each described route exists: none of them is the router's 404.
    for path in ROUTES {
        let method = if doc["paths"][path].get("post").is_some() {
            "POST"
        } else {
            "GET"
        };
        let (status, _) = send(
            router(ServiceMode::Offline, &[]),
            Request::builder()
                .method(method)
                .uri(path)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_ne!(status, StatusCode::NOT_FOUND, "{method} {path}");
        assert_ne!(status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
    }
}

/// The fields the description gives each upload route are the ones the route
/// itself says it takes, when it refuses one it does not know.
#[tokio::test]
async fn the_described_upload_fields_are_the_ones_the_route_takes() {
    let doc: serde_json::Value =
        serde_json::from_str(oasr_server_http::router::openapi_document()).unwrap();
    let audio = wav(1_600);
    for path in ["/v1/audio/transcriptions", "/v1/audio/translations"] {
        let (status, body) = send(
            router(ServiceMode::Offline, &[]),
            upload(
                path,
                &[("no_such_field", "1")],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        let message = json(&body)["error"]["message"].as_str().unwrap().to_owned();
        let listed = message
            .split_once("this route takes ")
            .expect("the refusal lists the fields")
            .1
            .replace(" and ", ", ");
        let mut takes: Vec<&str> = listed.split(", ").map(str::trim).collect();
        takes.sort_unstable();

        let schema =
            &doc["paths"][path]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"];
        let mut described: Vec<&str> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        described.sort_unstable();
        assert_eq!(described, takes, "{path}");
        assert_eq!(schema["additionalProperties"], false, "{path}");
    }
}

/// Every response names its request, whatever became of it: served, refused
/// for the key, refused for the body, or sent to a route that does not exist.
/// A caller's own id comes back; a caller without one is given one; and an id
/// that could not be repeated safely is replaced.
#[tokio::test]
async fn every_response_carries_a_request_id() {
    const ID: &str = "x-request-id";
    let audio = wav(1_600);
    let outcomes: Vec<(&str, StatusCode, Request<Body>)> = vec![
        ("a probe", StatusCode::OK, get("/healthz", None)),
        ("no key", StatusCode::UNAUTHORIZED, get("/v1/models", None)),
        (
            "the key",
            StatusCode::OK,
            get("/v1/models", Some(&format!("Bearer {KEY}"))),
        ),
        (
            "an upload without the key",
            StatusCode::UNAUTHORIZED,
            upload(
                "/v1/audio/transcriptions",
                &[],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        ),
    ];
    for (what, status, mut request) in outcomes {
        request
            .headers_mut()
            .insert(ID, "order-7f3a.retry_2".parse().unwrap());
        let response = keyed_router().oneshot(request).await.expect("response");
        assert_eq!(response.status(), status, "{what}");
        assert_eq!(response.headers()[ID], "order-7f3a.retry_2", "{what}");
    }

    // A route that does not exist is a request all the same.
    let mut request = get("/v1/nothing", None);
    request.headers_mut().insert(ID, "lost".parse().unwrap());
    let response = router(ServiceMode::Offline, &[])
        .oneshot(request)
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(response.headers()[ID], "lost");

    // No id sent: one is made, 32 hexadecimal digits, and not the same twice.
    let mut made = Vec::new();
    for _ in 0..2 {
        let response = router(ServiceMode::Offline, &[])
            .oneshot(get("/v1/models", None))
            .await
            .expect("response");
        let id = response.headers()[ID].to_str().unwrap().to_string();
        assert_eq!(id.len(), 32, "{id}");
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
        made.push(id);
    }
    assert_ne!(made[0], made[1]);

    // An id with a space in it would split a log field: replaced, not echoed.
    let mut request = get("/v1/models", None);
    request
        .headers_mut()
        .insert(ID, "two words".parse().unwrap());
    let response = router(ServiceMode::Offline, &[])
        .oneshot(request)
        .await
        .expect("response");
    assert_ne!(response.headers()[ID], "two words");

    // A browser may read the header only when CORS exposes it.
    let cors = build_router(
        state(ServiceMode::Offline, &[]),
        RouterLimits {
            cors_allow_origins: vec!["https://app.example".into()],
            ..RouterLimits::default()
        },
    );
    let mut request = get("/v1/models", None);
    request
        .headers_mut()
        .insert(header::ORIGIN, "https://app.example".parse().unwrap());
    let response = cors.oneshot(request).await.expect("response");
    let exposed = response.headers()[header::ACCESS_CONTROL_EXPOSE_HEADERS]
        .to_str()
        .unwrap()
        .to_ascii_lowercase();
    assert!(exposed.contains(ID), "{exposed}");
}

#[tokio::test]
async fn every_route_but_the_probes_asks_for_the_key() {
    let audio = wav(1_600);
    let requests: Vec<(&str, Request<Body>)> = vec![
        ("/v1/models", get("/v1/models", None)),
        ("/openapi.json", get("/openapi.json", None)),
        ("/metrics", get("/metrics", None)),
        ("/v1/realtime", get("/v1/realtime", None)),
        (
            "/v1/audio/transcriptions",
            upload(
                "/v1/audio/transcriptions",
                &[],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        ),
        (
            "/v1/audio/translations",
            upload(
                "/v1/audio/translations",
                &[],
                Some(("a.wav", "audio/wav", &audio)),
            ),
        ),
        (
            "/v1/speech:recognize",
            raw_body("/v1/speech:recognize?encoding=WAV", &audio),
        ),
    ];
    for (path, request) in requests {
        let response = keyed_router()
            .oneshot(request)
            .await
            .expect("router response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
        assert_eq!(
            response.headers()[header::WWW_AUTHENTICATE],
            "Bearer",
            "{path}"
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let error = &json(&String::from_utf8_lossy(&body))["error"];
        assert_eq!(error["code"], "invalid_api_key", "{path}");
        assert_eq!(error["type"], "invalid_request_error", "{path}");
    }
}

/// Whatever restarts the server has to be able to ask whether it is up.
#[tokio::test]
async fn the_probes_answer_without_it() {
    let (status, _) = send(keyed_router(), get("/healthz", None)).await;
    assert_eq!(status, StatusCode::OK);
    // No workers in this harness: not ready, which is an answer, not a refusal.
    let (status, body) = send(keyed_router(), get("/readyz", None)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.starts_with("not ready"), "{body}");
}

#[tokio::test]
async fn only_the_right_key_is_let_in() {
    let bearer = format!("Bearer {KEY}");
    let (status, body) = send(keyed_router(), get("/v1/models", Some(&bearer))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for wrong in ["Bearer s3cret-ke", "Bearer", KEY, "Basic czNjcmV0LWtleQ=="] {
        let (status, _) = send(keyed_router(), get("/v1/models", Some(wrong))).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{wrong:?} was let in");
    }
}

/// A browser cannot set a header on a WebSocket, so it presents the key the
/// way OpenAI's realtime clients do: as a subprotocol.
#[tokio::test]
async fn a_websocket_may_present_the_key_as_a_subprotocol() {
    let offered = format!("realtime, openai-insecure-api-key.{KEY}");
    let request = Request::builder()
        .method("GET")
        .uri("/v1/realtime")
        .header(header::SEC_WEBSOCKET_PROTOCOL, offered)
        .body(Body::empty())
        .unwrap();
    let (status, _) = send(keyed_router(), request).await;
    // Past the key: refused, if at all, for not being a WebSocket upgrade.
    assert_ne!(status, StatusCode::UNAUTHORIZED);
}

/// What is no WebSocket handshake is refused as any other bad request is.
#[tokio::test]
async fn a_realtime_session_opens_with_a_websocket_handshake() {
    let handshake = [
        (header::CONNECTION, "keep-alive, Upgrade"),
        (header::UPGRADE, "websocket"),
        (header::SEC_WEBSOCKET_VERSION, "13"),
        (header::SEC_WEBSOCKET_KEY, "AAAAAAAAAAAAAAAAAAAAAA=="),
    ];
    let ask = |method: &str, without: Option<usize>| {
        let mut request = Request::builder().method(method).uri("/v1/realtime");
        for (i, (name, value)) in handshake.iter().enumerate() {
            if without != Some(i) {
                request = request.header(name, *value);
            }
        }
        request.body(Body::empty()).unwrap()
    };
    let router = || build_router(state(ServiceMode::Streaming, &[]), RouterLimits::default());
    for (i, (name, _)) in handshake.iter().enumerate() {
        let (status, body) = send(router(), ask("GET", Some(i))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "without {name}: {body}");
    }
    let (status, _) = send(router(), ask("HEAD", None)).await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    // A handshake with nothing missing, on no connection that could be upgraded.
    let (status, body) = send(router(), ask("GET", None)).await;
    assert_eq!(status, StatusCode::UPGRADE_REQUIRED, "{body}");
}

#[tokio::test]
async fn an_upload_without_the_key_is_refused_unread() {
    let (body, polled) = unread_body(512 * 1024);
    let request = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .header(header::CONTENT_LENGTH, 512 * 1024)
        .body(body)
        .unwrap();
    let (status, _) = send(keyed_router(), request).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(
        !polled.load(std::sync::atomic::Ordering::Acquire),
        "half a mebibyte was read from a caller with no key"
    );
}

#[tokio::test]
async fn with_no_key_set_nothing_is_asked() {
    let (status, _) = send(router(ServiceMode::Offline, &[]), get("/v1/models", None)).await;
    assert_eq!(status, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// The audio budget
// ---------------------------------------------------------------------------

fn budgeted(limit: u64) -> (Arc<ServerState>, AudioBudget) {
    let mut st = state(ServiceMode::Offline, &[]);
    let budget = AudioBudget::new(limit);
    Arc::get_mut(&mut st).unwrap().decode_pool = DecodePool::new(2).with_budget(budget.clone());
    (st, budget)
}

/// A busy server used to answer 503 only after it had received and decoded the
/// whole upload.  Each request it then refused had cost it the memory first.
#[tokio::test]
async fn an_upload_that_does_not_fit_is_refused_before_it_is_read() {
    let (st, budget) = budgeted(1 << 20);
    let _elsewhere = budget.try_reserve((1 << 20) - 1_000).unwrap();

    let (body, polled) = unread_body(64 * 1024);
    let request = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .header(header::CONTENT_LENGTH, 64 * 1024)
        .body(body)
        .unwrap();
    let response = build_router(st, RouterLimits::default())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&body).contains("holding too much audio"));
    assert!(
        !polled.load(std::sync::atomic::Ordering::Acquire),
        "the body was read first"
    );
    assert_eq!(
        budget.held(),
        (1 << 20) - 1_000,
        "the refusal kept something"
    );
}

/// The same route, on the raw-body surface.
#[tokio::test]
async fn the_raw_body_route_is_held_to_the_same_budget() {
    let (st, budget) = budgeted(1 << 20);
    let _elsewhere = budget.try_reserve((1 << 20) - 1_000).unwrap();
    let audio = wav(16_000);
    let mut request = raw_body("/v1/speech:recognize?encoding=WAV", &audio);
    request
        .headers_mut()
        .insert(header::CONTENT_LENGTH, audio.len().into());
    let response = build_router(st, RouterLimits::default())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
}

/// A request that fits goes all the way to the submit (which this harness
/// refuses for having no engine), and gives everything back when it ends.
#[tokio::test]
async fn a_request_that_fits_is_served_and_releases_what_it_held() {
    let (st, budget) = budgeted(8 << 20);
    let audio = wav(16_000);
    let mut request = upload(
        "/v1/audio/transcriptions",
        &[],
        Some(("a.wav", "audio/wav", &audio)),
    );
    let length = multipart(&[], Some(("a.wav", "audio/wav", &audio))).len();
    request
        .headers_mut()
        .insert(header::CONTENT_LENGTH, length.into());
    let (status, body) = send(build_router(st, RouterLimits::default()), request).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(
        !body.contains("holding too much audio"),
        "refused for the budget: {body}"
    );
    assert_eq!(budget.held(), 0, "a finished request left audio counted");
}

/// The upload fits; the waveform it decodes to does not, beside what else is
/// held.  Refused then, with the same answer -- and nothing left counted.
#[tokio::test]
async fn a_waveform_that_does_not_fit_is_refused_after_the_decode() {
    let audio = wav(16_000); // 32 kB of WAV, 64 kB of waveform
    let length = multipart(&[], Some(("a.wav", "audio/wav", &audio))).len() as u64;
    let (st, budget) = budgeted(length + 50_000);
    let _elsewhere = budget.try_reserve(10_000).unwrap();
    let mut request = upload(
        "/v1/audio/transcriptions",
        &[],
        Some(("a.wav", "audio/wav", &audio)),
    );
    request
        .headers_mut()
        .insert(header::CONTENT_LENGTH, length.into());
    let response = build_router(st, RouterLimits::default())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()[header::RETRY_AFTER], "1");
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&body).contains("holding too much audio"));
    assert_eq!(budget.held(), 10_000);
}
