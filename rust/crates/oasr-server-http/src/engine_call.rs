// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Submit → await → classify, once, for every HTTP shape.
//!
//! The Google-shaped route, the two OpenAI-shaped routes and the WebSocket all
//! do the same three things to the engine and differ only in how they *render*
//! the result.  Keeping the middle step here is what lets a new response shape
//! be a serializer rather than another copy of the orchestration — the failure
//! classification in particular, which is where two copies quietly disagree
//! about whether a busy engine is a 429 or a 503.

use std::time::Instant;

use axum::http::StatusCode;
use bytes::Bytes;
use oasr_engine_client::IntakeGuard;
use oasr_metrics::{f32_pcm_seconds, Outcome, RequestRecorder};
use oasr_wire::{DecodingParams, ErrorCode, Event, SpeechSegment, WordTiming};
use tracing::{error, warn};

use crate::router::AppState;

/// The terminal payload of a completed offline request.
#[derive(Debug, Clone)]
pub struct FinalTranscript {
    pub request_id: String,
    pub text: String,
    pub tokens: Vec<Vec<u32>>,
    pub scores: Option<Vec<f32>>,
    pub nbest_texts: Option<Vec<String>>,
    /// End time (s) of the last decoded token, for families with alignments.
    pub end_time_s: Option<f32>,
    /// Per-word timings for the best hypothesis, when the request asked.
    pub words: Option<Vec<WordTiming>>,
    /// Mean per-token posterior of the best hypothesis, in [0, 1].
    pub confidence: Option<f32>,
    /// `"stop"` / `"length"` for the autoregressive families.
    pub finish_reason: Option<String>,
    /// Detected speech spans, when the request asked for voice activity.
    pub segments: Option<Vec<SpeechSegment>>,
    /// `P(no speech)` where the decode family produces one.
    pub no_speech_prob: Option<f32>,
    /// The language the transcript is in, where the decode family knows.
    pub language: Option<String>,
    /// Wall time from the handler's start to the terminal event.
    pub elapsed_ms: u64,
}

/// A request that did not produce a transcript, already classified.
#[derive(Debug, Clone)]
pub struct EngineFailure {
    pub status: StatusCode,
    /// Canonical status name (`RESOURCE_EXHAUSTED`, `INTERNAL`, …).
    pub code: &'static str,
    pub message: String,
}

impl EngineFailure {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }
}

/// Map an engine error code to the HTTP status + canonical name it reports as.
pub fn error_from_event_code(code: ErrorCode) -> (StatusCode, &'static str) {
    match code {
        ErrorCode::Busy => (StatusCode::SERVICE_UNAVAILABLE, "RESOURCE_EXHAUSTED"),
        ErrorCode::UnknownRequest => (StatusCode::NOT_FOUND, "NOT_FOUND"),
        ErrorCode::InvalidCmd => (StatusCode::BAD_REQUEST, "INVALID_ARGUMENT"),
        ErrorCode::Shutdown | ErrorCode::WorkerLost => {
            (StatusCode::SERVICE_UNAVAILABLE, "UNAVAILABLE")
        }
        ErrorCode::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL"),
    }
}

/// Submit one fully-buffered utterance and await its terminal event.
///
/// `audio` is f32-LE mono at the engine rate. The handle releases the request
/// on every path, a dropped future included; `metrics` identifies the calling
/// API surface.  `intake` is the handler's [`AppState::pool`] `accept()`, held
/// since the request arrived, and counted out once the request is submitted.
#[allow(clippy::too_many_arguments)]
pub async fn submit_offline_and_wait(
    state: &AppState,
    intake: IntakeGuard,
    audio: Bytes,
    sample_rate: u32,
    priority: i32,
    decoding: Option<DecodingParams>,
    start: Instant,
    metrics: &RequestRecorder,
) -> Result<FinalTranscript, EngineFailure> {
    // Counted before the submit, so audio a saturated engine refuses still
    // lands in the denominator: RTFx computed only over accepted work makes a
    // server look most efficient exactly when it is shedding load.
    let audio_seconds = f32_pcm_seconds(audio.len(), sample_rate);
    metrics.audio_ingested(audio_seconds);
    metrics.audio_duration(audio_seconds);

    let submitted = state
        .pool
        .submit_offline(audio, sample_rate, priority, decoding)
        .await;
    intake.submitted();
    let handle = match submitted {
        Ok(h) => h,
        Err(e) => {
            warn!(%e, "offline submit rejected");
            metrics.finished(Outcome::Error, start.elapsed());
            return Err(EngineFailure::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "RESOURCE_EXHAUSTED",
                format!("submit failed: {e}"),
            ));
        }
    };
    let rid = handle.request_id.clone();
    let ev = match handle.finish().await {
        Ok(e) => e,
        Err(_) => {
            error!(rid = %rid, "engine channel closed before result");
            metrics.finished(Outcome::Error, start.elapsed());
            return Err(EngineFailure::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL",
                "engine channel closed before result",
            ));
        }
    };

    let elapsed = start.elapsed();
    let (result, outcome) = conclude(ev, &rid, elapsed.as_millis() as u64);
    metrics.finished(outcome, elapsed);
    if outcome == Outcome::Ok {
        metrics.real_time_factor(audio_seconds, elapsed);
    }
    result
}

/// What a terminal engine event means to a unary caller, and how it is counted.
///
/// A `Final` whose `finish_reason` is `"error"` is a request the engine failed
/// (`docs/engine.md` § Failure isolation): its text is whatever it had, usually
/// nothing.  A unary caller has no other way to learn that -- `json`, `text`,
/// `srt` and `vtt` carry no `finish_reason` -- so answering it as a transcript
/// made a failure read as a silent recording.  It is a 500.
fn conclude(
    ev: Event,
    rid: &str,
    elapsed_ms: u64,
) -> (Result<FinalTranscript, EngineFailure>, Outcome) {
    match ev {
        Event::Final {
            request_id,
            finish_reason,
            ..
        } if finish_reason.as_deref() == Some("error") => {
            warn!(rid = %request_id, elapsed_ms, "the engine failed the request");
            (
                Err(EngineFailure::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "INTERNAL",
                    format!("the engine failed request {request_id}; the server log has the cause"),
                )),
                Outcome::Error,
            )
        }
        Event::Final {
            request_id,
            text,
            tokens,
            scores,
            nbest_texts,
            end_time_s,
            words,
            confidence,
            finish_reason,
            segments,
            no_speech_prob,
            language,
            // The unary path has no turn to end: it is one buffered utterance,
            // so a speech-activity transition inside it is already described by
            // `segments`, and an endpoint reason has nothing to report against.
            speech_events: _,
            endpoint_reason: _,
            // Read whole, as an offline request always is.
            audio_read_s: _,
        } => (
            Ok(FinalTranscript {
                request_id,
                text,
                tokens,
                scores,
                nbest_texts,
                end_time_s,
                words,
                confidence,
                finish_reason,
                segments,
                no_speech_prob,
                language,
                elapsed_ms,
            }),
            Outcome::Ok,
        ),
        Event::Error { code, message, .. } => {
            let (status, code_name) = error_from_event_code(code);
            // A shutdown-coded terminal is the engine draining out from under
            // an in-flight request, which is a cancellation from the caller's
            // point of view rather than a request that failed on its merits.
            // Splitting them here is what keeps an ordinary rolling restart
            // out of the error-rate panel.
            let kind = match code {
                ErrorCode::Shutdown => Outcome::Cancelled,
                _ => Outcome::Error,
            };
            warn!(
                rid = %rid,
                code = ?code,
                status = status.as_u16(),
                elapsed_ms,
                reason = %message,
                "recognize error"
            );
            (Err(EngineFailure::new(status, code_name, message)), kind)
        }
        other => {
            error!(rid = %rid, elapsed_ms, "unexpected non-terminal event for offline request: {other:?}");
            (
                Err(EngineFailure::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "INTERNAL",
                    "unexpected event type",
                )),
                Outcome::Error,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn final_with(finish_reason: Option<&str>, text: &str) -> Event {
        Event::Final {
            request_id: "r1".into(),
            text: text.into(),
            tokens: vec![],
            scores: None,
            nbest_texts: None,
            end_time_s: None,
            words: None,
            confidence: None,
            finish_reason: finish_reason.map(str::to_owned),
            speech_events: None,
            segments: None,
            no_speech_prob: None,
            language: None,
            endpoint_reason: None,
            audio_read_s: None,
        }
    }

    /// The defect: a request the engine failed came back as a 200 with an empty
    /// transcript, and was counted as a success.
    #[test]
    fn a_final_the_engine_failed_is_a_500_counted_as_an_error() {
        let (result, outcome) = conclude(final_with(Some("error"), ""), "r1", 5);
        let failure = result.expect_err("an engine failure must not read as a transcript");
        assert_eq!(failure.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(failure.code, "INTERNAL");
        assert!(failure.message.contains("r1"), "{}", failure.message);
        assert!(matches!(outcome, Outcome::Error));
    }

    #[test]
    fn other_finish_reasons_are_transcripts() {
        for reason in [None, Some("stop"), Some("length")] {
            let (result, outcome) = conclude(final_with(reason, "hello"), "r1", 5);
            let t = result.expect("a finished transcript");
            assert_eq!(t.text, "hello");
            assert_eq!(t.finish_reason.as_deref(), reason);
            assert!(matches!(outcome, Outcome::Ok));
        }
    }

    #[test]
    fn a_shutdown_error_counts_as_cancelled() {
        let ev = Event::Error {
            request_id: "r1".into(),
            code: ErrorCode::Shutdown,
            message: "draining".into(),
        };
        let (result, outcome) = conclude(ev, "r1", 5);
        assert_eq!(result.unwrap_err().status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(matches!(outcome, Outcome::Cancelled));
    }
}
