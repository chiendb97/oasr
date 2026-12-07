// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Who a refused admission is blamed on.
//!
//! Every per-spec admission failure used to reach the client as `INVALID_CMD`
//! (400 / INVALID_ARGUMENT), so a CUDA fault while admitting looked like the
//! client's mistake: not retried, and not counted where an engine alert looks.
//! The engine now marks its own failures `"kind": "internal"`.  These run a
//! real dispatcher thread against a pure-Python engine (no `oasr`, no GPU).

use std::time::Duration;

use oasr_engine_client::{EngineClient, EngineClientConfig, PyEngine};
use oasr_wire::{ErrorCode, Event, ModelInfo};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use tokio_stream::StreamExt;

/// Refuses `bad-*` as a bad request and `fault-*` as an engine failure, the
/// way `ASREngine.add_requests_batch_checked` reports them.
const REFUSING_ENGINE: &str = r#"
class Engine:
    num_waiting = 0
    num_running = 0

    def add_requests_batch_checked(self, specs):
        rows = []
        for spec in specs:
            rid = spec["request_id"]
            if rid.startswith("bad-"):
                rows.append({"request_id": rid, "error": "ValueError: top_p must be in (0, 1]"})
            elif rid.startswith("fault-"):
                rows.append({
                    "request_id": rid,
                    "error": "RuntimeError: CUDA error: an illegal memory access",
                    "kind": "internal",
                })
            else:
                rows.append({"request_id": rid})
        return rows

    def step(self):
        return []

    def abort_request(self, request_id):
        pass

    def shutdown(self):
        pass
"#;

fn refusing_engine() -> PyEngine {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let module =
            PyModule::from_code_bound(py, REFUSING_ENGINE, "refusing_engine.py", "refusing_engine")
                .expect("the stand-in engine does not compile");
        let engine = module.getattr("Engine").unwrap().call0().unwrap().unbind();
        PyEngine::from_object(engine, ModelInfo::default())
    })
}

/// The terminal error a stream opened under `rid` receives.
async fn refusal_code(client: &EngineClient, rid: &str) -> ErrorCode {
    let mut handle = client
        .open_streaming_with_id(rid.to_owned(), 16_000, 0, None)
        .await
        .unwrap();
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), handle.events.next())
            .await
            .expect("no event within 5 s");
        match event {
            Some(Event::Accepted { .. }) => continue,
            Some(Event::Error { code, .. }) => return code,
            other => panic!("expected the admission's refusal, got {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_fault_at_admission_is_internal_and_a_bad_request_is_not() {
    let client = EngineClient::start(refusing_engine(), EngineClientConfig::new("t"));

    assert_eq!(
        refusal_code(&client, "fault-1").await,
        ErrorCode::Internal,
        "the engine failed to admit the request; the client did nothing wrong"
    );
    assert_eq!(
        refusal_code(&client, "bad-1").await,
        ErrorCode::InvalidCmd,
        "a rejected option is the client's error"
    );
    assert!(client.shutdown(Duration::from_secs(10)).await);
}
