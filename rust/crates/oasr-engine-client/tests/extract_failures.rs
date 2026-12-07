// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! A tick whose outputs cannot be read fails its requests in the engine too.
//!
//! When `engine.step()` succeeds but its outputs cannot be turned into events,
//! the dispatcher tells every in-flight client its request failed.  The engine
//! has to stop running those requests as well, as it does after a failed step:
//! a stream whose client has been told it is over never sends its last chunk,
//! so left in the engine it holds a decode slot and cache pages for the life of
//! the process.  Such a tick also counts toward the wedged-engine streak, as a
//! failed step does.  This runs a real dispatcher thread against a pure-Python
//! engine (no `oasr`, no GPU).

use std::time::{Duration, Instant};

use oasr_engine_client::{EngineClient, EngineClientConfig, PyEngine, StreamingHandle};
use oasr_wire::{ErrorCode, Event, ModelInfo};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use tokio_stream::StreamExt;

/// The streaming-admission surface, with a `step()` whose output the
/// dispatcher cannot read (`finished` is not a bool).
const MALFORMED_OUTPUT_ENGINE: &str = r#"
class Output:
    def __init__(self, request_id):
        self.request_id = request_id
        self.text = ""
        self.finished = "not a bool"


class Engine:
    num_waiting = 0

    def __init__(self):
        self.live = set()
        self.aborted = []

    @property
    def num_running(self):
        return len(self.live)

    def add_requests_batch_checked(self, specs):
        for spec in specs:
            self.live.add(spec["request_id"])
        return [{"request_id": spec["request_id"]} for spec in specs]

    def step(self):
        return [Output(rid) for rid in sorted(self.live)]

    def abort_request(self, request_id):
        self.aborted.append(request_id)
        self.live.discard(request_id)

    def shutdown(self):
        pass
"#;

fn malformed_output_engine() -> (PyEngine, Py<PyAny>) {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let module = PyModule::from_code_bound(
            py,
            MALFORMED_OUTPUT_ENGINE,
            "malformed_output_engine.py",
            "malformed_output_engine",
        )
        .expect("the stand-in engine does not compile");
        let engine = module.getattr("Engine").unwrap().call0().unwrap().unbind();
        let wrapped = PyEngine::from_object(engine.clone_ref(py), ModelInfo::default());
        (wrapped, engine)
    })
}

fn still_running(fake: &Py<PyAny>) -> usize {
    Python::with_gil(|py| {
        fake.bind(py)
            .getattr("num_running")
            .unwrap()
            .extract()
            .unwrap()
    })
}

/// Longer than the dispatcher's idle `recv` timeout (500 ms), so at least one
/// idle tick runs between two failures.
const IDLE_GAP: Duration = Duration::from_millis(1200);

/// Admit one stream and wait for an unreadable tick to fail it.
///
/// Returns the handle, not just its id: a dropped handle sends the engine a
/// cancel of its own, which would abort the request whether or not the
/// dispatcher had, and race the caller's look at what was aborted.
async fn one_unreadable_tick(client: &EngineClient) -> StreamingHandle {
    let mut handle = client.open_streaming(16_000, 0, None).await.unwrap();
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), handle.events.next())
            .await
            .expect("no event within 5 s");
        match event {
            Some(Event::Accepted { .. }) => continue,
            Some(Event::Error {
                code: ErrorCode::Internal,
                ..
            }) => return handle,
            other => panic!("expected the unreadable tick's INTERNAL error, got {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn requests_failed_by_an_unreadable_tick_are_aborted_in_the_engine() {
    let (engine, fake) = malformed_output_engine();
    let client = EngineClient::start(engine, EngineClientConfig::new("t"));

    let handle = one_unreadable_tick(&client).await;

    // The abort is issued in the same tick as the error, so this is only the
    // wait for that tick's GIL section to end.
    let deadline = Instant::now() + Duration::from_secs(5);
    while still_running(&fake) > 0 {
        assert!(
            Instant::now() < deadline,
            "the client was told its stream failed, but the engine is still running it"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let aborted: Vec<String> =
        Python::with_gil(|py| fake.bind(py).getattr("aborted").unwrap().extract().unwrap());
    assert_eq!(aborted, vec![handle.request_id.clone()]);
    drop(handle);
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_whose_ticks_cannot_be_read_is_marked_wedged() {
    let (engine, _fake) = malformed_output_engine();
    let client = EngineClient::start(engine, EngineClientConfig::new("t"));

    for _ in 0..3 {
        one_unreadable_tick(&client).await;
        tokio::time::sleep(IDLE_GAP).await;
    }

    let before = client.last_pong_at();
    tokio::time::sleep(IDLE_GAP).await;
    assert_eq!(
        client.last_pong_at(),
        before,
        "every request failed on an unreadable tick three times in a row, yet the \
         readiness heartbeat kept moving: the process would stay in rotation"
    );
    assert!(client.shutdown(Duration::from_secs(10)).await);
}
