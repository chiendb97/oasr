// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! A wedged engine stops advertising readiness.
//!
//! A failed `engine.step()` errors and aborts every request it held, so the
//! tick after it is idle: nothing is pending, nothing is stepped.  Counting
//! that idle tick as a *success* reset the failure streak after every failure,
//! and a process whose engine failed every single step it was asked to take
//! stayed "ready" forever -- every arriving request became an INTERNAL error
//! while the load balancer kept sending more.  These run a real dispatcher
//! thread against a pure-Python engine (no `oasr`, no GPU).

use std::time::{Duration, Instant};

use oasr_engine_client::{EngineClient, EngineClientConfig, PyEngine};
use oasr_wire::{ErrorCode, Event, ModelInfo};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use tokio_stream::StreamExt;

/// The streaming-admission surface, with a `step()` that fails while
/// `failing` is set.
const SCRIPTED_ENGINE: &str = r#"
class Engine:
    num_waiting = 0

    def __init__(self):
        self.live = set()
        self.failing = True
        self.steps = 0

    @property
    def num_running(self):
        return len(self.live)

    def add_requests_batch_checked(self, specs):
        for spec in specs:
            self.live.add(spec["request_id"])
        return [{"request_id": spec["request_id"]} for spec in specs]

    def step(self):
        self.steps += 1
        if self.failing:
            raise RuntimeError("wedged")
        return []

    def abort_request(self, request_id):
        self.live.discard(request_id)

    def shutdown(self):
        pass
"#;

/// Longer than the dispatcher's idle `recv` timeout (500 ms), so at least one
/// idle tick runs between two failures -- the tick that used to reset the
/// streak.
const IDLE_GAP: Duration = Duration::from_millis(1200);

fn scripted_engine() -> (PyEngine, Py<PyAny>) {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let module =
            PyModule::from_code_bound(py, SCRIPTED_ENGINE, "scripted_engine.py", "scripted_engine")
                .expect("the stand-in engine does not compile");
        let engine = module.getattr("Engine").unwrap().call0().unwrap().unbind();
        let wrapped = PyEngine::from_object(engine.clone_ref(py), ModelInfo::default());
        (wrapped, engine)
    })
}

fn set_failing(fake: &Py<PyAny>, failing: bool) {
    Python::with_gil(|py| fake.bind(py).setattr("failing", failing).unwrap());
}

fn steps_taken(fake: &Py<PyAny>) -> u64 {
    Python::with_gil(|py| fake.bind(py).getattr("steps").unwrap().extract().unwrap())
}

/// Admit one stream and wait for the step to fail it.
async fn one_failed_step(client: &EngineClient) {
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
            }) => return,
            other => panic!("expected the failed step's INTERNAL error, got {other:?}"),
        }
    }
}

/// Admit one stream, let one step succeed, and close it.
async fn one_good_step(client: &EngineClient, fake: &Py<PyAny>) {
    set_failing(fake, false);
    let handle = client.open_streaming(16_000, 0, None).await.unwrap();
    let before = steps_taken(fake);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if steps_taken(fake) > before {
            break;
        }
        assert!(Instant::now() < deadline, "the engine was never stepped");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    client.cancel(&handle.request_id).await.unwrap();
    set_failing(fake, true);
}

/// Whether the readiness heartbeat moves over one idle gap.
async fn heartbeat_advances(client: &EngineClient) -> bool {
    let before = client.last_pong_at();
    tokio::time::sleep(IDLE_GAP).await;
    client.last_pong_at() != before
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failures_separated_by_idle_ticks_still_mark_the_engine_wedged() {
    let (engine, _fake) = scripted_engine();
    let client = EngineClient::start(engine, EngineClientConfig::new("t"));

    for _ in 0..3 {
        one_failed_step(&client).await;
        // Traffic as it actually arrives: never in the tick right after a
        // failure, so the dispatcher idles in between.
        tokio::time::sleep(IDLE_GAP).await;
    }

    assert!(
        !heartbeat_advances(&client).await,
        "three steps in a row failed, yet idle ticks kept refreshing the readiness \
         heartbeat: the process would stay in rotation with a wedged engine"
    );
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_successful_step_ends_the_streak() {
    let (engine, fake) = scripted_engine();
    let client = EngineClient::start(engine, EngineClientConfig::new("t"));

    one_failed_step(&client).await;
    tokio::time::sleep(IDLE_GAP).await;
    one_failed_step(&client).await;
    one_good_step(&client, &fake).await;
    one_failed_step(&client).await;
    tokio::time::sleep(IDLE_GAP).await;

    assert!(
        heartbeat_advances(&client).await,
        "a step succeeded between the failures, so the run is one long, not three"
    );
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_wedged_engine_that_steps_again_is_ready_again() {
    let (engine, fake) = scripted_engine();
    let client = EngineClient::start(engine, EngineClientConfig::new("t"));

    for _ in 0..3 {
        one_failed_step(&client).await;
        tokio::time::sleep(IDLE_GAP).await;
    }
    assert!(!heartbeat_advances(&client).await, "not marked wedged");

    one_good_step(&client, &fake).await;
    assert!(
        heartbeat_advances(&client).await,
        "a step succeeded, yet the process still advertises itself as wedged"
    );
    assert!(client.shutdown(Duration::from_secs(10)).await);
}
