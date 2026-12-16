// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! The engine hears how many requests its pool's front-ends hold for it.
//!
//! An offline request is invisible to the engine while its body uploads and its
//! audio decodes.  The first request of a burst therefore found an idle
//! engine, and offline graph capture took that for a quiet moment.
//! `EnginePool::accept` counts such a request until it is submitted.  These run a
//! real dispatcher thread against a pure-Python engine (no `oasr`, no GPU) and
//! check what reaches `set_upstream_waiting` before each step.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use oasr_engine_client::{EngineClient, EngineClientConfig, EnginePool, PyEngine};
use oasr_wire::ModelInfo;
use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Records the upstream count each step saw.
const ENGINE: &str = r#"
class Engine:
    num_waiting = 0

    def __init__(self):
        self.live = set()
        self.upstream = 0
        self.seen = []

    @property
    def num_running(self):
        return len(self.live)

    def set_upstream_waiting(self, n):
        self.upstream = n

    def add_requests_batch_checked(self, specs):
        for spec in specs:
            self.live.add(spec["request_id"])
        return [{"request_id": spec["request_id"]} for spec in specs]

    def step(self):
        self.seen.append(self.upstream)
        return []

    def abort_request(self, request_id):
        self.live.discard(request_id)

    def shutdown(self):
        pass
"#;

fn engine() -> (PyEngine, Py<PyAny>) {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let module = PyModule::from_code_bound(py, ENGINE, "upstream_engine.py", "upstream_engine")
            .expect("the stand-in engine does not compile");
        let engine = module.getattr("Engine").unwrap().call0().unwrap().unbind();
        let wrapped = PyEngine::from_object(engine.clone_ref(py), ModelInfo::default());
        (wrapped, engine)
    })
}

fn seen(fake: &Py<PyAny>) -> Vec<u32> {
    Python::with_gil(|py| fake.bind(py).getattr("seen").unwrap().extract().unwrap())
}

/// Wait until the engine has stepped with `want` upstream.
async fn steps_with(fake: &Py<PyAny>, want: u32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !seen(fake).contains(&want) {
        assert!(
            Instant::now() < deadline,
            "no step saw {want} upstream; steps saw only {:?}",
            seen(fake).into_iter().collect::<BTreeSet<_>>()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn pool_of(n: usize) -> (EnginePool, Vec<Py<PyAny>>) {
    let (clients, fakes): (Vec<_>, Vec<_>) = (0..n)
        .map(|i| {
            let (engine, fake) = engine();
            let client = EngineClient::start(engine, EngineClientConfig::new(format!("w{i}")));
            (Arc::new(client), fake)
        })
        .unzip();
    (EnginePool::new(clients), fakes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_sees_the_requests_accepted_and_not_yet_submitted() {
    let (pool, fakes) = pool_of(1);
    let fake = &fakes[0];

    let held: Vec<_> = (0..3).map(|_| pool.accept()).collect();
    assert_eq!(pool.intake(), 3);
    // Anything that makes the engine step; a stream stays running, so it keeps
    // stepping while the count changes under it.
    let stream = pool.open_streaming(16_000, 0, None).await.unwrap();
    steps_with(fake, 3).await;

    let mut held = held.into_iter();
    held.next().unwrap().submitted();
    drop(held.next());
    assert_eq!(pool.intake(), 1);
    steps_with(fake, 1).await;

    drop(held);
    steps_with(fake, 0).await;
    let w = pool.worker(0).unwrap();
    w.cancel(&stream.request_id).await.unwrap();
    assert!(pool.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_worker_hears_its_share() {
    let (pool, fakes) = pool_of(2);

    let _held: Vec<_> = (0..5).map(|_| pool.accept()).collect();
    let mut streams = Vec::new();
    for w in pool.workers() {
        streams.push((
            Arc::clone(w),
            w.open_streaming(16_000, 0, None).await.unwrap(),
        ));
    }
    // 5 over 2 workers, rounded up: the pool sends each to the least loaded.
    for fake in &fakes {
        steps_with(fake, 3).await;
    }

    for (w, s) in streams {
        w.cancel(&s.request_id).await.unwrap();
    }
    assert!(pool.shutdown(Duration::from_secs(10)).await);
}
