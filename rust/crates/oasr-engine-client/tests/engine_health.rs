// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! A worker that cannot serve is sent nothing, and says why.
//!
//! Three states, and what each is read from:
//!
//! * **dead** -- the engine reports that its device no longer runs kernels
//!   (`ASREngine.dead_reason`).  One failed step is enough, and nothing
//!   recovers from it;
//! * **wedged** -- a run of steps that raised, or that failed every request
//!   they finished for a reason that is the engine's.  A step that succeeds
//!   clears it;
//! * **stalled** -- one step has been running for longer than the stall bound.
//!   A long step that is under the bound is *serving*: it is working.
//!
//! These run a real dispatcher thread against a pure-Python engine (no `oasr`,
//! no GPU).  Requests are opened as streams: a stream is admitted with no
//! audio, where an offline request's payload is handed to the engine as a
//! numpy array -- and the interpreter these tests run under need not have
//! numpy.  They were first written with offline requests, passed here, and
//! failed in CI for exactly that.

use std::sync::Arc;
use std::time::{Duration, Instant};

use oasr_engine_client::dispatcher::DispatcherConfig;
use oasr_engine_client::{EngineClient, EngineClientConfig, EnginePool, PyEngine};
use oasr_wire::{Event, ModelInfo};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use tokio_stream::StreamExt;

/// An engine whose next steps are scripted by `mode`: each step finishes every
/// request it holds.
const SCRIPTED_ENGINE: &str = r#"
import time


class Output:
    def __init__(self, request_id, ok):
        self.request_id = request_id
        self.text = "hello" if ok else ""
        self.finished = True
        self.tokens = []
        self.finish_reason = None if ok else "error"
        self.error_stage = None if ok else "offline_forward"


class Engine:
    num_waiting = 0

    def __init__(self):
        self.live = []
        self.mode = "ok"
        self.dead_reason = None
        self.last_step_failed_everything = False
        self.health_checks = 0
        self.health = None
        self.admitted = 0
        self.steps = 0

    @property
    def num_running(self):
        return len(self.live)

    def add_requests_batch_checked(self, specs):
        self.admitted += len(specs)
        for spec in specs:
            self.live.append(spec["request_id"])
        return [{"request_id": spec["request_id"]} for spec in specs]

    def step(self):
        self.steps += 1
        self.last_step_failed_everything = False
        if self.mode == "die":
            self.dead_reason = "the engine's device cannot run another kernel"
            raise RuntimeError(self.dead_reason)
        if self.mode == "raise":
            raise RuntimeError("a scheduler bug")
        if self.mode == "slow":
            time.sleep(1.5)
        ok = self.mode not in ("fail_all", "fail_all_theirs")
        out = [Output(rid, ok) for rid in self.live]
        self.live = []
        # What the engine publishes: every request failed, for its own reason.
        self.last_step_failed_everything = bool(out) and self.mode == "fail_all"
        return out

    def health_check(self):
        self.health_checks += 1
        if self.health is not None:
            self.dead_reason = self.health
        return self.dead_reason

    def abort_request(self, request_id):
        if request_id in self.live:
            self.live.remove(request_id)

    def shutdown(self):
        pass
"#;

const STALL: Duration = Duration::from_secs(300);

fn scripted_engine() -> (PyEngine, Py<PyAny>) {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        let module =
            PyModule::from_code_bound(py, SCRIPTED_ENGINE, "health_engine.py", "health_engine")
                .expect("the stand-in engine does not compile");
        let engine = module.getattr("Engine").unwrap().call0().unwrap().unbind();
        let wrapped = PyEngine::from_object(engine.clone_ref(py), ModelInfo::default());
        (wrapped, engine)
    })
}

fn config(health_check_interval: Duration) -> EngineClientConfig {
    let mut cfg = EngineClientConfig::new("t");
    cfg.dispatcher = DispatcherConfig {
        health_check_interval,
        ..DispatcherConfig::default()
    };
    cfg
}

/// A worker with the idle device check off, so each test scripts every call.
fn worker() -> (Arc<EngineClient>, Py<PyAny>) {
    let (engine, fake) = scripted_engine();
    let client = EngineClient::start(engine, config(Duration::ZERO));
    (Arc::new(client), fake)
}

fn set(fake: &Py<PyAny>, name: &str, value: &str) {
    Python::with_gil(|py| fake.bind(py).setattr(name, value).unwrap());
}

fn get_u64(fake: &Py<PyAny>, name: &str) -> u64 {
    Python::with_gil(|py| fake.bind(py).getattr(name).unwrap().extract().unwrap())
}

/// Open one request on `client` and wait for whatever ends it.
async fn one_request(client: &EngineClient) -> Event {
    let mut handle = client
        .open_streaming(16_000, 0, None)
        .await
        .expect("the worker refused the request");
    loop {
        let event = tokio::time::timeout(Duration::from_secs(10), handle.events.next())
            .await
            .expect("no event within 10 s")
            .expect("the event channel closed");
        if event.is_terminal() {
            // Ended by the engine: there is nothing left to cancel on drop.
            handle.finish();
            return event;
        }
    }
}

async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !holds() {
        assert!(Instant::now() < deadline, "never happened: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_failed_step_of_a_dead_engine_takes_the_worker_out() {
    let (client, fake) = worker();
    set(&fake, "mode", "die");
    assert!(matches!(one_request(&client).await, Event::Error { .. }));

    until("the worker is marked dead", || {
        client.dead_reason().is_some()
    })
    .await;
    let reason = client.not_serving_reason(STALL).unwrap();
    assert!(reason.starts_with("engine dead: "), "{reason}");
    assert!(reason.contains("cannot run another kernel"), "{reason}");
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_that_raises_on_a_live_engine_is_one_failed_step() {
    let (client, fake) = worker();
    set(&fake, "mode", "raise");
    assert!(matches!(one_request(&client).await, Event::Error { .. }));
    assert!(client.dead_reason().is_none());
    assert!(
        client.is_serving(STALL),
        "one failed step took the worker out"
    );

    set(&fake, "mode", "ok");
    assert!(matches!(one_request(&client).await, Event::Final { .. }));
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

/// The dead worker answers in microseconds, so its load is the lowest in the
/// pool: choosing by load alone is what sent it most of the traffic.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_sends_a_dead_worker_nothing() {
    let (dead, dead_fake) = worker();
    let (live, live_fake) = worker();
    set(&dead_fake, "mode", "die");
    assert!(matches!(one_request(&dead).await, Event::Error { .. }));
    until("the worker is marked dead", || dead.dead_reason().is_some()).await;
    let admitted_before = get_u64(&dead_fake, "admitted");

    let pool = EnginePool::new(vec![Arc::clone(&dead), Arc::clone(&live)]);
    assert!(pool.any_ready(), "one worker can still serve");
    assert!(pool.fatal().is_some(), "a dead worker means a dead process");
    for _ in 0..8 {
        assert_eq!(pool.pick_least_loaded(), Some(1));
        let handle = pool
            .open_streaming(16_000, 0, None)
            .await
            .expect("the live worker refused");
        // Its own step finishes it; dropping the handle must not cancel first.
        handle.finish();
    }
    until("the live worker took all eight", || {
        get_u64(&live_fake, "admitted") == 8
    })
    .await;
    assert_eq!(get_u64(&dead_fake, "admitted"), admitted_before);
    assert!(pool.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pool_with_no_worker_that_can_serve_says_why() {
    let (only, fake) = worker();
    set(&fake, "mode", "die");
    assert!(matches!(one_request(&only).await, Event::Error { .. }));
    until("the worker is marked dead", || only.dead_reason().is_some()).await;

    let pool = EnginePool::new(vec![Arc::clone(&only)]);
    assert!(!pool.any_ready());
    assert_eq!(pool.pick_least_loaded(), None);
    assert!(pool
        .not_ready_reason()
        .unwrap()
        .starts_with("engine dead: "));
    assert!(pool.open_streaming(16_000, 0, None).await.is_err());
    assert!(pool.shutdown(Duration::from_secs(10)).await);
}

/// Each request is answered by the engine, so no step raises -- which is all
/// the streak used to count.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn steps_that_fail_every_request_wedge_the_worker_until_one_succeeds() {
    let (client, fake) = worker();
    set(&fake, "mode", "fail_all");
    for n in 1..=3 {
        assert!(matches!(one_request(&client).await, Event::Final { .. }));
        if n < 3 {
            // Let the tick finish before reading the flag it sets.
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!client.is_wedged(), "wedged after {n} failed step(s)");
        }
    }
    until("the worker is wedged", || client.is_wedged()).await;
    assert!(client.dead_reason().is_none(), "wedged is not dead");
    let reason = client.not_serving_reason(STALL).unwrap();
    assert!(reason.starts_with("engine wedged: "), "{reason}");

    // A request already on this worker (a stream, say) that succeeds clears it.
    set(&fake, "mode", "ok");
    assert!(matches!(one_request(&client).await, Event::Final { .. }));
    until("the worker recovered", || !client.is_wedged()).await;
    assert!(client.is_serving(STALL));
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

/// Out of memory, or a request that failed for what it carried: the engine
/// does not publish those steps as its own failure, and three bad requests in
/// a row must not take a working server out of rotation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_requests_that_are_not_the_engines_fault_do_not() {
    let (client, fake) = worker();
    set(&fake, "mode", "fail_all_theirs");
    for _ in 0..5 {
        assert!(matches!(one_request(&client).await, Event::Final { .. }));
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!client.is_wedged());
    assert!(client.is_serving(STALL));
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_worker_has_its_device_checked() {
    let (engine, fake) = scripted_engine();
    let client = EngineClient::start(engine, config(Duration::from_millis(100)));

    until("the idle check ran", || {
        get_u64(&fake, "health_checks") >= 1
    })
    .await;
    assert!(client.is_serving(STALL));
    assert_eq!(get_u64(&fake, "steps"), 0, "an idle engine was stepped");

    // The GPU goes away while nobody is asking for anything.
    set(&fake, "health", "the engine's device is lost");
    until("the worker is marked dead", || {
        client.dead_reason().is_some()
    })
    .await;
    assert!(client.dead_reason().unwrap().contains("device is lost"));
    assert!(client.shutdown(Duration::from_secs(10)).await);
}

/// A cold kernel compile inside a step is minutes of an engine working.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_step_is_serving_until_it_is_a_stall() {
    let (client, fake) = worker();
    assert_eq!(client.busy_for(), None);
    set(&fake, "mode", "slow");
    let request = {
        let client = Arc::clone(&client);
        tokio::spawn(async move { one_request(&client).await })
    };

    until("the step is in progress", || {
        client
            .busy_for()
            .is_some_and(|d| d >= Duration::from_millis(300))
    })
    .await;
    assert!(
        client.is_serving(STALL),
        "a step in progress read as not ready"
    );
    let reason = client
        .not_serving_reason(Duration::from_millis(200))
        .unwrap();
    assert!(reason.starts_with("engine stalled: "), "{reason}");

    assert!(matches!(request.await.unwrap(), Event::Final { .. }));
    until("the tick ended", || client.busy_for().is_none()).await;
    assert!(client.is_serving(Duration::from_millis(200)));
    assert!(client.shutdown(Duration::from_secs(10)).await);
}
