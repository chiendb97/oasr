// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Requests a front-end has accepted and not yet submitted to an engine.
//!
//! An offline HTTP or gRPC request lives in the front-end while its body
//! uploads, while it waits for a decode slot and while it decodes.  No engine
//! can see it until it is submitted.  So the first request of a burst of 1000
//! reached an idle engine alone, with the other 999 still uploading.  The engine
//! took the quiet for a moment to capture a new CUDA graph: 87-181 ms holding
//! the GIL that each of the other 999 needed to be admitted.
//!
//! [`crate::EnginePool::accept`] counts a request in when its handler starts,
//! and the [`IntakeGuard`] it returns counts it out once the request has been
//! submitted (or abandoned).  Before each tick, each dispatcher hands its
//! share of the count to its engine (`ASREngine.set_upstream_waiting`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// The count of accepted, not-yet-submitted requests, shared by a pool's
/// front-ends and its dispatchers.
#[derive(Debug, Default)]
pub struct Intake {
    accepted: AtomicU32,
}

impl Intake {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Count one request in until the returned guard is dropped.
    pub fn accept(self: &Arc<Self>) -> IntakeGuard {
        self.accepted.fetch_add(1, Ordering::Relaxed);
        IntakeGuard {
            intake: Arc::clone(self),
        }
    }

    /// Requests accepted and not yet submitted.
    pub fn accepted(&self) -> u32 {
        self.accepted.load(Ordering::Relaxed)
    }
}

/// One request held in an [`Intake`] count.
///
/// Drop it once the request is submitted. Every early return drops it too, so
/// a request refused for a bad form, a codec it cannot decode or a full engine
/// is counted out on the same path.
#[must_use = "dropping the guard counts the request out at once"]
#[derive(Debug)]
pub struct IntakeGuard {
    intake: Arc<Intake>,
}

impl IntakeGuard {
    /// Count the request out: it has reached the engine's command channel.
    /// The same as dropping the guard, named for the call sites.
    pub fn submitted(self) {}
}

impl Drop for IntakeGuard {
    fn drop(&mut self) {
        // Saturating, as a guard is the only way in, but a wrap would read as
        // four billion requests and defer every capture for good.
        let _ = self
            .intake
            .accepted
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }
}

/// A dispatcher's view of its pool's [`Intake`]: the share of the accepted
/// requests that can be expected to land on it.
#[derive(Debug)]
pub(crate) struct IntakeShare {
    intake: Arc<Intake>,
    workers: u32,
}

impl IntakeShare {
    pub(crate) fn new(intake: Arc<Intake>, workers: usize) -> Self {
        Self {
            intake,
            workers: u32::try_from(workers.max(1)).unwrap_or(u32::MAX),
        }
    }

    /// Requests upstream of this worker: an even split of the accepted ones,
    /// rounded up, since the pool admits each to the least-loaded worker.
    pub(crate) fn upstream(&self) -> u32 {
        self.intake.accepted().div_ceil(self.workers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guard_counts_its_request_until_it_is_dropped() {
        let intake = Intake::new();
        let a = intake.accept();
        let b = intake.accept();
        assert_eq!(intake.accepted(), 2);
        a.submitted();
        assert_eq!(intake.accepted(), 1);
        drop(b);
        assert_eq!(intake.accepted(), 0);
    }

    #[test]
    fn each_worker_sees_its_share_rounded_up() {
        let intake = Intake::new();
        let guards: Vec<_> = (0..5).map(|_| intake.accept()).collect();
        assert_eq!(IntakeShare::new(intake.clone(), 1).upstream(), 5);
        assert_eq!(IntakeShare::new(intake.clone(), 2).upstream(), 3);
        assert_eq!(IntakeShare::new(intake.clone(), 8).upstream(), 1);
        // An empty pool divides by one, not by zero.
        assert_eq!(IntakeShare::new(intake.clone(), 0).upstream(), 5);
        drop(guards);
        assert_eq!(IntakeShare::new(intake, 2).upstream(), 0);
    }

    #[test]
    fn the_count_never_wraps_below_zero() {
        let intake = Intake::new();
        let guard = intake.accept();
        intake.accepted.store(0, Ordering::Relaxed);
        drop(guard);
        assert_eq!(intake.accepted(), 0);
    }
}
