// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Multi-worker pool: least-loaded admission, and a request stays where it was
//! admitted.
//!
//! "Stays" needs no table.  A handle carries the command sender of the worker
//! that admitted it, and that worker's router holds its event channel.  The
//! pool used to keep a `request_id -> worker` map besides, which nothing read:
//! entries went in on every streaming open and came out only when a front-end
//! reached its normal-completion `release` call, so every error, timeout and
//! disconnect left one behind for the life of the process.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use oasr_wire::DecodingParams;

use crate::client::EngineClient;
use crate::handle::{OfflineHandle, OfflineStreamHandle, StreamingHandle};
use crate::intake::{Intake, IntakeGuard};
use crate::EngineClientError;

/// How long one engine step may run before its worker is treated as hung.
///
/// Generous on purpose: the first use of a kernel family on a cold cache
/// compiles it inside a step, which takes minutes, and that engine is working.
pub const DEFAULT_STALL_AFTER: Duration = Duration::from_secs(300);

/// Owned by `oasr-server`; shared across HTTP and gRPC stacks via `Arc<_>`.
pub struct EnginePool {
    workers: Vec<Arc<EngineClient>>,
    /// Offline requests the front-ends have accepted and not submitted yet.
    intake: Arc<Intake>,
    /// A step in progress for longer than this is a hang.
    stall_after: Duration,
}

impl EnginePool {
    pub fn new(workers: Vec<Arc<EngineClient>>) -> Self {
        let intake = Intake::new();
        for w in &workers {
            w.attach_intake(Arc::clone(&intake), workers.len());
        }
        Self {
            workers,
            intake,
            stall_after: DEFAULT_STALL_AFTER,
        }
    }

    /// Set how long one step may run before its worker counts as hung.
    pub fn with_stall_after(mut self, stall_after: Duration) -> Self {
        self.stall_after = stall_after;
        self
    }

    /// Count an offline request in from the moment its handler starts: while
    /// its body uploads and its audio decodes, no engine can see it, and an
    /// engine that thinks itself idle captures CUDA graphs in front of it.
    /// Drop the guard once the request is submitted; see [`crate::intake`].
    pub fn accept(&self) -> IntakeGuard {
        self.intake.accept()
    }

    /// Offline requests accepted and not yet submitted.
    pub fn intake(&self) -> u32 {
        self.intake.accepted()
    }

    pub fn workers(&self) -> &[Arc<EngineClient>] {
        &self.workers
    }

    /// Number of workers in the pool.
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Pick the least-loaded worker that can serve.  Returns `None` if none can.
    ///
    /// A dead or wedged worker is skipped by what it *is*, not by how busy it
    /// looks: it answers every request with an error within milliseconds, so
    /// its load is always the lowest in the pool, and choosing by load alone
    /// sent it most of the traffic.
    pub fn pick_least_loaded(&self) -> Option<usize> {
        let mut best: Option<(usize, u32)> = None;
        for (i, w) in self.workers.iter().enumerate() {
            if !w.is_serving(self.stall_after) {
                continue;
            }
            let load = w.load();
            match best {
                None => best = Some((i, load)),
                Some((_, b)) if load < b => best = Some((i, load)),
                _ => {}
            }
        }
        best.map(|(i, _)| i)
    }

    /// Submit an offline request to the least-loaded worker.
    pub async fn submit_offline(
        &self,
        audio: Bytes,
        sample_rate: u32,
        priority: i32,
        decoding: Option<DecodingParams>,
    ) -> Result<OfflineHandle, EngineClientError> {
        let k = self
            .pick_least_loaded()
            .ok_or_else(|| EngineClientError::WorkerDown("no healthy workers".into()))?;
        self.workers[k]
            .submit_offline(audio, sample_rate, priority, decoding)
            .await
    }

    /// Submit an offline request whose *events* stream back incrementally, to
    /// the least-loaded worker.  The caller keeps pulling events from that
    /// worker through the handle.
    pub async fn submit_offline_streaming(
        &self,
        audio: Bytes,
        sample_rate: u32,
        priority: i32,
        decoding: Option<DecodingParams>,
    ) -> Result<OfflineStreamHandle, EngineClientError> {
        let k = self
            .pick_least_loaded()
            .ok_or_else(|| EngineClientError::WorkerDown("no healthy workers".into()))?;
        self.workers[k]
            .submit_offline_streaming(audio, sample_rate, priority, decoding)
            .await
    }

    /// Open a streaming request on the least-loaded worker.  Its chunks follow
    /// through the handle, which sends them to the worker that admitted it.
    pub async fn open_streaming(
        &self,
        sample_rate: u32,
        priority: i32,
        decoding: Option<DecodingParams>,
    ) -> Result<StreamingHandle, EngineClientError> {
        let k = self
            .pick_least_loaded()
            .ok_or_else(|| EngineClientError::WorkerDown("no healthy workers".into()))?;
        self.workers[k]
            .open_streaming(sample_rate, priority, decoding)
            .await
    }

    /// Stop every worker's dispatcher and wait, up to `timeout` in all, for
    /// their threads to exit.  Returns whether every one did.
    ///
    /// Each fails what it still has in flight with `SHUTDOWN` and releases its
    /// engine before exiting, so call this once the listeners have drained.
    pub async fn shutdown(&self, timeout: Duration) -> bool {
        for w in &self.workers {
            w.stop();
        }
        let joined =
            futures::future::join_all(self.workers.iter().map(|w| w.shutdown(timeout))).await;
        joined.into_iter().all(|ok| ok)
    }

    pub fn worker(&self, i: usize) -> Option<&Arc<EngineClient>> {
        self.workers.get(i)
    }

    /// First model info across workers (all should be identical when running
    /// the same checkpoint).
    pub fn model_info(&self) -> Option<oasr_wire::ModelInfo> {
        for w in &self.workers {
            if let Some(mi) = w.model_info() {
                return Some(mi);
            }
        }
        None
    }

    /// Whether any worker can be sent a request now.
    ///
    /// This is readiness.  It used to be "some worker ended a tick in the last
    /// five seconds", which a long tick failed: a cold kernel compile made a
    /// working server report not-ready, and the launcher restarts a replica
    /// that stays that way for a minute.
    pub fn any_ready(&self) -> bool {
        self.workers.iter().any(|w| w.is_serving(self.stall_after))
    }

    /// Why no worker can be sent a request, or `None` while one can.
    pub fn not_ready_reason(&self) -> Option<String> {
        if self.any_ready() {
            return None;
        }
        let reasons: Vec<String> = self
            .workers
            .iter()
            .filter_map(|w| w.not_serving_reason(self.stall_after))
            .collect();
        Some(if reasons.is_empty() {
            "no engine workers".to_owned()
        } else {
            reasons.join("; ")
        })
    }

    /// Why this process can never serve again, or `None`.
    ///
    /// One dead worker is enough.  Workers of one process share its CUDA
    /// context, and a device-side assert or an illegal address in one of them
    /// leaves that context unusable for all of them.  A server that sees this
    /// should drain and exit, so that whatever supervises it starts a process
    /// with a context that works.
    pub fn fatal(&self) -> Option<String> {
        self.workers.iter().find_map(|w| w.dead_reason())
    }
}

// Re-export so the `oasr-server` binary doesn't need to depend on tokio.
pub use crate::dispatcher::CmdEnvelope as CmdEnvelopePub;

// Allow tests to introspect.
#[doc(hidden)]
pub fn _new_pool_for_test(workers: Vec<Arc<EngineClient>>) -> EnginePool {
    EnginePool::new(workers)
}
