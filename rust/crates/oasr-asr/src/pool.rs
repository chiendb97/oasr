// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Whole-clip decodes off the async runtime.
//!
//! [`decode_audio`] is CPU work for as long as the clip is: an hour of MP3
//! decodes and resamples in about five seconds on one core.  Run inline in a
//! request handler it holds that tokio worker for the whole time, and with it
//! every health check, metrics scrape and streaming forward queued behind it, so
//! a few long uploads stalled the server's own probes.  [`DecodePool`] runs each
//! decode on tokio's blocking pool instead, behind a semaphore: a burst of long
//! uploads becomes a queue of waiting requests rather than one busy thread --
//! and one decoded waveform in memory -- per request.
//!
//! Not every decode goes there.  Raw PCM already at the target rate is one
//! linear pass over the body -- about 10 us for a typical short request --
//! while the hop to a blocking thread and back costs more than that alone, and
//! milliseconds at its tail under load.  Such a body runs inline up to
//! [`INLINE_MAX_SAMPLES`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use tokio::sync::Semaphore;

use crate::audio::{decode_audio, linear_pass_samples, AudioError, DecodeOptions, DecodedAudio};
use crate::budget::{AudioBudget, AudioReservation};

/// How many times larger than its body a compressed upload is assumed to
/// decode, when reserving its waveform before decoding it.  32 kbit/s mono to
/// 16 kHz f32 is 128x; real uploads are mostly well under that.  Low on
/// purpose: the reservation is corrected to the true size once the decode has
/// it, and an over-estimate would turn away requests that fit.
const ASSUMED_EXPANSION: u64 = 64;

/// Most samples [`DecodePool::decode`] decodes on the calling thread, when the
/// decode is a single pass over raw PCM with no rate conversion: 16 s at
/// 16 kHz, which covers most unary requests.  Counted in samples, not bytes,
/// because the encodings differ per sample: f32 and LINEAR16 widen at a fraction
/// of a nanosecond each, G.711 at about one, so this bound is tens of
/// microseconds of work for the former and a few hundred for the latter.
pub const INLINE_MAX_SAMPLES: usize = 1 << 18;

/// One decode waiting for a slot, counted until dropped.
struct Waiting(Arc<AtomicUsize>);

impl Waiting {
    fn enter(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(count))
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Runs [`decode_audio`] on tokio's blocking pool, at most
/// [`max_concurrent`](Self::max_concurrent) at a time.
///
/// Cheap to clone; clones share the bound, so one pool covers every surface of
/// a process.
#[derive(Clone, Debug)]
pub struct DecodePool {
    permits: Arc<Semaphore>,
    max_concurrent: usize,
    /// Decodes waiting for a permit: the queue a burst of long uploads forms.
    waiting: Arc<AtomicUsize>,
    /// What every waveform this pool produces is counted against.
    budget: AudioBudget,
}

impl DecodePool {
    /// A pool running at most `max_concurrent` decodes at once (at least one).
    pub fn new(max_concurrent: usize) -> Self {
        let max_concurrent = max_concurrent.max(1);
        Self {
            permits: Arc::new(Semaphore::new(max_concurrent)),
            max_concurrent,
            waiting: Arc::new(AtomicUsize::new(0)),
            budget: AudioBudget::unlimited(),
        }
    }

    /// Count every waveform this pool decodes against `budget`, and refuse a
    /// decode whose waveform does not fit (`AudioError::Busy`).
    pub fn with_budget(mut self, budget: AudioBudget) -> Self {
        self.budget = budget;
        self
    }

    /// The budget this pool's waveforms are counted against.  The front-ends
    /// reserve upload bodies from the same one, so "audio held" is one number.
    pub fn budget(&self) -> &AudioBudget {
        &self.budget
    }

    /// Make room, in `held`, for the waveform `body` will decode to beside
    /// what `held` already counts: exactly, for raw PCM, whose length says so;
    /// from [`ASSUMED_EXPANSION`] otherwise, capped at the decode's own ceiling.
    fn reserve_for(
        &self,
        held: &mut AudioReservation,
        body: &Bytes,
        opts: &DecodeOptions<'_>,
    ) -> Result<(), AudioError> {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let ceiling = opts.max_samples.map(|n| n as u64 * f32_bytes);
        let estimate = match linear_pass_samples(body, opts) {
            Some(samples) => samples as u64 * f32_bytes,
            None => (body.len() as u64).saturating_mul(ASSUMED_EXPANSION),
        };
        let waveform = ceiling.map_or(estimate, |c| estimate.min(c));
        let wanted = held.bytes().saturating_add(waveform);
        if held.resize(wanted) {
            Ok(())
        } else {
            Err(self.busy(wanted))
        }
    }

    fn busy(&self, wanted: u64) -> AudioError {
        AudioError::Busy(wanted, self.budget.limit().unwrap_or(u64::MAX))
    }

    /// Size `held` to the waveform that was actually decoded -- the body it
    /// also counted is gone by now -- and attach it, so the reservation lasts
    /// exactly as long as the samples do.
    fn hold(
        &self,
        mut held: AudioReservation,
        audio: DecodedAudio,
    ) -> Result<DecodedAudio, AudioError> {
        let actual = audio.samples.len() as u64;
        if !held.resize(actual) {
            return Err(self.busy(actual));
        }
        Ok(DecodedAudio {
            sample_rate: audio.sample_rate,
            samples: Bytes::from_owner(Held {
                samples: audio.samples,
                _held: held,
            }),
        })
    }

    /// A pool bounded by the number of CPUs this process may use: decoding is
    /// CPU-bound, so more at once only shares the same cores among more
    /// resident waveforms.
    pub fn per_cpu() -> Self {
        Self::new(std::thread::available_parallelism().map_or(1, |n| n.get()))
    }

    /// Decodes this pool runs at once.
    pub fn max_concurrent(&self) -> usize {
        self.max_concurrent
    }

    /// Decodes holding a slot now.  A decode keeps its slot until it has
    /// finished, also when the request that asked for it is gone.
    pub fn running(&self) -> usize {
        self.max_concurrent
            .saturating_sub(self.permits.available_permits())
    }

    /// Decodes waiting for a slot now.
    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    /// [`decode_audio`] off the calling task's worker thread, unless it is a
    /// short raw-PCM pass (see [`INLINE_MAX_SAMPLES`]), which runs in place.
    ///
    /// Waits for a slot first.  The slot is held by the decode, not by the
    /// caller, so a request dropped mid-decode (a client disconnect, a timeout)
    /// frees it only when that decode has actually finished: the bound counts
    /// work in progress, never just the requests still waiting for it.
    pub async fn decode(
        &self,
        body: Bytes,
        opts: &DecodeOptions<'_>,
    ) -> Result<DecodedAudio, AudioError> {
        self.decode_holding(body, opts, None).await
    }

    /// [`Self::decode`] for a caller that reserved `body` before reading it.
    ///
    /// `held` is that reservation, and the request's one account from here on:
    /// it grows by the waveform for the length of the decode, and then counts
    /// the waveform alone.  One account rather than two is what lets a request
    /// larger than the whole budget be served when nothing else is held: its
    /// upload and its waveform do not have to fit beside each other.  With
    /// `None` the body is counted here, as it is for a caller (gRPC) that had
    /// the body before it could ask.
    pub async fn decode_holding(
        &self,
        body: Bytes,
        opts: &DecodeOptions<'_>,
        held: Option<AudioReservation>,
    ) -> Result<DecodedAudio, AudioError> {
        let mut held = match held {
            Some(held) => held,
            None => self
                .budget
                .try_reserve(body.len() as u64)
                .ok_or_else(|| self.busy(body.len() as u64))?,
        };
        // Before the decode, and before waiting for a slot to run it in: a
        // request that will not fit should not hold its upload while it queues.
        self.reserve_for(&mut held, &body, opts)?;
        if linear_pass_samples(&body, opts).is_some_and(|n| n <= INLINE_MAX_SAMPLES) {
            return self.hold(held, decode_audio(&body, opts)?);
        }
        let permit = {
            // Counted while it waits, and not after: also when the request is
            // dropped before a slot comes free.
            let _waiting = Waiting::enter(&self.waiting);
            Arc::clone(&self.permits)
                .acquire_owned()
                .await
                .map_err(|_| AudioError::DecodeTask("the decode pool is closed".into()))?
        };
        let hint = opts.hint.map(str::to_owned);
        let (encoding, source_sample_rate, target_sample_rate, max_samples) = (
            opts.encoding,
            opts.source_sample_rate,
            opts.target_sample_rate,
            opts.max_samples,
        );
        // The reservation goes with the decode, as the slot does: a request
        // dropped mid-decode gives neither back until the decode has finished
        // and its waveform is gone.
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let decoded = decode_audio(
                &body,
                &DecodeOptions {
                    hint: hint.as_deref(),
                    encoding,
                    source_sample_rate,
                    target_sample_rate,
                    max_samples,
                },
            );
            (held, decoded)
        });
        match task.await {
            Ok((held, decoded)) => self.hold(held, decoded?),
            Err(e) => {
                // A decoder that panics on some input is a bug to fix, but it
                // is that request's failure: answer it, and keep the worker.
                let reason = if e.is_panic() {
                    panic_message(e.into_panic())
                } else {
                    e.to_string()
                };
                tracing::error!(%reason, "audio decode task failed");
                Err(AudioError::DecodeTask(reason))
            }
        }
    }
}

/// Decoded samples together with the budget they are counted against: the
/// reservation is released when the last handle on the samples is dropped.
struct Held {
    samples: Bytes,
    _held: AudioReservation,
}

impl AsRef<[u8]> for Held {
    fn as_ref(&self) -> &[u8] {
        &self.samples
    }
}

impl Default for DecodePool {
    fn default() -> Self {
        Self::per_cpu()
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(s) => *s,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map_or_else(|| "decoder panicked".to_owned(), |s| (*s).to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{PcmEncoding, SourceEncoding};

    fn pcm_i16(n: usize) -> Bytes {
        (0..n)
            .flat_map(|i| (((i % 200) as i16) * 100).to_le_bytes())
            .collect::<Vec<u8>>()
            .into()
    }

    fn opts(target: u32) -> DecodeOptions<'static> {
        DecodeOptions {
            encoding: SourceEncoding::Pcm(PcmEncoding::I16Le),
            source_sample_rate: Some(8_000),
            target_sample_rate: Some(target),
            ..Default::default()
        }
    }

    /// The pool is a different thread, not a different answer.
    #[tokio::test]
    async fn decodes_exactly_what_decode_audio_does() {
        let body = pcm_i16(8_000);
        let pool = DecodePool::new(2);
        for target in [8_000, 16_000] {
            let inline = decode_audio(&body, &opts(target)).unwrap();
            let pooled = pool.decode(body.clone(), &opts(target)).await.unwrap();
            assert_eq!(pooled.sample_rate, inline.sample_rate);
            assert_eq!(pooled.samples, inline.samples);
        }
        let err = pool
            .decode(body.slice(..3), &opts(16_000))
            .await
            .unwrap_err();
        assert!(matches!(err, AudioError::Misaligned(3, 2)), "{err:?}");
    }

    /// The decode must leave the worker that asked for it.  On a
    /// current-thread runtime there is exactly one worker, so a decode run
    /// inline would hold it until done and no other task could be polled.
    #[tokio::test(flavor = "current_thread")]
    async fn the_runtime_keeps_running_while_a_decode_does() {
        let pool = DecodePool::new(1);
        // Milliseconds of work in an optimized build, far more than a yield.
        let body = pcm_i16(8_000 * 20);
        let decode = tokio::spawn({
            let pool = pool.clone();
            async move { pool.decode(body, &opts(16_000)).await.map(|_| ()) }
        });
        // Let the decode start: it is the only other task, so one yield runs
        // it up to its first await.
        tokio::task::yield_now().await;
        // Count how often this task gets polled while the decode runs.
        let mut ticks = 0u32;
        while !decode.is_finished() {
            tokio::task::yield_now().await;
            ticks += 1;
        }
        decode.await.unwrap().unwrap();
        assert!(ticks > 0, "the decode ran on the runtime's only worker");
    }

    /// Whether `decode` finished on its first poll, i.e. without leaving the
    /// calling thread.
    fn ran_in_place(pool: &DecodePool, body: Bytes, opts: &DecodeOptions<'_>) -> bool {
        use std::future::Future;
        let mut fut = std::pin::pin!(pool.decode(body, opts));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        fut.as_mut().poll(&mut cx).is_ready()
    }

    /// Only a short raw-PCM pass with no rate conversion stays on the caller's
    /// thread: the hop costs more than that work.  A resample, a container or a
    /// long body each goes to the pool.
    /// The queue a burst of long uploads forms is countable: how many decodes
    /// hold a slot, and how many wait for one.  A request that gives up while
    /// it waits is no longer waiting.
    #[tokio::test]
    async fn the_pool_says_how_many_decodes_run_and_how_many_wait() {
        let pool = DecodePool::new(1);
        assert_eq!((pool.running(), pool.waiting()), (0, 0));

        // The one slot is taken, as a long decode would hold it.
        let slot = Arc::clone(&pool.permits).acquire_owned().await.unwrap();
        assert_eq!(pool.running(), 1);

        // Resampled (8 kHz to 16 kHz), so not one pass in place: it needs a slot.
        let decode = |pool: DecodePool| {
            tokio::spawn(async move {
                pool.decode(pcm_i16(800), &opts(16_000))
                    .await
                    .map(|d| d.samples.len())
            })
        };
        let (first, second) = (decode(pool.clone()), decode(pool.clone()));
        for _ in 0..200 {
            if pool.waiting() == 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(pool.waiting(), 2);

        // One gives up while it waits.
        second.abort();
        let _ = second.await;
        assert_eq!(pool.waiting(), 1);

        // The slot comes free: the other runs, and nothing is left counted.
        drop(slot);
        assert!(first.await.unwrap().is_ok());
        assert_eq!((pool.running(), pool.waiting()), (0, 0));
    }

    #[tokio::test]
    async fn only_a_short_raw_pass_runs_in_place() {
        let pool = DecodePool::new(4);
        let short = pcm_i16(8_000);
        assert!(ran_in_place(&pool, short.clone(), &opts(8_000)));
        assert!(!ran_in_place(&pool, short.clone(), &opts(16_000)));
        let long = pcm_i16(INLINE_MAX_SAMPLES + 1);
        assert!(!ran_in_place(&pool, long, &opts(8_000)));
        // The same samples behind a WAV header: a container, so pooled.
        let mut wav = b"RIFF\0\0\0\0WAVE".to_vec();
        wav.extend_from_slice(&short);
        assert!(!ran_in_place(&pool, wav.into(), &opts(8_000)));
    }

    #[test]
    fn a_pool_always_has_a_slot() {
        assert_eq!(DecodePool::new(0).max_concurrent(), 1);
        assert!(DecodePool::per_cpu().max_concurrent() >= 1);
    }

    #[test]
    fn a_panic_payload_keeps_its_message() {
        assert_eq!(panic_message(Box::new("boom")), "boom");
        assert_eq!(panic_message(Box::new(String::from("bang"))), "bang");
        assert_eq!(panic_message(Box::new(7u8)), "decoder panicked");
    }

    /// One second of 16-bit PCM at 8 kHz, converted to 16 kHz f32: 16 000 bytes
    /// in, 64 000 bytes of waveform out.
    const BODY: u64 = 16_000;
    const WAVEFORM: u64 = 64_000;

    fn budgeted(limit: u64) -> DecodePool {
        DecodePool::new(2).with_budget(AudioBudget::new(limit))
    }

    /// The waveform is in the command channel, then with the dispatcher, long
    /// after the handler that decoded it has moved on: the reservation has to
    /// follow the samples, not the call.
    #[tokio::test]
    async fn a_waveform_carries_its_reservation_until_it_is_dropped() {
        let pool = budgeted(1 << 20);
        let audio = pool.decode(pcm_i16(8_000), &opts(16_000)).await.unwrap();
        assert_eq!(audio.samples.len() as u64, WAVEFORM);
        assert_eq!(
            pool.budget().held(),
            WAVEFORM,
            "the body is gone; the waveform is held"
        );

        let second_handle = audio.samples.clone();
        drop(audio);
        assert_eq!(
            pool.budget().held(),
            WAVEFORM,
            "one handle on the samples is still alive"
        );
        drop(second_handle);
        assert_eq!(pool.budget().held(), 0);
    }

    #[tokio::test]
    async fn a_decode_that_does_not_fit_is_refused_and_leaves_nothing_held() {
        let pool = budgeted(BODY + WAVEFORM);
        let _other = pool.budget().try_reserve(1).unwrap();
        let err = pool
            .decode(pcm_i16(8_000), &opts(16_000))
            .await
            .unwrap_err();
        assert!(matches!(err, AudioError::Busy(..)), "{err:?}");
        assert!(err.to_string().contains("retry"), "{err}");
        assert_eq!(pool.budget().held(), 1);
    }

    /// The upload was reserved before it was read; the decode goes on from
    /// that account instead of opening a second one beside it.
    #[tokio::test]
    async fn a_reservation_made_for_the_upload_becomes_the_waveforms() {
        let pool = budgeted(1 << 20);
        let for_the_upload = pool.budget().try_reserve(BODY).unwrap();
        let audio = pool
            .decode_holding(pcm_i16(8_000), &opts(16_000), Some(for_the_upload))
            .await
            .unwrap();
        assert_eq!(pool.budget().held(), WAVEFORM);
        drop(audio);
        assert_eq!(pool.budget().held(), 0);
    }

    /// Two accounts would have had to fit beside each other, and a file
    /// longer than the budget could never have been transcribed.
    #[tokio::test]
    async fn one_request_larger_than_the_budget_is_served_alone() {
        let pool = budgeted(1_000);
        let for_the_upload = pool.budget().try_reserve(BODY).unwrap();
        let audio = pool
            .decode_holding(pcm_i16(8_000), &opts(16_000), Some(for_the_upload))
            .await
            .expect("alone, it is served");
        assert_eq!(pool.budget().held(), 1_000, "charged as the whole budget");
        let err = pool.decode(pcm_i16(80), &opts(16_000)).await.unwrap_err();
        assert!(
            matches!(err, AudioError::Busy(..)),
            "nothing fits beside it: {err:?}"
        );
        drop(audio);
        assert!(pool.decode(pcm_i16(80), &opts(16_000)).await.is_ok());
    }

    /// The path that leaves the calling thread: the reservation goes with the
    /// decode and comes back on the waveform.
    #[tokio::test]
    async fn the_blocking_path_accounts_the_same_way() {
        let pool = budgeted(1 << 30);
        let n = INLINE_MAX_SAMPLES + 8_000;
        let audio = pool.decode(pcm_i16(n), &opts(8_000)).await.unwrap();
        assert_eq!(pool.budget().held(), audio.samples.len() as u64);
        drop(audio);
        assert_eq!(pool.budget().held(), 0);
    }
}
