// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! How much audio the front-ends may hold at once.
//!
//! Each request was bounded on its own: a body up to `--max-audio-mib`, a
//! waveform up to `--max-audio-seconds`, and up to `--max-concurrent-requests`
//! of them.  At the defaults that is 256 requests of 256 MiB uploaded and 0.9
//! GiB decoded each, all of it resident before the engine refuses any: the
//! limits multiplied, and nothing bounded their product.
//!
//! [`AudioBudget`] is that bound, in bytes, for the process.  An upload
//! reserves its declared length before its body is read, and a decode reserves
//! its waveform, which then *carries* the reservation: it is released when the
//! last handle on those samples is dropped, wherever that happens -- the
//! request ended, or the engine took its copy.  A request that does not fit is
//! told to come back (`503`, `RESOURCE_EXHAUSTED`) rather than queued, because
//! what it would queue behind is memory.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A byte budget shared by every clone.
#[derive(Clone, Debug)]
pub struct AudioBudget(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    /// `u64::MAX` for no limit.
    limit: u64,
    held: AtomicU64,
}

impl AudioBudget {
    /// A budget of `limit_bytes`.
    pub fn new(limit_bytes: u64) -> Self {
        Self(Arc::new(Inner {
            limit: limit_bytes,
            held: AtomicU64::new(0),
        }))
    }

    /// No limit: every reservation succeeds.
    pub fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// The limit in bytes, or `None` when there is none.
    pub fn limit(&self) -> Option<u64> {
        (self.0.limit != u64::MAX).then_some(self.0.limit)
    }

    /// Bytes reserved now.
    pub fn held(&self) -> u64 {
        self.0.held.load(Ordering::Acquire)
    }

    /// Reserve `bytes`, or `None` when they do not fit beside what is held.
    ///
    /// A request larger than the whole budget is counted as the whole budget:
    /// it is served when nothing else is held, rather than never.  So the
    /// budget bounds what is held to itself, or to one request, whichever is
    /// larger.
    pub fn try_reserve(&self, bytes: u64) -> Option<AudioReservation> {
        let mut reservation = AudioReservation {
            budget: self.clone(),
            bytes: 0,
        };
        reservation.resize(bytes).then_some(reservation)
    }

    fn charge(&self, bytes: u64) -> u64 {
        bytes.min(self.0.limit)
    }
}

/// Bytes held against an [`AudioBudget`]; released on drop.
#[derive(Debug)]
pub struct AudioReservation {
    budget: AudioBudget,
    bytes: u64,
}

impl AudioReservation {
    /// The bytes this reservation was last sized to.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Change what is held to `bytes`.  Shrinking always succeeds.  Growing
    /// returns `false`, and leaves the reservation as it was, when the
    /// difference does not fit.
    pub fn resize(&mut self, bytes: u64) -> bool {
        let inner = &self.budget.0;
        let (old, new) = (self.budget.charge(self.bytes), self.budget.charge(bytes));
        if new <= old {
            inner.held.fetch_sub(old - new, Ordering::AcqRel);
            self.bytes = bytes;
            return true;
        }
        let grow = new - old;
        let grown = inner
            .held
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                held.checked_add(grow).filter(|total| *total <= inner.limit)
            });
        if grown.is_ok() {
            self.bytes = bytes;
        }
        grown.is_ok()
    }
}

impl Drop for AudioReservation {
    fn drop(&mut self) {
        let charged = self.budget.charge(self.bytes);
        self.budget.0.held.fetch_sub(charged, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_fits_is_held_until_it_is_dropped() {
        let budget = AudioBudget::new(100);
        let a = budget.try_reserve(60).expect("60 of 100 fits");
        assert_eq!(budget.held(), 60);
        assert!(budget.try_reserve(41).is_none(), "101 of 100 was let in");
        let b = budget.try_reserve(40).expect("exactly the rest fits");
        assert_eq!(budget.held(), 100);
        drop(a);
        assert_eq!(budget.held(), 40);
        drop(b);
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn a_reservation_follows_what_it_turned_out_to_hold() {
        let budget = AudioBudget::new(100);
        let mut estimate = budget.try_reserve(80).unwrap();
        assert!(estimate.resize(30), "shrinking never fails");
        assert_eq!((budget.held(), estimate.bytes()), (30, 30));

        let _other = budget.try_reserve(60).unwrap();
        assert!(!estimate.resize(50), "30 + 60 held: 50 does not fit");
        assert_eq!(
            (budget.held(), estimate.bytes()),
            (90, 30),
            "a refused grow changes nothing"
        );
        assert!(estimate.resize(40));
        assert_eq!(budget.held(), 100);
    }

    /// Otherwise a file longer than the budget could never be transcribed.
    #[test]
    fn one_request_larger_than_the_budget_is_served_alone() {
        let budget = AudioBudget::new(100);
        let small = budget.try_reserve(1).unwrap();
        assert!(
            budget.try_reserve(500).is_none(),
            "not beside anything else"
        );
        drop(small);
        let huge = budget.try_reserve(500).expect("alone, it is served");
        assert_eq!(budget.held(), 100, "charged as the whole budget");
        assert!(budget.try_reserve(1).is_none());
        drop(huge);
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn no_limit_reserves_anything() {
        let budget = AudioBudget::unlimited();
        assert_eq!(budget.limit(), None);
        let _a = budget.try_reserve(u64::MAX / 4).unwrap();
        let _b = budget.try_reserve(u64::MAX / 4).unwrap();
    }

    #[test]
    fn concurrent_reservations_never_exceed_the_budget() {
        let budget = AudioBudget::new(1_000);
        let peak = Arc::new(AtomicU64::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (budget, peak) = (budget.clone(), Arc::clone(&peak));
                std::thread::spawn(move || {
                    for _ in 0..20_000 {
                        if let Some(held) = budget.try_reserve(300) {
                            peak.fetch_max(budget.held(), Ordering::AcqRel);
                            drop(held);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(peak.load(Ordering::Acquire) <= 1_000);
        assert_eq!(budget.held(), 0);
    }
}
