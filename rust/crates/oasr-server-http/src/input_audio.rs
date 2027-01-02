// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! What a realtime session holds of its client's audio.
//!
//! An engine may end a turn before the client does: at a pause, or where its
//! cache for the stream is full.  Either is a place in the audio, and a client
//! that sends faster than real time has sent more by then.  The engine forgets a
//! request with its final, so everything it had been given past that place was
//! lost: a recording sent at once lost all but its first utterance, or all that
//! did not fit in the cache.
//!
//! So the session keeps its own copy of what the engine has not said it read,
//! and the next turn begins with it.  The turns are then the same whatever the
//! pace, and no audio falls between two of them.

use std::collections::VecDeque;
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use oasr_asr::{AudioError, PcmEncoding, PcmStream};
use oasr_metrics as om;
use tokio::time::Instant;
use tracing::warn;

/// How far past what the engine has read, or is sure to read, a turn's audio is
/// sent, to begin with.
///
/// Many encoder windows, so an engine is never left waiting for audio that is
/// here; and not the whole of a long recording, because what was sent past the
/// end of a turn is sent again in the next.
const SEND_AHEAD: Duration = Duration::from_secs(8);

/// How long the engine may go without saying it has read more, while there is
/// more to send, before it is sent twice as far ahead.
///
/// It says so on its partials, and there are none while it skips silence, or
/// ever when it is configured to send finals only.
const PROGRESS_WAIT: Duration = Duration::from_millis(200);

/// How much a turn must leave behind to open the next one by itself.  Less is
/// the end of a live client's last chunk: it waits for the client's next, so a
/// session whose client has stopped sending holds no engine stream.
const OPENS_TURN: Duration = Duration::from_millis(500);

/// The least a commit makes a turn of, which is OpenAI's own minimum.
const COMMITS_TURN: Duration = Duration::from_millis(100);

const SAMPLE_BYTES: usize = std::mem::size_of::<f32>();

/// Engine-rate f32 audio in the pieces it came in, counted in samples.
#[derive(Default)]
struct Samples {
    pieces: VecDeque<Bytes>,
    len: usize,
}

impl Samples {
    fn push(&mut self, piece: Bytes) {
        if !piece.is_empty() {
            self.len += piece.len() / SAMPLE_BYTES;
            self.pieces.push_back(piece);
        }
    }

    /// The first piece, or its first `max` samples.
    fn pop(&mut self, max: usize) -> Option<Bytes> {
        let front = self.pieces.front_mut().filter(|_| max > 0)?;
        let piece = if front.len() / SAMPLE_BYTES > max {
            front.split_to(max * SAMPLE_BYTES)
        } else {
            self.pieces.pop_front()?
        };
        self.len -= piece.len() / SAMPLE_BYTES;
        Some(piece)
    }

    /// Drop the first `n` samples.
    fn skip(&mut self, n: usize) {
        let left = self.len.saturating_sub(n);
        while self.pop(self.len - left).is_some() {}
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

/// What the engine is handed next of a turn's audio.
#[derive(Debug, PartialEq)]
pub(crate) enum Piece {
    More(Bytes),
    /// The end of it, which may be empty.
    Last(Bytes),
}

/// The audio of one realtime session that no finished turn covers.
///
/// Positions are in samples at the engine's rate, from the session's first.
pub(crate) struct InputAudio {
    sample_rate: u32,
    /// Decodes what the client sends.  Kept across a turn the engine ended: the
    /// samples its resampler holds back are the next turn's first.
    decoder: Option<PcmStream>,
    /// Given to the engine in the open turn, from the first sample it has not
    /// said it read.
    sent: Samples,
    /// Not given to the engine yet.
    waiting: Samples,
    /// Where the first sample held is.
    position: u64,
    /// The client has committed what is held: no more follows it.
    committed: bool,

    /// Where the open turn began.
    turn_start: u64,
    /// The first place the engine may end the open turn at before its audio
    /// does, if it may.
    may_end: Option<u64>,
    /// The engine has been handed the end of the turn's audio.
    closed: bool,
    /// How many samples past what it has read, or is sure to, the engine is sent.
    ahead: usize,
    /// When the engine last said it had read more, or was sent further ahead.
    progress_at: Instant,
}

impl InputAudio {
    pub(crate) fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            decoder: None,
            sent: Samples::default(),
            waiting: Samples::default(),
            position: 0,
            committed: false,
            turn_start: 0,
            may_end: None,
            closed: false,
            ahead: 0,
            progress_at: Instant::now(),
        }
    }

    fn samples_in(&self, time: Duration) -> usize {
        (time.as_secs_f64() * f64::from(self.sample_rate)).round() as usize
    }

    // ---- what the client does ----

    /// Hold a chunk from the client.  Returns the seconds of audio it decoded
    /// to, which for a resampled stream is not exactly what was in it.
    ///
    /// A chunk in another format than the last ends that one's decoder, not
    /// its audio.
    pub(crate) fn append(
        &mut self,
        chunk: &[u8],
        encoding: PcmEncoding,
        source_rate: u32,
    ) -> Result<f64, AudioError> {
        let same = |d: &PcmStream| (d.encoding(), d.source_rate()) == (encoding, source_rate);
        if !self.decoder.as_ref().is_some_and(same) {
            self.end_decoder();
        }
        let mut decoder = match self.decoder.take() {
            Some(decoder) => decoder,
            None => PcmStream::new(encoding, source_rate, self.sample_rate)?,
        };
        let audio = decoder.decode_chunk(chunk)?;
        self.decoder = Some(decoder);
        let seconds = om::f32_pcm_seconds(audio.len(), self.sample_rate);
        self.waiting.push(audio);
        Ok(seconds)
    }

    /// Hold what is left in the decoder, whose audio has ended.
    fn end_decoder(&mut self) {
        let Some(mut decoder) = self.decoder.take() else {
            return;
        };
        match decoder.flush() {
            Ok(tail) => self.waiting.push(tail),
            Err(e) => warn!(reason = %e, "resampler flush failed; dropping tail"),
        }
    }

    /// The client has ended its input: what is held is all of it.
    pub(crate) fn commit(&mut self) {
        // The resampler's tail is the end of the last word.
        self.end_decoder();
        self.committed = true;
    }

    /// Whether the client has committed, and a turn is still to be made of
    /// some of what it did.
    pub(crate) fn is_committed(&self) -> bool {
        self.committed
    }

    /// Drop everything held, a commit of it included.
    pub(crate) fn clear(&mut self) {
        self.decoder = None;
        self.position += (self.sent.len + self.waiting.len) as u64;
        self.sent.clear();
        self.waiting.clear();
        self.committed = false;
    }

    // ---- turns ----

    /// Whether what is held opens a turn without waiting for the client.
    pub(crate) fn opens_turn(&self) -> bool {
        let least = if self.committed {
            COMMITS_TURN
        } else {
            OPENS_TURN
        };
        self.waiting.len >= self.samples_in(least)
    }

    /// Open a turn at the first sample held.
    ///
    /// `may_end_after`: the seconds of it the engine reads before it may end it
    /// by itself: none for one that ends turns at a pause, all that fits in its
    /// cache for one that only runs out of that.  `None` if it never does: the
    /// turn lasts until the client's commit, so its audio is the engine's once
    /// handed over and nothing of it is kept here.
    pub(crate) fn begin_turn(&mut self, may_end_after: Option<f64>) {
        self.turn_start = self.position;
        self.may_end = may_end_after.map(|seconds| self.place(seconds));
        self.closed = false;
        self.ahead = self.samples_in(SEND_AHEAD);
        self.progress_at = Instant::now();
    }

    /// Where the sample is that comes `seconds` into the open turn.
    fn place(&self, seconds: f64) -> u64 {
        let samples = (seconds.max(0.0) * f64::from(self.sample_rate)).round() as u64;
        self.turn_start.saturating_add(samples)
    }

    /// How many more samples the engine may be sent now.
    fn room(&self) -> usize {
        let Some(may_end) = self.may_end else {
            return usize::MAX;
        };
        let to = self.position.max(may_end).saturating_add(self.ahead as u64);
        to.saturating_sub(self.position + self.sent.len as u64) as usize
    }

    /// The next piece due to the engine, if one is.
    pub(crate) fn next_piece(&mut self) -> Option<Piece> {
        if self.closed {
            return None;
        }
        let piece = self.waiting.pop(self.room());
        if let Some(audio) = &piece {
            if self.may_end.is_some() {
                self.sent.push(audio.clone());
            } else {
                self.position += (audio.len() / SAMPLE_BYTES) as u64;
            }
        }
        if self.committed && self.waiting.len == 0 {
            self.closed = true;
            return Some(Piece::Last(piece.unwrap_or_default()));
        }
        piece.map(Piece::More)
    }

    /// When to call [`Self::send_further`], if audio is being held back.
    pub(crate) fn overdue_at(&self) -> Option<Instant> {
        let held_back = !self.closed && self.waiting.len > 0 && self.room() == 0;
        held_back.then(|| self.progress_at + PROGRESS_WAIT)
    }

    /// The engine has not said it read more: send it further ahead.
    pub(crate) fn send_further(&mut self) {
        self.ahead = self.ahead.saturating_mul(2);
        self.progress_at = Instant::now();
    }

    /// The engine has read `seconds` of the open turn's audio.
    pub(crate) fn read_to(&mut self, seconds: f64) {
        let on = self.place(seconds);
        let n = on.saturating_sub(self.position).min(self.sent.len as u64) as usize;
        if n > 0 {
            self.sent.skip(n);
            self.position += n as u64;
            self.progress_at = Instant::now();
        }
    }

    /// The engine has ended the open turn, having read `seconds` of it, or all
    /// it was sent if it did not say.  What it was sent past that is the next
    /// turn's.
    pub(crate) fn end_turn(&mut self, seconds: Option<f64>) {
        self.read_to(seconds.unwrap_or(f64::INFINITY));
        if self.position == self.turn_start {
            // It read nothing.  The same audio would get the same answer, and a
            // session must not go round on it for ever.
            self.read_to(f64::INFINITY);
        }
        // What was sent comes before what was not.
        self.sent.len += self.waiting.len;
        self.sent.pieces.append(&mut self.waiting.pieces);
        self.waiting = std::mem::take(&mut self.sent);
        if self.committed && !self.opens_turn() {
            self.clear();
        }
    }

    /// Everything held, in one piece, as read: an offline engine's turn.
    pub(crate) fn take(&mut self) -> Bytes {
        let mut whole = BytesMut::with_capacity(self.waiting.len * SAMPLE_BYTES);
        for piece in self.waiting.pieces.drain(..) {
            whole.extend_from_slice(&piece);
        }
        self.clear();
        whole.freeze()
    }

    // ---- where things are ----

    /// Samples held and not given to the engine.
    pub(crate) fn waiting(&self) -> usize {
        self.waiting.len
    }

    /// Milliseconds of the session before the first sample held.
    pub(crate) fn position_ms(&self) -> i64 {
        (self.position as f64 * 1000.0 / f64::from(self.sample_rate)).round() as i64
    }

    /// Seconds the last turn took of the session's audio.
    pub(crate) fn turn_seconds(&self) -> f64 {
        (self.position - self.turn_start) as f64 / f64::from(self.sample_rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;
    const SECOND: usize = RATE as usize;

    /// A turn of an engine that may end it anywhere.
    const AT_A_PAUSE: Option<f64> = Some(0.0);

    /// Samples `from..from + n` of a session whose sample `i` has the value
    /// `i`, so that whatever comes out says where it came from.
    fn ramp(from: usize, n: usize) -> Vec<u8> {
        (from..from + n)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect()
    }

    fn values(audio: &[u8]) -> Vec<f32> {
        audio
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    /// The samples of `audio`, which must be in a row: `first..end`.
    fn range(audio: &[u8]) -> (usize, usize) {
        let v = values(audio);
        let first = v.first().map_or(0, |&x| x as usize);
        assert_eq!(audio, ramp(first, v.len()), "a gap or a repeat");
        (first, first + v.len())
    }

    /// A session that has taken in `seconds` of the ramp.
    fn holding(seconds: usize) -> InputAudio {
        let mut input = InputAudio::new(RATE);
        append(&mut input, 0, seconds * SECOND);
        input
    }

    fn append(input: &mut InputAudio, from: usize, n: usize) {
        input
            .append(&ramp(from, n), PcmEncoding::F32Le, RATE)
            .unwrap();
    }

    /// Everything due to the engine now, and whether the turn's end was in it.
    fn due(input: &mut InputAudio) -> (Vec<u8>, bool) {
        let mut out = Vec::new();
        while let Some(piece) = input.next_piece() {
            match piece {
                Piece::More(audio) => out.extend_from_slice(&audio),
                Piece::Last(audio) => {
                    out.extend_from_slice(&audio);
                    assert_eq!(input.next_piece(), None, "more after the last");
                    return (out, true);
                }
            }
        }
        (out, false)
    }

    /// The defect: what a turn was sent past its end went with it.
    #[test]
    fn what_a_turn_was_sent_past_its_end_is_the_next_turns() {
        let mut input = holding(6);
        input.begin_turn(AT_A_PAUSE);
        assert_eq!(range(&due(&mut input).0), (0, 6 * SECOND));
        append(&mut input, 6 * SECOND, SECOND);

        input.end_turn(Some(2.5));
        assert_eq!((input.position_ms(), input.turn_seconds()), (2_500, 2.5));
        assert!(input.opens_turn());
        input.begin_turn(AT_A_PAUSE);
        // From where the engine stopped, and on into what it was never sent.
        let start = 2 * SECOND + SECOND / 2;
        assert_eq!(range(&due(&mut input).0), (start, 7 * SECOND));
    }

    /// Whatever the sizes, the paces and the places the engine stops at, the
    /// turns are the session's audio in order, once.
    #[test]
    fn the_turns_are_the_session_without_a_gap_or_a_repeat() {
        // It is the samples that are counted: a rate below what a decoder takes
        // keeps 200 sessions of them quick, and they go in past the decoder.
        const RATE: u32 = 1_000;
        const SECOND: usize = RATE as usize;
        for seed in 1u64..=200 {
            let mut state = seed;
            // xorshift64: the same cases on every run.
            let mut next = |below: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % below as u64) as usize
            };
            let total = 20 * SECOND + next(20 * SECOND);
            let (mut sent, mut heard) = (0, Vec::new());
            let mut input = InputAudio::new(RATE);
            loop {
                // A turn: the engine reads what it is given, a little at a time,
                // as far as `stop` if the audio goes that far.  That is mostly
                // past where it was first said to end, and now and then short of
                // it: a full cache pool leaves a stream less than its share.
                let (start, stop) = (heard.len(), 1 + next(12 * SECOND));
                let first_end = next(3) * next(5 * SECOND);
                input.begin_turn(Some(first_end as f64 / f64::from(RATE)));
                let (mut given, mut closed, mut read) = (Vec::new(), false, 0);
                while read < stop && !(closed && read == given.len()) {
                    if sent < total && next(3) > 0 {
                        let n = (1 + next(3 * SECOND)).min(total - sent);
                        input.waiting.push(ramp(sent, n).into());
                        sent += n;
                        if sent == total {
                            input.commit();
                        }
                    }
                    let (audio, last) = due(&mut input);
                    given.extend(values(&audio));
                    closed |= last;
                    let ahead = given.len() - read.max(first_end).min(given.len());
                    assert!(ahead <= 8 * SECOND, "seed {seed}: {ahead} sent ahead");
                    read = (read + next(2 * SECOND)).min(given.len()).min(stop);
                    if next(2) == 0 {
                        input.read_to(read as f64 / f64::from(RATE));
                    }
                }
                input.end_turn(Some(read as f64 / f64::from(RATE)));
                heard.extend_from_slice(&given[..read]);
                assert_eq!(heard[start] as usize, start, "seed {seed}");
                if sent == total && !input.is_committed() {
                    break;
                }
            }
            assert!(heard.iter().enumerate().all(|(i, &v)| v as usize == i));
            // All of it, but for an end too short to be a turn.
            let unheard = total - heard.len();
            assert!(unheard < SECOND / 10, "seed {seed}: {unheard} unheard");
            assert_eq!(input.position_ms(), total as i64);
        }
    }

    /// What is sent past the end of a turn is sent again in the next, so a long
    /// recording handed over whole would cost every turn the rest of it.
    #[test]
    fn a_recording_is_sent_a_bounded_way_ahead_of_the_engine() {
        let mut input = holding(60);
        input.begin_turn(AT_A_PAUSE);
        assert_eq!(range(&due(&mut input).0), (0, 8 * SECOND));
        assert!(input.overdue_at().is_some());
        input.read_to(0.5);
        assert_eq!(
            range(&due(&mut input).0),
            (8 * SECOND, 8 * SECOND + SECOND / 2)
        );
        // Told of an earlier place than it knows: nothing moves.
        input.read_to(0.25);
        assert_eq!(due(&mut input), (vec![], false));
    }

    /// An engine configured to send no partials never says how far it is.
    #[test]
    fn an_engine_that_reports_nothing_still_gets_all_of_it() {
        let mut input = holding(60);
        input.commit();
        input.begin_turn(AT_A_PAUSE);
        let mut given = Vec::new();
        for reach in [8, 16, 32] {
            let (more, last) = due(&mut input);
            given.extend_from_slice(&more);
            assert_eq!((range(&given), last), ((0, reach * SECOND), false));
            assert!(input.overdue_at().is_some(), "stuck with audio held back");
            input.send_further();
        }
        let (rest, last) = due(&mut input);
        given.extend_from_slice(&rest);
        assert_eq!((range(&given), last), ((0, 60 * SECOND), true));
        assert!(input.overdue_at().is_none(), "nothing left to wait for");
    }

    /// A live client takes as long to fill the window as it is long, so by then
    /// the wait is over.
    #[test]
    fn the_wait_runs_from_the_last_progress_and_not_from_the_window_filling() {
        let mut input = InputAudio::new(RATE);
        input.begin_turn(AT_A_PAUSE);
        let opened = Instant::now();
        for second in 0..9 {
            append(&mut input, second * SECOND, SECOND);
            due(&mut input);
        }
        assert_eq!(input.waiting(), SECOND, "the window is full");
        assert!(input.overdue_at().unwrap() <= opened + PROGRESS_WAIT);
    }

    /// A turn the client ends, on an engine whose cache holds 20 s of it.  It gets
    /// as much as that at once, waiting for no word of how far it is, and what
    /// it was sent past the place it stopped at is the next turn's.
    #[test]
    fn a_turn_the_cache_may_end_is_sent_as_far_as_that_goes_and_kept() {
        let mut input = holding(60);
        input.begin_turn(Some(20.0));
        assert_eq!(range(&due(&mut input).0), (0, 28 * SECOND));
        // Nothing more is due until it is past where it may end.
        for read in [1.0, 12.5, 20.0] {
            input.read_to(read);
            assert_eq!(due(&mut input), (vec![], false), "after {read} s");
        }
        input.read_to(21.0);
        assert_eq!(range(&due(&mut input).0), (28 * SECOND, 29 * SECOND));

        input.end_turn(Some(21.0));
        assert_eq!((input.position_ms(), input.turn_seconds()), (21_000, 21.0));
        input.commit();
        input.begin_turn(Some(20.0));
        assert_eq!(range(&due(&mut input).0), (21 * SECOND, 49 * SECOND));
        input.end_turn(Some(20.0));
        input.begin_turn(Some(20.0));
        assert_eq!(
            (range(&due(&mut input).0), input.overdue_at()),
            ((41 * SECOND, 60 * SECOND), None),
            "the last of it, and the end of the turn with it"
        );
    }

    /// Nothing but a commit ends the turns of an engine whose cache does not fill
    /// up, so nothing of them has to be kept, or sent in measured amounts.
    #[test]
    fn a_turn_only_the_client_ends_is_handed_over_whole_and_not_kept() {
        let mut input = holding(60);
        input.begin_turn(None);
        assert_eq!(range(&due(&mut input).0), (0, 60 * SECOND));
        assert!(input.overdue_at().is_none());
        assert_eq!((input.sent.len, input.sent.pieces.len()), (0, 0));
        input.commit();
        assert_eq!(due(&mut input), (vec![], true));
        input.end_turn(Some(60.0));
        assert!(!input.is_committed());
        assert_eq!((input.position_ms(), input.turn_seconds()), (60_000, 60.0));
    }

    #[test]
    fn a_commit_lasts_until_its_audio_is_done_with() {
        let mut input = holding(5);
        input.begin_turn(AT_A_PAUSE);
        input.commit();
        assert!(due(&mut input).1, "the commit did not close the turn");
        // The engine stopped inside what was committed: the rest is a turn.
        input.end_turn(Some(2.0));
        assert!(input.is_committed() && input.opens_turn());
        input.begin_turn(AT_A_PAUSE);
        let (rest, last) = due(&mut input);
        assert_eq!(
            (range(&rest), last),
            ((2 * SECOND, 5 * SECOND), true),
            "a turn made of committed audio is closed from the start"
        );
        // ... and what is left of that is too little to be one.
        input.end_turn(Some(2.95));
        assert!(!input.is_committed() && !input.opens_turn());
        assert_eq!(input.position_ms(), 5_000);
    }

    /// A live client's last chunk usually reaches past the end of its turn.
    /// Opened on that, a turn would hold an engine stream for a client that may
    /// have nothing more to say.
    #[test]
    fn a_short_leftover_waits_for_the_client_and_is_not_lost() {
        let mut input = holding(3);
        input.begin_turn(AT_A_PAUSE);
        due(&mut input);
        input.end_turn(Some(2.6));
        assert!(!input.opens_turn());
        append(&mut input, 3 * SECOND, SECOND / 50);
        input.begin_turn(AT_A_PAUSE);
        let start = (2.6 * f64::from(RATE)) as usize;
        assert_eq!(range(&due(&mut input).0), (start, 3 * SECOND + SECOND / 50));
    }

    /// The same audio would get the same answer, for as long as the session
    /// lasted.
    #[test]
    fn an_engine_that_read_nothing_is_not_given_the_same_audio_again() {
        let mut input = holding(3);
        input.begin_turn(AT_A_PAUSE);
        due(&mut input);
        append(&mut input, 3 * SECOND, SECOND);
        input.end_turn(Some(0.0));
        input.begin_turn(AT_A_PAUSE);
        assert_eq!(range(&due(&mut input).0), (3 * SECOND, 4 * SECOND));
    }

    #[test]
    fn an_engine_that_does_not_say_has_read_what_it_was_sent() {
        let mut input = holding(3);
        input.begin_turn(AT_A_PAUSE);
        due(&mut input);
        input.end_turn(None);
        assert_eq!((input.waiting(), input.position_ms()), (0, 3_000));
    }

    #[test]
    fn clear_drops_what_is_held_and_keeps_the_time() {
        let mut input = holding(12);
        input.begin_turn(AT_A_PAUSE);
        due(&mut input); // 8 s with the engine, 4 s not
        input.commit();
        input.clear();
        assert!(!input.is_committed() && !input.opens_turn());
        assert_eq!((input.position_ms(), input.turn_seconds()), (12_000, 12.0));
        input.begin_turn(AT_A_PAUSE);
        assert_eq!(due(&mut input), (vec![], false));
    }

    /// The same bytes as decoding it all in one go, resampler included: a
    /// decoder started afresh for each turn lost what the last one held back.
    #[test]
    fn a_resampled_session_runs_on_across_a_turn_the_engine_ended() {
        let tone: Vec<u8> = (0..24_000 * 3)
            .map(|i| ((f64::from(i) * 0.05).sin() * 12_000.0) as i16)
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut whole = PcmStream::new(PcmEncoding::I16Le, 24_000, RATE).unwrap();
        let mut expected = whole.decode_chunk(&tone).unwrap().to_vec();
        expected.extend_from_slice(&whole.flush().unwrap());

        let mut input = InputAudio::new(RATE);
        let (first, second) = tone.split_at(tone.len() / 2);
        input.append(first, PcmEncoding::I16Le, 24_000).unwrap();
        input.begin_turn(AT_A_PAUSE);
        let mut heard = due(&mut input).0;
        input.end_turn(None);
        input.append(second, PcmEncoding::I16Le, 24_000).unwrap();
        input.commit();
        input.begin_turn(AT_A_PAUSE);
        heard.extend_from_slice(&due(&mut input).0);
        assert!(heard == expected, "{} of {}", heard.len(), expected.len());
    }

    /// Between turns a client may change its format.  What it sent before that
    /// is still heard, to the last sample of the old decoder.
    #[test]
    fn a_change_of_format_ends_the_decoder_and_not_the_audio() {
        let quiet = vec![0u8; 2 * 24_000];
        let mut input = InputAudio::new(RATE);
        input.append(&quiet, PcmEncoding::I16Le, 24_000).unwrap();
        let held_back = SECOND - input.waiting();
        assert!(held_back > 0, "nothing for the change of format to lose");
        input.append(&ramp(0, 4), PcmEncoding::F32Le, RATE).unwrap();
        assert_eq!(input.waiting(), SECOND + 4);
        input.begin_turn(AT_A_PAUSE);
        let audio = due(&mut input).0;
        assert_eq!(audio[audio.len() - 16..], ramp(0, 4));
    }

    #[test]
    fn an_offline_turn_is_one_buffer() {
        let mut input = holding(2);
        append(&mut input, 2 * SECOND, SECOND);
        input.begin_turn(None);
        input.commit();
        assert_eq!(range(&input.take()), (0, 3 * SECOND));
        assert!(!input.is_committed());
        assert_eq!((input.waiting(), input.turn_seconds()), (0, 3.0));
    }
}
