// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! A transcript cut into timed pieces: subtitle cues and `verbose_json` segments.
//!
//! The engine returns one transcript per request and, for the decode families
//! that can align, a time for every word.  A subtitle and a segment are the
//! same thing built from those: consecutive words, grouped where a reader would
//! pause.  `srt` and `vtt` used to return a single cue spanning the whole file,
//! which no player can show, and `timestamp_granularities[]=segment` a single
//! segment.
//!
//! A cue's text is a **slice of the transcript**, never the words joined back
//! together.  The words are cut out of the transcript in order
//! (`docs/decoding.md` § Word timings), so slicing between their positions
//! keeps the transcript's own spacing and punctuation -- and is right for
//! scripts that put no space between words, where a join would be wrong.

use oasr_wire::{SpeechSegment, WordTiming};

/// Where one cue ends and the next begins.
#[derive(Debug, Clone, Copy)]
pub struct CueLimits {
    /// Longest a cue stays on screen, in seconds.
    pub max_duration: f32,
    /// Most characters in a cue (two lines of [`Self::line_chars`]).
    pub max_chars: usize,
    /// A silence between two words at least this long, in seconds, ends a cue.
    pub pause: f32,
    /// Longest line of a rendered subtitle.
    pub line_chars: usize,
}

impl Default for CueLimits {
    /// Seven seconds and two lines of 42 characters: the common subtitling
    /// limits, and what the players people use are laid out for.
    fn default() -> Self {
        Self {
            max_duration: 7.0,
            max_chars: 84,
            pause: 0.6,
            line_chars: 42,
        }
    }
}

/// A stretch of the transcript with the time it was spoken in.
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// Fewest words in a cue before the end of a sentence may close it: a
/// one-word cue for "Mr." helps nobody.
const MIN_SENTENCE_WORDS: usize = 3;

/// Byte offset at which each word starts in `text`, or `None` when the words
/// are not found in it in order -- not the engine's contract, but nothing here
/// may slice a transcript on a guess.
fn word_offsets(text: &str, words: &[WordTiming]) -> Option<Vec<usize>> {
    let mut at = 0usize;
    let mut offsets = Vec::with_capacity(words.len());
    for w in words {
        let found = text[at..].find(w.word.as_str())? + at;
        offsets.push(found);
        at = found + w.word.len();
    }
    Some(offsets)
}

/// The transcript between two byte offsets, without the space around it.
fn slice(text: &str, from: usize, to: usize) -> String {
    text[from..to].trim().to_string()
}

fn ends_sentence(piece: &str) -> bool {
    piece
        .trim_end()
        .chars()
        .next_back()
        .is_some_and(|c| matches!(c, '.' | '?' | '!' | '。' | '？' | '！' | '…'))
}

/// Cut a transcript into cues at its pauses, sentence ends and the limits.
///
/// Empty when there are no words to time it by; the caller then has only the
/// whole transcript and the whole duration to offer.
pub fn cues(text: &str, words: &[WordTiming], limits: &CueLimits) -> Vec<Cue> {
    if words.is_empty() {
        return Vec::new();
    }
    let offsets = word_offsets(text, words);
    // The text of words `[first, last]`: up to where the next cue's first word
    // starts, so the punctuation between two words stays with the earlier one.
    let text_of = |first: usize, last: usize| -> String {
        match &offsets {
            Some(at) => {
                let from = if first == 0 { 0 } else { at[first] };
                let to = at.get(last + 1).copied().unwrap_or(text.len());
                slice(text, from, to)
            }
            None => words[first..=last]
                .iter()
                .map(|w| w.word.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        }
    };

    let mut out = Vec::new();
    let mut first = 0usize;
    for i in 1..=words.len() {
        let close = match words.get(i) {
            None => true,
            Some(next) => {
                let previous = &words[i - 1];
                let so_far = text_of(first, i - 1);
                let with_next = text_of(first, i);
                next.start - previous.end >= limits.pause
                    || next.end - words[first].start > limits.max_duration
                    || with_next.chars().count() > limits.max_chars
                    || (i - first >= MIN_SENTENCE_WORDS && ends_sentence(&so_far))
            }
        };
        if close {
            out.push(Cue {
                start: words[first].start,
                end: words[i - 1].end.max(words[first].start),
                text: text_of(first, i - 1),
            });
            first = i;
        }
    }
    // An aligner may give two adjacent words one shared frame, and a cue that
    // is still on screen when the next begins is drawn over it.  Each cue
    // starts where its first word does, so it is the earlier one that yields.
    for i in 1..out.len() {
        let next_start = out[i].start;
        let cue = &mut out[i - 1];
        if cue.end > next_start {
            cue.end = next_start.max(cue.start);
        }
    }
    out
}

/// The transcript said in each of `spans`, by the words whose middle falls in
/// it.  A word in no span goes to the nearest one, so nothing said is lost
/// between two spans the detector drew a little apart.
///
/// `None` when there are no words, or they cannot be placed in the transcript:
/// the spans then keep their times and have no text of their own.
pub fn span_texts(
    text: &str,
    words: &[WordTiming],
    spans: &[SpeechSegment],
) -> Option<Vec<String>> {
    if words.is_empty() || spans.is_empty() {
        return None;
    }
    let offsets = word_offsets(text, words)?;
    let span_of = |w: &WordTiming| -> usize {
        let mid = (w.start + w.end) / 2.0;
        let distance = |s: &SpeechSegment| {
            if mid < s.start {
                s.start - mid
            } else if mid > s.end {
                mid - s.end
            } else {
                0.0
            }
        };
        (0..spans.len())
            .min_by(|&a, &b| distance(&spans[a]).total_cmp(&distance(&spans[b])))
            .unwrap_or(0)
    };
    // Words are in time order and so are spans, so each span's words are one
    // run; a word assigned to an earlier span than its predecessor stays with
    // the predecessor's, which keeps the runs contiguous.
    let mut owner = Vec::with_capacity(words.len());
    let mut latest = 0usize;
    for w in words {
        latest = latest.max(span_of(w));
        owner.push(latest);
    }
    let mut texts = vec![String::new(); spans.len()];
    let mut first = 0usize;
    for i in 1..=words.len() {
        if i == words.len() || owner[i] != owner[first] {
            let from = if first == 0 { 0 } else { offsets[first] };
            let to = offsets.get(i).copied().unwrap_or(text.len());
            texts[owner[first]] = slice(text, from, to);
            first = i;
        }
    }
    Some(texts)
}

/// A cue's text on at most two lines, broken at the space nearest its middle.
/// Left whole when it fits one line or has no space to break at.
pub fn wrapped(text: &str, line_chars: usize) -> String {
    let count = text.chars().count();
    if count <= line_chars {
        return text.to_string();
    }
    let middle = count / 2;
    let best = text
        .char_indices()
        .enumerate()
        .filter(|(_, (_, c))| c.is_whitespace())
        .min_by_key(|(n, _)| n.abs_diff(middle))
        .map(|(_, (byte, _))| byte);
    match best {
        Some(byte) => format!("{}\n{}", text[..byte].trim_end(), text[byte..].trim_start()),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(word: &str, start: f32, end: f32) -> WordTiming {
        WordTiming {
            word: word.to_string(),
            start,
            end,
            confidence: 1.0,
        }
    }

    #[test]
    fn a_cue_ends_before_the_next_begins() {
        // The aligner's last frame of one word is the first of the next: the
        // words overlap by 20 ms, and so did the cues cut between them.
        let text = "One two three. Four five six.";
        let words = vec![
            word("One", 0.0, 0.5),
            word("two", 0.5, 1.0),
            word("three.", 1.0, 1.52),
            word("Four", 1.5, 2.0),
            word("five", 2.0, 2.5),
            word("six.", 2.5, 3.0),
        ];
        let cues = cues(text, &words, &CueLimits::default());
        assert_eq!(cues.len(), 2);
        assert_eq!((cues[0].start, cues[0].end), (0.0, 1.5));
        assert_eq!((cues[1].start, cues[1].end), (1.5, 3.0));
    }

    /// Words every 0.5 s, 0.4 s long: no pause reaches the limit.
    fn evenly(text: &str) -> Vec<WordTiming> {
        text.split_whitespace()
            .enumerate()
            .map(|(i, w)| word(w, i as f32 * 0.5, i as f32 * 0.5 + 0.4))
            .collect()
    }

    #[test]
    fn a_pause_ends_a_cue() {
        let text = "hello there general kenobi";
        let words = vec![
            word("hello", 0.0, 0.4),
            word("there", 0.5, 0.9),
            word("general", 2.0, 2.5), // 1.1 s after "there"
            word("kenobi", 2.6, 3.1),
        ];
        let got = cues(text, &words, &CueLimits::default());
        assert_eq!(
            got,
            vec![
                Cue {
                    start: 0.0,
                    end: 0.9,
                    text: "hello there".into()
                },
                Cue {
                    start: 2.0,
                    end: 3.1,
                    text: "general kenobi".into()
                },
            ]
        );
    }

    /// The single cue for a whole file was the bug: nothing may run past the
    /// limit, however evenly it was spoken.
    #[test]
    fn no_cue_outlasts_the_limit_and_every_word_is_in_exactly_one() {
        let text = (0..120)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let words = evenly(&text);
        let limits = CueLimits::default();
        let got = cues(&text, &words, &limits);
        assert!(got.len() > 5, "{} cue(s) for a minute of speech", got.len());
        for cue in &got {
            assert!(cue.end - cue.start <= limits.max_duration, "{cue:?}");
            assert!(cue.text.chars().count() <= limits.max_chars, "{cue:?}");
        }
        let rejoined = got
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(rejoined, text, "a word was dropped or repeated");
        // Each cue starts at its first word and ends at its last.
        assert_eq!(got[0].start, words[0].start);
        assert_eq!(got.last().unwrap().end, words.last().unwrap().end);
        for pair in got.windows(2) {
            assert!(pair[0].end <= pair[1].start, "cues overlap: {pair:?}");
        }
    }

    #[test]
    fn a_sentence_end_closes_a_cue_but_not_a_one_word_one() {
        let text = "Mr. Smith went home. He slept at once.";
        let got = cues(text, &evenly(text), &CueLimits::default());
        let texts: Vec<&str> = got.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["Mr. Smith went home.", "He slept at once."]);
    }

    /// The text is the transcript's, with its own punctuation and spacing --
    /// including scripts that put no space between words.
    #[test]
    fn a_cues_text_is_a_slice_of_the_transcript() {
        let text = "你好，世界。再见";
        let words = vec![
            word("你好", 0.0, 0.5),
            word("世界", 0.6, 1.1),
            word("再见", 3.0, 3.5),
        ];
        let got = cues(text, &words, &CueLimits::default());
        let texts: Vec<&str> = got.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["你好，世界。", "再见"]);
        assert_eq!(texts.concat(), text);
    }

    /// Not the engine's contract; when it happens the words are all there is.
    #[test]
    fn words_that_are_not_in_the_transcript_are_joined_rather_than_guessed_at() {
        let words = vec![word("alpha", 0.0, 0.4), word("beta", 0.5, 0.9)];
        let got = cues("something else entirely", &words, &CueLimits::default());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].text, "alpha beta");
    }

    #[test]
    fn no_words_no_cues() {
        assert!(cues("hello", &[], &CueLimits::default()).is_empty());
    }

    #[test]
    fn a_long_cue_is_shown_on_two_balanced_lines() {
        let text = "the quick brown fox jumps over the lazy dog and keeps on running";
        let shown = wrapped(text, 42);
        let lines: Vec<&str> = shown.lines().collect();
        assert_eq!(lines.len(), 2, "{shown:?}");
        assert!(lines.iter().all(|l| l.chars().count() <= 42), "{shown:?}");
        assert_eq!(lines.join(" "), text);
        assert_eq!(wrapped("short enough", 42), "short enough");
        assert_eq!(
            wrapped(&"字".repeat(60), 42),
            "字".repeat(60),
            "no space to break at"
        );
    }

    fn span(start: f32, end: f32) -> SpeechSegment {
        SpeechSegment {
            start,
            end,
            speech_prob: 0.9,
        }
    }

    /// `chunking_strategy` returned the detector's spans with empty text.
    #[test]
    fn each_span_gets_the_words_spoken_in_it() {
        let text = "hello there, general kenobi. you are bold";
        let words = vec![
            word("hello", 0.1, 0.4),
            word("there,", 0.5, 0.9),
            word("general", 2.0, 2.5),
            word("kenobi.", 2.6, 3.1),
            word("you", 5.0, 5.2),
            word("are", 5.3, 5.5),
            word("bold", 5.6, 6.0),
        ];
        let spans = [span(0.0, 1.0), span(1.9, 3.2), span(4.9, 6.1)];
        let got = span_texts(text, &words, &spans).unwrap();
        assert_eq!(got, ["hello there,", "general kenobi.", "you are bold"]);
    }

    #[test]
    fn a_word_between_two_spans_goes_to_the_nearer_and_none_is_lost() {
        let text = "one two three";
        let words = vec![
            word("one", 0.1, 0.4),
            word("two", 1.2, 1.4), // between the spans, nearer the second
            word("three", 2.1, 2.5),
        ];
        let spans = [span(0.0, 0.5), span(1.6, 2.6)];
        let got = span_texts(text, &words, &spans).unwrap();
        assert_eq!(got, ["one", "two three"]);
        assert_eq!(span_texts(text, &[], &spans), None);
    }
}
