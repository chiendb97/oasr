// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! What a log line may say about a transcript.
//!
//! A transcript is what someone said.  Every front-end used to write it to the
//! log, at the default level, for each request it answered: whoever could read
//! the logs -- an aggregator, a support bundle, a terminal left open -- could
//! read the audio.  By default a log line now carries the transcript's length
//! and nothing of its content; `--log-transcripts` puts the text back, for
//! debugging a deployment whose logs are as private as its audio.
//!
//! One switch for the process, set once at start-up, because the HTTP and the
//! gRPC front-end log through the same policy and neither owns it.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

static LOG_TRANSCRIPTS: AtomicBool = AtomicBool::new(false);

/// Let log lines carry transcript text (`--log-transcripts`).
pub fn set_log_transcripts(on: bool) {
    LOG_TRANSCRIPTS.store(on, Ordering::Relaxed);
}

/// Whether log lines carry transcript text.
pub fn log_transcripts() -> bool {
    LOG_TRANSCRIPTS.load(Ordering::Relaxed)
}

/// A transcript as a log field: its text when that is allowed, otherwise a
/// placeholder.  Pair it with [`chars`], which is always safe to log.
pub struct Transcript<'a>(pub &'a str);

impl fmt::Display for Transcript<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if log_transcripts() {
            f.write_str(self.0)
        } else {
            f.write_str("[not logged]")
        }
    }
}

/// A transcript's length in characters: what a log line says about it by
/// default.  Enough to tell an empty answer from a full one.
pub fn chars(text: &str) -> usize {
    text.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test, because the switch is the process's.
    #[test]
    fn the_text_is_shown_only_when_asked_for() {
        let said = "my account number is four four one";
        assert_eq!(Transcript(said).to_string(), "[not logged]");
        assert_eq!(chars(said), 34);
        assert_eq!(chars("xin chào"), 8, "characters, not bytes");

        set_log_transcripts(true);
        assert_eq!(Transcript(said).to_string(), said);
        set_log_transcripts(false);
        assert_eq!(Transcript(said).to_string(), "[not logged]");
    }
}
