// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Any bytes, as an upload: demux, decode (symphonia's codecs, libopus) and
//! resample.  An error is a fine answer; a panic, a fault, a sample that is not
//! a number, or more audio than the cap is a finding.
#![no_main]

use libfuzzer_sys::fuzz_target;
use oasr_asr::{decode_audio, DecodeOptions, SourceEncoding};

/// 30 s at 16 kHz: a header claiming an hour must be held to this.
const CAP: usize = 30 * 16_000;

fuzz_target!(|body: &[u8]| {
    let options = DecodeOptions {
        encoding: SourceEncoding::Container,
        target_sample_rate: Some(16_000),
        max_samples: Some(CAP),
        ..Default::default()
    };
    if let Ok(audio) = decode_audio(body, &options) {
        assert!(audio.samples.len() <= CAP * 4);
        assert!(audio
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&c| f32::from_le_bytes(c).is_finite()));
    }
});
