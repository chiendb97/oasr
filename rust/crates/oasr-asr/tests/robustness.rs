// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Damaged audio must be refused or decoded, never crash the server.
//!
//! Every upload is untrusted bytes handed to a demuxer and a codec, and one of
//! those codecs is a C library (libopus).  A panic there fails one request; a
//! fault in C ends the process and every request in it.  `rust/fuzz/` holds
//! coverage-guided targets for the same entry points, which need a nightly
//! toolchain to run; this file is the part of that which runs in `cargo test`:
//! each fixture, damaged a few hundred deterministic ways.
//!
//! What a mutation may do: return an error, or return audio.  What it may not:
//! panic, fault, return more samples than the cap, or return a sample that is
//! not a finite number.

#![cfg(feature = "codecs")]

use oasr_asr::{decode_audio, DecodeOptions, SourceEncoding};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

/// Longest decode a mutation is allowed to produce: 30 s at 16 kHz.  The
/// fixtures are one to four seconds; a header rewritten to claim an hour must
/// be held to this, not believed.
const CAP: usize = 30 * 16_000;

/// xorshift64*: deterministic, so a failure names a mutation that reproduces.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// One damaged copy of `original`, by the kind of damage real uploads have:
/// cut short, bytes changed, a run zeroed, a piece repeated, a piece removed.
fn mutate(original: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut body = original.to_vec();
    match rng.below(6) {
        0 => body.truncate(rng.below(original.len())),
        1 => {
            for _ in 0..1 + rng.below(8) {
                let at = rng.below(body.len());
                body[at] ^= 1 << rng.below(8);
            }
        }
        2 => {
            for _ in 0..1 + rng.below(16) {
                let at = rng.below(body.len());
                body[at] = rng.next() as u8;
            }
        }
        3 => {
            let from = rng.below(body.len());
            let len = rng.below(body.len() - from).min(512);
            body[from..from + len].fill(if rng.below(2) == 0 { 0x00 } else { 0xFF });
        }
        4 => {
            let from = rng.below(body.len());
            let len = rng.below(body.len() - from).min(2048);
            let piece = body[from..from + len].to_vec();
            let at = rng.below(body.len());
            body.splice(at..at, piece);
        }
        _ => {
            let from = rng.below(body.len());
            let len = rng.below(body.len() - from).min(2048);
            body.drain(from..from + len);
        }
    }
    body
}

fn decode(body: &[u8]) -> Result<Vec<f32>, String> {
    decode_audio(
        body,
        &DecodeOptions {
            encoding: SourceEncoding::Container,
            target_sample_rate: Some(16_000),
            max_samples: Some(CAP),
            ..Default::default()
        },
    )
    .map(|audio| {
        audio
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    })
    .map_err(|e| e.to_string())
}

fn survives(name: &str, rounds: usize) {
    let original =
        std::fs::read(format!("{FIXTURES}/{name}")).unwrap_or_else(|e| panic!("read {name}: {e}"));
    assert!(
        decode(&original).is_ok(),
        "{name} does not decode undamaged"
    );
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ name.len() as u64 ^ (original.len() as u64) << 20);
    let (mut refused, mut decoded) = (0usize, 0usize);
    for round in 0..rounds {
        let body = mutate(&original, &mut rng);
        match decode(&body) {
            Err(_) => refused += 1,
            Ok(samples) => {
                decoded += 1;
                assert!(
                    samples.len() <= CAP,
                    "{name} round {round}: {} samples, over the cap",
                    samples.len()
                );
                assert!(
                    samples.iter().all(|s| s.is_finite()),
                    "{name} round {round}: a sample that is not a number"
                );
            }
        }
    }
    // Both outcomes are reached: otherwise the mutations are too gentle to
    // test refusal, or too harsh to reach the codec.
    assert!(
        refused > 0 && decoded > 0,
        "{name}: {refused} refused, {decoded} decoded"
    );
}

/// The containers symphonia decodes on its own.
#[test]
fn damaged_files_are_refused_or_decoded() {
    for name in [
        "tone.wav",
        "tone.flac",
        "tone.mp3",
        "tone.m4a",
        "tone.ogg",
        "tone_48k.flac",
    ] {
        survives(name, 150);
    }
}

/// The ones that reach libopus: C, where a mistake is a fault and not a panic.
#[cfg(feature = "opus")]
#[test]
fn damaged_opus_is_refused_or_decoded() {
    for name in [
        "tone.webm",
        "tone.opus",
        "tone_48k_stereo.webm",
        "speech.webm",
    ] {
        survives(name, 300);
    }
}

/// Bytes that are not audio at all, of every length up to a few kilobytes.
#[test]
fn noise_is_refused() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for len in (0..4096).step_by(37) {
        let body: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        if let Ok(samples) = decode(&body) {
            // Random bytes can sync as an MPEG frame; then the output is held
            // to the same contract as any decode.
            assert!(samples.len() <= CAP && samples.iter().all(|s| s.is_finite()));
        }
    }
}
