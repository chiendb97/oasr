// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Headerless PCM in every encoding and at any declared rate, resampled to the
//! model's: what `/v1/speech:recognize` and the realtime session feed.
#![no_main]

use libfuzzer_sys::fuzz_target;
use oasr_asr::{decode_audio, DecodeOptions, PcmEncoding, SourceEncoding};

fuzz_target!(|data: &[u8]| {
    let Some((head, body)) = data.split_first_chunk::<3>() else {
        return;
    };
    let encoding = match head[0] % 4 {
        0 => PcmEncoding::I16Le,
        1 => PcmEncoding::F32Le,
        2 => PcmEncoding::MuLaw,
        _ => PcmEncoding::ALaw,
    };
    // Any rate a client could declare, including ones the server refuses.
    let rate = u32::from(u16::from_le_bytes([head[1], head[2]])) * 8;
    let options = DecodeOptions {
        encoding: SourceEncoding::Pcm(encoding),
        source_sample_rate: Some(rate),
        target_sample_rate: Some(16_000),
        max_samples: Some(30 * 16_000),
        ..Default::default()
    };
    let _ = decode_audio(body, &options);
});
