// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Container identification from magic bytes and from a client's hint: pure
//! parsing of untrusted input, and the first thing every upload reaches.
#![no_main]

use libfuzzer_sys::fuzz_target;
use oasr_asr::{container_from_hint, parse_encoding, sniff};

fuzz_target!(|data: &[u8]| {
    let _ = sniff(data);
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = container_from_hint(text);
        let _ = parse_encoding(text);
    }
});
