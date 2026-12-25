# Fuzzing the audio decoders

Every upload is untrusted bytes handed to a demuxer and a codec, and one of
the codecs (libopus) is C. These targets drive the same entry points the server
does, with [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) (libFuzzer).

```bash
rustup toolchain install nightly
cargo install cargo-fuzz

cd rust
# Seeded with the test fixtures, so the fuzzer starts from files that decode.
cargo +nightly fuzz run decode_container crates/oasr-asr/tests/fixtures -- -max_len=65536
cargo +nightly fuzz run decode_pcm -- -max_len=16384
cargo +nightly fuzz run sniff -- -max_len=256
```

| Target | Drives | A finding is |
|---|---|---|
| `decode_container` | `decode_audio` on a container: symphonia's demuxers and decoders, libopus, the resampler | a panic, a fault, a non-finite sample, or more audio than the cap |
| `decode_pcm` | `decode_audio` on headerless PCM in each encoding, at any declared rate | a panic or a fault |
| `sniff` | container identification from magic bytes, hints and `encoding=` names | a panic |

A crash is written to `fuzz/artifacts/<target>/`. Reproduce it with
`cargo +nightly fuzz run <target> <file>`, then add the file to the fixtures
with a test in `crates/oasr-asr/tests/` that pins the fix.

`crates/oasr-asr/tests/robustness.rs` is the part of this that runs in
`cargo test`: each fixture, damaged a few hundred deterministic ways. It needs
no nightly toolchain and finds the shallow failures; the targets here find the
ones behind a checksum or a length field.

This crate is its own workspace, so libFuzzer stays out of `rust/Cargo.lock`
and out of the license report.
