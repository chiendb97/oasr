// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Audio decoding to raw f32 mono PCM (little-endian bytes).

use bytes::Bytes;
use hound::{SampleFormat, WavReader};
use thiserror::Error;

use crate::resample::{expected_out, resample_mono, Resampler, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("wav decode: {0}")]
    Wav(#[from] hound::Error),
    #[error("unsupported sample format")]
    Unsupported,
    #[error("buffer not a multiple of sample width (got {0} bytes, expected multiple of {1})")]
    Misaligned(usize, usize),
    #[error("missing sample rate for raw PCM input")]
    MissingSampleRate,
    #[error(
        "sample rate {0} Hz is outside the supported range \
         [{MIN_SAMPLE_RATE}, {MAX_SAMPLE_RATE}]"
    )]
    UnsupportedSampleRate(u32),
    #[error("resample: {0}")]
    Resample(String),
    /// The body carries no header this build recognises, and the caller did not
    /// declare a raw-PCM encoding to fall back on.
    #[error(
        "unrecognised audio container; supported: WAV, FLAC, MP3, AAC/M4A, \
         OGG (Vorbis), AIFF, CAF, WebM/MKV, or raw PCM with an explicit encoding"
    )]
    UnknownContainer,
    /// The container demuxed but its bitstream could not be decoded.
    #[error("container decode: {0}")]
    Container(String),
    /// The container demuxed and named a codec this build cannot decode:
    /// Opus in a build without the `opus` feature, or one nothing here
    /// decodes.  Declared rather than silently mis-decoded.
    #[error("unsupported codec: {0}")]
    UnsupportedCodec(String),
    /// The decoded waveform exceeded the configured ceiling.  Reported in
    /// samples at the rate the decode returns (the model's, for a serving
    /// caller), because that is what the caller can convert to seconds; a byte
    /// cap on a compressed body says nothing about the decode's cost.
    #[error("decoded audio is too long ({0} samples > the {1}-sample limit)")]
    TooLong(usize, usize),
    /// A compressed container reached a build with the `codecs` feature off.
    #[error("{0} decoding requires the `codecs` feature, which this build has disabled")]
    CodecsDisabled(String),
    /// The [`DecodePool`](crate::DecodePool) task running the decode did not
    /// return -- a decoder that panicked on this input, in practice.
    #[error("the audio decoder failed on this input: {0}")]
    DecodeTask(String),
    /// The server is already holding as much audio as it is allowed to
    /// ([`AudioBudget`](crate::AudioBudget)).  Not this request's fault and not
    /// permanent: the caller should retry.
    #[error(
        "the server is holding too much audio to take {0} more bytes now \
         (limit {1} bytes); retry shortly"
    )]
    Busy(u64, u64),
}

/// Decoded audio ready to hand to the engine.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Raw little-endian f32 mono PCM samples.
    pub samples: Bytes,
}

/// Mono f32 samples on their way through a decode: what every decoder fills,
/// what the resampler reads and writes, and what becomes
/// [`DecodedAudio::samples`] once, at the end, without a copy.
///
/// The waveform used to travel as f32-LE `Bytes` between the stages, so each
/// one widened it back to `Vec<f32>` and narrowed its result again -- about six
/// copies of the waveform per request, three of them alive at the peak.
#[derive(Debug)]
pub(crate) struct Waveform {
    pub(crate) sample_rate: u32,
    pub(crate) samples: Vec<f32>,
}

impl Waveform {
    /// Convert to `target` Hz, returning `self` untouched when already there.
    ///
    /// Both the source and target rates are validated, so a client that
    /// declares a nonsense `sampleRateHertz` is rejected here rather than
    /// producing a nonsense conversion.
    fn resampled_to(self, target: u32) -> Result<Self, AudioError> {
        if self.sample_rate == target {
            crate::resample::validate_sample_rate(target)?;
            return Ok(self);
        }
        let samples = resample_mono(&self.samples, self.sample_rate, target)?;
        Ok(Self {
            sample_rate: target,
            samples,
        })
    }

    pub(crate) fn into_decoded(self) -> DecodedAudio {
        DecodedAudio {
            sample_rate: self.sample_rate,
            samples: samples_into_bytes(self.samples),
        }
    }
}

/// Reinterpret f32-LE bytes as samples.  A trailing partial sample (which the
/// decoders never produce) is ignored.
fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Hand `samples` over as f32-LE bytes, keeping the allocation: the `Bytes`
/// owns the `Vec` and reads its memory in place.
fn samples_into_bytes(mut samples: Vec<f32>) -> Bytes {
    if cfg!(target_endian = "big") {
        // The wire is little-endian; swap in place so the bytes read as LE.
        for s in &mut samples {
            *s = f32::from_bits(s.to_bits().swap_bytes());
        }
    }
    Bytes::from_owner(LeSamples(samples))
}

/// A `Vec<f32>` whose memory is already f32-LE, viewed as bytes.
struct LeSamples(Vec<f32>);

impl AsRef<[u8]> for LeSamples {
    fn as_ref(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
}

/// Chunk-by-chunk PCM decode + resample for the streaming RPCs.
///
/// Holds the resampler's filter state across chunks, which is the whole reason
/// this type exists: calling [`decode_audio`] per chunk would restart the
/// filter every time and stamp a discontinuity into the waveform at each chunk
/// boundary.  When the client's rate already matches the model's, no resampler
/// is built and `decode_chunk` is the same byte conversion as
/// [`decode_raw_pcm`].
pub struct PcmStream {
    encoding: PcmEncoding,
    source_rate: u32,
    target_rate: u32,
    resampler: Option<Resampler>,
}

impl PcmStream {
    /// Open a stream decoding `encoding` at `source_rate` and emitting
    /// `target_rate`.  Fails on an implausible rate at *open* time, so a bad
    /// `streaming_config` is rejected before the client sends any audio.
    pub fn new(
        encoding: PcmEncoding,
        source_rate: u32,
        target_rate: u32,
    ) -> Result<Self, AudioError> {
        crate::resample::validate_sample_rate(source_rate)?;
        crate::resample::validate_sample_rate(target_rate)?;
        let resampler = if source_rate == target_rate {
            None
        } else {
            Some(Resampler::new(source_rate, target_rate)?)
        };
        Ok(Self {
            encoding,
            source_rate,
            target_rate,
            resampler,
        })
    }

    /// Source encoding as declared by the client.
    pub fn encoding(&self) -> PcmEncoding {
        self.encoding
    }

    /// Source sample rate as declared by the client.
    pub fn source_rate(&self) -> u32 {
        self.source_rate
    }

    /// Sample rate of the bytes this stream emits (the model's rate).
    pub fn target_rate(&self) -> u32 {
        self.target_rate
    }

    /// Whether this stream is converting rather than passing through.
    pub fn is_resampling(&self) -> bool {
        self.resampler.is_some()
    }

    /// Decode one inbound chunk to f32-LE bytes at the target rate.
    ///
    /// When resampling, the returned chunk is not the same duration as the
    /// input: the resampler holds up to one internal block back, released by
    /// the next call or by [`flush`](Self::flush).
    pub fn decode_chunk(&mut self, body: &[u8]) -> Result<Bytes, AudioError> {
        let Some(r) = self.resampler.as_mut() else {
            return Ok(decode_raw_pcm(body, self.encoding, self.source_rate)?.samples);
        };
        let src = pcm_to_f32(body, self.encoding)?;
        let mut out = Vec::with_capacity(src.len() + 64);
        r.push(&src, &mut out)?;
        Ok(samples_into_bytes(out))
    }

    /// Emit the frames still inside the resampler.  Empty for a passthrough
    /// stream.  Call once, after the client half-closes.
    pub fn flush(&mut self) -> Result<Bytes, AudioError> {
        let Some(r) = self.resampler.as_mut() else {
            return Ok(Bytes::new());
        };
        let mut out = Vec::new();
        r.flush(&mut out)?;
        Ok(samples_into_bytes(out))
    }
}

/// Widen raw PCM bytes to f32 samples in `[-1, 1)`.
fn pcm_to_f32(body: &[u8], encoding: PcmEncoding) -> Result<Vec<f32>, AudioError> {
    let width = encoding.sample_width();
    if !body.len().is_multiple_of(width) {
        return Err(AudioError::Misaligned(body.len(), width));
    }
    Ok(match encoding {
        PcmEncoding::F32Le => bytes_to_f32(body),
        PcmEncoding::I16Le => body
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
            .collect(),
        PcmEncoding::MuLaw => body
            .iter()
            .map(|&b| f32::from(mulaw_to_i16(b)) / 32768.0)
            .collect(),
        PcmEncoding::ALaw => body
            .iter()
            .map(|&b| f32::from(alaw_to_i16(b)) / 32768.0)
            .collect(),
    })
}

/// Raw PCM input encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PcmEncoding {
    /// Little-endian f32.
    #[default]
    F32Le,
    /// Little-endian i16; converted to f32 by dividing by 32768.
    I16Le,
    /// ITU-T G.711 µ-law, one byte per sample.  What telephony actually sends,
    /// and the reason `MULAW` sat in the proto as `UNIMPLEMENTED`.
    MuLaw,
    /// ITU-T G.711 A-law, one byte per sample (the European telephony pair of
    /// µ-law).
    ALaw,
}

impl PcmEncoding {
    /// Bytes per sample in this encoding.
    pub fn sample_width(self) -> usize {
        match self {
            PcmEncoding::F32Le => 4,
            PcmEncoding::I16Le => 2,
            PcmEncoding::MuLaw | PcmEncoding::ALaw => 1,
        }
    }
}

/// G.711 µ-law byte → 14-bit linear sample (ITU-T G.711, the reference
/// `ulaw2linear`).  Exact, table-free, and branch-light enough that a table
/// would only cost a cache line.
fn mulaw_to_i16(byte: u8) -> i16 {
    const BIAS: i32 = 0x84;
    let u = !byte;
    let mut t = (i32::from(u & 0x0F) << 3) + BIAS;
    t <<= (u & 0x70) >> 4;
    if u & 0x80 != 0 {
        (BIAS - t) as i16
    } else {
        (t - BIAS) as i16
    }
}

/// G.711 A-law byte → 13-bit linear sample (ITU-T G.711 `alaw2linear`).
fn alaw_to_i16(byte: u8) -> i16 {
    let a = byte ^ 0x55;
    let mut t = i32::from(a & 0x0F) << 4;
    let seg = (a & 0x70) >> 4;
    match seg {
        0 => t += 8,
        1 => t += 0x108,
        _ => {
            t += 0x108;
            t <<= seg - 1;
        }
    }
    if a & 0x80 != 0 {
        t as i16
    } else {
        -t as i16
    }
}

/// How the caller says the body is encoded.
///
/// Declared PCM permits only unambiguous container overrides. Container input
/// uses full sniffing and never falls back to a guessed raw format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SourceEncoding {
    /// The body carries its own container header.
    #[default]
    Container,
    /// Headerless PCM in this sample format.
    Pcm(PcmEncoding),
}

/// Inputs to [`decode_audio`], grouped rather than passed as six positionals.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeOptions<'a> {
    /// `Content-Type` or bare format name from the transport, if any.  Used as
    /// the first signal; the body's magic bytes are the fallback (and the
    /// tiebreaker, since clients mislabel uploads routinely).
    pub hint: Option<&'a str>,
    /// What the caller says the body is.
    pub encoding: SourceEncoding,
    /// Rate of the body's samples when `encoding` is [`SourceEncoding::Pcm`].
    /// Ignored for a container, which carries its own.
    pub source_sample_rate: Option<u32>,
    /// Rate to convert to — where a *serving* caller passes the model's own:
    /// the engine derives every frame count from `FeatureConfig.sample_rate`
    /// and ignores the request's, so audio arriving at another rate must be
    /// converted before it crosses PyO3.  `None` decodes without conversion.
    pub target_sample_rate: Option<u32>,
    /// Ceiling on the decoded waveform, in samples at the rate the decode
    /// **returns**: `target_sample_rate` when set, the source's own otherwise.
    /// `None` disables.  A byte cap on the request body cannot stand in for
    /// this once compressed containers are accepted: 1 MiB of Opus is an hour
    /// of audio, and the allocation happens before anything could notice.
    ///
    /// A serving caller converts to its model's rate, so `seconds x model rate`
    /// is the same duration whatever rate the upload arrives at.  Counted at
    /// the source rate, as it was, a 4-hour cap refused 48 kHz audio after 80
    /// minutes and let 8 kHz audio run 8 hours.
    pub max_samples: Option<usize>,
}

/// Decode an audio blob into f32 mono PCM, optionally converted to
/// `opts.target_sample_rate`.
///
/// CPU-bound for as long as the clip is -- seconds for an hour of compressed
/// audio -- so an async caller runs it through [`crate::DecodePool`].
pub fn decode_audio(body: &[u8], opts: &DecodeOptions<'_>) -> Result<DecodedAudio, AudioError> {
    let decoded = match route(body, opts)? {
        Route::Pcm(enc) => {
            let sr = opts
                .source_sample_rate
                .ok_or(AudioError::MissingSampleRate)?;
            // The sample count is known from the body, so a long one is
            // refused before it is widened to f32.
            check_length(body.len() / enc.sample_width(), sr, opts)?;
            Waveform {
                sample_rate: sr,
                samples: pcm_to_f32(body, enc)?,
            }
        }
        // WAV stays on `hound`: it is the hot path for the raw-PCM surfaces,
        // it handles 24-bit containers symphonia's reader treats differently,
        // and it keeps WAV working with the `codecs` feature off.  Its waveform
        // is bounded by the body, so it is decoded whole and checked before
        // the conversion.
        Route::Container(crate::codec::Container::Wav) => match wav_pcm_view(body) {
            // Mono 16-bit or float: the data chunk is raw PCM, converted in one
            // bulk pass with the same arithmetic the sample iterator applies.
            Some((enc, sample_rate, data)) => {
                check_length(data.len() / enc.sample_width(), sample_rate, opts)?;
                Waveform {
                    sample_rate,
                    samples: pcm_to_f32(data, enc)?,
                }
            }
            None => {
                let wav = wav_waveform(body)?;
                check_length(wav.samples.len(), wav.sample_rate, opts)?;
                wav
            }
        },
        // Converted while it decodes, and the ceiling checked a packet at a
        // time: a compressed body says nothing about its decoded length.
        Route::Container(other) => decode_compressed(body, other, opts)?,
    };
    let converted = match opts.target_sample_rate {
        Some(target) => decoded.resampled_to(target)?,
        None => decoded,
    };
    Ok(converted.into_decoded())
}

/// What a body is decoded as.
enum Route {
    Pcm(PcmEncoding),
    Container(crate::codec::Container),
}

/// Pick the container, or raw PCM, a body is decoded as.
fn route(body: &[u8], opts: &DecodeOptions<'_>) -> Result<Route, AudioError> {
    let hinted = opts.hint.and_then(crate::codec::container_from_hint);
    match opts.encoding {
        // A declared container: the hint wins, the magic is the fallback, and
        // an ambiguous frame sync is allowed because there is no PCM reading
        // of this body to protect.
        SourceEncoding::Container => hinted
            .or_else(|| crate::codec::sniff(body))
            .map(Route::Container)
            .ok_or(AudioError::UnknownContainer),
        // Declared PCM: only a header we are sure about may override it.
        SourceEncoding::Pcm(enc) => Ok(
            match hinted.or_else(|| crate::codec::sniff_unambiguous(body)) {
                Some(c) => Route::Container(c),
                None => Route::Pcm(enc),
            },
        ),
    }
}

/// The sample count, when [`decode_audio`] reads `body` as raw PCM and
/// converts no rate: one linear pass, whose cost follows from that count alone.
/// `None` for every other decode, which can cost far more than its body
/// suggests -- a container can hold hours, and a resample is a filter over
/// every sample.
pub(crate) fn linear_pass_samples(body: &[u8], opts: &DecodeOptions<'_>) -> Option<usize> {
    let converts = opts
        .target_sample_rate
        .is_some_and(|target| opts.source_sample_rate.is_some_and(|src| src != target));
    match route(body, opts) {
        Ok(Route::Pcm(enc)) if !converts => Some(body.len() / enc.sample_width()),
        // A WAV whose data chunk is raw PCM at the target rate is the same
        // single pass once its header is read; every container upload used to
        // take the blocking-pool hop.
        Ok(Route::Container(crate::codec::Container::Wav)) => {
            let (enc, rate, data) = wav_pcm_view(body)?;
            let converts = opts.target_sample_rate.is_some_and(|target| target != rate);
            (!converts).then(|| data.len() / enc.sample_width())
        }
        _ => None,
    }
}

/// The data chunk of a mono 16-bit integer or 32-bit float WAV, as raw PCM:
/// its encoding, its rate and its bytes.  `None` for every other layout (more
/// channels, other depths) and for a header whose data runs past the body,
/// which the sample-iterating decode reports as it always has.
fn wav_pcm_view(body: &[u8]) -> Option<(PcmEncoding, u32, &[u8])> {
    let reader = WavReader::new(std::io::Cursor::new(body)).ok()?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return None;
    }
    let enc = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, 16) => PcmEncoding::I16Le,
        (SampleFormat::Float, 32) => PcmEncoding::F32Le,
        _ => return None,
    };
    let n = reader.len() as usize;
    let start = usize::try_from(reader.into_inner().position()).ok()?;
    let end = start.checked_add(n.checked_mul(enc.sample_width())?)?;
    Some((enc, spec.sample_rate, body.get(start..end)?))
}

/// Refuse a waveform of `n` samples at `rate` whose length at the rate the
/// decode returns would exceed `opts.max_samples` -- before it is converted.
///
/// The converted length is the resampler's own, `round(n x target / rate)`,
/// so the check agrees with the waveform the decode would have returned.
fn check_length(n: usize, rate: u32, opts: &DecodeOptions<'_>) -> Result<(), AudioError> {
    let Some(cap) = opts.max_samples else {
        return Ok(());
    };
    let returned = match opts.target_sample_rate {
        Some(target) if target != rate => {
            crate::resample::validate_sample_rate(rate)?;
            usize::try_from(expected_out(n as u64, rate, target)).unwrap_or(usize::MAX)
        }
        _ => n,
    };
    if returned > cap {
        return Err(AudioError::TooLong(returned, cap));
    }
    Ok(())
}

#[cfg(feature = "codecs")]
fn decode_compressed(
    body: &[u8],
    container: crate::codec::Container,
    opts: &DecodeOptions<'_>,
) -> Result<Waveform, AudioError> {
    crate::codec::container_waveform(body, container, opts.target_sample_rate, opts.max_samples)
}

#[cfg(not(feature = "codecs"))]
fn decode_compressed(
    _body: &[u8],
    container: crate::codec::Container,
    _opts: &DecodeOptions<'_>,
) -> Result<Waveform, AudioError> {
    Err(AudioError::CodecsDisabled(format!("{container:?}")))
}

/// Decode a WAV container.
pub fn decode_wav(body: &[u8]) -> Result<DecodedAudio, AudioError> {
    wav_waveform(body).map(Waveform::into_decoded)
}

/// Decode a WAV container to mono f32 at its own rate.
///
/// Samples are averaged a block at a time straight off `hound`'s reader rather
/// than collected whole first: that intermediate vector was a full copy of the
/// waveform at its source width.  `hound` refuses a data chunk that is not a
/// whole number of frames, so every frame here is complete.
fn wav_waveform(body: &[u8]) -> Result<Waveform, AudioError> {
    let mut reader = WavReader::new(std::io::Cursor::new(body))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let bps = spec.bits_per_sample;
    // What the header promises, bounded by what the body could hold, so a
    // header that lies about its length cannot reserve more than that.
    let frame_bytes = channels * usize::from(bps.div_ceil(8)).max(1);
    let frames = (reader.duration() as usize).min(body.len() / frame_bytes);
    let mut out = Vec::with_capacity(frames);

    match (spec.sample_format, bps) {
        (SampleFormat::Float, 32) => {
            let n = channels as f32;
            mix_down(reader.samples::<f32>(), channels, &mut out, |frame| {
                frame.iter().sum::<f32>() / n
            })?;
        }
        (SampleFormat::Int, 16) => {
            const SCALE: f32 = 32768.0;
            let scale = channels as f32 * SCALE;
            mix_down(reader.samples::<i16>(), channels, &mut out, |frame| {
                let acc: i32 = frame.iter().map(|&s| s as i32).sum();
                (acc as f32) / scale
            })?;
        }
        (SampleFormat::Int, 24) | (SampleFormat::Int, 32) => {
            // hound returns each sample in its own bit depth's range, sign
            // extended — a 24-bit full scale is 2^23, not 2^31.  Dividing every
            // depth by 2^31 delivered 24-bit audio 256x (48 dB) too quiet.
            let scale = f64::from(1u32 << (bps - 1));
            mix_down(reader.samples::<i32>(), channels, &mut out, |frame| {
                (frame.iter().map(|&s| s as f64).sum::<f64>() / channels as f64 / scale) as f32
            })?;
        }
        _ => return Err(AudioError::Unsupported),
    }

    Ok(Waveform {
        sample_rate: spec.sample_rate,
        samples: out,
    })
}

/// Average each `channels`-sample frame of `samples` to one value with `mean`.
///
/// Reads a block of samples, then converts it: two tight loops measured faster
/// than one fused per-sample loop, and a block keeps the read side bounded.
fn mix_down<T: Copy>(
    mut samples: impl Iterator<Item = Result<T, hound::Error>>,
    channels: usize,
    out: &mut Vec<f32>,
    mean: impl Fn(&[T]) -> f32,
) -> Result<(), AudioError> {
    const BLOCK_FRAMES: usize = 4096;
    let block_len = BLOCK_FRAMES * channels;
    let mut block = Vec::with_capacity(block_len);
    loop {
        block.clear();
        for sample in samples.by_ref().take(block_len) {
            block.push(sample?);
        }
        out.extend(block.chunks_exact(channels).map(&mean));
        if block.len() < block_len {
            return Ok(());
        }
    }
}

/// Decode raw PCM bytes.  No header parsing.
pub fn decode_raw_pcm(
    body: &[u8],
    encoding: PcmEncoding,
    sample_rate: u32,
) -> Result<DecodedAudio, AudioError> {
    // f32 is already the engine's own format: pass the bytes through rather
    // than widening them into an identical copy.
    if encoding == PcmEncoding::F32Le {
        if !body.len().is_multiple_of(4) {
            return Err(AudioError::Misaligned(body.len(), 4));
        }
        return Ok(DecodedAudio {
            sample_rate,
            samples: Bytes::copy_from_slice(body),
        });
    }
    Ok(DecodedAudio {
        sample_rate,
        samples: samples_into_bytes(pcm_to_f32(body, encoding)?),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::BytesMut;

    fn write_wav_i16(samples: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = hound::WavWriter::new(std::io::Cursor::new(&mut buf), spec).unwrap();
            for s in samples {
                w.write_sample(*s).unwrap();
            }
            w.finalize().unwrap();
        }
        buf
    }

    #[test]
    fn wav_i16_mono_roundtrip() {
        let src: Vec<i16> = (0..32).map(|i| (i as i16) * 100).collect();
        let wav = write_wav_i16(&src, 16000, 1);
        let dec = decode_wav(&wav).unwrap();
        assert_eq!(dec.sample_rate, 16000);
        let samples: Vec<f32> = dec
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(samples.len(), src.len());
        for (i, s) in samples.iter().enumerate() {
            let expected = (src[i] as f32) / 32768.0;
            assert!(
                (s - expected).abs() < 1e-6,
                "mismatch at {i}: {s} != {expected}"
            );
        }
    }

    #[test]
    fn wav_i16_stereo_averaged_to_mono() {
        // [L, R, L, R, ...] interleaved.  Mean of each frame.
        let src: Vec<i16> = vec![1000, 3000, 2000, -2000];
        let wav = write_wav_i16(&src, 16000, 2);
        let dec = decode_wav(&wav).unwrap();
        let samples: Vec<f32> = dec
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - (1000.0 + 3000.0) / 2.0 / 32768.0).abs() < 1e-6);
        assert!((samples[1] - (2000.0 + -2000.0) / 2.0 / 32768.0).abs() < 1e-6);
    }

    fn write_wav_i32(samples: &[i32], bits_per_sample: u16, channels: u16) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: 16000,
            bits_per_sample,
            sample_format: SampleFormat::Int,
        };
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = hound::WavWriter::new(std::io::Cursor::new(&mut buf), spec).unwrap();
            for s in samples {
                w.write_sample(*s).unwrap();
            }
            w.finalize().unwrap();
        }
        buf
    }

    fn decoded_f32(wav: &[u8]) -> Vec<f32> {
        decode_wav(wav)
            .unwrap()
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    /// Full scale at every integer depth is 1.0: half of a 24-bit full scale
    /// decodes to 0.5, not to 0.5 / 256.
    #[test]
    fn wav_wide_ints_scale_by_their_own_depth() {
        for bits in [24u16, 32] {
            let full = 1i64 << (bits - 1);
            let src: Vec<i32> = [full / 2, -full / 2, -full, full / 4, 0]
                .iter()
                .map(|&v| v as i32)
                .collect();
            let got = decoded_f32(&write_wav_i32(&src, bits, 1));
            let want = [0.5f32, -0.5, -1.0, 0.25, 0.0];
            assert_eq!(got.len(), want.len(), "{bits}-bit");
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-6, "{bits}-bit: {g} != {w}");
            }
        }
    }

    #[test]
    fn wav_i24_stereo_averaged_to_mono() {
        let src: Vec<i32> = vec![1 << 22, 3 << 21, -(1 << 22), 0];
        let got = decoded_f32(&write_wav_i32(&src, 24, 2));
        assert_eq!(got.len(), 2);
        assert!((got[0] - 0.625).abs() < 1e-6, "{}", got[0]);
        assert!((got[1] - -0.25).abs() < 1e-6, "{}", got[1]);
    }

    #[test]
    fn raw_f32_passthrough() {
        let src: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4];
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dec = decode_raw_pcm(&bytes, PcmEncoding::F32Le, 16000).unwrap();
        assert_eq!(dec.sample_rate, 16000);
        let back: Vec<f32> = dec
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(back, src);
    }

    #[test]
    fn raw_i16_scaled_to_f32() {
        let src: Vec<i16> = vec![16384, -16384, 0];
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dec = decode_raw_pcm(&bytes, PcmEncoding::I16Le, 16000).unwrap();
        let back: Vec<f32> = dec
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!((back[0] - 0.5).abs() < 1e-3);
        assert!((back[1] - -0.5).abs() < 1e-3);
        assert!((back[2] - 0.0).abs() < 1e-3);
    }

    /// Options for a declared-PCM body, the shape both Google-STT-style
    /// surfaces build.
    fn pcm_opts(enc: PcmEncoding, src: Option<u32>, target: Option<u32>) -> DecodeOptions<'static> {
        DecodeOptions {
            hint: None,
            encoding: SourceEncoding::Pcm(enc),
            source_sample_rate: src,
            target_sample_rate: target,
            max_samples: None,
        }
    }

    fn write_wav_f32(samples: &[f32], sample_rate: u32) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut w = hound::WavWriter::new(std::io::Cursor::new(&mut buf), spec).unwrap();
            for s in samples {
                w.write_sample(*s).unwrap();
            }
            w.finalize().unwrap();
        }
        buf
    }

    fn container_opts(target: Option<u32>) -> DecodeOptions<'static> {
        DecodeOptions {
            encoding: SourceEncoding::Container,
            target_sample_rate: target,
            ..Default::default()
        }
    }

    /// Mono 16-bit and float WAVs are converted as raw PCM in one pass; the
    /// result is the sample iterator's, bit for bit.
    #[test]
    fn a_mono_wav_decodes_as_raw_pcm_bit_identically() {
        let ints: Vec<i16> = (0..4000)
            .map(|i| ((i * 7919) % 65536 - 32768) as i16)
            .collect();
        let floats: Vec<f32> = (0..4000).map(|i| ((i as f32) * 0.37).sin()).collect();
        for wav in [
            write_wav_i16(&ints, 16_000, 1),
            write_wav_f32(&floats, 16_000),
        ] {
            let fast = decode_audio(&wav, &container_opts(Some(16_000))).unwrap();
            let slow = wav_waveform(&wav).unwrap().into_decoded();
            assert_eq!(fast.sample_rate, slow.sample_rate);
            assert_eq!(fast.samples, slow.samples);
        }
    }

    /// At the target rate it is one linear pass, so the pool runs it inline; a
    /// rate conversion, more channels, or a header promising more data than the
    /// body holds keep the old path.
    #[test]
    fn only_a_mono_wav_at_the_target_rate_is_a_linear_pass() {
        let mono = write_wav_i16(&[1, 2, 3, 4], 16_000, 1);
        assert_eq!(
            linear_pass_samples(&mono, &container_opts(Some(16_000))),
            Some(4)
        );
        assert_eq!(linear_pass_samples(&mono, &container_opts(None)), Some(4));
        assert_eq!(
            linear_pass_samples(&mono, &container_opts(Some(8_000))),
            None
        );
        let stereo = write_wav_i16(&[1, 2, 3, 4], 16_000, 2);
        assert_eq!(
            linear_pass_samples(&stereo, &container_opts(Some(16_000))),
            None
        );
        let truncated = &mono[..mono.len() - 2];
        assert!(wav_pcm_view(truncated).is_none());
    }

    #[test]
    fn detect_wav_by_magic() {
        let wav = write_wav_i16(&[0, 0, 0], 8000, 1);
        let dec = decode_audio(&wav, &pcm_opts(PcmEncoding::F32Le, None, None)).unwrap();
        assert_eq!(dec.sample_rate, 8000);
    }

    /// A WAV carries its own rate, so a client that posts 44.1 kHz media never
    /// even sets `sampleRateHertz` — the header is the only signal, and before
    /// the target-rate argument existed it went straight to an engine that
    /// assumed 16 kHz.
    #[test]
    fn wav_header_rate_is_converted_to_the_target() {
        let src: Vec<i16> = (0..44_100).map(|i| ((i % 100) as i16) * 100).collect();
        let wav = write_wav_i16(&src, 44_100, 1);
        let dec = decode_audio(&wav, &pcm_opts(PcmEncoding::F32Le, None, Some(16_000))).unwrap();
        assert_eq!(dec.sample_rate, 16_000);
        assert_eq!(dec.samples.len() / 4, 16_000);
    }

    #[test]
    fn raw_pcm_is_converted_to_the_target() {
        let src: Vec<i16> = (0..8_000).map(|i| ((i % 50) as i16) * 200).collect();
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dec = decode_audio(
            &bytes,
            &pcm_opts(PcmEncoding::I16Le, Some(8_000), Some(16_000)),
        )
        .unwrap();
        assert_eq!(dec.sample_rate, 16_000);
        assert_eq!(dec.samples.len() / 4, 16_000);
    }

    #[test]
    fn matching_target_rate_leaves_the_samples_alone() {
        let src: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4];
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dec = decode_audio(
            &bytes,
            &pcm_opts(PcmEncoding::F32Le, Some(16_000), Some(16_000)),
        )
        .unwrap();
        assert_eq!(dec.sample_rate, 16_000);
        assert_eq!(&dec.samples[..], &bytes[..]);
    }

    #[test]
    fn implausible_declared_rate_is_rejected() {
        let bytes = vec![0u8; 32];
        let err = decode_audio(
            &bytes,
            &pcm_opts(PcmEncoding::F32Le, Some(50), Some(16_000)),
        );
        assert!(matches!(err, Err(AudioError::UnsupportedSampleRate(50))));
    }

    // -- G.711 -----------------------------------------------------------

    /// G.711 reference points, including µ-law's complemented sign convention.
    #[test]
    fn mulaw_matches_the_g711_reference_points() {
        assert_eq!(mulaw_to_i16(0x7F), 0); // -0
        assert_eq!(mulaw_to_i16(0xFF), 0); // +0
        assert_eq!(mulaw_to_i16(0x00), -32124); // negative full scale
        assert_eq!(mulaw_to_i16(0x80), 32124); // positive full scale
        assert_eq!(mulaw_to_i16(0xD5), 716);
        assert_eq!(mulaw_to_i16(0x55), -716);
    }

    #[test]
    fn alaw_matches_the_g711_reference_points() {
        assert_eq!(alaw_to_i16(0xD5), 8); // smallest positive step
        assert_eq!(alaw_to_i16(0x55), -8);
        assert_eq!(alaw_to_i16(0xAA), 32256); // positive full scale
        assert_eq!(alaw_to_i16(0x2A), -32256);
        assert_eq!(alaw_to_i16(0x00), -5504);
        assert_eq!(alaw_to_i16(0x80), 5504);
    }

    #[test]
    fn mulaw_body_decodes_one_byte_per_sample() {
        let body = [0xFFu8, 0x80, 0x00, 0x7F];
        let dec = decode_raw_pcm(&body, PcmEncoding::MuLaw, 8_000).unwrap();
        let back: Vec<f32> = dec
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(back.len(), 4, "µ-law is one byte per sample");
        assert_eq!(back[0], 0.0);
        assert!((back[1] - 32124.0 / 32768.0).abs() < 1e-6);
        assert!((back[2] + 32124.0 / 32768.0).abs() < 1e-6);
    }

    /// A µ-law body is a byte stream: no alignment constraint, unlike i16/f32.
    #[test]
    fn mulaw_accepts_an_odd_length_body() {
        assert!(decode_raw_pcm(&[0xFFu8; 5], PcmEncoding::MuLaw, 8_000).is_ok());
        assert!(matches!(
            decode_raw_pcm(&[0u8; 5], PcmEncoding::I16Le, 8_000),
            Err(AudioError::Misaligned(5, 2))
        ));
    }

    // -- container routing ------------------------------------------------

    /// The whole point of the ceiling: a compressed body's *byte* length says
    /// nothing about how much waveform it decodes to, so the cap has to be on
    /// the decoded samples and has to fire before the request is admitted.
    #[test]
    fn the_decoded_length_ceiling_rejects_rather_than_truncates() {
        let src: Vec<i16> = vec![0; 16_000];
        let wav = write_wav_i16(&src, 16_000, 1);
        let opts = DecodeOptions {
            encoding: SourceEncoding::Pcm(PcmEncoding::F32Le),
            max_samples: Some(8_000),
            ..Default::default()
        };
        assert!(matches!(
            decode_audio(&wav, &opts),
            Err(AudioError::TooLong(16_000, 8_000))
        ));
        // One sample under the cap still passes.
        let opts = DecodeOptions {
            max_samples: Some(16_000),
            ..opts
        };
        assert!(decode_audio(&wav, &opts).is_ok());
    }

    /// The ceiling counts the waveform the decode returns -- the model's rate,
    /// for a serving caller -- not the upload's.  Counted at the source rate,
    /// a cap of `seconds x 16 kHz` refused a 48 kHz WAV at a third of its
    /// duration and let an 8 kHz one run twice as long.
    #[test]
    fn the_ceiling_counts_samples_at_the_rate_the_decode_returns() {
        for rate in [48_000u32, 8_000] {
            // One second at `rate`, converted to 16 kHz.
            let wav = write_wav_i16(&vec![0i16; rate as usize], rate, 1);
            let opts = |cap| DecodeOptions {
                target_sample_rate: Some(16_000),
                max_samples: Some(cap),
                ..Default::default()
            };
            let dec = decode_audio(&wav, &opts(16_000)).unwrap();
            assert_eq!(dec.samples.len(), 16_000 * 4, "{rate} Hz");
            assert!(
                matches!(
                    decode_audio(&wav, &opts(15_999)),
                    Err(AudioError::TooLong(16_000, 15_999))
                ),
                "{rate} Hz"
            );
        }
        // Declared PCM is refused from the body's length, before it is widened.
        let opts = DecodeOptions {
            max_samples: Some(15_999),
            ..pcm_opts(PcmEncoding::I16Le, Some(8_000), Some(16_000))
        };
        assert!(matches!(
            decode_audio(&[0u8; 2 * 8_000], &opts),
            Err(AudioError::TooLong(16_000, 15_999))
        ));
    }

    /// A file upload declares no encoding, so a body matching no container is
    /// an error — never a blob reinterpreted as PCM at a guessed rate.
    #[test]
    fn a_container_upload_that_matches_nothing_is_rejected() {
        let opts = DecodeOptions {
            encoding: SourceEncoding::Container,
            ..Default::default()
        };
        assert!(matches!(
            decode_audio(b"not audio at all", &opts),
            Err(AudioError::UnknownContainer)
        ));
    }

    /// A declared LINEAR16 body whose first bytes happen to look like an MPEG
    /// frame sync must still decode as PCM.  The reverse — sniffing winning —
    /// silently mangles real telephony audio.
    #[test]
    fn declared_pcm_survives_an_accidental_frame_sync() {
        let src: Vec<i16> = vec![-1281, 300, -20, 7]; // 0xFF 0xFA ... little-endian
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes[0], 0xFF, "test fixture must start with a frame sync");
        assert_eq!(bytes[1] & 0xE0, 0xE0);
        let dec = decode_audio(&bytes, &pcm_opts(PcmEncoding::I16Le, Some(16_000), None)).unwrap();
        assert_eq!(dec.samples.len() / 4, src.len());
    }

    /// WAV declared as a container still goes through `hound`, not symphonia:
    /// the raw-PCM surfaces post WAV constantly and the two readers disagree
    /// about 24-bit scaling.  (Real compressed bitstreams are decoded end to
    /// end in `tests/codecs.rs`, against fixtures.)
    #[test]
    fn a_declared_wav_container_takes_the_hound_path() {
        let wav = write_wav_i16(&[1000, -1000, 500], 22_050, 1);
        assert_eq!(
            crate::codec::sniff(&wav),
            Some(crate::codec::Container::Wav)
        );
        let opts = DecodeOptions {
            encoding: SourceEncoding::Container,
            hint: Some("audio/wav"),
            ..Default::default()
        };
        let dec = decode_audio(&wav, &opts).unwrap();
        assert_eq!(dec.sample_rate, 22_050);
        assert_eq!(dec.samples.len() / 4, 3);
    }

    /// The streaming decoder must produce the same waveform as one-shot decode
    /// of the concatenated chunks; without carried filter state it produces a
    /// discontinuity per chunk instead, which nothing else in the stack checks.
    #[test]
    fn pcm_stream_chunked_matches_one_shot() {
        let src: Vec<i16> = (0..8_000)
            .map(|i| ((i as f32 * 0.05).sin() * 8000.0) as i16)
            .collect();
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();

        let one_shot = decode_audio(
            &bytes,
            &pcm_opts(PcmEncoding::I16Le, Some(8_000), Some(16_000)),
        )
        .unwrap();

        let mut stream = PcmStream::new(PcmEncoding::I16Le, 8_000, 16_000).unwrap();
        assert!(stream.is_resampling());
        let mut streamed = BytesMut::new();
        // Ragged, but whole samples: a chunk that splits an i16 is a client
        // framing bug and stays an error, same as before this type existed.
        let sizes = [2usize, 778, 4096, 30, 1000];
        let mut off = 0;
        let mut i = 0;
        while off < bytes.len() {
            let n = sizes[i % sizes.len()].min(bytes.len() - off);
            streamed.extend_from_slice(&stream.decode_chunk(&bytes[off..off + n]).unwrap());
            off += n;
            i += 1;
        }
        streamed.extend_from_slice(&stream.flush().unwrap());

        assert_eq!(streamed.len(), one_shot.samples.len());
        for (i, (&a, &b)) in streamed
            .as_chunks::<4>()
            .0
            .iter()
            .zip(one_shot.samples.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let (a, b) = (f32::from_le_bytes(a), f32::from_le_bytes(b));
            assert!((a - b).abs() < 1e-6, "chunk mismatch at {i}: {a} vs {b}");
        }
    }

    /// The matched-rate stream must stay a pure byte conversion — the serving
    /// hot path is 16 kHz in, 16 kHz out, and it should not build a filter.
    #[test]
    fn pcm_stream_passthrough_when_rates_match() {
        let mut stream = PcmStream::new(PcmEncoding::I16Le, 16_000, 16_000).unwrap();
        assert!(!stream.is_resampling());
        let src: Vec<i16> = vec![16384, -16384, 0];
        let bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = stream.decode_chunk(&bytes).unwrap();
        assert_eq!(out.len(), src.len() * 4);
        assert!(stream.flush().unwrap().is_empty());
    }

    #[test]
    fn pcm_stream_rejects_an_implausible_rate_at_open() {
        assert!(PcmStream::new(PcmEncoding::I16Le, 0, 16_000).is_err());
        assert!(PcmStream::new(PcmEncoding::I16Le, 16_000, 999_999).is_err());
    }
}
