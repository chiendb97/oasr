// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! PyO3 wrapper around `oasr.engine.ASREngine`.
//!
//! `PyEngine` is **not** clone-safe and is owned by the dispatcher thread.
//! It is constructed once at startup with the JSON engine config, and every
//! method call acquires the GIL.  The dispatcher serialises access by virtue
//! of being a single thread.

use std::collections::HashMap;

use bytes::Bytes;
use numpy::{PyArray1, PyArrayMethods};
use oasr_metrics as om;
use oasr_wire::{
    DecodingParams, ErrorCode, Event, ModelInfo, SpeechEvent, SpeechSegment, WordTiming,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};
use thiserror::Error;

use crate::engine_metrics::{EngineLabels, EngineSnapshot};
use crate::payload_copy::{CopyInFlight, DstPtr, PayloadCopy, RELEASE_GIL_MIN_BYTES};

/// Why the engine refused one spec of a bulk admission.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmitRejection {
    pub message: String,
    /// `InvalidCmd` when the request was at fault (a bad option, a rate or a
    /// length the frontend cannot take); `Internal` when the engine failed
    /// admitting it (`"kind": "internal"` from `add_requests_batch_checked`).
    pub code: ErrorCode,
}

/// One unit of admission for [`PyEngine::add_requests_batch_locked`].
///
/// Owns its audio buffer (when present) so the dispatcher can drain
/// `CmdEnvelope::payload` directly into the spec vec without lifetime
/// gymnastics.  Audio bytes are widened into a fresh numpy array inside
/// the bulk call; the `Bytes` reference can be dropped immediately after.
pub enum AdmitSpec {
    Offline {
        rid: String,
        audio: Bytes,
        sample_rate: u32,
        priority: i32,
        decoding: Option<DecodingParams>,
    },
    Streaming {
        rid: String,
        sample_rate: u32,
        priority: i32,
        decoding: Option<DecodingParams>,
    },
}

impl AdmitSpec {
    pub fn request_id(&self) -> &str {
        match self {
            AdmitSpec::Offline { rid, .. } => rid,
            AdmitSpec::Streaming { rid, .. } => rid,
        }
    }
}

#[derive(Debug, Error)]
pub enum PyEngineError {
    #[error("python error: {0}")]
    Py(String),
    #[error("invalid engine config: {0}")]
    InvalidConfig(String),
}

impl From<PyErr> for PyEngineError {
    fn from(e: PyErr) -> Self {
        PyEngineError::Py(format!("{e}"))
    }
}

impl<'py> From<pyo3::DowncastIntoError<'py>> for PyEngineError {
    fn from(e: pyo3::DowncastIntoError<'py>) -> Self {
        PyEngineError::Py(format!("downcast: {e}"))
    }
}

impl<'py> From<pyo3::DowncastError<'_, 'py>> for PyEngineError {
    fn from(e: pyo3::DowncastError<'_, 'py>) -> Self {
        PyEngineError::Py(format!("downcast: {e}"))
    }
}

/// Thin Rust handle around `oasr.engine.ASREngine`.
pub struct PyEngine {
    /// `oasr.engine.ASREngine` instance.
    engine: Py<PyAny>,
    /// Cached model info collected at construction time.
    model_info: ModelInfo,
}

impl PyEngine {
    /// Build an `ASREngine` from a JSON config string.
    ///
    /// The JSON is decoded into a Python dict, then handed to
    /// `oasr.engine.EngineConfig(**cfg)`.  The `dtype` field is mapped from a
    /// string (`"float16"` / `"bfloat16"` / `"float32"`) to the matching
    /// `torch.dtype` value before the `EngineConfig` is constructed —
    /// `engine_worker._load_engine_config` did the same.
    pub fn new(engine_config_json: &str) -> Result<Self, PyEngineError> {
        Python::with_gil(|py| {
            // Validate the cross-language option contract before loading an engine.
            assert_decoding_option_keys_match(py)?;

            // Parse the JSON into a Python dict using `json.loads` so we keep
            // serde out of the GIL critical section.
            let json_mod = PyModule::import_bound(py, "json")?;
            let cfg_obj = json_mod.getattr("loads")?.call1((engine_config_json,))?;
            let cfg: Bound<'_, PyDict> = cfg_obj.downcast_into()?;

            // Map string dtype → torch dtype.
            if let Some(dtype_val) = cfg.get_item("dtype")? {
                if let Ok(dtype_str) = dtype_val.extract::<String>() {
                    let torch = PyModule::import_bound(py, "torch")?;
                    let normalized = dtype_str.to_lowercase().replace("torch.", "");
                    let attr = match normalized.as_str() {
                        "float16" | "fp16" | "half" => "float16",
                        "bfloat16" | "bf16" => "bfloat16",
                        "float32" | "fp32" | "float" => "float32",
                        other => {
                            return Err(PyEngineError::InvalidConfig(format!(
                                "unsupported dtype string: {other:?}"
                            )));
                        }
                    };
                    let dtype = torch.getattr(attr)?;
                    cfg.set_item("dtype", dtype)?;
                }
            }

            let engine_mod = PyModule::import_bound(py, "oasr.engine")?;
            let engine_cfg_cls = engine_mod.getattr("EngineConfig")?;
            let engine_cfg = engine_cfg_cls.call((), Some(&cfg))?;
            let engine_cls = engine_mod.getattr("ASREngine")?;
            let engine = engine_cls.call1((engine_cfg.clone(),))?;

            let model_info = collect_model_info(py, &engine_cfg, &engine).unwrap_or_default();

            Ok(Self {
                engine: engine.unbind(),
                model_info,
            })
        })
    }

    pub fn model_info(&self) -> ModelInfo {
        self.model_info.clone()
    }

    /// Bind the engine handle under the caller's GIL token.  Cheap — used by
    /// the dispatcher to enter `Python::with_gil` once per tick and call the
    /// `*_locked` methods repeatedly under the same scope.
    pub fn bind_engine<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.engine.bind(py).clone()
    }

    /// Admission probe — returns `(num_running, num_waiting)`.
    pub fn load(&self) -> (u32, u32) {
        Python::with_gil(|py| {
            let bound = self.engine.bind(py);
            Self::load_locked(bound)
        })
    }

    /// GIL-already-held variant of [`load`].
    pub fn load_locked(bound: &Bound<'_, PyAny>) -> (u32, u32) {
        let r = bound
            .getattr("num_running")
            .and_then(|x| x.extract::<u32>())
            .unwrap_or(0);
        let w = bound
            .getattr("num_waiting")
            .and_then(|x| x.extract::<u32>())
            .unwrap_or(0);
        (r, w)
    }

    pub fn add_offline(
        &self,
        rid: &str,
        audio: &[u8],
        sample_rate: u32,
        priority: i32,
        decoding: Option<&DecodingParams>,
    ) -> Result<(), PyEngineError> {
        Python::with_gil(|py| {
            let bound = self.engine.bind(py);
            Self::add_offline_locked(py, bound, rid, audio, sample_rate, priority, decoding)
        })
    }

    /// GIL-already-held variant of [`add_offline`].
    #[allow(clippy::too_many_arguments)]
    pub fn add_offline_locked<'py>(
        py: Python<'py>,
        bound: &Bound<'py, PyAny>,
        rid: &str,
        audio: &[u8],
        sample_rate: u32,
        priority: i32,
        decoding: Option<&DecodingParams>,
    ) -> Result<(), PyEngineError> {
        let arr = offline_audio_to_py(py, bound, audio)?;
        let kwargs = PyDict::new_bound(py);
        kwargs.set_item("audio", arr)?;
        kwargs.set_item("request_id", rid)?;
        kwargs.set_item("sample_rate", sample_rate)?;
        kwargs.set_item("streaming", false)?;
        kwargs.set_item("priority", priority)?;
        if let Some(dict) = decoding_params_dict(py, decoding)? {
            kwargs.set_item("decoding", dict)?;
        }
        bound.call_method("add_request", (), Some(&kwargs))?;
        Ok(())
    }

    pub fn add_streaming(
        &self,
        rid: &str,
        sample_rate: u32,
        priority: i32,
        decoding: Option<&DecodingParams>,
    ) -> Result<(), PyEngineError> {
        Python::with_gil(|py| {
            let bound = self.engine.bind(py);
            Self::add_streaming_locked(py, bound, rid, sample_rate, priority, decoding)
        })
    }

    /// GIL-already-held variant of [`add_streaming`].
    pub fn add_streaming_locked<'py>(
        py: Python<'py>,
        bound: &Bound<'py, PyAny>,
        rid: &str,
        sample_rate: u32,
        priority: i32,
        decoding: Option<&DecodingParams>,
    ) -> Result<(), PyEngineError> {
        let kwargs = PyDict::new_bound(py);
        kwargs.set_item("request_id", rid)?;
        kwargs.set_item("sample_rate", sample_rate)?;
        kwargs.set_item("priority", priority)?;
        if let Some(dict) = decoding_params_dict(py, decoding)? {
            kwargs.set_item("decoding", dict)?;
        }
        bound.call_method("add_streaming_request", (), Some(&kwargs))?;
        Ok(())
    }

    /// Admit all specs in one GIL-held Python call. Returns one optional rejection
    /// per spec; `Err` is reserved for failures affecting the whole call.
    pub fn add_requests_batch_locked<'py>(
        py: Python<'py>,
        bound: &Bound<'py, PyAny>,
        specs: &[AdmitSpec],
    ) -> Result<Vec<Option<AdmitRejection>>, PyEngineError> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        // Every offline payload's destination first -- an engine-owned pinned
        // tensor, or a fresh numpy array -- then the copies, then the specs.
        // The copies are the dispatcher's largest admission cost (~30 MB per
        // 64-request tick at saturation, ~5 ms on one thread), and none of them
        // touches Python: they start on helper threads before the specs are
        // built and are joined with the GIL released (`payload_copy`).
        //
        // Declared before the copy, so the destinations outlive it on every
        // path out of this function, an early `?` included.
        let mut dests: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(specs.len());
        let mut jobs: Vec<PayloadCopy<'_>> = Vec::new();
        for spec in specs {
            match spec {
                AdmitSpec::Offline { audio, .. } => {
                    let n = audio.len() / std::mem::size_of::<f32>();
                    let (obj, dst) = offline_audio_dest(py, bound, n)?;
                    jobs.push(PayloadCopy {
                        dst: DstPtr(dst),
                        src: &audio[..n * std::mem::size_of::<f32>()],
                    });
                    dests.push(Some(obj));
                }
                AdmitSpec::Streaming { .. } => dests.push(None),
            }
        }
        let copy = CopyInFlight::start(&jobs);

        let list = PyList::empty_bound(py);
        for (spec, dest) in specs.iter().zip(&dests) {
            let d = PyDict::new_bound(py);
            match spec {
                AdmitSpec::Offline {
                    rid,
                    sample_rate,
                    priority,
                    decoding,
                    ..
                } => {
                    d.set_item("audio", dest)?;
                    d.set_item("request_id", rid.as_str())?;
                    d.set_item("sample_rate", *sample_rate)?;
                    d.set_item("streaming", false)?;
                    d.set_item("priority", *priority)?;
                    if let Some(dict) = decoding_params_dict(py, decoding.as_ref())? {
                        d.set_item("decoding", dict)?;
                    }
                }
                AdmitSpec::Streaming {
                    rid,
                    sample_rate,
                    priority,
                    decoding,
                } => {
                    d.set_item("request_id", rid.as_str())?;
                    d.set_item("sample_rate", *sample_rate)?;
                    d.set_item("streaming", true)?;
                    d.set_item("priority", *priority)?;
                    if let Some(dict) = decoding_params_dict(py, decoding.as_ref())? {
                        d.set_item("decoding", dict)?;
                    }
                }
            }
            list.append(d)?;
        }
        // Every byte lands before the engine can read one.  Joined without the
        // GIL when the copy is long enough to let another Python thread (a VAD
        // or admission-prep worker, another engine's dispatcher) run meanwhile.
        if copy.bytes() >= RELEASE_GIL_MIN_BYTES {
            py.allow_threads(|| copy.finish());
        } else {
            copy.finish();
        }
        let out = bound.call_method1("add_requests_batch_checked", (list,))?;
        let rows: Vec<Bound<'py, PyAny>> = out.extract()?;
        let mut errors: Vec<Option<AdmitRejection>> = Vec::with_capacity(specs.len());
        for row in rows.iter() {
            // `{"request_id": str}` on success, `{..., "error": str}` on rejection,
            // with `"kind": "internal"` when the engine rather than the request
            // was at fault.
            let field = |key: &str| {
                row.get_item(key)
                    .ok()
                    .and_then(|v| v.extract::<Option<String>>().ok())
                    .flatten()
            };
            let internal = field("kind").as_deref() == Some("internal");
            errors.push(field("error").map(|message| AdmitRejection {
                message,
                code: if internal {
                    ErrorCode::Internal
                } else {
                    ErrorCode::InvalidCmd
                },
            }));
        }
        // Defensive: a length mismatch would misattribute errors, so treat it as
        // batch-wide rather than guessing which spec each row belongs to.
        if errors.len() != specs.len() {
            return Err(PyEngineError::Py(format!(
                "add_requests_batch_checked returned {} rows for {} specs",
                errors.len(),
                specs.len()
            )));
        }
        Ok(errors)
    }

    pub fn feed_chunk(&self, rid: &str, chunk: &[u8], is_last: bool) -> Result<(), PyEngineError> {
        Python::with_gil(|py| {
            let bound = self.engine.bind(py);
            Self::feed_chunk_locked(py, bound, rid, chunk, is_last)
        })
    }

    /// GIL-already-held variant of [`feed_chunk`].
    pub fn feed_chunk_locked<'py>(
        py: Python<'py>,
        bound: &Bound<'py, PyAny>,
        rid: &str,
        chunk: &[u8],
        is_last: bool,
    ) -> Result<(), PyEngineError> {
        let arr = audio_bytes_to_numpy(py, chunk)?;
        let kwargs = PyDict::new_bound(py);
        kwargs.set_item("is_last", is_last)?;
        bound.call_method("feed_chunk", (rid, arr), Some(&kwargs))?;
        Ok(())
    }

    pub fn abort(&self, rid: &str) -> Result<(), PyEngineError> {
        Python::with_gil(|py| {
            let bound = self.engine.bind(py);
            Self::abort_locked(bound, rid)
        })
    }

    /// GIL-already-held variant of [`abort`].
    pub fn abort_locked(bound: &Bound<'_, PyAny>, rid: &str) -> Result<(), PyEngineError> {
        bound.call_method1("abort_request", (rid,))?;
        Ok(())
    }

    /// `ASREngine.shutdown()`: return the CUDA-graph pools, the pinned staging
    /// buffers and any parked decoder KV.  An engine object without the method
    /// (one predating it, or a test double) has nothing to release, which is
    /// not an error.
    pub fn shutdown_locked(bound: &Bound<'_, PyAny>) -> Result<(), PyEngineError> {
        if bound.hasattr("shutdown")? {
            bound.call_method0("shutdown")?;
        }
        Ok(())
    }

    /// Wrap an already-built engine object.  For tests that drive a dispatcher
    /// with a stand-in engine; servers build theirs with [`Self::new`].
    #[doc(hidden)]
    pub fn from_object(engine: Py<PyAny>, model_info: ModelInfo) -> Self {
        Self { engine, model_info }
    }

    /// Run one engine step and return any `RequestOutput`s as native events.
    pub fn step(&self) -> Result<Vec<Event>, PyEngineError> {
        Python::with_gil(|py| {
            let bound = self.engine.bind(py);
            Self::step_locked(py, bound)
        })
    }

    /// GIL-already-held variant of [`step`].
    pub fn step_locked<'py>(
        _py: Python<'py>,
        bound: &Bound<'py, PyAny>,
    ) -> Result<Vec<Event>, PyEngineError> {
        let list = Self::step_raw(bound)?;
        Self::extract_events(&list, &EngineLabels::none())
    }

    /// Call `ASREngine.step()` and return the raw `RequestOutput` list without
    /// marshaling its fields.  Split out from [`step_locked`] so callers (the
    /// dispatcher) can time the GPU-bound step separately from the per-output
    /// PyO3 extraction in [`extract_events`].
    pub fn step_raw<'py>(bound: &Bound<'py, PyAny>) -> Result<Bound<'py, PyList>, PyEngineError> {
        let outputs = bound.call_method0("step")?;
        let list: Bound<'py, PyList> = outputs.downcast_into()?;
        Ok(list)
    }

    /// `ASREngine.dead_reason`: why the engine can never serve again, when its
    /// device has stopped running kernels.  `None` while it can, and for an
    /// engine object that has no such attribute.
    pub fn dead_reason_locked(bound: &Bound<'_, PyAny>) -> Option<String> {
        bound
            .getattr("dead_reason")
            .ok()
            .and_then(|x| x.extract::<Option<String>>().ok())
            .flatten()
    }

    /// `ASREngine.last_step_failed_everything`: the step just taken finished
    /// at least one request and failed every one of them for an engine reason.
    pub fn failed_everything_locked(bound: &Bound<'_, PyAny>) -> bool {
        bound
            .getattr("last_step_failed_everything")
            .ok()
            .and_then(|x| x.extract::<bool>().ok())
            .unwrap_or(false)
    }

    /// Whether the engine has a device check to run while idle.
    pub fn has_health_check(bound: &Bound<'_, PyAny>) -> bool {
        bound.hasattr("health_check").unwrap_or(false)
    }

    /// `ASREngine.health_check()`: one kernel on the engine's device.  Returns
    /// why the engine cannot serve, or `None`.  A check that itself raises says
    /// nothing about the device and is reported as passing, with a warning.
    pub fn health_check_locked(bound: &Bound<'_, PyAny>) -> Option<String> {
        match bound.call_method0("health_check") {
            Ok(v) => v.extract::<Option<String>>().ok().flatten(),
            Err(e) => {
                tracing::warn!("engine health check raised, ignoring it: {e}");
                None
            }
        }
    }

    /// Whether the engine takes [`Self::set_upstream_waiting_locked`]: one that
    /// predates it, or a test double, is served without it.
    pub fn reports_upstream_waiting(bound: &Bound<'_, PyAny>) -> bool {
        bound.hasattr("set_upstream_waiting").unwrap_or(false)
    }

    /// `ASREngine.set_upstream_waiting(n)`: requests the front-ends hold for
    /// this engine and have not submitted (see [`crate::intake`]).
    pub fn set_upstream_waiting_locked(
        bound: &Bound<'_, PyAny>,
        n: u32,
    ) -> Result<(), PyEngineError> {
        bound.call_method1("set_upstream_waiting", (n,))?;
        Ok(())
    }

    /// Drain `ASREngine.metrics_snapshot()` — the engine-scope metrics that
    /// only Python can see (batch widths, padding, stage host time, pool
    /// occupancy, device counters).
    ///
    /// Returns `None` rather than an error when the engine has no such method:
    /// an engine object predating this — or a test double — must still be
    /// serviceable, and losing observability is not a reason to fail a tick.
    /// The failure is logged once by the caller, not per tick.
    pub fn metrics_snapshot_locked(bound: &Bound<'_, PyAny>) -> Option<EngineSnapshot> {
        let snap = bound.call_method0("metrics_snapshot").ok()?;
        let dict: &Bound<'_, PyDict> = snap.downcast().ok()?;
        let get_f64 = |key: &str| -> HashMap<String, f64> {
            dict.get_item(key)
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
                .unwrap_or_default()
        };
        Some(EngineSnapshot {
            counters: get_f64("counters"),
            // Absent from an engine that predates keyed counters: empty, not an error.
            keyed_counters: dict
                .get_item("keyed_counters")
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
                .unwrap_or_default(),
            gauges: get_f64("gauges"),
            hist: dict
                .get_item("hist")
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
                .unwrap_or_default(),
            keyed_hist: dict
                .get_item("keyed_hist")
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
                .unwrap_or_default(),
        })
    }

    /// Marshal a `RequestOutput` list (from [`step_raw`]) into native events.
    /// This is the GIL-held per-output `getattr` + `Vec` materialization that
    /// runs on the dispatcher thread after each step.
    ///
    /// `labels` are the engine-scope labels for the one metric recorded here —
    /// a failed request, which is only attributable at the moment its
    /// `error_stage` is read off the output.
    pub fn extract_events(
        list: &Bound<'_, PyList>,
        labels: &EngineLabels,
    ) -> Result<Vec<Event>, PyEngineError> {
        let mut events = Vec::with_capacity(list.len());
        for item in list.iter() {
            let rid: String = item.getattr("request_id")?.extract()?;
            let text: String = item
                .getattr("text")
                .and_then(|x| x.extract())
                .unwrap_or_default();
            let finished: bool = item.getattr("finished")?.extract()?;
            let tokens: Vec<Vec<u32>> = item
                .getattr("tokens")
                .and_then(|x| x.extract::<Vec<Vec<u32>>>())
                .unwrap_or_default();
            let scores: Option<Vec<f32>> = item
                .getattr("scores")
                .ok()
                .and_then(|x| x.extract::<Option<Vec<f32>>>().ok())
                .unwrap_or(None);
            let audio_read_s: Option<f64> = item
                .getattr("audio_read")
                .ok()
                .and_then(|x| x.extract::<Option<f64>>().ok())
                .unwrap_or(None);
            let evt = if finished {
                let nbest_texts: Option<Vec<String>> = item
                    .getattr("nbest_texts")
                    .ok()
                    .and_then(|x| x.extract::<Option<Vec<String>>>().ok())
                    .unwrap_or(None);
                // Last-token end time from the engine's per-token timestamps
                // (families with alignments); None otherwise.  Indexed rather
                // than extracted: only the final pair is wanted, and a 30 s
                // utterance carries hundreds of them — marshalling the whole
                // list to read its tail is pure cost on this thread, which
                // holds the GIL for every request the engine finishes.
                let end_time_s: Option<f32> = item
                    .getattr("timestamps")
                    .ok()
                    .filter(|x| !x.is_none())
                    .and_then(|ts| ts.get_item(-1).ok())
                    .and_then(|last| last.extract::<(f32, f32)>().ok())
                    .map(|(_, end)| end);
                // `words` is a list of `WordTiming` dataclasses; read field by
                // field rather than via a serde bridge so an engine predating
                // the field (or a family that produced none) yields `None`
                // instead of failing the whole event extraction.
                let words: Option<Vec<WordTiming>> = item
                    .getattr("words")
                    .ok()
                    .filter(|x| !x.is_none())
                    .and_then(|list| extract_words(&list).ok());
                let confidence: Option<f32> = item
                    .getattr("confidence")
                    .ok()
                    .and_then(|x| x.extract::<Option<f32>>().ok())
                    .unwrap_or(None);
                let finish_reason: Option<String> = item
                    .getattr("finish_reason")
                    .ok()
                    .and_then(|x| x.extract::<Option<String>>().ok())
                    .unwrap_or(None);
                if finish_reason.as_deref() == Some("error") {
                    // `error_stage` says *which* stage failed (offline_forward,
                    // streaming_forward, prefill_oom, ...).  It rides alongside
                    // `finish_reason` rather than inside it so the wire keeps a
                    // stable two-value error vocabulary while the metric can
                    // still be broken down.  Absent on an older engine, hence
                    // the fallback rather than a hard extract.
                    let stage: String = item
                        .getattr("error_stage")
                        .ok()
                        .and_then(|x| x.extract::<Option<String>>().ok())
                        .flatten()
                        .unwrap_or_else(|| "unknown".to_string());
                    metrics::counter!(om::REQUESTS_FAILED, labels.with(om::label::STAGE, stage))
                        .increment(1);
                }
                let no_speech_prob: Option<f32> = item
                    .getattr("no_speech_prob")
                    .ok()
                    .and_then(|x| x.extract::<Option<f32>>().ok())
                    .unwrap_or(None);
                let endpoint_reason: Option<String> = item
                    .getattr("endpoint_reason")
                    .ok()
                    .and_then(|x| x.extract::<Option<String>>().ok())
                    .unwrap_or(None);
                let language: Option<String> = item
                    .getattr("language")
                    .ok()
                    .and_then(|x| x.extract::<Option<String>>().ok())
                    .unwrap_or(None);
                Event::Final {
                    request_id: rid,
                    text,
                    tokens,
                    scores,
                    nbest_texts,
                    end_time_s,
                    words,
                    confidence,
                    finish_reason,
                    speech_events: extract_speech_events(&item),
                    segments: extract_speech_segments(&item),
                    no_speech_prob,
                    language,
                    endpoint_reason,
                    audio_read_s,
                }
            } else {
                Event::Partial {
                    request_id: rid,
                    text,
                    tokens,
                    scores,
                    speech_events: extract_speech_events(&item),
                    audio_read_s,
                }
            };
            events.push(evt);
        }
        Ok(events)
    }
}

/// Marshal `RequestOutput.speech_events`, field by field.
///
/// Same discipline as [`extract_words`]: this runs on the GIL-holding dispatcher
/// thread, and an absent attribute (an engine predating the field, or VAD
/// switched off) must yield `None` rather than fail the whole extraction — one
/// missing field would otherwise cost every request in the tick.
fn extract_speech_events(item: &Bound<'_, PyAny>) -> Option<Vec<SpeechEvent>> {
    let list = item.getattr("speech_events").ok()?;
    if list.is_none() {
        return None;
    }
    let mut out = Vec::new();
    for entry in list.iter().ok()? {
        let entry = entry.ok()?;
        out.push(SpeechEvent {
            kind: entry.getattr("kind").ok()?.extract().ok()?,
            time: entry.getattr("time").ok()?.extract().ok()?,
        });
    }
    (!out.is_empty()).then_some(out)
}

/// Marshal `RequestOutput.segments`, field by field.
fn extract_speech_segments(item: &Bound<'_, PyAny>) -> Option<Vec<SpeechSegment>> {
    let list = item.getattr("segments").ok()?;
    if list.is_none() {
        return None;
    }
    let mut out = Vec::new();
    for entry in list.iter().ok()? {
        let entry = entry.ok()?;
        out.push(SpeechSegment {
            start: entry.getattr("start").ok()?.extract().ok()?,
            end: entry.getattr("end").ok()?.extract().ok()?,
            speech_prob: entry.getattr("speech_prob").ok()?.extract().unwrap_or(0.0),
        });
    }
    (!out.is_empty()).then_some(out)
}

/// Marshal `RequestOutput.words` — a list of `WordTiming` dataclasses.
///
/// Field-by-field rather than through a serialization bridge: this runs on the
/// GIL-holding dispatcher thread once per finished request, and a `json.dumps`
/// round trip there would cost more than the four `getattr`s it replaces.
fn extract_words(list: &Bound<'_, PyAny>) -> PyResult<Vec<WordTiming>> {
    let mut out = Vec::new();
    for w in list.iter()? {
        let w = w?;
        out.push(WordTiming {
            word: w.getattr("word")?.extract()?,
            start: w.getattr("start")?.extract()?,
            end: w.getattr("end")?.extract()?,
            confidence: w.getattr("confidence")?.extract().unwrap_or(0.0),
        });
    }
    Ok(out)
}

/// Build the Python-side `decoding` kwargs dict from [`DecodingParams`].
/// Returns `Ok(None)` when there are no params (or all fields are unset) so
/// callers skip the kwarg and the engine sees `decoding=None` — the fast
/// path stays allocation-free.
fn decoding_params_dict<'py>(
    py: Python<'py>,
    params: Option<&DecodingParams>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let p = match params {
        Some(p) if !p.is_empty() => p,
        _ => return Ok(None),
    };
    // Keys come from `DecodingParams::OPTION_KEYS`, the single source of truth
    // on this side, so a field added to the struct cannot quietly miss the dict
    // (`option_keys_cover_every_field` in oasr-wire enforces the match, and
    // `assert_decoding_option_keys_match` enforces it against Python).
    let d = PyDict::new_bound(py);
    for key in DecodingParams::OPTION_KEYS {
        match *key {
            "n_best" => {
                if let Some(v) = p.n_best {
                    d.set_item(key, v)?;
                }
            }
            "max_new_tokens" => {
                if let Some(v) = p.max_new_tokens {
                    d.set_item(key, v)?;
                }
            }
            "temperature" => {
                if let Some(v) = p.temperature {
                    d.set_item(key, v)?;
                }
            }
            "top_k" => {
                if let Some(v) = p.top_k {
                    d.set_item(key, v)?;
                }
            }
            "top_p" => {
                if let Some(v) = p.top_p {
                    d.set_item(key, v)?;
                }
            }
            "prompt" => {
                if let Some(v) = &p.prompt {
                    d.set_item(key, v.as_str())?;
                }
            }
            "task" => {
                if let Some(v) = &p.task {
                    d.set_item(key, v.as_str())?;
                }
            }
            "language" => {
                if let Some(v) = &p.language {
                    d.set_item(key, v.as_str())?;
                }
            }
            "word_timestamps" => {
                if let Some(v) = p.word_timestamps {
                    d.set_item(key, v)?;
                }
            }
            "single_utterance" => {
                if let Some(v) = p.single_utterance {
                    d.set_item(key, v)?;
                }
            }
            "vad_events" => {
                if let Some(v) = p.vad_events {
                    d.set_item(key, v)?;
                }
            }
            "endpoint_silence_ms" => {
                if let Some(v) = p.endpoint_silence_ms {
                    d.set_item(key, v)?;
                }
            }
            other => {
                return Err(PyRuntimeError::new_err(format!(
                    "DecodingParams::OPTION_KEYS names {other:?} but \
                     decoding_params_dict has no arm for it"
                )))
            }
        }
    }
    Ok(Some(d))
}

/// Cross-check the per-request option table against Python, once, at startup.
///
/// A field added on only one side would otherwise be accepted and ignored.
/// Checking once turns silent drift into a startup error naming the mismatched keys.
pub fn assert_decoding_option_keys_match(py: Python<'_>) -> PyResult<()> {
    let request_mod = py.import_bound("oasr.engine.request")?;
    let options = request_mod.getattr("DecodingOptions")?;
    options.call_method1(
        "assert_matches_wire_keys",
        (DecodingParams::OPTION_KEYS.to_vec(),),
    )?;
    Ok(())
}

/// Set while [`pinned_audio_buffer`] is seeing errors, so a run of them is
/// logged once.  Only the log level reads it: every request still asks.
static PINNED_AUDIO_FAILING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The engine's page-locked buffer for `n` samples, or `None` for heap audio.
///
/// Asked of this engine, for this request, every time:
///
/// - `None` from the engine is it declining *this* request: a CPU device, a
///   request past a pinned-audio cap, or an allocation that failed.
/// - An engine without the method (an older one, or a stand-in) has no pinned
///   buffers.
/// - Any other error costs this request the pinned path and nothing more.
///
/// Any error used to latch a process-wide flag, so one failure moved every
/// later request, on every engine worker, to heap audio until the process
/// restarted: 1.13-1.19x of the offline path, given up for good.
fn pinned_audio_buffer<'py>(engine: &Bound<'py, PyAny>, n: usize) -> Option<Bound<'py, PyAny>> {
    use std::sync::atomic::Ordering;

    if n == 0 {
        return None;
    }
    let py = engine.py();
    let name = pyo3::intern!(py, "new_audio_buffer");
    match engine.call_method1(name, (n,)) {
        Ok(buf) => {
            if PINNED_AUDIO_FAILING.swap(false, Ordering::Relaxed) {
                tracing::info!("engine pinned audio buffers answer again");
            }
            (!buf.is_none()).then_some(buf)
        }
        Err(e)
            if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(py)
                && !engine.hasattr(name).unwrap_or(true) =>
        {
            None
        }
        Err(e) => {
            if PINNED_AUDIO_FAILING.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %e, "new_audio_buffer failed; this request uses heap audio");
            } else {
                tracing::warn!(
                    error = %e,
                    "new_audio_buffer failed; this request uses heap audio, and later ones ask again"
                );
            }
            None
        }
    }
}

/// Materialise one offline request's PCM payload into the buffer the engine
/// will DMA from.
///
/// Prefer an engine-owned pinned tensor so collate can transfer it directly.
/// Return that tensor, not a storage re-wrap, so its allocator tracks in-flight
/// copies. Fall back to a plain array when pinned buffers are unavailable.
fn offline_audio_to_py<'py>(
    py: Python<'py>,
    engine: &Bound<'py, PyAny>,
    audio: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let n = audio.len() / std::mem::size_of::<f32>();
    if let Some(buf) = pinned_audio_buffer(engine, n) {
        // `numpy()` shares the tensor's storage and keeps it alive through the
        // array's `base`, so this writes the pinned pages themselves rather
        // than a copy of them.
        let view = buf.call_method0("numpy")?;
        let arr: &Bound<'py, PyArray1<f32>> = view.downcast()?;
        fill_f32_array(arr, audio)?;
        return Ok(buf);
    }
    Ok(audio_bytes_to_numpy(py, audio)?.into_any())
}

/// Where one offline payload lands, without copying it yet: the object to hand
/// the engine and a pointer to its `n` f32 elements.
///
/// The same preference as [`offline_audio_to_py`] -- an engine-owned pinned
/// tensor (returned as the tensor, so its allocator tracks in-flight copies),
/// else a fresh numpy array -- split from the copy so a batch can allocate
/// every destination under the GIL and then fill them off it
/// ([`CopyInFlight`]).
fn offline_audio_dest<'py>(
    py: Python<'py>,
    engine: &Bound<'py, PyAny>,
    n: usize,
) -> PyResult<(Bound<'py, PyAny>, *mut f32)> {
    if let Some(buf) = pinned_audio_buffer(engine, n) {
        let view = buf.call_method0("numpy")?;
        let arr: &Bound<'py, PyArray1<f32>> = view.downcast()?;
        let dst = contiguous_f32_ptr(arr, n)?;
        return Ok((buf, dst));
    }
    // SAFETY: uninitialized only until the batch's `CopyInFlight` writes all `n`
    // elements, which finishes before the array is handed to Python; f32 has no
    // drop glue.
    let arr = unsafe { PyArray1::<f32>::new_bound(py, n, false) };
    let dst = contiguous_f32_ptr(&arr, n)?;
    Ok((arr.into_any(), dst))
}

/// The data pointer of a 1-D f32 array that must hold exactly `n` contiguous
/// elements -- the invariant the parallel copy relies on, checked rather than
/// assumed for the same reason [`fill_f32_array`] checks it.
fn contiguous_f32_ptr(arr: &Bound<'_, PyArray1<f32>>, n: usize) -> PyResult<*mut f32> {
    // SAFETY: only the length and the base pointer are read here; the slice is
    // dropped before the pointer is used.
    let slice = unsafe { arr.as_slice_mut() }
        .map_err(|e| PyRuntimeError::new_err(format!("audio array is not contiguous: {e}")))?;
    if slice.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "audio buffer holds {} samples, payload has {n}",
            slice.len()
        )));
    }
    Ok(slice.as_mut_ptr())
}

/// Decode raw little-endian f32 audio bytes into a writable numpy array on
/// the Python heap.  Mirrors the worker's `np.frombuffer(payload, ...).copy()`
/// fallback — the engine concatenates this with `audio_tail` and needs a
/// writable buffer.
fn audio_bytes_to_numpy<'py>(py: Python<'py>, audio: &[u8]) -> PyResult<Bound<'py, PyArray1<f32>>> {
    // The payload is contiguous little-endian f32 (already produced by the
    // front-end / `oasr-asr`).  Fill a freshly-allocated numpy array with a
    // single bulk memcpy into its (f32-aligned) backing store, instead of the
    // old per-element `from_le_bytes` decode + second copy through a Vec —
    // that loop dominated the dispatcher's per-tick admit cost on offline
    // batches.  x86 is little-endian, so the source byte layout matches the
    // destination; ragged tail bytes (len % 4 != 0) are dropped, mirroring
    // `np.frombuffer`.
    let n = audio.len() / std::mem::size_of::<f32>();
    // SAFETY: the array is left uninitialized only until `fill_f32_array` fills
    // every one of its `n * 4` bytes.  `f32` has no drop glue, so the early
    // return on the (unreachable) contiguity error frees it safely too.
    let arr = unsafe { PyArray1::<f32>::new_bound(py, n, false) };
    fill_f32_array(&arr, audio)?;
    Ok(arr)
}

/// Bulk-copy `audio` (contiguous little-endian f32) into `arr`, which must hold
/// exactly `audio.len() / 4` elements.
///
/// x86 is little-endian, so the source byte layout matches the destination and
/// this is one memcpy — the per-element `from_le_bytes` decode it replaced
/// dominated the dispatcher's per-tick admit cost on offline batches.  Ragged
/// tail bytes (`len % 4 != 0`) are dropped, mirroring `np.frombuffer`.
fn fill_f32_array(arr: &Bound<'_, PyArray1<f32>>, audio: &[u8]) -> PyResult<()> {
    let elem = std::mem::size_of::<f32>();
    let n = audio.len() / elem;
    // Contiguity is an invariant of both callers' arrays (a fresh 1-D numpy
    // allocation, and a 1-D torch tensor's `numpy()` view), but it comes back
    // as a `Result` and this runs on the **dispatcher's OS thread** — the one
    // thread that owns the GIL and the engine.  An `expect` here would unwind,
    // drop the command receiver, and kill the single GPU worker for the life of
    // the process (every later submit failing `WorkerDown`) without crashing
    // the process or logging a cause: a silent one-way failure.  Propagating
    // turns a violated invariant into one failed request.
    // SAFETY: the caller has just created the array (or taken the sole view of
    // a freshly allocated tensor); the slice is dropped before either escapes.
    let dst = unsafe { arr.as_slice_mut() }
        .map_err(|e| PyRuntimeError::new_err(format!("audio array is not contiguous: {e}")))?;
    if dst.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "audio buffer holds {} samples, payload has {n}",
            dst.len()
        )));
    }
    // SAFETY: `dst` is `n` contiguous, f32-aligned elements; `audio` is a
    // distinct allocation of at least `n * elem` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(audio.as_ptr(), dst.as_mut_ptr().cast::<u8>(), n * elem);
    }
    Ok(())
}

fn collect_model_info(
    _py: Python<'_>,
    cfg: &Bound<'_, PyAny>,
    engine: &Bound<'_, PyAny>,
) -> PyResult<ModelInfo> {
    /// `obj.attr` as `T`, or the type's default when absent / not convertible.
    fn attr_or_default<T: Default + for<'p> pyo3::FromPyObject<'p>>(
        obj: &Bound<'_, PyAny>,
        name: &str,
    ) -> T {
        obj.getattr(name)
            .ok()
            .and_then(|x| x.extract::<T>().ok())
            .unwrap_or_default()
    }

    let vocab_size = match cfg.getattr("_model_config") {
        Ok(mc) if !mc.is_none() => mc
            .getattr("vocab_size")
            .ok()
            .and_then(|x| x.extract::<u32>().ok()),
        _ => None,
    };

    Ok(ModelInfo {
        ckpt_dir: attr_or_default(cfg, "ckpt_dir"),
        device: attr_or_default(cfg, "device"),
        dtype: cfg.getattr("dtype").ok().map(|x| format!("{x}")),
        chunk_size: attr_or_default(cfg, "chunk_size"),
        max_batch_size: attr_or_default(cfg, "max_batch_size"),
        decoder_type: attr_or_default(cfg, "decoder_type"),
        vocab_size,
        // Read the *resolved* mode / family off the engine, not the config: the
        // engine validates `decode_method` against the checkpoint's capabilities
        // and rejects offline-only families in streaming mode, so it is the
        // authority on what this process can actually serve.
        service_mode: attr_or_default(engine, "service_mode"),
        decode_method: attr_or_default(engine, "decode_method"),
        capabilities: attr_or_default(engine, "capabilities"),
        // Also engine-authoritative: `feature_config` is materialized from the
        // checkpoint's `FeatureSpec` during construction unless the caller pinned
        // one, so the CLI/JSON config is not a reliable source.
        sample_rate: attr_or_default(engine, "sample_rate"),
        // The served scheme(s), read off the engine: the checkpoint's own spec
        // is authoritative, so the `--quantization` flag alone would miss it.
        quantization: attr_or_default(engine, "quantization"),
        // What the decode family, as configured, can be asked per request.
        request_options: attr_or_default(engine, "request_options"),
        word_timings: attr_or_default(engine, "word_timing_modes"),
        vad_mode: cfg
            .getattr("vad")
            .ok()
            .and_then(|vad| attr_or_default(&vad, "mode")),
        // Settled by the size the cache pool came out at, often derived from
        // the free VRAM.
        max_stream_seconds: attr_or_default(engine, "max_stream_seconds"),
    })
}

// Engine-level errors thrown by the Python side surface as Event::Error via
// the dispatcher; this helper lets the dispatcher convert a PyEngineError on
// admission into an Event so the client sees a real BUSY / INTERNAL code
// instead of a hard channel close.
pub fn engine_error_event(rid: &str, err: &PyEngineError) -> Event {
    Event::Error {
        request_id: rid.to_owned(),
        code: ErrorCode::Internal,
        message: format!("{err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stand-in engines for the pinned-audio offer.  Pure Python: the offer
    /// itself needs no numpy, so these run where `cargo test` has none.
    const ENGINES: &str = r#"
class Flaky:
    """Fails its first `failures` offers, the way cudaHostAlloc running out
    fails one allocation and not the next."""

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def new_audio_buffer(self, n):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("CUDA error: out of memory")
        return ("pinned", n)


class Declining:
    def __init__(self):
        self.calls = 0

    def new_audio_buffer(self, n):
        self.calls += 1
        return None


class WithoutBuffers:
    pass
"#;

    fn engine<'py>(
        py: Python<'py>,
        class: &str,
        args: impl IntoPy<Py<pyo3::types::PyTuple>>,
    ) -> Bound<'py, PyAny> {
        let module = PyModule::from_code_bound(py, ENGINES, "engines.py", "engines")
            .expect("the stand-in engines do not compile");
        module.getattr(class).unwrap().call1(args).unwrap()
    }

    fn calls(engine: &Bound<'_, PyAny>) -> u32 {
        engine.getattr("calls").unwrap().extract().unwrap()
    }

    /// One failed allocation used to latch pinned audio off for the life of
    /// the process.
    #[test]
    fn a_failed_offer_costs_only_its_own_request() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let flaky = engine(py, "Flaky", (1,));
            assert!(pinned_audio_buffer(&flaky, 16_000).is_none());
            let buf = pinned_audio_buffer(&flaky, 16_000).expect("not asked again");
            assert_eq!(
                buf.extract::<(String, usize)>().unwrap(),
                ("pinned".to_string(), 16_000)
            );
            assert_eq!(calls(&flaky), 2);
        });
    }

    /// The latch was process-wide, so one worker's failure took the pinned
    /// path from every engine in the process.
    #[test]
    fn one_engine_failing_leaves_the_others_their_buffers() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let failing = engine(py, "Flaky", (u32::MAX,));
            let healthy = engine(py, "Flaky", (0,));
            assert!(pinned_audio_buffer(&failing, 16_000).is_none());
            assert!(pinned_audio_buffer(&healthy, 16_000).is_some());
            assert!(pinned_audio_buffer(&failing, 16_000).is_none());
            assert_eq!(calls(&failing), 2, "a failing engine is still asked");
        });
    }

    /// The answers that mean heap audio without anything having failed.
    #[test]
    fn a_decline_or_an_engine_without_buffers_means_heap_audio() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let declining = engine(py, "Declining", ());
            assert!(pinned_audio_buffer(&declining, 16_000).is_none());
            assert!(pinned_audio_buffer(&declining, 16_000).is_none());
            assert_eq!(calls(&declining), 2, "a decline is per request");
            assert!(pinned_audio_buffer(&declining, 0).is_none());
            assert_eq!(calls(&declining), 2, "an empty payload is not offered");
            let old = engine(py, "WithoutBuffers", ());
            assert!(pinned_audio_buffer(&old, 16_000).is_none());
        });
    }

    /// A stand-in for the bulk admission: hands out buffers the way the engine
    /// does (a "tensor" written through its `numpy()` view, or `None` for heap
    /// audio) and records the bytes each spec carries at the moment it is
    /// admitted.
    const RECORDER: &str = r#"
import numpy as np


class Pinned:
    def __init__(self, n):
        self.arr = np.empty(n, dtype=np.float32)

    def numpy(self):
        return self.arr


class Recorder:
    def __init__(self, pinned):
        self.pinned = pinned
        self.seen = []

    def new_audio_buffer(self, n):
        return Pinned(n) if self.pinned else None

    def add_requests_batch_checked(self, specs):
        for s in specs:
            a = s.get("audio")
            if isinstance(a, Pinned):
                a = a.numpy()
            self.seen.append(None if a is None else a.tobytes())
        return [{"request_id": s["request_id"]} for s in specs]
"#;

    /// Every payload reaches the engine whole, in its own buffer, by the time
    /// the engine is called -- with the copy spread over helpers and joined off
    /// the GIL, which a batch of several MiB takes.
    #[test]
    fn a_batch_reaches_the_engine_copied_whole() {
        pyo3::prepare_freethreaded_python();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()
            .unwrap();
        let _rt = rt.enter();
        // Lengths that cut chunks mid-payload, plus a ragged tail the engine
        // never sees (`len % 4`), around a streaming open.
        let lens = [(3 << 20) + 6, 4, 0, 700_001 * 4, (1 << 20) + 2, 8 << 20];
        let payloads: Vec<Bytes> = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                (0..n)
                    .map(|k| (k * 13 + i) as u8)
                    .collect::<Vec<u8>>()
                    .into()
            })
            .collect();
        let mut specs: Vec<AdmitSpec> = payloads
            .iter()
            .enumerate()
            .map(|(i, audio)| AdmitSpec::Offline {
                rid: format!("r{i}"),
                audio: audio.clone(),
                sample_rate: 16_000,
                priority: 0,
                decoding: None,
            })
            .collect();
        specs.insert(
            2,
            AdmitSpec::Streaming {
                rid: "s".into(),
                sample_rate: 16_000,
                priority: 0,
                decoding: None,
            },
        );
        let mut want: Vec<Option<Vec<u8>>> = payloads
            .iter()
            .map(|p| Some(p[..p.len() / 4 * 4].to_vec()))
            .collect();
        want.insert(2, None);

        Python::with_gil(|py| {
            if py.import_bound("numpy").is_err() {
                eprintln!("skipped: numpy is not importable from this interpreter");
                return;
            }
            let module = PyModule::from_code_bound(py, RECORDER, "recorder.py", "recorder")
                .expect("the recorder does not compile");
            for pinned in [true, false] {
                let engine = module
                    .getattr("Recorder")
                    .unwrap()
                    .call1((pinned,))
                    .unwrap();
                let errors = PyEngine::add_requests_batch_locked(py, &engine, &specs).unwrap();
                assert!(errors.iter().all(Option::is_none));
                let seen: Vec<Option<Vec<u8>>> = engine.getattr("seen").unwrap().extract().unwrap();
                assert_eq!(seen.len(), want.len());
                for (i, (got, exp)) in seen.iter().zip(&want).enumerate() {
                    assert!(got == exp, "spec {i} (pinned={pinned}) arrived altered");
                }
            }
        });
    }
}
