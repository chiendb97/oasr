# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end accuracy regression gate.

Every other test in this repo compares tensors.  That is necessary and it is
not sufficient: a parity oracle feeds identical features to both sides, so a
bug in *how audio becomes features* cancels on both and the suite stays green.
The ``audio_scale`` defect did exactly that — it shipped, survived the whole
parity suite, and was caught only when somebody exported one more env var and
read a transcript.  This file is the check that would have caught it on the
first run: an empty transcript is 100% WER and a dropped leading token is a
visible delta.

Recorded rates live in ``ci/wer-reference.json``; a measured rate above
``recorded + tolerance`` fails.  Re-record deliberately, in the same commit as
the change that moves it, with the reason in the commit message — a reference
quietly bumped to make CI green is worse than no reference.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import assets
import pytest
import torch
from helpers import REPO_ROOT

from oasr.testing.accuracy import describe_failures, load_audio, load_manifest, transcribe
from oasr.testing.wer import compute, normalizer

REFERENCE_PATH = REPO_ROOT / "ci" / "wer-reference.json"
REFERENCE = json.loads(REFERENCE_PATH.read_text())
ENTRIES = REFERENCE["entries"]

#: What a ``by_sm_family`` override may re-record: the rate, its counts and
#: where it was measured.  Never the configuration or the denominator, which
#: would make it a different row.
_SM_OVERRIDABLE = frozenset(
    {
        "error_rate_pct",
        "substitutions",
        "deletions",
        "insertions",
        "recorded_on",
        "recorded_gpu",
        "_comment",
    }
)


def _recorded_here(spec: dict, sm: Optional[int] = None) -> dict:
    """The row as recorded for this GPU's SM family: its override, else the row.

    A rate can depend on the architecture with nothing wrong: a bf16 LLM breaks
    near-ties in its logits differently on GPUs whose kernels differ.  A row
    whose rate on one family sits outside the tolerance of the shared one
    records that family's rate under ``by_sm_family`` (``"sm90": {...}``);
    every other family keeps the shared rate.  Keyed by the *family*, as every
    per-SM table is, so an sm_121 device reads an ``sm120`` override.
    """
    overrides = spec.get("by_sm_family")
    if not overrides:
        return spec
    from oasr.jit.core import _get_target_sm, sm_family

    sm = _get_target_sm() if sm is None else sm
    here = overrides.get(f"sm{sm_family(sm // 10, sm % 10)}")
    return {**spec, **here} if here else spec


def _manifest_path() -> Path:
    return REPO_ROOT / REFERENCE["manifest"]


#: ``(source checkpoint, recipe)`` -> the quantized checkpoint built for it, so a
#: recipe shared by an offline and a streaming row is calibrated once per session.
_QUANTIZED: dict = {}


def _quantized_checkpoint(src: str, recipe: dict, tmp_path_factory) -> str:
    """``oasr quantize`` *src* with an entry's ``quantize_recipe``, once per session.

    The recipe names its calibration data as an asset (``calib_asset``), gated
    like every other one; calibration is deterministic (sorted, strided
    selection, TF32 off), so the checkpoint — and the rate — is reproducible.
    """
    key = json.dumps([src, recipe], sort_keys=True)
    if key not in _QUANTIZED:
        from oasr.quantization.export import quantize_checkpoint

        calib = assets.require(recipe["calib_asset"])
        dst = tmp_path_factory.mktemp("quantized")
        quantize_checkpoint(
            src,
            str(dst),
            recipe=recipe["recipe"],
            calib_manifest=str(Path(calib) / "manifest.jsonl"),
            calib_utterances=int(recipe.get("calib_utterances", 128)),
            algorithm_options=recipe.get("options"),
            # A model whose fp32 master does not fit the GPU (a 7B LM) calibrates
            # a reduced-precision twin; the recipe names it, so the row reproduces.
            calibration_dtype=recipe.get("calib_dtype"),
            # Which layer kinds (``oasr quantize --module-types``): convolutions too.
            module_types=recipe.get("module_types"),
        )
        _QUANTIZED[key] = str(dst)
    return _QUANTIZED[key]


class TestManifest:
    """The manifest itself, without a GPU or a checkpoint."""

    def test_parses_and_has_the_recorded_length(self):
        entries = load_manifest(_manifest_path(), check_audio=False)
        assert len(entries) == REFERENCE["utterances"]
        assert all(e.uid and e.text.strip() for e in entries)

    def test_reference_units_match_the_manifest(self):
        """Pins the *reference side* of every recorded rate.

        A WER is `errors / ref_units`.  If the manifest changes — utterances
        added, text renormalized — every recorded rate silently refers to a
        different denominator and the gate compares numbers that were never
        comparable.  Checking the denominator here means that shows up as a
        failure in this file rather than as a mysterious pass elsewhere.
        """
        entries = load_manifest(_manifest_path(), check_audio=False)
        norm = normalizer("english")
        ref_units = sum(len(norm(e.text).split()) for e in entries)
        expected = {e["ref_units"] for e in ENTRIES}
        assert expected == {ref_units}, (
            f"manifest now has {ref_units} reference words but ci/wer-reference.json "
            f"records {expected}; re-record the rates rather than editing the count"
        )

    def test_no_bracketed_spans_survive(self):
        """The English normalizer *deletes* `(...)` and `[...]`.

        In LJSpeech the parenthetical is read aloud, so leaving brackets in the
        manifest drops those words from the reference while the hypothesis keeps
        them — scoring a correct transcription as a run of insertions.  That was
        ~40 spurious insertions per model and +0.85 WER before it was found.
        `bench_accuracy.py --build-manifest` unwraps them; this keeps it that way.
        """
        entries = load_manifest(_manifest_path(), check_audio=False)
        offenders = [e.uid for e in entries if set("()[]") & set(e.text)]
        assert not offenders, (
            f"{len(offenders)} manifest entries contain brackets, e.g. {offenders[:3]}; "
            "rebuild with `bench_accuracy.py --build-manifest` (it unwraps them)"
        )


class TestPerFamilyRates:
    """``by_sm_family`` overrides, without a GPU or a checkpoint."""

    def test_an_override_re_records_only_the_rate(self):
        """Its keys are SM families, and it moves a rate that its own counts add up to."""
        from oasr.jit.core import sm_family

        for e in ENTRIES:
            for fam, row in (e.get("by_sm_family") or {}).items():
                where = f"{e['key']}[{fam}]"
                m = re.fullmatch(r"sm(\d+)", fam)
                assert m, f"{where}: an override is keyed by SM family, like 'sm90'"
                sm = int(m.group(1))
                assert sm_family(sm // 10, sm % 10) == sm, (
                    f"{where}: sm{sm} is not a family (it runs sm{sm_family(sm // 10, sm % 10)}'s "
                    "kernels), so no device would ever read this override"
                )
                extra = set(row) - _SM_OVERRIDABLE
                assert not extra, f"{where} overrides {sorted(extra)}; only the rate may differ"
                errors = row["substitutions"] + row["deletions"] + row["insertions"]
                assert round(100 * errors / e["ref_units"], 2) == row["error_rate_pct"], (
                    f"{where}: {errors} errors / {e['ref_units']} words is not the "
                    f"recorded {row['error_rate_pct']}%"
                )

    def test_a_device_reads_its_familys_override_and_only_that(self):
        spec = {"error_rate_pct": 5.0, "by_sm_family": {"sm120": {"error_rate_pct": 6.0}}}
        assert _recorded_here(spec, sm=120)["error_rate_pct"] == 6.0
        assert _recorded_here(spec, sm=121)["error_rate_pct"] == 6.0, "sm_121 runs sm_120"
        assert _recorded_here(spec, sm=90)["error_rate_pct"] == 5.0
        assert _recorded_here({"error_rate_pct": 5.0}, sm=120)["error_rate_pct"] == 5.0


def _unservable_here(spec) -> Optional[str]:
    """Why this GPU cannot run the row's format at all, or ``None``.

    Asked of the code, not recorded in the row: an fp8 weight scheme needs the
    fp8 GEMM lane (fp8 tensor cores, sm89+), an fp8 KV cache the C++ attention
    lane.  Neither is a missing asset or a defect -- the engine refuses such a
    configuration by name at construction -- so the row is skipped with the reason.
    """
    import oasr.jit.scaled_mm as jsm
    from oasr.jit.core import _get_target_sm
    from oasr.quantization.recipes import get_recipe
    from oasr.quantization.spec import get_scheme

    sm = _get_target_sm()
    quant = dict(spec.get("quantization") or {})
    scheme = quant.get("scheme")
    if spec.get("quantize_recipe"):
        scheme = get_recipe(spec["quantize_recipe"]["recipe"]).scheme
    if scheme and get_scheme(scheme).weights.type == "float" and not jsm.lane_available(sm, "fp8"):
        return f"{scheme} needs fp8 tensor cores (sm89+); this GPU is sm{sm}"
    if quant.get("kv_cache") == "fp8_e4m3":
        from oasr.jit.fmha import SUPPORTED_SM

        if sm not in SUPPORTED_SM:
            return f"an fp8 KV cache needs the C++ attention lane ({SUPPORTED_SM}), not sm{sm}"
    return None


@pytest.mark.cuda
@pytest.mark.parametrize("spec", ENTRIES, ids=[e["key"] for e in ENTRIES])
def test_wer_has_not_regressed(spec, device, tmp_path_factory):
    """Measure the manifest and compare against the recorded rate."""
    assets.require(spec["asset"], REFERENCE["audio_asset"])
    # A decoding graph is an asset of its own, gated like the checkpoint: run
    # without it, a ``ctc_wfst`` row would otherwise measure prefix beam search.
    fst_dir = assets.require(spec["fst_asset"]) if spec.get("fst_asset") else None
    reason = _unservable_here(spec)
    if reason is not None:
        pytest.skip(reason)
    ckpt = assets.resolve(spec["asset"])
    # A quantized row measures a checkpoint ``oasr quantize`` writes from the
    # asset, built here rather than stored, so it always reflects the current
    # calibration and SmoothQuant code.
    if spec.get("quantize_recipe"):
        ckpt = _quantized_checkpoint(ckpt, spec["quantize_recipe"], tmp_path_factory)
    audio_root = Path(assets.resolve(REFERENCE["audio_asset"]))

    from oasr.engine import ASREngine, EngineConfig

    entries = load_manifest(_manifest_path(), audio_root)
    # ``service_mode`` defaults to offline, which is what every entry recorded
    # before streaming was gated.  An entry that names ``"streaming"`` measures the
    # chunk-by-chunk path instead — the same manifest and the same denominator, so
    # the two rates are directly comparable, which is the point: a streaming
    # regression that a parity test cannot see (a cache that resets, a flush that
    # truncates) shows up here as deletions.
    mode = spec.get("service_mode", "offline")
    cfg_kwargs = {
        "ckpt_dir": ckpt,
        "service_mode": mode,
        "dtype": getattr(torch, spec["dtype"]),
        "max_batch_size": spec["max_batch_size"],
    }
    # ``load_architecture`` is the *loader* selector, distinct from
    # ``architecture`` above, which is only the human label in the failure
    # message.  Set it for an explicit-only converter: an icefall pruned-RNNT dir
    # sniffs as ``zipformer``, so without it this entry would silently measure a
    # different branch of the same checkpoint.
    if spec.get("load_architecture"):
        cfg_kwargs["architecture"] = spec["load_architecture"]
    if spec.get("checkpoint_name"):
        cfg_kwargs["checkpoint_name"] = spec["checkpoint_name"]
    if spec["decode_method"]:
        cfg_kwargs["decode_method"] = spec["decode_method"]
    # Per-family knobs, pinned by the entry rather than inherited from whatever
    # the family currently defaults to.  A recorded rate is only comparable to a
    # later run under the *same* decode configuration, and for a speech-LLM the
    # prompt is part of that configuration: change it and the model answers a
    # different question, which is a WER delta with no defect behind it.
    if spec.get("decode_options"):
        cfg_kwargs["decode_options"] = dict(spec["decode_options"])
    if spec.get("chunk_size"):
        cfg_kwargs["chunk_size"] = spec["chunk_size"]
    # The CTC search implementation (``ctc_wfst``) and its graph, named by the
    # entry so a row pins the decoder it recorded.
    if spec.get("decoder_type"):
        cfg_kwargs["decoder_type"] = spec["decoder_type"]
    if fst_dir is not None:
        cfg_kwargs["fst_path"] = str(Path(fst_dir) / spec.get("fst_name", "HLG.pt"))
    # Online quantization of a full-precision checkpoint.  Forwarded explicitly:
    # an unforwarded key would leave the row silently measuring fp16.
    if spec.get("quantization"):
        cfg_kwargs["quantization"] = dict(spec["quantization"])
    # The packed offline forward, where the row names it.
    if spec.get("enable_sequence_packing"):
        cfg_kwargs["enable_sequence_packing"] = True

    engine = ASREngine(EngineConfig(**cfg_kwargs))
    if spec.get("enable_sequence_packing"):
        # A GPU whose attention kernel takes no window serves the padded forward:
        # the row would measure that under the packed name.  Anywhere else a
        # packed row that does not pack is a routing bug, not a skip.
        runner = engine._model_runner
        if not runner._model.encoder.supports_packing:
            pytest.skip(f"{spec['key']}: this GPU has no kernel for the packed forward")
        assert runner.packs_offline, f"{spec['key']} measured a padded forward"
    quant = dict(spec.get("quantization") or {})
    if quant.get("scheme") or spec.get("quantize_recipe"):
        assert engine.quantization_info() is not None, f"{spec['key']} measured an fp model"
    # ``quantization_info`` names a requested KV-cache format; the strategy that
    # stores the cache is what proves it is served, so ask it.
    if quant.get("kv_cache"):
        served = getattr(engine._output_processor.strategy, "kv_cache_format", None)
        assert served == quant["kv_cache"], f"{spec['key']} measured a {served!r} KV cache"
    try:
        waves, _ = load_audio(entries, engine.sample_rate)
        hyps, _, failures = transcribe(
            engine, waves, spec["max_batch_size"], streaming=mode == "streaming"
        )
    finally:
        del engine
        torch.cuda.empty_cache()

    # A request the engine rejected (an OOM micro-batch, a prefill that could not
    # reserve its KV) has no transcript.  Scored as an empty one it reads as a
    # WER regression -- or, with a few rows, passes inside the tolerance.
    assert not failures, (
        f"{spec['key']}: {describe_failures(failures, len(entries))} at max_batch_size="
        f"{spec['max_batch_size']}; that is a serving failure, not an error rate"
    )

    result = compute(
        [e.text for e in entries],
        hyps,
        unit="word" if spec["metric"] == "wer" else "char",
        normalizer=normalizer(spec["normalizer"]),
        uids=[e.uid for e in entries],
    )

    # Denominator first: a mismatch means the comparison itself is invalid, and
    # saying so beats reporting a rate against the wrong reference length.
    assert result.counts.ref_len == spec["ref_units"], (
        f"{spec['key']}: reference length changed "
        f"({result.counts.ref_len} vs recorded {spec['ref_units']})"
    )

    recorded = _recorded_here(spec)
    ceiling = recorded["error_rate_pct"] + REFERENCE["tolerance_pct"]
    recorded_gpu = recorded.get("recorded_gpu", REFERENCE["recorded_gpu"])
    # An entry may override the re-record command: the top-level one is the
    # plain offline invocation, and a row that needed flags to be measured at
    # all (a dtype the checkpoint declares, a pinned prompt) would otherwise
    # print a command that reproduces a different number.
    recorded_with = spec.get("recorded_with", REFERENCE["recorded_with"])
    detail = "\n".join("  " + line for line in result.worst(5))
    assert result.percent <= ceiling, (
        f"{spec['key']} ({spec['architecture']}) regressed: "
        f"{result.percent:.2f}% > {ceiling:.2f}% "
        f"(recorded {recorded['error_rate_pct']:.2f}% on {recorded_gpu} "
        f"+ {REFERENCE['tolerance_pct']} tolerance)\n"
        f"{result.summary()}\n"
        f"worst utterances:\n{detail}\n"
        f"If this is a deliberate accuracy change, re-record with:\n"
        f"  {recorded_with.replace('$ASSET', str(ckpt))}"
    )
