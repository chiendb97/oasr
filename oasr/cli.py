# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The ``oasr`` command line.

    oasr transcribe meeting.mp3                     # against a running server
    oasr transcribe meeting.mp3 --ckpt-dir ./ckpt   # in-process, no server
    oasr translate  entretien.m4a --language fr
    oasr models
    oasr serve --ckpt-dir ./ckpt
    oasr convert /path/to/wenet /path/to/native

Two transcription paths, because the two audiences want different things: an
evaluator wants ``oasr transcribe file.mp3`` to work against a server they just
started, and a scripter wants the engine in-process with no server at all.
``--ckpt-dir`` selects the second; everything else uses the first.

``serve`` and ``convert`` forward to the existing entry points so there is one
command to learn rather than three.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from oasr.client import DEFAULT_BASE_URL, OASRClient, OASRClientError, Transcription

#: Response formats the server renders.
RESPONSE_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")


class _InputError(Exception):
    """A mistake in what the command was given: :func:`main` prints it, without a traceback.

    Raised for what a wrong input is known to raise and for nothing wider, so
    that a defect still ends in its traceback.
    """


def _add_common_transcribe_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("audio", nargs="+", help="audio file(s); any container the server decodes")
    p.add_argument(
        "--url",
        default=DEFAULT_BASE_URL,
        help=f"oasr-server base URL (default: {DEFAULT_BASE_URL})",
    )
    p.add_argument(
        "--ckpt-dir",
        help="transcribe in-process with this checkpoint instead of calling a server",
    )
    p.add_argument("--model", help="model name to request (servers with --served-model-name)")
    p.add_argument("--language", help='source language, e.g. "en" or "fr-FR"')
    p.add_argument(
        "--prompt",
        help="text to condition on: spellings and names for Whisper, the instruction "
        "for a speech LLM; refused by a model that cannot take one",
    )
    p.add_argument("--temperature", type=float, help="0 = greedy (default)")
    p.add_argument(
        "--response-format",
        default="text",
        choices=RESPONSE_FORMATS,
        help="how to print the result (default: text); `srt` and `vtt` need a server",
    )
    p.add_argument(
        "--timestamp-granularity",
        action="append",
        dest="timestamp_granularities",
        choices=("segment", "word"),
        help=(
            "request timestamps (repeatable); needs --response-format "
            "verbose_json, and `segment` needs a server.  A decode family that "
            "cannot align rejects the request rather than answering without them"
        ),
    )
    p.add_argument("-o", "--output", help="write to this file instead of stdout")
    p.add_argument("--timeout", type=float, default=300.0, help="request timeout in seconds")
    p.add_argument(
        "--device",
        default="cuda",
        help="device for --ckpt-dir transcription (default: cuda)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oasr",
        description="OASR — high-performance ASR inference and serving.",
    )
    from oasr import __version__

    parser.add_argument("--version", action="version", version=f"oasr-server {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("transcribe", help="transcribe audio")
    _add_common_transcribe_args(p)
    p.set_defaults(func=lambda a: _cmd_transcribe(a, task="transcribe"))

    p = sub.add_parser("translate", help="translate speech to English (Whisper-family models)")
    _add_common_transcribe_args(p)
    p.set_defaults(func=lambda a: _cmd_transcribe(a, task="translate"))

    p = sub.add_parser(
        "models",
        help="list the models a server is serving, or (--available) the tested checkpoints",
    )
    p.add_argument("--url", default=DEFAULT_BASE_URL)
    p.add_argument(
        "--available",
        action="store_true",
        help="list the catalogue instead: the checkpoints OASR is tested with, by the "
        "name `oasr pull` and `--ckpt-dir` take",
    )
    p.add_argument("--json", action="store_true", help="with --available: one JSON document")
    p.set_defaults(func=_cmd_models)

    p = sub.add_parser(
        "pull",
        help="download a checkpoint: the files the engine reads, at the tested revision",
        description="Download a checkpoint from the catalogue (`oasr models --available`) at "
        "its pinned revision, fetching only the files the engine reads, and print where it "
        "is.  A Hub repository id that is not in the catalogue is downloaded whole.",
    )
    p.add_argument("name", help="a catalogue name, or a Hub repository id (owner/name)")
    p.add_argument(
        "--to",
        metavar="DIR",
        default=None,
        help="download into DIR instead of the Hugging Face cache",
    )
    p.add_argument(
        "--revision",
        default=None,
        help="a commit, tag or branch instead of the catalogue's pin (untested by definition)",
    )
    p.add_argument(
        "--all-files",
        action="store_true",
        help="the whole repository, not only the files the engine reads",
    )
    p.set_defaults(func=_cmd_pull)

    p = sub.add_parser(
        "serve",
        help="run the HTTP + gRPC server (all flags are forwarded to oasr-server)",
        add_help=False,
    )
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser(
        "convert",
        help="convert a checkpoint to the native OASR format",
        add_help=False,
    )
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser(
        "tune",
        help="census, build and inspect the kernel tuning database (see `oasr tune -h`)",
        add_help=False,
    )
    p.set_defaults(func=_cmd_tune)

    p = sub.add_parser(
        "quantize",
        help="quantize a checkpoint and write it in the native format (see `oasr quantize -h`)",
        add_help=False,
    )
    p.set_defaults(func=_cmd_quantize)

    p = sub.add_parser(
        "doctor",
        help="check that this machine can run the engine, and say what is missing",
        add_help=False,
    )
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("jit", help="manage the JIT kernel cache (see `oasr jit -h`)")
    jit = p.add_subparsers(dest="jit_command", required=True)
    q = jit.add_parser(
        "prune",
        help="remove cache keys nothing has used for --unused-days",
        description=(
            "Remove the compiled-kernel cache keys (OASR_JIT_DIR, default "
            "~/.cache/oasr/jit) that no process has loaded for --unused-days. Each "
            "module keeps its --keep most recently used keys whatever their age. "
            "Run it when no OASR process is starting up."
        ),
    )
    q.add_argument(
        "--unused-days", type=float, default=30.0, help="age threshold in days (default: 30)"
    )
    q.add_argument(
        "--keep", type=int, default=1, help="keys kept per module regardless of age (default: 1)"
    )
    q.add_argument(
        "--dry-run", action="store_true", help="list what would be removed and remove nothing"
    )
    q.set_defaults(func=_cmd_jit_prune)
    q = jit.add_parser(
        "status",
        help="where each kernel module would be loaded from: precompiled, cached, or compiled",
        description=(
            "List the kernel modules a server loads on this device and where each one "
            "would come from: a precompiled provider (OASR_AOT_DIR, the package, an "
            "installed oasr.jit_cache package), the JIT cache, or a compile on first use. "
            "Nothing is compiled or loaded."
        ),
    )
    q.add_argument(
        "--portable",
        action="store_true",
        help="list the portable (multi-architecture) modules instead of the pinned ones",
    )
    q.add_argument(
        "--require-prebuilt",
        action="store_true",
        help="exit 1 if any module would have to be compiled: what OASR_DISABLE_JIT=1 needs",
    )
    q.add_argument("--json", action="store_true", help="print the list as JSON")
    q.set_defaults(func=_cmd_jit_status)
    return parser


# ---------------------------------------------------------------------------
# transcribe / translate
# ---------------------------------------------------------------------------


def _render(result: Transcription, response_format: str) -> str:
    """The bytes to print for one result."""
    if response_format in ("text", "srt", "vtt"):
        return result.text
    if response_format == "json":
        return json.dumps({"text": result.text}, ensure_ascii=False)
    payload = result.raw or {"text": result.text}
    if result.words and "words" not in payload:
        # The in-process path builds its own payload; the server already
        # includes `words` in a verbose_json body, and overwriting it would
        # drop fields this dataclass does not model.
        payload = {**payload, "words": result.words}
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _refused_with_ckpt_dir(args: argparse.Namespace) -> Optional[str]:
    """Why an in-process run cannot give what *args* asks for; ``None`` if it can.

    The front-end cuts the segments and writes the subtitles, not the engine, and
    only ``verbose_json`` has a place for word times.  All three used to be
    dropped: plain text in their place, exit 0.
    """
    use_a_server = (
        "or start a server and leave out --ckpt-dir:\n"
        "  oasr serve --ckpt-dir <dir> --service-mode offline"
    )
    granularities = args.timestamp_granularities or ()
    if "segment" in granularities:
        return (
            "--timestamp-granularity segment is not available with --ckpt-dir: "
            f"a server cuts the segments.\nAsk for `word` instead, {use_a_server}"
        )
    if granularities and args.response_format != "verbose_json":
        # Before the subtitles: a server refuses this pair as well.
        return "--timestamp-granularity word needs --response-format verbose_json"
    if args.response_format in ("srt", "vtt"):
        return (
            f"--response-format {args.response_format} is not available with --ckpt-dir: "
            "a server writes the subtitles.\n"
            f"Ask for `text`, `json` or `verbose_json` instead, {use_a_server}"
        )
    return None


def _cmd_transcribe(args: argparse.Namespace, *, task: str) -> int:
    args.task = task
    if args.ckpt_dir:
        # Before the checkpoint is loaded, which takes much longer than the answer.
        refused = _refused_with_ckpt_dir(args)
        if refused:
            print(f"error: {refused}", file=sys.stderr)
            return 2
        results = _transcribe_locally(args)
    else:
        results = _transcribe_remotely(args, task=task)

    rendered = "\n".join(_render(r, args.response_format) for r in results)
    if args.output:
        try:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            raise _InputError(f"could not write {args.output}: {exc.strerror or exc}") from exc
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(rendered)
    # An in-process request the engine failed comes back as an output with
    # finish_reason="error" and empty text; printed as a transcript and exit 0,
    # a failure looked like silence.  (A server's failure is a 500 and raises.)
    failed = [a for a, r in zip(args.audio, results, strict=True) if r.finish_reason == "error"]
    if failed:
        print(
            f"error: {len(failed)} of {len(results)} file(s) failed to transcribe "
            f"({', '.join(failed)}); the engine's error is logged above",
            file=sys.stderr,
        )
        return 1
    return 0


def _check_audio(paths: Sequence[str]) -> None:
    """Refuse a file that cannot be opened before a checkpoint is loaded or a server asked."""
    for path in paths:
        try:
            if not Path(path).is_fifo():  # a pipe can be read only once
                with open(path, "rb"):
                    pass
        except OSError as exc:
            raise _InputError(f"could not read {path}: {exc.strerror or exc}") from exc


def _check_device(name: str) -> None:
    """Refuse a ``--device`` this machine does not have before the checkpoint is loaded."""
    import torch

    try:
        device = torch.device(name)
    except RuntimeError:
        device = None
    if device is None or device.type not in ("cuda", "cpu"):
        raise _InputError(f"--device {name}: expected cuda, cuda:<n> or cpu")
    gpus = torch.cuda.device_count()
    if device.type == "cuda" and (device.index or 0) >= gpus:
        have = f"this machine has {gpus}" if gpus else "`oasr doctor` says why"
        raise _InputError(f"--device {name}: no such GPU is available ({have})")


def _transcribe_remotely(args: argparse.Namespace, *, task: str) -> List[Transcription]:
    _check_audio(args.audio)
    client = OASRClient(args.url, model=args.model, timeout=args.timeout)
    call = client.translate if task == "translate" else client.transcribe
    out: List[Transcription] = []
    for path in args.audio:
        out.append(
            call(
                path,
                language=args.language,
                prompt=args.prompt,
                response_format=args.response_format,
                temperature=args.temperature,
                timestamp_granularities=args.timestamp_granularities,
            )
        )
    return out


def _transcribe_locally(args: argparse.Namespace) -> List[Transcription]:
    """Build an in-process engine and run the files through it.

    This is the path the README's Python API describes and that no example
    demonstrated; having it behind one command is also what makes
    ``pip install oasr-server && oasr transcribe audio.mp3 --ckpt-dir ...`` a complete
    story on a machine with a GPU and no server.
    """
    _check_audio(args.audio)
    _check_device(args.device)

    from oasr._logging import configure_cli_logging
    from oasr.engine import ASREngine, DecodingOptions, EngineConfig

    configure_cli_logging()
    cfg = EngineConfig(ckpt_dir=args.ckpt_dir, service_mode="offline", device=args.device)
    try:
        engine = ASREngine(cfg)
    except (OSError, ValueError) as exc:
        # The first line says what is wrong with the checkpoint; the rest is background.
        reason = str(exc).partition("\n")[0]
        raise _InputError(f"could not load {args.ckpt_dir}: {reason}") from exc
    try:
        # `EngineConfig.__post_init__` always materializes a feature config, and
        # `ASREngine` then resolves it against the checkpoint's FeatureSpec — so
        # by here this is the rate the engine will actually accept.
        assert cfg.feature_config is not None
        sample_rate = cfg.feature_config.sample_rate
        audios = [_load_audio(p, sample_rate) for p in args.audio]
        want_words = "word" in (args.timestamp_granularities or ())
        try:
            decoding = None
            if (
                args.language
                or args.temperature
                or args.prompt
                or args.task != "transcribe"
                or want_words
            ):
                decoding = DecodingOptions(
                    task=args.task if args.task != "transcribe" else None,
                    language=(args.language or "").split("-")[0].lower() or None,
                    temperature=args.temperature or 0.0,
                    prompt=args.prompt or None,
                    word_timestamps=want_words,
                )
            outputs = engine.transcribe_outputs(audios, streaming=False, decoding=decoding)
        except ValueError as exc:
            # An option out of range, or one this model cannot act on.  A request
            # that fails after its admission comes back as an output instead.
            raise _InputError(str(exc)) from exc
        return [
            Transcription(
                text=o.text,
                request_id=o.request_id,
                finish_reason=o.finish_reason,
                words=[
                    {
                        "word": w.word,
                        "start": w.start,
                        "end": w.end,
                        "confidence": w.confidence,
                    }
                    for w in (o.words or ())
                ],
                raw={"text": o.text},
            )
            for o in outputs
        ]
    finally:
        del engine


def _load_audio(path: str, sample_rate: int):
    """Load one file as a mono waveform at ``sample_rate``.

    Uses ``soundfile`` and ``soxr`` (the ``audio`` extra): soundfile reads every
    container the server does, and soxr resamples when the rates differ --
    submitting at the wrong rate is the failure mode C2 was about, so it is
    never skipped silently.  (It was torchaudio, whose last release does not
    load against torch 2.12.)
    """
    try:
        import numpy as np
        import soundfile as sf
        import soxr
        import torch
    except ImportError as exc:  # pragma: no cover - optional dep
        raise SystemExit(
            "in-process transcription needs the audio extra: " 'pip install "oasr-server[audio]"'
        ) from exc

    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise _InputError(f"could not read {path}: {exc.error_string}") from exc
    mono = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
    if sr != sample_rate:
        mono = soxr.resample(mono, sr, sample_rate, quality="HQ")
    return torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))


# ---------------------------------------------------------------------------
# models / serve / convert
# ---------------------------------------------------------------------------


def _print_catalog(as_json: bool) -> int:
    """The catalogue, as a table or as JSON."""
    from dataclasses import asdict

    from oasr.models import catalog

    entries = catalog.available()
    if as_json:
        print(json.dumps([asdict(e) for e in entries], indent=2))
        return 0
    width = max(len(e.name) for e in entries)
    for e in entries:
        size = f"{e.size_mib / 1024:.1f} GiB" if e.size_mib >= 1024 else f"{e.size_mib} MiB"
        print(f"{e.name:<{width}}  {e.family}")
        print(f"{'':<{width}}  {' + '.join(e.modes)} · {e.languages} · {size}")
        print(f"{'':<{width}}  {e.repo}@{e.revision[:12]} · licence: {e.license or 'not stated'}")
        if e.note:
            print(f"{'':<{width}}  {e.note}")
    print(
        "\nServe one with `oasr-server --ckpt-dir <name>`; `oasr pull <name>` downloads it first."
    )
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    """Download a checkpoint and print the directory it is in."""
    from oasr.models.loaders import resolve_checkpoint

    try:
        resolved = resolve_checkpoint(
            args.name,
            revision=args.revision,
            # Every file: a pattern that matches all of them, over the catalogue's list.
            allow_patterns=["*"] if args.all_files else None,
            local_dir=args.to,
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"oasr pull: {exc}", file=sys.stderr)
        return 2
    if resolved.entry is not None and args.revision is None and not args.all_files:
        print(
            f"{resolved.entry.name}: {resolved.repo}@{(resolved.revision or '')[:12]}",
            file=sys.stderr,
        )
    print(resolved.local_dir)
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    if args.available:
        return _print_catalog(args.json)
    for model in OASRClient(args.url).models():
        info = model.get("info") or {}
        detail = ", ".join(
            f"{k}={info[k]}"
            for k in ("decode_method", "service_mode", "device", "dtype", "sample_rate")
            if info.get(k) is not None
        )
        print(f"{model.get('id')}  {detail}" if detail else str(model.get("id")))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Forward every remaining argument to the Rust server entry point."""
    from oasr._server_cli import main as serve_main

    sys.argv = ["oasr-server", *args.rest]
    # Both entry points signal failure by raising / SystemExit, never by a code.
    serve_main()
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    from oasr.checkpoints.convert import main as convert_main

    sys.argv = ["oasr-convert", *args.rest]
    convert_main()
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    from oasr.tune.cli import main as tune_main

    return tune_main(args.rest)


def _cmd_quantize(args: argparse.Namespace) -> int:
    from oasr.quantization.cli import main as quantize_main

    return quantize_main(args.rest)


def _cmd_doctor(args: argparse.Namespace) -> int:
    from oasr.doctor import main as doctor_main

    return doctor_main(args.rest)


def _cmd_jit_prune(args: argparse.Namespace) -> int:
    from oasr.jit.core import prune_cache

    report = prune_cache(unused_days=args.unused_days, keep=args.keep, dry_run=args.dry_run)
    gib = float(2**30)
    if args.dry_run:
        for path, size, age in report.removed:
            print(f"would remove {path}  ({size / gib:.2f} GiB, unused {age:.0f} days)")
    for path in report.in_use:
        print(f"kept {path}: a build holds its lock")
    verb = "would remove" if args.dry_run else "removed"
    print(
        f"{report.root}: {report.keys} keys, {report.total_bytes / gib:.2f} GiB; "
        f"{verb} {len(report.removed)} keys, {report.freed_bytes / gib:.2f} GiB"
    )
    return 0


def _cmd_jit_status(args: argparse.Namespace) -> int:
    from oasr.aot import generate_jit_specs
    from oasr.jit import artifacts
    from oasr.jit.core import _headers_digest
    from oasr.jit.cubin_loader import is_complete_shared_object

    headers = _headers_digest()
    rows = []
    specs = list(generate_jit_specs(portable=args.portable))
    cute_note = None
    if not args.portable:
        # The CuTe-DSL kernels this machine knows of: the recurrent table and
        # whatever its cache has recorded.  A device that cannot compile them
        # still loads the ones a provider or the cache holds.
        from oasr.aot import cute_dsl_unavailable, gen_cute_dsl_specs

        cute_note = cute_dsl_unavailable()
        try:
            specs += gen_cute_dsl_specs()
        except Exception as exc:  # noqa: BLE001 - a report, not a requirement
            cute_note = cute_note or f"{type(exc).__name__}: {exc}"
    for spec in specs:
        module, misses = spec.aot_module(headers)
        if module is not None:
            source, where = "precompiled", str(module.path)
        elif is_complete_shared_object(spec._get_lib_path(headers)):
            source, where = "cached", str(spec._get_lib_path(headers))
        else:
            source, where = "compile", "; ".join(misses)
        # What serves in its place where compiling is forbidden: a portable
        # module for the families that have one (oasr.jit.fallback).
        stand_in = None
        if source == "compile" and spec.mode == "pinned":
            from oasr.jit import fallback

            stand_in = fallback.stand_in_available(spec.name)
        rows.append(
            {
                "module": spec.name,
                "kind": spec.mode,
                "source": source,
                "where": where,
                "gencode": list(spec.gencode_targets()),
                "stand_in": list(stand_in) if stand_in else None,
            }
        )
    # A CuTe-DSL kernel that is missing is not a refusal: its lane steps aside
    # for the next one (oasr.jit.fallback).  --require-prebuilt is about the
    # modules nothing else can stand in for.
    compiles = [r["module"] for r in rows if r["source"] == "compile" and r["kind"] != "cute_dsl"]
    if args.json:
        found = [
            {"label": p.label, "dir": str(p.root), "origin": p.origin, "modules": len(p.modules)}
            for p in artifacts.providers()
        ]
        print(json.dumps({"providers": found, "modules": rows, "cute_dsl": cute_note}, indent=1))
    else:
        for p in artifacts.providers():
            print(f"provider {p.label}: {len(p.modules)} modules in {p.root} (from {p.origin})")
        for r in rows:
            print(f"{r['module']:<34} {r['source']:<11} {r['where']}")
            if r["stand_in"]:
                print(f"{'':<34} {'stand-in':<11} {r['stand_in'][0]} at {r['stand_in'][1]}")
        counts = {k: sum(r["source"] == k for r in rows) for k in ("precompiled", "cached")}
        to_compile = sum(r["source"] == "compile" for r in rows)
        print(
            f"{len(rows)} modules: {counts['precompiled']} precompiled, {counts['cached']} cached, "
            f"{to_compile} to compile on first use"
        )
        stood_in = sum(bool(r["stand_in"]) for r in rows)
        if stood_in:
            print(
                f"{stood_in} of those have a portable stand-in loaded in their place when "
                "OASR_DISABLE_JIT forbids compiling"
            )
        if cute_note:
            print(f"CuTe-DSL kernels cannot be compiled here: {cute_note}")
    return 1 if args.require_prebuilt and compiles else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    # `serve` and `convert` are pass-throughs: parse only the subcommand name
    # and hand the rest over untouched, so their own `--help` and flags work.
    if argv and argv[0] in ("serve", "convert", "tune", "quantize", "doctor"):
        args = argparse.Namespace(rest=argv[1:])
        if argv[0] == "doctor":
            return _cmd_doctor(args)
        if argv[0] == "tune":
            return _cmd_tune(args)
        if argv[0] == "quantize":
            return _cmd_quantize(args)
        return _cmd_serve(args) if argv[0] == "serve" else _cmd_convert(args)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except _InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OASRClientError as exc:
        hint = ""
        if exc.status is None:
            hint = (
                "\nIs a server running? Start one with:\n"
                "  oasr serve --ckpt-dir <dir> --service-mode offline\n"
                "or transcribe in-process with --ckpt-dir."
            )
        print(f"error: {exc}{hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
