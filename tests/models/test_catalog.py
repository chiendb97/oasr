# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The model catalogue, the resolver that reads it, and the provenance a bundle records.

A Hub repository id worked as a checkpoint and that was all: the whole
repository came down at whatever its default branch held, and a mistyped path
was sent to the Hub as a repository id.  ``oasr/models/catalog.py`` names the
checkpoints OASR is tested with; these tests hold its claims to the code and to
the pins CI downloads by.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import assets
import pytest
from helpers import REPO_ROOT

from oasr.models import catalog, loaders


def _modal_assets():
    """``ci/modal_assets.py``, which is a script directory and not a package."""
    spec = importlib.util.spec_from_file_location(
        "modal_assets_under_test", REPO_ROOT / "ci" / "modal_assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    # ``@dataclass`` resolves annotations through ``sys.modules``.
    import sys

    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


class TestTheCatalogueIsWellFormed:
    def test_names_are_unique_lower_case_and_not_repository_ids(self):
        names = [e.name for e in catalog.available()]
        assert len(set(names)) == len(names)
        for name in names:
            assert name == name.lower() and "/" not in name, name
            assert catalog.looks_like_repo_id(name), name  # no path could be mistaken for it

    def test_every_entry_is_pinned_to_a_commit(self):
        """A branch moves.  ``main`` here would make "tested" mean nothing."""
        for entry in catalog.available():
            assert re.fullmatch(r"[0-9a-f]{40}", entry.revision), entry.name

    def test_every_entry_lists_the_files_it_reads(self):
        for entry in catalog.available():
            assert entry.files and "*" not in entry.files, entry.name
            assert entry.size_mib > 0

    def test_what_an_entry_claims_is_something_the_engine_has(self):
        from oasr.engine.decode.base import _REGISTRY
        from oasr.models.registry import get_model_entry

        families = {cls.decode_type for cls in _REGISTRY.values()}
        for entry in catalog.available():
            assert entry.decode and set(entry.decode) <= families, entry.name
            assert entry.modes and set(entry.modes) <= {"offline", "streaming"}, entry.name
            if entry.architecture is not None:
                get_model_entry(entry.architecture)  # raises on an unknown key
            if entry.asset is not None:
                assert entry.asset in assets.ASSETS, (entry.name, entry.asset)

    def test_it_is_found_by_name_and_by_repository_in_any_case(self):
        entry = catalog.find("whisper-tiny")
        assert entry is not None and entry.repo == "openai/whisper-tiny"
        assert catalog.find("OpenAI/Whisper-Tiny") is entry
        assert catalog.find(" Whisper-Tiny ") is entry
        assert catalog.find("openai/whisper-small") is None

    def test_the_pins_are_the_ones_ci_downloads(self):
        """Two lists of pins would drift, and the catalogue would then name a
        revision nothing ran.  Every entry CI fetches, it fetches at this commit
        and with at least these files."""
        sources = {s.repo: s for s in _modal_assets().SOURCES.values() if s.repo}
        checked = 0
        for entry in catalog.available():
            source = sources.get(entry.repo)
            if source is None:
                continue
            checked += 1
            assert source.revision == entry.revision, entry.name
            assert source.env == entry.asset, entry.name
            assert set(entry.files) <= set(source.allow), entry.name
        assert checked == len(catalog.available()), "an entry CI does not fetch is not tested"


class TestWhatIsAPathAndWhatIsARepository:
    @pytest.mark.parametrize(
        "text",
        ["./models/whisper", "/srv/models/whisper", "~/whisper", "a/b/c", "..", "x y", ""],
    )
    def test_a_path_is_not_a_repository_id(self, text):
        assert not catalog.looks_like_repo_id(text)

    @pytest.mark.parametrize("text", ["final.pt", "model.safetensors", "parakeet.nemo", "a/b.onnx"])
    def test_a_file_name_is_not_a_repository_id(self, text):
        assert not catalog.looks_like_repo_id(text)

    @pytest.mark.parametrize("text", ["openai/whisper-tiny", "whisper-tiny", "Org_1/model.v2-x"])
    def test_a_repository_id_is_one(self, text):
        assert catalog.looks_like_repo_id(text)


@pytest.fixture
def hub(monkeypatch):
    """``snapshot_download`` replaced: records each call, downloads nothing."""
    import huggingface_hub

    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        if kwargs["repo_id"] == "nobody/nothing":
            from huggingface_hub.errors import RepositoryNotFoundError

            # Built without its HTTP response, which only a real request has.
            missing = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
            Exception.__init__(missing, "404 Client Error: Repository Not Found")
            raise missing
        commit = kwargs["revision"] or "f" * 40
        return f"/hub/models--{kwargs['repo_id'].replace('/', '--')}/snapshots/{commit}"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return calls


class TestResolvingACheckpoint:
    def test_a_directory_that_exists_is_used_as_it_is(self, tmp_path, hub):
        got = loaders.resolve_checkpoint(tmp_path)
        assert got.local_dir == str(tmp_path) and got.entry is None and hub == []
        assert got.provenance() == {"directory": tmp_path.name}

    def test_a_catalogue_name_is_fetched_at_its_pin_with_its_files(self, hub):
        entry = catalog.find("whisper-tiny")
        got = loaders.resolve_checkpoint("whisper-tiny")
        assert hub == [
            {
                "repo_id": "openai/whisper-tiny",
                "revision": entry.revision,
                "cache_dir": None,
                "allow_patterns": list(entry.files),
            }
        ]
        assert got.entry is entry and got.revision == entry.revision
        assert got.provenance() == {
            "name": "whisper-tiny",
            "repo": "openai/whisper-tiny",
            "revision": entry.revision,
            "license": "apache-2.0",
        }

    def test_a_listed_repository_id_gets_the_pin_too(self, hub):
        """The whole repository at its default branch is what it used to get:
        Nemotron's includes a 2.3 GiB archive the engine does not read."""
        entry = catalog.find("nemotron-asr-streaming-0.6b")
        loaders.resolve_checkpoint(entry.repo)
        assert hub[0]["revision"] == entry.revision
        assert hub[0]["allow_patterns"] == ["*.json", "model.safetensors"]

    def test_the_callers_revision_and_patterns_win(self, hub):
        loaders.resolve_checkpoint("whisper-tiny", revision="main", allow_patterns=["*"])
        assert hub[0]["revision"] == "main" and hub[0]["allow_patterns"] == ["*"]

    def test_another_repository_is_downloaded_as_it_always_was(self, hub):
        got = loaders.resolve_checkpoint("someone/some-model")
        assert hub[0]["repo_id"] == "someone/some-model"
        assert hub[0]["revision"] is None and hub[0]["allow_patterns"] is None
        assert got.provenance() == {
            "repo": "someone/some-model",
            "revision": "f" * 40,
            "license": None,
        }

    @pytest.mark.parametrize(
        "text", ["./nope/whisper", "/no/such/dir", "~/no-such-oasr-dir", "a/b/c"]
    )
    def test_a_path_that_does_not_exist_never_reaches_the_hub(self, text, hub):
        """It used to be sent there as a repository id: a directory name on
        this machine, told to a third party, answered "repository not found"."""
        with pytest.raises(FileNotFoundError, match="no such checkpoint directory"):
            loaders.resolve_checkpoint(text)
        assert hub == []

    def test_a_mistyped_relative_path_is_recognised_by_its_first_component(
        self, tmp_path, monkeypatch, hub
    ):
        """``models/whispr`` has the shape of ``owner/name``.  With a ``models``
        directory right here, it is a typo."""
        (tmp_path / "models").mkdir()
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError, match="no such checkpoint directory"):
            loaders.resolve_checkpoint("models/whispr")
        assert hub == []

    def test_a_file_is_not_a_checkpoint(self, tmp_path, hub):
        weights = tmp_path / "final.pt"
        weights.write_bytes(b"")
        with pytest.raises(NotADirectoryError, match="is a file"):
            loaders.resolve_checkpoint(weights)
        assert hub == []

    def test_a_repository_the_hub_does_not_have_says_what_was_tried(self, hub):
        with pytest.raises(FileNotFoundError, match="not a name in the catalogue"):
            loaders.resolve_checkpoint("nobody/nothing")

    def test_a_snapshot_in_the_hub_cache_knows_where_it_came_from(self, tmp_path, hub):
        entry = catalog.find("whisper-tiny")
        snapshot = tmp_path / "models--openai--whisper-tiny" / "snapshots" / entry.revision
        snapshot.mkdir(parents=True)
        got = loaders.resolve_checkpoint(snapshot)
        assert hub == [] and got.entry is entry and got.revision == entry.revision

    def test_the_catalogue_supplies_an_architecture_the_directory_cannot_state(self, hub):
        """An icefall pruned-RNNT release sniffs as its CTC sibling."""
        got = loaders.resolve_checkpoint("zipformer-transducer-librispeech")
        assert loaders._architecture_for(got, None) == "transducer"
        assert loaders._architecture_for(got, "zipformer") == "zipformer"
        assert loaders._architecture_for(loaders.resolve_checkpoint("whisper-tiny"), None) is None


class TestTheCommand:
    def test_models_available_lists_every_entry(self, capsys):
        from oasr.cli import main

        assert main(["models", "--available"]) == 0
        printed = capsys.readouterr().out
        for entry in catalog.available():
            assert entry.name in printed and entry.revision[:12] in printed
        assert "licence: not stated" in printed

    def test_models_available_as_json_is_the_catalogue(self, capsys):
        from oasr.cli import main

        assert main(["models", "--available", "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)
        assert [row["name"] for row in listed] == [e.name for e in catalog.available()]
        assert listed[0]["revision"] == catalog.available()[0].revision

    def test_pull_prints_the_directory_and_asks_for_the_pin(self, capsys, hub, tmp_path):
        from oasr.cli import main

        assert main(["pull", "whisper-tiny", "--to", str(tmp_path / "w")]) == 0
        out = capsys.readouterr()
        assert out.out.strip().endswith(catalog.find("whisper-tiny").revision)
        assert hub[0]["local_dir"] == str(tmp_path / "w")
        assert hub[0]["allow_patterns"] == ["*.json", "*.txt", "model.safetensors"]

    def test_pull_all_files_and_a_revision_are_the_callers_choice(self, capsys, hub):
        from oasr.cli import main

        assert main(["pull", "whisper-tiny", "--all-files", "--revision", "main"]) == 0
        assert hub[0]["allow_patterns"] == ["*"] and hub[0]["revision"] == "main"

    def test_pull_of_a_path_that_is_not_there_fails_without_asking(self, capsys, hub):
        from oasr.cli import main

        assert main(["pull", "./no/such/thing"]) == 2
        assert "no such checkpoint directory" in capsys.readouterr().err and hub == []


class TestProvenance:
    """``oasr_config.json`` says what a bundle was converted from, and by which OASR."""

    def test_the_section_names_the_writer_and_the_source(self):
        import oasr
        from oasr.checkpoints.native import provenance_section

        source = {"repo": "openai/whisper-tiny", "revision": "1" * 40, "license": "apache-2.0"}
        assert provenance_section(source) == {"oasr_version": oasr.__version__, "source": source}
        # Nothing known: still the version that wrote it.
        assert provenance_section(None) == {"oasr_version": oasr.__version__}

    def test_a_bundle_converted_again_keeps_its_first_source(self):
        from types import SimpleNamespace

        from oasr.checkpoints.convert import source_of

        first = {"repo": "openai/whisper-tiny", "revision": "1" * 40, "license": "apache-2.0"}
        native = SimpleNamespace(provenance={"oasr_version": "0.0.1", "source": first})
        here = loaders.ResolvedCheckpoint("/somewhere/else/bundle")
        assert source_of(native, here) == first
        # A bundle that says nothing is described by where it was read from.
        assert source_of(SimpleNamespace(provenance=None), here) == {"directory": "bundle"}

    @pytest.mark.requires_assets("WHISPER_CKPT")
    def test_a_converted_bundle_records_it_and_loads_with_it(self, tmp_path):
        import oasr
        from oasr.checkpoints.convert import convert_to_native
        from oasr.checkpoints.native import load_native, read_native_config

        source = assets.require("WHISPER_CKPT")
        bundle = convert_to_native(source, str(tmp_path / "native"))
        recorded = read_native_config(bundle)["provenance"]
        assert recorded["oasr_version"] == oasr.__version__
        # The directory's name, never its path: the bundle travels.
        assert recorded["source"].get("directory", Path(source).name) == Path(source).name
        assert str(Path(source).parent) not in json.dumps(recorded)
        assert load_native(bundle).provenance == recorded

        again = convert_to_native(str(bundle), str(tmp_path / "again"))
        assert read_native_config(again)["provenance"]["source"] == recorded["source"]


@pytest.mark.cuda
class TestEveryEntryThatIsHereTranscribes:
    """Each catalogue entry whose checkpoint is on this machine is loaded as the
    catalogue says to load it, in a mode it claims, and transcribes speech."""

    @pytest.mark.parametrize("name", [e.name for e in catalog.available() if e.asset])
    def test_it_loads_as_listed_and_transcribes(self, name):
        import soundfile as sf
        import torch

        from oasr.engine import ASREngine, EngineConfig

        entry = catalog.find(name)
        if entry.size_mib > 8000:
            pytest.skip("the 7B speech LLM has its own suite; loading it here takes minutes")
        ckpt = assets.require(entry.asset)
        audio, rate = sf.read(str(assets.require_wavs(1)[0]), dtype="float32")
        engine = ASREngine(
            EngineConfig(
                ckpt_dir=ckpt,
                architecture=entry.architecture,
                decode_method=entry.decode[0],
                service_mode="offline",
                max_batch_size=2,
            )
        )
        try:
            assert engine.service_mode == "offline" and "offline" in entry.modes
            assert entry.decode[0] in engine.capabilities
            rid = engine.add_request(torch.from_numpy(audio), streaming=False)
            out = next(o for o in engine.run() if o.request_id == rid)
        finally:
            engine.shutdown()
        if entry.languages.startswith("Mandarin"):
            assert out.finished  # English speech to a Mandarin model: it runs, that is all
        else:
            assert "printing" in out.text.lower(), (name, out.text)
