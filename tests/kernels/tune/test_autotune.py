# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the autotuning public API (``oasr.tune``).

The internal cache/profiler/kernel-config layout was consolidated into
``oasr.tune.autotuner`` in commit 55a327e, so these tests only exercise
what is re-exported from ``oasr.tune.__init__``.
"""

import json
import re
import threading
from unittest.mock import MagicMock, patch

import pytest
import torch
from helpers import REPO_ROOT

from oasr.jit.core import _SM_FAMILY
from oasr.tune import (
    AutoTuner,
    AutoTunerStatistics,
    BackendEntry,
    BackendRegistry,
    OpKey,
    ProfileKey,
    Tactic,
    TuneResult,
    _global_registry,
    autotune,
    get_tuner,
    is_tuning_enabled,
)

# =========================================================================
# Tactic
# =========================================================================


class TestTactic:
    def test_serialization_roundtrip(self):
        t = Tactic("cutlass", (("tile_m", 128), ("tile_n", 64)))
        d = t.to_dict()
        t2 = Tactic.from_dict(d)
        assert t2.backend == "cutlass"
        assert dict(t2.config) == {"tile_m": 128, "tile_n": 64}

    def test_from_dict_empty_config(self):
        t = Tactic.from_dict({"backend": "cudnn"})
        assert t.backend == "cudnn"
        assert t.config == ()

    def test_frozen_hashable(self):
        t1 = Tactic("cutlass")
        t2 = Tactic("cutlass")
        assert hash(t1) == hash(t2)
        assert t1 == t2
        s = {t1, t2}
        assert len(s) == 1


# =========================================================================
# ProfileKey
# =========================================================================


class TestProfileKey:
    def test_to_str_deterministic(self):
        key = ProfileKey(
            op_key=OpKey("conv", "conv2d"),
            shape_sig=(1, 64, 64, 3, 32, 3, 3, 1, 1, 1, 1, 1, 1),
            dtype="float16",
            device_sm=80,
        )
        s1 = key.to_str()
        s2 = key.to_str()
        assert s1 == s2
        assert "conv" in s1
        assert "sm80" in s1

    def test_roundtrip(self):
        key = ProfileKey(
            op_key=OpKey("gemm", "gemm", ("activation_type=2",)),
            shape_sig=(256, 512, 128),
            dtype="bfloat16",
            device_sm=90,
        )
        s = key.to_str()
        key2 = ProfileKey.from_str(s)
        assert key2.op_key == key.op_key
        assert key2.shape_sig == key.shape_sig
        assert key2.dtype == key.dtype
        assert key2.device_sm == key.device_sm

    def test_different_shapes_different_keys(self):
        base = {"op_key": OpKey("gemm", "gemm"), "dtype": "float16", "device_sm": 80}
        k1 = ProfileKey(shape_sig=(128, 256, 64), **base)
        k2 = ProfileKey(shape_sig=(256, 256, 64), **base)
        assert k1.to_str() != k2.to_str()


# =========================================================================
# BackendRegistry
# =========================================================================


class TestBackendRegistry:
    def _make_entry(self, backend="cutlass", available=True, fallback=False):
        runner = MagicMock()
        return BackendEntry(
            tactic=Tactic(backend),
            is_available=lambda: available,
            get_runner=lambda: runner,
            is_fallback=fallback,
        )

    def test_register_and_get_candidates(self):
        reg = BackendRegistry()
        key = OpKey("gemm", "gemm")
        reg.register(key, self._make_entry("cutlass"))
        reg.register(key, self._make_entry("cublas"))
        assert len(reg.get_candidates(key)) == 2

    def test_unavailable_backend_filtered(self):
        reg = BackendRegistry()
        key = OpKey("conv", "conv2d")
        reg.register(key, self._make_entry("cutlass", available=True))
        reg.register(key, self._make_entry("cudnn", available=False))
        candidates = reg.get_candidates(key)
        assert len(candidates) == 1
        assert candidates[0].tactic.backend == "cutlass"

    def test_fallback_selection(self):
        reg = BackendRegistry()
        key = OpKey("conv", "conv2d")
        reg.register(key, self._make_entry("cudnn", fallback=False))
        reg.register(key, self._make_entry("cutlass", fallback=True))
        fb = reg.get_fallback(key)
        assert fb is not None
        assert fb.tactic.backend == "cutlass"

    def test_fallback_first_available_when_none_marked(self):
        reg = BackendRegistry()
        key = OpKey("conv", "conv2d")
        reg.register(key, self._make_entry("cutlass", fallback=False))
        fb = reg.get_fallback(key)
        assert fb is not None
        assert fb.tactic.backend == "cutlass"

    def test_unknown_op_returns_empty(self):
        reg = BackendRegistry()
        key = OpKey("unknown", "op")
        assert reg.get_candidates(key) == []
        assert reg.get_fallback(key) is None

    def test_get_entry_for_tactic(self):
        reg = BackendRegistry()
        key = OpKey("conv", "conv2d")
        reg.register(key, self._make_entry("cutlass"))
        found = reg.get_entry_for_tactic(key, Tactic("cutlass"))
        assert found is not None
        assert found.tactic.backend == "cutlass"
        assert reg.get_entry_for_tactic(key, Tactic("nonexistent")) is None


# =========================================================================
# AutoTuner — public dispatch / cache / statistics
# =========================================================================


class TestAutoTuner:
    """Exercise the public ``AutoTuner`` surface against a fresh instance.

    The singleton is bypassed so tests don't pollute the global registry.
    """

    def _make_tuner(self):
        tuner = AutoTuner(warmup=1, repeat=1)
        # Detach from the shared global registry so tests are isolated.
        tuner._registry = BackendRegistry()
        return tuner

    def test_search_cache_returns_stored_tactic(self):
        tuner = self._make_tuner()
        op_key = OpKey("gemm", "gemm")
        profile_key = ProfileKey(
            op_key=op_key,
            shape_sig=(128, 256, 64),
            dtype="float16",
            device_sm=80,
        )
        tactic = Tactic("cutlass")
        tuner.profiling_cache[profile_key.to_str()] = tactic
        assert tuner.search_cache(profile_key) == tactic

    def test_search_cache_miss_returns_none(self):
        tuner = self._make_tuner()
        profile_key = ProfileKey(
            op_key=OpKey("gemm", "gemm"),
            shape_sig=(1,),
            dtype="float16",
            device_sm=80,
        )
        assert tuner.search_cache(profile_key) is None

    def test_dispatch_cache_hit_runs_cached_tactic(self):
        tuner = self._make_tuner()
        op_key = OpKey("gemm", "gemm")
        runner_mock = MagicMock()
        tuner._registry.register(
            op_key,
            BackendEntry(
                tactic=Tactic("cutlass"),
                is_available=lambda: True,
                get_runner=lambda: runner_mock,
                is_fallback=True,
            ),
        )

        profile_key = ProfileKey(
            op_key=op_key,
            shape_sig=(128, 256, 64),
            dtype="float16",
            device_sm=80,
        )
        tuner.profiling_cache[profile_key.to_str()] = Tactic("cutlass")

        with patch("oasr.tune.autotuner._device_sm", return_value=80):
            tuner.dispatch(
                op_key=op_key,
                shape_sig=(128, 256, 64),
                dtype=torch.float16,
                device=torch.device("cuda:0"),
                runner_args=(MagicMock(), MagicMock(), MagicMock(), None),
            )
        runner_mock.assert_called_once()

    def test_dispatch_cache_miss_uses_fallback(self):
        tuner = self._make_tuner()
        tuner.is_tuning_mode = False
        op_key = OpKey("gemm", "gemm")

        runner_mock = MagicMock()
        tuner._registry.register(
            op_key,
            BackendEntry(
                tactic=Tactic("cutlass"),
                is_available=lambda: True,
                get_runner=lambda: runner_mock,
                is_fallback=True,
            ),
        )

        with patch("oasr.tune.autotuner._device_sm", return_value=80):
            tuner.dispatch(
                op_key=op_key,
                shape_sig=(128, 256, 64),
                dtype=torch.float16,
                device=torch.device("cuda:0"),
                runner_args=(MagicMock(),),
            )
        runner_mock.assert_called_once()
        assert tuner.stats.cache_misses == 1

    def test_dispatch_no_backend_raises(self):
        tuner = self._make_tuner()
        tuner.is_tuning_mode = False
        op_key = OpKey("unknown", "op")

        with patch("oasr.tune.autotuner._device_sm", return_value=80):
            with pytest.raises(RuntimeError, match="No available backend"):
                tuner.dispatch(
                    op_key=op_key,
                    shape_sig=(1,),
                    dtype=torch.float16,
                    device=torch.device("cuda:0"),
                    runner_args=(),
                )

    def test_select_best(self):
        results = [
            TuneResult(Tactic("slow"), 5.0, 5.0, 5.0, "ok"),
            TuneResult(Tactic("fast"), 1.0, 1.0, 1.0, "ok"),
            TuneResult(Tactic("err"), float("inf"), float("inf"), float("inf"), "error"),
        ]
        # Mirror the dispatch path: candidates are sorted by median_ms first.
        results.sort(key=lambda r: r.median_ms)
        best = AutoTuner._select_best(results)
        assert best is not None
        assert best.tactic.backend == "fast"

    def test_select_best_all_errors(self):
        results = [
            TuneResult(Tactic("a"), float("inf"), float("inf"), float("inf"), "error"),
            TuneResult(Tactic("b"), float("inf"), float("inf"), float("inf"), "error"),
        ]
        assert AutoTuner._select_best(results) is None

    def test_clear_cache(self):
        tuner = self._make_tuner()
        profile_key = ProfileKey(
            op_key=OpKey("gemm", "gemm"),
            shape_sig=(1,),
            dtype="float16",
            device_sm=80,
        )
        tuner.profiling_cache[profile_key.to_str()] = Tactic("cutlass")
        tuner.clear_cache()
        assert tuner.search_cache(profile_key) is None

    def test_reset_statistics(self):
        tuner = self._make_tuner()
        tuner.stats.cache_misses = 5
        tuner.reset_statistics()
        assert tuner.stats.cache_misses == 0
        assert isinstance(tuner.stats, AutoTunerStatistics)

    def test_concurrent_cache_writes_are_safe(self):
        tuner = self._make_tuner()
        errors = []

        def writer(i):
            try:
                key = ProfileKey(
                    op_key=OpKey("gemm", "gemm"),
                    shape_sig=(i, 256, 64),
                    dtype="float16",
                    device_sm=80,
                ).to_str()
                tuner.profiling_cache[key] = Tactic("cutlass")
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert len(tuner.profiling_cache) == 50


# =========================================================================
# Config persistence (save_configs / load_configs)
# =========================================================================


class TestConfigPersistence:
    def _profile_key(self, shape=(128, 256, 64)):
        return ProfileKey(
            op_key=OpKey("gemm", "gemm"),
            shape_sig=shape,
            dtype="float16",
            device_sm=80,
        )

    def test_save_and_load_roundtrip(self, tmp_path):
        path = tmp_path / "cache.json"
        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()
        key = self._profile_key()
        tuner.profiling_cache[key.to_str()] = Tactic("cudnn")
        tuner.save_configs(str(path))

        # Fresh tuner should pick up the saved tactic via file configs.
        tuner2 = AutoTuner(warmup=1, repeat=1)
        tuner2._registry = BackendRegistry()
        assert tuner2.load_configs(str(path))
        assert tuner2.search_cache(key) == Tactic("cudnn")

    def test_save_then_save_preserves_disk_entries(self, tmp_path):
        path = tmp_path / "cache.json"
        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()

        key1 = self._profile_key((128, 256, 64))
        tuner.profiling_cache[key1.to_str()] = Tactic("cutlass")
        tuner.save_configs(str(path))

        tuner.clear_cache()
        tuner.load_configs(str(path))
        key2 = self._profile_key((256, 512, 128))
        tuner.profiling_cache[key2.to_str()] = Tactic("cudnn")
        tuner.save_configs(str(path))

        with open(path) as f:
            data = json.load(f)
        # Both the originally-saved entry and the new one survive.
        assert len(data["entries"]) == 2

    def test_load_corrupt_file_does_not_raise(self, tmp_path):
        path = tmp_path / "corrupt.json"
        path.write_text("not json{{{")
        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()
        # load_configs swallows the JSONDecodeError and returns False.
        assert tuner.load_configs(str(path)) is False

    def test_load_warns_on_env_mismatch(self, tmp_path, caplog):
        path = tmp_path / "cache.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "_metadata": {"sm": "70", "cuda_version": "11.0"},
                    "entries": {},
                }
            )
        )

        import logging

        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()
        with caplog.at_level(logging.WARNING, logger="oasr.tune"):
            with patch(
                "oasr.tune.autotuner._collect_metadata",
                return_value={"sm": "80", "cuda_version": "12.4", "oasr_version": "0.1.0"},
            ):
                loaded = tuner.load_configs(str(path))
        assert any("sm" in r.message for r in caplog.records)
        # An architecture mismatch is a hard one: the tactics may name kernels
        # this build does not have, so the file is not loaded at all.
        assert loaded is False

    def test_soft_env_mismatch_warns_and_loads(self, tmp_path, caplog):
        path = tmp_path / "cache.json"
        path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "_metadata": {"sm": "80", "cuda_version": "11.0"},
                    "entries": {"gemm|gemm||(128,256,64)|float16|sm80": {"backend": "torch"}},
                }
            )
        )
        import logging

        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()
        with caplog.at_level(logging.WARNING, logger="oasr.tune"):
            with patch(
                "oasr.tune.autotuner._collect_metadata",
                return_value={"sm": "80", "cuda_version": "12.4", "oasr_version": "0.1.0"},
            ):
                assert tuner.load_configs(str(path)) is True
        assert any("cuda_version" in r.message for r in caplog.records)
        assert tuner._file_configs

    def test_a_version_1_cache_is_rebucketed(self, tmp_path):
        """v1 files keyed exact shapes; lookups key the bucket of M.

        Both shapes are kept, each as where its result was measured: keeping
        only the larger, as this once did, threw the other away and still let
        it serve the bucket's whole width.
        """
        path = tmp_path / "cache.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "entries": {
                        "gemm|gemm||(113,256,64)|float16|sm80": {"backend": "torch"},
                        "gemm|gemm||(120,256,64)|float16|sm80": {"backend": "cutlass"},
                    },
                }
            )
        )
        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()
        tuner.load_configs(str(path))
        key = ProfileKey(OpKey("gemm", "gemm"), (120, 256, 64), "float16", 80)
        assert list(tuner._file_measured) == [key.to_str()] and not tuner._file_configs
        assert tuner.search_cache(key, (113, 256, 64)) == Tactic("torch")
        assert tuner.search_cache(key, (116, 256, 64)) == Tactic("cutlass")
        assert tuner.search_cache(key, (120, 256, 64)) == Tactic("cutlass")


# =========================================================================
# A result serves only up to where it was measured (audit G19)
# =========================================================================


class TestAResultServesOnlyUpToWhereItWasMeasured:
    """A tuning-mode call profiles at its own shape and keys the bucket, which
    rounds up -- so a winner measured at M=100 used to serve M=101..104, the rest
    of its bucket, unmeasured.  The comment beside it claimed the opposite."""

    OP = OpKey("gemm", "gemm")

    @pytest.fixture
    def tuner(self):
        """Backends ``small`` (wins at M <= 100), ``big`` (wins above) and the
        fallback ``default``; ``measured_at`` lists every profiled M."""
        tuner = AutoTuner(warmup=1, repeat=1)
        tuner._registry = BackendRegistry()
        tuner.publish = False
        ran, measured_at = [], []
        for name in ("small", "big", "default"):
            tuner._registry.register(
                self.OP,
                BackendEntry(
                    tactic=Tactic(name),
                    is_available=lambda: True,
                    get_runner=lambda name=name: (lambda m: ran.append((name, m))),
                    is_fallback=(name == "default"),
                ),
            )

        def profile(op_key, candidates, args):
            m = args[0]
            measured_at.append(m)
            win, lose = ("small", "big") if m <= 100 else ("big", "small")
            return [
                TuneResult(Tactic(win), 1.0, 1.0, 1.0, "ok"),
                TuneResult(Tactic(lose), 2.0, 2.0, 2.0, "ok"),
            ]

        tuner._profile_candidates = profile
        tuner.ran, tuner.measured_at = ran, measured_at
        with patch("oasr.tune.autotuner._device_sm", return_value=120):
            yield tuner

    def _call(self, tuner, m):
        tuner.dispatch(self.OP, (m, 256, 64), torch.float16, torch.device("cpu"), (m,))
        return tuner.ran[-1][0]

    def test_a_larger_size_in_the_bucket_is_measured_not_borrowed(self, tuner):
        tuner.is_tuning_mode = True
        assert self._call(tuner, 100) == "small"
        assert self._call(tuner, 104) == "big"  # one bucket: 97..104
        assert tuner.measured_at == [100, 104]

    def test_a_smaller_size_reuses_the_measurement(self, tuner):
        tuner.is_tuning_mode = True
        self._call(tuner, 100)
        assert self._call(tuner, 98) == "small" and tuner.measured_at == [100]

    def test_the_closest_measurement_serves(self, tuner):
        tuner.is_tuning_mode = True
        self._call(tuner, 100)
        self._call(tuner, 104)
        tuner.is_tuning_mode = False
        assert [self._call(tuner, m) for m in (99, 100, 101, 104)] == [
            "small",
            "small",
            "big",
            "big",
        ]
        assert tuner.measured_at == [100, 104]

    def test_without_tuning_a_larger_size_takes_the_fallback(self, tuner):
        tuner.is_tuning_mode = True
        self._call(tuner, 100)
        tuner.is_tuning_mode = False
        assert self._call(tuner, 104) == "default"

    def test_a_saved_cache_carries_where_each_result_was_measured(self, tuner, tmp_path):
        tuner.is_tuning_mode = True
        self._call(tuner, 100)
        path = tmp_path / "cache.json"
        tuner.save_configs(str(path))
        data = json.loads(path.read_text())
        assert data["version"] == 3
        (entry,) = data["entries"].values()
        assert [r["measured"] for r in entry["results"]] == [[100, 256, 64]]
        again = AutoTuner(warmup=1, repeat=1)
        again._registry = tuner._registry
        again.load_configs(str(path))
        again.ran = tuner.ran
        assert self._call(again, 100) == "small"
        assert self._call(again, 104) == "default"

    def test_a_version_2_entry_still_serves_its_bucket(self, tuner, tmp_path):
        """Nothing in a v2 file says where it was measured, so it keeps its meaning."""
        key = ProfileKey(self.OP, (104, 256, 64), "float16", 120)
        path = tmp_path / "cache.json"
        path.write_text(json.dumps({"version": 2, "entries": {key.to_str(): {"backend": "small"}}}))
        tuner.load_configs(str(path))
        assert self._call(tuner, 103) == "small"

    def test_the_tuning_db_is_told_the_measured_m(self, tuner):
        """The user tier's regions round up too: a point at the bucket edge
        served the gap between the measured M and the edge."""
        from oasr.tune import autotuner as at

        told = []

        def publish(key, best, results, measured=None):
            told.append(measured[0] if measured is not None else key.shape_sig[0])

        tuner.publish = True
        tuner.is_tuning_mode = True
        with patch.object(at, "_publish_to_tuning_db", publish):
            self._call(tuner, 100)
        assert told == [100]

    def test_the_published_point_is_at_the_measured_m(self):
        """The publisher itself, down to ``record_point``: given the bucketed key
        and the measured shape, the point lands at the measured M."""
        from oasr.tune import autotuner as at, database

        points = []
        key = ProfileKey(self.OP, (104, 256, 64), "float16", 120)
        best = TuneResult(Tactic("torch"), 1.0, 1.0, 1.0, "ok")
        with patch.object(database, "record_point", lambda *a, **k: points.append(a[4])):
            at._publish_to_tuning_db(key, best, [best], (100, 256, 64))
        assert points == [100]

    def test_incomparable_shapes_in_one_bucket_are_both_kept(self, tuner):
        """``bmm`` buckets batch and M: neither of two such shapes covers the
        other, and one slot per bucket would re-profile them in turn forever."""
        op = OpKey("gemm", "bmm")
        tuner._registry.register(
            op,
            BackendEntry(
                tactic=Tactic("small"),
                is_available=lambda: True,
                get_runner=lambda: (lambda m: tuner.ran.append(("small", m))),
                is_fallback=True,
            ),
        )
        tuner.is_tuning_mode = True
        for _ in range(3):
            for shape in ((8, 100, 64, 64), (4, 104, 64, 64)):
                tuner.dispatch(op, shape, torch.float16, torch.device("cpu"), (shape[1],))
        assert tuner.measured_at == [100, 104]

    def test_get_selected_config_looks_up_the_bucket(self, tuner):
        """It keyed the raw shape, so it found only a call whose size was an edge."""
        from oasr.tune import autotuner as at

        tuner.is_tuning_mode = True
        self._call(tuner, 100)
        with patch.object(at.AutoTuner, "get", return_value=tuner):
            assert at.get_selected_config(self.OP, (100, 256, 64), "float16", 120) == Tactic(
                "small"
            )
            assert at.get_selected_config(self.OP, (104, 256, 64), "float16", 120) is None


# =========================================================================
# Autotune context manager
# =========================================================================


class TestAutotuneContextManager:
    def test_scoping(self):
        assert not is_tuning_enabled()
        with autotune(True):
            assert is_tuning_enabled()
        assert not is_tuning_enabled()

    def test_nested_scoping(self):
        # ``autotune(False)`` only loads cached configs — tuning mode is
        # ref-counted on ``autotune(True)`` entries.
        assert not is_tuning_enabled()
        with autotune(True):
            assert is_tuning_enabled()
            assert get_tuner().is_tuning_mode
            with autotune(True):
                assert is_tuning_enabled()
                assert get_tuner().is_tuning_mode
            # Inner context exits — outer ``autotune(True)`` still holds tuning on.
            assert is_tuning_enabled()
        assert not is_tuning_enabled()

    def test_autotune_false_does_not_enable_tuning(self):
        assert not is_tuning_enabled()
        with autotune(False):
            assert not is_tuning_enabled()
        assert not is_tuning_enabled()

    def test_cache_file_created(self, tmp_path):
        path = tmp_path / "test_cache.json"
        # Seed an in-memory profile so save_configs has something to write
        # (dirty flag is only set when tuning produces a result).
        tuner = get_tuner()
        key = ProfileKey(
            op_key=OpKey("gemm", "gemm"),
            shape_sig=(1, 1, 1),
            dtype="float16",
            device_sm=80,
        )
        with autotune(True, cache=str(path)):
            tuner.profiling_cache[key.to_str()] = Tactic("cutlass")
            tuner._dirty = True
            tuner._dirty_seq += 1
        assert path.exists()
        with open(path) as f:
            data = json.load(f)
        assert data["version"] == 3
        assert "_metadata" in data


# =========================================================================
# Backend registration (smoke tests via the global registry)
# =========================================================================


class TestBackendRegistration:
    """Verify that bundled GEMM, Conv2D, and recurrent backends register."""

    @pytest.mark.parametrize(
        "module,family,op",
        [
            ("gemm", "gemm", "gemm"),
            ("gemm", "gemm", "gemm_activation"),
            ("gemm", "gemm", "bmm"),
            ("conv2d", "conv", "conv2d"),
        ],
    )
    def test_importing_the_backend_registers_its_candidates(self, module, family, op):
        """One table instead of four bodies that differed only in the key."""
        import importlib

        importlib.import_module(f"oasr.tune.backends.{module}")
        assert _global_registry.get_candidates(OpKey(family, op))

    @pytest.mark.parametrize("op", ["lstm", "rnn_tanh", "rnn_relu"])
    def test_recurrent_backends_register(self, op):
        from oasr.tune.backends import recurrent as _  # noqa: F401

        candidates = _global_registry.get_candidates(OpKey("recurrent", op))
        assert candidates
        assert len({candidate.tactic for candidate in candidates}) == len(candidates)
        assert _global_registry.get_fallback(OpKey("recurrent", op)) is not None

    @pytest.mark.parametrize(
        "module,family,op", [("gemm", "gemm", "gemm"), ("conv2d", "conv", "conv2d")]
    )
    def test_the_fallback_is_the_cutlass_kernel(self, module, family, op):
        """A tuner that resolves nothing must still land on a real kernel."""
        import importlib

        importlib.import_module(f"oasr.tune.backends.{module}")
        fb = _global_registry.get_fallback(OpKey(family, op))
        assert fb is not None
        assert fb.tactic.backend == "cutlass"

    @pytest.mark.parametrize("capability", sorted(_SM_FAMILY))
    def test_tma_tactics_are_offered_where_the_launcher_builds_them(self, capability, monkeypatch):
        """``csrc/recurrent.cu`` compiles them by kernel *family*, so that is the key.

        An sm_103 device runs the sm_100 module, which holds both.  Asking for the
        raw capability left them out of its candidates.
        """
        from oasr.tune.backends import recurrent

        guard = re.search(
            r"^#if (.*)\n\s*#define OASR_RECURRENT_HAS_TMA 1$",
            (REPO_ROOT / "csrc" / "recurrent.cu").read_text(),
            re.MULTILINE,
        )
        assert guard is not None
        built_for = {int(sm) for sm in re.findall(r"OASR_TARGET_SM == (\d+)", guard[1])}
        assert built_for

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: divmod(capability, 10))
        recurrent._has_tma_tactics.cache_clear()
        try:
            candidates = _global_registry.get_candidates(OpKey("recurrent", "lstm"))
        finally:
            recurrent._has_tma_tactics.cache_clear()
        names = {dict(c.tactic.config)["name"] for c in candidates}
        offered = names & {"tma_64", "tma_128"}
        expected = _SM_FAMILY[capability] in built_for
        assert offered == ({"tma_64", "tma_128"} if expected else set())

    def test_gemm_tactics_are_unique(self):
        from oasr.tune.backends import gemm as _  # noqa: F401

        candidates = _global_registry.get_candidates(OpKey("gemm", "gemm"))
        tactics = [c.tactic for c in candidates]
        assert len(tactics) == len(set(tactics))


@pytest.mark.cuda
def test_capture_reads_bmm_shapes_off_the_trailing_axes():
    """A 4-D BMM must not have its N recorded from the contraction axis.

    ``_shapes_of`` used to read ``B.shape[1]``, which is N only for a 3-D
    operand.  On Zipformer's 4-D calls that is the *batch* axis, so the tuner
    would have keyed rules on a shape that never ran.
    """
    from oasr.tune.capture import _shapes_of

    A = torch.empty(8, 3, 17, 4, device="cuda", dtype=torch.float16)
    B = torch.empty(8, 1, 33, 4, device="cuda", dtype=torch.float16)
    assert _shapes_of("bmm", (A, B), {}) == (17, 33, 4, 24)

    A3 = torch.empty(5, 17, 8, device="cuda", dtype=torch.float16)
    B3 = torch.empty(5, 33, 8, device="cuda", dtype=torch.float16)
    assert _shapes_of("bmm", (A3, B3), {}) == (17, 33, 8, 5)


class TestGemmShapeCapture:
    """``oasr.tune.capture`` must see every GEMM the layers actually issue.

    It rebound only the ``oasr`` package attributes, and four in-tree call sites
    do ``from oasr.functionals.gemm import ...`` inside a function body — so the
    recurrent input projection was invisible, never appeared in a captured
    workload, and therefore never got a tuned rule.  A shape the tuner cannot see
    is a shape that silently runs the fixed default tile.
    """

    def _record(self, fn):
        from oasr.tune.capture import GemmShapeRecorder, capture_gemm_shapes

        rec = GemmShapeRecorder()
        with capture_gemm_shapes(rec):
            fn()
        return {(s.op, s.N, s.K): s for s in rec.aggregate()}

    @pytest.mark.cuda
    def test_sees_a_module_level_import_of_gemm(self, device):
        """The spelling the recurrent functional uses."""

        def call():
            from oasr.functionals.gemm import gemm

            A = torch.randn(8, 32, dtype=torch.float16, device=device)
            B = torch.randn(64, 32, dtype=torch.float16, device=device)
            gemm(A, B)

        stats = self._record(call)
        assert ("gemm", 64, 32) in stats, sorted(stats)

    @pytest.mark.cuda
    def test_sees_the_package_attribute(self, device):
        def call():
            import oasr

            A = torch.randn(8, 32, dtype=torch.float16, device=device)
            B = torch.randn(64, 32, dtype=torch.float16, device=device)
            oasr.gemm(A, B)

        assert ("gemm", 64, 32) in self._record(call)

    @pytest.mark.cuda
    def test_counts_one_call_once(self, device):
        """``gemm`` reaches ``_dispatch_gemm`` through its own module globals, so
        with both patched a single call would otherwise be recorded twice."""

        def call():
            import oasr

            A = torch.randn(8, 32, dtype=torch.float16, device=device)
            B = torch.randn(64, 32, dtype=torch.float16, device=device)
            for _ in range(3):
                oasr.gemm(A, B)

        assert self._record(call)[("gemm", 64, 32)].call_count == 3

    @pytest.mark.cuda
    def test_restores_every_patched_attribute(self, device):
        import oasr
        import oasr.functionals.gemm as fg
        from oasr.tune.capture import capture_gemm_shapes

        before = (oasr.gemm, fg.gemm, fg._dispatch_gemm, fg._dispatch_gemm_activation)
        with capture_gemm_shapes():
            pass
        assert (oasr.gemm, fg.gemm, fg._dispatch_gemm, fg._dispatch_gemm_activation) == before

    @pytest.mark.cuda
    def test_sees_the_recurrent_input_projection(self, device):
        """The shape that was missing: an LSTM layer's gate projection."""
        from oasr.layers.recurrent import LSTM

        layer = LSTM(64, 64, num_layers=1).to(device, torch.float16).eval()

        def call():
            x = torch.randn(1, 128, 64, dtype=torch.float16, device=device)
            layer(x)

        stats = self._record(call)
        assert ("gemm", 256, 64) in stats, f"the LSTM gate projection is invisible: {sorted(stats)}"


@pytest.mark.cuda
class TestBenchSeparator:
    """``bench.measure`` charges every arm the same neighbour, then subtracts it."""

    def test_the_separator_cost_is_not_charged_to_the_arm(self):
        """No kernel here launches with programmatic dependent launch, so putting
        a separator between calls must not move a measurement.  The arm is as
        small as the separator, so charging its cost would read ~2x."""
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from oasr.tune import bench

        x = torch.zeros(64, device="cuda")
        arm = bench.Arm("tiny", lambda i: (lambda: x.add_(1.0)))
        on = bench.measure([arm], bench.BenchPolicy(separator=True), record_conditions=False)
        off = bench.measure([arm], bench.BenchPolicy(separator=False), record_conditions=False)
        t_on, t_off = on[0]["tiny"].median_ms, off[0]["tiny"].median_ms
        assert t_on == pytest.approx(t_off, rel=0.35), (t_on, t_off)
