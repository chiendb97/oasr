"""Measured attention selection: the ``fmha`` tuning family (``oasr.jit.attention_select``).

The codec, signatures, point planning and the runner registry are pure Python.
Dispatch, the census recorder and the build run small attention calls on CUDA,
fp16, against the lanes this GPU has (the CuTeDSL and C++ kernels on sm80 /
sm86 / sm89 / sm120; the C++ lane's Hopper kernel and its measured tiles on
sm_90).  The external lanes themselves are ``tests/kernels/test_fmha_external.py``.
"""

import dataclasses
import json
import logging
import math
from collections import Counter

import pytest
import torch

import oasr.functionals.attention as fa
import oasr.jit.attention as ja
from oasr.jit import attention_select as S
from oasr.tune import database as db, runners as rn
from oasr.tune.attention_census import (
    NO_WINDOW,
    AttnPoint,
    AttnShapeSet,
    capture_attention_shapes,
    is_attention_census,
)
from oasr.tune.build_fmha import plan_points

_CUDA = torch.cuda.is_available()


def _sm():
    if not _CUDA:
        return 0
    from oasr.jit.core import _get_target_sm

    return _get_target_sm()


#: Both fused lanes are built for these.
_LANES_HERE = _CUDA and _sm() in (80, 86, 89, 120) and ja.select_backend() == "cute"
needs_lanes = pytest.mark.skipif(not _LANES_HERE, reason="needs the CuTeDSL and C++ lanes")

#: The C++ lane runs its Hopper kernel here, so a measured tile has a kernel to configure.
_HOPPER_HERE = _CUDA and _sm() == 90
needs_hopper = pytest.mark.skipif(not _HOPPER_HERE, reason="needs the sm_90 Hopper kernel")


# =============================================================================
# Codec and signatures (no device)
# =============================================================================


class TestCodec:
    @pytest.mark.parametrize(
        "choice, cid",
        [
            (S.AttnChoice("cute", 32, 16, 64), "cute_m32n16t64"),
            (S.AttnChoice("cute"), "cute_m64n64t128"),
            (S.AttnChoice("cxx"), "cxx"),
            (S.AttnChoice("cxx", splits=4), "cxx_s4"),
            (S.AttnChoice("cxx", tile=(128, 64, 2)), "cxx_t128x64x2"),
            (S.AttnChoice("cxx", splits=4, tile=(64, 64, 2)), "cxx_t64x64x2_s4"),
            (S.AttnChoice("sdpa"), "sdpa"),
            (S.AttnChoice("cudnn"), "cudnn"),
            (S.AttnChoice("fa3"), "fa3"),
            (S.AttnChoice("flashinfer"), "flashinfer"),
            (S.AUTO_ID, "auto"),
        ],
    )
    def test_round_trip(self, choice, cid):
        assert S.config_id(choice) == cid
        params = S.choice_to_params(choice)
        assert params["kind"] == (choice if choice == S.AUTO_ID else choice.lane)
        assert S.choice_from_params(params) == choice

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="unknown fmha config kind"):
            S.choice_from_params({"kind": "triton"})

    def test_bad_lane_refused(self):
        with pytest.raises(ValueError):
            S.AttnChoice("triton")

    @pytest.mark.parametrize(
        "lane, tile", [("cute", (64, 64, 2)), ("fa3", (64, 64, 2)), ("cxx", (64, 64))]
    )
    def test_a_tile_is_a_cxx_triple(self, lane, tile):
        with pytest.raises(ValueError, match="tile"):
            S.AttnChoice(lane, tile=tile)

    def test_external_lanes(self):
        assert S.EXTERNAL_LANES == ("sdpa", "cudnn", "fa3", "flashinfer")
        assert all(S.AttnChoice(lane).external for lane in S.EXTERNAL_LANES)
        assert not S.AttnChoice("cxx", tile=(64, 64, 2)).external

    @pytest.mark.parametrize(
        "t_q, cls", [(1, "1"), (2, "16"), (16, "16"), (17, "32"), (64, "64"), (65, "L")]
    )
    def test_q_class(self, t_q, cls):
        assert S.q_class(t_q) == cls

    @pytest.mark.parametrize("b, bucket", [(1, 1), (2, 2), (3, 4), (16, 16), (17, 32), (64, 64)])
    def test_batch_bucket(self, b, bucket):
        assert S.batch_bucket(b) == bucket

    def test_sig_key_names_every_axis(self):
        shape = S.AttnShape("bfloat16", 64, 6, 2, "causal", True, 16, True, 20, 1, 300, True)
        assert S.sig_key(shape) == (
            "fmha|op=fmha|dt=half|D=64|H=6|Hkv=2|mask=causal|bias=1|ba=1|kv=paged16|ss=1|q=1|B=32"
        )

    def test_bias_alignment_splits_the_signature(self):
        """Both lanes branch on the bias row's alignment, so it is keyed (and moot unbiased)."""
        odd = S.AttnShape("float16", 64, 4, 4, "none", True, 0, False, 16, 225, 225, False)
        even = S.AttnShape("float16", 64, 4, 4, "none", True, 0, False, 16, 226, 226, True)
        assert S.sig_key(odd) != S.sig_key(even)
        unbiased = S.AttnShape("float16", 64, 4, 4, "none", False, 0, False, 16, 1, 300, True)
        assert "|ba=0|" in S.sig_key(unbiased)


class TestRunners:
    def test_every_kind_has_an_owner(self):
        kinds = ("cute", "auto", "cxx", "sdpa", "cudnn", "fa3", "flashinfer")
        owners = {k: rn.runner_for_kind("fmha", k) for k in kinds}
        assert {k: r.name for k, r in owners.items()} == {
            "cute": "oasr_cute",
            "auto": "oasr_cute",
            "cxx": "oasr_cxx",
            "sdpa": "sdpa",
            "cudnn": "cudnn",
            "fa3": "fa3",
            "flashinfer": "flashinfer",
        }
        for lane in S.LANES:
            assert rn.runner_for_kind("fmha", lane).name == S.runner_name_for_lane(lane)

    def test_traits(self):
        for name in ("sdpa", "cudnn", "fa3", "flashinfer"):
            runner = rn.get_runner("fmha", name)
            assert runner.traits.external and runner.traits.capturable, name
        assert not rn.get_runner("fmha", "oasr_cute").traits.external
        assert rn.get_runner("fmha", "oasr_cute").traits.compiled
        assert rn.get_runner("fmha", "oasr_cxx").traits.compiled

    def test_family_is_a_tuning_family(self):
        assert "fmha" in db.KERNEL_FAMILIES

    def test_an_absent_library_says_why_and_never_raises(self, monkeypatch):
        """``unavailable`` is a reason string; ``versions`` of an absent one is not asked."""
        import oasr.functionals.attention_external as ext

        for lane in ext.LANES:
            why = rn.get_runner("fmha", lane).unavailable()
            assert why is None or isinstance(why, str)
        assert ext.unavailable("triton") is not None


class TestAllowExternal:
    """``--allow-external [LANES]``: which external lanes a build may select."""

    def test_all_none_and_a_list(self):
        from oasr.tune.build_fmha import allowed_external

        assert allowed_external(True) == frozenset(S.EXTERNAL_LANES)
        assert allowed_external(None) == frozenset()
        assert allowed_external(False) == frozenset()
        assert allowed_external(["fa3", "cudnn"]) == {"fa3", "cudnn"}

    def test_an_unknown_lane_is_refused(self):
        from oasr.tune.build_fmha import allowed_external

        with pytest.raises(ValueError, match="cxx"):
            allowed_external(["fa3", "cxx"])

    @pytest.mark.parametrize(
        "flag, expected",
        [(None, None), ("all", True), ("fa3", ["fa3"]), ("fa3,cudnn", ["fa3", "cudnn"])],
    )
    def test_cli_flag(self, flag, expected):
        """Bare ``--allow-external`` means every lane, a comma list names some."""
        from oasr.tune import cli

        argv = ["build", "--family", "fmha", "--census", "census.json", "--out", "x.json"]
        if flag == "all":
            argv.append("--allow-external")
        elif flag is not None:
            argv += ["--allow-external", flag]
        args = cli.build_parser().parse_args(argv)
        assert cli._allow_external_arg(args.allow_external) == expected


class TestPlanPoints:
    def _pt(self, t_k, weight=1.0, batch=8, t_q=1, block_size=0, calls=1.0):
        return AttnPoint(
            "float16", 64, 6, 6, "none", False, block_size, False, batch, t_q, t_k,
            calls=calls, weight=weight,
        )  # fmt: skip

    def test_same_key_length_measured_once_at_the_heaviest(self):
        pts = [self._pt(128, 1.0, batch=5), self._pt(128, 3.0, batch=7), self._pt(256)]
        plan = plan_points(pts, cap=8, fill=False)
        assert [p.t_k for p in plan] == [128, 256]
        assert plan[0].batch == 7 and plan[0].weight == pytest.approx(4.0)

    def test_thinning_keeps_the_ends_and_folds_weight_upward(self):
        pts = [self._pt(t, 1.0) for t in range(16, 16 * 41, 16)]
        plan = plan_points(pts, cap=6, fill=False)
        assert plan[0].t_k == 16 and plan[-1].t_k == 16 * 40
        assert len(plan) <= 6
        assert sum(p.weight for p in plan) == pytest.approx(40.0)

    def test_paged_fill_points_are_whole_tiles(self):
        pts = [self._pt(64, block_size=16), self._pt(1536, block_size=16)]
        plan = plan_points(pts, cap=8)
        assert all(p.t_k % 64 == 0 for p in plan)
        assert len(plan) <= 8

    def test_self_attention_fill_keeps_t_q_equal_t_k(self):
        pts = [self._pt(64, t_q=64), self._pt(512, t_q=512)]
        plan = plan_points(pts, cap=6)
        assert all(p.t_q == p.t_k for p in plan)


class TestLengthRange:
    """The rows' key lengths, recorded by the census and drawn by the build.

    A Whisper cross-attention step's rows are all its full 1500-frame extent; the
    build used to draw every point's rows from 0.6-1.0 x ``t_k``, and the C++
    lane's split choice measured on that ragged batch lost 1.2-1.27x on the real
    one.
    """

    _SHAPE = S.AttnShape("float16", 64, 6, 6, "none", False, 16, False, 8, 1, 1536)
    _KEY = (_SHAPE, True, *NO_WINDOW)

    def test_accumulate_is_the_call_weighted_mean(self):
        from oasr.tune.attention_census import _accumulate

        points, ranged = {}, {}
        k = self._KEY
        _accumulate(points, Counter({k: 3}), 1.0, "a", {k: [3.0, 3.0, 3.0]}, ranged)
        _accumulate(points, Counter({k: 1}), 2.0, "b", {k: [1.0, 0.5, 0.7]}, ranged)
        pt = points[k]
        assert pt.calls == pytest.approx(5.0)
        assert pt.lens_lo == pytest.approx((3 * 1.0 + 2 * 0.5) / 5)
        assert pt.lens_hi == pytest.approx((3 * 1.0 + 2 * 0.7) / 5)

    def test_no_range_keeps_the_ragged_default(self):
        from oasr.tune.attention_census import _accumulate

        points = {}
        _accumulate(points, Counter({self._KEY: 4}), 1.0, "a")
        assert (points[self._KEY].lens_lo, points[self._KEY].lens_hi) == (0.6, 1.0)

    def test_a_census_without_the_fields_loads_with_the_default(self, tmp_path):
        d = AttnShapeSet([TestPlanPoints()._pt(300)], {}).to_json()
        for p in d["points"]:
            del p["lens_lo"], p["lens_hi"]
        path = tmp_path / "old.json"
        path.write_text(json.dumps(d))
        pt = AttnShapeSet.load(str(path)).points[0]
        assert (pt.lens_lo, pt.lens_hi) == (0.6, 1.0)

    @pytest.mark.skipif(not _CUDA, reason="operands are CUDA tensors")
    def test_operands_draw_from_the_range(self):
        from oasr.tune.build_fmha import _operands

        full = AttnPoint(
            **dataclasses.asdict(self._SHAPE), lens_lo=1500 / 1536, lens_hi=1500 / 1536
        )
        ops = _operands(full, full.shape, torch.Generator(device="cuda").manual_seed(0))
        assert ops["lens"].tolist() == [1500] * 8
        ragged = dataclasses.replace(full, lens_lo=0.6, lens_hi=1.0)
        lens = _operands(ragged, ragged.shape, torch.Generator(device="cuda").manual_seed(0))[
            "lens"
        ]
        assert lens[0].item() == 1536 and lens.min().item() >= (3 * 1536) // 5

    @pytest.mark.skipif(not _CUDA, reason="needs a device")
    def test_range_skips_a_capturing_stream(self):
        """Reading the lengths synchronises; under a capture it must not be attempted."""
        from oasr.tune.attention_census import _lens_range

        lens = torch.full((4,), 100, device="cuda", dtype=torch.int32)
        assert _lens_range(lens, 128) == (100 / 128, 100 / 128)
        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            seen = _lens_range(lens, 128)
        assert seen is None


@pytest.mark.skipif(not _CUDA, reason="the census records CUDA calls")
class TestAWindowedCallIsRebuiltAsItRan:
    """A tile is ranked on the window its call had: a chunked one, or one that starts
    behind a cache, reads other keys than the plain diagonal of the same width."""

    def test_from_the_call_to_the_operands_through_a_file(self, tmp_path):
        from oasr.tune.attention_census import _accumulate
        from oasr.tune.build_fmha import _call, _operands, _reference

        window = {"window_left": 24, "window_right": 0, "window_chunk": 4, "window_offset": 20}
        ops, _ = _dense(B=2, T_q=16, T_k=36)
        with capture_attention_shapes() as rec:
            want = _run(ops, **window)
            _run(ops, window_left=24, window_right=0)
        points = {}
        _accumulate(points, rec.take(), 1.0, "a")
        assert len(points) == 2, "the two windows are two points"
        path = tmp_path / "census.json"
        path.write_text(json.dumps(AttnShapeSet(list(points.values()), {}).to_json()))
        (pt,) = [p for p in AttnShapeSet.load(str(path)).points if p.window_chunk == 4]
        assert pt.window == window and pt.mask == "window"

        built = _operands(pt, pt.shape, torch.Generator(device="cuda").manual_seed(0))
        assert built["window"] == window
        # The build's timed call and its oracle, on the recorded call's own data.
        names = {"cache_seqlens": "lens", "attn_bias": "bias"}
        built |= {names.get(name, name): t for name, t in ops.items()}
        built["scale"] = 1 / math.sqrt(8.0 * 8)
        got = torch.empty_like(want)
        _call(built, got, None)()
        assert torch.equal(got, want)
        assert (_reference(built, 2)[0] - want.float()).abs().max().item() < 2e-2


class TestCensusCommand:
    def test_an_ar_census_drops_the_first_engine_before_building_the_second(
        self, monkeypatch, tmp_path
    ):
        """An AR family is censused on a second engine without step graphs.

        ``shutdown`` releases pools, not the model, so building the second while
        the first is referenced held two models at once: Qwen2-Audio-7B (16 GiB
        in bf16) ran out of a 32 GiB GPU.
        """
        import argparse
        import gc
        import types
        import weakref

        import oasr.engine as eng
        import oasr.tune.attention_census as ac
        import oasr.tune.census as C
        import oasr.tune.cli as cli

        live, alive_at_build = [], []

        class FakeEngine:
            sample_rate = 16000

            def __init__(self, cfg):
                gc.collect()
                alive_at_build.append(sum(r() is not None for r in live))
                live.append(weakref.ref(self))
                opts = types.SimpleNamespace(step_graphs=True)
                self._output_processor = types.SimpleNamespace(
                    strategy=types.SimpleNamespace(options=opts)
                )

            def shutdown(self):
                pass

        monkeypatch.setattr(eng, "ASREngine", FakeEngine)
        monkeypatch.setattr(cli, "_deploy_config", lambda args, opts=None: opts)
        monkeypatch.setattr(C, "census_engine_config", lambda cfg: cfg)
        monkeypatch.setattr(C, "model_name", lambda d: "fake")
        monkeypatch.setattr(
            ac, "attention_census", lambda engine, cfg, traffic, waves=None: AttnShapeSet([], {})
        )
        args = argparse.Namespace(
            manifest=None,
            audio_root=None,
            streaming_widths=None,
            limit=None,
            ckpt_dir="ckpt",
            architecture=None,
            out=str(tmp_path / "census.json"),
        )
        assert cli._cmd_census_fmha(args) == 0
        assert alive_at_build == [0, 0]


class TestCensusFile:
    def test_round_trip_and_detection(self, tmp_path):
        ss = AttnShapeSet([TestPlanPoints()._pt(300)], {"source": "test"})
        path = str(tmp_path / "a.json")
        ss.save(path)
        assert is_attention_census(path)
        back = AttnShapeSet.load(path)
        assert back.points == ss.points
        assert list(back.signatures()) == [ss.points[0].sig]


# =============================================================================
# Dispatch (CUDA)
# =============================================================================


@pytest.fixture
def user_db(tmp_path, monkeypatch):
    """A user tier in a temp dir and an empty system tier, for one test.

    The system tier is hidden so a test sees only the table it writes, not the
    shipped ``fmha.json``; the epoch is restored after.
    """
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(db, "system_dir", lambda: system)
    monkeypatch.setenv("OASR_TUNE_USER_DB", str(tmp_path))
    db.reload()
    db.reset_tier_counts()
    yield tmp_path
    monkeypatch.undo()
    monkeypatch.setenv("OASR_TUNE_USER_DB", "off")
    db.reload()


def _write_table(root, entries, configs=None):
    """A user-tier ``fmha.json``: ``entries`` is ``{shape: [(t_k_hi, choice), ...]}``."""
    tf = db.new_file("fmha", _sm(), "attention")
    for shape, regions in entries.items():
        rs = []
        for hi, choice in regions:
            cid = S.config_id(choice)
            tf.configs[cid] = S.choice_to_params(choice)
            rs.append((hi, cid))
        tf.entries[S.sig_key(shape)] = db.Entry(regions=rs)
    tf.configs.update(configs or {})
    db.save_file(tf, root / f"sm{_sm()}" / "fmha.json")
    db.reload()


class _Spy:
    """Count which lane ``fmha`` called, and with what configuration."""

    def __init__(self, monkeypatch):
        self.calls = []
        cxx, cute = fa._call_cxx, fa._call_cute_dsl

        def spy_cxx(*a, **kw):
            self.calls.append(("cxx", kw.get("splits")))
            return cxx(*a, **kw)

        def spy_cute(*a, **kw):
            self.calls.append(("cute", kw.get("tile")))
            return cute(*a, **kw)

        monkeypatch.setattr(fa, "_call_cxx", spy_cxx)
        monkeypatch.setattr(fa, "_call_cute_dsl", spy_cute)


def _dense(B=16, H=4, T_q=16, T_k=300, D=64, bias=True, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = torch.float16
    q = torch.randn(B, H, T_q, D, device="cuda", dtype=dt, generator=g)
    k = torch.randn(B, H, T_k, D, device="cuda", dtype=dt, generator=g)
    v = torch.randn(B, H, T_k, D, device="cuda", dtype=dt, generator=g)
    lens = torch.randint(T_k // 2, T_k + 1, (B,), device="cuda", dtype=torch.int32, generator=g)
    b = None
    if bias:
        b = (torch.randn(B, H, T_q, T_k, device="cuda", generator=g) * 2).to(dt)
    shape = S.AttnShape("float16", D, H, H, "none", bias, 0, False, B, T_q, T_k, T_k % 2 == 0)
    return {"q": q, "k": k, "v": v, "cache_seqlens": lens, "attn_bias": b}, shape


def _run(ops, **kw):
    return fa.fmha(ops["q"], ops["k"], ops["v"], softmax_scale=1 / math.sqrt(8.0 * 8), **{
        **{k: v for k, v in ops.items() if k not in ("q", "k", "v")}, **kw
    })  # fmt: skip


def _close(a, b):
    return (a.float() - b.float()).abs().max().item() < 2e-2


@needs_lanes
class TestDispatch:
    def test_no_table_changes_nothing(self, monkeypatch, user_db):
        """Without an fmha file the lookup answers None and the default lane runs as before."""
        spy = _Spy(monkeypatch)
        ops, _ = _dense()
        _run(ops)
        assert spy.calls == [("cute", None)]
        assert S._INACTIVE_EPOCH == db.epoch()
        assert not any(f == "fmha" for f, _, _ in db.tier_counts())

    def test_region_selects_lane_and_configuration(self, monkeypatch, user_db):
        ops, shape = _dense(T_k=300)
        ops_short, shape_short = _dense(T_k=100, seed=1)
        assert S.sig_key(shape) == S.sig_key(shape_short)
        _write_table(
            user_db,
            {shape: [(128, S.AttnChoice("cxx", splits=4)), (None, S.AttnChoice("cute", 32, 32, 64))]},
        )  # fmt: skip
        spy = _Spy(monkeypatch)
        long_out, short_out = _run(ops), _run(ops_short)
        assert spy.calls == [("cute", (32, 32, 64)), ("cxx", 4)]
        assert _close(long_out, _run(ops, backend="sdpa"))
        assert _close(short_out, _run(ops_short, backend="sdpa"))
        assert db.tier_counts()[("fmha", "fmha", "user")] == 2
        counts = db.runner_counts()
        assert counts[("fmha", "fmha", "oasr_cute")] == 1
        assert counts[("fmha", "fmha", "oasr_cxx")] == 1

    def test_a_named_lane_ignores_the_table(self, monkeypatch, user_db):
        ops, shape = _dense()
        _write_table(user_db, {shape: [(None, S.AttnChoice("cxx", splits=2))]})
        spy = _Spy(monkeypatch)
        _run(ops, backend="cute")
        monkeypatch.setattr(ja, "_BACKEND_MODE", "cute")
        _run(ops)
        assert spy.calls == [("cute", None), ("cute", None)]

    def test_named_choice_runs_that_configuration(self, monkeypatch):
        ops, _ = _dense()
        spy = _Spy(monkeypatch)
        _run(ops, backend=S.AttnChoice("cute", 32, 16, 64))
        _run(ops, backend=S.AttnChoice("cxx", splits=1))
        assert spy.calls == [("cute", (32, 16, 64)), ("cxx", 1)]

    def test_unservable_choice_falls_through(self, monkeypatch, user_db, caplog):
        """A CuTeDSL tile named for a windowed shape: warned once, today's lane runs."""
        ops, _ = _dense(bias=False)
        shape = S.AttnShape("float16", 64, 4, 4, "window", False, 0, False, 16, 16, 300)
        _write_table(user_db, {shape: [(None, S.AttnChoice("cute", 32, 32, 64))]})
        spy = _Spy(monkeypatch)
        with caplog.at_level(logging.WARNING, logger="oasr.jit.attention"):
            _run(ops, window_left=64, window_right=0)
            _run(ops, window_left=64, window_right=0)
        assert spy.calls == [("cxx", None), ("cxx", None)]
        assert sum("falling through" in r.message for r in caplog.records) == 1

    def test_unknown_kind_does_not_poison_the_file(self, monkeypatch, user_db):
        ops, shape = _dense(T_k=300)
        other, other_shape = _dense(T_k=300, B=4, seed=2)
        tf = db.new_file("fmha", _sm(), "attention")
        tf.configs["mystery"] = {"kind": "triton"}
        tf.configs["cxx_s2"] = S.choice_to_params(S.AttnChoice("cxx", splits=2))
        tf.entries[S.sig_key(shape)] = db.Entry(regions=[(None, "mystery")])
        tf.entries[S.sig_key(other_shape)] = db.Entry(regions=[(None, "cxx_s2")])
        db.save_file(tf, user_db / f"sm{_sm()}" / "fmha.json")
        db.reload()
        spy = _Spy(monkeypatch)
        _run(ops)
        _run(other)
        assert spy.calls == [("cute", None), ("cxx", 2)]

    def test_sdpa_region_is_a_policy_hit(self, monkeypatch, user_db):
        from oasr.layers._backend import policy_hits, reset_backend_stats

        ops, shape = _dense()
        _write_table(user_db, {shape: [(None, S.AttnChoice("sdpa"))]})
        reset_backend_stats()
        out = _run(ops)
        assert policy_hits().get("tuned-sdpa:fmha.fmha") == 1
        assert _close(out, _run(ops, backend="cute"))
        assert "sdpa*=1" in db.tuning_report(["fmha"])

    def test_paged_decode_step(self, monkeypatch, user_db):
        """A paged single-query step on a tuned C++ split and a tuned CuTeDSL tile."""
        g = torch.Generator(device="cuda").manual_seed(3)
        B, H, D, bs, T = 8, 6, 64, 16, 640
        per = T // bs
        k = torch.randn(B * per + 1, bs, H, D, device="cuda", dtype=torch.float16, generator=g)
        v = torch.randn_like(k)
        q = torch.randn(B, H, 1, D, device="cuda", dtype=torch.float16, generator=g)
        table = (torch.randperm(B * per, device="cuda", generator=g) + 1).view(B, per).int()
        lens = torch.randint(T // 2, T + 1, (B,), device="cuda", dtype=torch.int32, generator=g)
        shape = S.AttnShape("float16", D, H, H, "none", False, bs, False, B, 1, T)
        ops = {"q": q, "k": k, "v": v, "cache_seqlens": lens, "block_table": table}
        ref = _run(ops, backend="sdpa")
        spy = _Spy(monkeypatch)
        for choice, call in (
            (S.AttnChoice("cxx", splits=8), ("cxx", 8)),
            (S.AttnChoice("cute", 32, 32, 64), ("cute", (32, 32, 64))),
        ):
            _write_table(user_db, {shape: [(None, choice)]})
            spy.calls.clear()
            assert _close(_run(ops), ref)
            assert spy.calls == [call]

    def test_paged_decode_step_untuned_runs_the_decode_route(self, monkeypatch, user_db):
        ops, shape = _paged_step()
        spy = _Spy(monkeypatch)
        out = _run(ops)
        assert spy.calls == [(S._routed_lane(shape), None)]
        assert _close(out, _run(ops, backend="sdpa"))

    def test_paged_refuses_a_tile_taller_than_the_padding(self):
        shape = S.AttnShape("float16", 64, 6, 6, "none", True, 16, False, 8, 16, 640, True)
        why = S.unusable_reason(S.AttnChoice("cute", 128, 32, 256), shape)
        assert why is not None and "64-row padding" in why


def _paged_step(B=8, H=6, D=64, T=640, bs=16, full=False, seed=3, left_pad=False):
    """A paged single-query decode step: ``(ops, shape)``.  ``left_pad``: the speech LLM's."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    per = T // bs
    k = torch.randn(B * per + 1, bs, H, D, device="cuda", dtype=torch.float16, generator=g)
    v = torch.randn_like(k)
    q = torch.randn(B, H, 1, D, device="cuda", dtype=torch.float16, generator=g)
    table = (torch.randperm(B * per, device="cuda", generator=g) + 1).view(B, per).int()
    if full:
        lens = torch.full((B,), T, device="cuda", dtype=torch.int32)
    else:
        lens = torch.randint(T // 2, T + 1, (B,), device="cuda", dtype=torch.int32, generator=g)
    shape = S.AttnShape("float16", D, H, H, "none", False, bs, left_pad, B, 1, T)
    ops = {"q": q, "k": k, "v": v, "cache_seqlens": lens, "block_table": table}
    if left_pad:
        starts = torch.randint(0, T // 8, (B,), device="cuda", dtype=torch.int32, generator=g)
        ops["cache_seqstarts"] = starts
    return ops, shape


@pytest.fixture
def decode_route_reset():
    """Clear the decode route's cache around a test that changes what it reads."""
    ja.fmha_decode_backend.cache_clear()
    yield
    ja.fmha_decode_backend.cache_clear()


@needs_lanes
@pytest.mark.skipif(
    _sm() not in ja.DECODE_PREFERS_CXX_SM, reason="the decode route is measured on another SM"
)
class TestDecodeRoute:
    """An untuned single-query decode step runs the C++ lane, where a sweep showed it faster.

    On sm120 the CuTeDSL default tile was 1.22x the faster lane in geometric mean
    and up to 4.6x on these steps (small batch over a long cache: only the C++
    lane splits the keys).  ``auto`` still ran it for every untuned call.
    """

    def test_untuned_paged_dense_and_left_padded_steps_run_cxx(self, monkeypatch, user_db):
        paged, _ = _paged_step()
        dense, _ = _dense(T_q=1, bias=False)
        padded, _ = _paged_step(left_pad=True)
        spy = _Spy(monkeypatch)
        outs = [_run(ops) for ops in (paged, dense, padded)]
        assert spy.calls == [("cxx", None)] * 3
        for ops, out in zip((paged, dense, padded), outs):
            assert _close(out, _run(ops, backend="sdpa"))

    def test_anything_but_a_decode_step_keeps_the_process_lane(self, monkeypatch, user_db):
        biased, _ = _dense(T_q=1, bias=True)
        two_rows, _ = _dense(T_q=2, bias=False)
        spy = _Spy(monkeypatch)
        _run(biased)
        _run(two_rows)
        assert spy.calls == [("cute", None), ("cute", None)]

    def test_naming_cute_or_an_unmeasured_sm_keeps_cute(
        self, monkeypatch, user_db, decode_route_reset
    ):
        ops, _ = _paged_step()
        spy = _Spy(monkeypatch)
        monkeypatch.setattr(ja, "_BACKEND_MODE", "cute")
        ja.fmha_decode_backend.cache_clear()
        _run(ops)
        monkeypatch.setattr(ja, "_BACKEND_MODE", "auto")
        monkeypatch.setattr(ja, "DECODE_PREFERS_CXX_SM", frozenset())
        ja.fmha_decode_backend.cache_clear()
        _run(ops)
        assert spy.calls == [("cute", None), ("cute", None)]

    def test_an_auto_region_means_the_decode_route(self, monkeypatch, user_db):
        """A table's "auto" is what an untuned call runs, so it moves with the route."""
        ops, shape = _paged_step(full=True)
        _write_table(user_db, {shape: [(None, S.AUTO_ID)]})
        spy = _Spy(monkeypatch)
        _run(ops)
        assert spy.calls == [("cxx", None)]
        assert db.runner_counts()[("fmha", "fmha", "oasr_cxx")] == 1

    def test_routed_lane_agrees_with_fmha(self, monkeypatch, user_db):
        """The tuner's "auto" pseudo-arm (``_routed_lane``) is the lane ``fmha`` runs."""
        cases = [
            _paged_step(),
            _paged_step(left_pad=True),
            _dense(T_q=1, bias=False),
            _dense(T_q=1, bias=True),
            _dense(T_q=16, bias=False),
        ]
        spy = _Spy(monkeypatch)
        for ops, shape in cases:
            spy.calls.clear()
            _run(ops)
            assert spy.calls[0][0] == S._routed_lane(shape), shape

    def test_the_routing_revision_is_in_the_impl_hash(self, monkeypatch):
        before = S.impl_hash()
        monkeypatch.setattr(S, "ROUTING_REVISION", S.ROUTING_REVISION + 1)
        assert S.impl_hash() != before


class TestShippedFile:
    """Every shipped ``fmha.json`` loads, and every config it names decodes."""

    @pytest.mark.parametrize("path", sorted(db.system_dir().glob("sm*/fmha.json")), ids=str)
    def test_loads_and_decodes(self, path):
        sm = int(path.parent.name[2:])
        tf = db.load_file(path, "fmha", sm)
        assert tf is not None and tf.entries
        for cid, params in tf.configs.items():
            choice = S.choice_from_params(params)
            assert S.config_id(choice) == cid
        for key in tf.entries:
            assert key.startswith("fmha|op=fmha|")

    def test_sm120_keeps_the_audio_encoder_at_its_recorded_routing(self):
        """No tuned tile for the 20x64 dense unmasked encoder signature on sm_120.

        That is Qwen2-Audio's audio encoder (and Whisper-large-v3's).  Its WER
        references were recorded under the untuned 64-key tile, and every other
        key tile measured -- each as accurate per call -- moved enough fp8-KV
        Qwen2-Audio transcripts to fail the ``llm_kv_fp8`` gate (n32 tiles 6.11 %,
        n16 5.85 %, against 5.44 % + 0.3).  A rebuild re-adds these entries from
        the census; drop them again, or re-record that reference with the evidence.
        """
        path = db.system_dir() / "sm120" / "fmha.json"
        if not path.exists():
            pytest.skip("no shipped sm120 fmha table")
        tf = db.load_file(path, "fmha", 120)
        held = {
            S.sig_key(S.AttnShape("bfloat16", 64, 20, 20, "none", False, 0, False, b, 1500, 1500))
            for b in (1, 2, 4, 8, 16, 32, 64)
        }
        assert not held & set(tf.entries)

    @pytest.mark.parametrize("path", sorted(db.system_dir().glob("sm*/fmha.json")), ids=str)
    def test_a_shipped_table_names_only_oasr_lanes(self, path):
        """A shipped region must be servable by every install of the package.

        An external lane is an optional library: a region naming one falls
        through on a box without it, so the table would measure one process and
        describe another.  ``--allow-external`` tables are for a user tier.
        """
        tf = db.load_file(path, "fmha", int(path.parent.name[2:]))
        lanes = {S.choice_from_params(p) for p in tf.configs.values()}
        assert not {c.lane for c in lanes if c != S.AUTO_ID} & set(S.EXTERNAL_LANES)

    def test_sm90_tiles_are_built_by_the_aot_list(self):
        """Every Hopper tile the sm_90 table names is a cell AOT compiles for its head dim."""
        from oasr.jit.fmha import SM90_TUNED_TILES, padded_head_dim, sm90_shipped_tiles

        path = db.system_dir() / "sm90" / "fmha.json"
        if not path.exists():
            pytest.skip("no shipped sm90 fmha table")
        tf = db.load_file(path, "fmha", 90)
        named = {}
        for key, entry in tf.entries.items():
            d = padded_head_dim(int(db.parse_sig_key(key)[1]["D"]))
            for _, cid in entry.regions:
                tile = S.choice_from_params(tf.configs[cid])
                if tile != S.AUTO_ID and tile.tile:
                    assert tile.tile in SM90_TUNED_TILES[d], (key, cid)
                    named.setdefault(d, set()).add(tile.tile)
        assert named == sm90_shipped_tiles()


def _hopper_shape(**kw):
    """A Paraformer-like signature: 4 x 128 dense self-attention with row lengths."""
    base = {
        "dtype": "float16",
        "head_dim": 128,
        "num_heads": 4,
        "num_kv_heads": 4,
        "mask": "none",
        "bias": False,
        "block_size": 0,
        "seqstart": False,
        "batch": 8,
        "t_q": 167,
        "t_k": 167,
    }
    base.update(kw)
    return S.AttnShape(**base)


class _HopperSpy:
    """Record the Hopper tile each ``fmha`` call compiled for."""

    def __init__(self, monkeypatch):
        import oasr.jit.fmha as jf

        self.tiles = []
        real = jf.get_fmha_sm90_fn

        def spy(**kw):
            self.tiles.append(kw["tile"])
            return real(**kw)

        monkeypatch.setattr(jf, "get_fmha_sm90_fn", spy)


@needs_hopper
class TestHopperTiles:
    """The tuned Hopper tile: refused where the kernel cannot take it, run where it can."""

    def test_a_built_tile_is_accepted(self):
        assert S.cxx_tile_refusal(S.AttnChoice("cxx", tile=(64, 64, 2)), _hopper_shape()) is None

    @pytest.mark.parametrize(
        "tile, kw, why",
        [
            ((32, 64, 2), {}, "not one the Hopper kernel is built for"),
            ((192, 64, 2), {}, "not one the Hopper kernel is built for"),  # a D=64 tile
            ((64, 64, 2), {"block_size": 8, "t_q": 16, "t_k": 320}, "TMA boxes"),
            ((64, 64, 2), {"block_size": 16, "t_q": 1, "t_k": 320}, "single-query step"),
            ((64, 64, 2), {"head_dim": 80}, "head dim 64 / 128"),
        ],
    )
    def test_refusals(self, tile, kw, why):
        reason = S.cxx_tile_refusal(S.AttnChoice("cxx", tile=tile), _hopper_shape(**kw))
        assert reason is not None and why in reason
        assert S.unusable_reason(S.AttnChoice("cxx", tile=tile), _hopper_shape(**kw)) == reason

    def test_the_ab_switch_refuses_every_tile(self, monkeypatch):
        import oasr.jit.fmha as jf

        monkeypatch.setenv("OASR_FMHA_SM90", "0")
        jf.sm90_lane_enabled.cache_clear()
        try:
            reason = S.cxx_tile_refusal(S.AttnChoice("cxx", tile=(64, 64, 2)), _hopper_shape())
            assert reason is not None and "OASR_FMHA_SM90=0" in reason
        finally:
            monkeypatch.undo()
            jf.sm90_lane_enabled.cache_clear()

    def test_candidates_measure_each_fitted_tile_once(self):
        """A bias variant narrows the tile, so two tiles that fit alike are one arm."""
        from oasr.jit.fmha import Sm90Tile, sm90_fit_bias
        from oasr.tune.build_fmha import candidates

        for shape in (_hopper_shape(), _hopper_shape(head_dim=64, bias=True, bias_aligned=True)):
            arms = [c.tile for c in candidates(shape).values() if c.lane == "cxx" and c.tile]
            fitted = [sm90_fit_bias(Sm90Tile(*t), shape.head_dim, shape.bias) for t in arms]
            assert arms and len(set(fitted)) == len(fitted)
        step = _hopper_shape(head_dim=64, block_size=16, t_q=1, t_k=320, batch=8)
        assert not [c for c in candidates(step).values() if c.tile]

    def test_a_tuned_tile_runs_that_cell(self, monkeypatch, user_db):
        """The region's tile reaches the launcher, bit-exact with naming it."""
        from oasr.jit.fmha import sm90_tile_for

        rule = sm90_tile_for(
            128,
            T_q=167,
            T_k=167,
            has_bias=False,
            causal=False,
            local=False,
            batch_heads=8 * 4,
            num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
        )
        assert (rule.block_m, rule.block_n) != (128, 64)  # else this proves nothing
        ops, _ = _dense(B=8, H=4, T_q=167, T_k=167, D=128, bias=False)
        choice = S.AttnChoice("cxx", tile=(128, 64, 2))
        _write_table(user_db, {_hopper_shape(): [(None, choice)]})
        spy = _HopperSpy(monkeypatch)
        tuned = _run(ops)
        named = _run(ops, backend=choice)
        assert spy.tiles == [(128, 64, 2), (128, 64, 2)]
        assert torch.equal(tuned, named)
        assert _close(tuned, _run(ops, backend="sdpa"))

    def test_untuned_keeps_the_rule(self, monkeypatch, user_db):
        from oasr.jit.fmha import sm90_tile_for

        ops, _ = _dense(B=8, H=4, T_q=167, T_k=167, D=128, bias=False)
        spy = _HopperSpy(monkeypatch)
        _run(ops)
        rule = sm90_tile_for(
            128,
            T_q=167,
            T_k=167,
            has_bias=False,
            causal=False,
            local=False,
            batch_heads=8 * 4,
            num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
        )
        assert spy.tiles == [(rule.block_m, rule.block_n, rule.stages)]

    def test_a_tile_named_for_a_decode_step_falls_through(self, monkeypatch, user_db, caplog):
        """Warned once; the step runs as untuned: the rule's one 64-row tile."""
        ops, shape = _paged_step(B=8, H=6, D=64, T=320)
        _write_table(user_db, {shape: [(None, S.AttnChoice("cxx", tile=(128, 64, 2)))]})
        spy = _HopperSpy(monkeypatch)
        with caplog.at_level(logging.WARNING, logger="oasr.jit.attention"):
            out = _run(ops)
            _run(ops)
        assert spy.tiles == [(64, 64, 2), (64, 64, 2)]
        assert sum("falling through" in r.message for r in caplog.records) == 1
        assert _close(out, _run(ops, backend="sdpa"))

    def test_a_tuned_tile_replays_in_a_graph(self, user_db):
        from helpers.kernels import assert_graph_replay

        ops, _ = _dense(B=8, H=4, T_q=167, T_k=167, D=128, bias=False)
        _write_table(user_db, {_hopper_shape(): [(None, S.AttnChoice("cxx", tile=(64, 64, 2)))]})
        out = torch.empty_like(ops["q"])

        def mutate():
            ops["q"].copy_(torch.randn_like(ops["q"]))
            ops["k"].copy_(torch.randn_like(ops["k"]))

        assert_graph_replay(
            lambda: _run(ops, out=out),
            out=out,
            mutate=mutate,
            expected=lambda: _run(ops, backend=S.AttnChoice("cxx", tile=(64, 64, 2))),
            atol=0,
            rtol=0,
        )

    def test_build_measures_tiles_and_external_references(self, monkeypatch, user_db):
        """Tiles are arms; external lanes are references unless allowed by name."""
        from oasr.tune import bench
        from oasr.tune.build import BuildOptions
        from oasr.tune.build_fmha import build_fmha

        pts = [
            AttnPoint(
                "float16", 128, 4, 4, "none", False, 0, False, 8, t, t, False, calls=1, weight=1
            )
            for t in (128, 167)
        ]
        opts = BuildOptions(
            max_points_per_sig=2,
            fill=False,
            log_path=str(user_db / "log.jsonl"),
            policy=bench.BenchPolicy(stage_rounds=(2, 2, 3), solo=False),
        )
        tf = build_fmha(AttnShapeSet(pts, {}), sm=90, opts=opts, allow_external=["cudnn"])
        rows = [json.loads(r) for r in (user_db / "log.fmha.jsonl").read_text().splitlines()]
        by_config = {r["config"]: r["selectable"] for r in rows}
        assert any(c.startswith("cxx_t") and by_config[c] for c in by_config)
        assert by_config["sdpa"] is False and by_config["cudnn"] is True
        status = tf.provenance["candidates"]
        assert status["sdpa"] == "measured as a reference only"
        assert status["cudnn"] == "selectable"
        assert status["cxx_tiles"]
        for cid in tf.configs:
            assert cid != "sdpa"
            S.choice_from_params(tf.configs[cid])


@needs_lanes
class TestSplitClamp:
    def test_short_range_is_cut_and_masked_never_splits(self):
        assert fa._clamp_splits(8, T_k=4096, D=64, causal=False, local=False) == 8
        assert fa._clamp_splits(8, T_k=128, D=64, causal=False, local=False) == 1
        assert fa._clamp_splits(16, T_k=640, D=64, causal=False, local=False) == 5
        assert fa._clamp_splits(4, T_k=4096, D=64, causal=True, local=False) == 1


@needs_lanes
class TestCensus:
    def test_records_dense_and_paged_calls_once(self):
        ops, shape = _dense(T_k=300)
        with capture_attention_shapes() as rec:
            _run(ops)
            _run(ops)
            _run(ops, backend="cute")  # a named lane is never selected: not recorded
        counts = rec.take()
        assert counts == {(shape, True, *NO_WINDOW): 2}

    def test_records_the_rows_length_range(self):
        full, shape = _paged_step(full=True)
        ragged, _ = _paged_step(seed=5)
        T = shape.t_k
        with capture_attention_shapes() as rec:
            _run(full)
            _run(ragged)
        counts, lens = rec.take_with_lens()
        key = (shape, True, *NO_WINDOW)
        assert counts == {key: 2}
        r = ragged["cache_seqlens"]
        n, lo, hi = lens[key]
        assert n == 2
        assert lo == pytest.approx(1.0 + r.min().item() / T)
        assert hi == pytest.approx(1.0 + r.max().item() / T)


@needs_lanes
class TestBuild:
    def test_build_writes_a_file_the_dispatcher_serves(self, monkeypatch, user_db):
        from oasr.tune import bench
        from oasr.tune.build import BuildOptions
        from oasr.tune.build_fmha import build_fmha

        pts = [
            AttnPoint(
                "float16", 64, 4, 4, "none", True, 0, False, 16, 16, t, True, calls=1, weight=1
            )
            for t in (128, 512)
        ]
        opts = BuildOptions(
            max_points_per_sig=2,
            fill=False,
            log_path=str(user_db / "log.jsonl"),
            policy=bench.BenchPolicy(stage_rounds=(2, 2, 3), solo=False),
        )
        tf = build_fmha(AttnShapeSet(pts, {}), sm=_sm(), opts=opts)
        key = pts[0].sig
        assert list(tf.entries) == [key]
        regions = tf.entries[key].regions
        assert regions[-1][0] is None
        for _, cid in regions:
            assert cid in tf.configs
            assert cid != "sdpa"  # external, not allowed: a reference only
        assert tf.provenance["candidates"]["sdpa"] == "measured as a reference only"
        log = (user_db / "log.fmha.jsonl").read_text().splitlines()
        assert any('"config": "sdpa"' in row and '"selectable": false' in row for row in log)
        db.save_file(tf, user_db / f"sm{_sm()}" / "fmha.json")
        db.reload()
        ops, shape = _dense(B=16, T_k=512)
        assert S.covering_tier(shape) == "user"
        assert _close(_run(ops), _run(ops, backend="sdpa"))
