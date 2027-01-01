# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the pluggable streaming-encoder backend seam.

* registry dispatch (paged / slot / stateful / unknown),
* StatefulStreamingBackend orchestration: it must thread the per-request encoder
  state across chunks exactly like a manual ``model.streaming_forward`` loop,
* SlotStreamingBackend: bit-identical to the stateful runtime, eager or replayed.

The stateful test builds a tiny causal Zipformer (OASR-only, random weights) and
compares the backend's output against a hand-rolled streaming loop over the same
chunks — validating orchestration independent of the absolute fbank geometry.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from oasr.engine.request import Request
from oasr.engine.streaming_backend import build_streaming_backend
from oasr.engine.streaming_backend.base import _REGISTRY


def test_registry_has_builtin_backends():
    assert "paged" in _REGISTRY
    assert "slot" in _REGISTRY
    assert "stateful" in _REGISTRY


def test_build_unknown_backend_raises():
    with pytest.raises(NotImplementedError, match="No streaming backend"):
        build_streaming_backend("does-not-exist", None, None, None)


def _make_request(stream_id: int, feature_buffer: torch.Tensor) -> Request:
    req = Request(None, streaming=True)
    req.stream_id = stream_id
    req.feature_buffer = feature_buffer
    req.feature_frames = int(feature_buffer.size(0))
    req.feature_cursor = 0
    req.offset = 0
    return req


@pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
class TestStatefulStreamingBackend:
    def _build_model(self):
        from oasr.models.zipformer.config import (
            ZipformerEncoderConfig,
            ZipformerModelConfig,
        )
        from oasr.models.zipformer.model import ZipformerModel

        enc_cfg = ZipformerEncoderConfig(
            feature_dim=80,
            downsampling_factor=(1, 2),
            encoder_dim=(64, 96),
            num_encoder_layers=(1, 1),
            query_head_dim=(8,),
            pos_head_dim=(4,),
            value_head_dim=(6,),
            num_heads=(4, 4),
            feedforward_dim=(64, 96),
            cnn_module_kernel=(15, 15),
            pos_dim=16,
            causal=True,
            chunk_size=(16,),
            left_context_frames=(32,),
        )
        torch.manual_seed(0)
        model = ZipformerModel(ZipformerModelConfig(encoder=enc_cfg, vocab_size=32))
        return model.half().cuda().eval()

    def test_streaming_kind_and_window(self):
        model = self._build_model()
        # The encoder runs on the slot runtime by default; this class drives it
        # through the stateful one, which threads the same list API.
        assert model.encoder.streaming_kind == "slot"
        # chunk_size 16 * 2x embed = 32 input frames of new audio per chunk (the
        # stride), read with the embed's 13-frame lookahead (the window).
        assert model.encoder.streaming_chunk_frames == 32
        assert model.encoder.streaming_window_frames == 45

    def test_state_threading_matches_manual_loop(self):
        model = self._build_model()
        cfg = SimpleNamespace(device="cuda", dtype=torch.float16, chunk_size=16)
        backend = build_streaming_backend("stateful", model, cfg, None)
        window, stride = backend.decoding_window, backend.stride
        assert (window, stride) == (45, 32)

        n_chunks = 3
        feats = {
            sid: torch.randn(
                stride * (n_chunks - 1) + window, 80, dtype=torch.float16, device="cuda"
            )
            for sid in (0, 1)
        }
        reqs = [_make_request(sid, feats[sid]) for sid in (0, 1)]
        for r in reqs:
            backend.allocate(r)

        # Backend: n_chunks ticks, one window consumed per tick.
        backend_out = {sid: [] for sid in (0, 1)}
        for _ in range(n_chunks):
            out = backend.forward_step(reqs)
            for r in reqs:
                backend_out[r.stream_id].append(out[r.request_id].clone())

        # Manual reference: independent streaming_forward loop with the same
        # chunks.  The backend batches same-length streams into one B=N
        # forward, so fp16 log-probs may differ from the B=1 reference by
        # kernel reduction order (~one ulp, measured flat across chunks — a
        # state bug would compound); the decode-relevant argmax must match
        # exactly.
        with torch.no_grad():
            for sid in (0, 1):
                state = model.get_streaming_init_states(1, device="cuda", dtype=torch.float16)
                for k in range(n_chunks):
                    chunk = feats[sid][k * stride : k * stride + window].unsqueeze(0)
                    lens = torch.tensor([window], dtype=torch.int32, device="cuda")
                    lp, _ol, state = model.streaming_forward(chunk, lens, state)
                    torch.testing.assert_close(backend_out[sid][k], lp, atol=1e-2, rtol=1e-2)
                    assert torch.equal(backend_out[sid][k].argmax(-1), lp.argmax(-1))

        # Free releases per-request state.
        for r in reqs:
            backend.free(r)
        assert not backend._states  # noqa: SLF001

    def test_reset_starts_a_new_stream_from_the_initial_state(self):
        """The stateful half of rule 13.

        A reset turn must decode as if the audio after it began the stream.  The
        oracle is a fresh stream fed the same chunks: identical outputs, not
        merely plausible ones — a reset that kept the recurrent state would
        produce a transcript, just one conditioned on audio the new turn never
        saw.
        """
        model = self._build_model()
        cfg = SimpleNamespace(device="cuda", dtype=torch.float16, chunk_size=16)
        backend = build_streaming_backend("stateful", model, cfg, None)
        window = backend.decoding_window

        torch.manual_seed(3)
        first = torch.randn(window, 80, dtype=torch.float16, device="cuda")
        second = torch.randn(window * 2, 80, dtype=torch.float16, device="cuda")

        # A stream that runs one chunk, is reset, then runs `second`.
        reused = _make_request(0, torch.cat([first, second]))
        backend.allocate(reused)
        backend.forward_step([reused])
        assert reused.offset > 0
        backend.reset(reused)
        assert reused.offset == 0, "the position half of rule 13 was skipped"
        reused.feature_cursor = window  # the gate advances past the skipped audio
        after = [backend.forward_step([reused])[reused.request_id].clone() for _ in range(2)]

        # The oracle: a stream that only ever saw `second`.
        fresh = _make_request(1, second)
        backend.allocate(fresh)
        want = [backend.forward_step([fresh])[fresh.request_id].clone() for _ in range(2)]

        for got, expect in zip(after, want):
            assert torch.equal(got, expect), "the reset turn carried old state"
        for r in (reused, fresh):
            backend.free(r)

    def test_a_short_final_window_is_padded_and_batched(self):
        """A stream's final window is padded to a full one with the encoder's
        pad value (icefall's ``LOG_EPS``), so it batches with the full windows
        instead of taking the singleton path — and it must still match an
        independent ``B=1`` loop over the same padded windows."""
        model = self._build_model()
        cfg = SimpleNamespace(device="cuda", dtype=torch.float16, chunk_size=16)
        backend = build_streaming_backend("stateful", model, cfg, None)
        window, stride = backend.decoding_window, backend.stride
        pad = model.encoder.streaming_pad_value

        # Streams 0/1 end on a full window; stream 2's last window is 35 frames.
        lengths = {0: 90, 1: 90, 2: 67}
        feats = {
            sid: torch.randn(n, 80, dtype=torch.float16, device="cuda")
            for sid, n in lengths.items()
        }
        reqs = [_make_request(sid, feats[sid]) for sid in feats]
        for r in reqs:
            r.audio_final = True
            backend.allocate(r)

        singles: list = []
        orig_forward_one = backend._forward_one  # noqa: SLF001

        def spy(req):
            singles.append(req.stream_id)
            return orig_forward_one(req)

        backend._forward_one = spy  # noqa: SLF001

        backend_out = {sid: [] for sid in feats}
        for _ in range(4):
            out = backend.forward_step(reqs)
            for r in reqs:
                if r.request_id in out:
                    backend_out[r.stream_id].append(out[r.request_id].clone())
        assert singles == [], "a padded tail must batch, not run alone"
        assert [len(v) for v in backend_out.values()] == [3, 3, 3]

        with torch.no_grad():
            for sid in lengths:
                state = model.get_streaming_init_states(1, device="cuda", dtype=torch.float16)
                for k, lp_backend in enumerate(backend_out[sid]):
                    chunk = feats[sid][k * stride : k * stride + window]
                    chunk = torch.nn.functional.pad(
                        chunk, (0, 0, 0, window - chunk.size(0)), value=pad
                    ).unsqueeze(0)
                    lens = torch.tensor([window], dtype=torch.int32, device="cuda")
                    lp, _ol, state = model.streaming_forward(chunk, lens, state)
                    torch.testing.assert_close(lp_backend, lp, atol=1e-2, rtol=1e-2)
                    assert torch.equal(lp_backend.argmax(-1), lp.argmax(-1))
        for r in reqs:
            backend.free(r)

    def test_stack_unstack_roundtrip(self):
        """Encoder state stack/unstack must be mutually inverse and produce
        the same shapes as a natively batched init."""
        model = self._build_model()
        enc = model.encoder
        singles = [
            model.get_streaming_init_states(1, device="cuda", dtype=torch.float16) for _ in range(3)
        ]
        # Give each stream distinct state contents.
        for i, st in enumerate(singles):
            for t in st:
                t.fill_(float(i + 1))
        stacked = enc.stack_streaming_states(singles)
        native = model.get_streaming_init_states(3, device="cuda", dtype=torch.float16)
        assert [t.shape for t in stacked] == [t.shape for t in native]
        unstacked = enc.unstack_streaming_states(stacked)
        assert len(unstacked) == 3
        for st, ref in zip(unstacked, singles):
            for a, b in zip(st, ref):
                assert torch.equal(a, b)

    def test_hidden_mode_routes_to_encoder(self):
        """consumes='hidden' must thread chunks through the *encoder-only*
        streaming forward (raw hidden states, no CTC head)."""
        model = self._build_model()
        cfg = SimpleNamespace(device="cuda", dtype=torch.float16, chunk_size=16)
        backend = build_streaming_backend("stateful", model, cfg, None, consumes="hidden")
        window = backend.decoding_window

        feats = torch.randn(window * 2, 80, dtype=torch.float16, device="cuda")
        req = _make_request(0, feats)
        backend.allocate(req)

        got = []
        for _ in range(2):
            out = backend.forward_step([req])
            got.append(out[req.request_id].clone())

        with torch.no_grad():
            state = model.get_streaming_init_states(1, device="cuda", dtype=torch.float16)
            for k in range(2):
                chunk = feats[k * backend.stride : k * backend.stride + window].unsqueeze(0)
                lens = torch.tensor([window], dtype=torch.int32, device="cuda")
                hidden, _ol, state = model.encoder.streaming_forward(chunk, lens, state)
                torch.testing.assert_close(got[k], hidden)
        # Hidden = encoder dim (max stack dim 96), not the 32-entry vocab.
        assert got[0].shape[-1] == 96
        backend.free(req)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
class TestSlotStreamingBackend:
    """The slot runtime: the same encoder list API, state in an engine slot cache.

    Its oracle is the stateful runtime, and the relation is **equality**: with
    the same streams in the same order a tick is the same batched forward — the
    states are gathered by slot instead of concatenated per stream, which moves
    the same bytes.  A captured step must equal the eager one it replays, and a
    capture taken while streams are live must not touch their state: warm-up and
    capture run the whole step, scatter included, against a scratch slot.
    """

    _build_model = TestStatefulStreamingBackend._build_model

    @staticmethod
    def _cfg(graphs, cap=4, pad=None):
        return SimpleNamespace(
            device="cuda",
            dtype=torch.float16,
            chunk_size=16,
            max_batch_size=cap,
            use_cuda_graphs=graphs,
            feature_config=SimpleNamespace(output_dim=80),
            streaming_graph_max_shapes=64,
            streaming_graph_pad_batch=pad,
        )

    def _roll(self, kind, graphs, lengths, seed=5, model=None, pad=None):
        model = model or self._build_model()
        backend = build_streaming_backend(kind, model, self._cfg(graphs, pad=pad), None)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        reqs = []
        for sid, n in enumerate(lengths):
            r = _make_request(
                sid, torch.randn(n, 80, device="cuda", dtype=torch.float16, generator=gen)
            )
            r.audio_final = True
            backend.allocate(r)
            reqs.append(r)
        outs = {r.request_id: [] for r in reqs}
        for _ in range(64):
            res = backend.forward_step(reqs)
            if not res:
                break
            for rid, o in res.items():
                outs[rid].append(o.clone())
        return backend, reqs, list(outs.values())

    @staticmethod
    def _equal(a, b):
        return len(a) == len(b) and all(
            len(x) == len(y) and all(torch.equal(p, q) for p, q in zip(x, y)) for x, y in zip(a, b)
        )

    def test_the_encoder_selects_it(self):
        model = self._build_model()
        assert model.encoder.streaming_kind == "slot"
        backend = build_streaming_backend("slot", model, self._cfg(False), None)
        assert (backend.decoding_window, backend.stride) == (45, 32)
        assert backend.state_cache.names == [s.name for s in model.encoder.slot_state_specs]

    def test_it_equals_the_stateful_runtime_bit_for_bit(self):
        lengths = [150, 96, 45, 20]
        _, _, stateful = self._roll("stateful", False, lengths)
        _, _, slot = self._roll("slot", False, lengths)
        assert [len(o) for o in slot] == [5, 3, 2, 1]
        assert self._equal(stateful, slot)

    @pytest.mark.parametrize("pad", [False, True], ids=["exact_widths", "padding_lane"])
    def test_graph_replay_is_bit_identical_to_eager(self, pad):
        """Streams finish at different ticks, so the width walks 4, 3, 2, 1 and
        every width after the first is captured while other streams are live —
        a capture that advanced them would show up as a mismatch here.

        With the padding lane the 3-stream ticks run at width 4; the eager arm
        is padded the same way, because padding happens before the graph/eager
        branch — that is the property, not the unpadded result."""
        lengths = [150, 96, 45, 20]
        _, _, eager = self._roll("slot", False, lengths, pad=pad)
        backend, _, replayed = self._roll("slot", True, lengths, pad=pad)
        assert self._equal(eager, replayed)
        stats = backend.stats()
        assert stats["captured"] == (3 if pad else 4) and stats["eager_steps"] == 0

    def test_prewarm_captures_with_autograd_off(self):
        """``prewarm`` runs from engine construction, where grad mode is on.

        A capture under grad mode fails on any GEMM the selector routes to
        cuBLAS's ``addmm(out=)`` -- the weights still require grad -- and the
        failed width then runs eager for the life of the engine.  Which widths
        hit that route depends on the shape rules, so the property is pinned
        directly: every step run while capturing sees autograd off."""
        model = self._build_model()
        assert any(p.requires_grad for p in model.parameters())
        backend = build_streaming_backend("slot", model, self._cfg(True, cap=4), None)
        seen = []
        forward = backend._chunk_forward  # noqa: SLF001

        def spy(*args, **kwargs):
            seen.append(torch.is_grad_enabled())
            return forward(*args, **kwargs)

        backend._chunk_forward = spy  # noqa: SLF001
        with torch.enable_grad():
            backend.prewarm([1, 2, 3, 4])
        assert seen and not any(seen), "a prewarm capture ran with autograd on"
        assert backend.stats()["captured"] == 4 and not backend._failed  # noqa: SLF001

    def test_the_padding_lane_runs_a_ladder_width_and_hands_back_live_rows(self):
        model = self._build_model()
        backend = build_streaming_backend("slot", model, self._cfg(True, cap=6), None)
        assert list(backend.graph_batch_widths) == [1, 2, 4, 6]
        assert [backend._run_width(b) for b in range(1, 7)] == [1, 2, 4, 4, 6, 6]  # noqa: SLF001
        reqs = []
        for sid in range(3):
            r = _make_request(sid, torch.randn(90, 80, dtype=torch.float16, device="cuda"))
            backend.allocate(r)
            reqs.append(r)
        out = backend.forward_step(reqs)
        assert set(out) == {r.request_id for r in reqs}
        assert all(o.size(0) == 1 for o in out.values())
        assert backend.stats()["captured"] == 1 and 4 in backend._graphs  # noqa: SLF001

    def test_a_reset_stream_matches_a_fresh_one(self):
        """Rule 13 for the slot runtime: state *and* position back to the start,
        in place — the stream keeps its slot."""
        model = self._build_model()
        backend = build_streaming_backend("slot", model, self._cfg(False), None)
        window = backend.decoding_window
        torch.manual_seed(3)
        first = torch.randn(window, 80, dtype=torch.float16, device="cuda")
        second = torch.randn(window * 2, 80, dtype=torch.float16, device="cuda")

        reused = _make_request(0, torch.cat([first, second]))
        backend.allocate(reused)
        slot = reused.slot_id
        backend.forward_step([reused])
        assert reused.offset > 0
        backend.reset(reused)
        assert reused.offset == 0 and reused.slot_id == slot
        reused.feature_cursor = window
        after = [backend.forward_step([reused])[reused.request_id].clone() for _ in range(2)]

        fresh = _make_request(1, second)
        backend.allocate(fresh)
        want = [backend.forward_step([fresh])[fresh.request_id].clone() for _ in range(2)]
        for got, expect in zip(after, want):
            assert torch.equal(got, expect), "the reset turn carried old state"

    def test_a_freed_slot_is_reused_from_its_initial_state(self):
        model = self._build_model()
        backend = build_streaming_backend("slot", model, self._cfg(False, cap=1), None)
        a = _make_request(0, torch.randn(90, 80, dtype=torch.float16, device="cuda"))
        backend.allocate(a)
        backend.forward_step([a])
        backend.free(a)
        b = _make_request(1, a.feature_buffer.clone())
        backend.allocate(b)  # the only slot again: must start from zeros
        got = backend.forward_step([b])[b.request_id]
        c = _make_request(2, a.feature_buffer.clone())
        backend.free(b)
        backend.allocate(c)
        assert torch.equal(got, backend.forward_step([c])[c.request_id])

    def test_an_encoder_without_a_pad_value_is_refused(self):
        model = self._build_model()
        type(model.encoder).streaming_pad_value, saved = (
            None,
            type(model.encoder).streaming_pad_value,
        )
        try:
            with pytest.raises(ValueError, match="streaming_pad_value"):
                build_streaming_backend("slot", model, self._cfg(False), None)
        finally:
            type(model.encoder).streaming_pad_value = saved


# --------------------------------------------------------------------------- #
# consumes routing (constructor-level; no CUDA / no forward needed)
# --------------------------------------------------------------------------- #


class _RoutingEncoderStub:
    streaming_kind = "paged"
    subsampling_rate = 4
    right_context = 6

    def streaming_geometry(self, chunk_size):
        """``None`` = "use the generic window formula", the ``BaseEncoder`` default.

        Spelled out rather than left off: the backend calls this at construction to
        let an encoder declare a front-end the formula does not describe (and to
        refuse a chunk size it cannot serve), so a stub that omits it is not a stub
        of the current contract.
        """
        del chunk_size
        return None


class _RoutingModelStub:
    """Just enough surface for PagedStreamingBackend.__init__ routing checks."""

    encoder = _RoutingEncoderStub()

    def forward_chunk_paged(self, *a, **k):  # fused encoder+head
        raise AssertionError("not called in this test")

    def encode_chunk_paged(self, *a, **k):  # encoder-only
        raise AssertionError("not called in this test")


def _paged_backend(consumes, max_batch_size=2, pad_batch=None, num_left_chunks=-1, recycle=False):
    from oasr.cache import CacheConfig
    from oasr.engine.streaming_backend.paged import PagedStreamingBackend

    cache_cfg = CacheConfig(
        num_layers=2,
        n_kv_head=4,
        head_dim=16,
        hidden_dim=64,
        kernel_size=15,
        chunk_size=16,
        num_left_chunks=num_left_chunks,
        recycle_streaming_history=recycle,
        block_size_frames=16,
        max_num_blocks=32,
        max_blocks_per_seq=8,
        max_batch_size=max_batch_size,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    cfg = SimpleNamespace(
        device="cpu",
        dtype=torch.float32,
        chunk_size=16,
        use_cuda_graphs=True,  # must still be disabled by hidden routing / cpu
        feature_config=SimpleNamespace(output_dim=80),
        streaming_graph_pad_batch=pad_batch,
    )
    model = _RoutingModelStub()
    return (
        PagedStreamingBackend(model, cfg, cache_cfg, consumes=consumes),
        model,
    )


def test_paged_backend_consumes_routing():
    backend, model = _paged_backend("hidden")
    assert backend._chunk_forward.__func__ is _RoutingModelStub.encode_chunk_paged  # noqa: SLF001

    backend, model = _paged_backend("log_probs")
    assert backend._chunk_forward.__func__ is _RoutingModelStub.forward_chunk_paged  # noqa: SLF001


def test_graph_capture_follows_the_device_not_the_consumes_mode():
    """Graph capture is gated on CUDA + the flag, never on what the strategy eats.

    It used to also require ``consumes == "log_probs"``, which silently forfeited
    capture for every hidden-mode family (streaming transducer ran ~200 eager
    kernel launches per chunk).  The capture machinery takes the chunk-forward
    callable and never inspects its output, so both modes qualify; here the CPU
    device is what disables it, for both.
    """
    for consumes in ("hidden", "log_probs"):
        backend, _ = _paged_backend(consumes)
        # ``use_cuda_graphs=True`` in the stub config, but device is CPU.
        assert backend._use_cuda_graphs is False, consumes  # noqa: SLF001
        assert backend._graph_cache is None, consumes  # noqa: SLF001


class TestPaddingLane:
    """A cohort is padded up to a ladder width through a lane no stream owns.

    The lane is one slot row past ``max_batch_size`` whose block table points
    only at a scratch block outside the free list.  What must hold is that the
    padding rows touch nothing a stream owns and nothing downstream sees them:
    the forward runs at the ladder width, but only live rows are handed out and
    only live streams are committed.  (That live rows *compute* the same with or
    without the padding is an end-to-end property — every encoder op is
    row-local — measured as byte-identical transcripts on three real configs.)
    """

    def _backend(self, n_live, cap=4):
        backend, _ = _paged_backend("log_probs", max_batch_size=cap, pad_batch=True)
        seen = {}

        def chunk_forward(xs, offsets, caches, cnn_cache, cache_t1=0):
            seen.update(
                xs=xs.clone(),
                offsets=offsets.clone(),
                block_table=caches[0].block_table.clone(),
                slot_ids=cnn_cache.slot_ids.clone(),
            )
            # Row b answers with its own mean, so a mis-sliced output is visible.
            return xs.mean(dim=(1, 2), keepdim=True).expand(-1, 4, 3).contiguous()

        backend._chunk_forward = chunk_forward  # noqa: SLF001
        window = backend.decoding_window
        reqs = [
            _make_request(sid, torch.full((window * 2, 80), float(sid + 1)))
            for sid in range(n_live)
        ]
        for r in reqs:
            backend.allocate(r)
        return backend, reqs, seen

    def test_the_ladder_is_powers_of_two_ending_at_the_cap(self):
        backend, _, _ = self._backend(1, cap=6)
        assert list(backend.graph_batch_widths) == [1, 2, 4, 6]
        assert [backend._run_width(b) for b in range(1, 7)] == [1, 2, 4, 4, 6, 6]  # noqa: SLF001

    def test_a_cohort_is_padded_with_the_lane_and_only_live_rows_come_back(self):
        backend, reqs, seen = self._backend(3)
        pad = backend._att_mgr.pad_slots[0]  # noqa: SLF001
        results = backend.forward_step(reqs)

        assert seen["slot_ids"].tolist() == [r.slot_id for r in reqs] + [pad]
        assert seen["xs"].size(0) == 4 and torch.all(seen["xs"][3] == 0)
        assert seen["offsets"].tolist()[3] == backend._att_mgr.pad_start  # noqa: SLF001
        assert set(results) == {r.request_id for r in reqs}
        for r in reqs:  # each stream gets its own row, not a neighbour's
            assert torch.all(results[r.request_id] == float(r.stream_id + 1))

    def test_the_lane_reads_and_writes_only_scratch(self):
        backend, reqs, seen = self._backend(3)
        scratch = backend.block_pool.scratch_block_ids
        backend.forward_step(reqs)
        lane_row = seen["block_table"][3]
        assert scratch and torch.all(lane_row == scratch[0])
        live = seen["block_table"][:3]
        assert not torch.any(live == scratch[0]), "a stream was handed the scratch block"

    def test_only_live_streams_are_committed(self):
        backend, reqs, _ = self._backend(3)
        mgr = backend._att_mgr  # noqa: SLF001
        pad = mgr.pad_slots[0]
        before = int(mgr.cache_seqlens[pad])
        backend.forward_step(reqs)
        assert int(mgr.cache_seqlens[pad]) == before
        for r in reqs:
            assert int(mgr.cache_seqlens[r.slot_id]) > 0

    def test_the_scratch_block_is_never_allocated_or_freed(self):
        backend, _, _ = self._backend(1)
        pool = backend.block_pool
        (scratch,) = pool.scratch_block_ids
        assert scratch == pool.num_total_blocks  # just past the allocatable range
        handed = pool.allocate(pool.num_free_blocks)
        assert scratch not in handed
        with pytest.raises(ValueError):
            pool.free([scratch])

    def test_no_stream_can_be_bound_to_the_lane(self):
        backend, reqs, _ = self._backend(4)
        pad = backend._att_mgr.pad_slots[0]  # noqa: SLF001
        assert pad not in {r.slot_id for r in reqs}
        with pytest.raises(ValueError):
            backend._att_mgr.allocate_stream(99, slot_id=pad)  # noqa: SLF001

    def test_a_full_cohort_is_not_padded(self):
        backend, reqs, seen = self._backend(4)
        backend.forward_step(reqs)
        assert seen["xs"].size(0) == 4
        assert backend._att_mgr.pad_slots[0] not in seen["slot_ids"].tolist()  # noqa: SLF001


class TestGraphReplayBufferIsNotHandedOutTwice:
    """A step's earlier graph results must survive everything that follows them.

    Two independent mechanisms invalidate a ``GraphedEncoderForward`` result, and
    each one cost real transcripts before it was understood:

    **Same-key reuse.**  One pre-allocated output buffer per
    ``(B, T_input, cache_t1_bucket)`` key, and ``forward_step`` could replay one key
    twice: a full-window *final* chunk went through ``_forward_single`` at ``B=1``,
    so two streams finalizing in the same step collided — as did a ``B=1`` batched
    cohort alongside one such final.  Observed on the CTC path: three lockstep
    streams each ending on a full window produced two transcripts whose tails were
    the *third* stream's final chunk.  A full final window now joins the batched
    cohort instead (``test_a_final_full_window_joins_the_batched_cohort``), which
    removes that collision by construction; only a *sub-window* final still takes
    the single path, and it runs eager.  The detach policy stays as defence in
    depth, and the tests below drive it with sub-window finals.

    **A later capture.**  Captures share one memory pool, so a *first* capture at a
    new key may be handed the block an earlier capture's output buffer occupies —
    which invalidates results from keys that were never replayed again.  Observed
    on Nemotron streaming: 5 of 40 LJSpeech utterances lost their trailing words,
    deterministically, only with graphs enabled, and only for streams that
    finalized in the same step as a fresh capture.  This is why a **wide** cohort
    must detach too, even though no single can share its key.
    """

    def _backend_and_reqs(self, n):
        backend, _ = _paged_backend("log_probs", max_batch_size=n)
        reqs = [_make_request(sid, torch.zeros(1024, 80)) for sid in range(n)]
        for r in reqs:
            backend.allocate(r)
        return backend, reqs

    def _record_detach(self, backend):
        """Replace both forwards with recorders; return the recorded flags."""
        seen = {"batched": [], "single": []}

        def batched(group, window, stride, context, results, detach=False, final_ids=None):
            seen["batched"].append(detach)
            seen.setdefault("final_ids", []).append(set(final_ids or ()))
            for r in group:
                results[r.request_id] = torch.zeros(1, 4, 8)
                if r.request_id in (final_ids or ()):
                    r.feature_cursor = r.feature_frames
                else:
                    r.feature_cursor += stride

        def single(req, window, stride, context, results, detach=False):
            seen["single"].append(detach)
            results[req.request_id] = torch.zeros(1, 4, 8)
            req.feature_cursor = req.feature_frames

        backend._forward_batched_paged = batched  # noqa: SLF001
        backend._forward_single = single  # noqa: SLF001
        return seen

    def test_only_the_last_graph_consumer_of_a_step_may_alias(self):
        backend, reqs = self._backend_and_reqs(4)
        seen = self._record_detach(backend)

        # One mid-stream (batchable) + three finalizing on a *sub-window* tail
        # (fallback).  A B=1 cohort is the only width that can collide with a
        # single.
        for r in reqs[1:]:
            r.audio_final = True
            r.feature_frames = r.feature_cursor + backend.decoding_window - 1
        backend.forward_step(reqs)

        assert seen["batched"] == [True]
        # Among the singles, only the last one may keep the live buffer.
        assert seen["single"] == [True, True, False]

    def test_a_wide_cohort_detaches_when_anything_follows_it(self):
        """Not for a key collision — a single always replays at ``B=1`` — but because
        a following single may **capture**, and a capture can reuse the pool block
        this cohort's output buffer sits in.  Cheaper to test than to rediscover.
        """
        backend, reqs = self._backend_and_reqs(4)
        seen = self._record_detach(backend)
        for r in reqs[2:]:  # two batchable, two finalizing on a sub-window tail
            r.audio_final = True
            r.feature_frames = r.feature_cursor + backend.decoding_window - 1
        backend.forward_step(reqs)

        assert seen["batched"] == [True]
        assert seen["single"] == [True, False]

    def test_a_final_full_window_joins_the_batched_cohort(self):
        """A stream's last window, when it is a whole window, is batched.

        It used to take ``_forward_single`` — one ``B=1`` forward per finalizing
        stream, serially.  For an encoder with a declared geometry the finalize pad
        makes *every* stream's last window exactly ``window`` frames, so that was
        one serial forward per stream (measured ~400 ms of a 664 ms Nemotron
        backlog).  Batched, it must still be consumed whole, as the single path
        consumed it, so the stream finalizes this tick rather than the next.
        """
        backend, reqs = self._backend_and_reqs(4)
        seen = self._record_detach(backend)
        for r in reqs[1:]:
            r.audio_final = True
            r.feature_frames = r.feature_cursor + backend.decoding_window
        cursor0 = reqs[0].feature_cursor
        backend.forward_step(reqs)

        assert seen["single"] == []
        assert seen["batched"] == [False]  # nothing follows it: no detach
        assert seen["final_ids"] == [{r.request_id for r in reqs[1:]}]
        assert reqs[0].feature_cursor == cursor0 + backend.stride
        for r in reqs[1:]:
            assert r.feature_cursor == r.feature_frames
            assert not r.has_ready_encoder_chunk(backend.decoding_window)

    def test_a_lone_batched_cohort_still_aliases(self):
        """The steady state must stay copy-free — this is the hot path."""
        backend, reqs = self._backend_and_reqs(4)
        seen = self._record_detach(backend)
        backend.forward_step(reqs)
        assert seen["batched"] == [False]
        assert seen["single"] == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")
def test_graph_replay_reuses_one_output_buffer_per_shape_key():
    """The mechanism the detach policy above defends against.

    Documents the ``GraphedEncoderForward.replay`` contract explicitly: the
    returned tensor **aliases** the capture's output buffer, so a second replay
    at the same key rewrites it in place.  If this ever stops being true the
    detach guard becomes dead weight and should go with it.
    """
    from oasr.engine.graph_cache import GraphedEncoderForward

    captured = {}

    def chunk_forward(xs, offset, caches, cnn_cache, cache_t1=0):
        return xs.sum(-1, keepdim=True) * 2.0

    from oasr.cache.state import SlotStateCache, StreamStateSpec

    gc = GraphedEncoderForward(
        chunk_forward,
        att_mgr=_StubAttMgr(),
        state_mgr=SlotStateCache(
            [StreamStateSpec("conv", (1, 2, 8), slot_axis=1)],
            max_batch_size=4,
            device=torch.device("cuda"),
            dtype=torch.float32,
        ),
        device=torch.device("cuda"),
    )
    dev = torch.device("cuda")
    slot = torch.zeros(1, dtype=torch.long, device=dev)
    off = torch.zeros(1, dtype=torch.int32, device=dev)
    a = torch.ones(1, 4, 8, device=dev)
    b = torch.full((1, 4, 8), 5.0, device=dev)

    out_a = gc.replay(1, 4, 0, xs=a, slot_ids=slot, offsets=off)
    first = out_a.clone()
    out_b = gc.replay(1, 4, 0, xs=b, slot_ids=slot, offsets=off)

    captured["same_buffer"] = out_a.data_ptr() == out_b.data_ptr()
    assert captured["same_buffer"], "replay no longer aliases; drop the detach guard"
    assert not torch.equal(out_a, first), "the first handle survived a second replay"


#: Geometries exercised by the capture-determinism tests below, as
#: ``(model_dim, n_heads)``.  ``head_dim = dim // heads`` is the axis that
#: matters; the widths are there to show it is not a width effect.
_HD32_GEOMETRIES = [(64, 2), (128, 4), (256, 8)]
_HD64_GEOMETRIES = [(256, 4), (512, 8)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")
@pytest.mark.parametrize("dim,heads", _HD64_GEOMETRIES)
@pytest.mark.parametrize("batch", [1, 2, 4])
def test_capture_is_deterministic_and_exact_at_head_dim_64(dim, heads, batch):
    """The working case, and the regression guard for H3.

    At head_dim 64 two independent captures of the same shape agree **bit for
    bit** with each other and with eager, at every batch width.  That is the
    property graph capture is supposed to have, and the contrast with head_dim
    32 below is what localises the defect to the kernel rather than to the
    capture machinery.
    """
    runs = _drive_capture(dim, heads, batch)
    assert runs["graph_vs_eager"] == 0.0, f"graph diverged from eager: {runs}"
    assert runs["graph_vs_graph"] == 0.0, f"capture is not reproducible: {runs}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")
@pytest.mark.parametrize("dim,heads", _HD32_GEOMETRIES)
def test_graph_capture_is_reproducible_at_head_dim_32(dim, heads):
    """Captured forwards must be deterministic for this paged-load geometry.

    This is the original regression shape for a shared-memory write race caused
    when a paged copy exceeded the page height. Self-consistency is asserted
    because scheduling made graph-versus-eager comparisons flaky. The broader
    page-size matrix below covers the underlying condition.
    """
    runs = _drive_capture(dim, heads, batch=2)
    assert runs["graph_vs_graph"] == 0.0, f"capture is not reproducible: {runs}"


def _drive_capture(
    dim: int, heads: int, batch: int, n_chunks: int = 5, block_size: int = 16
) -> dict:
    """Run one tiny conformer four ways: eager twice, graphed twice.

    Returns ``{"graph_vs_eager", "graph_vs_graph", "eager_vs_eager"}``.  The two
    self-comparisons are the oracle-free signals: nothing in the computation is
    random, so two runs of the *same* path must agree bit for bit.
    ``eager_vs_eager`` catches a data race even with capture switched off, which
    is what distinguishes a race from a capture-pool artefact.

    ``block_size`` is the paged-KV page height (``CacheConfig.block_size_frames``);
    it is a parameter because the paged loader's correctness depends on how it
    compares with the gmem copy's per-pass row extent — see
    :func:`test_paged_load_is_race_free_across_block_sizes`.  The encoder chunk
    follows it: ``CacheConfig`` requires ``chunk_size <= block_size_frames`` (one
    page is allocated per chunk), so a narrow page implies a narrow chunk.
    """
    from oasr.cache.types import CacheConfig
    from oasr.engine.streaming_backend.paged import PagedStreamingBackend
    from oasr.models.conformer.config import ConformerEncoderConfig, ConformerModelConfig
    from oasr.models.conformer.model import ConformerModel

    # CacheConfig requires chunk_size <= block_size_frames.
    chunk = min(16, block_size)
    dtype = torch.float16
    enc = ConformerEncoderConfig(
        input_size=80,
        output_size=dim,
        num_blocks=2,
        attention_heads=heads,
        linear_units=dim * 2,
        cnn_module_kernel=15,
        causal=True,
        embed_layer_norm=False,
    )
    torch.manual_seed(7)
    model = (
        ConformerModel.from_config(ConformerModelConfig(encoder=enc, vocab_size=32))
        .eval()
        .to(device="cuda", dtype=dtype)
    )
    spec = model.cache_spec
    cache_cfg = CacheConfig(
        num_layers=spec.num_layers,
        n_kv_head=spec.n_kv_head,
        head_dim=spec.head_dim,
        hidden_dim=spec.hidden_dim,
        kernel_size=spec.conv_kernel_size,
        chunk_size=chunk,
        num_left_chunks=-1,
        block_size_frames=block_size,
        max_num_blocks=64 * batch,
        max_blocks_per_seq=64,
        max_batch_size=batch,
        device=torch.device("cuda"),
        dtype=dtype,
    )
    window = (chunk - 1) * model.encoder.subsampling_rate + model.encoder.right_context + 1
    torch.manual_seed(21)
    feats = [
        torch.randn(window * (n_chunks + 1), 80, dtype=dtype, device="cuda") * 0.5
        for _ in range(batch)
    ]

    def drive(graphs):
        cfg = SimpleNamespace(
            device="cuda",
            dtype=dtype,
            chunk_size=chunk,
            use_cuda_graphs=graphs,
            finalize_silence_pad=True,
            feature_config=SimpleNamespace(output_dim=80),
        )
        backend = PagedStreamingBackend(model, cfg, cache_cfg, consumes="log_probs")
        reqs = [_make_request(sid, f) for sid, f in enumerate(feats)]
        for r in reqs:
            backend.allocate(r)
        got = {r.stream_id: [] for r in reqs}
        for _ in range(n_chunks):
            res = backend.forward_step(reqs)
            for r in reqs:
                if r.request_id in res:
                    got[r.stream_id].append(res[r.request_id].detach().float().cpu().clone())
        for r in reqs:
            backend.free(r)
        return got

    def worst(a, b):
        return max((x - y).abs().max().item() for sid in a for x, y in zip(a[sid], b.get(sid, [])))

    e1, e2, g1, g2 = drive(False), drive(False), drive(True), drive(True)
    return {
        "graph_vs_eager": worst(e1, g1),
        "graph_vs_graph": worst(g1, g2),
        "eager_vs_eager": worst(e1, e2),
    }


#: ``(model_dim, n_heads, block_size)`` combinations for the paged-load race
#: guard below.  The first entry of each pair is a geometry where the gmem
#: copy's per-pass row extent *exceeds* the paged page height, which is the
#: condition that used to corrupt smem; the second is the exact-fit control.
_PAGED_RACE_GEOMETRIES = [
    # head_dim 32 -> smem_k_block 32 -> 128*8/32 = 32 rows per pass.
    (64, 2, 16),  # 32 rows vs page 16 -> used to spill 16 rows
    (64, 2, 32),  # exact fit
    # head_dim 64 -> smem_k_block 64 -> 128*8/64 = 16 rows per pass.
    (256, 4, 8),  # 16 rows vs page 8 -> used to spill 8 rows (production width!)
    (256, 4, 16),  # exact fit, the shipped default
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")
@pytest.mark.parametrize("dim,heads,block_size", _PAGED_RACE_GEOMETRIES)
def test_paged_load_is_race_free_across_block_sizes(dim, heads, block_size):
    """Paged K/V loading must be deterministic when copy rows exceed page height.

    Partitioning each page independently once let surplus copy rows overlap the
    next page. Eager and captured self-consistency detect the race without a
    numerical oracle, including non-default low-latency page sizes.
    """
    runs = _drive_capture(dim, heads, batch=2, block_size=block_size)
    assert runs["eager_vs_eager"] == 0.0, f"eager path is not deterministic: {runs}"
    assert runs["graph_vs_graph"] == 0.0, f"capture is not reproducible: {runs}"
    assert runs["graph_vs_eager"] == 0.0, f"graph diverged from eager: {runs}"


class _StubAttMgr:
    """Minimal ``AttentionCacheManager`` surface for a capture-only test."""

    num_layers = 1

    def __init__(self):
        dev = torch.device("cuda")
        self.block_table = torch.zeros(4, 8, dtype=torch.int32, device=dev)
        self.cache_seqlens = torch.zeros(4, dtype=torch.int32, device=dev)
        self._persistent_caches = [
            SimpleNamespace(
                k_cache=torch.zeros(8, 16, 1, 8, device=dev),
                v_cache=torch.zeros(8, 16, 1, 8, device=dev),
                block_size=16,
            )
        ]


def test_paged_backend_gates_capacity_exhausted_stream():
    """An out-of-cache stream must be flagged, not dispatched into the forward.

    Regression: with unlimited history the pool eventually has no free block, and
    the allocator raised ``BlockPool exhausted`` from inside the encoder forward.
    The model stub's ``forward_chunk_paged`` raises, so reaching it fails the test.
    """
    backend, _model = _paged_backend("log_probs")
    req = _make_request(stream_id=0, feature_buffer=torch.zeros(1024, 80))
    req.feature_frames = 1024
    req.feature_cursor = 0
    backend.allocate(req)

    # Drain the pool behind the manager's back so the next chunk has nowhere to go.
    pool = backend.block_pool
    pool.allocate(pool.num_free_blocks)

    results = backend.forward_step([req])
    assert results == {}
    assert req.cache_exhausted is True


@pytest.mark.parametrize(
    "kw, chunks",
    [
        ({}, 8),  # min(the 8 blocks a row of the table has, 32 blocks / 2 streams)
        ({"max_batch_size": 8}, 4),
        ({"num_left_chunks": 2}, None),
        ({"recycle": True}, None),
    ],
    ids=["block table", "share of the pool", "bounded history", "recycled history"],
)
def test_only_a_cache_that_grows_limits_a_stream(kw, chunks):
    """A front-end keeps what it sends past a place its stream may be ended at, so
    it has to be told where that is, and that there is none."""
    backend, _model = _paged_backend("log_probs", **kw)
    assert backend.max_stream_chunks == chunks


class TestPositionTableCoversTheStream:
    """Every position a stream can reach is in the encoder's positional table.

    The paged runtime declared its bound from the table rather than from the
    stream: it capped the declared positions at the table's size, so the encoder
    kept its plain gather while a stream cached past the table, and the gather
    clamps its index.  Every position past the table then read the table's last
    row, which is a wrong encoding and no error.  It was reachable whenever a
    stream could cache more than ``max_len`` frames, which a VRAM-derived pool
    allows at any batch width (8192 frames against WeNet's 5000 rows).
    """

    ROWS = 50  # far below what one stream can cache in ``_paged_backend``

    def _backend(self, num_left_chunks: int = -1):
        from oasr.cache import CacheConfig
        from oasr.engine.streaming_backend.paged import PagedStreamingBackend
        from oasr.models.conformer.model import RelPositionalEncoding

        class _Encoder(_RoutingEncoderStub):
            def __init__(self, pos_enc):
                self.embed = SimpleNamespace(pos_enc=pos_enc)

        class _Model(_RoutingModelStub):
            pass

        model = _Model()
        model.encoder = _Encoder(RelPositionalEncoding(16, max_len=self.ROWS))
        cache_cfg = CacheConfig(
            num_layers=2,
            n_kv_head=4,
            head_dim=16,
            hidden_dim=64,
            kernel_size=15,
            chunk_size=16,
            num_left_chunks=num_left_chunks,
            block_size_frames=16,
            max_num_blocks=32,
            max_blocks_per_seq=8,
            max_batch_size=2,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        cfg = SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            chunk_size=16,
            use_cuda_graphs=False,
            feature_config=SimpleNamespace(output_dim=80),
            streaming_graph_pad_batch=None,
        )
        PagedStreamingBackend(model, cfg, cache_cfg, consumes="log_probs")
        return model.encoder.embed.pos_enc, cache_cfg

    def test_the_table_reaches_the_last_position_a_stream_can_cache(self):
        from oasr.models.conformer.model import RelPositionalEncoding

        pos_enc, cache_cfg = self._backend()
        reach = cache_cfg.max_stream_frames + cache_cfg.chunk_size
        assert reach > self.ROWS
        assert pos_enc.pe.size(1) >= reach

        # The key positions of a stream at full cache, as the paged forward asks.
        got = pos_enc.position_encoding(torch.tensor([0]), reach)
        want = RelPositionalEncoding(16, max_len=reach).pe
        torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
        assert not torch.equal(got[0, self.ROWS], got[0, self.ROWS - 1])

    def test_with_eviction_the_rows_are_computed(self):
        """Evicting history moves positions without limit, so there is no bound."""
        pos_enc, _ = self._backend(num_left_chunks=2)
        assert pos_enc.pe.size(1) == self.ROWS
        assert pos_enc._offsets_may_pass_table  # noqa: SLF001


class TestOfflineModeSkipsTheStreamingBackend:
    """``service_mode="offline"`` must not build the paged backend (H13).

    ``service_mode`` pins the engine to one executor for its lifetime and rejects
    mismatched requests at admission, so an offline engine can never reach a
    streaming forward — yet ``ModelRunner`` used to build the real backend anyway,
    which constructs ``BlockPool`` + ``AttentionCacheManager`` + ``CnnCacheManager``
    (~0.4 GB of VRAM at the defaults) and holds them for the process lifetime.  That
    lands on exactly the offline / speech-LLM deployments where VRAM is tightest.
    """

    def _spy(self, monkeypatch):
        from oasr.engine import model_runner as mr

        seen = {}

        def _fake_build(kind, model, config, cache_config, **kw):
            seen["kind"] = kind
            seen["cache_config"] = cache_config
            return SimpleNamespace(decoding_window=0, stride=0)

        monkeypatch.setattr(mr, "build_streaming_backend", _fake_build)
        return mr, seen

    def _model(self, streaming_kind):
        return SimpleNamespace(encoder=SimpleNamespace(streaming_kind=streaming_kind))

    @staticmethod
    def _cfg(service_mode):
        """Minimal config ``ModelRunner.__init__`` reads.

        ``use_cuda_graphs=False`` keeps the offline-forward capture cache out of
        these tests: they are about which *streaming* backend gets selected, and
        a stub model has no forward to capture.
        """
        return SimpleNamespace(
            service_mode=service_mode, use_cuda_graphs=False, use_offline_cuda_graphs=False
        )

    @pytest.mark.parametrize("encoder_kind", ["paged", "slot", "stateful"])
    def test_offline_mode_selects_the_no_op_backend(self, monkeypatch, encoder_kind):
        mr, seen = self._spy(monkeypatch)
        cfg = self._cfg("offline")
        mr.ModelRunner(self._model(encoder_kind), cfg, object())
        assert seen["kind"] == "none"

    @pytest.mark.parametrize("encoder_kind", ["paged", "slot", "stateful"])
    def test_streaming_mode_still_selects_the_encoders_own_backend(self, monkeypatch, encoder_kind):
        mr, seen = self._spy(monkeypatch)
        cfg = self._cfg("streaming")
        mr.ModelRunner(self._model(encoder_kind), cfg, object())
        assert seen["kind"] == encoder_kind

    def test_offline_only_encoder_is_unchanged(self, monkeypatch):
        mr, seen = self._spy(monkeypatch)
        cfg = self._cfg("streaming")
        mr.ModelRunner(self._model("none"), cfg, None)
        assert seen["kind"] == "none"
        assert seen["cache_config"] is None


def test_no_streaming_backend_accepts_a_missing_cache_config():
    """An offline-only encoder reports ``cache_spec is None``, so the engine has no
    ``CacheConfig`` to hand down — the placeholder backend must take that."""
    backend = build_streaming_backend("none", object(), object(), None)
    assert backend.decoding_window == 0
    assert backend.stride == 0
    with pytest.raises(NotImplementedError, match="does not support streaming"):
        backend.forward_step([])


# ---------------------------------------------------------------------------
# reset() — the turn-boundary primitive (AGENTS.md rule 13)
# ---------------------------------------------------------------------------


def _tiny_paged_conformer(
    *, graphs: bool, num_left_chunks: int = -1, dtype=torch.float16, max_blocks_per_seq: int = 32
):
    """A real causal Conformer (random weights) on the paged runtime, on CUDA."""
    from oasr.cache.types import CacheConfig
    from oasr.engine.streaming_backend.paged import PagedStreamingBackend
    from oasr.models.conformer.config import ConformerEncoderConfig, ConformerModelConfig
    from oasr.models.conformer.model import ConformerModel

    chunk = 16
    torch.manual_seed(7)
    model = (
        ConformerModel.from_config(
            ConformerModelConfig(
                encoder=ConformerEncoderConfig(
                    input_size=80,
                    output_size=256,  # head_dim 64, the shipped FMHA geometry
                    num_blocks=2,
                    attention_heads=4,
                    linear_units=256,
                    cnn_module_kernel=15,
                    causal=True,
                    embed_layer_norm=False,
                ),
                vocab_size=32,
            )
        )
        .eval()
        .to(device="cuda", dtype=dtype)
    )
    spec = model.cache_spec
    cache_cfg = CacheConfig(
        num_layers=spec.num_layers,
        n_kv_head=spec.n_kv_head,
        head_dim=spec.head_dim,
        hidden_dim=spec.hidden_dim,
        kernel_size=spec.conv_kernel_size,
        chunk_size=chunk,
        num_left_chunks=num_left_chunks,
        block_size_frames=chunk,
        max_num_blocks=max(128, 2 * max_blocks_per_seq),
        max_blocks_per_seq=max_blocks_per_seq,
        max_batch_size=2,
        device=torch.device("cuda"),
        dtype=dtype,
    )
    cfg = SimpleNamespace(device="cuda", dtype=dtype, chunk_size=chunk, use_cuda_graphs=graphs)
    return PagedStreamingBackend(model, cfg, cache_cfg)


class TestTheCacheKeyIsTheCachedLength:
    """``cache_t1`` is the history a stream *holds*, so eviction keeps it bounded.

    It used to be the largest encoder offset, which equals the cached length only
    until history is evicted (``num_left_chunks >= 0``, or recycled history) and
    then grows for the life of the stream.  Nothing fails: the attention mask
    comes from ``cache_seqlens``, so the output is right either way.  What grew
    was the graph key -- a fresh bucket every 64 frames, captured on a live tick
    (51 buckets in 200 chunks on a real Conformer), until the cache saturated and
    the stream ran eager for good -- and the relative-position bias, as wide as
    the stream is old, on every chunk.  The outputs are bit-identical to the old
    ones on the GPU; these tests pin the key.
    """

    CHUNKS = 200

    def _drive(self, num_left_chunks, recycle=False, chunks=CHUNKS):
        backend, _ = _paged_backend(
            "log_probs", max_batch_size=1, num_left_chunks=num_left_chunks, recycle=recycle
        )
        seen = []

        def chunk_forward(xs, offsets, caches, cnn_cache, cache_t1=0):
            held = int(caches[0].cache_seqlens.max())  # what the rows really hold
            seen.append(
                {
                    "cache_t1": cache_t1,
                    "held": held,
                    "offset": int(offsets.max()),
                    "kernel_extent": caches[0].host_seqlen_max,
                }
            )
            return xs.new_zeros(xs.size(0), 16, 3)  # one chunk of encoder frames

        class _RecordingGraphs:
            """The graph branch on CPU: note the key, decline, run eager."""

            def replay(self, batch, frames, bucket, **_):
                seen.append({"bucket": bucket})

        backend._chunk_forward = chunk_forward  # noqa: SLF001
        backend._use_cuda_graphs = True  # noqa: SLF001
        backend._graph_cache = _RecordingGraphs()  # noqa: SLF001
        req = _make_request(0, torch.zeros(backend.decoding_window + backend.stride * chunks, 80))
        backend.allocate(req)
        for _ in range(chunks):
            backend.forward_step([req])
        forwards = [s for s in seen if "cache_t1" in s]
        buckets = [s["bucket"] for s in seen if "bucket" in s]
        return backend, req, forwards, buckets

    @pytest.mark.parametrize(
        "num_left_chunks, recycle",
        [(2, False), (3, False), (-1, True)],
        ids=["left2", "left3_off_tile", "recycled"],
    )
    def test_eviction_keeps_the_key_on_the_ladder(self, num_left_chunks, recycle):
        from oasr.engine.graph_cache import pick_cache_bucket

        backend, req, forwards, buckets = self._drive(num_left_chunks, recycle)
        assert req.offset == 16 * self.CHUNKS, "the stream ran past its window"

        # The encoder is handed the rung of what the batch holds, never its age.
        ladder = backend.cache_bucket_ladder
        assert all(f["cache_t1"] == pick_cache_bucket(f["held"], ladder) for f in forwards)
        visible = (backend._cache_config.max_logical_blocks - 1) * 16  # noqa: SLF001
        assert max(f["held"] for f in forwards) == visible

        # Every key is a rung the pre-warm captures, so none lands on a live tick.
        assert len(buckets) == self.CHUNKS
        assert set(buckets) <= set(ladder), (sorted(set(buckets)), sorted(ladder))

    def test_without_eviction_the_key_still_follows_the_offset(self):
        """The control: whole history kept, so held length and offset coincide."""
        from oasr.engine.graph_cache import pick_cache_bucket

        backend, req, forwards, buckets = self._drive(-1, chunks=6)
        assert [f["held"] for f in forwards] == [16 * i for i in range(6)]
        assert all(f["offset"] == f["held"] for f in forwards)
        ladder = backend.cache_bucket_ladder
        assert all(f["cache_t1"] == pick_cache_bucket(f["held"], ladder) for f in forwards)
        assert set(buckets) <= set(ladder)

    @pytest.mark.parametrize(
        "num_left_chunks, recycle",
        [(-1, False), (2, False), (3, False), (-1, True)],
        ids=["whole_history", "left2", "left3_off_tile", "recycled"],
    )
    def test_the_eager_fallback_runs_at_the_graphs_width(self, num_left_chunks, recycle):
        """A declined replay (a saturated cache, a failed capture) runs eager at the
        same rung the graph is keyed on, kernel extent included.

        The eager branch used to run at the exact cached length.  The width sizes
        the positional projection and the bias matmul, so whether a shape had been
        captured changed the arithmetic: in fp32 (cuBLAS) a 2.5-minute U2++ stream
        differed on 909 of 991 chunks between graph and fallback.
        """
        _, _, forwards, buckets = self._drive(num_left_chunks, recycle, chunks=40)
        assert [f["cache_t1"] for f in forwards] == buckets
        assert all(f["kernel_extent"] == f["cache_t1"] for f in forwards)

    def test_the_single_path_keys_on_the_cached_length_too(self):
        """``_forward_single`` reads the same helper; drive it past the window."""
        backend, req, _, _ = self._drive(2, chunks=10)
        seen = []
        backend._chunk_forward = lambda xs, offs, caches, cnn, cache_t1=0: (  # noqa: SLF001
            seen.append((cache_t1, caches[0].host_seqlen_max, int(caches[0].cache_seqlens.max())))
            or xs.new_zeros(1, 16, 3)
        )
        backend._forward_single(  # noqa: SLF001
            req, backend.decoding_window, backend.stride, backend._context, {}  # noqa: SLF001
        )
        # The rung that holds the 16 cached frames, as the graph would be keyed.
        assert seen == [(64, 64, 16)], seen
        assert req.offset == 16 * 11

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
    @pytest.mark.parametrize("graphs", [False, True], ids=["eager", "cuda_graphs"])
    def test_bounding_the_key_does_not_change_what_is_decoded(self, graphs):
        """Columns past the cached length are masked, so the narrower key decodes alike.

        The reference keys on the offset, as the backend used to, so by the last
        chunk it hands the encoder a key extent ~20x what the stream holds.  The two
        agreed bit for bit on sm_120; the bound is the fp16 ladder because the
        narrower positional projection may select another GEMM tile elsewhere.

        The positional projection is scaled up so the oracle can see a positional
        mistake at all: at random initialisation a key one tile *short* of what the
        stream holds moved the log-probs by ~3 fp16 ulps, inside the ladder, and
        scaled it moves them by ~0.2.
        """
        from helpers import tol

        torch.manual_seed(21)
        backend = _tiny_paged_conformer(graphs=graphs, num_left_chunks=2)
        with torch.no_grad():
            for layer in backend._model.encoder.encoders:  # noqa: SLF001
                layer.self_attn.linear_pos.weight.mul_(16.0)
        feats = torch.randn(
            backend.decoding_window + backend.stride * 24, 80, dtype=torch.float16, device="cuda"
        )

        def run(key_on_offset: bool):
            req = _make_request(int(key_on_offset), feats)
            backend.allocate(req)
            if key_on_offset:
                backend._cache_t1 = lambda _sids: req.offset  # noqa: SLF001
            outs = [backend.forward_step([req])[req.request_id].clone() for _ in range(24)]
            backend.__dict__.pop("_cache_t1", None)
            backend.free(req)
            return outs

        bounded, unbounded = run(False), run(True)
        for step, (a, b) in enumerate(zip(bounded, unbounded)):
            torch.testing.assert_close(a, b, **tol(torch.float16), msg=f"chunk {step}")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"])
    def test_a_declined_replay_decodes_as_the_graph_does(self, dtype):
        """Graph replay and the eager fallback are the same arithmetic, bit for bit.

        The fallback is what runs when the capture cache is saturated or a shape
        failed to capture, so it must not decode differently from the graph it
        stands in for.  Past the ladder's knee a rung is up to 1.5x the cached
        length, wide enough for the width-sized matmuls to pick other kernels: two
        streams, the second opened 7 chunks late so their lengths differ, reach
        768 cached frames.  On the exact-width fallback 30 of 89 fp32 outputs
        differed; fp16 is a control (OASR's kernels agreed at either width).
        """
        chunks, late = 48, 7

        def run(decline: bool):
            backend = _tiny_paged_conformer(graphs=True, dtype=dtype, max_blocks_per_seq=80)
            gen = torch.Generator(device="cuda").manual_seed(5)
            n = backend.decoding_window + backend.stride * chunks
            first, second = (
                _make_request(i, torch.randn(n, 80, dtype=dtype, device="cuda", generator=gen))
                for i in range(2)
            )
            backend.allocate(first)
            if decline:
                backend._graph_cache.replay = lambda *a, **k: None  # noqa: SLF001
            outs = []
            for step in range(chunks):
                if step == late:
                    backend.allocate(second)
                reqs = [first, second] if step >= late else [first]
                res = backend.forward_step(reqs)
                outs.append([res[r.request_id].clone() for r in reqs if r.request_id in res])
            return outs

        replayed, eager = run(False), run(True)
        for step, (got, want) in enumerate(zip(eager, replayed)):
            assert len(got) == len(want), f"chunk {step}"
            for a, b in zip(got, want):
                assert torch.equal(a, b), f"chunk {step}: max |diff| {(a - b).abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
class TestSharedPositions:
    """One position table for the batch, while every row's keys start at position 0.

    A stream's first key sits at ``offset - cache_seqlens``: zero while it holds
    its whole history.  Building one table per stream then copied the same rows
    ``B`` times and projected and scored each copy -- a cost growing with how
    long the streams had run (at B = 64 a forward took 18.8 ms with 8192 cached
    frames, 1.8 ms on the shared table).  The host knows when every row starts at
    0, so it says so per forward, and the graph key carries the mode.
    """

    def test_declared_only_where_no_history_is_evicted(self):
        assert _tiny_paged_conformer(graphs=False)._shared_positions  # noqa: SLF001
        evicting = _tiny_paged_conformer(graphs=False, num_left_chunks=2)
        assert not evicting._shared_positions  # noqa: SLF001
        # An encoder that does not declare the keyword is never handed it.
        backend, _ = _paged_backend("log_probs")
        assert not backend._shared_positions  # noqa: SLF001

    def test_a_row_whose_keys_do_not_start_at_zero_is_not_shared(self):
        backend = _tiny_paged_conformer(graphs=False)
        feats = torch.zeros(backend.decoding_window + backend.stride, 80, device="cuda")
        a, b = _make_request(0, feats), _make_request(1, feats)
        backend.allocate(a)
        backend.allocate(b)
        assert backend._positions_shared([a, b])  # noqa: SLF001
        b.offset += 16  # what an evicted stream looks like to the host
        assert not backend._positions_shared([a, b])  # noqa: SLF001
        assert backend._positions_shared([a])  # noqa: SLF001

    @pytest.mark.parametrize("graphs", [False, True], ids=["eager", "cuda_graphs"])
    def test_the_shared_table_decodes_as_the_per_stream_tables(self, graphs):
        """Two streams of different lengths, opened apart; every chunk, every row.

        The positional projection is scaled up, as in the cache-key test above, so
        a table off by one position moves the log-probs well past rounding.
        """
        chunks, late = 20, 5

        def run(shared: bool):
            backend = _tiny_paged_conformer(graphs=graphs)
            backend._shared_positions = shared  # noqa: SLF001
            with torch.no_grad():
                for layer in backend._model.encoder.encoders:  # noqa: SLF001
                    layer.self_attn.linear_pos.weight.mul_(16.0)
            gen = torch.Generator(device="cuda").manual_seed(11)
            n = backend.decoding_window + backend.stride * chunks
            first, second = (
                _make_request(
                    i, torch.randn(n, 80, dtype=torch.float16, device="cuda", generator=gen)
                )
                for i in range(2)
            )
            backend.allocate(first)
            seen = []
            forward = backend._chunk_forward  # noqa: SLF001

            def spy(*a, **k):
                seen.append(bool(k.get("shared_positions", False)))
                return forward(*a, **k)

            backend._chunk_forward = spy  # noqa: SLF001
            if backend._graph_cache is not None:  # noqa: SLF001
                backend._graph_cache._chunk_forward = spy  # noqa: SLF001
            outs = []
            for step in range(chunks):
                if step == late:
                    backend.allocate(second)
                reqs = [first, second] if step >= late else [first]
                res = backend.forward_step(reqs)
                outs.append([res[r.request_id].clone() for r in reqs])
            keys = set(backend._graph_cache._captured) if graphs else set()  # noqa: SLF001
            return outs, seen, keys

        shared, seen_shared, keys_shared = run(True)
        per_stream, seen_per_stream, keys_per_stream = run(False)
        assert seen_shared and all(seen_shared)
        assert seen_per_stream and not any(seen_per_stream)
        if graphs:
            assert keys_shared and all(k[3] is True for k in keys_shared)
            assert keys_per_stream and all(k[3] is False for k in keys_per_stream)
        for step, (got, want) in enumerate(zip(shared, per_stream)):
            for a, b in zip(got, want):
                assert torch.equal(a, b), f"chunk {step}: max |diff| {(a - b).abs().max().item()}"


class TestBackendReset:
    """Cache and position rewind together, or not at all.

    Rule 13's failure mode is that halving it still produces a transcript: reset
    the cache but keep ``offset`` and the next chunk is spliced onto the old
    turn's positions; keep the cache and reset ``offset`` and the encoder attends
    over another turn's frames at the wrong distances.  Neither raises.
    """

    def test_the_paged_backend_rewinds_in_place(self):
        backend, _model = _paged_backend("log_probs")
        req = _make_request(stream_id=1, feature_buffer=torch.zeros(64, 80))
        backend.allocate(req)
        slot = req.slot_id
        assert slot is not None

        backend._att_mgr.prepare_chunk(1)  # noqa: SLF001
        backend._att_mgr.commit_chunk_paged(1, chunk_frames=16)  # noqa: SLF001
        req.offset = 16
        free_before = backend._att_mgr._pool.num_free_blocks  # noqa: SLF001

        backend.reset(req)
        assert req.offset == 0, "the position half of rule 13 was skipped"
        assert req.slot_id == slot, "a turn boundary must not churn the slot"
        assert backend._att_mgr._pool.num_free_blocks == free_before + 1  # noqa: SLF001
        assert int(backend._att_mgr.cache_seqlens[slot].item()) == 0

        # Still a live stream: freeing must still work, and give the slot back.
        backend.free(req)
        assert req.slot_id is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
    @pytest.mark.parametrize("graphs", [False, True], ids=["eager", "cuda_graphs"])
    def test_a_reset_paged_stream_decodes_as_a_fresh_one(self, graphs):
        """The composition rule 13 is about, with a bit-exact oracle.

        Resetting the KV blocks, the conv cache and ``offset`` has to add up to
        "this chunk begins a stream".  Anything less still produces log-probs:
        stale blocks are attended over at plausible distances, a carried conv
        cache smears one turn's left context into the next.  So the reference is
        a *different* stream fed the same chunks, and the two must agree exactly.

        Run under capture as well, because the graph reads ``cache_seqlens`` and
        the block table from the persistent rows the reset rewrites — a reset
        that took a new slot would leave the graph pointing at the old row.
        """
        dtype = torch.float16
        backend = _tiny_paged_conformer(graphs=graphs)
        window = backend.decoding_window

        torch.manual_seed(21)
        head = torch.randn(window * 2, 80, dtype=dtype, device="cuda") * 0.5
        tail = torch.randn(window * 2, 80, dtype=dtype, device="cuda") * 0.5

        reused = _make_request(0, torch.cat([head, tail]))
        backend.allocate(reused)
        for _ in range(2):
            backend.forward_step([reused])
        assert reused.offset > 0
        backend.reset(reused)
        assert reused.offset == 0 and reused.slot_id is not None
        reused.feature_cursor = window * 2  # what the gate advanced past
        got = [backend.forward_step([reused])[reused.request_id].clone() for _ in range(2)]

        fresh = _make_request(1, tail)
        backend.allocate(fresh)
        want = [backend.forward_step([fresh])[fresh.request_id].clone() for _ in range(2)]

        for step, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a, b), f"chunk {step} of the reset turn carried old state"
        for r in (reused, fresh):
            backend.free(r)

    def test_the_base_default_is_free_then_allocate(self):
        """A backend that fully initialises a stream in ``allocate`` needs no
        override, and the default must not forget the position."""
        from oasr.engine.streaming_backend.base import StreamingEncoderBackend

        class _Recording(StreamingEncoderBackend):
            streaming_kind = "recording"

            def __init__(self):
                self.calls = []

            def allocate(self, request):
                self.calls.append("allocate")

            def free(self, request):
                self.calls.append("free")

            def forward_step(self, requests):
                return {}

            @property
            def decoding_window(self):
                return 8

            @property
            def stride(self):
                return 8

        backend = _Recording()
        req = _make_request(stream_id=2, feature_buffer=torch.zeros(8, 80))
        req.offset = 40
        backend.reset(req)
        assert backend.calls == ["free", "allocate"]
        assert req.offset == 0
