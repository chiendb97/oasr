#!/usr/bin/env python3
"""Tests for the Whisper package: frontend, model, converter, aed strategy.

CPU tests use a tiny random Whisper (1 s window); the end-to-end engine tests
use the real ``openai/whisper-tiny`` snapshot at ``WHISPER_CKPT`` and skip
when it is absent.
"""

from dataclasses import replace

import assets
import pytest
import torch
from conftest import assert_native_weights_round_trip

from oasr.features import FeatureConfig
from oasr.features.whisper import batched_whisper_logmel
from oasr.models.whisper import WhisperModel, WhisperModelConfig

# Gated inputs are declared once in tests/assets.py; `declared()` gives the
# path the suite would use and the `requires_assets` marker does the gating,
# so a missing snapshot can be made fatal with --strict-assets.
WHISPER_CKPT = assets.declared("WHISPER_CKPT")
WAV_DIR = assets.declared("WAV_DIR")

#: Where the paged decoder KV sums in another order than the dense one even on
#: the MMA path: the CuTeDSL Sm80-class kernels (sm80/86/89), whose paged variant
#: differs from the dense one by one fp16 ulp of a logit from the third decode
#: step, at every page size (measured on A100 and L40S, 2026-11-30).  A kernel
#: issue, not a page-walk one -- a wrong page changes every logit -- so those
#: SMs take the one-ulp bound the decode kernel already does.
_PAGED_SUMS_DIFFER_SM = frozenset({80, 86, 89})


def _tiny_config(**overrides):
    base = {
        "vocab_size": 64,
        "d_model": 32,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "encoder_ffn_dim": 64,
        "decoder_ffn_dim": 64,
        "num_mel_bins": 80,
        "max_source_positions": 50,  # 1 s window → 100 frames → 50 positions
        "max_target_positions": 32,
        "decoder_start_token_id": 60,
        "eos_token_id": 61,
        "forced_decoder_ids": [(1, 62)],
        "suppress_tokens": [0, 1],
        "begin_suppress_tokens": [2],
    }
    base.update(overrides)
    return WhisperModelConfig(**base)


def _multilingual_config(**overrides):
    """A tiny config shaped like a *multilingual* Whisper prompt.

    ``[SOT, <|lang|>, <|task|>, <|notimestamps|>]`` — the four-token sequence
    whose language and task slots a per-request option substitutes.
    """
    base = {
        "forced_decoder_ids": [(1, 50), (2, 55), (3, 59)],
        "task_token_ids": {"transcribe": 55, "translate": 56},
        "language_token_ids": {"en": 50, "fr": 51, "de": 52},
    }
    base.update(overrides)
    return _tiny_config(**base)


# ---------------------------------------------------------------------------
# Log-mel frontend
# ---------------------------------------------------------------------------


class TestWhisperLogmel:
    CFG = FeatureConfig(feature_type="whisper_logmel", whisper_chunk_seconds=1.0)

    def test_shapes_and_true_lengths(self):
        wav = torch.randn(3, 12000) * 0.1
        feats, lens = batched_whisper_logmel(wav, torch.tensor([12000, 8000, 4000]), self.CFG)
        # Features always span the padded window; lengths carry the real
        # ceil(len/hop) frame counts (HF attention-mask semantics — the
        # Whisper encoder ignores them, the Qwen2-Audio tower masks by them).
        assert feats.shape == (3, 100, 80)
        assert lens.tolist() == [75, 50, 25]

    def test_normalization_range(self):
        wav = torch.randn(1, 16000) * 0.5
        feats, _ = batched_whisper_logmel(wav, torch.tensor([16000]), self.CFG)
        # (log10 clamped to [max-8, max] + 4) / 4 → span <= 2
        assert feats.max() - feats.min() <= 2.0 + 1e-5

    def test_padding_invariance(self):
        """Extra zero padding past the valid length must not change features."""
        torch.manual_seed(0)
        wav = torch.randn(4000) * 0.3
        a, _ = batched_whisper_logmel(wav.unsqueeze(0), torch.tensor([4000]), self.CFG)
        padded = torch.cat([wav, torch.randn(8000)]).unsqueeze(0)  # garbage tail
        b, _ = batched_whisper_logmel(padded, torch.tensor([4000]), self.CFG)
        assert torch.allclose(a, b, atol=1e-6)

    def test_batch_rows_independent(self):
        torch.manual_seed(1)
        w1, w2 = torch.randn(5000) * 0.2, torch.randn(7000) * 0.9
        both, _ = batched_whisper_logmel(
            torch.stack([torch.nn.functional.pad(w1, (0, 2000)), w2]),
            torch.tensor([5000, 7000]),
            self.CFG,
        )
        solo, _ = batched_whisper_logmel(w1.unsqueeze(0), torch.tensor([5000]), self.CFG)
        assert torch.allclose(both[0], solo[0], atol=1e-5)

    @pytest.mark.cuda
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_kernel_path_matches_the_torch_recipe(self, monkeypatch):
        """KG15: framing, cuFFT power, mel/log10 and per-row max floor."""
        monkeypatch.delenv("OASR_FEATURE_BACKEND", raising=False)
        torch.manual_seed(7)
        lengths = torch.tensor([16000, 7311, 997])
        waveforms = torch.zeros(3, 16000)
        for b, length in enumerate(lengths.tolist()):
            waveforms[b, :length] = torch.randn(length) * (0.1 + b * 0.2)

        expected, expected_lengths = batched_whisper_logmel(waveforms, lengths, self.CFG)
        got, got_lengths = batched_whisper_logmel(waveforms.cuda(), lengths.cuda(), self.CFG)
        assert torch.equal(got_lengths.cpu(), expected_lengths)
        torch.testing.assert_close(got.cpu(), expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.cuda
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_kernel_path_matches_the_torch_recipe_on_the_served_window(self):
        """The 1 s fixture above is not the shape anything serves.

        The projection tiles frames, so 3000 -- the real window, and not a
        whole number of tiles -- is the count whose tail predication matters.
        """
        cfg = FeatureConfig(feature_type="whisper_logmel", num_mel_bins=128)
        torch.manual_seed(21)
        lengths = torch.tensor([480000, 160000, 3201])
        waveforms = torch.zeros(3, 480000)
        for b, length in enumerate(lengths.tolist()):
            waveforms[b, :length] = torch.randn(length) * (0.1 + b * 0.2)

        expected, _ = batched_whisper_logmel(waveforms, lengths, cfg)
        got, _ = batched_whisper_logmel(waveforms.cuda(), lengths.cuda(), cfg)
        assert got.shape == (3, 3000, 128)
        torch.testing.assert_close(got.cpu(), expected, rtol=1e-4, atol=1e-4)

    # The mel table and the log/normalize constants are a *convention*, and a
    # parity oracle cannot see a convention error -- it feeds both sides the
    # same features.  Only an external implementation can, so this is the one
    # check that matters for correctness, and it has to run on the path the
    # engine actually takes.  80 mels is whisper-tiny .. large-v2; 128 is
    # large-v3 and Qwen2-Audio.
    @pytest.mark.parametrize("n_mels", [80, 128])
    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=[
                    pytest.mark.cuda,
                    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
                ],
            ),
        ],
    )
    def test_matches_transformers_feature_extractor(self, n_mels, device):
        transformers = pytest.importorskip("transformers")
        fe = transformers.WhisperFeatureExtractor(feature_size=n_mels)
        torch.manual_seed(2)
        wav = (torch.randn(24000) * 0.1).numpy()
        ref = torch.tensor(fe(wav, sampling_rate=16000, return_tensors="np").input_features[0])
        ours, _ = batched_whisper_logmel(
            torch.tensor(wav).unsqueeze(0).to(device),
            torch.tensor([len(wav)]).to(device),
            FeatureConfig(feature_type="whisper_logmel", num_mel_bins=n_mels),
        )
        assert torch.allclose(ours[0].t().cpu(), ref, atol=1e-3)


# ---------------------------------------------------------------------------
# Decoder incremental surface
# ---------------------------------------------------------------------------


class TestDecoderIncremental:
    def test_step_matches_prefill(self):
        """KV-cached step-by-step logits == one big teacher-forced prefill."""
        cfg = _tiny_config()
        torch.manual_seed(3)
        model = WhisperModel(cfg).eval()
        B, T_enc = 2, cfg.max_source_positions
        enc = torch.randn(B, T_enc, cfg.d_model)
        seq = torch.randint(3, 59, (B, 8))

        with torch.no_grad():
            # Reference: prefill over the whole sequence at once.
            ref_logits, _ = model.decoder.prefill(enc, seq)
            # Incremental: prefill the first 4, then step the remaining 4.
            logits, state = model.decoder.prefill(enc, seq[:, :4])
            for t in range(4, 8):
                logits, state = model.decoder.step(seq[:, t], state)
        assert torch.allclose(logits, ref_logits, atol=1e-4)

    def test_select_drops_rows(self):
        cfg = _tiny_config()
        torch.manual_seed(4)
        model = WhisperModel(cfg).eval()
        enc = torch.randn(3, cfg.max_source_positions, cfg.d_model)
        seq = torch.randint(3, 59, (3, 5))
        with torch.no_grad():
            _, state = model.decoder.prefill(enc, seq)
            state1 = model.decoder.select(state, torch.tensor([2]))
            logits1, _ = model.decoder.step(seq[2, -1:].expand(1), state1)
            _, solo = model.decoder.prefill(enc[2:3], seq[2:3])
            logits_solo, _ = model.decoder.step(seq[2, -1:], solo)
        assert torch.allclose(logits1, logits_solo, atol=1e-4)

    def test_capacity_prefill_matches_cat_growth(self):
        """Preallocating the KV must be logit-identical to growing it."""
        cfg = _tiny_config()
        torch.manual_seed(7)
        model = WhisperModel(cfg).eval()
        enc = torch.randn(2, cfg.max_source_positions, cfg.d_model)
        seq = torch.randint(3, 59, (2, 9))

        def run(capacity):
            with torch.no_grad():
                logits, state = model.decoder.prefill(enc, seq[:, :4], capacity=capacity)
                out = [logits.clone()]
                for t in range(4, 9):
                    logits, state = model.decoder.step(seq[:, t], state)
                    out.append(logits.clone())
            return out

        for grown, prealloc in zip(run(None), run(20)):
            torch.testing.assert_close(grown, prealloc)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestCrossAttentionCollector:
    """The word-timestamp pass built ``torch.tensor(heads, device=...)`` per
    captured layer -- a blocking copy, so the host waited out every layer
    queued so far before queuing the next.  It now picks heads with views."""

    @staticmethod
    def _pass(heads, collect_old=False):
        from oasr.models.whisper.model import WhisperDecoder

        torch.manual_seed(0)
        cfg = _tiny_config(decoder_layers=3, decoder_attention_heads=4, d_model=64)
        dec = WhisperDecoder(cfg).cuda().half().eval()
        enc = torch.randn(2, 50, cfg.d_model, device="cuda", dtype=torch.float16)
        ids = torch.randint(0, 60, (2, 7), device="cuda")
        return dec, enc, ids

    @pytest.mark.parametrize(
        "heads",
        [
            [(0, 1), (1, 0), (1, 3), (2, 2)],  # non-consecutive within a layer: a stack
            [(0, 1), (0, 2), (2, 0), (2, 1), (2, 2), (2, 3)],  # runs: slices
            [(2, 3), (0, 0), (2, 1)],  # out of order across and within layers
        ],
    )
    def test_the_alignment_heads_are_index_selects(self, heads):
        """Against the reference the collector used to compute."""
        import oasr.models.whisper.model as wm

        dec, enc, ids = self._pass(heads)
        with torch.inference_mode():
            got, logits = dec.cross_attention(enc, ids, heads, max_frames=40)

        def capture(self, layer_idx, attn, query, cross_k):
            wanted = self._by_layer.get(layer_idx)
            if not wanted:
                return
            idx = torch.tensor(sorted(set(wanted)), device=query.device)
            q = attn.attn.split_heads(attn.q_proj(query)).index_select(1, idx)
            k = cross_k.index_select(1, idx).to(q.dtype)
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.attn.softmax_scale
            probs = scores.softmax(dim=-1)[..., :40]
            for slot, head in enumerate(sorted(set(wanted))):
                self._got[(layer_idx, head)] = probs[:, slot]

        old = wm._CrossAttnCollector.capture
        wm._CrossAttnCollector.capture = capture
        try:
            with torch.inference_mode():
                want, want_logits = dec.cross_attention(enc, ids, heads, max_frames=40)
        finally:
            wm._CrossAttnCollector.capture = old
        assert torch.equal(got, want) and torch.equal(logits, want_logits)

    def test_no_sync(self):
        import warnings

        heads = [(0, 1), (1, 0), (1, 3), (2, 2)]
        dec, enc, ids = self._pass(heads)
        with torch.inference_mode():
            dec.cross_attention(enc, ids, heads, max_frames=40)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("warn")
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    dec.cross_attention(enc, ids, heads, max_frames=40)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        syncs = [w for w in caught if "synchroniz" in str(w.message).lower()]
        assert not syncs, [str(w.message) for w in syncs]


class TestDecoderMerge:
    """Two groups at *different* generation offsets sharing one forward.

    This is what per-row KV offsets buy: the merged arm feeds exactly the same
    tokens as two separate arms and must produce exactly the same logits, even
    though row 0 is five tokens in and row 2 is two.
    """

    @staticmethod
    def _model_and_inputs(seed=11):
        cfg = _tiny_config()
        torch.manual_seed(seed)
        model = WhisperModel(cfg).eval()
        enc = torch.randn(3, cfg.max_source_positions, cfg.d_model)
        prompt = torch.randint(3, 59, (3, 3))
        feed = torch.randint(3, 59, (3, 9))  # teacher-forced, identical per arm
        return model, enc, prompt, feed

    def _arms(self, model, enc, prompt, feed, pre_a, pre_b, post):
        """``(separate, merged)`` logit sequences over the last ``post`` steps."""
        dec = model.decoder

        def prefilled(rows, pre):
            logits, state = dec.prefill(enc[rows], prompt[rows], capacity=24)
            for t in range(pre):
                logits, state = dec.step(feed[rows, t], state)
            return logits, state

        with torch.no_grad():
            (la, sa), (lb, sb) = prefilled([0, 1], pre_a), prefilled([2], pre_b)
            separate = []
            for t in range(post):
                la, sa = dec.step(feed[[0, 1], pre_a + t], sa)
                lb, sb = dec.step(feed[[2], pre_b + t], sb)
                separate.append(torch.cat([la, lb], dim=0))

            (_la, sa), (_lb, sb) = prefilled([0, 1], pre_a), prefilled([2], pre_b)
            assert dec.can_merge(sa, sb)
            state = dec.merge(sa, sb)
            merged = []
            for t in range(post):
                toks = torch.cat([feed[[0, 1], pre_a + t], feed[[2], pre_b + t]])
                logits, state = dec.step(toks, state)
                merged.append(logits)
        return separate, merged

    def test_merged_rows_at_different_offsets_match_separate(self):
        model, enc, prompt, feed = self._model_and_inputs()
        separate, merged = self._arms(model, enc, prompt, feed, pre_a=5, pre_b=2, post=3)
        for want, got in zip(separate, merged):
            torch.testing.assert_close(want, got, atol=1e-5, rtol=1e-4)

    def test_merged_rows_at_the_same_offset_match_separate(self):
        model, enc, prompt, feed = self._model_and_inputs(seed=12)
        separate, merged = self._arms(model, enc, prompt, feed, pre_a=4, pre_b=4, post=4)
        for want, got in zip(separate, merged):
            torch.testing.assert_close(want, got, atol=1e-5, rtol=1e-4)

    def test_select_after_merge_keeps_each_rows_offset(self):
        """Retiring the *long* row must leave the short one at its own offset."""
        model, enc, prompt, feed = self._model_and_inputs(seed=13)
        dec = model.decoder

        def short_row_state():
            logits, state = dec.prefill(enc[[2]], prompt[[2]], capacity=24)
            for t in range(2):
                logits, state = dec.step(feed[[2], t], state)
            return state

        with torch.no_grad():
            _, sa = dec.prefill(enc[[0, 1]], prompt[[0, 1]], capacity=24)
            for t in range(5):
                _, sa = dec.step(feed[[0, 1], t], sa)
            # ``merge`` consumes both operands, so the reference runs first.
            want, _ = dec.step(feed[[2], 2], short_row_state())
            merged = dec.merge(sa, short_row_state())
            merged = dec.select(merged, torch.tensor([2]))  # keep only the short row
            assert merged["kv"].lens_host == [prompt.size(1) + 2]
            got, _ = dec.step(feed[[2], 2], merged)
        torch.testing.assert_close(want, got, atol=1e-5, rtol=1e-4)

    def test_a_consumed_state_says_so(self):
        """``merge`` releases both operands' tensors into the merged cache; using
        one afterwards must name that, not surface as a ``None`` key downstream."""
        model, enc, prompt, feed = self._model_and_inputs(seed=16)
        dec = model.decoder
        with torch.no_grad():
            _, sa = dec.prefill(enc[[0]], prompt[[0]], capacity=24)
            _, sb = dec.prefill(enc[[1]], prompt[[1]], capacity=24)
            dec.merge(sa, sb)
            with pytest.raises(RuntimeError, match="consumed by merge"):
                dec.step(feed[[0], 0], sa)

    def test_a_cat_grown_state_declares_itself_unmergeable(self):
        """Without a capacity buffer there is no room for a second offset, so the
        surface refuses rather than producing a silently wrong cache."""
        model, enc, prompt, _feed = self._model_and_inputs(seed=14)
        with torch.no_grad():
            _, grown = model.decoder.prefill(enc[[0]], prompt[[0]])
            _, sized = model.decoder.prefill(enc[[1]], prompt[[1]], capacity=24)
        assert not model.decoder.can_merge(grown, sized)

    @pytest.mark.cuda
    @pytest.mark.parametrize("decode_kernel", [False, True], ids=["mma", "decode_kernel"])
    @pytest.mark.parametrize("block_tokens", [8, 16, 64])
    def test_paged_storage_matches_dense(self, block_tokens, decode_kernel, monkeypatch):
        """Paging the decoder KV must not change a single logit -- on the MMA path.

        Both halves are paged: the self-attention, and the cross-attention over
        the encoder window (a 50-frame window here, so its last page is partial
        at every page size tested — the extent a row's ``kv_lens`` must bound).
        On CUDA in a **served** dtype, because that is the only way the paged
        attention kernel is reached at all: fp32 and CPU route to SDPA, where a
        launcher precondition — the block table's width against the kernel's K
        tile, say — is never tested.  Several page sizes because the kernel walks
        ``N_BLOCK // block_size`` pages per tile, so the page size is what decides
        how many of them one tile spans.

        Exactly equal on the MMA path, which is what the page-walk preconditions
        above concern.  Where the CUDA-core decode kernel serves the paged decode
        steps (``oasr.jit.fmha.DECODE_KERNEL_SM``) the paged cross-attention sums
        in another order than the dense one, which the waist hands to SDPA as an
        unmasked read, so the two agree to fp16 rounding: at most one ulp of the
        largest logit (|x| ~ 100 here, an ulp of 2**-4), measured -- tight enough
        that a wrong page, which changes every logit, still fails.  The CuTeDSL
        Sm80-class kernels take the same bound on the MMA path
        (``_PAGED_SUMS_DIFFER_SM``): their paged variant is one ulp off the dense.
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from oasr.cache.decoder_kv import DecoderKVCacheManager
        from oasr.jit import fmha as jf
        from oasr.jit.core import _get_target_sm

        if not decode_kernel:
            monkeypatch.setattr(jf, "DECODE_KERNEL_SM", ())
        sm = _get_target_sm()
        exact = sm not in jf.DECODE_KERNEL_SM and sm not in _PAGED_SUMS_DIFFER_SM

        cfg = _tiny_config(d_model=128, decoder_attention_heads=2, max_target_positions=64)
        torch.manual_seed(21)
        model = WhisperModel(cfg).eval().cuda().to(torch.float16)
        dec = model.decoder
        B, P, steps, cap = 2, 3, 12, 24
        enc = torch.randn(
            B, cfg.max_source_positions, cfg.d_model, device="cuda", dtype=torch.float16
        )
        prompt = torch.randint(3, 59, (B, P), device="cuda")
        feed = torch.randint(3, 59, (B, steps), device="cuda")
        mgr = DecoderKVCacheManager(
            DecoderKVCacheManager.build_pool(
                num_layers=cfg.decoder_layers,
                n_kv_head=cfg.decoder_attention_heads,
                head_dim=cfg.d_model // cfg.decoder_attention_heads,
                block_tokens=block_tokens,
                max_num_blocks=64,
                device=torch.device("cuda"),
                dtype=torch.float16,
            )
        )

        def run(manager):
            with torch.no_grad():
                logits, state = dec.prefill(enc, prompt, capacity=cap, kv_manager=manager)
                if manager is not None:
                    assert set(state) == {"kv", "cross"}, "the cross-attention was not paged"
                out = [logits.float().cpu()]
                for t in range(steps):
                    logits, state = dec.step(feed[:, t], state)
                    out.append(logits.float().cpu())
            return out

        for dense, paged in zip(run(None), run(mgr)):
            if exact:
                torch.testing.assert_close(dense, paged, atol=0, rtol=0)
            else:
                ulp = 2.0 ** (torch.frexp(dense.abs().max()).exponent.item() - 11)
                torch.testing.assert_close(dense, paged, atol=ulp, rtol=0)

    def test_a_different_encoder_window_declares_itself_unmergeable(self):
        """Dense, Whisper reads cross-attention unmasked over the whole window, so
        two groups whose windows differ cannot share a forward."""
        cfg = _tiny_config()
        torch.manual_seed(15)
        model = WhisperModel(cfg).eval()
        prompt = torch.randint(3, 59, (1, 3))
        with torch.no_grad():
            _, wide = model.decoder.prefill(
                torch.randn(1, cfg.max_source_positions, cfg.d_model), prompt, capacity=24
            )
            _, narrow = model.decoder.prefill(
                torch.randn(1, cfg.max_source_positions // 2, cfg.d_model), prompt, capacity=24
            )
        assert not model.decoder.can_merge(wide, narrow)

    @staticmethod
    def _cpu_pool(cfg, blocks=64, block_tokens=8):
        from oasr.cache.decoder_kv import DecoderKVCacheManager

        return DecoderKVCacheManager(
            DecoderKVCacheManager.build_pool(
                num_layers=cfg.decoder_layers,
                n_kv_head=cfg.decoder_attention_heads,
                head_dim=cfg.d_model // cfg.decoder_attention_heads,
                block_tokens=block_tokens,
                max_num_blocks=blocks,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )

    def test_paged_windows_of_different_widths_merge_and_stay_exact(self):
        """Paged, each row's window is its own ``kv_lens`` entry, so the width
        condition dense storage needs does not exist — and the merged forward
        must still give each row exactly what it got on its own."""
        cfg = _tiny_config()
        torch.manual_seed(17)
        model = WhisperModel(cfg).eval()
        dec = model.decoder
        mgr = self._cpu_pool(cfg)
        prompt = torch.randint(3, 59, (2, 3))
        feed = torch.randint(3, 59, (2, 4))
        wide_enc = torch.randn(1, cfg.max_source_positions, cfg.d_model)
        narrow_enc = torch.randn(1, cfg.max_source_positions // 2 + 3, cfg.d_model)

        def solo(enc, row):
            with torch.no_grad():
                _, st = dec.prefill(enc, prompt[[row]], capacity=24, kv_manager=mgr)
                out = []
                for t in range(4):
                    logits, st = dec.step(feed[[row], t], st)
                    out.append(logits)
            st["kv"].free()
            st["cross"].free()
            return torch.cat(out)

        want = [solo(wide_enc, 0), solo(narrow_enc, 1)]
        free0 = mgr.pool.num_free_blocks
        with torch.no_grad():
            _, a = dec.prefill(wide_enc, prompt[[0]], capacity=24, kv_manager=mgr)
            _, b = dec.prefill(narrow_enc, prompt[[1]], capacity=24, kv_manager=mgr)
            assert dec.can_merge(a, b)
            state = dec.merge(a, b)
            assert state["cross"].lens_host == [wide_enc.size(1), narrow_enc.size(1)]
            got = []
            for t in range(4):
                logits, state = dec.step(feed[:, t], state)
                got.append(logits)
        for row in (0, 1):
            torch.testing.assert_close(
                torch.stack([g[row] for g in got]), want[row], atol=1e-5, rtol=1e-4
            )
        state["kv"].free()
        state["cross"].free()
        assert mgr.pool.num_free_blocks == free0 and mgr.num_active() == 0

    def test_a_refused_cross_window_leaks_no_self_attention_pages(self):
        """The two halves are reserved separately; a pool that can hold a row's
        self-attention but not its cross-attention window must refuse the batch
        whole, with nothing left mapped."""
        from oasr.cache.decoder_kv import DecoderKvExhausted

        cfg = _tiny_config()
        model = WhisperModel(cfg).eval()
        # 3 pages of 8 tokens: enough for a 24-position self-attention ceiling,
        # not also for a 50-frame window (7 pages).
        mgr = self._cpu_pool(cfg, blocks=3)
        enc = torch.randn(1, cfg.max_source_positions, cfg.d_model)
        prompt = torch.randint(3, 59, (1, 3))
        with torch.no_grad(), pytest.raises(DecoderKvExhausted):
            model.decoder.prefill(enc, prompt, capacity=24, kv_manager=mgr)
        assert mgr.pool.num_free_blocks == 3 and mgr.num_active() == 0


@pytest.mark.cuda
class TestWhisperStepGraphs:
    """A captured Whisper step reads both paged halves through static buffers.

    What must hold is the graph cache's contract, now with a side cache in the
    state: replay is **bit-identical** to the eager paged step it replaces
    (rule 11 — the same kernels, since routing is a function of shapes), and a
    state still carrying dense cross-attention K/V is refused rather than
    captured with a pointer into one batch's tensors.
    """

    @staticmethod
    def _setup(rows=3):
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from oasr.cache.decoder_kv import DecoderKVCacheManager

        cfg = _tiny_config(d_model=128, decoder_attention_heads=2, max_target_positions=64)
        torch.manual_seed(31)
        model = WhisperModel(cfg).eval().cuda().to(torch.float16)
        mgr = DecoderKVCacheManager(
            DecoderKVCacheManager.build_pool(
                num_layers=cfg.decoder_layers,
                n_kv_head=cfg.decoder_attention_heads,
                head_dim=cfg.d_model // cfg.decoder_attention_heads,
                block_tokens=16,
                max_num_blocks=128,
                device=torch.device("cuda"),
                dtype=torch.float16,
            )
        )
        enc = torch.randn(
            rows, cfg.max_source_positions, cfg.d_model, device="cuda", dtype=torch.float16
        )
        prompt = torch.randint(3, 59, (rows, 3), device="cuda")
        feed = torch.randint(3, 59, (rows, 20), device="cuda")
        return model.decoder, mgr, enc, prompt, feed

    def _roll(self, dec, mgr, enc, prompt, feed, graphs=None):
        out = []
        with torch.no_grad():
            _, state = dec.prefill(enc, prompt, capacity=40, kv_manager=mgr)
            for t in range(feed.size(1)):
                if graphs is None:
                    logits, state = dec.step(feed[:, t], state)
                else:
                    logits = graphs.step(feed[:, t], state)
                    assert logits is not None, "the paged Whisper step was not captured"
                    state["kv"].commit(1)
                out.append(logits.float().cpu())
        state["kv"].free()
        state["cross"].free()
        return out

    def test_replay_is_bit_identical_to_the_eager_paged_step(self):
        """20 steps cross a 16-token page, so the self-attention table grows
        mid-run while the cross table stays put — both refilled every replay."""
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        dec, mgr, enc, prompt, feed = self._setup()
        eager = self._roll(dec, mgr, enc, prompt, feed)
        graphs = DecoderStepGraphCache(dec, mgr, width_pages=1)
        replayed = self._roll(dec, mgr, enc, prompt, feed, graphs)
        for want, got in zip(eager, replayed):
            assert torch.equal(want, got)
        # 3 prompt tokens + 20 steps: the table is one page until position 16,
        # then two.
        widths = sorted(key[1] for key in graphs._captured)  # noqa: SLF001
        assert widths == [1, 2], "the self-attention table's page growth was not keyed"
        assert {key[2] for key in graphs._captured} == {
            4
        }  # 50 frames / 16 = 4 pages  # noqa: SLF001

    def test_a_dense_cross_attention_state_is_refused(self):
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        dec, mgr, enc, prompt, feed = self._setup(rows=1)
        graphs = DecoderStepGraphCache(dec, mgr)
        with torch.no_grad():
            _, paged = dec.prefill(enc, prompt, capacity=40, kv_manager=mgr)
            _, dense = dec.prefill(enc, prompt, capacity=40)
        assert graphs.capturable(paged)
        assert not graphs.capturable(dense)
        # The self-attention half alone is paged here, but the step would still
        # read the dense cross K/V, so the whole state is what is refused.
        mixed = {"kv": paged["kv"], "cross_k": dense["cross_k"], "cross_v": dense["cross_v"]}
        assert not graphs.capturable(mixed)
        assert graphs.step(feed[:, 0], mixed) is None
        paged["kv"].free()
        paged["cross"].free()


# ---------------------------------------------------------------------------
# Several greedy steps per replay (the decoder loop graph)
# ---------------------------------------------------------------------------


def _loop_strategy(loop_steps, *, suppress_eos=False, readahead=True, device="cuda"):
    """The AED strategy over a tiny fp16 Whisper with paged KV and graphs on."""
    from oasr.engine.config import EngineConfig
    from oasr.engine.decode.aed import AedDecodeStrategy
    from oasr.engine.decode.detokenize import Detokenizer

    torch.manual_seed(7)
    suppress = [0, 1, 61] if suppress_eos else [0, 1]
    cfg = _tiny_config(
        d_model=128, decoder_attention_heads=2, max_target_positions=64, suppress_tokens=suppress
    )
    model = WhisperModel(cfg).eval().to(device=device, dtype=torch.float16)
    strat = AedDecodeStrategy(
        EngineConfig(ckpt_dir="x", device=device, dtype=torch.float16, max_decode_slots=8),
        Detokenizer(None, None),
        model,
    )
    strat.options = replace(
        strat.options, loop_steps=loop_steps, loop_readahead=readahead, kv_block_tokens=16
    )
    # Loop at every width from the first step: these tests are about the loop,
    # not about the timing that decides whether to use it.
    strat._loop_verdict = {1 << i: True for i in range(8)}
    return strat


def _capped_requests(caps, start=0):
    from oasr.engine.request import DecodingOptions, Request

    return [
        Request(
            audio=torch.zeros(16000),
            request_id=f"r{start + i}",
            streaming=False,
            decoding=None if cap is None else DecodingOptions(max_new_tokens=cap),
        )
        for i, cap in enumerate(caps)
    ]


def _begin(strat, requests, enc):
    strat.begin_offline(requests, enc, torch.tensor([enc.size(1)] * len(requests)))


def _finals(strat):
    """Advance until nothing is pending: ``{request_id: (tokens, finish_reason)}``."""
    from oasr.engine.generation import StepBudget

    finals = {}
    for _ in range(200):
        if not strat.has_pending():
            break
        for out in strat.advance(StepBudget(max_steps=32)):
            if out.finished:
                finals[out.request_id] = (out.tokens[0], out.finish_reason)
    assert not strat.has_pending()
    return finals


def _drive_to_finals(strat, caps, enc):
    _begin(strat, _capped_requests(caps), enc)
    return _finals(strat)


@pytest.mark.cuda
class TestWhisperLoopGraphs:
    """Greedy steps replayed several at a time, with the selection on the device.

    The contract is the single-step path's: the same tokens and the same finish
    reasons.  Equality is exact when every row also leaves the batch at the same
    step on both paths, because the decoder then runs the same shapes and so the
    same kernels throughout; a row that ends mid-loop stays in the batch to the
    loop's end, which changes the shapes its neighbours run at.
    """

    @staticmethod
    def _enc(strat, rows):
        cfg = strat._mcfg
        g = torch.Generator(device="cuda").manual_seed(11)
        return torch.randn(
            rows,
            cfg.max_source_positions,
            cfg.d_model,
            device="cuda",
            dtype=torch.float16,
            generator=g,
        )

    def test_caps_on_loop_boundaries_decode_exactly_as_single_steps(self):
        """Every row runs to its cap (EOS suppressed), each cap a multiple of the
        loop width, so the batch shrinks at the same steps on both paths."""
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        caps = [4, 12, 20, None]
        single = _loop_strategy(0, suppress_eos=True)
        want = _drive_to_finals(single, caps, self._enc(single, len(caps)))
        # A fixed width (no read-ahead, so no timing-driven widths): every launch
        # is four steps and rows leave exactly where single steps leave them.
        looped = _loop_strategy(4, suppress_eos=True, readahead=False)
        got = _drive_to_finals(looped, caps, self._enc(looped, len(caps)))
        assert got == want
        assert single._loop_cache() is None
        assert looped._loop_graphs is not None and looped._loop_graphs.num_captured > 0
        assert [len(want[f"r{i}"][0]) for i in range(3)] == [4, 12, 20]
        assert {reason for _, reason in want.values()} == {"length"}

    def test_a_cap_inside_a_loop_shortens_the_loop(self):
        """A cap that is not a multiple of the loop width ends that row on its own
        step, with ``finish_reason="length"`` and exactly its cap of tokens."""
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        strat = _loop_strategy(8, suppress_eos=True)
        finals = _drive_to_finals(strat, [3, 11], self._enc(strat, 2))
        assert [len(finals[r][0]) for r in ("r0", "r1")] == [3, 11]
        assert {reason for _, reason in finals.values()} == {"length"}
        # The first launch is r0's room; none is wider than loop_steps.  (Which
        # widths follow depends on when the read-ahead learns r0 has ended.)
        steps = {key[3] for key in strat._loop_graphs._loops}  # noqa: SLF001
        assert 3 in steps and max(steps) <= 8

    def test_free_running_rows_keep_their_tokens(self):
        """With EOS live, rows end where the model says.  A row that ends mid-loop
        changes its neighbours' batch for the rest of that loop, so this holds the
        transcripts to the single-step path's on the strength of the shapes being
        tiny and the logits far from ties, and requires the same finish reasons."""
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        caps = [None] * 6
        single = _loop_strategy(0)
        want = _drive_to_finals(single, caps, self._enc(single, len(caps)))
        looped = _loop_strategy(8)
        got = _drive_to_finals(looped, caps, self._enc(looped, len(caps)))
        assert got == want

    def test_every_page_comes_back(self):
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        strat = _loop_strategy(8)
        mgr = strat.kv_manager()
        free0 = mgr.pool.num_free_blocks
        _drive_to_finals(strat, [None, 5, 9], self._enc(strat, 3))
        assert mgr.pool.num_free_blocks == free0 and mgr.num_active() == 0

    def test_the_three_caches_take_one_limit_and_the_slot_count(self):
        """``step_graph_max_captures`` is how many shapes *each* cache keeps.

        The loop cache used to take four times it, which at a limit sized for a
        server's shapes would be thousands of eight-step graphs.  And each cache
        is told the widest group admission can form, so the logits buffer its
        shapes share is allocated once, at that width.
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        strat = _loop_strategy(8)
        strat.options = replace(strat.options, step_graph_max_captures=7)
        _drive_to_finals(strat, [None, 5, 9], self._enc(strat, 3))
        caches = [strat._step_graphs(), strat._loop_cache(), strat._prefill_cache()]
        assert all(cache is not None for cache in caches)
        assert [cache._max_captures for cache in caches] == [7, 7, 7]  # noqa: SLF001
        assert [cache._rows_hint for cache in caches] == [8, 8, 8]  # max_decode_slots
        loops = strat._loop_graphs
        assert loops.num_captured > 1
        vocab, fp16 = strat._mcfg.vocab_size, 2
        assert loops.stats()["io_bytes"] == 8 * vocab * fp16, "a loop kept logits of its own"

    def test_a_step_that_captured_is_not_a_timing_sample_even_when_it_replaced_a_shape(self):
        """Whether a width loops is decided from timed single steps, and a step
        that captured its graph spent its host time capturing: two of those once
        made Qwen2-Audio's steps look host-bound.  A capture that takes another
        shape's place leaves the number of shapes held where it was, so the
        strategy has to ask whether a capture was *tried*, not count the shapes.
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        strat = _loop_strategy(8, suppress_eos=True)
        strat._loop_verdict = {}  # undecided, so single steps are timed
        _begin(strat, _capped_requests([None, None]), self._enc(strat, 2))
        (group,) = strat._groups
        graphs = strat._step_graphs()
        strat._advance_group_once(group, [])
        assert graphs.capture_attempts == 1 and group.timed_step is None  # it captured
        strat._advance_group_once(group, [])
        assert group.timed_step is not None  # a replay: a sample
        step = strat._step

        def replacing(tokens, state):
            graphs.capture_attempts += 1  # as a capture inside this step would
            return step(tokens, state)

        strat._step = replacing
        held = graphs.num_captured
        strat._advance_group_once(group, [])
        assert graphs.num_captured == held
        assert group.timed_step is None, "a step that captured was timed as a sample"
        strat._step = step
        for request in list(group.requests):
            strat.free_session(request)
        assert strat.kv_manager().num_active() == 0

    def test_a_batch_joining_a_group_its_loop_has_ended_decodes(self):
        """The join reads the loop in flight first, and that can end every row
        the group had.  The group then stayed on the queue with no row to launch,
        ``advance`` took it from the front until each tick's budget was spent,
        and the batch that had come to join it never decoded a token.

        Two rows capped at three tokens and one launch of three steps: both end
        in a loop whose tokens are still in flight when the second batch arrives.
        Every row must decode what it decodes when the two batches never meet.
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from oasr.engine.generation import StepBudget

        def run(*, joined):
            strat = _loop_strategy(8, suppress_eos=True)
            mgr = strat.kv_manager()
            free0 = mgr.pool.num_free_blocks
            enc = self._enc(strat, 4)
            first, late = _capped_requests([3, 3]), _capped_requests([5, 2], start=2)
            finals = {}
            _begin(strat, first, enc[:2])
            if joined:
                strat.advance(StepBudget(max_steps=3))  # one launch: the rows' whole room
                assert strat._groups[0].pending_read is not None, "nothing is in flight"
            else:
                finals.update(_finals(strat))
            _begin(strat, late, enc[2:])
            # Nothing to join either way, and no emptied group left on the queue.
            assert [[r.request_id for r in g.requests] for g in strat._groups] == [["r2", "r3"]]
            finals.update(_finals(strat))
            assert mgr.pool.num_free_blocks == free0 and mgr.num_active() == 0
            return finals

        want = run(joined=False)
        assert [len(want[f"r{i}"][0]) for i in range(4)] == [3, 3, 5, 2]
        assert {reason for _, reason in want.values()} == {"length"}
        assert run(joined=True) == want


@pytest.mark.cuda
class TestWhisperPrefillGraphs:
    """The prefill's prompt forward replayed from a graph must be the same prefill:
    the same logits, and the same K/V written, which the steps after it read."""

    def _prefill_then_step(self, dec, mgr, enc, prompt, cache=None, steps=5, allow_eager=False):
        with torch.no_grad():
            if cache is None:
                logits, state = dec.prefill(
                    enc, prompt, capacity=40, kv_manager=mgr, all_positions=True
                )
            else:
                state = dec.prefill_state(enc, prompt, capacity=40, kv_manager=mgr)
                hidden = cache.prefill(prompt, state)
                if hidden is None:  # as the strategy does for a shape not served
                    assert allow_eager, "the prefill was not captured"
                    hidden = dec.prefill_hidden(prompt, state)
                else:
                    state["kv"].commit(prompt.size(1))
                logits = dec.project(hidden)
            out = [logits.float().cpu()]
            token = logits[:, -1].argmax(dim=-1)
            for _ in range(steps):
                step_logits, state = dec.step(token, state)
                out.append(step_logits.float().cpu())
                token = step_logits.argmax(dim=-1)
        state["kv"].free()
        state["cross"].free()
        return out

    def test_replayed_prefill_matches_eager_exactly(self):
        from oasr.engine.decoder_graph import DecoderPrefillGraphCache

        dec, mgr, enc, prompt, _ = TestWhisperStepGraphs._setup(rows=3)
        cache = DecoderPrefillGraphCache(dec, mgr)
        for rows in (3, 2, 3):  # two widths, and a replay after another capture
            want = self._prefill_then_step(dec, mgr, enc[:rows], prompt[:rows])
            got = self._prefill_then_step(dec, mgr, enc[:rows], prompt[:rows], cache)
            for a, b in zip(want, got):
                assert torch.equal(a, b)
        assert cache.num_captured == 2
        assert mgr.num_active() == 0

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_a_capture_out_of_memory_turns_the_cache_off_and_frees_its_graphs(self):
        """A prefill capture that runs out of memory ends prefill graphs for the
        engine.  The cache never replays again, so the graph it already holds
        goes back with its pool, where the eager prefills that now serve every
        shape can use the memory; they return what they always did."""
        from oasr.engine.decoder_graph import DecoderPrefillGraphCache

        dec, mgr, enc, prompt, _ = TestWhisperStepGraphs._setup(rows=3)
        want = [self._prefill_then_step(dec, mgr, enc[:rows], prompt[:rows]) for rows in (3, 2, 3)]
        cache = DecoderPrefillGraphCache(dec, mgr)
        seen = {}
        real = dec.prefill_hidden

        def prefill_hidden(ids, state):
            if ids.size(0) == 2 and torch.cuda.is_current_stream_capturing():
                seen["held"] = torch.cuda.memory_reserved()
                raise torch.cuda.OutOfMemoryError("simulated: the capture outgrew the card")
            if "held" in seen and "after" not in seen:
                seen["after"] = torch.cuda.memory_reserved()
            return real(ids, state)

        dec.prefill_hidden = prefill_hidden
        try:
            got = [
                self._prefill_then_step(
                    dec, mgr, enc[:rows], prompt[:rows], cache, allow_eager=True
                )
                for rows in (3, 2, 3)
            ]
        finally:
            dec.prefill_hidden = real
        for want_rows, got_rows in zip(want, got):
            for a, b in zip(want_rows, got_rows):
                assert torch.equal(a, b)
        # Three rows replayed; two rows ran out of memory capturing; three rows
        # again found the cache off.
        assert cache.captures == 1 and cache.hits == 1
        assert cache.fallback_disabled == 2
        assert cache.num_captured == 0 and cache.stats()["io_bytes"] == 0
        assert seen["after"] < seen["held"], "the graph pool is still reserved"
        assert mgr.num_active() == 0

    def test_the_memory_probe_leaves_the_graphs_undecided(self):
        """The engine probes the prefill's memory with the KV forced dense.  The
        graph caches must not settle on 'no graphs' during that call."""
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        strat = _loop_strategy(8)
        cfg = strat._mcfg
        enc = torch.randn(
            2, cfg.max_source_positions, cfg.d_model, device="cuda", dtype=torch.float16
        )
        strat.probe_prefill(enc, torch.tensor([enc.size(1)] * 2))
        assert strat._prefill_cache() is not None
        assert strat._step_graphs() is not None
        assert strat._loop_cache() is not None


class TestLoopBookkeeping:
    """What the strategy does with a loop's tokens, without a GPU: a stand-in
    cache hands back fixed tokens, and the decoder's ``select`` is recorded."""

    @staticmethod
    def _group(strat, rows, max_new):
        from oasr.engine.decode.incremental import ArGroup

        class _Kv:
            def __init__(self):
                self.committed = []

            def commit(self, steps):
                self.committed.append(steps)

        return ArGroup(
            requests=[object() for _ in range(rows)],
            state={"kv": _Kv()},
            last_logits=torch.arange(rows, dtype=torch.float32)[:, None].expand(rows, 4).clone(),
            max_new=list(max_new),
            opts=[None] * rows,
        )

    def test_eos_and_caps_end_rows_inside_a_loop(self):
        strat = TestTaskAndLanguagePrompt._strategy(_tiny_config())
        eos = strat._eos
        tokens = torch.tensor([[5, 6, eos, 7], [8, 9, 10, 11], [3, 4, 5, 6]])

        class _Cache:
            num_captured = 0

            def loop(self, state, logits, fresh, steps):
                assert steps == 4 and fresh.tolist() == [True, True, True]
                return tokens, torch.full_like(logits, 9.0)

        strat._loop_graphs = _Cache()
        strat.options = replace(strat.options, loop_readahead=False)
        selected = []
        strat._finalize_row = lambda group, row, reason: (row, reason, list(group.tokens[row]))
        decoder = strat._decoder()
        decoder.select = lambda state, keep: selected.append(keep.tolist()) or state
        group = self._group(strat, 3, max_new=[10, 3, 10])
        outputs = []
        assert strat._advance_group_loop(group, outputs, 4)
        # Row 0 stops at EOS without it; row 1 hits its cap of 3 mid-loop.
        assert outputs == [(0, "stop", [5, 6]), (1, "length", [8, 9, 10])]
        assert selected == [[2]]
        assert group.tokens == [[3, 4, 5, 6]]
        assert group.state["kv"].committed == [4]
        assert group.last_logits.shape == (1, 4) and float(group.last_logits[0, 0]) == 9.0

    def test_read_ahead_reads_each_loop_one_launch_late(self):
        """With ``loop_readahead`` a launch reads the *previous* launch's tokens.
        A row they finish is retired then, and the second launch's tokens for it
        -- computed past its end -- are skipped when they are read."""
        strat = TestTaskAndLanguagePrompt._strategy(_tiny_config())
        eos = strat._eos
        launches = iter(
            [
                torch.tensor([[5, eos], [8, 9]]),  # row 0 ends here
                torch.tensor([[1, 2], [10, 11]]),  # row 0's are past its end
                torch.tensor([[12, 13]]),
            ]
        )

        class _Cache:
            num_captured = 0

            def loop(self, state, logits, fresh, steps):
                return next(launches), torch.zeros_like(logits)

        strat._loop_graphs = _Cache()
        strat._finalize_row = lambda group, row, reason: (row, reason, list(group.tokens[row]))
        strat._decoder().select = lambda state, keep: state
        group = self._group(strat, 2, max_new=[10, 10])
        outputs = []
        assert strat._advance_group_loop(group, outputs, 2)
        assert outputs == [] and group.tokens == [[], []]  # nothing read yet
        assert strat._advance_group_loop(group, outputs, 2)
        assert outputs == [(0, "stop", [5])]
        assert group.tokens == [[8, 9]]
        assert strat._advance_group_loop(group, outputs, 2)
        assert group.tokens == [[8, 9, 10, 11]]  # row 0's second launch skipped
        strat._drain(group, outputs)
        assert group.tokens == [[8, 9, 10, 11, 12, 13]]

    def test_a_row_is_fresh_for_one_launch_only(self):
        """The first-position filter (Whisper's begin-suppress list, which holds
        EOT) applies to the launch that chooses a row's first token and to no
        other.  Under read-ahead the second launch goes out before the first
        one's tokens are read, so "no tokens yet" alone would call the row fresh
        again and forbid EOS on its first step: rows ran on past their end."""
        strat = TestTaskAndLanguagePrompt._strategy(_tiny_config())
        seen = []

        class _Cache:
            num_captured = 0

            def loop(self, state, logits, fresh, steps):
                seen.append(fresh.tolist())
                return torch.full((logits.size(0), steps), 7), torch.zeros_like(logits)

        strat._loop_graphs = _Cache()
        strat._finalize_row = lambda group, row, reason: (row, reason)
        group = self._group(strat, 2, max_new=[50, 50])
        for _ in range(3):
            assert strat._advance_group_loop(group, [], 2)
        assert seen == [[True, True], [False, False], [False, False]]

    def test_the_device_filter_is_the_eager_filter(self):
        """The loop's capturable filter, given the fresh rows as a mask, must give
        exactly what ``_process_logits`` gives from the group's token lists:
        suppress ids everywhere, begin-suppress ids on the fresh rows only."""
        from oasr.engine.decode.incremental import ArGroup

        strat = TestTaskAndLanguagePrompt._strategy(_tiny_config())  # [0, 1], begin [2]
        logits = torch.randn(3, 8, generator=torch.Generator().manual_seed(3))
        group = ArGroup(
            requests=[object()] * 3,
            state={},
            last_logits=logits,
            max_new=[5] * 3,
            opts=[None] * 3,
            tokens=[[7], [], []],
        )
        want = strat._process_logits(logits, group)
        fresh = torch.tensor([False, True, True])
        got = strat._loop_filter()(logits, fresh)
        assert torch.equal(got, want)
        # Past a loop's first step no row is fresh.
        assert torch.equal(strat._loop_filter()(logits, None)[:, 2], logits[:, 2])

    def test_a_width_loops_only_once_its_steps_show_it_host_bound(self):
        """Every width starts on single steps; once a width bucket has timed
        enough of them, it loops if the median step's host ms is at least a
        quarter of its GPU ms.  A GPU-bound step (Whisper large-v3) gains nothing from a loop and
        pays the steps a finishing row wastes."""
        from oasr.engine.decode.incremental import _TIMED_STEPS

        strat = TestTaskAndLanguagePrompt._strategy(_tiny_config())
        assert not strat._loop_pays(1) and not strat._loop_pays(40)  # untimed
        strat._step_ratios = {
            1: [0.15] * (_TIMED_STEPS - 1) + [40.0],  # GPU-bound, one capture-sized outlier
            64: [5.0] * _TIMED_STEPS,  # host-bound
            8: [0.15] * (_TIMED_STEPS - 1),  # still being timed
        }
        assert not strat._loop_pays(1)
        assert strat._loop_pays(40)  # bucket 64
        # Bucket 8 follows the nearest decided bucket (1 and 64 are three
        # doublings away; ties go to the narrower).
        assert strat._loop_pays(5) is strat._loop_verdict[1]
        strat._step_ratios[1] = [9.0] * _TIMED_STEPS
        assert not strat._loop_pays(1), "a verdict is kept, not re-litigated"

    def test_loop_width_respects_the_tightest_row_and_sampling(self):
        from oasr.engine.request import DecodingOptions

        strat = TestTaskAndLanguagePrompt._strategy(_tiny_config())
        strat._loop_graphs = object()  # a cache exists
        strat._loop_verdict = {2: True}  # and loops pay at this width
        group = self._group(strat, 2, max_new=[10, 5])
        group.tokens = [[1, 2, 3], [1, 2]]
        assert strat._loop_width(group) == 3  # row 1 has 3 tokens left
        strat.options = replace(strat.options, loop_steps=2)
        assert strat._loop_width(group) == 2
        group.opts = [None, DecodingOptions(temperature=0.7)]
        assert strat._loop_width(group) == 1 and not strat._loops(group)
        strat._loop_graphs = None
        group.opts = [None, None]
        assert strat._loop_width(group) == 1 and not strat._loops(group)
        strat._loop_graphs = object()
        strat.options = replace(strat.options, loop_steps=0)
        assert not strat._loops(group)


# ---------------------------------------------------------------------------
# Per-request task and language
# ---------------------------------------------------------------------------


class TestTheAudioInTheWindow:
    """How many frames of the padded window the word timings treat as audio."""

    @pytest.mark.parametrize("num_frames, real", [(0, 1), (1, 1), (3, 2), (98, 49), (400, 50)])
    def test_it_follows_the_requests_own_length(self, num_frames, real):
        """0 is a clip shorter than one feature frame, not an unknown length."""
        from oasr.engine.request import Request

        request = Request(streaming=False)
        request.num_frames = num_frames
        window = torch.zeros(1, 50, 32)
        assert TestTaskAndLanguagePrompt._strategy()._real_frames(request, window) == real


class TestTaskAndLanguagePrompt:
    """The SOT slots that used to be frozen at conversion time.

    ``forced_decoder_ids`` pinned language and task when the checkpoint was
    converted, which is why ``POST /v1/audio/translations`` could not be served
    at all: there was no request-level way to say "translate".
    """

    def test_no_override_is_the_checkpoints_own_prompt(self):
        cfg = _multilingual_config()
        assert cfg.sot_sequence() == [60, 50, 55, 59]

    def test_task_and_language_substitute_their_own_slot(self):
        cfg = _multilingual_config()
        assert cfg.sot_sequence(task="translate") == [60, 50, 56, 59]
        assert cfg.sot_sequence(language="fr") == [60, 51, 55, 59]
        assert cfg.sot_sequence(task="translate", language="de") == [60, 52, 56, 59]

    def test_substitution_preserves_the_prompt_length(self):
        """A batch mixing tasks prefills as one rectangular tensor only because
        substitution never changes the length; the strategy asserts it, and this
        pins the property the assert relies on."""
        cfg = _multilingual_config()
        n = len(cfg.sot_sequence())
        for task in (None, "transcribe", "translate"):
            for lang in (None, "en", "fr", "de"):
                assert len(cfg.sot_sequence(task=task, language=lang)) == n

    def test_unknown_language_names_the_known_ones(self):
        cfg = _multilingual_config()
        with pytest.raises(ValueError, match="unknown language"):
            cfg.sot_sequence(language="xx")
        with pytest.raises(ValueError, match="unknown task"):
            cfg.sot_sequence(task="summarize")

    def test_a_checkpoint_without_the_slot_says_so(self):
        """An English-only Whisper has no language token at all.  Quietly
        decoding under the checkpoint's own language instead would return a
        confident transcript in the wrong one."""
        cfg = _multilingual_config(
            forced_decoder_ids=[(1, 55), (2, 59)],  # task + notimestamps, no language
        )
        assert cfg.sot_sequence(task="translate") == [60, 56, 59]
        with pytest.raises(ValueError, match="no language slot"):
            cfg.sot_sequence(language="fr")

    def test_a_checkpoint_converted_before_the_tables_existed(self):
        """Old native checkpoints carry empty tables; the message has to say
        what to do rather than report an unknown language."""
        cfg = _tiny_config()
        with pytest.raises(ValueError, match="no task token table"):
            cfg.sot_sequence(task="translate")
        with pytest.raises(ValueError, match="no language token table"):
            cfg.sot_sequence(language="fr")

    # -- strategy-level validation + per-row prefill ------------------------

    @staticmethod
    def _strategy(cfg=None):
        from oasr.engine.config import EngineConfig
        from oasr.engine.decode.aed import AedDecodeStrategy
        from oasr.engine.decode.detokenize import Detokenizer

        model = WhisperModel(cfg or _multilingual_config()).eval()
        return AedDecodeStrategy(EngineConfig(ckpt_dir="x"), Detokenizer(None, None), model)

    def test_validate_options_resolves_against_the_checkpoint(self):
        from oasr.engine.request import DecodingOptions

        strat = self._strategy()
        strat.validate_options(DecodingOptions(task="translate", language="fr"))
        strat.validate_options(None)
        strat.validate_options(DecodingOptions())
        with pytest.raises(ValueError, match="unknown language"):
            strat.validate_options(DecodingOptions(language="xx"))

    def test_a_family_without_the_control_rejects_the_option(self):
        """Rule: an option that changes *what is decoded* must never be
        accepted and ignored.  CTC has no task or language token, so it says so
        instead of transcribing as if nothing was asked."""
        from oasr.engine.decode.base import DecodeStrategy
        from oasr.engine.request import DecodingOptions

        class _NoControl:
            decode_type = "ctc"
            selective_options = ()
            # No alignment either, so the whole selective-option table is
            # exercised rather than just the two prompt slots.
            word_timing_modes = ()
            _clock = None
            # No engine config, so voice activity is off — which is what a
            # request asking for it should be told.
            _config = None
            _SELECTIVE_UNSET = DecodeStrategy._SELECTIVE_UNSET
            _SPEECH_ACTIVITY_OPTIONS = DecodeStrategy._SPEECH_ACTIVITY_OPTIONS
            validate_options = DecodeStrategy.validate_options
            _require_word_timings = DecodeStrategy._require_word_timings
            _require_speech_activity = DecodeStrategy._require_speech_activity
            _reject_nbest_across_turns = DecodeStrategy._reject_nbest_across_turns

        for opts in (DecodingOptions(task="translate"), DecodingOptions(language="fr")):
            with pytest.raises(ValueError, match="cannot honour"):
                _NoControl().validate_options(opts)
        with pytest.raises(ValueError, match="cannot produce word timestamps"):
            _NoControl().validate_options(DecodingOptions(word_timestamps=True))
        # The voice-activity options are selective for the same reason: a
        # response whose `segments` array is silently missing cannot be told
        # apart from audio that had no speech in it.
        for opts in (
            DecodingOptions(vad_events=True),
            DecodingOptions(single_utterance=True),
            DecodingOptions(endpoint_silence_ms=800),
        ):
            with pytest.raises(ValueError, match="switched off|streaming control"):
                _NoControl().validate_options(opts)
        # Everything else stays accepted: a sampling knob a family ignores
        # returns the same transcript, which is a performance surprise at worst.
        _NoControl().validate_options(DecodingOptions(temperature=0.7, n_best=3))

    def test_prefill_builds_one_prompt_row_per_request(self):
        from oasr.engine.request import DecodingOptions, Request

        strat = self._strategy()
        default = Request(audio=torch.zeros(16000), streaming=False)
        translate = Request(
            audio=torch.zeros(16000),
            streaming=False,
            decoding=DecodingOptions(task="translate", language="fr"),
        )
        assert strat._prompt_for(default) == [60, 50, 55, 59]
        assert strat._prompt_for(translate) == [60, 51, 56, 59]
        # Cached by (task, language), not rebuilt per request.
        assert strat._prompt_for(translate) is strat._prompt_for(translate)

    def test_prefill_mixes_tasks_in_one_batch(self):
        from oasr.engine.request import DecodingOptions, Request

        strat = self._strategy()
        cfg = strat._mcfg
        requests = [
            Request(audio=torch.zeros(16000), streaming=False),
            Request(
                audio=torch.zeros(16000),
                streaming=False,
                decoding=DecodingOptions(task="translate"),
            ),
        ]
        enc = torch.randn(2, cfg.max_source_positions, cfg.d_model)
        prefill = strat._prefill(requests, enc, torch.tensor([enc.size(1)] * 2))
        # Two rows prefilled together despite different prompts — the point of
        # keeping the substitution length-preserving.
        assert prefill.logits.size(0) == 2

    @staticmethod
    def _paged_strategy():
        strat = TestTaskAndLanguagePrompt._strategy()
        strat.options = replace(strat.options, kv_storage="paged")
        return strat

    def test_greedy_pages_its_kv_and_beam_does_not(self):
        """Storage is chosen, not configured per call.

        Beam search expands and reorders its grid with repeated ``select``
        indices, which a paged row cannot serve — its pages are its own — so the
        strategy keeps beam on dense storage rather than the decoder discovering
        it mid-search.
        """
        beam = self._paged_strategy()
        beam.options = replace(beam.options, beam_size=4)
        assert self._paged_strategy().kv_manager() is not None
        assert beam.kv_manager() is None

    def test_kv_storage_auto_pages_an_aed_for_its_step_graphs(self):
        """``auto`` pages for the sake of step graphs, and an AED now has them.

        Paging on its own is a cost, not a win: the block-table indirection is
        3-9% and, while admission reserves each row's ceiling, it saves no VRAM.
        What pays for it is capturing the step — and a Whisper step captures
        once its cross-attention K/V is paged next to the self-attention, since
        nothing it reads is then at a per-batch address.  So the declaration is
        on, and ``auto`` pages a CUDA decoder; off the device there is no graph
        to capture, and with ``step_graphs=0`` nothing pays for the paging.
        """
        strat = self._strategy()
        assert strat.options.kv_storage == "auto"
        # The declaration is the reason, so assert it rather than only the
        # outcome: on CPU `auto` lands on dense regardless of it.
        assert strat._decoder().supports_step_graphs
        assert strat._resolve_storage(strat._decoder()) == "dense"  # CPU
        if torch.cuda.is_available():
            strat._model.cuda()
            assert strat._resolve_storage(strat._decoder()) == "paged"
            eager = self._strategy()
            eager._model.cuda()
            eager.options = replace(eager.options, step_graphs=False)
            assert eager._resolve_storage(eager._decoder()) == "dense"

    def test_a_row_budget_counts_its_cross_attention_window(self):
        """An AED row's footprint is its self-attention ceiling *plus* the
        cross-attention K/V over the whole encoder window — per row, dense or
        paged — and the pool is sized in the pages admission reserves.

        Counting the self-attention alone (what this used to do) admits rows by
        a fraction of their real size: at large-v3 the cross half is ~245 MB of
        a ~320 MB row.
        """
        strat = self._paged_strategy()
        cfg = strat._mcfg
        spec = strat._model.decoder_cache_spec
        assert spec.cross_attention_len == cfg.max_source_positions
        itemsize = torch.empty((), dtype=strat._config.dtype).element_size()
        per_token = 2 * spec.num_layers * spec.n_kv_head * spec.head_dim * itemsize
        bt = int(strat.options.kv_block_tokens)
        rows = int(strat._config.max_decode_slots or strat._config.max_batch_size)
        pages = -(-strat._position_budget() // bt) + -(-cfg.max_source_positions // bt)
        # Paged, a row costs whole pages: the unit the pool is sized in and
        # admission reserves.  In tokens, the executor's byte budget came out a
        # row wider than the pool for some budgets, and that row was refused.
        assert strat.kv_bytes_per_row() == per_token * bt * pages
        assert strat.kv_bytes_per_row() > per_token * (
            strat._position_budget() + cfg.max_source_positions
        ), "this geometry must round, or the test cannot tell pages from tokens"
        mgr = strat.kv_manager()
        assert mgr.pool.num_blocks == rows * pages
        assert mgr.pool.num_blocks * bt * per_token == rows * strat.kv_bytes_per_row()

    def test_the_memory_probe_prefill_leaves_nothing_behind(self):
        """The engine measures a prefill's transient with this, before any budget.

        So it must register no group, and above all must not build the paged
        pool: the pool is sized from the budget the measurement feeds, and one
        built now would be sized without it and kept for the engine's life.  The
        bytes it reports are the dense KV the prefill held, which the probe
        subtracts from its peak.
        """
        from oasr.engine.decode.incremental import _UNSET

        strat = self._paged_strategy()
        cfg = strat._mcfg
        spec = strat._model.decoder_cache_spec
        enc = torch.randn(2, cfg.max_source_positions, cfg.d_model)
        held = strat.probe_prefill(enc, torch.tensor([enc.size(1)] * 2))
        assert strat._kv_manager is _UNSET, "the probe built the decoder-KV pool"
        assert not strat.has_pending()
        itemsize = torch.empty((), dtype=strat._config.dtype).element_size()
        per_token = 2 * spec.num_layers * spec.n_kv_head * spec.head_dim * itemsize
        # At least the cross-attention K/V over the whole window, at most a full
        # dense row each (this config's decoder caps generation below the
        # engine's ``max_new_tokens``), plus the per-row length vector.
        assert held > 2 * per_token * spec.cross_attention_len
        assert held <= 2 * per_token * (strat._position_budget() + spec.cross_attention_len) + 4096
        assert strat.kv_manager() is not None, "the strategy still pages afterwards"

    def test_dense_rows_are_counted_in_tokens(self):
        """A dense row's buffer is exactly its ceiling, with no page to round to."""
        strat = TestTaskAndLanguagePrompt._strategy()
        assert strat.kv_manager() is None
        spec = strat._model.decoder_cache_spec
        itemsize = torch.empty((), dtype=strat._config.dtype).element_size()
        per_token = 2 * spec.num_layers * spec.n_kv_head * spec.head_dim * itemsize
        assert strat.kv_bytes_per_row() == per_token * (
            strat._position_budget() + spec.cross_attention_len
        )

    def test_finished_rows_hand_their_pages_back(self):
        """Every page a batch took must be free again once it finishes — the
        engine runs for days and the pool does not evict."""
        from oasr.engine.generation import StepBudget
        from oasr.engine.request import Request

        strat = self._paged_strategy()
        mgr = strat.kv_manager()
        free0 = mgr.pool.num_free_blocks
        cfg = strat._mcfg
        requests = [Request(audio=torch.zeros(16000), streaming=False) for _ in range(3)]
        enc = torch.randn(3, cfg.max_source_positions, cfg.d_model)
        strat.begin_offline(requests, enc, torch.tensor([enc.size(1)] * 3))
        assert mgr.pool.num_free_blocks < free0
        for _ in range(200):
            strat.advance(StepBudget(max_steps=8))
            if not strat.has_pending():
                break
        assert not strat.has_pending()
        assert mgr.pool.num_free_blocks == free0 and mgr.num_active() == 0

    def test_aborting_the_last_row_hands_its_pages_back(self):
        from oasr.engine.request import Request

        strat = self._paged_strategy()
        mgr = strat.kv_manager()
        free0 = mgr.pool.num_free_blocks
        cfg = strat._mcfg
        request = Request(audio=torch.zeros(16000), streaming=False)
        enc = torch.randn(1, cfg.max_source_positions, cfg.d_model)
        strat.begin_offline([request], enc, torch.tensor([enc.size(1)]))
        strat.free_session(request)
        assert mgr.pool.num_free_blocks == free0 and mgr.num_active() == 0

    def test_begin_suppress_is_per_row_in_a_merged_group(self):
        """``begin_suppress_tokens`` applies at each row's *first* generated
        position.  A merged group holds rows prefilled this tick next to rows
        already generating, so a group-wide answer is wrong for one half either
        way — it would either suppress nothing for the newcomers or re-suppress
        for the incumbents."""
        from oasr.engine.decode.incremental import ArGroup

        strat = self._strategy(_tiny_config())  # suppress [0, 1], begin-suppress [2]
        group = ArGroup(
            requests=[object(), object()],
            state={},
            last_logits=torch.zeros(2, 8),
            max_new=[5, 5],
            opts=[None, None],
            tokens=[[7], []],  # row 0 is generating, row 1 was just prefilled
        )
        out = strat._process_logits(torch.zeros(2, 8), group)
        assert out[:, 0].tolist() == [-torch.inf, -torch.inf]  # always suppressed
        assert out[0, 2].item() == 0.0  # incumbent: begin-suppress does not apply
        assert out[1, 2].item() == -torch.inf  # newcomer: it does


# ---------------------------------------------------------------------------
# Decoder-KV accounting: what a decode group reserves, and that it comes back
# ---------------------------------------------------------------------------


class TestDecoderKvAccounting:
    """One pool harness for the AR decode groups' reserve and release.

    The tiny Whisper on CPU with paged decoder KV, its pool sized exactly as
    the engine sizes it: ``max_decode_slots`` rows at the ``max_new_tokens``
    ceiling, plus each row's cross-attention window.  EOS is suppressed, so
    every row runs to its cap and every length is exact.
    """

    CEILING = 8
    BLOCK = 4

    def _strategy(self, *, storage="paged", slots=2, merge=False):
        from oasr.engine.config import EngineConfig
        from oasr.engine.decode.aed import AedDecodeStrategy
        from oasr.engine.decode.detokenize import Detokenizer

        torch.manual_seed(0)
        model = WhisperModel(_tiny_config(suppress_tokens=[0, 1, 61])).eval()
        strat = AedDecodeStrategy(
            EngineConfig(ckpt_dir="x", max_decode_slots=slots), Detokenizer(None, None), model
        )
        strat.options = replace(
            strat.options,
            kv_storage=storage,
            kv_block_tokens=self.BLOCK,
            max_new_tokens=self.CEILING,
            merge_groups=merge,
        )
        return strat

    @staticmethod
    def _requests(*caps, prefix="r"):
        from oasr.engine.request import DecodingOptions, Request

        return [
            Request(
                audio=torch.zeros(16000),
                request_id=f"{prefix}{i}",
                streaming=False,
                decoding=None if cap is None else DecodingOptions(max_new_tokens=cap),
            )
            for i, cap in enumerate(caps)
        ]

    @staticmethod
    def _begin(strat, requests):
        cfg = strat._mcfg
        enc = torch.randn(len(requests), cfg.max_source_positions, cfg.d_model)
        strat.begin_offline(requests, enc, torch.tensor([enc.size(1)] * len(requests)))

    @staticmethod
    def _drive(strat):
        from oasr.engine.generation import StepBudget

        finals = {}
        for _ in range(100):
            if not strat.has_pending():
                break
            for out in strat.advance(StepBudget(max_steps=8)):
                if out.finished:
                    assert out.request_id not in finals, f"two finals for {out.request_id}"
                    finals[out.request_id] = out
        assert not strat.has_pending()
        return finals

    def _pages(self, positions):
        return -(-positions // self.BLOCK)

    # -- reserve (audit M5) -------------------------------------------------

    def test_one_requests_cap_does_not_get_its_batch_refused(self):
        """The prefill reserved every row at its batch's longest cap.

        The pool holds two rows at the ceiling (4 + 13 pages each, 34 in all).
        A request asking for 29 tokens — within the model's 32 positions — made
        both rows reserve 32 positions (8 + 13 pages each, 42 in all), so the
        pool refused the batch, and the row that asked for nothing special
        failed with it.  The cap is clamped to the ceiling now, and the
        clamped row ends the way every capped row ends.
        """
        strat = self._strategy()
        mgr = strat.kv_manager()
        assert mgr.pool.num_blocks == 2 * (self._pages(8 + self.CEILING) + self._pages(50))
        self._begin(strat, self._requests(None, 29))
        finals = self._drive(strat)
        for rid in ("r0", "r1"):
            assert finals[rid].finish_reason == "length"
            assert len(finals[rid].tokens[0]) == self.CEILING
        assert mgr.pool.num_free_blocks == mgr.pool.num_blocks and mgr.num_active() == 0

    def test_each_row_reserves_its_own_cap(self):
        """A row that asked for one token reserves its prompt and that token.

        Not the batch's longest row: ``can_admit`` counts every live slot at its
        declared ceiling, so a ceiling taken from a neighbour holds pool the row
        will never write.
        """
        strat = self._strategy()
        mgr = strat.kv_manager()
        self._begin(strat, self._requests(1, None))
        prompt = len(strat._prompt)
        cross = 2 * self._pages(strat._mcfg.max_source_positions)
        own = self._pages(prompt + 1) + self._pages(prompt + self.CEILING)
        assert mgr.reserved_blocks() == own + cross

    def test_a_row_at_the_ceiling_stays_within_its_budget(self):
        """The pool gives each row ``_position_budget`` positions, in pages.

        The prefill reserved one position more than a row can write (``+ 1``),
        which is a whole page past the budget when the budget is a multiple of
        the page size, so a pool full of rows at the ceiling refused its last
        batch.  For the speech-LLM that row is a 30 s clip under the default
        prompt.  Here the prompt estimate is the prompt itself and
        ``prompt + ceiling`` is exactly four pages.
        """
        strat = self._strategy()
        strat._prompt_len_estimate = lambda: len(strat._prompt)
        strat.options = replace(strat.options, max_new_tokens=self.BLOCK * 4 - len(strat._prompt))
        mgr = strat.kv_manager()
        self._begin(strat, self._requests(None, None))
        assert mgr.reserved_blocks() == mgr.pool.num_blocks
        assert len(self._drive(strat)) == 2

    def test_a_dense_group_is_as_wide_as_its_widest_clamped_row(self):
        strat = self._strategy(storage="dense")
        assert strat.kv_manager() is None
        self._begin(strat, self._requests(20, 1))
        kv = strat._groups[0].state["kv"]
        assert kv.k[0].size(2) == len(strat._prompt) + self.CEILING

    # -- release (audit M4) -------------------------------------------------

    def test_a_failed_step_fails_its_group_and_returns_its_pages(self):
        """The group was off the queue with its pages held when its step raised.

        And the exception left ``advance``, failing every request in flight.
        Now the group alone fails, its pages go straight back, and the other
        group decodes to its cap.
        """
        strat = self._strategy(slots=3)
        mgr = strat.kv_manager()
        self._begin(strat, self._requests(None, None, prefix="doomed"))
        doomed = set(strat._groups[0].state["kv"].slots)
        self._begin(strat, self._requests(None, prefix="ok"))
        real = strat._step

        def step(tokens, state):
            if doomed & set(state["kv"].slots):
                raise torch.cuda.OutOfMemoryError("simulated")
            return real(tokens, state)

        strat._step = step
        finals = self._drive(strat)
        for rid in ("doomed0", "doomed1"):
            assert finals[rid].finish_reason == "error"
            assert finals[rid].error_stage == "decode_oom"
        assert finals["ok0"].finish_reason == "length"
        assert len(finals["ok0"].tokens[0]) == self.CEILING
        assert mgr.pool.num_free_blocks == mgr.pool.num_blocks and mgr.num_active() == 0

    def test_a_failed_merge_fails_the_group_it_was_merging_into(self, monkeypatch):
        """A dense merge releases each source layer as it copies it.

        So an OOM on a copy has already destroyed part of the generating
        group's cache.  The state was marked consumed only once every layer
        was copied, so the group still looked live, its next step allocated the
        lost layer afresh, and it went on decoding against zeros where its keys
        had been — to a ``"length"`` final with a different transcript and no
        error anywhere.  Now the merge marks both states consumed first, and
        the strategy fails the group it was merging into.
        """
        from oasr.cache import decoder_state
        from oasr.engine.generation import StepBudget

        strat = self._strategy(storage="dense", merge=True)
        self._begin(strat, self._requests(None, prefix="old"))
        strat.advance(StepBudget(max_steps=2))

        def oom_on_first_copy(a, b, width):
            a[0] = b[0] = None  # what the real one drops before allocating the copy
            raise torch.cuda.OutOfMemoryError("simulated")

        monkeypatch.setattr(decoder_state, "_consume_cat", oom_on_first_copy)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            self._begin(strat, self._requests(None, prefix="new"))
        monkeypatch.undo()
        finals = self._drive(strat)
        assert set(finals) == {"old0"}  # the executor refuses the new batch itself
        assert finals["old0"].finish_reason == "error"
        assert finals["old0"].error_stage == "decode_oom"


# ---------------------------------------------------------------------------
# Converter + registry + native round trip (real snapshot)
# ---------------------------------------------------------------------------


class TestControlTokenTables:
    """Whisper's task / language ids are read from the tokenizer at conversion.

    Hardcoding them would be wrong per release: large-v3 added a language and
    shifted every id after it, so a table pinned to v2's numbering would select
    the *neighbouring* language.
    """

    @staticmethod
    def _tokenizer_json(tmp_path, added):
        import json

        p = tmp_path / "tokenizer.json"
        p.write_text(json.dumps({"added_tokens": added}), encoding="utf-8")
        return p

    def test_tables_are_read_by_name_not_by_id(self, tmp_path):
        from oasr.models.whisper.convert import _control_token_tables

        # Ids deliberately unlike any real release.
        added = [
            {"id": 900, "content": "<|endoftext|>"},
            {"id": 901, "content": "<|startoftranscript|>"},
            {"id": 902, "content": "<|en|>"},
            {"id": 903, "content": "<|fr|>"},
            {"id": 904, "content": "<|yue|>"},
            {"id": 950, "content": "<|translate|>"},
            {"id": 951, "content": "<|transcribe|>"},
            {"id": 952, "content": "<|notimestamps|>"},
            {"id": 953, "content": "<|startoflm|>"},
            {"id": 954, "content": "<|0.00|>"},
        ]
        tasks, languages = _control_token_tables(self._tokenizer_json(tmp_path, added))
        assert tasks == {"translate": 950, "transcribe": 951}
        # Only the language tags — every other control token is longer than
        # three letters or is not letters at all.
        assert languages == {"en": 902, "fr": 903, "yue": 904}

    def test_a_missing_tokenizer_yields_empty_tables(self, tmp_path):
        from oasr.models.whisper.convert import _control_token_tables

        tasks, languages = _control_token_tables(tmp_path / "absent.json")
        assert tasks == {} and languages == {}


class TestForcedDecoderIds:
    """The prompt each release's generation config converts to.

    Ids are fake: what is under test is which slot comes from where.
    """

    LANGUAGES = {"en": 902, "fr": 903}

    @staticmethod
    def forced(gen, raw=None, languages=LANGUAGES, no_timestamps=952):
        from oasr.models.whisper.convert import _forced_decoder_ids

        return _forced_decoder_ids(gen, raw or {}, languages, no_timestamps)

    def test_large_v3_gets_a_language_and_notimestamps(self):
        """large-v2/v3 leave the language to detection and list no
        ``<|notimestamps|>``; ``config.json`` pins nothing to fall back on.  The
        prompt used to convert as ``SOT <|transcribe|>``."""
        gen = {"forced_decoder_ids": [[1, None], [2, 951]], "is_multilingual": True}
        assert self.forced(gen) == [(1, 902), (2, 951), (3, 952)]

    def test_a_pinned_fallback_still_wins(self):
        """whisper-tiny: ``config.json`` pins all three slots."""
        gen = {"forced_decoder_ids": [[1, None], [2, 951]]}
        raw = {"forced_decoder_ids": [[1, 903], [2, 951], [3, 952]]}
        assert self.forced(gen, raw) == [(1, 903), (2, 951), (3, 952)]

    def test_an_english_only_model_has_no_language_slot(self):
        gen = {"forced_decoder_ids": [[1, 952]], "is_multilingual": False}
        assert self.forced(gen, languages={}) == [(1, 952)]

    def test_a_snapshot_asking_for_timestamps_keeps_them(self):
        gen = {"forced_decoder_ids": [[1, None], [2, 951]], "return_timestamps": True}
        assert self.forced(gen) == [(1, 902), (2, 951)]

    def test_the_language_slot_takes_a_request_language(self, tmp_path):
        """What the empty slot cost: ``language`` was refused, as if the model
        were English-only."""
        import json

        from oasr.models.whisper.convert import HFWhisperConverter

        dims = {
            "encoder_layers": 1,
            "decoder_layers": 1,
            "encoder_attention_heads": 1,
            "decoder_attention_heads": 1,
            "encoder_ffn_dim": 8,
            "decoder_ffn_dim": 8,
        }
        files = {
            "config.json": {"model_type": "whisper", "vocab_size": 960, "d_model": 8, **dims},
            "generation_config.json": {
                "decoder_start_token_id": 901,
                "forced_decoder_ids": [[1, None], [2, 951]],
                "is_multilingual": True,
                "no_timestamps_token_id": 952,
            },
            "tokenizer.json": {
                "added_tokens": [
                    {"id": i, "content": c}
                    for i, c in [(902, "<|en|>"), (903, "<|fr|>"), (951, "<|transcribe|>")]
                ]
            },
        }
        for name, body in files.items():
            (tmp_path / name).write_text(json.dumps(body), encoding="utf-8")
        cfg = HFWhisperConverter().build_config(tmp_path)
        assert cfg.sot_sequence() == [901, 902, 951, 952]
        assert cfg.sot_sequence(language="fr") == [901, 903, 951, 952]


# ---------------------------------------------------------------------------


class TestWhoDecidesTheLanguage:
    """Whether a snapshot leaves the language to the audio.

    A multilingual Whisper's generation config lists the language slot with no
    token in it: OpenAI's and HF's ``generate`` fill it by detecting.  It was
    converted to ``<|en|>`` and every unlabelled request decoded as English.
    """

    LANGUAGES = {"en": 902, "fr": 903}

    @staticmethod
    def detects(gen, languages=LANGUAGES):
        from oasr.models.whisper.convert import _detects_language

        return _detects_language(gen, languages)

    def test_an_open_language_slot_is_left_to_the_audio(self):
        assert self.detects({"forced_decoder_ids": [[1, None], [2, 951]], "is_multilingual": True})

    def test_a_legacy_pin_in_config_json_is_not_a_decision(self):
        """whisper-tiny: ``config.json`` still carries ``<|en|>`` in the slot its
        generation config leaves open.  Only the generation config is read."""
        assert self.detects({"forced_decoder_ids": [[1, None], [2, 951]]})

    def test_a_snapshot_that_names_a_language_keeps_it(self):
        assert not self.detects({"forced_decoder_ids": [[1, 903], [2, 951]]})

    def test_an_english_only_model_detects_nothing(self):
        assert not self.detects({"forced_decoder_ids": [[1, 952]], "is_multilingual": False}, {})
        assert not self.detects({"forced_decoder_ids": [[1, None]], "is_multilingual": False})

    def test_no_generation_config_decides_nothing(self):
        assert not self.detects({})

    def test_a_snapshot_with_a_language_table_and_no_forced_ids(self):
        """Newer snapshots drop ``forced_decoder_ids`` and carry ``lang_to_id``."""
        assert self.detects({"lang_to_id": {"<|en|>": 902}})
        assert not self.detects({"lang_to_id": {"<|en|>": 902}, "language": "<|fr|>"})


@pytest.mark.requires_assets("WHISPER_CKPT")
class TestConverter:
    def test_detect_and_bundle(self):
        from oasr.models.registry import load_checkpoint_bundle

        arch, bundle = load_checkpoint_bundle(WHISPER_CKPT)
        assert arch == "whisper"
        assert bundle.source_format == "huggingface"
        assert bundle.tokenizer.kind == "whisper"
        f = bundle.features
        assert (f.kind, f.feature_dim, f.audio_scale) == ("whisper_logmel", 80, 1.0)
        assert bundle.decoding.default_decode_type == "aed"
        assert bundle.model_config.sot_sequence()[0] == 50258

    def test_load_report_clean(self):
        from oasr.models.registry import instantiate_from_bundle, load_checkpoint_bundle

        arch, bundle = load_checkpoint_bundle(WHISPER_CKPT)
        model, cfg, report = instantiate_from_bundle(arch, bundle)
        assert not report.missing
        assert not [k for k in report.dropped if not k.startswith("proj_out.")]
        assert sorted(model.capabilities) == ["aed"]

    def test_native_round_trip(self, tmp_path):
        """The weight comparison lives in ``conftest``; what is Whisper's is here."""
        from oasr.models.registry import instantiate_from_bundle

        bundle, _converted = assert_native_weights_round_trip(WHISPER_CKPT, tmp_path, "whisper")
        assert bundle.tokenizer.kind == "whisper"
        _model, cfg, _report = instantiate_from_bundle("whisper", bundle)
        assert cfg.sot_sequence() == [50258, 50259, 50359, 50363]


# ---------------------------------------------------------------------------
# Engine end-to-end (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
@pytest.mark.requires_assets("WHISPER_CKPT")
class TestEngineWhisperE2E:
    @pytest.fixture(scope="class")
    def engine(self):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(
            ckpt_dir=WHISPER_CKPT,
            service_mode="offline",
            max_batch_size=4,
            decode_steps_per_tick=64,
        )
        eng = ASREngine(cfg)
        yield eng
        del eng
        torch.cuda.empty_cache()

    def test_transcribe_offline(self, engine):
        wavs = assets.require_wavs(2)
        import torchaudio

        audios = [torchaudio.load(w)[0].squeeze(0) for w in wavs]
        texts = engine.transcribe_offline(audios)
        texts = [t.text if hasattr(t, "text") else t for t in texts]
        assert len(texts) == 2
        # LJ001-0001/0002 ground truth openers.
        assert "printing" in texts[0].lower()
        assert "modern" in texts[1].lower()

    def test_no_word_is_timed_past_a_very_short_clip(self, engine):
        """Below one feature frame (25 ms) the whole padded window counted as
        audio, and the word Whisper makes up for such a clip ended at 30 s."""
        import soundfile as sf

        speech, _ = sf.read(str(assets.require_wavs(1)[0]), dtype="float32")
        for samples in (1, 160, 399, 400, 1600):
            clip = torch.from_numpy(speech[5600 : 5600 + samples].copy())
            [out] = engine.transcribe_outputs(
                [clip], streaming=False, decoding={"word_timestamps": True, "language": "en"}
            )
            # One encoder frame, 20 ms, is as fine as a word is timed.
            latest = max((w.end for w in out.words or ()), default=0.0)
            assert latest <= samples / 16000 + 0.02, (samples, out.words)

    def test_no_speech_prob_is_read_at_the_start_of_transcript(self):
        """``<|nospeech|>`` is predicted in place of the language token.

        OpenAI reads it from ``logits[:, sot_index]`` and HF's no-speech
        detection does the same.  It used to be read after ``<|notimestamps|>``,
        where even silence scores ~2e-5, so every clip was reported as speech.
        Measured on whisper-tiny: silence 0.93, 1 % noise 0.67, speech 0.002;
        HF at the same position gives 0.94 / 0.67 / 0.002 (its features differ
        slightly from the GPU log-mel).
        """
        import soundfile as sf

        from oasr.engine import ASREngine, EngineConfig

        speech, _ = sf.read(str(assets.require_wavs(1)[0]), dtype="float32")
        clips = {"silence": torch.zeros(5 * 16000), "speech": torch.from_numpy(speech)}
        eng = ASREngine(
            EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                max_batch_size=4,
                vad={"mode": "observe"},
            )
        )
        try:
            for rid, audio in clips.items():
                eng.add_request(
                    audio, request_id=rid, streaming=False, decoding={"vad_events": True}
                )
            got = {}
            while eng.num_running or eng.num_waiting:
                for out in eng.step():
                    if out.finished:
                        got[out.request_id] = out.no_speech_prob
        finally:
            eng.shutdown()
        assert got["silence"] > 0.8, got
        assert got["speech"] < 0.05, got

        transformers = pytest.importorskip("transformers")
        processor = transformers.WhisperProcessor.from_pretrained(WHISPER_CKPT)
        hf = transformers.WhisperForConditionalGeneration.from_pretrained(WHISPER_CKPT).eval()
        prompt = torch.tensor([hf.generation_config.decoder_start_token_id])
        # The original release spells it ``<|nocaptions|>``.
        tok = processor.tokenizer
        [no_speech] = {tok.convert_tokens_to_ids(t) for t in ("<|nospeech|>", "<|nocaptions|>")} - {
            tok.unk_token_id
        }
        for rid, audio in clips.items():
            feats = processor(audio.numpy(), sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                logits = hf(input_features=feats.input_features, decoder_input_ids=prompt[None])
            want = logits.logits[0, 0].float().softmax(-1)[no_speech].item()
            assert got[rid] == pytest.approx(want, abs=0.02), (rid, got[rid], want)

    def test_streaming_mode_rejected(self):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(ckpt_dir=WHISPER_CKPT, service_mode="streaming")
        with pytest.raises(ValueError, match="offline-only"):
            ASREngine(cfg)

    def test_wrong_decode_method_rejected(self):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(ckpt_dir=WHISPER_CKPT, service_mode="offline", decode_method="ctc")
        with pytest.raises(ValueError, match="not a capability"):
            ASREngine(cfg)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
@pytest.mark.requires_assets("WHISPER_CKPT")
class TestAedBeamSearch:
    """Beam search over the incremental AR protocol.

    The decoder surface needs no beam-specific method: ``select`` is an
    ``index_select``, which permits repeated indices, so one call both expands
    ``B`` prefilled rows into ``B * k`` and reorders the grid onto each new slot's
    parent.
    """

    def _audios(self, n=2):
        import torchaudio

        wavs = assets.require_wavs(n)
        return [torchaudio.load(w)[0].squeeze(0) for w in wavs]

    def _run(self, audios, *, beam, n_best=1, force_beam_path=False):
        from oasr.engine import ASREngine, DecodingOptions, EngineConfig

        cfg = EngineConfig(
            ckpt_dir=WHISPER_CKPT,
            service_mode="offline",
            max_batch_size=4,
            decode_steps_per_tick=64,
            decode_options={"beam_size": beam},
        )
        eng = ASREngine(cfg)
        if force_beam_path:
            # ``beam_size=1`` takes the greedy branch by construction; to compare
            # the two algorithms we need width 1 *through the beam code*.
            self._force_beam_group_at_width_one(eng)
        try:
            ids = [
                eng.add_request(audio=a, streaming=False, decoding=DecodingOptions(n_best=n_best))
                for a in audios
            ]
            got = {}
            for _ in range(20000):
                for out in eng.step():
                    if out.finished:
                        got[out.request_id] = out
                if not (eng.num_running or eng.num_waiting):
                    break
            assert len(got) == len(ids), "not every request finished"
            return [got[i] for i in ids]
        finally:
            del eng
            torch.cuda.empty_cache()

    @staticmethod
    def _force_beam_group_at_width_one(eng):
        """Route prefill down the beam branch while keeping the width at 1.

        In production ``begin_offline`` picks greedy for ``beam_size == 1``, which
        is right — greedy is cheaper and identical.  To *compare* the two
        implementations the test needs width 1 through the beam code, so it
        replaces the dispatch rather than lying about the configured width.
        """
        strat = eng._output_processor.strategy  # noqa: SLF001

        def begin_offline(requests, enc_out, enc_lengths):
            plan = strat._prefill(requests, enc_out, enc_lengths)  # noqa: SLF001
            opts = [getattr(r, "decoding", None) for r in requests]
            strat._groups.append(  # noqa: SLF001
                strat._make_beam_group(requests, plan, opts)  # noqa: SLF001
            )

        strat.begin_offline = begin_offline

    def test_beam_width_one_reproduces_greedy(self):
        """Beam search at width 1 *is* greedy — same argmax, same sequence.

        The exactness gate: an error in the expand, the parent reorder, the EOS
        bookkeeping or the token fed back into ``step`` shows up here as a
        wrong transcript rather than as a slightly different WER.  (It caught a
        real one: without feeding the chosen token back through ``step``, every
        slot re-picked its first token and the transcript became that token
        repeated to the generation cap.)
        """
        audios = self._audios(2)
        greedy = self._run(audios, beam=1)
        beam1 = self._run(audios, beam=1, force_beam_path=True)
        for i, (g, b) in enumerate(zip(greedy, beam1)):
            assert b.tokens[0] == g.tokens[0], f"utt {i}: {b.text!r} != {g.text!r}"

    @pytest.mark.parametrize("beam", [2, 4])
    def test_wider_beams_keep_the_transcript(self, beam):
        """A broken beam shows up as truncation or repetition, not a subtle WER."""
        outs = self._run(self._audios(2), beam=beam)
        assert "printing" in outs[0].text.lower()
        assert "modern" in outs[1].text.lower()
        assert all(o.finish_reason == "stop" for o in outs)

    def test_nbest_is_populated_ordered_and_capped(self):
        """T5's point: ``n_best`` finally means something for an AR family."""
        outs = self._run(self._audios(2), beam=4, n_best=4)
        for out in outs:
            assert out.scores is not None
            assert out.scores == sorted(out.scores, reverse=True)
            assert 1 < len(out.tokens) <= 4
            assert out.nbest_texts is not None
            assert out.nbest_texts[0] == out.text
            assert len(out.nbest_texts) == len(out.tokens)

    def test_length_penalty_changes_ranking_not_correctness(self):
        """``length_penalty=0`` is the raw log-prob sum — still a valid transcript.

        Raw sums favour short hypotheses, which is why the GNMT normalisation is
        the default; both must still transcribe the audio.
        """
        from oasr.engine import ASREngine, EngineConfig

        for penalty in (0.0, 1.0):
            cfg = EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                max_batch_size=2,
                decode_steps_per_tick=64,
                decode_options={"beam_size": 4, "length_penalty": penalty},
            )
            eng = ASREngine(cfg)
            try:
                text = eng.transcribe_offline(self._audios(1))[0]
                text = text.text if hasattr(text, "text") else text
                assert "printing" in text.lower(), (penalty, text)
            finally:
                del eng
                torch.cuda.empty_cache()


class TestLongFormMerge:
    """The stitching primitives, tested without a model (pure functions)."""

    def test_split_covers_the_whole_waveform(self):
        from oasr.engine.longform import split_windows

        audio = torch.arange(1000, dtype=torch.float32)
        wins = split_windows(audio, window_samples=300, overlap_samples=0)
        assert torch.equal(torch.cat(wins), audio)
        assert [w.numel() for w in wins] == [300, 300, 300, 100]

    def test_overlapped_split_shares_audio(self):
        from oasr.engine.longform import split_windows

        audio = torch.arange(1000, dtype=torch.float32)
        wins = split_windows(audio, window_samples=300, overlap_samples=100)
        # Stride 200: starts at 0, 200, 400, ...
        assert torch.equal(wins[0][200:], wins[1][:100])
        assert torch.cat([w[:200] for w in wins[:-1]] + [wins[-1]]).numel() >= 1000

    def test_short_audio_is_one_window(self):
        from oasr.engine.longform import split_windows

        audio = torch.zeros(50)
        assert len(split_windows(audio, 300, 100)) == 1

    @pytest.mark.parametrize(
        "pieces,expected",
        [
            (["a b c", "c d e"], "a b c d e"),
            (["a b c", "b c d"], "a b c d"),
            (["a b", "c d"], "a b c d"),  # no overlap at all
            (["hello world", ""], "hello world"),
            (["", "hello"], "hello"),
            (["a b c d", "A B c d e"], "a b c d e"),  # case-insensitive match
        ],
    )
    def test_merge_drops_duplicated_overlap(self, pieces, expected):
        from oasr.engine.longform import merge_texts

        assert merge_texts(pieces) == expected

    def test_merge_prefers_the_longest_overlap(self):
        """A short spurious match must not win over the real one."""
        from oasr.engine.longform import merge_texts

        assert merge_texts(["x a b c", "a b c y"]) == "x a b c y"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
@pytest.mark.requires_assets("WHISPER_CKPT")
class TestLongFormEngine:
    """Long-form decoding end to end (P4 — the real fix behind C5).

    C5 turned a silent 30 s truncation into a clean rejection.  This turns the
    rejection into a transcript: the request is fanned out into windows, decoded
    through the normal batched path, and fanned back into one output, so the
    caller sees one request id and the serving layer needs no change.
    """

    def _audio(self, n_clips=8):
        import torchaudio

        wavs = assets.require_wavs(n_clips)
        return torch.cat([torchaudio.load(w)[0].squeeze(0) for w in wavs])

    def _engine(self, long_form):
        from oasr.engine import ASREngine, EngineConfig

        return ASREngine(
            EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                max_batch_size=8,
                decode_steps_per_tick=64,
                long_form=long_form,
            )
        )

    def _drain(self, eng, audio, rid="long", decoding=None):
        eng.add_request(audio=audio, request_id=rid, streaming=False, decoding=decoding)
        got = {}
        for _ in range(50000):
            for out in eng.step():
                if out.finished:
                    got[out.request_id] = out
            if not (eng.num_running or eng.num_waiting):
                break
        return got

    def test_over_window_audio_is_still_rejected_when_disabled(self):
        """C5's guard must survive: opting out means rejection, not truncation."""
        eng = self._engine(False)
        try:
            with pytest.raises(ValueError, match="longer than the 30s window"):
                eng.add_request(audio=self._audio(), streaming=False)
        finally:
            del eng
            torch.cuda.empty_cache()

    def test_whole_file_is_transcribed_as_one_output(self):
        audio = self._audio()
        assert audio.numel() / 16000 > 30, "fixture must exceed one window"
        eng = self._engine(True)
        try:
            got = self._drain(eng, audio)
            # One id in, one id out — the windows are an implementation detail.
            assert set(got) == {"long"}
            text = got["long"].text.lower()
            # Content from the first *and* the last window must be present; the
            # bug this fixes is a transcript of the first 30 s only.
            assert "printing" in text
            assert sum(k in text for k in ("modern", "chinese", "exhibition")) >= 2
            assert got["long"].finish_reason == "stop"
        finally:
            del eng
            torch.cuda.empty_cache()

    @pytest.mark.parametrize("overlap_admit", [False, True], ids=["admit", "overlap_admit"])
    def test_the_serving_admission_path_fans_out_too(self, overlap_admit):
        """``oasr-server`` admits through ``add_requests_batch_checked``.

        Only ``add_request`` used to reach the fan-out, so under the server
        ``--long-form`` did nothing and this request came back as an error.
        """
        from oasr.engine import ASREngine, EngineConfig

        eng = ASREngine(
            EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                max_batch_size=8,
                decode_steps_per_tick=64,
                long_form=True,
                overlap_admit=overlap_admit,
            )
        )
        try:
            [result] = eng.add_requests_batch_checked(
                [{"request_id": "long", "audio": self._audio(), "streaming": False}]
            )
            assert result == {"request_id": "long"}
            got = {}
            for _ in range(50000):
                for out in eng.step():
                    if out.finished:
                        got[out.request_id] = out
                if "long" in got:
                    break
            assert set(got) == {"long"}
            text = got["long"].text.lower()
            assert "printing" in text
            assert sum(k in text for k in ("modern", "chinese", "exhibition")) >= 2
        finally:
            eng.shutdown()
            del eng
            torch.cuda.empty_cache()

    def test_a_seam_repeats_no_word_timing_token_or_timestamp(self):
        """Windows used to repeat the last second of the one before, and the
        merge dropped that repeat from the text and kept it everywhere else: on
        these 12 clips, 198 words of text came with 201 word timings, the extra
        three a second "the 15th century", and the tokens and timestamps
        likewise.  Windows are now cut in pauses and share no audio; the words,
        tokens and timestamps must still agree with the text across a seam."""
        from oasr.engine.request import DecodingOptions

        eng = self._engine(True)
        try:
            got = self._drain(eng, self._audio(12), decoding=DecodingOptions(word_timestamps=True))
            out = got["long"]
            assert len(out.text.split()) > 150, "fixture must span three windows"
            assert [w.word for w in out.words] == out.text.split()
            assert len(out.timestamps) == len(out.tokens[0])
            # The seam's words read forward in time rather than restarting at it.
            starts = [w.start for w in out.words]
            assert all(b > a - 1.0 for a, b in zip(starts, starts[1:]))
        finally:
            del eng
            torch.cuda.empty_cache()

    def test_every_window_starts_and_ends_in_silence(self):
        """D8 (2026-11-09 report): ``long_form`` cut every 30 s wherever that
        fell, and Whisper answers a window that starts or ends in the middle of
        a word with a word or two -- large-v3 said "Ah." for 30 s holding 64
        words, and lost 1,000 of 13,500 words on 150 s recordings.  The cuts now
        land in pauses."""
        import torchaudio

        rate = 16000
        gap = torch.zeros(rate)  # longer than any pause inside a clip
        clips = [torchaudio.load(w)[0].squeeze(0) for w in assets.require_wavs(16)]
        audio = torch.cat([part for clip in clips for part in (clip, gap)])
        assert audio.numel() > 60 * rate, "fixture must span three windows"
        frame = rate // 40  # 25 ms
        rms = audio[: audio.numel() // frame * frame].reshape(-1, frame).pow(2).mean(1).sqrt()
        quiet = float(rms.max()) / 31.6  # 30 dB below the loudest frame

        eng = self._engine(True)
        try:
            eng.add_request(audio=audio, request_id="long", streaming=False)
            entry = eng._longform._pending["long"]  # noqa: SLF001
            edges = entry.window_starts_s[1:] + entry.window_ends_s[:-1]
            assert len(edges) >= 4, "expected three windows or more"
            for edge in edges:
                level = float(rms[min(int(edge * rate) // frame, rms.numel() - 1)])
                assert level < quiet, f"a window edge at {edge:.2f}s is in speech"
            eng.abort_request("long")
        finally:
            del eng
            torch.cuda.empty_cache()

    def test_short_audio_takes_the_normal_path(self):
        """Enabling long-form must not perturb requests that fit a window."""
        import torchaudio

        wav = assets.require_wavs(1)[0]
        audio = torchaudio.load(wav)[0].squeeze(0)
        eng = self._engine(True)
        try:
            got = self._drain(eng, audio, rid="short")
            assert set(got) == {"short"}
            assert "printing" in got["short"].text.lower()
        finally:
            del eng
            torch.cuda.empty_cache()

    def test_aborting_a_parent_aborts_its_windows(self):
        """The executor knows the windows, not the parent id.

        Without the fan-out-aware abort the cancelled file would keep decoding
        and its outputs would accumulate in the tracker forever.
        """
        eng = self._engine(True)
        try:
            eng.add_request(audio=self._audio(), request_id="doomed", streaming=False)
            assert eng.num_waiting + eng.num_running > 1, "expected several windows"
            eng.abort_request("doomed")
            assert eng.num_waiting + eng.num_running == 0
            assert not eng._longform  # noqa: SLF001  tracker drained
        finally:
            del eng
            torch.cuda.empty_cache()


@pytest.mark.requires_assets("WHISPER_CKPT")
class TestLanguageDetection:
    """A request that names no language has it read off the audio.

    Checked against ``transformers``' ``detect_language`` on 300 English and
    Mandarin utterances for whisper-tiny and large-v3: every one agreed.  These
    keep the mechanism honest on the two clips the suite carries.
    """

    @staticmethod
    def _engine(**decode_options):
        from oasr.engine import ASREngine, EngineConfig

        return ASREngine(
            EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                max_batch_size=4,
                decode_options=decode_options,
            )
        )

    @pytest.fixture(scope="class")
    def detecting(self):
        eng = self._engine()
        yield eng
        eng.shutdown()

    @pytest.fixture(scope="class")
    def pinned(self):
        eng = self._engine(detect_language=False)
        yield eng
        eng.shutdown()

    @staticmethod
    def _english():
        import soundfile as sf

        wave, _ = sf.read(str(assets.require_wavs(1)[0]), dtype="float32")
        return torch.from_numpy(wave)

    @staticmethod
    def _mandarin():
        from pathlib import Path

        import soundfile as sf
        import soxr

        path = Path(assets.require("OASR_PARAFORMER_CKPT")) / "example" / "asr_example.wav"
        assets.require_contents(
            "OASR_PARAFORMER_CKPT", path.exists(), "has no example/asr_example.wav"
        )
        wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(soxr.resample(wave.mean(axis=1), rate, 16000))

    @staticmethod
    def _decode(engine, audio, **decoding):
        rid = engine.add_request(audio, streaming=False, decoding=decoding or None)
        return next(o for o in engine.run() if o.request_id == rid)

    def test_the_checkpoint_says_it_leaves_the_language_open(self, detecting, pinned):
        assert detecting._model.config.detect_language
        assert detecting._output_processor.strategy._detects_language
        assert not pinned._output_processor.strategy._detects_language

    def test_english_is_detected_and_decodes_as_it_did(self, detecting, pinned):
        """Detection must cost English audio nothing: the same tokens as naming
        the language, and as the old default."""
        audio = self._english()
        detected = self._decode(detecting, audio)
        assert detected.language == "en"
        assert detected.tokens == self._decode(detecting, audio, language="en").tokens
        assert detected.tokens == self._decode(pinned, audio).tokens

    @pytest.mark.requires_assets("OASR_PARAFORMER_CKPT")
    def test_mandarin_is_no_longer_decoded_as_english(self, detecting, pinned):
        audio = self._mandarin()
        detected = self._decode(detecting, audio)
        assert detected.language == "zh"
        cjk = sum("\u4e00" <= c <= "\u9fff" for c in detected.text)
        assert cjk >= 5, detected.text
        # What every unlabelled request used to get, and still does with
        # detection turned off: the same audio, forced through <|en|>.
        forced = self._decode(pinned, audio)
        assert forced.language == "en"
        assert sum("\u4e00" <= c <= "\u9fff" for c in forced.text) == 0, forced.text
        # Naming the language gives what detecting it gives.
        assert self._decode(pinned, audio, language="zh").tokens == detected.tokens

    def test_a_named_language_is_not_second_guessed(self, detecting):
        out = self._decode(detecting, self._english(), language="fr")
        assert out.language == "fr"

    @pytest.mark.requires_assets("OASR_PARAFORMER_CKPT")
    def test_rows_of_one_batch_are_detected_each_on_its_own(self, detecting):
        """One prefill, three rows: two languages detected and one named."""
        english, mandarin = self._english(), self._mandarin()
        ids = [
            detecting.add_request(english, streaming=False),
            detecting.add_request(mandarin, streaming=False),
            detecting.add_request(mandarin, streaming=False, decoding={"language": "en"}),
        ]
        outs = {o.request_id: o for o in detecting.run()}
        assert [outs[i].language for i in ids] == ["en", "zh", "en"]
        assert outs[ids[0]].tokens == self._decode(detecting, english).tokens
        assert outs[ids[1]].tokens == self._decode(detecting, mandarin).tokens

    def test_the_detected_language_does_not_make_the_host_wait(self, detecting):
        """The token goes into the prompt on the device, and the copy for the
        response is queued: a prefill that read it back would stall the host
        behind the encoder on every batch."""
        strategy = detecting._output_processor.strategy
        waited = []
        original = torch.Tensor.tolist
        probe_rows = []

        def counting(tensor, *a, **k):
            if tensor.is_cuda:
                waited.append(tuple(tensor.shape))
            return original(tensor, *a, **k)

        real = strategy._prefill_detecting

        def watched(*args, **kwargs):
            before = len(waited)
            result = real(*args, **kwargs)
            probe_rows.append(len(waited) - before)
            return result

        strategy._prefill_detecting = watched
        torch.Tensor.tolist = counting
        try:
            out = self._decode(detecting, self._english())
        finally:
            torch.Tensor.tolist = original
            del strategy._prefill_detecting
        assert out.language == "en"
        assert probe_rows == [0], "the detecting prefill read a device tensor back"

    def test_a_cpu_engine_detects_without_pinned_memory_or_a_cuda_event(self):
        """The copy for the response is page-locked and waited on through a CUDA
        event, neither of which exists on a machine with no GPU.  There the
        detected token is already on the host."""
        from oasr.engine import ASREngine, EngineConfig

        engine = ASREngine(
            EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                device="cpu",
                dtype=torch.float32,
                max_batch_size=2,
                use_cuda_graphs=False,
            )
        )
        strategy = engine._output_processor.strategy
        prefilled = []
        real = strategy._prefill_detecting

        def watched(graphs, enc_out, prompt_ids, capacity, requests, *args):
            prefilled.extend(requests)
            return real(graphs, enc_out, prompt_ids, capacity, requests, *args)

        strategy._prefill_detecting = watched
        try:
            rid = engine.add_request(self._english(), streaming=False)
            out = next(o for o in engine.run() if o.request_id == rid)
        finally:
            engine.shutdown()
        assert out.language == "en" and "printing" in out.text.lower()
        [request] = prefilled
        host, _row, landed = request.language_probe
        assert landed is None and not host.is_cuda and not host.is_pinned()

    def test_a_long_file_reports_the_language_most_of_it_is_in(self, detecting):
        """Each window detects for itself; the file answers with the majority."""
        audio = self._english()
        long = torch.cat([audio] * 5)  # past the 30 s window: fanned out
        out = self._decode(detecting, long)
        assert out.language == "en"
        assert out.text.lower().count("printing") >= 4


@pytest.mark.requires_assets("WHISPER_CKPT")
class TestTextPrompt:
    """A request's ``prompt`` conditions the decoder, as OpenAI's API describes.

    It was accepted and dropped.  It now goes ahead of the SOT sequence behind
    ``<|startofprev|>``.  Checked against ``transformers`` on 48 prompted and
    unprompted decodes: the teacher-forced argmax agreed at every position, and
    the seven transcripts that differed did so at margins inside the bf16
    logit noise (0.01-0.22 against a measured 0.2-0.5).
    """

    SHORT = "Glossary: Gutenberg, Caxton, Jenson."
    LONG = "hello, " * 150  # past the cut

    @pytest.fixture(scope="class")
    def engine(self):
        from oasr.engine import ASREngine, EngineConfig

        eng = ASREngine(
            EngineConfig(
                ckpt_dir=WHISPER_CKPT,
                service_mode="offline",
                max_batch_size=8,
                vad={"mode": "observe"},
            )
        )
        yield eng
        eng.shutdown()

    @staticmethod
    def _strategy(engine):
        return engine._output_processor.strategy

    @staticmethod
    def _english():
        return TestLanguageDetection._english()

    @staticmethod
    def _decode(engine, audio, **decoding):
        rid = engine.add_request(audio, streaming=False, decoding=decoding or None)
        return next(o for o in engine.run() if o.request_id == rid)

    def test_the_checkpoint_declares_the_option(self, engine):
        assert engine._model.config.sot_prev_token_id is not None
        assert "prompt" in engine.request_options

    def test_a_prompt_is_its_last_tokens_behind_startofprev(self, engine):
        strategy = self._strategy(engine)
        sot_prev = engine._model.config.sot_prev_token_id
        tokenizer = strategy._detok.tokenizer
        # OpenAI's `" " + prompt.strip()`.
        assert strategy._encode_prompt("  Ada Lovelace ") == [
            sot_prev,
            *tokenizer.encode(" Ada Lovelace"),
        ]
        long = strategy._encode_prompt(self.LONG)
        limit = engine._model.config.max_target_positions // 2 - 1
        assert len(long) == 1 + limit and long[0] == sot_prev
        assert long[1:] == tokenizer.encode(" " + self.LONG.strip())[-limit:]
        assert strategy._encode_prompt("   ") == []

    def test_a_prompt_that_spells_a_control_token_is_refused(self, engine):
        """The text is the caller's: ``<|notimestamps|>`` typed into it would
        otherwise reach the decoder as the token.  OpenAI and HF refuse it too."""
        with pytest.raises(ValueError, match=r"control token \(<\|notimestamps\|>\)"):
            engine.add_request(
                self._english(), streaming=False, decoding={"prompt": "ok <|notimestamps|> go"}
            )

    def test_rows_are_prefilled_by_prompt_length_and_each_behind_its_own(self, engine):
        """One micro-batch, three prompt lengths: three rectangular prefills, each
        row behind the prompt it asked for."""
        strategy = self._strategy(engine)
        decoder = engine._model.decoder
        seen = []
        # Every prefill builds its state here, captured or eager.
        real = decoder.prefill_state

        def spy(enc_out, prompt_ids, *a, **k):
            seen.append(prompt_ids.tolist())
            return real(enc_out, prompt_ids, *a, **k)

        decoder.prefill_state = spy
        audio = self._english()
        prompts = [None, self.SHORT, self.LONG, None, self.SHORT]
        try:
            ids = [
                engine.add_request(
                    audio,
                    streaming=False,
                    decoding={"language": "en", **({"prompt": p} if p else {})},
                )
                for p in prompts
            ]
            outs = {o.request_id: o for o in engine.run()}
        finally:
            del decoder.prefill_state
        sot = strategy._prompt
        want = sorted(
            [[sot] * 2, [strategy._encode_prompt(self.SHORT) + sot] * 2]
            + [[strategy._encode_prompt(self.LONG) + sot]]
        )
        assert sorted(seen) == want
        texts = [outs[i].text for i in ids]
        assert all(t.strip() for t in texts)
        assert all(outs[i].finish_reason in ("stop", "length") for i in ids)
        # Rows that asked for the same thing got the same thing, whichever
        # part of the batch they were prefilled in.
        assert outs[ids[0]].tokens == outs[ids[3]].tokens
        assert outs[ids[1]].tokens == outs[ids[4]].tokens

    def test_the_decoder_reads_the_prompt_as_transformers_does(self, engine):
        """Teacher-forced over the whole prompt, on one encoder output: a prompt
        at the wrong positions would differ by whole logits, not by rounding."""
        transformers = pytest.importorskip("transformers")
        from oasr.engine.request import DecodingOptions, Request

        strategy = self._strategy(engine)
        model = engine._model
        audio = self._english()
        hf = transformers.WhisperForConditionalGeneration.from_pretrained(WHISPER_CKPT)
        hf = hf.to("cuda", torch.float32).eval()
        feats = transformers.WhisperProcessor.from_pretrained(WHISPER_CKPT)(
            audio.numpy(), sampling_rate=16000, return_tensors="pt"
        ).input_features.cuda()
        for prompt in (self.SHORT, self.LONG):
            request = Request(
                audio=audio,
                streaming=False,
                decoding=DecodingOptions(prompt=prompt, language="en"),
            )
            ids = strategy._prefix_for(request) + strategy._prompt_for(request)
            prompt_ids = torch.tensor([ids], device="cuda")
            with torch.no_grad():
                enc = hf.model.encoder(feats).last_hidden_state
                want = hf.proj_out(
                    hf.model.decoder(
                        input_ids=prompt_ids, encoder_hidden_states=enc
                    ).last_hidden_state
                )
                got, _state = model.decoder.prefill(
                    enc.to(next(model.parameters()).dtype),
                    prompt_ids,
                    capacity=[len(ids) + 8],
                    all_positions=True,
                )
            assert (got.float() - want).abs().max() < 1.5, prompt[:20]
            agree = (got.argmax(-1) == want.argmax(-1)).float().mean()
            assert agree > 0.98, (prompt[:20], float(agree))

    def test_a_prompt_comes_out_of_the_room_for_the_transcript(self, engine):
        """A prompted row gets no more positions than any other: its capacity
        stays within what the pool budgets a row, and within the decoder's
        position table."""
        strategy = self._strategy(engine)
        positions = engine._model.config.max_target_positions
        for prompt_len in (len(strategy._prompt), 1 + strategy._max_prompt_tokens + 4):
            room = strategy._room_after(prompt_len)
            assert room >= 1
            assert prompt_len + room <= strategy._position_budget()
            assert prompt_len + room <= positions - 1
        out = self._decode(engine, self._english(), prompt=self.LONG, language="en")
        assert out.finish_reason in ("stop", "length") and out.text.strip()

    def test_no_speech_is_read_at_the_sot_wherever_the_prompt_puts_it(self, engine):
        """``<|nospeech|>`` is predicted after ``<|startoftranscript|>``, which a
        prompt moves off position 0: read there, silence scored as speech."""
        clips = {"silence": torch.zeros(5 * 16000), "speech": self._english()}
        got = {
            name: self._decode(
                engine, audio, prompt=self.SHORT, language="en", vad_events=True
            ).no_speech_prob
            for name, audio in clips.items()
        }
        assert got["silence"] > 0.5, got
        assert got["speech"] < 0.05, got

    @pytest.mark.requires_assets("OASR_PARAFORMER_CKPT")
    def test_the_language_is_detected_without_the_prompt(self, engine):
        """As OpenAI and HF detect it: from ``<|startoftranscript|>`` alone."""
        audio = TestLanguageDetection._mandarin()
        plain = self._decode(engine, audio)
        prompted = self._decode(engine, audio, prompt=self.SHORT)
        assert plain.language == prompted.language == "zh"

    @pytest.mark.requires_assets("OASR_PARAFORMER_CKPT")
    def test_words_are_timed_behind_the_prompt_as_it_was_decoded(self, engine):
        """The alignment re-runs the decoder behind the request's prompt.  With
        a detected language that is not the default SOT sequence: timing behind
        ``<|en|>`` a transcript decoded behind ``<|zh|>`` aligns another decode."""
        audio = TestLanguageDetection._mandarin()
        detected = self._decode(engine, audio, word_timestamps=True, prompt=self.SHORT)
        named = self._decode(engine, audio, word_timestamps=True, prompt=self.SHORT, language="zh")
        assert detected.language == "zh" and detected.tokens == named.tokens
        assert detected.words and len(detected.words) == len(named.words)
        for ours, theirs in zip(detected.words, named.words):
            assert ours == theirs
