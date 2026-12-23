# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Nemotron structure, frontend, streaming, and checkpoint parity tests.

Random-weight tests pin cache and framing behavior exactly. Checkpoint tests
compare encoder tensors and greedy token IDs; end-to-end accuracy is covered by
``test_accuracy.py``.
"""

from __future__ import annotations

import math

import assets
import pytest
import torch

from oasr.models.nemotron import (
    NemotronEncoderConfig,
    NemotronModel,
    NemotronModelConfig,
    NemotronRnntPredictor,
    chunked_limited_mask,
    rel_shift,
    relative_position_embedding,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _tiny_config(**overrides) -> NemotronModelConfig:
    """Small but structurally complete: 8x subsampling still means three stages."""
    encoder = NemotronEncoderConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=64,
        conv_kernel_size=9,
        num_mel_bins=32,
        subsampling_conv_channels=16,
        sliding_window=13,
        default_num_lookahead_tokens=3,
    )
    kwargs = {
        "vocab_size": 32,
        "blank_token_id": 31,
        "decoder_hidden_size": 24,
        "num_decoder_layers": 2,
        "num_prompts": 8,
        "prompt_intermediate_size": 48,
        "default_prompt_id": 1,
        "encoder": encoder,
    }
    kwargs.update(overrides)
    return NemotronModelConfig(**kwargs)


# ---------------------------------------------------------------------------
# Structure — no checkpoint, no CUDA
# ---------------------------------------------------------------------------


class TestConfig:
    def test_released_geometry_is_reproduced(self):
        """128 mels through three causally-padded stride-2 stages → 17 bins.

        ``256 * 17 == 4352`` is the released checkpoint's
        ``encoder.subsampling.linear`` input width, so this is the arithmetic that
        decides whether the weight loads at all.
        """
        cfg = NemotronEncoderConfig()
        assert cfg.num_mel_bins == 128
        assert cfg.num_subsampling_layers == 3
        assert cfg.subsampling_out_hidden_size == 4352
        assert cfg.head_dim == 128

    def test_blank_is_the_last_vocabulary_slot(self):
        """Blank is 13087, not 0 — 0 is ``<unk>``.  Getting this backwards would
        make every emission look like a blank and produce an empty transcript."""
        cfg = NemotronModelConfig()
        assert cfg.blank_token_id == cfg.vocab_size - 1
        assert cfg.blank_id == cfg.blank_token_id


class TestRelativeShift:
    def test_shift_gives_key_j_the_embedding_of_distance_i_minus_j(self):
        """Row ``i``, column ``j`` must end up holding source column
        ``(L - 1) + j - i``.

        The unshifted axis runs over relative distances ``L-1 … -(L-1)``, so
        source column ``p`` is distance ``(L-1) - p``; landing at
        ``p = (L-1) + j - i`` therefore means key ``j`` is scored against the
        embedding of distance ``i - j`` — Transformer-XL's ``R_{i-j}``, positive
        into the past.  Checked as an identity on an index-encoded input rather
        than against a second implementation, so the test cannot agree with a copy
        of the same mistake.  Values are ``p + 1`` so the ``F.pad`` zero the shift
        introduces is distinguishable from source column 0.
        """
        length = 6
        positions = 2 * length - 1
        scores = (
            (torch.arange(positions, dtype=torch.float32) + 1)
            .view(1, 1, 1, positions)
            .expand(1, 1, length, positions)
            .contiguous()
        )
        shifted = rel_shift(scores)
        for i in range(length):
            for j in range(length):
                source = (length - 1) + j - i
                assert 0 <= source < positions
                assert shifted[0, 0, i, j].item() == pytest.approx(source + 1)

    def test_shape_is_preserved(self):
        x = torch.randn(2, 3, 7, 13)
        assert rel_shift(x).shape == x.shape


class TestChunkedLimitedMask:
    def test_lookahead_is_within_the_chunk_not_a_fixed_offset(self):
        """A query sees its own chunk — so how much *future* it sees depends on
        where it sits inside the chunk, which is what makes one offline pass equal
        the concatenation of the streaming chunks."""
        right, left = 3, 12  # chunk = 4, left_chunks = 3
        m = chunked_limited_mask(12, 12, left, right, torch.device("cpu"))[0, 0]
        # Query 0 is at the start of chunk 0: it sees keys 0..3 (3 ahead).
        assert m[0].tolist() == [True] * 4 + [False] * 8
        # Query 3 is at the end of chunk 0: it sees the same 4 keys, 0 ahead.
        assert m[3].tolist() == [True] * 4 + [False] * 8
        # Query 4 opens chunk 1: chunks 0 and 1, i.e. keys 0..7.
        assert m[4].tolist() == [True] * 8 + [False] * 4

    def test_left_context_is_bounded_by_whole_chunks(self):
        right, left = 0, 3  # chunk = 1, left_chunks = 3
        m = chunked_limited_mask(8, 8, left, right, torch.device("cpu"))[0, 0]
        for q in range(8):
            allowed = m[q].nonzero().flatten().tolist()
            assert allowed == list(range(max(0, q - 3), q + 1))

    def test_negative_left_context_means_unlimited(self):
        m = chunked_limited_mask(6, 6, -1, 0, torch.device("cpu"))[0, 0]
        assert m.tolist() == torch.ones(6, 6).tril().bool().tolist()

    def test_every_query_keeps_at_least_its_own_chunk(self):
        """No row is empty, so the mask alone never produces a NaN softmax row —
        the only way to get one is padding, which the encoder handles separately."""
        m = chunked_limited_mask(37, 37, 20, 6, torch.device("cpu"))
        assert bool(m.any(dim=-1).all())


class TestRelativePositionEmbedding:
    def test_sin_and_cos_are_interleaved(self):
        """Upstream builds the table with ``stack([sin, cos], -1).reshape(...)``.
        Concatenating instead would be a silent permutation of the positional
        projection's input columns — no shape error, no exception, wrong bias."""
        dim, length = 8, 4
        table = relative_position_embedding(length, dim, torch.device("cpu"), torch.float32)
        assert table.shape == (1, 2 * length - 1, dim)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # Row 0 is relative distance +(length - 1).
        pos = float(length - 1)
        torch.testing.assert_close(table[0, 0, 0::2], torch.sin(pos * inv_freq))
        torch.testing.assert_close(table[0, 0, 1::2], torch.cos(pos * inv_freq))

    def test_positions_run_from_plus_to_minus(self):
        table = relative_position_embedding(5, 4, torch.device("cpu"), torch.float32)
        # The centre row is distance 0: sin 0 = 0, cos 0 = 1.
        centre = table[0, 4]
        torch.testing.assert_close(centre[0::2], torch.zeros(2))
        torch.testing.assert_close(centre[1::2], torch.ones(2))


def _attention_sensitive_encoder(**overrides):
    """A tiny encoder whose output moves when the attention's key set does.

    The shared random init (every parameter ``N(0, 0.05)``, LayerNorm gains
    included) leaves attention almost invisible at the output: a block missing
    the oldest trained chunk moved it by 3e-7, under any fp32 tolerance.  Unit
    gains and ``N(0, 0.3)`` attention weights make that 1e-4 or more, against
    1e-6 of fp32 rounding.
    """
    from oasr.layers import LayerNorm
    from oasr.layers.norm import LayerNormActivation

    enc = TestStreamingEqualsOffline._encoder(**overrides)
    with torch.no_grad():
        for module in enc.modules():
            if isinstance(module, (LayerNorm, LayerNormActivation)):
                module.weight.fill_(1.0)
                module.bias.zero_()
        for layer in enc.layers:
            for p in layer.self_attn.parameters():
                torch.nn.init.normal_(p, std=0.3)
    return enc


class TestOfflineAttentionBlocks:
    """The offline attention scores each block of queries against its own key window.

    Upstream builds the whole ``T x (2T - 1)`` relative table and masks all but
    ~60 keys per query; at 400 s that was 2 GiB per layer, and it is what ran
    long audio out of memory.  Blocking may change what is *computed*, never
    what is *attended to*: the windows are checked against the mask's
    definition, the forward against the dense one, and the bias against growing
    with the utterance.
    """

    @pytest.mark.parametrize(
        "left,right,block", [(12, 1, 4), (12, 1, 64), (56, 3, 64), (56, 13, 64), (56, 2, 7)]
    )
    def test_every_block_holds_every_key_its_queries_may_see(self, left, right, block):
        """Scattered back to absolute positions, the blocked mask is the dense one.

        A key a query may see but its block does not hold would come back False
        here; ``(56, 2, 7)`` is the case where the history is not a whole number
        of chunks (``56 // 3 * 3 = 54``).
        """
        from oasr.models.nemotron.encoder import AttentionBlocks, blocked_window_mask

        chunk = right + 1
        size = chunk * -(-block // chunk)
        # Several blocks whatever the dense-below threshold says, the last one partial.
        blocks = AttentionBlocks(size, (left // chunk) * chunk, 7)
        t = blocks.num * size - 3
        lengths = torch.tensor([t, t - 2 * size + 1, 2])
        got = blocked_window_mask(lengths, blocks, left, right)
        got = got.view(len(lengths), blocks.num, blocks.size, blocks.keys)

        scattered = torch.zeros(len(lengths), t, t, dtype=torch.bool)
        for n in range(blocks.num):
            q0, k0 = n * size, n * size - blocks.left
            rows = got[:, n, : min(size, t - q0)]
            lo, hi = max(0, -k0), min(blocks.keys, t - k0)
            assert not rows[..., :lo].any() and not rows[..., hi:].any()
            scattered[:, q0 : q0 + rows.size(1), k0 + lo : k0 + hi] = rows[..., lo:hi]
        keep = torch.arange(t).unsqueeze(0) < lengths.unsqueeze(1)
        want = chunked_limited_mask(t, t, left, right, torch.device("cpu"))[0] & keep.unsqueeze(1)
        assert torch.equal(scattered, want)

    def test_one_dense_block_until_blocks_halve_the_scores(self):
        """The released window: chunk 4, 56 frames of history, so 120 keys a block."""
        from oasr.models.nemotron.encoder import AttentionBlocks, offline_attention_blocks

        assert offline_attention_blocks(240, 56, 3, 64) == AttentionBlocks(240, 0, 1)
        assert offline_attention_blocks(241, 56, 3, 64) == AttentionBlocks(64, 56, 4)
        # A block is whole trained chunks, and the history is too.
        assert offline_attention_blocks(1000, 56, 13, 64) == AttentionBlocks(70, 56, 15)
        assert offline_attention_blocks(1000, 56, 2, 64) == AttentionBlocks(66, 54, 16)
        # Unlimited history has no window to block by.
        assert offline_attention_blocks(5000, -1, 3, 64) == AttentionBlocks(5000, 0, 1)

    @pytest.mark.parametrize("lookahead,block", [(0, 16), (1, 64), (1, 7), (3, 64)])
    def test_the_blocked_forward_equals_the_dense_one(self, lookahead, block, monkeypatch):
        """Ragged lengths, so padded keys and fully masked query rows are in play."""
        from oasr.models.nemotron import encoder as encoder_module

        enc = _attention_sensitive_encoder(
            default_num_lookahead_tokens=lookahead, sliding_window=4 * (lookahead + 1) + 1
        )
        feats = torch.randn(3, 8 * 300, enc.config.num_mel_bins)
        lengths = torch.tensor([8 * 300, 8 * 170, 8 * 12])
        with torch.no_grad():
            monkeypatch.setattr(encoder_module, "OFFLINE_BLOCK_FRAMES", 10**9)
            dense, keep = enc(feats, lengths)
            monkeypatch.setattr(encoder_module, "OFFLINE_BLOCK_FRAMES", block)
            blocked, _ = enc(feats, lengths)
        blocks = encoder_module.offline_attention_blocks(
            dense.size(1), *enc.attention_context(), block
        )
        assert blocks.num > 1
        valid = keep.squeeze(1)
        torch.testing.assert_close(blocked[valid], dense[valid], rtol=0, atol=1e-5)

    def test_the_bias_is_sized_by_the_window_not_the_utterance(self, monkeypatch):
        """What the change is for: the bias handed to the attention is
        ``(B * num, H, size, keys)``, not ``(B, H, T, T)``."""
        from oasr.models.nemotron.encoder import offline_attention_blocks

        enc = _attention_sensitive_encoder()
        attn = enc.layers[0].self_attn.attn
        seen = []

        def spy(*args, **kwargs):
            seen.append(tuple(kwargs["attn_bias"].shape))
            return type(attn).forward(attn, *args, **kwargs)

        monkeypatch.setattr(attn, "forward", spy)
        feats = torch.randn(2, 8 * 600, enc.config.num_mel_bins)
        with torch.no_grad():
            out, _ = enc(feats, torch.tensor([8 * 600, 8 * 400]))
        blocks = offline_attention_blocks(out.size(1), *enc.attention_context())
        assert seen == [(2 * blocks.num, enc.config.num_attention_heads, blocks.size, blocks.keys)]
        assert blocks.keys * 4 < out.size(1)


def _attend_by(monkeypatch, path: str) -> None:
    """Send the encoder's attention by ``"window"`` or ``"blocks"``, whatever this
    device has a kernel for: without one, the window runs on fmha's reference."""
    from oasr.layers import Attention

    monkeypatch.setattr(Attention, "takes_window", lambda self, x, paged=False: path == "window")


class TestWindowedAttention:
    """Where a kernel takes the trained window it is handed over, and no mask is built.

    The query blocks (:class:`TestOfflineAttentionBlocks`) are the reference: both
    compute the masked attention, one by materializing the mask.  On the CPU both
    run SDPA, so what is compared is this encoder's arithmetic: the window's edges,
    the distance each score belongs to, ``u`` in the projection's bias and the
    ``v - u`` term added per distance.
    """

    @pytest.mark.parametrize("bias", [False, True], ids=["", "projection_bias"])
    @pytest.mark.parametrize("lookahead", [0, 1, 3, 6])
    def test_the_windowed_forward_equals_the_blocked_one(self, lookahead, bias, monkeypatch):
        """Ragged lengths: padded keys, and rows with no key at all.  The history is
        half a chunk past a whole number of them, which the trained mask drops."""
        chunk = lookahead + 1
        enc = _attention_sensitive_encoder(
            default_num_lookahead_tokens=lookahead,
            sliding_window=4 * chunk + chunk // 2 + 1,
            attention_bias=bias,
        )
        feats = torch.randn(3, 8 * 150, enc.config.num_mel_bins)
        lengths = torch.tensor([8 * 150, 8 * 85, 8 * 12])
        got = {}
        with torch.no_grad():
            for path in ("blocks", "window"):
                _attend_by(monkeypatch, path)
                got[path], keep = enc(feats, lengths)
        valid = keep.squeeze(1)
        torch.testing.assert_close(got["window"][valid], got["blocks"][valid], rtol=0, atol=1e-5)

    @pytest.mark.parametrize("lookahead,steps", [(0, 2), (1, 1), (1, 4), (3, 4), (6, 1)])
    def test_a_windowed_stream_equals_its_offline_pass(self, lookahead, steps, monkeypatch):
        """``steps`` trained chunks a step, so a step's rows do not share one window,
        and a stream admitted late, whose cache still starts with zeros."""
        chunk = lookahead + 1
        enc = _attention_sensitive_encoder(
            default_num_lookahead_tokens=lookahead, sliding_window=4 * chunk + 1
        )
        cfg, att, states = _streaming_harness(enc, steps * chunk)
        window = steps * chunk * enc.subsampling_rate
        feats = torch.randn(2, window * 16, enc.config.num_mel_bins)
        with torch.no_grad():
            _attend_by(monkeypatch, "window")
            streamed = _stream_encoder(
                enc, cfg, att, states, feats, steps * chunk, admit_at={0: 0, 1: 3}
            )
            for path in ("window", "blocks"):
                _attend_by(monkeypatch, path)
                for row, heard in ((0, feats[:1]), (1, feats[1:, : window * 13])):
                    want, _ = enc(heard, torch.tensor([heard.size(1)]))
                    got = streamed[row]
                    torch.testing.assert_close(got, want[:, : got.size(1)], rtol=0, atol=1e-5)

    def test_unlimited_history_keeps_the_blocks(self, monkeypatch):
        """Nothing bounds the distances then, so there is no fixed table to keep."""
        from oasr.models.nemotron.encoder import BlockPlan

        _attend_by(monkeypatch, "window")
        enc, plans = _attention_sensitive_encoder(sliding_window=0), []
        enc.layers[0].register_forward_pre_hook(lambda module, args: plans.append(args[1]))
        with torch.no_grad():
            out, _ = enc(torch.randn(1, 8 * 40, 32), torch.tensor([8 * 40]))
        assert isinstance(plans[0], BlockPlan) and torch.isfinite(out).all()

    def test_the_bias_costs_one_column_a_distance(self, monkeypatch):
        """Not one a key: what the attention reads as ``(B, H, T, T)`` is a view of
        ``T`` rows of the ~70 distances the window reaches, and nothing is masked."""
        from oasr.layers import AttentionWindow

        enc = _attention_sensitive_encoder(sliding_window=57, default_num_lookahead_tokens=3)
        attn = enc.layers[0].self_attn.attn
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return type(attn).forward(attn, *args, **kwargs)

        _attend_by(monkeypatch, "window")
        monkeypatch.setattr(attn, "forward", spy)
        with torch.no_grad():
            out, _ = enc(torch.randn(2, 8 * 300, 32), torch.tensor([8 * 300, 8 * 200]))
        (call,), t = seen, out.size(1)
        assert t % 8 == 5
        assert call["window"] == AttentionWindow(56, 0, 4, 0)
        assert call["kv_lens"].tolist() == [t, 8 * 200 // 8 + 1]
        bias = call["attn_bias"]
        assert tuple(bias.shape) == (2, 2, t, t)
        assert bias.untyped_storage().nbytes() == 4 * (2 * 2 * (t + 3) * (72 + 1))
        # Every stride and the start are whole 16-byte vectors of a 16-bit type.
        assert not any(stride % 8 for stride in bias.stride()[:3])
        assert bias.stride(3) == 1 and bias.storage_offset() % 8 == 0

    def test_the_position_rows_follow_the_weights(self, monkeypatch):
        """They are kept between calls, so a changed weight has to reach them -- and
        the ones it replaces stay alive for a graph that was captured with them."""
        _attend_by(monkeypatch, "window")
        enc = _attention_sensitive_encoder()
        feats, lens = torch.randn(1, 8 * 40, 32), torch.tensor([8 * 40])
        with torch.no_grad():
            before, _ = enc(feats, lens)
            layer = enc.layers[0].self_attn
            ((_, old),) = layer._rows.values()
            enc(feats, lens)
            assert next(iter(layer._rows.values()))[1] is old
            for name in ("bias_u", "bias_v", "relative_k_proj.weight"):
                layer.get_parameter(name).mul_(1.5)
                after, _ = enc(feats, lens)
                fresh = _attention_sensitive_encoder()
                fresh.load_state_dict(enc.state_dict())
                want, _ = fresh(feats, lens)
                assert torch.equal(after, want) and not torch.equal(after, before)
                before = after
        assert len(layer._rows) == 1 and any(rows is old for rows in layer._retired_rows)

    @pytest.mark.cuda
    def test_the_position_rows_are_not_built_inside_a_capture(self, monkeypatch):
        """There they would be computed when the graph replays, and read before it."""
        enc = TestOfflineForwardStaysCapturable._encoder().half()
        _attend_by(monkeypatch, "window")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with torch.no_grad(), pytest.raises(RuntimeError, match="run one eager forward"):
            enc(torch.randn(1, 320, 32, device="cuda").half(), torch.tensor([320], device="cuda"))

    @pytest.mark.cuda
    def test_no_padded_frame_reaches_a_valid_one(self):
        """The layers no longer zero a row that has no key left, so what its frames
        hold must not matter: any other padding gives the same bits."""
        enc = TestOfflineForwardStaysCapturable._encoder(sliding_window=9).half()
        lengths = torch.tensor([90, 61, 25, 2], device="cuda", dtype=torch.int32)
        hidden = torch.randn(4, 90, 32, device="cuda").half()
        padded = torch.arange(90, device="cuda") >= lengths[:, None]
        out = []
        with torch.no_grad():
            for scale in (0.0, 1.0, 50.0):
                x = torch.where(padded[..., None], torch.randn_like(hidden) * scale, hidden)
                enc.subsampling.forward = lambda xs, xs_lens, x=x: (x, lengths)
                got, keep = enc(hidden, lengths)
                out.append(got[keep.squeeze(1)])
        assert torch.isfinite(out[0]).all()
        assert torch.equal(out[0], out[1]) and torch.equal(out[0], out[2])

    @pytest.mark.cuda
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("hopper", ["1", "0"], ids=["", "ampere_mainloop"])
    def test_a_served_dtype_matches_the_blocked_fp32_pass(self, dtype, hopper, monkeypatch):
        """The kernels themselves, offline and streaming, on either C++ mainloop."""
        import oasr.jit.fmha as jit_fmha

        monkeypatch.setenv("OASR_FMHA_SM90", hopper)
        jit_fmha.sm90_lane_enabled.cache_clear()
        try:
            geometry = {"default_num_lookahead_tokens": 3, "sliding_window": 17}
            geometry.update(hidden_size=64, num_mel_bins=32)
            ref = _attention_sensitive_encoder(**geometry).cuda()
            enc = _attention_sensitive_encoder(**geometry).to("cuda", dtype)
            if not enc.layers[0].self_attn.attn.takes_window(torch.empty(0).to("cuda", dtype)):
                pytest.skip("no kernel takes a window on this device")
            feats = torch.randn(3, 8 * 150, 32, device="cuda")
            lengths = torch.tensor([8 * 150, 8 * 85, 8 * 12], device="cuda")
            with torch.no_grad():
                want, keep = ref(feats, lengths)
                got, _ = enc(feats.to(dtype), lengths)
                assert enc.layers[0].self_attn._rows and not ref.layers[0].self_attn._rows
                valid = keep.squeeze(1)
                tol = 0.02 if dtype is torch.float16 else 0.08
                torch.testing.assert_close(got[valid].float(), want[valid], rtol=0, atol=tol)

                cfg, att, states = _streaming_harness(enc, 16)
                heard = feats[:2, : 128 * 9]
                streamed = _stream_encoder(
                    enc, cfg, att, states, heard.to(dtype), 16, admit_at={0: 0, 1: 2}
                )
                for row, n in ((0, 9), (1, 7)):
                    own = heard[row : row + 1, : 128 * n]
                    want, _ = ref(own, torch.tensor([own.size(1)], device="cuda"))
                    assert streamed[row].size(1) == 16 * n
                    torch.testing.assert_close(
                        streamed[row].float(), want[:, : 16 * n], rtol=0, atol=tol
                    )
        finally:
            monkeypatch.undo()
            jit_fmha.sm90_lane_enabled.cache_clear()

    @pytest.mark.cuda
    @pytest.mark.parametrize("mode", ["sdpa", "cute", "switched_off"])
    def test_a_lane_without_a_window_keeps_the_blocks(self, mode, monkeypatch):
        """Data-center Blackwell and Turing have no lane, and a process may name one
        that takes no window or turn it off (``OASR_ATTN_WINDOW=0``): all run the
        query blocks, not a ``(T, T)`` mask."""
        from oasr.jit.attention import get_backend_mode, set_backend_mode
        from oasr.models.nemotron.encoder import BlockPlan

        enc = TestOfflineForwardStaysCapturable._encoder().half()
        plans = []
        enc.layers[0].register_forward_pre_hook(lambda module, args: plans.append(args[1]))
        before = get_backend_mode()
        if mode == "switched_off":
            monkeypatch.setattr("oasr.layers.attention.core._KERNEL_WINDOW", False)
        else:
            set_backend_mode(mode)
        try:
            with torch.no_grad():
                out, _ = enc(
                    torch.randn(1, 2400, 32, device="cuda").half(),
                    torch.tensor([2400], device="cuda"),
                )
        finally:
            set_backend_mode(before)
        assert isinstance(plans[0], BlockPlan) and plans[0].blocks.num > 1
        assert torch.isfinite(out).all()


class TestPredictorProtocol:
    """The four operations that let one greedy loop drive a recurrent predictor."""

    @staticmethod
    def _predictor() -> NemotronRnntPredictor:
        torch.manual_seed(0)
        return NemotronRnntPredictor(vocab_size=16, hidden_size=8, num_layers=2, blank_id=15)

    def test_start_state_is_the_sos_step_not_zeros(self):
        """NeMo runs the LSTM once on the blank embedding (a zero row, via
        ``padding_idx``) from a zero hidden state before the first frame.  Handing
        back zeros instead would drop a constant out of every first-frame joint —
        and would still decode, just worse."""
        p = self._predictor()
        with torch.no_grad():
            p.embedding.weight[15].zero_()
            state = p.init_state(3, torch.device("cpu"))
        prediction = p.predict(state)
        assert prediction.shape == (3, 8)
        assert prediction.abs().max() > 0, "SOS prediction collapsed to zeros"
        # Every row starts identically: the state depends only on the blank token.
        torch.testing.assert_close(prediction[0], prediction[1])

    def test_advance_leaves_non_emitting_rows_untouched(self):
        """The greedy loop steps the whole batch and keeps the result only where a
        row emitted, so a blanking row must come back bit-identical — otherwise its
        next projection silently drifts."""
        p = self._predictor()
        state = p.init_state(4, torch.device("cpu"))
        tokens = torch.tensor([1, 2, 3, 4])
        emit = torch.tensor([True, False, True, False])
        with torch.no_grad():
            new = p.advance(state, tokens, emit)
        for before, after in zip(state, new):
            torch.testing.assert_close(before[..., 1, :], after[..., 1, :])
            torch.testing.assert_close(before[..., 3, :], after[..., 3, :])
        assert not torch.allclose(state[0][0], new[0][0])

    def test_advance_matches_a_per_row_step(self):
        """Batched-and-masked must equal stepping the emitting row alone."""
        p = self._predictor()
        batched = p.init_state(2, torch.device("cpu"))
        with torch.no_grad():
            moved = p.advance(batched, torch.tensor([5, 9]), torch.tensor([True, False]))
            solo = p.advance(
                p.init_state(1, torch.device("cpu")), torch.tensor([5]), torch.tensor([True])
            )
        torch.testing.assert_close(moved[0][:1], solo[0])

    def test_stack_and_unstack_round_trip(self):
        p = self._predictor()
        states = [p.init_state(1, torch.device("cpu")) for _ in range(3)]
        with torch.no_grad():
            states[1] = p.advance(states[1], torch.tensor([7]), torch.tensor([True]))
        split = p.unstack_states(p.stack_states(states))
        assert len(split) == 3
        for original, restored in zip(states, split):
            for a, b in zip(original, restored):
                torch.testing.assert_close(a, b)

    def test_recurrent_state_is_not_a_label_window(self):
        """Which is what tells the decode strategy to refuse beam search rather
        than reorder a state it cannot express."""
        assert self._predictor().label_window_state is False


class TestTinyModel:
    """Built and run on CPU/fp32 — the property the parity oracles depend on."""

    def test_forward_shapes(self):
        cfg = _tiny_config()
        model = NemotronModel.from_config(cfg)
        model.eval()
        frames = 200
        features = torch.randn(2, frames, cfg.encoder.num_mel_bins)
        lengths = torch.tensor([frames, frames // 2])
        with torch.no_grad():
            hidden, out_lengths = model.encode_offline(features, lengths)
        expected = frames
        for _ in range(3):
            expected = expected // 2 + 1
        assert hidden.shape == (2, expected, cfg.encoder.hidden_size)
        assert out_lengths.tolist() == [expected, (((frames // 2) // 2 + 1) // 2 + 1) // 2 + 1]
        assert torch.isfinite(hidden).all()

    def test_joint_shapes_and_vocabulary_width(self):
        cfg = _tiny_config()
        model = NemotronModel.from_config(cfg)
        enc = torch.randn(3, cfg.encoder.hidden_size)
        dec = torch.randn(3, cfg.decoder_hidden_size)
        logits = model.joiner(enc, dec)
        assert logits.shape == (3, cfg.vocab_size)

    def test_joiner_aliases_the_registered_joint(self):
        """A property, not a second attribute: assigning the module twice would
        duplicate every joint tensor in the state dict."""
        model = NemotronModel.from_config(_tiny_config())
        assert model.joiner is model.joint
        keys = [k for k in model.state_dict() if "encoder_proj" in k]
        assert keys == ["joint.encoder_proj.weight", "joint.encoder_proj.bias"]

    def test_prompt_projector_is_optional(self):
        """``num_prompts = 0`` is the sibling ``nemotron_asr_streaming`` layout
        (no language conditioning); the encoder projection then consumes the
        encoder output directly."""
        model = NemotronModel.from_config(_tiny_config(num_prompts=0))
        assert model.prompt_projector is None
        with torch.no_grad():
            hidden, _ = model.encode_offline(torch.randn(1, 120, 32), torch.tensor([120]))
        assert torch.isfinite(hidden).all()

    def test_declared_metadata(self):
        model = NemotronModel.from_config(_tiny_config())
        assert model.default_decode_type == "transducer"
        assert model.capabilities == frozenset({"transducer"})
        assert model.streaming_kind == "paged"
        assert model.head is None
        assert model.blank_id == 31

    def test_cache_spec_declares_everything_a_chunk_carries(self):
        """The engine builds the whole streaming cache from this one descriptor, so
        a missing declaration is a silently reset piece of state rather than an
        error.  Five things: paged K/V geometry, the conv left-context width, the
        per-subsampling-stage tails, the stream's language-prompt slot (kept across
        a turn reset), and the *trained* attention window that makes the engine
        pre-fill the K/V window instead of growing it."""
        model = NemotronModel.from_config(_tiny_config())
        spec = model.cache_spec
        assert spec is not None
        assert (spec.num_layers, spec.n_kv_head, spec.hidden_dim) == (2, 2, 32)
        assert spec.conv_kernel_size == 9  # -> 8 frames of conv left-context
        assert [s.name for s in spec.stream_states] == [
            "subsample.0",
            "subsample.1",
            "subsample.2",
            "prompt",
        ]
        assert [s.persistent for s in spec.stream_states] == [False, False, False, True]
        assert spec.stream_states[-1].dtype == torch.int64
        # sliding_window - 1: part of the trained mask, not a cache preference.
        assert spec.fixed_attention_window == 12

    def test_transducer_capability_surface_is_satisfied(self):
        from oasr.models.interfaces import missing_members

        model = NemotronModel.from_config(_tiny_config())
        assert missing_members(model, "transducer") == []


# ---------------------------------------------------------------------------
# The language prompt: folded into a per-row bias, chosen per request
# ---------------------------------------------------------------------------

#: A table shaped like the released one: bare codes, regional locales, the
#: ``xx-XX`` generic spelling, and ``auto``.  Slots fit ``_tiny_config``'s 8.
_TINY_PROMPTS = {
    "auto": 1,
    "en": 0,
    "en-US": 0,
    "en-GB": 2,
    "vi-VN": 3,
    "zh-CN": 4,
    "zh-TW": 5,
    "zh-ZH": 4,
    "fr-CA": 6,
    "fr-BE": 7,
}


def _tiny_prompted(**overrides) -> NemotronModel:
    torch.manual_seed(5)
    return NemotronModel.from_config(_tiny_config(prompt_dictionary=_TINY_PROMPTS, **overrides))


def _unfolded_projector_state(projector) -> dict:
    """The projector's weights in upstream's layout: one ``linear_1`` over ``[h, onehot]``.

    Built from the folded module by the inverse split, with the bias column
    chosen so ``W_p^T + b`` reproduces the table exactly in fp32.
    """
    sd = projector.state_dict()
    bias = torch.randn(projector.intermediate_size)
    prompt_cols = (sd["prompt_bias.weight"] - bias).t()
    return {
        "linear_1.weight": torch.cat([sd["linear_h.weight"], prompt_cols], dim=1),
        "linear_1.bias": bias,
        "linear_2.weight": sd["linear_2.weight"],
        "linear_2.bias": sd["linear_2.bias"],
    }


def _concat_reference(state: dict, hidden, prompt_ids, num_prompts):
    """Upstream's arithmetic, written out: concat the one-hot, two projections."""
    import torch.nn.functional as F

    one_hot = F.one_hot(prompt_ids, num_prompts).to(hidden.dtype)
    one_hot = one_hot[:, None, :].expand(-1, hidden.size(1), -1)
    x = torch.cat([hidden, one_hot], dim=-1)
    w1, b1 = state["linear_1.weight"].to(hidden), state["linear_1.bias"].to(hidden)
    w2, b2 = state["linear_2.weight"].to(hidden), state["linear_2.bias"].to(hidden)
    return F.linear(torch.relu(F.linear(x, w1, b1)), w2, b2)


class TestPromptFold:
    """``linear_1([h, onehot(id)]) == W_h h + (W_p[:, id] + b)``, one table row per prompt."""

    def _projector(self):
        from oasr.models.nemotron.predictor import NemotronPromptProjector

        torch.manual_seed(11)
        return NemotronPromptProjector(32, 8, 48).eval()

    def test_an_upstream_linear_1_is_split_on_load(self):
        projector = self._projector()
        state = _unfolded_projector_state(projector)
        fresh = self._projector()
        fresh.load_state_dict(state, strict=True)  # nothing missing, nothing unexpected
        w1, b1 = state["linear_1.weight"], state["linear_1.bias"]
        assert torch.equal(fresh.linear_h.weight, w1[:, :32])
        assert torch.equal(fresh.prompt_bias.weight, w1[:, 32:].t() + b1)

    def test_the_table_is_summed_in_fp32_and_rounded_once(self):
        """A bf16 checkpoint loaded into an fp16 model: ``W_p + b`` is summed in fp32
        and rounded once, at the copy -- not rounded to bf16 as a sum and again to
        fp16 by the copy."""
        projector = self._projector()
        state = {k: v.bfloat16() for k, v in _unfolded_projector_state(projector).items()}
        half = self._projector().half()
        half.load_state_dict(state, strict=True)
        w1, b1 = state["linear_1.weight"].float(), state["linear_1.bias"].float()
        once = (w1[:, 32:].t() + b1).half()
        twice = (state["linear_1.weight"][:, 32:].t() + state["linear_1.bias"]).half()
        assert not torch.equal(once, twice)  # the two orders are distinguishable here
        assert torch.equal(half.prompt_bias.weight, once)

    def test_a_folded_state_dict_loads_as_is(self):
        projector = self._projector()
        fresh = self._projector()
        torch.nn.init.zeros_(fresh.prompt_bias.weight)
        fresh.load_state_dict(projector.state_dict(), strict=True)
        for a, b in zip(fresh.state_dict().values(), projector.state_dict().values()):
            assert torch.equal(a, b)

    def test_the_fold_equals_the_concat_per_row(self):
        """fp32 on CPU, where the only difference is summation order."""
        projector = self._projector()
        state = _unfolded_projector_state(projector)
        hidden = torch.randn(3, 20, 32)
        ids = torch.tensor([0, 5, 2])
        with torch.no_grad():
            got = projector(hidden, ids)
            want = _concat_reference(state, hidden, ids, 8)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    @pytest.mark.cuda
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_the_fold_is_within_rounding_of_the_concat_in_a_served_dtype(self, dtype):
        """Not bit-identical: the GEMM output is rounded before the bias is added."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA")
        projector = self._projector()
        state = _unfolded_projector_state(projector)
        projector = projector.to("cuda", dtype)
        hidden = torch.randn(4, 64, 32, device="cuda", dtype=dtype)
        ids = torch.tensor([0, 7, 3, 3], device="cuda")
        with torch.no_grad():
            got = projector(hidden, ids).float()
            want = _concat_reference(state, hidden.float(), ids, 8)
        # Against an fp32 oracle: the fold stays at the served dtype's rounding.
        eps = torch.finfo(dtype).eps
        torch.testing.assert_close(got, want, atol=8 * eps, rtol=8 * eps)

    def test_a_pre_fold_native_checkpoint_loads_strictly(self):
        """A native checkpoint converted before the fold has ``linear_1`` keys, and the
        native loader is strict and stamps the model's own module versions -- which
        is why the split is keyed on the names, not on a version."""
        from oasr.checkpoints.native import load_native_weights

        model = _tiny_prompted()
        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("prompt_projector.")}
        for key, value in _unfolded_projector_state(model.prompt_projector).items():
            sd["prompt_projector." + key] = value
        fresh = _tiny_prompted()
        torch.nn.init.zeros_(fresh.prompt_projector.prompt_bias.weight)
        load_native_weights(fresh, sd)
        w1 = sd["prompt_projector.linear_1.weight"]
        b1 = sd["prompt_projector.linear_1.bias"]
        assert torch.equal(fresh.prompt_projector.prompt_bias.weight, w1[:, 32:].t() + b1)


class TestRequestLanguage:
    """A request's ``language`` picks its row's prompt slot, resolved against the table."""

    @pytest.mark.parametrize(
        "language, slot",
        [
            (None, 1),  # the checkpoint default (``auto`` here)
            ("en", 0),  # listed bare
            ("auto", 1),
            ("zh", 4),  # the table's generic ``zh-ZH``, not a region
            ("vi", 3),  # the one slot its locales share
        ],
    )
    def test_resolution_follows_the_table(self, language, slot):
        assert _tiny_prompted().resolve_prompt_id(language) == slot

    def test_a_language_whose_locales_disagree_is_refused_with_them_named(self):
        with pytest.raises(ValueError, match=r"ambiguous.*fr-BE.*fr-CA"):
            _tiny_prompted().resolve_prompt_id("fr")

    def test_an_unknown_language_is_refused(self):
        with pytest.raises(ValueError, match="not one this checkpoint knows"):
            _tiny_prompted().resolve_prompt_id("de")

    def test_without_a_table_nothing_is_declared_and_a_language_is_refused(self):
        model = NemotronModel.from_config(_tiny_config())
        assert model.encoder_options == ()
        with pytest.raises(ValueError, match="no language-prompt dictionary"):
            model.resolve_prompt_id("en")

    def test_an_out_of_range_slot_is_refused_at_construction(self):
        with pytest.raises(ValueError, match="prompt slots must lie in"):
            NemotronModel.from_config(_tiny_config(prompt_dictionary={"en": 8}))

    def test_offline_conditioning_is_per_row_and_absent_when_nobody_asks(self):
        from oasr.engine.request import DecodingOptions

        model = _tiny_prompted()
        cpu = torch.device("cpu")
        assert model.encoder_conditioning([None, DecodingOptions()], cpu) is None
        got = model.encoder_conditioning(
            [DecodingOptions(language="vi"), None, DecodingOptions(language="zh")], cpu
        )
        assert got is not None and got["prompt_ids"].tolist() == [3, 1, 4]
        assert model.stream_conditioning(DecodingOptions(language="en")) == {"prompt": 0}
        assert model.stream_conditioning(None) == {"prompt": 1}

    def test_each_offline_row_is_encoded_under_its_own_prompt(self):
        model = _tiny_prompted().eval()
        torch.manual_seed(2)
        feats = torch.randn(3, 96, 32)
        lengths = torch.full((3,), 96)
        ids = torch.tensor([0, 3, 5])
        with torch.no_grad():
            mixed, _ = model.encode_offline(feats, lengths, prompt_ids=ids)
            for row, slot in enumerate(ids.tolist()):
                alone, _ = model.encode_offline(
                    feats[row : row + 1], lengths[:1], prompt_ids=torch.tensor([slot])
                )
                torch.testing.assert_close(mixed[row : row + 1], alone, atol=1e-5, rtol=1e-5)
            default, _ = model.encode_offline(feats, lengths)
            pinned, _ = model.encode_offline(feats, lengths, prompt_ids=torch.full((3,), 1))
        assert torch.equal(default, pinned)  # ``None`` is the default slot, exactly
        assert not torch.allclose(mixed[1], default[1])  # and the slot matters

    def _strategy(self, model):
        from types import SimpleNamespace

        from oasr.engine.decode import Detokenizer
        from oasr.engine.decode.transducer import TransducerDecodeStrategy

        return TransducerDecodeStrategy(SimpleNamespace(), Detokenizer(None, None), model)

    def test_the_transducer_family_admits_language_on_a_prompted_checkpoint(self):
        from oasr.engine.request import DecodingOptions

        strategy = self._strategy(_tiny_prompted())
        strategy.validate_options(DecodingOptions(language="vi"))
        strategy.validate_options(DecodingOptions(language="vi"), streaming=True)
        with pytest.raises(ValueError, match="not one this checkpoint knows"):
            strategy.validate_options(DecodingOptions(language="de"))
        # ``task`` is still nothing this model can act on.
        with pytest.raises(ValueError, match="cannot honour the per-request 'task'"):
            strategy.validate_options(DecodingOptions(task="translate"))

    def test_the_same_family_refuses_language_where_nothing_conditions_on_it(self):
        """Rule 9: the option is the *model's* here, so a transducer without a
        language prompt -- an icefall one, or Nemotron without a table -- refuses it
        instead of decoding in its default language."""
        from torch import nn

        from oasr.engine.request import DecodingOptions
        from oasr.models.transducer import StatelessDecoder, TransducerJoiner, TransducerModel

        icefall = TransducerModel(
            nn.Identity(),
            StatelessDecoder(16, 8, blank_id=0, context_size=2),
            TransducerJoiner(8, 8, 8, 16),
            blank_id=0,
        ).eval()
        for model in (icefall, NemotronModel.from_config(_tiny_config())):
            with pytest.raises(ValueError, match="cannot honour the per-request 'language'"):
                self._strategy(model).validate_options(DecodingOptions(language="en"))


def _tiny_paged_nemotron(*, graphs: bool, dtype=torch.float16, max_batch_size: int = 2):
    """A tiny prompted Nemotron (random weights) on the paged runtime, on CUDA."""
    from types import SimpleNamespace

    from oasr.engine.config import EngineConfig
    from oasr.engine.streaming_backend.paged import PagedStreamingBackend

    enc = NemotronEncoderConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=128,
        conv_kernel_size=9,
        num_mel_bins=32,
        subsampling_conv_channels=16,
        sliding_window=13,
        default_num_lookahead_tokens=3,
    )
    model = _tiny_prompted(encoder=enc).eval().to("cuda", dtype)
    chunk = 4
    cfg = EngineConfig(
        chunk_size=chunk,
        max_batch_size=max_batch_size,
        max_num_blocks=64,
        device="cuda",
        dtype=dtype,
        use_cuda_graphs=graphs,
    )
    cache_cfg = cfg.build_cache_config(model.cache_spec)
    shim = SimpleNamespace(
        device="cuda",
        dtype=dtype,
        chunk_size=chunk,
        use_cuda_graphs=graphs,
        streaming_graph_pad_batch=False,
    )
    backend = PagedStreamingBackend(model, shim, cache_cfg, consumes="hidden")
    return backend, model


def _stream_request(stream_id, feats, language=None):
    from oasr.engine.request import DecodingOptions, Request

    req = Request(
        None,
        streaming=True,
        decoding=None if language is None else DecodingOptions(language=language),
    )
    req.stream_id = stream_id
    req.feature_buffer = feats
    req.feature_frames = int(feats.size(0))
    req.feature_cursor = 0
    req.offset = 0
    return req


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="OASR kernels require CUDA")
class TestStreamingPrompt:
    """Per-stream prompts on the paged runtime: per row, through capture, across resets."""

    @staticmethod
    def _run(backend, feats, languages, steps, first_id=0):
        reqs = [_stream_request(first_id + i, feats, lang) for i, lang in enumerate(languages)]
        for r in reqs:
            backend.allocate(r)
        outs = [[] for _ in reqs]
        for _ in range(steps):
            got = backend.forward_step(reqs)
            for i, r in enumerate(reqs):
                outs[i].append(got[r.request_id].clone())
        for r in reqs:
            backend.free(r)
        return [torch.cat(o, dim=0) for o in outs]

    @pytest.mark.parametrize("graphs", [False, True], ids=["eager", "cuda_graphs"])
    def test_each_stream_in_a_cohort_keeps_its_own_prompt(self, graphs):
        """Uniform cohorts first, so with graphs the mixed one *replays* shapes the
        uniform ones captured: a graph that had baked in the ids it was captured
        with would hand the second row the first row's prompt."""
        backend, _ = _tiny_paged_nemotron(graphs=graphs)
        torch.manual_seed(4)
        feats = torch.randn(backend.decoding_window * 3, 32, device="cuda", dtype=torch.float16)
        en = self._run(backend, feats, ["en", "en"], 3, first_id=0)
        vi = self._run(backend, feats, ["vi", "vi"], 3, first_id=2)
        captured = dict(getattr(backend._graph_cache, "_captured", {}))  # noqa: SLF001
        mixed = self._run(backend, feats, ["en", "vi"], 3, first_id=4)
        if graphs:  # every mixed chunk was a replay of a graph the uniform runs captured
            assert captured and backend._graph_cache._captured == captured  # noqa: SLF001
        assert not torch.equal(en[1], vi[1]), "the prompt does not reach the stream"
        assert torch.equal(mixed[0], en[0])
        assert torch.equal(mixed[1], vi[1])

    def test_the_prompt_is_written_at_admission(self):
        backend, model = _tiny_paged_nemotron(graphs=False)
        feats = torch.zeros(backend.decoding_window, 32, device="cuda", dtype=torch.float16)
        a, b = _stream_request(0, feats, "zh"), _stream_request(1, feats)
        backend.allocate(a)
        backend.allocate(b)
        rows = backend.state_cache.buffer_of("prompt")
        assert int(rows[a.slot_id]) == 4
        assert int(rows[b.slot_id]) == model.prompt_id
        backend.free(a)
        backend.free(b)

    @pytest.mark.parametrize("graphs", [False, True], ids=["eager", "cuda_graphs"])
    def test_a_turn_reset_keeps_the_prompt(self, graphs):
        """Rule 13's reset rewinds what the encoder heard, not what the request asked
        for: the turn after a reset must decode as a fresh stream *in the same
        language*.  Zeroing the prompt with the rest of the slot would hand the next
        turn slot 0 -- English -- and still produce a plausible transcript."""
        backend, _ = _tiny_paged_nemotron(graphs=graphs)
        window = backend.decoding_window
        torch.manual_seed(21)
        head = torch.randn(window * 2, 32, device="cuda", dtype=torch.float16)
        tail = torch.randn(window * 2, 32, device="cuda", dtype=torch.float16)

        reused = _stream_request(0, torch.cat([head, tail]), "vi")
        backend.allocate(reused)
        for _ in range(2):
            backend.forward_step([reused])
        backend.reset(reused)
        assert int(backend.state_cache.buffer_of("prompt")[reused.slot_id]) == 3
        reused.feature_cursor = window * 2
        got = [backend.forward_step([reused])[reused.request_id].clone() for _ in range(2)]

        fresh = _stream_request(1, tail, "vi")
        backend.allocate(fresh)
        want = [backend.forward_step([fresh])[fresh.request_id].clone() for _ in range(2)]
        if graphs:
            assert backend._graph_cache._captured  # noqa: SLF001
        for step, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a, b), f"chunk {step} after the reset lost the stream's prompt"
        for r in (reused, fresh):
            backend.free(r)

    def test_a_runtime_that_cannot_carry_the_prompt_is_refused(self):
        from oasr.engine.streaming_backend.base import build_streaming_backend

        with pytest.raises(ValueError, match="cannot carry per-stream conditioning"):
            build_streaming_backend("slot", _tiny_prompted(), None, None)


# ---------------------------------------------------------------------------
# Streaming, no checkpoint: does a chunked pass equal a whole-utterance one?
# ---------------------------------------------------------------------------


def _streaming_harness(enc, chunk_size, *, max_batch_size=2):
    """A hand-driven paged streaming rig for one encoder, on its device and dtype.

    Deliberately not the engine: this isolates the *encoder's* four caches from
    scheduling, feature extraction and decode, so a failure here is arithmetic
    rather than plumbing.  Most callers bring a CPU fp32 encoder because the
    claim being tested is equality, and fp16 would replace it with a tolerance.
    """
    from oasr.cache import AttentionCacheManager, BlockPool, CacheConfig, SlotStateCache
    from oasr.cache.cnn_cache import conv_state_spec

    spec, weight = enc.cache_spec, enc.layers[0].self_attn.bias_u
    num_left_chunks = -(-enc.fixed_attention_window // chunk_size) + 1
    cfg = CacheConfig(
        num_layers=spec.num_layers,
        n_kv_head=spec.n_kv_head,
        head_dim=spec.head_dim,
        hidden_dim=spec.hidden_dim,
        kernel_size=spec.conv_kernel_size,
        stream_states=spec.stream_states,
        prefill_kv_window=True,
        chunk_size=chunk_size,
        num_left_chunks=num_left_chunks,
        block_size_frames=chunk_size,
        max_num_blocks=max_batch_size * num_left_chunks + 8,
        max_blocks_per_seq=num_left_chunks + 4,
        max_batch_size=max_batch_size,
        device=weight.device,
        dtype=weight.dtype,
    )
    att = AttentionCacheManager(BlockPool(cfg), cfg)
    states = SlotStateCache(
        [conv_state_spec(cfg), *cfg.stream_states],
        max_batch_size=cfg.max_batch_size,
        device=cfg.device,
        dtype=cfg.dtype,
    )
    return cfg, att, states


def _stream_encoder(enc, cfg, att, states, feats, chunk_size, *, admit_at=None):
    """Feed ``feats (B, T, F)`` chunk by chunk; return ``(B, n_enc, D)`` per row.

    ``admit_at`` optionally staggers admission (``{row: step}``) so a *young*
    stream shares a cohort with a mature one — the case the prefilled window's
    leading zero columns exist for.
    """
    from oasr.cache.cnn_cache import CONV_STATE

    B, total, _ = feats.shape
    window = chunk_size * enc.subsampling_rate
    cache_t1 = cfg.prefilled_cache_frames
    admit_at = admit_at or dict.fromkeys(range(B), 0)
    offsets = [0] * B
    outs: dict = {b: [] for b in range(B)}
    live = []
    for step in range(total // window):
        for b in range(B):
            if admit_at[b] == step:
                att.allocate_stream(b, slot_id=b)
                states.allocate_stream(b, slot_id=b)
                live.append(b)
        if not live:
            continue
        slot_ids = torch.tensor(live, dtype=torch.long, device=feats.device)
        att.prepare_chunks_batched(live)
        assert (att.cache_seqlens.index_select(0, slot_ids) == cache_t1).all()
        caches, _, _ = att.get_batched_paged_caches(slot_ids)
        views = states.views(slot_ids)
        xs = torch.stack(
            [
                feats[b, (step - admit_at[b]) * window : (step - admit_at[b] + 1) * window]
                for b in live
            ]
        )
        out = enc.forward_chunk_paged(
            xs,
            torch.tensor([offsets[b] for b in live], dtype=torch.int32, device=feats.device),
            caches,
            views[CONV_STATE],
            cache_t1=cache_t1,
            states=views,
        )
        att.commit_chunks_paged_batched(live, out.size(1))
        for i, b in enumerate(live):
            offsets[b] += out.size(1)
            outs[b].append(out[i : i + 1])
    return {b: torch.cat(v, dim=1) for b, v in outs.items() if v}


class TestStreamingEqualsOffline:
    """The gate for the whole streaming path, on arithmetic rather than transcripts.

    Every cache in play is a *replacement for padding an offline pass applies*, so
    "equal" is the right bar and a tolerance would hide exactly the failures worth
    catching — a stride-grid phase shift, a mis-sized left context, a position
    table built for the wrong length.
    """

    @staticmethod
    def _encoder(**overrides):
        from oasr.models.nemotron.encoder import NemotronEncoder

        kwargs = {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "conv_kernel_size": 9,
            "num_mel_bins": 32,
            "subsampling_conv_channels": 16,
            "sliding_window": 13,
            "default_num_lookahead_tokens": 1,
            "max_position_embeddings": 500,
        }
        kwargs.update(overrides)
        cfg = NemotronEncoderConfig(**kwargs)
        torch.manual_seed(0)
        enc = NemotronEncoder(cfg).eval()
        for p in enc.parameters():
            torch.nn.init.normal_(p, std=0.05)
        return enc

    def test_input_past_max_position_embeddings_is_encoded(self):
        """``max_position_embeddings`` is upstream's table size, not an input limit.

        The relative table is built for each length -- NeMo extends its own the
        same way -- so the field must not change the output.  It used to reject
        anything past it: 400 s on the shipped config, which streaming decodes.
        """
        short = self._encoder(max_position_embeddings=8)
        long = self._encoder(max_position_embeddings=5000)
        long.load_state_dict(short.state_dict())
        feats = torch.randn(1, short.subsampling_rate * 30, short.config.num_mel_bins)
        lens = torch.tensor([feats.size(1)], dtype=torch.int32)
        with torch.no_grad():
            got, _ = short(feats, lens)
            want, _ = long(feats, lens)
        assert got.size(1) > 8
        assert torch.equal(got, want)

    @pytest.mark.parametrize("chunk_size", [2, 4, 8])
    def test_a_chunked_pass_equals_the_whole_utterance(self, chunk_size):
        enc = self._encoder()
        cfg, att, states = _streaming_harness(enc, chunk_size)
        window = chunk_size * enc.subsampling_rate
        feats = torch.randn(2, window * 10, enc.config.num_mel_bins)
        with torch.no_grad():
            offline, _ = enc(feats, torch.tensor([feats.size(1)] * 2, dtype=torch.int32))
            streamed = _stream_encoder(enc, cfg, att, states, feats, chunk_size)
        got = torch.cat([streamed[0], streamed[1]], dim=0)
        n = got.size(1)
        # Offline emits one extra frame per stage from the utterance-end right pad;
        # in a stream those frames arrive with the next chunk.
        assert offline.size(1) >= n
        torch.testing.assert_close(got, offline[:, :n], rtol=0, atol=2e-6)

    def test_a_long_stream_equals_its_blocked_offline_pass(self):
        """Past ``2 * keys`` frames the offline attention runs in blocks, each one a
        streaming step with ``cache_t1 = left``; the stream checks all of them."""
        from oasr.models.nemotron.encoder import offline_attention_blocks

        enc = _attention_sensitive_encoder()
        chunk_size = 4
        cfg, att, states = _streaming_harness(enc, chunk_size)
        window = chunk_size * enc.subsampling_rate
        feats = torch.randn(2, window * 50, enc.config.num_mel_bins)
        with torch.no_grad():
            offline, _ = enc(feats, torch.tensor([feats.size(1)] * 2, dtype=torch.int32))
            streamed = _stream_encoder(enc, cfg, att, states, feats, chunk_size)
        assert offline_attention_blocks(offline.size(1), *enc.attention_context()).num > 1
        got = torch.cat([streamed[0], streamed[1]], dim=0)
        torch.testing.assert_close(got, offline[:, : got.size(1)], rtol=0, atol=1e-5)

    @pytest.mark.parametrize("lookahead", [0, 3])
    def test_every_trained_lookahead_streams(self, lookahead):
        """The chunk width *is* ``lookahead + 1``, so this varies the mask geometry
        and the number of trained chunks a step covers at once."""
        enc = self._encoder(
            default_num_lookahead_tokens=lookahead, sliding_window=4 * (lookahead + 1) + 1
        )
        chunk_size = 2 * (lookahead + 1)
        cfg, att, states = _streaming_harness(enc, chunk_size)
        window = chunk_size * enc.subsampling_rate
        feats = torch.randn(1, window * 8, enc.config.num_mel_bins)
        with torch.no_grad():
            offline, _ = enc(feats, torch.tensor([feats.size(1)], dtype=torch.int32))
            streamed = _stream_encoder(enc, cfg, att, states, feats, chunk_size)[0]
        n = streamed.size(1)
        torch.testing.assert_close(streamed, offline[:, :n], rtol=0, atol=2e-6)

    def test_a_stream_admitted_late_still_matches_its_own_offline_pass(self):
        """The prefilled window's leading columns are zero placeholders for history
        a young stream does not have; if the mask let them through, or if the
        position table assumed they were real, this is where it shows."""
        enc = self._encoder()
        chunk_size = 2
        cfg, att, states = _streaming_harness(enc, chunk_size)
        window = chunk_size * enc.subsampling_rate
        steps, late = 14, 5
        feats = torch.randn(2, window * steps, enc.config.num_mel_bins)
        with torch.no_grad():
            streamed = _stream_encoder(
                enc, cfg, att, states, feats, chunk_size, admit_at={0: 0, 1: late}
            )
            # Row 1 only ever saw its first ``steps - late`` windows.
            own = feats[1:2, : window * (steps - late)]
            ref_late, _ = enc(own, torch.tensor([own.size(1)], dtype=torch.int32))
            ref_early, _ = enc(feats[0:1], torch.tensor([feats.size(1)], dtype=torch.int32))
        for got, ref in ((streamed[0], ref_early), (streamed[1], ref_late)):
            n = got.size(1)
            torch.testing.assert_close(got, ref[:, :n], rtol=0, atol=2e-6)


class TestSubsamplingStreamGrid:
    """The cached left context is ``kernel - 1``, and the precondition is real."""

    def test_cache_width_is_kernel_minus_one_not_kernel_minus_stride(self):
        """Upstream uses ``kernel - stride`` plus a first-chunk top-up, which shifts
        the stride grid from chunk two onward (measured ~3 absolute against its own
        offline pass at kernel 3 / stride 2).  With ``S`` a multiple of ``stride`` —
        which every legal chunk is — the frames the next output still needs are
        exactly ``kernel - 1``, uniformly and with no first-chunk case.
        """
        from oasr.models.nemotron.subsampling import NemotronSubsampling

        cfg = NemotronEncoderConfig(num_mel_bins=32, subsampling_conv_channels=16)
        sub = NemotronSubsampling(cfg)
        pad = sub._pad  # noqa: SLF001
        assert pad.stream_left == cfg.subsampling_conv_kernel_size - 1
        assert pad.stream_left != cfg.subsampling_conv_kernel_size - pad.stride

    def test_declared_specs_match_the_stage_shapes(self):
        from oasr.models.nemotron.subsampling import NemotronSubsampling

        cfg = NemotronEncoderConfig(num_mel_bins=128, subsampling_conv_channels=256)
        sub = NemotronSubsampling(cfg)
        specs = sub.state_specs(cfg.num_mel_bins, cfg.subsampling_conv_channels)
        # 128 mels -> 65 -> 33 bins; channels 1 into the stem, then 256.
        assert [s.shape for s in specs] == [(2, 128, 1), (2, 65, 256), (2, 33, 256)]
        assert [s.slot_axis for s in specs] == [0, 0, 0]

    def test_a_misaligned_chunk_is_refused_with_the_multiple_named(self):
        from oasr.models.nemotron.encoder import NemotronEncoder

        enc = NemotronEncoder(NemotronEncoderConfig(default_num_lookahead_tokens=3))
        assert enc.streaming_geometry(4) == (32, 32)
        assert enc.streaming_geometry(8) == (64, 64)
        with pytest.raises(ValueError, match="multiple of 4"):
            enc.streaming_geometry(6)
        with pytest.raises(ValueError, match="multiple of 4"):
            enc.streaming_geometry(0)


class TestMaskedStages:
    """A stage pads and masks inside its depthwise convolution, not in a copy of its input.

    The reference spells both out: zero the previous stage's output past each row's
    length, pad it on both axes, and convolve that without padding.  Same bits.
    """

    @staticmethod
    def _explicit(sub, feats, lengths):
        from oasr.models.nemotron.subsampling import _mask_time

        pad, no_pad = sub._pad, ((0, 0), (0, 0))
        x = sub.conv_in(pad.apply(feats.unsqueeze(-1), pad.time))
        for stage in sub.layers:
            lengths = pad.out_length(lengths)
            x = stage(pad.apply(_mask_time(x, lengths), pad.time), no_pad)
        lengths = pad.out_length(lengths)
        x = _mask_time(x, lengths)
        return sub.linear(x.reshape(x.size(0), x.size(1), -1)), lengths

    @pytest.mark.parametrize(
        "device,dtype",
        [
            ("cpu", torch.float32),
            pytest.param("cuda", torch.float32, marks=pytest.mark.cuda),
            pytest.param("cuda", torch.float16, marks=pytest.mark.cuda),
            pytest.param("cuda", torch.bfloat16, marks=pytest.mark.cuda),
        ],
        ids=lambda v: str(v).replace("torch.", ""),
    )
    @pytest.mark.parametrize("lengths", [None, [71, 42, 26, 3]], ids=["full", "ragged"])
    def test_equal_an_explicitly_masked_and_padded_input(self, device, dtype, lengths):
        """The last three lengths are even at both stages, which is when the last valid
        output reads one frame past its row's end."""
        from oasr.models.nemotron.subsampling import NemotronSubsampling

        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        torch.manual_seed(0)
        cfg = NemotronEncoderConfig(num_mel_bins=32, subsampling_conv_channels=16)
        sub = NemotronSubsampling(cfg).eval().to(device, dtype)
        feats = torch.randn(4, 71, 32, device=device).to(dtype)
        if lengths is not None:
            lengths = torch.tensor(lengths, device=device, dtype=torch.int32)
        with torch.no_grad():
            got, got_len = sub(feats, lengths)
            want, want_len = self._explicit(sub, feats, lengths)
        assert torch.equal(got, want)
        assert (got_len is None and want_len is None) or torch.equal(got_len, want_len)


class TestFrontendGeometry:
    def test_n_fft_is_the_power_of_two_above_the_window(self):
        from oasr.features import FeatureConfig
        from oasr.features.nemotron import nemotron_stft_geometry

        cfg = FeatureConfig(feature_type="nemotron_logmel", num_mel_bins=128)
        n_fft, hop, win = nemotron_stft_geometry(cfg)
        assert (n_fft, hop, win) == (512, 160, 400)

    def test_frame_count_follows_the_attention_mask_convention(self):
        """``floor(len / hop)`` valid frames, in a tensor one frame wider: a
        centered STFT emits ``floor(len / hop) + 1`` and HuggingFace's mask drops
        the last.  Claiming it would feed the encoder a frame of zero padding as
        if it were audio."""
        from oasr.features import FeatureConfig
        from oasr.features.nemotron import batched_nemotron_logmel

        cfg = FeatureConfig(feature_type="nemotron_logmel", num_mel_bins=128)
        samples = 16000
        wav = torch.randn(2, samples)
        lengths = torch.tensor([samples, samples // 2])
        feats, feat_lengths = batched_nemotron_logmel(wav, lengths, cfg)
        assert feats.shape == (2, samples // 160 + 1, 128)
        assert feat_lengths.tolist() == [samples // 160, (samples // 2) // 160]
        # Frames past a row's count are zeroed, not left at the log floor.
        assert feats[1, feat_lengths[1] :].abs().max() == 0

    def test_registered_as_streamable_with_a_declared_grid(self):
        from oasr.features import FeatureConfig, build_extractor

        cfg = FeatureConfig(feature_type="nemotron_logmel")
        spec = build_extractor(cfg)
        assert spec.supports_streaming is True
        assert spec.window_seconds_attr is None  # cost tracks the real length
        framing = spec.framing_for(cfg)
        # ``span`` is n_fft, not win_length: a centered STFT reads the whole
        # transform width, so keying readiness off the 400-sample window would
        # emit a frame before its last samples had arrived.
        assert (framing.span, framing.hop) == (512, 160)
        # One sample of pre-emphasis history (NeMo pre-emphasises the *signal*),
        # plus n_fft // 2 for the centered grid's implicit left pad.
        assert (framing.history, framing.prefill) == (1, 257)

    def test_streaming_extraction_reproduces_the_offline_grid(self):
        """Bit-exact, which is the only acceptable answer for a frame grid.

        The offline pass is one ``center=True`` STFT over the utterance; a chunked
        caller reproduces it by starting the buffer with ``prefill`` zeros, framing
        past ``history`` context samples, and retaining ``buf[F * hop:]``.  Any
        drift here shifts every frame the encoder sees.
        """
        from oasr.features import FeatureConfig, build_extractor
        from oasr.features.nemotron import batched_nemotron_logmel

        cfg = FeatureConfig(feature_type="nemotron_logmel", num_mel_bins=128)
        framing = build_extractor(cfg).framing_for(cfg)
        spec = build_extractor(cfg)

        torch.manual_seed(0)
        total = 16000
        wav = torch.randn(1, total) * 0.1
        offline, off_len = batched_nemotron_logmel(wav, torch.tensor([total]), cfg)
        n_valid = int(off_len[0])

        for chunk_samples in (1280, 2560, 5120):
            buf = torch.zeros(framing.prefill)
            pos, emitted = 0, []
            while pos < total:
                buf = torch.cat([buf, wav[0, pos : pos + chunk_samples]])
                pos += chunk_samples
                n_frames = framing.frames_for(buf.numel())
                if n_frames <= 0:
                    continue
                feats, lens = spec.extract_streaming(
                    buf.unsqueeze(0), torch.tensor([buf.numel()]), cfg
                )
                assert int(lens[0]) == n_frames
                emitted.append(feats[0, :n_frames])
                buf = buf[n_frames * framing.hop :]
            got = torch.cat(emitted, 0)
            m = min(got.size(0), n_valid)
            # The last frame needs right context and arrives with the engine's
            # finalize silence pad, so streaming is one short mid-stream.
            assert m >= n_valid - 1
            # Offline and streaming STFTs reduce differently, so allow arithmetic
            # noise while keeping tolerance far below a one-frame alignment error.
            torch.testing.assert_close(got[:m], offline[0, :m], rtol=1e-4, atol=1e-4)

    def test_feature_spec_round_trips_and_maps(self):
        from oasr.features import FeatureSpec

        spec = FeatureSpec(
            kind="nemotron_logmel", feature_dim=128, preemphasis=0.97, audio_scale=1.0
        )
        assert FeatureSpec.from_dict(spec.to_dict()) == spec
        cfg = spec.to_feature_config()
        assert cfg.feature_type == "nemotron_logmel"
        assert cfg.num_mel_bins == 128
        assert cfg.preemphasis_coefficient == 0.97
        assert spec.mismatches(cfg) == []


# ---------------------------------------------------------------------------
# Frontend parity against HuggingFace
# ---------------------------------------------------------------------------


@pytest.mark.requires_assets("NEMOTRON_CKPT", "WAV_DIR")
class TestFrontendParity:
    """The one comparison a downstream parity test structurally cannot make.

    Every tensor comparison further down feeds *identical* features to both
    implementations, so a frontend-convention bug cancels on both sides and the
    suite stays green.  ``audio_scale`` shipped through exactly that gap.
    """

    @staticmethod
    def _inputs(n=3):
        import soundfile as sf

        paths = assets.require_wavs(n)
        return [sf.read(p, dtype="float32")[0] for p in paths]

    def test_matches_the_hf_feature_extractor(self):
        transformers = pytest.importorskip("transformers")
        from oasr.features.nemotron import batched_nemotron_logmel
        from oasr.models.nemotron.convert import HFNemotronConverter

        ckpt = assets.require("NEMOTRON_CKPT")
        audios = self._inputs()
        fe = transformers.AutoProcessor.from_pretrained(ckpt).feature_extractor
        ref = fe(audios, sampling_rate=16000, return_tensors="pt")

        cfg = HFNemotronConverter().build_feature_spec(ckpt).to_feature_config()
        width = max(len(a) for a in audios)
        wav = torch.zeros(len(audios), width)
        for i, a in enumerate(audios):
            wav[i, : len(a)] = torch.from_numpy(a)
        got, got_lengths = batched_nemotron_logmel(wav, torch.tensor([len(a) for a in audios]), cfg)

        assert got.shape == ref["input_features"].shape
        assert got_lengths.tolist() == ref["attention_mask"].sum(-1).tolist()
        # 2.3e-4 on values spanning [-16.6, 3.2] is the fp32 accumulation-order
        # difference between torchaudio's mel filterbank and librosa's — the whole
        # residual, verified below.  Two orders of magnitude below fp16 resolution
        # at this scale.
        torch.testing.assert_close(got, ref["input_features"], atol=5e-4, rtol=0)

    def test_only_the_mel_table_differs(self):
        """Substituting librosa's filterbank makes the pipeline **bit-exact**.

        Pinned because it says where the residual above comes from: if this ever
        stops being exact, the difference has moved into the STFT, the
        pre-emphasis or the log guard — a real divergence — rather than staying a
        table-precision artifact.
        """
        transformers = pytest.importorskip("transformers")
        librosa = pytest.importorskip("librosa")
        import oasr.features.nemotron as frontend
        from oasr.models.nemotron.convert import HFNemotronConverter

        ckpt = assets.require("NEMOTRON_CKPT")
        audio = self._inputs(1)[0]
        fe = transformers.AutoProcessor.from_pretrained(ckpt).feature_extractor
        ref = fe([audio], sampling_rate=16000, return_tensors="pt")["input_features"]

        table = torch.from_numpy(
            librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0.0, fmax=8000, norm="slaney")
        ).float()
        original = frontend._mel_filters
        frontend._mel_filters = lambda *a, **k: table
        try:
            cfg = HFNemotronConverter().build_feature_spec(ckpt).to_feature_config()
            got, _ = frontend.batched_nemotron_logmel(
                torch.from_numpy(audio)[None, :], torch.tensor([len(audio)]), cfg
            )
        finally:
            frontend._mel_filters = original
        assert (got - ref).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# Real-checkpoint parity
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_assets("NEMOTRON_CKPT", "WAV_DIR")
class TestRealCheckpointParity:
    """fp32 on CPU against ``transformers``, which is where an exact claim is
    meaningful; the fp16 GPU path is covered by the WER gate."""

    N_UTTERANCES = 4

    @pytest.fixture(scope="class")
    def hf(self):
        transformers = pytest.importorskip("transformers")
        ckpt = assets.require("NEMOTRON_CKPT")
        from transformers.models.nemotron3_5_asr import Nemotron3_5AsrForRNNT

        processor = transformers.AutoProcessor.from_pretrained(ckpt)
        model = Nemotron3_5AsrForRNNT.from_pretrained(ckpt, dtype=torch.float32).eval()
        return processor, model

    @pytest.fixture(scope="class")
    def ours(self):
        from oasr.models.loaders import load_pretrained

        loaded = load_pretrained(assets.require("NEMOTRON_CKPT"), device="cpu", dtype=torch.float32)
        # ``en-US`` — prompt slot 0 — so the comparison is against a pinned
        # language rather than the checkpoint's language-ID default.
        loaded.model.prompt_id = 0
        return loaded

    @pytest.fixture(scope="class")
    def strategy(self, ours):
        from types import SimpleNamespace

        from oasr.engine.decode.detokenize import Detokenizer
        from oasr.engine.decode.transducer import TransducerDecodeStrategy
        from oasr.tokenizers import build_tokenizer

        config = SimpleNamespace(
            decode_options={},
            transducer_max_sym_per_frame=int(ours.config.max_symbols_per_step),
            partial_decode_interval=1,
        )
        detok = Detokenizer(tokenizer=build_tokenizer(ours.tokenizer_spec))
        return TransducerDecodeStrategy(config, detok, ours.model)

    @staticmethod
    def _audios(n):
        import soundfile as sf

        return [sf.read(p, dtype="float32")[0] for p in assets.require_wavs(n)]

    def test_load_report_drops_nothing_unexpected(self, ours):
        report = ours.load_report
        assert report is not None
        assert report.dropped == []
        assert report.missing == []

    def test_encoder_and_prompt_fusion_match_hf(self, hf, ours):
        processor, reference = hf
        audio = self._audios(1)[0]
        inputs = processor(audio, sampling_rate=16000, language="en-US")
        lengths = torch.tensor([int(inputs["attention_mask"].sum())])

        with torch.no_grad():
            expected = reference.get_audio_features(
                input_features=inputs["input_features"],
                attention_mask=inputs["attention_mask"],
                prompt_ids=inputs["prompt_ids"],
                num_lookahead_tokens=inputs["num_lookahead_tokens"],
            )
            hidden, _ = ours.model.encoder(inputs["input_features"], lengths)
            fused, _ = ours.model.encode_offline(inputs["input_features"], lengths)
            projected = ours.model.joiner.encoder_proj(fused)

        # Raw encoder first, then the prompt projector + joint projection: when
        # this breaks, which of the two comparisons fails localises it.
        torch.testing.assert_close(hidden, expected.last_hidden_state, atol=1e-5, rtol=0)
        torch.testing.assert_close(projected, expected.pooler_output, atol=5e-5, rtol=0)

    @pytest.mark.parametrize(
        "language, locale", [("vi", "vi-VN"), ("zh", "zh-CN"), ("de", "de-DE"), ("auto", "auto")]
    )
    def test_a_requested_language_conditions_the_encoder_as_hf_does(
        self, hf, ours, language, locale
    ):
        """The bare code the engine is handed resolves to the slot HF's processor
        gives the locale, and the folded projector reproduces HF's fused output."""
        from oasr.engine.request import DecodingOptions

        processor, reference = hf
        audio = self._audios(1)[0]
        inputs = processor(audio, sampling_rate=16000, language=locale)
        lengths = torch.tensor([int(inputs["attention_mask"].sum())])
        conditioning = ours.model.encoder_conditioning(
            [DecodingOptions(language=language)], torch.device("cpu")
        )
        assert conditioning is not None
        assert conditioning["prompt_ids"].tolist() == inputs["prompt_ids"].tolist()
        with torch.no_grad():
            expected = reference.get_audio_features(
                input_features=inputs["input_features"],
                attention_mask=inputs["attention_mask"],
                prompt_ids=inputs["prompt_ids"],
                num_lookahead_tokens=inputs["num_lookahead_tokens"],
            )
            fused, _ = ours.model.encode_offline(inputs["input_features"], lengths, **conditioning)
            projected = ours.model.joiner.encoder_proj(fused)
        torch.testing.assert_close(projected, expected.pooler_output, atol=5e-5, rtol=0)

    def test_a_blocked_encoder_pass_matches_hf(self, hf, ours):
        """Past 240 encoder frames (19 s) the offline attention runs in blocks of
        queries; HF masks the whole table, so it is the oracle for the blocking."""
        import numpy as np

        from oasr.models.nemotron.encoder import offline_attention_blocks

        processor, reference = hf
        audio = np.concatenate(self._audios(8))
        inputs = processor(audio, sampling_rate=16000, language="en-US")
        lengths = torch.tensor([int(inputs["attention_mask"].sum())])
        with torch.no_grad():
            expected = reference.get_audio_features(
                input_features=inputs["input_features"],
                attention_mask=inputs["attention_mask"],
                prompt_ids=inputs["prompt_ids"],
                num_lookahead_tokens=inputs["num_lookahead_tokens"],
            )
            hidden, _ = ours.model.encoder(inputs["input_features"], lengths)
        encoder = ours.model.encoder
        assert offline_attention_blocks(hidden.size(1), *encoder.attention_context()).num > 1
        torch.testing.assert_close(hidden, expected.last_hidden_state, atol=1e-5, rtol=0)

    def test_greedy_is_token_exact_vs_hf(self, hf, ours, strategy):
        processor, reference = hf
        blank = ours.model.blank_id
        for audio in self._audios(self.N_UTTERANCES):
            inputs = processor(audio, sampling_rate=16000, language="en-US")
            with torch.no_grad():
                generated = reference.generate(**inputs)
                lengths = torch.tensor([int(inputs["attention_mask"].sum())])
                hidden, out_lengths = ours.model.encode_offline(inputs["input_features"], lengths)
                got = strategy.decode_offline(hidden, out_lengths)[0]
            expected_ids = [t for t in generated.sequences[0].tolist() if t != blank]
            assert got.tokens[0] == expected_ids
            assert (
                got.text.strip()
                == processor.batch_decode(generated.sequences, skip_special_tokens=True)[0].strip()
            )

    def test_batched_decode_matches_one_at_a_time(self, ours, strategy):
        """Mixed lengths in one batch, which is what exercises the key-padding
        mask and the fully-masked-row handling.

        Exact here, but exactness is empirical rather than structural: both this
        encoder and HuggingFace's are padding-invariant only to ~2e-5 (batched
        reductions run in a different order), and a genuine near-tie at an
        utterance boundary can flip a trailing token.  The WER gate is the
        backstop — it is bit-stable across batch 1/8/16/32.
        """
        from oasr.features.nemotron import batched_nemotron_logmel

        cfg = ours.feature_spec.to_feature_config()
        audios = self._audios(6)
        width = max(len(a) for a in audios)
        wav = torch.zeros(len(audios), width)
        for i, a in enumerate(audios):
            wav[i, : len(a)] = torch.from_numpy(a)
        lengths = torch.tensor([len(a) for a in audios])

        with torch.no_grad():
            feats, feat_lengths = batched_nemotron_logmel(wav, lengths, cfg)
            hidden, out_lengths = ours.model.encode_offline(feats, feat_lengths.long())
            batched = strategy.decode_offline(hidden, out_lengths)
            solo = []
            for a in audios:
                one, one_len = batched_nemotron_logmel(
                    torch.from_numpy(a)[None, :], torch.tensor([len(a)]), cfg
                )
                h, hl = ours.model.encode_offline(one, one_len.long())
                solo.append(strategy.decode_offline(h, hl)[0])
        assert [o.tokens[0] for o in batched] == [o.tokens[0] for o in solo]


def _assert_rows_follow_their_own_language(engine, audios, *, streaming):
    from oasr.engine.request import DecodingOptions

    def options(language):
        return None if language is None else DecodingOptions(language=language)

    languages = [None, "de", "zh", None][: len(audios)]
    uniform = {
        lang: engine.transcribe(audios, streaming=streaming, decoding=options(lang))
        for lang in set(languages)
    }
    assert uniform["zh"] != uniform[None], "the language does not reach the encoder"
    ids = [
        engine.add_request(a, streaming=streaming, decoding=options(lang))
        for a, lang in zip(audios, languages)
    ]
    by_id = {o.request_id: o.text for o in engine.run()}
    mixed = [by_id[i] for i in ids]
    assert mixed == [uniform[lang][i] for i, lang in enumerate(languages)]


@pytest.mark.requires_assets("NEMOTRON_CKPT")
class TestReleasedPromptTable:
    """The released ``processor_config.json`` table, resolved for bare codes."""

    @pytest.fixture(scope="class")
    def model(self):
        from pathlib import Path

        from oasr.models.nemotron.convert import HFNemotronConverter

        cfg = HFNemotronConverter().build_config(Path(assets.require("NEMOTRON_CKPT")))
        # The real table on a tiny model: only the table is under test.
        return NemotronModel.from_config(
            _tiny_config(
                num_prompts=cfg.num_prompts,
                default_prompt_id=cfg.default_prompt_id,
                prompt_dictionary=cfg.prompt_dictionary,
            )
        )

    def test_the_converter_reads_the_processor_table(self, model):
        table = model.prompt_dictionary
        assert len(table) == 121
        assert (table["vi-VN"], table["en-US"], table["auto"]) == (33, 0, 101)
        assert model.prompt_id == 101
        assert model.encoder_options == ("language",)

    @pytest.mark.parametrize(
        "language, slot",
        [("en", 0), ("vi", 33), ("zh", 4), ("ja", 10), ("pt", 13), ("es", 3), ("fr", 8)],
    )
    def test_bare_codes(self, model, language, slot):
        assert model.resolve_prompt_id(language) == slot

    def test_every_language_the_table_lists_resolves_to_one_of_its_locales(self, model):
        table = model.prompt_dictionary
        primaries = {k.split("-", 1)[0] for k in table if k.split("-", 1)[0].islower()}
        for code in sorted(primaries):
            slot = model.resolve_prompt_id(code)
            assert slot in {v for k, v in table.items() if k.split("-", 1)[0] == code}, code
            if code in table:
                assert slot == table[code], code


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.requires_assets("NEMOTRON_CKPT", "WAV_DIR")
class TestEngineEndToEnd:
    @staticmethod
    def _audios(n):
        import soundfile as sf

        return [sf.read(p, dtype="float32")[0] for p in assets.require_wavs(n)]

    @pytest.fixture(scope="class")
    def engine(self, device):
        from oasr.engine import ASREngine, EngineConfig

        eng = ASREngine(
            EngineConfig(
                ckpt_dir=assets.require("NEMOTRON_CKPT"),
                service_mode="offline",
                dtype=torch.float16,
                max_batch_size=8,
            )
        )
        yield eng
        del eng
        torch.cuda.empty_cache()

    def test_transcribes_and_adopts_the_checkpoint_frontend(self, engine):
        """``audio_scale`` in particular: NeMo trains on the ``[-1, 1]`` waveform,
        and the engine's own default is WeNet's ``1 << 15``.  A wrong scale here
        offsets every mel bin by a constant, which costs the leading token and
        nothing else — invisible to every tensor comparison."""
        assert engine.sample_rate == 16000
        config = engine._config  # noqa: SLF001 — asserting the adopted spec
        assert config.audio_scale == 1.0
        assert config.feature_config.feature_type == "nemotron_logmel"
        assert config.feature_config.num_mel_bins == 128

        outputs = engine.transcribe_offline(self._audios(4))
        texts = [o if isinstance(o, str) else o.text for o in outputs]
        assert all(t.strip() for t in texts), texts

    def test_batch_size_does_not_change_the_transcript(self, engine):
        audios = self._audios(4)
        wide = [o if isinstance(o, str) else o.text for o in engine.transcribe_offline(audios)]
        narrow = [
            (lambda o: o if isinstance(o, str) else o.text)(engine.transcribe_offline([a])[0])
            for a in audios
        ]
        assert wide == narrow

    def test_streaming_request_is_refused_by_an_offline_engine(self, engine):
        with pytest.raises(ValueError, match="service_mode"):
            engine.add_streaming_request("nemotron-stream-1")

    def test_each_request_is_decoded_in_its_own_language(self, engine):
        """One batch, three languages.  The oracle is each language run alone over
        the same clips; English audio is used because a wrong prompt visibly changes
        it (``zh`` empties it, ``de`` moves punctuation), so a row decoded under
        its neighbour's prompt, or under the default, cannot pass."""
        _assert_rows_follow_their_own_language(engine, self._audios(4), streaming=False)

    def test_an_unknown_language_is_refused_at_admission(self, engine):
        from oasr.engine.request import DecodingOptions

        with pytest.raises(ValueError, match="not one this checkpoint knows"):
            engine.add_request(
                self._audios(1)[0], streaming=False, decoding=DecodingOptions(language="xx")
            )


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.requires_assets("NEMOTRON_CKPT", "WAV_DIR")
class TestStreamingEngine:
    """The streaming service mode on the real checkpoint."""

    @staticmethod
    def _audios(n):
        import soundfile as sf

        return [sf.read(p, dtype="float32")[0] for p in assets.require_wavs(n)]

    @staticmethod
    def _texts(outputs):
        return [o if isinstance(o, str) else o.text for o in outputs]

    @pytest.fixture(scope="class")
    def streaming_engine(self, device):
        from oasr.engine import ASREngine, EngineConfig

        eng = ASREngine(
            EngineConfig(
                ckpt_dir=assets.require("NEMOTRON_CKPT"),
                service_mode="streaming",
                dtype=torch.float16,
                max_batch_size=4,
            )
        )
        yield eng
        del eng
        torch.cuda.empty_cache()

    def test_the_engine_derives_the_trained_window_not_the_config_default(self, streaming_engine):
        """``num_left_chunks`` is not a knob for this encoder — the mask is trained.

        The engine derives the retained cache from
        ``CacheSpec.fixed_attention_window`` and pre-fills it, which is what makes
        ``cache_seqlens`` uniform across the cohort and therefore the *shared*
        relative-position table correct.
        """
        backend = streaming_engine._model_runner.streaming_backend  # noqa: SLF001
        cache_config = backend._cache_config  # noqa: SLF001
        assert cache_config.prefill_kv_window is True
        # 56 trained left-context frames, retained in chunk-sized pages.
        window = streaming_engine._model.encoder.fixed_attention_window  # noqa: SLF001
        assert cache_config.prefilled_cache_frames >= window
        assert cache_config.block_size_frames == cache_config.chunk_size
        # And the pool was *sized* in that geometry, not just built in it: the
        # derived pool is the window every stream retains, not
        # ``max_blocks_per_seq`` pages each (16384 for 160 at 32 streams).
        assert cache_config.max_num_blocks == (
            cache_config.max_batch_size * cache_config.blocks_per_stream
        )
        # Every declared state got a buffer: the conv left-context plus one tail
        # per subsampling stage.
        names = backend.state_cache.names
        assert names[0] == "conv"
        assert [n for n in names if n.startswith("subsample.")] == [
            "subsample.0",
            "subsample.1",
            "subsample.2",
        ]

    def test_window_equals_stride_for_a_cached_causal_frontend(self, streaming_engine):
        """No lookahead: a chunk consumes exactly ``chunk_size * 8`` input frames.

        The generic formula would ask for ``(chunk_size - 1) * 8 + right_context + 1``,
        which describes a *centred* subsampling front-end and is one stride grid
        away from this one.
        """
        cfg = streaming_engine._config  # noqa: SLF001
        assert cfg.decoding_window == cfg.stride == cfg.chunk_size * 8

    def test_streaming_transcript_matches_offline_word_for_word(self, streaming_engine):
        """The gate for the whole streaming path.

        Sentence-final punctuation is allowed to differ: offline uniquely produces
        the encoder frame that the utterance-end right pad creates, and a stream's
        equivalent frames see the finalize silence pad instead.  Words must not.
        """
        from oasr.engine import ASREngine, EngineConfig

        audios = self._audios(4)
        streamed = self._texts(streaming_engine.transcribe(audios))

        offline_engine = ASREngine(
            EngineConfig(
                ckpt_dir=assets.require("NEMOTRON_CKPT"),
                service_mode="offline",
                dtype=torch.float16,
                max_batch_size=4,
            )
        )
        try:
            offline = self._texts(offline_engine.transcribe_offline(audios))
        finally:
            del offline_engine
            torch.cuda.empty_cache()

        def words(text):
            return "".join(c for c in text.lower() if c.isalnum() or c.isspace()).split()

        for a, b in zip(offline, streamed):
            assert words(a) == words(b), f"offline={a!r} streaming={b!r}"

    def test_each_stream_is_decoded_in_its_own_language(self, streaming_engine):
        """The per-stream prompt slot through the engine, captured graphs included."""
        _assert_rows_follow_their_own_language(streaming_engine, self._audios(4), streaming=True)

    def test_batch_size_does_not_change_the_streaming_transcript(self, streaming_engine):
        audios = self._audios(4)
        wide = self._texts(streaming_engine.transcribe(audios))
        solo = [self._texts(streaming_engine.transcribe([a]))[0] for a in audios]
        assert wide == solo

    @pytest.mark.parametrize("chunk_size", [4, 8, 32])
    def test_a_wider_or_narrower_chunk_still_matches(self, chunk_size, device):
        """Any multiple of the trained attention chunk must decode the same words.

        A step wider than one trained chunk needs the ``chunked_limited`` structure
        *within* the step, which rides in the same additive bias as the rel-pos
        term; a narrower one exercises the case where the convolution cache is
        wider than a chunk's own output.
        """
        from oasr.engine import ASREngine, EngineConfig

        audios = self._audios(2)
        texts = {}
        for cs in (16, chunk_size):
            eng = ASREngine(
                EngineConfig(
                    ckpt_dir=assets.require("NEMOTRON_CKPT"),
                    service_mode="streaming",
                    dtype=torch.float16,
                    max_batch_size=2,
                    chunk_size=cs,
                )
            )
            try:
                texts[cs] = self._texts(eng.transcribe(audios))
            finally:
                del eng
                torch.cuda.empty_cache()
        assert texts[chunk_size] == texts[16]

    def test_a_misaligned_chunk_size_is_refused_at_construction(self):
        """``chunk_size`` must be a whole number of trained attention chunks.

        The ``chunked_limited`` mask groups **absolute** frame positions, so a
        partial trained chunk would need keys from the future — which fails
        silently, producing a plausible transcript from arithmetic that no longer
        matches the offline pass.  Hence a construction-time refusal naming the
        multiple.
        """
        from oasr.engine import ASREngine, EngineConfig

        with pytest.raises(ValueError, match="multiple of"):
            ASREngine(
                EngineConfig(
                    ckpt_dir=assets.require("NEMOTRON_CKPT"),
                    service_mode="streaming",
                    dtype=torch.float16,
                    max_batch_size=1,
                    chunk_size=6,  # not a multiple of num_lookahead_tokens + 1 == 4
                )
            )


@pytest.mark.slow
@pytest.mark.requires_assets("NEMOTRON_CKPT")
def test_native_round_trip_preserves_the_weights(tmp_path):
    """``oasr-convert`` → reload must be a no-op, which is not free here: the
    subsampling projection's columns are permuted and three convolution layouts
    are rewritten on load, so every one of those hooks has to be idempotent."""
    from oasr.checkpoints.convert import convert_to_native
    from oasr.models.loaders import load_pretrained

    source = assets.require("NEMOTRON_CKPT")
    destination = tmp_path / "native"
    convert_to_native(source, str(destination), checkpoint_name="model.safetensors")

    original = load_pretrained(source, device="cpu", dtype=torch.float32)
    restored = load_pretrained(str(destination), device="cpu", dtype=torch.float32)
    left = original.model.state_dict()
    right = restored.model.state_dict()
    assert set(left) == set(right)
    for key in left:
        torch.testing.assert_close(left[key], right[key], msg=f"{key} changed")
    # The language table travels with the native config, or a converted
    # checkpoint could no longer honour a request's language.
    assert len(original.model.prompt_dictionary) > 100
    assert restored.model.prompt_dictionary == original.model.prompt_dictionary
    assert restored.model.encoder_options == ("language",)


def test_registered_in_the_model_registry():
    from oasr.models.registry import get_model_entry, list_models

    assert "nemotron" in list_models()
    entry = get_model_entry("nemotron")
    assert entry.model_cls is NemotronModel
    assert entry.config_cls is NemotronModelConfig
    assert entry.converter.architecture == "nemotron"


@pytest.mark.requires_assets("NEMOTRON_CKPT")
def test_converter_detects_the_checkpoint_unambiguously():
    """Detection must resolve without an ``architecture=`` hint: the directory also
    holds a ``model.safetensors`` and a ``tokenizer.json``, which weaker
    filename-based detectors match."""
    from pathlib import Path

    from oasr.models.registry import resolve_architecture

    assert resolve_architecture(Path(assets.require("NEMOTRON_CKPT"))) == "nemotron"


def test_lookahead_is_a_documented_knob():
    """The trained set, and the fact that the encoder exposes it: right context
    trades accuracy against streaming latency and the checkpoint supports four
    values, so pinning it silently at the default would hide a real lever."""
    model = NemotronModel.from_config(_tiny_config())
    assert model.encoder.num_lookahead_tokens == 3
    left, right = model.encoder.attention_context()
    assert (left, right) == (model.encoder.config.sliding_window - 1, 3)
    model.encoder.num_lookahead_tokens = 13
    assert model.encoder.attention_context()[1] == 13
    assert 13 in NemotronEncoderConfig().supported_num_lookahead_tokens


def test_input_scale_is_off_on_the_release():
    """``scale_input`` multiplies the subsampling output by ``sqrt(hidden_size)``
    — a factor of 32 at 1024.  The upstream *config class* defaults it to True and
    the released checkpoint sets it False, so a default copied from the class
    would be catastrophically wrong rather than subtly so."""
    assert NemotronEncoderConfig().scale_input is False
    model = NemotronModel.from_config(_tiny_config())
    assert model.encoder.input_scale == 1.0
    scaled = NemotronModel.from_config(
        _tiny_config(encoder=NemotronEncoderConfig(hidden_size=32, scale_input=True))
    )
    assert scaled.encoder.input_scale == pytest.approx(math.sqrt(32))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestOfflineForwardStaysCapturable:
    """The offline encoder must contain no host read of a device value.

    This encoder used to ask ``bool(silent.any())`` to skip two ``masked_fill``
    calls per layer when no query row was fully masked.  That is a host read, and
    a host read inside a CUDA-graph capture invalidates the capture stream — so
    Nemotron was the one shipped architecture whose offline forward never
    captured.  The cost was not just the lost graph: an aborted capture leaves
    the caching allocator serving out of the capture's private pool, which
    stranded GiB per engine and, six engines into the accuracy suite, left the 7B
    speech-LLM unable to size its decoder KV pool (see
    ``oasr/engine/capture_recovery.py``).

    ``silent`` is now passed unconditionally.  An all-false ``masked_fill`` is a
    numerical no-op, so this is bit-exact; what it costs is ~2% of the eager
    encoder, and what it buys back is capture.

    fp32 attends by query blocks.  fp16 hands the kernel its window wherever there
    is one, and has no ``silent`` to read: the same three properties, by another path.
    """

    _PATHS = pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16], ids=["fp32_blocks", "fp16_window"]
    )

    @staticmethod
    def _encoder(**overrides):
        from oasr.models.nemotron.encoder import NemotronEncoder

        kwargs = {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "conv_kernel_size": 9,
            "num_mel_bins": 32,
            "subsampling_conv_channels": 16,
            "sliding_window": 13,
            "default_num_lookahead_tokens": 1,
            "max_position_embeddings": 500,
        }
        kwargs.update(overrides)
        torch.manual_seed(0)
        enc = NemotronEncoder(NemotronEncoderConfig(**kwargs)).eval().cuda()
        for p in enc.parameters():
            torch.nn.init.normal_(p, std=0.05)
        return enc

    @staticmethod
    def _silent_rows(enc, feats, lengths) -> int:
        """How many query rows this batch leaves with nothing to attend to."""
        with torch.no_grad():
            hidden, out_lengths = enc.subsampling(feats, lengths.to(torch.long))
        t = hidden.size(1)
        keep = torch.arange(t, device=hidden.device).unsqueeze(0) < out_lengths.unsqueeze(1)
        window = chunked_limited_mask(t, t, *enc.attention_context(), hidden.device)
        mask = window & keep.view(-1, 1, 1, t)
        return int(mask.logical_not().all(dim=-1).sum())

    #: ``(name, lengths)`` — one batch with no silent row (the branch that used
    #: to skip the fill), one with several (the branch that never could), and one
    #: long enough that the attention runs in blocks.
    _BATCHES = {
        "uniform": [320, 320],
        "ragged": [320, 200, 96, 24],
        "blocked": [2400, 1200, 160],
    }

    @_PATHS
    @pytest.mark.parametrize("case", list(_BATCHES))
    def test_no_host_synchronisation(self, case, dtype):
        """The property that makes capture possible, pinned directly.

        ``set_sync_debug_mode("error")`` raises on the first synchronising CUDA
        call, so reintroducing ``bool(...)``/``.item()`` anywhere under this
        forward fails here rather than as a stranded-memory mystery elsewhere.
        """
        enc = self._encoder().to(dtype)
        lens = self._BATCHES[case]
        feats = torch.randn(len(lens), max(lens), 32, device="cuda", dtype=dtype)
        lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)
        with torch.no_grad():
            enc(feats, lengths)  # warm up: one-time setup may sync legitimately
        torch.cuda.synchronize()

        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.no_grad():
                enc(feats, lengths)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_the_ragged_batch_really_has_silent_rows(self):
        """Otherwise the case above only ever exercises the easy path."""
        from oasr.models.nemotron.encoder import offline_attention_blocks

        enc = self._encoder()
        for case in ("ragged", "blocked"):
            lens = self._BATCHES[case]
            feats = torch.randn(len(lens), max(lens), 32, device="cuda")
            lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)
            assert self._silent_rows(enc, feats, lengths) > 0, case
        with torch.no_grad():
            t = enc(feats, lengths)[0].size(1)
        assert offline_attention_blocks(t, *enc.attention_context()).num > 1
        uniform = self._BATCHES["uniform"]
        assert (
            self._silent_rows(
                enc,
                torch.randn(len(uniform), max(uniform), 32, device="cuda"),
                torch.tensor(uniform, device="cuda", dtype=torch.int32),
            )
            == 0
        ), "the uniform case must exercise the all-false mask, not the same path"

    @_PATHS
    @pytest.mark.parametrize("case", list(_BATCHES))
    def test_a_short_neighbour_cannot_disturb_a_full_row(self, case, dtype):
        """What the zeroing is *for*: a padded row must not reach a real one.

        Unconditional masking must not change this, in either direction — so it
        is checked on the batch that has silent rows and on the one that does not.
        """
        enc = self._encoder().to(dtype)
        lens = self._BATCHES[case]
        feats = torch.randn(len(lens), max(lens), 32, device="cuda", dtype=dtype)
        lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)
        with torch.no_grad():
            batched, out_lengths = enc(feats, lengths)
            alone, alone_len = enc(feats[:1], lengths[:1])
        n = int(out_lengths[0].sum()) if out_lengths.dim() > 1 else int(alone_len.sum())
        assert torch.isfinite(batched).all()
        # fp32, and batch size changes the GEMMs' M, which picks M-dependent
        # kernels: measured 1-2e-6 on sm120 and 3.1e-6 on H100 (sm90).  A padded
        # row that leaked into this one moves it by orders of magnitude more.
        atol = 1e-5 if dtype is torch.float32 else 1e-2
        torch.testing.assert_close(batched[:1, :n], alone[:, :n], rtol=0, atol=atol)

    @_PATHS
    @pytest.mark.parametrize("case", list(_BATCHES))
    def test_the_offline_forward_captures_and_replays_bit_exactly(self, case, dtype):
        """End to end: it captures now, and capture did not change the numbers."""
        from oasr.engine.offline_graph import ENCODE, GraphedOfflineForward

        enc = self._encoder().to(dtype)
        lens = self._BATCHES[case]
        b = len(lens)
        feats = torch.randn(b, max(lens), 32, device="cuda", dtype=dtype)
        lengths = torch.tensor(lens, device="cuda", dtype=torch.int32)

        def forward(x, n):
            return enc(x, n)[0], n

        cache = GraphedOfflineForward(
            device=torch.device("cuda"), batch_buckets=[b], frame_granularity=64
        )
        with torch.no_grad():
            padded, plens = cache.pad_time(feats, lengths)
            want, _ = forward(padded, plens)
            got = cache.run(ENCODE, forward, feats, lengths)

        assert got is not None, "the offline forward is not capturable again"
        assert cache.captures == 1 and cache.fallback_failed == 0
        assert torch.equal(got[0], want)
