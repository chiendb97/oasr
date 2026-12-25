# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Transducer (RNNT) components, greedy decode, converter + engine-wiring tests.

The batched greedy in ``TransducerDecodeStrategy`` (offline *and* streaming) is
validated against an obviously-correct per-utterance reference loop on the same
tiny model; the icefall pruned-transducer converter is validated on a synthetic
icefall-format checkpoint (CPU, no real checkpoint needed).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from oasr.engine.decode import Detokenizer
from oasr.engine.decode.transducer import TransducerDecodeStrategy
from oasr.models.transducer import StatelessDecoder, TransducerJoiner, TransducerModel

VOCAB, ENC_DIM, DEC_DIM, JOINER_DIM = 20, 16, 12, 14


def _build_model(context_size=2, blank=0):
    decoder = StatelessDecoder(VOCAB, DEC_DIM, blank_id=blank, context_size=context_size)
    joiner = TransducerJoiner(ENC_DIM, DEC_DIM, JOINER_DIM, VOCAB)
    return TransducerModel(nn.Identity(), decoder, joiner, blank_id=blank).eval()


def _ref_greedy(enc_b, length, model, max_sym):
    decoder, joiner = model.decoder, model.joiner
    blank = model.blank_id
    device = enc_b.device
    # icefall's start window (beam_search.py::greedy_search), written out here
    # rather than taken from the decoder under test.
    start = [-1] * (decoder.context_size - 1) + [blank]
    context = torch.tensor([start], dtype=torch.long, device=device)
    enc_proj = joiner.encoder_proj(enc_b)  # (T, J)
    dec_proj = joiner.decoder_proj(decoder(context))  # (1, J)
    hyp, t, sym = [], 0, 0
    while t < length:
        logits = joiner(enc_proj[t : t + 1], dec_proj, project_input=False)
        tok = int(logits.argmax(-1))
        if tok == blank or sym >= max_sym:
            t += 1
            sym = 0
        else:
            hyp.append(tok)
            context = torch.roll(context, -1, dims=1)
            context[0, -1] = tok
            dec_proj = joiner.decoder_proj(decoder(context))
            sym += 1
    return hyp


def test_component_shapes():
    dec = StatelessDecoder(VOCAB, DEC_DIM, blank_id=0, context_size=2)
    st = dec.init_state(4, torch.device("cpu"))
    assert st.shape == (4, 2) and st.dtype == torch.long
    assert st.tolist() == [[-1, 0]] * 4  # icefall's start window
    out = dec(st)
    assert out.shape == (4, DEC_DIM)
    join = TransducerJoiner(ENC_DIM, DEC_DIM, JOINER_DIM, VOCAB)
    logits = join(torch.randn(4, ENC_DIM), out)
    assert logits.shape == (4, VOCAB)


def test_transducer_decode_type_and_consumes():
    model = _build_model()
    assert model.decode_type == "transducer"
    strat = TransducerDecodeStrategy(SimpleNamespace(), Detokenizer(None, None), model)
    assert strat.consumes == "hidden"


def test_greedy_batched_matches_reference():
    torch.manual_seed(0)
    model = _build_model(context_size=2)
    cfg = SimpleNamespace(transducer_max_sym_per_frame=5)
    strat = TransducerDecodeStrategy(cfg, Detokenizer(None, None), model)

    B, T = 4, 20
    hidden = torch.randn(B, T, ENC_DIM)
    lengths = torch.tensor([20, 15, 8, 1], dtype=torch.int32)
    with torch.no_grad():
        outs = strat.decode_offline(hidden, lengths)

    assert len(outs) == B
    for b in range(B):
        ref = _ref_greedy(hidden[b], int(lengths[b]), model, max_sym=5)
        assert outs[b].tokens[0] == ref, (b, outs[b].tokens[0], ref)
        assert outs[b].finished


def test_greedy_context_size_1():
    torch.manual_seed(1)
    model = _build_model(context_size=1)
    cfg = SimpleNamespace(transducer_max_sym_per_frame=3)
    strat = TransducerDecodeStrategy(cfg, Detokenizer(None, None), model)
    hidden = torch.randn(2, 12, ENC_DIM)
    lengths = torch.tensor([12, 7])
    with torch.no_grad():
        outs = strat.decode_offline(hidden, lengths)
    for b in range(2):
        assert outs[b].tokens[0] == _ref_greedy(hidden[b], int(lengths[b]), model, 3)


def test_offline_executor_takes_hidden_branch_for_transducer():
    """End-to-end offline wiring: OutputProcessor(transducer) + OfflineExecutor
    must call encode_offline (not forward_offline) and emit greedy tokens."""
    from oasr.engine.executor.offline import OfflineExecutor
    from oasr.engine.output_processor import OutputProcessor
    from oasr.engine.request import Request

    torch.manual_seed(2)
    model = _build_model(context_size=2)
    cfg = SimpleNamespace(sentencepiece_model=None, unit_table=None, transducer_max_sym_per_frame=5)
    op = OutputProcessor(cfg, decode_type="transducer", model=model)
    assert op.strategy.consumes == "hidden"
    assert type(op.strategy).__name__ == "TransducerDecodeStrategy"

    B, T = 2, 16
    hidden = torch.randn(B, T, ENC_DIM)
    lengths = torch.tensor([T, 9])

    class StubMR:
        def encode_offline(self, feats, lens):
            return feats, lens  # treat the collated "features" as encoder hidden

        def forward_offline(self, feats, lens):
            raise AssertionError("CTC path must not run for a transducer")

        forward_offline_packed = forward_offline

    class StubInp:
        def collate(self, chunk):
            return hidden, lengths

    class StubSched:
        def split_offline_batch(self, batch):
            return [batch], None

    reqs = [Request(None, streaming=False) for _ in range(B)]
    ex = OfflineExecutor(
        scheduler=StubSched(),
        input_processor=StubInp(),
        model_runner=StubMR(),
        output_processor=op,
        device=torch.device("cpu"),
        enable_packing=False,
    )
    outs = ex.run(reqs)
    assert len(outs) == B
    for b in range(B):
        ref = _ref_greedy(hidden[b], int(lengths[b]), model, 5)
        assert outs[b].tokens[0] == ref
        assert outs[b].request_id == reqs[b].request_id
        assert outs[b].finished


# --------------------------------------------------------------------------- #
# Streaming greedy (session state threaded across chunks)
# --------------------------------------------------------------------------- #


def _cfg(max_sym=5, partial_interval=1):
    return SimpleNamespace(
        transducer_max_sym_per_frame=max_sym,
        partial_decode_interval=partial_interval,
    )


def _stream(strat, rid, hidden, chunk_sizes):
    """Feed ``hidden`` (1, T, D) to ``strat`` in chunks; return the final tokens."""
    req = SimpleNamespace(request_id=rid)
    strat.create_session(req)
    t = 0
    for cs in chunk_sizes:
        chunk = hidden[:, t : t + cs]
        if chunk.size(1):
            strat.decode_streaming_batch([req], {rid: chunk})
        t += cs
    final = strat.finalize(req)
    strat.free_session(req)
    return final


def test_streaming_matches_offline_tokens():
    """Chunked greedy with carried predictor state == one-shot offline greedy."""
    torch.manual_seed(3)
    model = _build_model(context_size=2)
    T = 32
    hidden = torch.randn(1, T, ENC_DIM)

    strat = TransducerDecodeStrategy(_cfg(), Detokenizer(None, None), model)
    with torch.no_grad():
        offline = strat.decode_offline(hidden, torch.tensor([T]))[0].tokens[0]

    for chunks in ([8, 8, 8, 8], [16, 16], [5, 11, 9, 7], [1] * T):
        strat2 = TransducerDecodeStrategy(_cfg(), Detokenizer(None, None), model)
        with torch.no_grad():
            final = _stream(strat2, "s", hidden, chunks)
        assert final.tokens[0] == offline, chunks
        assert final.finished


def test_streaming_batch_mixed_chunk_lengths():
    """One tick with different chunk lengths (grouped) == each stream alone."""
    torch.manual_seed(4)
    model = _build_model(context_size=2)
    strat = TransducerDecodeStrategy(_cfg(), Detokenizer(None, None), model)
    h_a = torch.randn(1, 16, ENC_DIM)
    h_b = torch.randn(1, 12, ENC_DIM)

    ra, rb = SimpleNamespace(request_id="a"), SimpleNamespace(request_id="b")
    strat.create_session(ra)
    strat.create_session(rb)
    with torch.no_grad():
        strat.decode_streaming_batch([ra, rb], {"a": h_a[:, :8], "b": h_b[:, :6]})
        strat.decode_streaming_batch([ra, rb], {"a": h_a[:, 8:], "b": h_b[:, 6:]})
    fa, fb = strat.finalize(ra), strat.finalize(rb)

    solo = TransducerDecodeStrategy(_cfg(), Detokenizer(None, None), model)
    with torch.no_grad():
        assert fa.tokens[0] == _stream(solo, "sa", h_a, [8, 8]).tokens[0]
        assert fb.tokens[0] == _stream(solo, "sb", h_b, [6, 6]).tokens[0]


def test_streaming_partial_cadence():
    torch.manual_seed(5)
    model = _build_model()
    hidden = torch.randn(1, 8, ENC_DIM)
    req = SimpleNamespace(request_id="p")

    # interval 2: partial on every 2nd chunk only.
    strat = TransducerDecodeStrategy(_cfg(partial_interval=2), Detokenizer(None, None), model)
    strat.create_session(req)
    with torch.no_grad():
        assert strat.decode_streaming_batch([req], {"p": hidden[:, :4]}) == []
        outs = strat.decode_streaming_batch([req], {"p": hidden[:, 4:]})
    assert len(outs) == 1 and not outs[0].finished

    # interval 0: partials disabled; state still advances and finalize works.
    strat0 = TransducerDecodeStrategy(_cfg(partial_interval=0), Detokenizer(None, None), model)
    req0 = SimpleNamespace(request_id="p0")
    strat0.create_session(req0)
    with torch.no_grad():
        assert strat0.decode_streaming_batch([req0], {"p0": hidden[:, :4]}) == []
        assert strat0.decode_streaming_batch([req0], {"p0": hidden[:, 4:]}) == []
        final0 = strat0.finalize(req0)
    strat1 = TransducerDecodeStrategy(_cfg(partial_interval=1), Detokenizer(None, None), model)
    with torch.no_grad():
        assert final0.tokens[0] == _stream(strat1, "x", hidden, [4, 4]).tokens[0]


def test_finalize_without_chunks_is_empty():
    model = _build_model()
    strat = TransducerDecodeStrategy(_cfg(), Detokenizer(None, None), model)
    req = SimpleNamespace(request_id="empty")
    strat.create_session(req)
    out = strat.finalize(req)
    assert out.finished and out.tokens == [[]] and out.text == ""


# --------------------------------------------------------------------------- #
# Icefall pruned-transducer converter (synthetic checkpoint)
# --------------------------------------------------------------------------- #


def _tiny_zipformer_transducer():
    from oasr.models.transducer import TransducerModelConfig
    from oasr.models.zipformer.config import ZipformerEncoderConfig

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
        causal=False,
    )
    cfg = TransducerModelConfig(
        encoder_type="zipformer",
        encoder=enc_cfg,
        vocab_size=30,
        decoder_dim=24,
        joiner_dim=20,
        context_size=2,
        blank_id=0,
    )
    torch.manual_seed(6)
    return TransducerModel.from_config(cfg), cfg


def _to_icefall_sd(model):
    """OASR transducer state dict → icefall AsrModel layout (reverse of load).

    Every ``_load_from_state_dict`` hook the load path applies has to be undone
    here, or the fixture is not the icefall checkpoint it claims to be and the
    round trip measures the hook against itself:

    * the key remap (``encoder.encoder_embed.*`` → ``encoder_embed.*`` etc.);
    * :class:`~oasr.layers.Conv2d`, which stores KRSC ``(K, R, S, C)`` against
      torch's KCRS ``(K, C, R, S)``;
    * ``Conv2dSubsampling.out``, whose input features are flattened
      ``(frequency, channel)`` in the NHWC runtime layout and
      ``(channel, frequency)`` in icefall's NCHW one;
    * ``DepthwiseConv1d``, which stores ``(K, 1, C)`` against icefall's
      ``(C, 1, K)``;
    * ``RelPositionMultiheadAttentionWeights.in_proj``, whose output rows are
      head-interleaved ``[q_h | k_h | p_h]`` against icefall's ``[q | k | p]``.

    The fixture is saved as a plain ``dict``, so it reaches ``load_state_dict``
    without ``_metadata`` — version 1, exactly like a real icefall export, which
    is what arms the version-gated projection hook.
    """
    from oasr.layers import Conv2d
    from oasr.models.zipformer.encoder import RelPositionMultiheadAttentionWeights
    from oasr.models.zipformer.subsampling import Conv2dSubsampling

    nhwc_conv = {
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, Conv2d) and module.weight.ndim == 4
    }
    projections = {
        f"{name}.out.weight": (module.out_width, module.layer3_channels)
        for name, module in model.named_modules()
        if isinstance(module, Conv2dSubsampling)
    }
    interleaved = {
        f"{name}.in_proj.{param}": module.head_interleave_index()
        for name, module in model.named_modules()
        if isinstance(module, RelPositionMultiheadAttentionWeights)
        for param in ("weight", "bias")
    }

    sd = {}
    for k, v in model.state_dict().items():
        if k in interleaved:
            legacy = torch.empty_like(v)
            legacy[interleaved[k]] = v  # new = legacy[index]
            v = legacy
        if k in nhwc_conv:
            v = v.permute(0, 3, 1, 2).contiguous()  # KRSC -> KCRS
        elif k in projections:
            width, channels = projections[k]
            v = (
                v.view(v.shape[0], width, channels)  # (out, F, C) -> (out, C, F)
                .transpose(1, 2)
                .reshape_as(v)
                .contiguous()
            )
        ik = k[len("encoder.") :] if k.startswith("encoder.") else k
        if ik.endswith(("depthwise_conv.weight", "decoder.conv.weight")) and v.ndim == 3:
            v = v.permute(2, 1, 0).contiguous()
        sd[ik] = v
    return sd


@pytest.fixture(scope="module")
def icefall_transducer_dir(tmp_path_factory):
    """Synthetic icefall pruned-transducer experiment dir (tiny random model)."""
    model, cfg = _tiny_zipformer_transducer()
    sd = _to_icefall_sd(model)
    # Pruned-RNNT training heads (declared-expected drops) + a hybrid CTC branch.
    sd["simple_am_proj.weight"] = torch.randn(30, 96)
    sd["simple_lm_proj.weight"] = torch.randn(30, 24)
    sd["ctc_output.1.weight"] = torch.randn(30, 96)
    sd["ctc_output.1.bias"] = torch.randn(30)

    d = tmp_path_factory.mktemp("icefall_transducer")
    torch.save({"model": sd}, d / "pretrained.pt")
    (d / "tokens.txt").write_text("<blk> 0\n<sos/eos> 1\n<unk> 2\nHE 3\nLO 4\n")
    return d, model, cfg


class TestIcefallTransducerConverter:
    def test_not_auto_detected(self, icefall_transducer_dir):
        """The dir sniffs as zipformer (CTC); transducer is explicit-only."""
        from oasr.models import resolve_architecture

        d, _, _ = icefall_transducer_dir
        assert resolve_architecture(d) == "zipformer"
        assert resolve_architecture(d, architecture="transducer") == "transducer"

    def test_config_inference_and_weight_round_trip(self, icefall_transducer_dir):
        from oasr.models.registry import instantiate_from_bundle, load_checkpoint_bundle

        d, src_model, src_cfg = icefall_transducer_dir
        arch, bundle = load_checkpoint_bundle(d, architecture="transducer")
        assert arch == "transducer" and bundle.source_format == "icefall"
        cfg = bundle.model_config
        assert cfg.encoder_type == "zipformer"
        assert (cfg.vocab_size, cfg.decoder_dim, cfg.joiner_dim, cfg.context_size) == (
            30,
            24,
            20,
            2,
        )
        assert bundle.decoding.default_decode_type == "transducer"
        assert bundle.tokenizer is not None and bundle.tokenizer.kind == "symbol_table"

        model, _, report = instantiate_from_bundle(arch, bundle)
        assert model.decode_type == "transducer"
        # Every source tensor round-trips exactly.
        src_sd, dst_sd = src_model.state_dict(), model.state_dict()
        assert set(src_sd) == set(dst_sd)
        for k in src_sd:
            assert torch.equal(src_sd[k], dst_sd[k]), k
        # Drops are fully accounted: simple_* expected, ctc_output a named hint.
        assert report is not None and not report.missing
        assert {k.split(".")[0] for k in report.dropped} == {
            "simple_am_proj",
            "simple_lm_proj",
            "ctc_output",
        }

    def test_ctc_hint_warns(self, icefall_transducer_dir, caplog):
        import logging

        from oasr.models.registry import instantiate_from_bundle, load_checkpoint_bundle

        d, _, _ = icefall_transducer_dir
        arch, bundle = load_checkpoint_bundle(d, architecture="transducer")
        with caplog.at_level(logging.WARNING, logger="oasr.models.registry"):
            instantiate_from_bundle(arch, bundle)
        joined = " ".join(r.message for r in caplog.records)
        assert "ctc_output.*" in joined and "architecture='zipformer'" in joined
        assert "simple_am_proj" not in joined  # declared-expected: silent

    def test_native_round_trip(self, icefall_transducer_dir, tmp_path):
        pytest.importorskip("safetensors")
        from oasr.checkpoints.convert import convert_to_native
        from oasr.models.registry import instantiate_from_bundle, load_checkpoint_bundle

        d, src_model, _ = icefall_transducer_dir
        native = tmp_path / "native"
        convert_to_native(str(d), str(native), architecture="transducer")
        arch, bundle = load_checkpoint_bundle(native)
        assert arch == "transducer" and bundle.source_format == "native"
        model, cfg, _ = instantiate_from_bundle(arch, bundle)
        assert cfg.encoder_type == "zipformer" and cfg.context_size == 2
        src_sd, dst_sd = src_model.state_dict(), model.state_dict()
        assert set(src_sd) == set(dst_sd)
        for k in src_sd:
            assert torch.equal(src_sd[k], dst_sd[k]), k


# --------------------------------------------------------------------------- #
# Engine end-to-end (native conformer-transducer checkpoint, GPU)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
class TestEngineTransducer:
    @pytest.fixture(scope="class")
    def native_ckpt(self, tmp_path_factory):
        pytest.importorskip("safetensors")
        from oasr.checkpoints import save_native
        from oasr.checkpoints.bundle import DecodingDefaults
        from oasr.models.conformer.config import ConformerEncoderConfig
        from oasr.models.transducer import TransducerModelConfig

        enc = ConformerEncoderConfig(
            input_size=80,
            # head_dim 64 (128 / 2).  Bounded on both sides: the CuteDSL FMHA
            # cannot implement head_dim 16, and at head_dim **32** its paged
            # streaming path reads stale memory under CUDA-graph capture — a
            # pre-existing defect that also hits CTC, measured as a run-to-run
            # varying ~1e-1 log-prob delta vs eager at every model width.  The
            # old 64/2 fixture sat exactly there; it went unnoticed only
            # because hidden mode used to be excluded from capture.
            output_size=128,
            num_blocks=2,
            attention_heads=2,
            linear_units=128,
            cnn_module_kernel=15,
            # Streaming conformers are causal (the paged CNN cache carries the
            # depthwise conv's left context; non-causal convs keep none).
            causal=True,
            embed_layer_norm=False,
        )
        cfg = TransducerModelConfig(
            encoder_type="conformer",
            encoder=enc,
            vocab_size=32,
            decoder_dim=24,
            joiner_dim=20,
            context_size=2,
        )
        torch.manual_seed(7)
        model = TransducerModel.from_config(cfg).eval()
        d = tmp_path_factory.mktemp("native_transducer")
        save_native(
            d,
            architecture="transducer",
            model=model,
            model_config=cfg,
            decoding=DecodingDefaults(default_decode_type="transducer"),
        )
        return d

    def test_offline_engine(self, native_ckpt):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(ckpt_dir=str(native_ckpt), service_mode="offline", max_batch_size=2)
        engine = ASREngine(cfg)
        torch.manual_seed(8)
        wavs = [torch.randn(16000), torch.randn(24000)]
        texts = engine.transcribe_offline(wavs)
        assert len(texts) == 2 and all(isinstance(t, str) for t in texts)

    def test_streaming_engine(self, native_ckpt):
        """Streaming path: hidden-mode paged backend + session greedy."""
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(
            ckpt_dir=str(native_ckpt),
            service_mode="streaming",
            max_batch_size=2,
            max_num_blocks=256,
            max_blocks_per_seq=64,
        )
        engine = ASREngine(cfg)
        # Hidden mode must have routed the paged backend off the fused head...
        backend = engine._model_runner.streaming_backend  # noqa: SLF001
        assert backend._consumes == "hidden"  # noqa: SLF001
        # ...and must still get CUDA-graph capture: the capture takes whichever
        # chunk-forward the strategy routed to, so hidden mode is not a
        # second-class streaming path.
        assert backend._graph_cache is not None  # noqa: SLF001
        torch.manual_seed(9)
        text = engine.transcribe(torch.randn(32000))
        assert isinstance(text, str)

    def test_streaming_graph_capture_is_token_identical_to_eager(self, native_ckpt):
        """Capturing the encoder-only chunk forward must not move a single token.

        Graph replay reuses pre-allocated input/output buffers
        and a private memory pool, so a capture that baked in the wrong buffer
        or missed a cache write shows up here as a token divergence rather than
        as a plausible-looking transcript.
        """
        from oasr.engine import ASREngine, EngineConfig

        def run(use_graphs: bool):
            cfg = EngineConfig(
                ckpt_dir=str(native_ckpt),
                service_mode="streaming",
                max_batch_size=4,
                max_num_blocks=256,
                max_blocks_per_seq=64,
                use_cuda_graphs=use_graphs,
            )
            engine = ASREngine(cfg)
            assert (
                engine._model_runner.streaming_backend._graph_cache is not None  # noqa: SLF001
            ) is use_graphs
            torch.manual_seed(21)
            wavs = [torch.randn(16000 + 4000 * i) for i in range(4)]
            ids = [engine.add_streaming_request(request_id=f"g{i}") for i in range(4)]
            for rid, w in zip(ids, wavs):
                engine.feed_chunk(rid, w, is_last=True)
            finals = {}
            for _ in range(2000):
                for out in engine.step():
                    if out.finished:
                        finals[out.request_id] = list(out.tokens[0]) if out.tokens else []
                if not (engine.num_running or engine.num_waiting):
                    break
            return finals

        eager = run(False)
        graphed = run(True)
        assert set(eager) == set(graphed) == {f"g{i}" for i in range(4)}
        for rid in eager:
            assert graphed[rid] == eager[rid], rid

    @pytest.mark.parametrize("stride", [1, 2, 3, 64])
    def test_greedy_is_invariant_to_the_termination_check_stride(self, native_ckpt, stride):
        """The greedy loop checks termination once per block, not per iteration.

        Overshooting a block boundary must be **inert**: once every row has
        ``t >= its length``, ``active`` is all-false, so ``emit`` / ``advance`` are
        too and no state mutates.  ``stride=1`` reproduces the old per-iteration
        check exactly, so it is the reference — any stride must agree with it, both
        offline (one loop to the row length) and streaming (a short loop per chunk,
        where the overshoot is proportionally largest).
        """
        from oasr.engine import ASREngine, EngineConfig
        from oasr.engine.decode import transducer as transducer_mod

        torch.manual_seed(11)
        wavs = [torch.randn(n) for n in (8000, 16000, 24000)]
        original = transducer_mod._TERMINATION_CHECK_STRIDE  # noqa: SLF001

        def transcribe(value, streaming):
            transducer_mod._TERMINATION_CHECK_STRIDE = value  # noqa: SLF001
            if streaming:
                cfg = EngineConfig(
                    ckpt_dir=str(native_ckpt),
                    service_mode="streaming",
                    max_batch_size=3,
                    max_num_blocks=512,
                    max_blocks_per_seq=64,
                )
                engine = ASREngine(cfg)
                return [engine.transcribe(w) for w in wavs]
            cfg = EngineConfig(ckpt_dir=str(native_ckpt), service_mode="offline", max_batch_size=3)
            return ASREngine(cfg).transcribe_offline(wavs)

        try:
            for streaming in (False, True):
                reference = transcribe(1, streaming)
                assert transcribe(stride, streaming) == reference, (
                    f"{'streaming' if streaming else 'offline'} greedy diverged at "
                    f"stride={stride}; the block overshoot is not inert"
                )
        finally:
            transducer_mod._TERMINATION_CHECK_STRIDE = original  # noqa: SLF001


@pytest.mark.skipif(not torch.cuda.is_available(), reason="beam search runs on the model device")
class TestTransducerBeamSearch:
    """Modified beam search, validated by properties rather than an oracle.

    There is no conformer-transducer checkpoint in the tree, so WER is not
    available — and a WER number on random weights would be meaningless anyway.
    What *is* available are four properties that a correct implementation must
    have and a buggy one almost certainly breaks.
    """

    @pytest.fixture(scope="class")
    def model(self):
        from oasr.models.conformer.config import ConformerEncoderConfig
        from oasr.models.transducer import TransducerModel, TransducerModelConfig

        enc = ConformerEncoderConfig(
            input_size=80,
            output_size=64,
            num_blocks=2,
            attention_heads=2,
            linear_units=128,
            cnn_module_kernel=15,
            causal=True,
            embed_layer_norm=False,
        )
        cfg = TransducerModelConfig(
            encoder_type="conformer",
            encoder=enc,
            vocab_size=48,
            decoder_dim=32,
            joiner_dim=32,
            context_size=2,
        )
        torch.manual_seed(11)
        return TransducerModel.from_config(cfg).eval().to("cuda", torch.float32)

    def _set_blank_bias(self, model, bias):
        """Steer the emission rate; random weights almost never pick blank."""
        with torch.no_grad():
            b = model.joiner.output_linear.bias
            b.zero_()
            b[int(model.blank_id)] = bias

    def _enc(self, model, B=4, T=40):
        torch.manual_seed(3)
        enc = torch.randn(B, T, model.encoder.output_size, device="cuda")
        lengths = torch.tensor([T, T - 5, T - 11, T][:B], device="cuda")
        return enc, lengths

    def _strategy(self, model, beam, max_sym, graphs=False, **options):
        from oasr.engine.decode.transducer import TransducerDecodeStrategy

        cfg = SimpleNamespace(
            device="cuda",
            transducer_max_sym_per_frame=max_sym,
            decode_options={"beam_size": beam, **options},
            partial_decode_interval=1,
            use_cuda_graphs=graphs,
            use_transducer_cuda_graphs=graphs,
        )
        detok = SimpleNamespace(
            detokenize=lambda ids: " ".join(map(str, ids)),
            new_state=lambda: {"ids": [], "text": ""},
            detokenize_incremental=lambda n, st: "",
        )
        return TransducerDecodeStrategy(cfg, detok, model)

    @staticmethod
    def _frame_loop(strategy):
        """``strategy`` with the fused beam kernel off: every chunk runs the
        per-frame loop (replayed or eager), whose selection ``fused`` still picks.
        The greedy kernel tests switch theirs off the same way."""
        strategy._fused_enabled = False  # noqa: SLF001
        return strategy

    def _beam_rows(self, model, enc, lengths, beam):
        from oasr.engine.decode.transducer_beam import beam_search_chunk, init_beam_state

        st = init_beam_state(model.decoder, enc.size(0), beam, enc.device)
        st = beam_search_chunk(model, enc, lengths, st)
        return st.hypotheses()

    @pytest.mark.parametrize("blank_bias", [2.0, 0.5, -1.0])
    def test_beam_one_reproduces_greedy(self, model, blank_bias):
        """``beam=1`` and greedy at ``max_sym_per_frame=1`` are the same algorithm.

        Both take the argmax and advance one frame, so they must agree token for
        token.  This is the exactness gate: an off-by-one in the parent gather,
        the blank handling or the token scatter shows up here immediately, where
        a WER comparison would hide it.  Parameterised over the blank bias so the
        check covers the all-blank, sparse and dense emission regimes — with
        random weights argmax almost never picks blank, and an emit-nothing run
        would pass trivially.
        """
        self._set_blank_bias(model, blank_bias)
        enc, lengths = self._enc(model)
        strat = self._strategy(model, beam=1, max_sym=1)
        ctx, dp = strat._init_state(enc.size(0), enc.device)  # noqa: SLF001
        greedy, _, _, _ = strat._greedy_loop(enc, lengths, ctx, dp)  # noqa: SLF001
        rows, _ = self._beam_rows(model, enc, lengths, beam=1)
        assert [r[0] for r in rows] == greedy

    def test_wider_beams_never_score_worse(self, model):
        """A wider beam explores a superset, so its best cannot be worse."""
        self._set_blank_bias(model, 0.5)
        enc, lengths = self._enc(model)
        prev = None
        for k in (1, 2, 4, 8):
            _, scores = self._beam_rows(model, enc, lengths, beam=k)
            best = [s[0] for s in scores]
            if prev is not None:
                for i, (now, before) in enumerate(zip(best, prev)):
                    assert now >= before - 1e-4, f"beam {k} regressed on row {i}"
            prev = best

    def test_nbest_is_ordered_and_sized(self, model):
        """``n_best`` finally means something for this family (T5)."""
        self._set_blank_bias(model, 0.5)
        enc, lengths = self._enc(model)
        rows, scores = self._beam_rows(model, enc, lengths, beam=4)
        for b in range(enc.size(0)):
            assert len(rows[b]) == 4 and len(scores[b]) == 4
            assert scores[b] == sorted(scores[b], reverse=True)

    def test_padding_frames_do_not_touch_a_short_row(self, model):
        """A short utterance in a mixed batch must decode as if it were alone.

        The per-row ``active`` mask is what guarantees this; without it the
        padding frames the batch forced on a short row would keep extending its
        hypothesis.
        """
        self._set_blank_bias(model, 0.5)
        enc, lengths = self._enc(model)
        rows_batched, _ = self._beam_rows(model, enc, lengths, beam=4)
        for b in range(enc.size(0)):
            L = int(lengths[b])
            solo, _ = self._beam_rows(
                model, enc[b : b + 1, :L], lengths[b : b + 1].clamp(max=L), beam=4
            )
            assert rows_batched[b] == solo[0], f"row {b} differs when batched"

    def test_streaming_beam_matches_offline_beam(self, model):
        """Chunked beam search must equal one-shot beam search over the same audio.

        Through the per-stream helpers: each stream's ``(1, k, ...)`` state is
        re-stacked every chunk, so this is the test that the stack/select round
        trip preserves the beam exactly.  (The strategy keeps a slot pool
        instead; see ``test_pooled_streams_join_and_leave_and_each_matches_offline``.)
        """
        from oasr.engine.decode.transducer_beam import (
            beam_search_chunk,
            init_beam_state,
            select_rows,
            stack_states,
        )

        self._set_blank_bias(model, 0.5)
        B, T, chunk = 3, 36, 12
        torch.manual_seed(5)
        enc = torch.randn(B, T, model.encoder.output_size, device="cuda")
        lengths = torch.full((B,), T, dtype=torch.long, device="cuda")
        offline, _ = self._beam_rows(model, enc, lengths, beam=4)

        # Chunked, with a stack/select round trip between every chunk.
        per_stream = [init_beam_state(model.decoder, 1, 4, enc.device) for _ in range(B)]
        for start in range(0, T, chunk):
            piece = enc[:, start : start + chunk]
            lens = torch.full((B,), piece.size(1), dtype=torch.long, device=enc.device)
            state = stack_states(per_stream)
            state = beam_search_chunk(model, piece, lens, state)
            per_stream = [
                select_rows(state, torch.tensor([b], device=enc.device)) for b in range(B)
            ]
        streamed = [s.hypotheses()[0][0] for s in per_stream]
        for b in range(B):
            assert streamed[b] == offline[b], f"stream/offline beam differ on row {b}"

    # -- back-pointers ---------------------------------------------------

    def test_fold_chunk_walks_back_pointers_into_root_prefixes(self):
        """A history small enough to check on paper: one utterance, two slots.

        frame 0: slot0 = old0 + 5,  slot1 = old0 + blank  ->  [1, 5]  [1]
        frame 1: slot0 = f0[1] + 7, slot1 = f0[0] + blank ->  [1, 7]  [1, 5]
        frame 2: slot0 = f1[1] + blank, slot1 = f1[0] + 9 ->  [1, 5]  [1, 7, 9]

        Both final hypotheses descend from old slot 0, so old slot 1's prefix is
        dropped -- the case a walk that ignored the root slot would get wrong.
        """
        from oasr.engine.decode.transducer_beam import fold_chunk

        parents = torch.tensor([[[0, 0]], [[1, 0]], [[1, 0]]])  # frame-major (n, B, k)
        labels = torch.tensor([[[5, 0]], [[7, 0]], [[0, 9]]])
        st = fold_chunk(
            torch.zeros(1, 2, 2, dtype=torch.long),
            torch.zeros(1, 2),
            [[[1], [2]]],
            parents,
            labels,
            blank=0,
        )
        assert st.prefixes == [[[1, 5], [1, 7, 9]]]

    @pytest.mark.parametrize("blank_bias", [2.0, 0.5, -1.0])
    def test_back_pointers_rebuild_what_a_token_list_beam_keeps(self, model, blank_bias):
        """The walk against the most direct bookkeeping there is.

        The reference runs the same :func:`beam_search_step` arithmetic but keeps
        every slot's tokens as a host list, extended from its parent each frame;
        the production path records (parent, label) per frame and rebuilds the
        lists once.  They must agree list for list -- through ragged lengths, so
        frames where some rows are inactive are walked too.
        """
        from oasr.engine.decode.transducer_beam import (
            beam_search_step,
            init_beam_state,
            step_constants,
        )

        self._set_blank_bias(model, blank_bias)
        enc, lengths = self._enc(model)
        B, T, k = enc.size(0), enc.size(1), 4
        blank = int(model.blank_id)
        with torch.no_grad():
            enc_proj = model.joiner.encoder_proj(enc)
            st = init_beam_state(model.decoder, B, k, enc.device)
            stay, blank_label = step_constants(B, k, blank, enc.device)
            context, scores = st.context, st.scores
            lists = [[[] for _ in range(k)] for _ in range(B)]
            for t in range(T):
                context, scores, parent, label = beam_search_step(
                    model, enc_proj[:, t], context, scores, t < lengths, stay, blank_label
                )
                par, lab = parent.tolist(), label.tolist()
                lists = [
                    [
                        lists[b][par[b][j]] + ([lab[b][j]] if lab[b][j] != blank else [])
                        for j in range(k)
                    ]
                    for b in range(B)
                ]
            order = scores.argsort(dim=1, descending=True).tolist()
        got, _ = self._beam_rows(model, enc, lengths, beam=k)
        assert got == [[lists[b][j] for j in order[b]] for b in range(B)]

    # -- the replayed frame loop ------------------------------------------

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    @pytest.mark.parametrize("batch,frames,beam", [(1, 9, 2), (5, 41, 4), (3, 70, 8)])
    def test_graphed_beam_is_bit_identical_to_eager(self, dtype, batch, frames, beam):
        """The replayed loop is the eager step op for op, so every hypothesis and
        every score must be *equal*.

        Half precision, so the captured predictor and joiner are OASR kernels
        launched through TVM-FFI rather than torch fallbacks.  Ragged lengths put
        rows past their end while others decode; ``frames=70`` crosses the
        smallest capacity rung (64), and ``frames=9`` leaves most of one replay
        past the chunk -- frames that must be inert for every row.
        """
        from helpers.transducer import exact_transducer, integer_frames

        model = exact_transducer(dtype, blank_bias=8.0, seed=frames)
        enc = integer_frames(batch, frames, dtype, seed=batch * frames)
        lengths = torch.tensor(
            [frames - (7 * i) % max(1, frames // 2) for i in range(batch)], device="cuda"
        )
        eager = self._frame_loop(self._strategy(model, beam=beam, max_sym=1))
        graphed = self._frame_loop(self._strategy(model, beam=beam, max_sym=1, graphs=True))
        with torch.no_grad():
            want = eager.decode_offline(enc, lengths)
            got = graphed.decode_offline(enc, lengths)
        assert eager._beam_graphs is None
        assert graphed._beam_graphs is not None and graphed._beam_graphs.stats()["hits"] == 1
        assert [o.tokens for o in got] == [o.tokens for o in want]
        assert [o.scores for o in got] == [o.scores for o in want]

    def test_graphed_streaming_beam_matches_offline_beam(self):
        """Chunks replayed per tick, stacked and split per stream, still equal one
        offline pass -- the last chunk shorter, served by the same capture."""
        from helpers.transducer import exact_transducer, integer_frames

        model = exact_transducer(torch.bfloat16, blank_bias=8.0, seed=3)
        B, T, chunk = 3, 41, 16
        enc = integer_frames(B, T, torch.bfloat16, seed=7)
        strat = self._frame_loop(self._strategy(model, beam=4, max_sym=1, graphs=True))
        reqs = [SimpleNamespace(request_id=f"s{b}") for b in range(B)]
        for req in reqs:
            strat.create_session(req)
        with torch.no_grad():
            for start in range(0, T, chunk):
                strat.decode_streaming_batch(
                    reqs,
                    {
                        r.request_id: enc[b : b + 1, start : start + chunk]
                        for b, r in enumerate(reqs)
                    },
                )
            streamed = [strat.finalize(r).tokens for r in reqs]
            offline = self._frame_loop(self._strategy(model, beam=4, max_sym=1)).decode_offline(
                enc, torch.full((B,), T, device="cuda")
            )
        assert strat._beam_graphs is not None and strat._beam_graphs.stats()["hits"] == 3
        assert streamed == [o.tokens for o in offline]

    @pytest.mark.parametrize("how", ["reload_tuning", "shutdown"])
    def test_both_release_paths_drop_the_beam_graphs(self, how):
        """``_beam_graphs`` was missing from the caches ``release_graphs`` walks.

        So a tuning reload left the beam loop replaying the kernels it captured
        while eager decoding ran the new selections (rule 11), and ``shutdown``
        (which released no decode graph at all) left its pool held.  Both now
        drop the capture, and the next chunk re-captures with the same answer.
        """
        from helpers.transducer import exact_transducer, integer_frames

        model = exact_transducer(torch.bfloat16, blank_bias=8.0, seed=5)
        enc = integer_frames(2, 20, torch.bfloat16, seed=5)
        lengths = torch.full((2,), 20, device="cuda")
        strat = self._frame_loop(self._strategy(model, beam=4, max_sym=1, graphs=True))
        with torch.no_grad():
            first = [o.tokens for o in strat.decode_offline(enc, lengths)]
        cache = strat._beam_graphs
        assert cache is not None and cache.num_captured == 1
        if how == "reload_tuning":
            strat.release_graphs()  # what ASREngine.reload_tuning calls
        else:
            strat.shutdown()  # what ASREngine.shutdown calls
        assert cache.num_captured == 0
        with torch.no_grad():
            again = [o.tokens for o in strat.decode_offline(enc, lengths)]
        assert cache.stats()["captures"] == 2 and again == first

    def test_beam_graph_capture_budget_declines_rather_than_growing(self):
        from helpers.transducer import exact_transducer, integer_frames

        from oasr.engine.beam_graph import BeamLoopGraphCache
        from oasr.engine.decode.transducer_beam import init_beam_state

        model = exact_transducer(torch.bfloat16)
        cache = BeamLoopGraphCache(model, unroll=16, max_captures=1)
        with torch.no_grad():
            for B, served in ((2, True), (3, False)):
                st = init_beam_state(model.decoder, B, 2, torch.device("cuda"))
                enc_proj = model.joiner.encoder_proj(integer_frames(B, 5, torch.bfloat16))
                lengths = torch.full((B,), 5, device="cuda")
                got = cache.run(enc_proj, lengths, st.context, st.scores)
                assert (got is not None) is served, f"B={B}"
        assert cache.num_captured == 1 and cache.stats()["fallbacks"] == 1

    def test_a_beam_capture_out_of_memory_frees_the_graphs_it_held(self, monkeypatch):
        """As the predictor and greedy caches: off, and nothing kept."""
        from helpers.transducer import exact_transducer, integer_frames

        from oasr.engine import beam_graph as bg
        from oasr.engine.decode.transducer_beam import init_beam_state

        model = exact_transducer(torch.bfloat16)
        cache = bg.BeamLoopGraphCache(model, unroll=16)

        def run(B):
            st = init_beam_state(model.decoder, B, 2, torch.device("cuda"))
            enc_proj = model.joiner.encoder_proj(integer_frames(B, 5, torch.bfloat16))
            lengths = torch.full((B,), 5, device="cuda")
            return cache.run(enc_proj, lengths, st.context, st.scores)

        resets = []
        with torch.no_grad():
            assert run(2) is not None and cache.num_captured == 1
            for captured in cache._captured.values():
                graph = captured.graph

                class _Graph:
                    def reset(self, _graph=graph):
                        resets.append(_graph)
                        _graph.reset()

                captured.graph = _Graph()

            def refuse():
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

            monkeypatch.setattr(bg, "capture_guard", refuse)
            assert run(3) is None
            assert cache.disabled and cache.stats()["fallback_disabled"] == 1
            assert cache.num_captured == 0 and len(resets) == 1
            assert run(2) is None

    # -- the fused frame selection -----------------------------------------

    def test_fused_selection_routes_by_scope(self):
        """fp32 is out of scope (the oracles' dtype), an in-scope half-precision
        frame takes the kernel, and one past the kernel's scope is the declared
        ``transducer-beam-topk`` gap -- counted, never a silent reroute."""
        from oasr.engine.decode.transducer_beam import _fused_selection
        from oasr.layers import _backend

        _backend.reset_backend_stats()
        assert not _fused_selection(torch.zeros(8, 40, device="cuda"), 4)
        assert _fused_selection(torch.zeros(8, 40, device="cuda", dtype=torch.bfloat16), 4)
        assert _backend.gap_hits() == {}
        assert not _fused_selection(torch.zeros(8, 2000, device="cuda", dtype=torch.bfloat16), 4)
        assert _backend.gap_hits() == {"transducer-beam-topk": 1}
        _backend.reset_backend_stats()

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    @pytest.mark.parametrize("beam", [2, 4, 8])
    def test_fused_beam_matches_the_torch_beam(self, dtype, beam):
        """End to end, the fused selection and the torch composition decode the
        same hypotheses with the same scores.

        Continuous weights and frames, so no two candidates tie: a tie inside the
        selected k is the one place the two may order slots differently.  The
        frame loop on both sides: this is the selection's test, and the fused
        beam kernel's GEMVs would round differently from the loop's GEMMs here.
        """
        from helpers.transducer import exact_transducer

        model = exact_transducer(dtype, blank_bias=2.0, seed=beam)
        gen = torch.Generator(device="cuda").manual_seed(beam)
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn(param.shape, device="cuda", generator=gen).to(dtype) * 0.05)
        B, T = 5, 41
        enc = torch.randn(B, T, 64, device="cuda", generator=gen).to(dtype)
        lengths = torch.tensor([41, 36, 30, 7, 1], device="cuda")
        fused = self._frame_loop(self._strategy(model, beam=beam, max_sym=1))
        reference = self._strategy(model, beam=beam, max_sym=1, fused=False)
        with torch.no_grad():
            want = reference.decode_offline(enc, lengths)
            got = fused.decode_offline(enc, lengths)
        assert [o.tokens for o in got] == [o.tokens for o in want]
        assert [o.scores for o in got] == [o.scores for o in want]

    def test_beam_graph_unroll_must_fit_the_frame_capacity(self):
        """A replay count is ``ceil(T / unroll)``, which must never run past the
        smallest capacity rung's buffers."""
        from helpers.transducer import exact_transducer

        from oasr.engine.beam_graph import BeamLoopGraphCache

        with pytest.raises(ValueError, match="unroll"):
            BeamLoopGraphCache(exact_transducer(torch.bfloat16), unroll=24)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_selection_returns_the_beam_best_first(self, dtype):
        """Slot ``j`` is the ``j``-th best hypothesis after every frame, for the
        torch composition (fp32) and the fused kernel (bf16) alike -- what lets
        streaming read the best transcript as slot 0 without reading scores."""
        from helpers.transducer import exact_transducer

        from oasr.engine.decode.transducer_beam import beam_search_history, init_beam_state

        model = exact_transducer(dtype, blank_bias=2.0, seed=2)
        gen = torch.Generator(device="cuda").manual_seed(2)
        B, T, k = 5, 23, 4
        enc = torch.randn(B, T, 64, device="cuda", generator=gen).to(dtype)
        lengths = torch.tensor([23, 17, 9, 2, 0], device="cuda")
        st = init_beam_state(model.decoder, B, k, enc.device)
        with torch.no_grad():
            enc_proj = model.joiner.encoder_proj(enc)
            for t in range(1, T + 1):
                _, scores, _, _ = beam_search_history(
                    model, enc_proj[:, :t], lengths.clamp(max=t), st.context, st.scores
                )
                assert bool((scores[:, 1:] <= scores[:, :-1]).all()), f"frame {t}"

    def test_slot_pool_reuses_rows_and_grows_without_moving_live_beams(self, model):
        from oasr.engine.decode.transducer_beam import BeamSlotPool, init_beam_state

        k, device = 3, torch.device("cuda")
        fresh = init_beam_state(model.decoder, 1, k, device)
        pool = BeamSlotPool(model.decoder, k, device, capacity=2)
        a, b = pool.allocate(), pool.allocate()
        for slot, value in ((a, 7), (b, 9)):
            pool.scatter(
                torch.tensor([slot], device="cuda"),
                torch.full_like(fresh.context, value),
                torch.full_like(fresh.scores, float(value)),
            )
        c = pool.allocate()  # past capacity: the pool doubles
        assert pool.capacity == 4 and len({a, b, c}) == 3
        context, scores = pool.gather(torch.tensor([a, b, c], device="cuda"))
        assert context[0].eq(7).all() and context[1].eq(9).all() and scores[1].eq(9).all()
        assert torch.equal(context[2], fresh.context[0]) and torch.equal(scores[2], fresh.scores[0])

        pool.release(a)
        d, e = pool.allocate(), pool.allocate()  # a's row and the last free one
        assert pool.capacity == 4 and {d, e} == {a, 6 - b - c - a} and pool.live == 4
        context, scores = pool.gather(torch.tensor([d, e], device="cuda"))
        assert torch.equal(context, fresh.context.expand(2, -1, -1))
        assert torch.equal(scores, fresh.scores.expand(2, -1))
        assert [pool.tokens(d, j) for j in range(k)] == [[]] * k

    def test_slot_pool_commits_the_beams_common_prefix(self, model):
        """What every hypothesis agrees on moves to the committed prefix, and the
        full hypotheses are unchanged by the split.

        chunk 1: both slots extend the empty slot 0, with 1 and with 2.
        chunk 2: the walk of ``test_fold_chunk_walks_back_pointers_into_root_prefixes``
        -- both survivors descend from ``[1]``, so ``[1]`` is committed.
        """
        from oasr.engine.decode.transducer_beam import BeamSlotPool, walk_chunk

        pool = BeamSlotPool(model.decoder, 2, torch.device("cuda"))
        slot = pool.allocate()
        pool.fold([slot], walk_chunk(torch.tensor([[[0, 0]]]), torch.tensor([[[1, 2]]]), 0))
        assert pool.tokens(slot, 0) == [1] and pool.tokens(slot, 1) == [2]
        assert pool._committed[slot] == []  # noqa: SLF001

        parents = torch.tensor([[[0, 0]], [[1, 0]], [[1, 0]]])
        labels = torch.tensor([[[5, 0]], [[7, 0]], [[0, 9]]])
        pool.fold([slot], walk_chunk(parents, labels, 0))
        assert pool.tokens(slot, 0) == [1, 5] and pool.tokens(slot, 1) == [1, 7, 9]
        assert pool._committed[slot] == [1]  # noqa: SLF001
        assert pool._suffixes[slot] == [[5], [7, 9]]  # noqa: SLF001

    @pytest.mark.parametrize("path", ["kernel", "graphs"])
    def test_pooled_streams_join_and_leave_and_each_matches_offline(self, path):
        """Streams arriving and finishing mid-run: every tick's cohort is a
        different set of pool rows at a different bucketed width, some ticks
        split by chunk length, finished streams hand their rows to later ones --
        and each stream must still decode exactly as it does alone.  Through the
        fused beam kernel and through the replayed frame loop.

        Exact arithmetic (``helpers.transducer``), so cohort width and padding
        cannot move a score, and the comparison is equality.
        """
        from helpers.transducer import exact_transducer, integer_frames

        model = exact_transducer(torch.bfloat16, blank_bias=8.0, seed=5)
        chunk, k = 16, 4
        # (first tick, chunks).  Two streams end together; later ones reuse rows.
        plan = [(0, 3), (0, 1), (1, 4), (1, 2), (3, 2), (4, 3), (4, 1), (6, 1)]
        enc = [  # odd streams end on a short chunk
            integer_frames(1, n * chunk - 5 * (i % 2), torch.bfloat16, seed=20 + i)
            for i, (_, n) in enumerate(plan)
        ]
        strat = self._strategy(model, beam=k, max_sym=1, graphs=True)
        if path == "graphs":
            self._frame_loop(strat)
        reqs = [SimpleNamespace(request_id=f"s{i}") for i in range(len(plan))]
        finals, rows_used = {}, set()
        with torch.no_grad():
            for tick in range(max(start + n for start, n in plan)):
                live = [i for i, (start, n) in enumerate(plan) if start <= tick < start + n]
                for i in live:
                    if tick == plan[i][0]:
                        strat.create_session(reqs[i])
                pieces = {
                    reqs[i].request_id: enc[i][:, (tick - plan[i][0]) * chunk :][:, :chunk]
                    for i in live
                }
                strat.decode_streaming_batch([reqs[i] for i in live], pieces)
                ending = [i for i in live if tick == sum(plan[i]) - 1]
                for i, out in zip(ending, strat.finalize_batch([reqs[i] for i in ending])):
                    finals[i] = out
                    rows_used.add(strat._sessions[reqs[i].request_id].slot)
                    strat.free_session(reqs[i])
            alone = self._strategy(model, beam=k, max_sym=1)
            for i, e in enumerate(enc):
                want = alone.decode_offline(e, torch.tensor([e.size(1)], device="cuda"))[0]
                assert finals[i].tokens == want.tokens, f"stream {i} tokens"
                assert finals[i].scores == want.scores, f"stream {i} scores"
        assert strat._beam_slots is not None and strat._beam_slots.live == 0
        assert len(rows_used) < len(plan)  # finished streams' rows were handed on
        if path == "graphs":
            assert strat._beam_graphs is not None
            assert strat._beam_graphs.stats()["fallbacks"] == 0
        else:
            assert strat._beam_graphs is None and strat.fused_stats["fallbacks"] == 0
            # A launch per tick, two on ticks split by chunk length.
            assert strat.fused_stats["hits"] > max(start + n for start, n in plan)

    def test_prewarm_captures_bucketed_widths_only(self):
        """Every cohort width up to 64 is served by seven captures (1, 2, ..., 64).

        Exact widths were 64 keys against a 48-capture budget: prewarm stopped
        capturing at 48, and every tick with a wider cohort ran the eager loop.
        """
        from helpers.transducer import JOINER_DIM, exact_transducer, integer_frames

        model = exact_transducer(torch.bfloat16, blank_bias=8.0)
        model.encoder.output_size = JOINER_DIM
        strat = self._frame_loop(self._strategy(model, beam=4, max_sym=1, graphs=True))
        with torch.no_grad():
            strat.prewarm_streaming(list(range(1, 65)), frames=16)
            cache = strat._beam_graphs
            assert cache is not None and cache.num_captured == 7
            for B in (3, 37, 64):
                reqs = [SimpleNamespace(request_id=f"w{B}-{b}") for b in range(B)]
                enc = integer_frames(B, 16, torch.bfloat16, seed=B)
                strat.decode_streaming_batch(
                    reqs, {r.request_id: enc[b : b + 1] for b, r in enumerate(reqs)}
                )
        assert cache.num_captured == 7 and cache.stats()["fallbacks"] == 0

    # -- the fused beam kernel ---------------------------------------------

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    @pytest.mark.parametrize("beam", [2, 3, 4, 8])
    def test_the_kernel_decodes_what_the_frame_loop_does(self, dtype, beam):
        """Offline, one launch per batch against the replayed frame loop: the
        same n-best and scores, on data where every sum is exact (and the
        loop's projections exact, see ``helpers.transducer.exact_projections``)."""
        from helpers.transducer import exact_projections, exact_transducer, integer_frames

        model = exact_transducer(dtype, blank_bias=8.0, seed=beam)
        enc = integer_frames(6, 37, dtype, seed=beam)
        lengths = torch.tensor([37, 30, 1, 0, 22, 37], device="cuda")
        kernel = self._strategy(model, beam=beam, max_sym=1, graphs=True)
        loop = self._frame_loop(self._strategy(model, beam=beam, max_sym=1, graphs=True))
        with torch.no_grad():
            got = kernel.decode_offline(enc, lengths)
            with exact_projections(model):
                want = loop.decode_offline(enc, lengths)
        assert kernel.fused_stats == {"hits": 1, "fallbacks": 0, "overflows": 0}
        assert kernel._beam_graphs is None
        assert [o.tokens for o in got] == [o.tokens for o in want]
        assert [o.scores for o in got] == [o.scores for o in want]

    def test_prewarm_with_the_kernel_captures_nothing(self):
        """A width the kernel serves needs no graph: prewarm only loads it, and
        every cohort width then decodes through it."""
        from helpers.transducer import JOINER_DIM, exact_transducer, integer_frames

        model = exact_transducer(torch.bfloat16, blank_bias=8.0)
        model.encoder.output_size = JOINER_DIM
        strat = self._strategy(model, beam=4, max_sym=1, graphs=True)
        with torch.no_grad():
            strat.prewarm_streaming(list(range(1, 65)), frames=16)
            assert strat._beam_graphs is None and strat.fused_stats["hits"] == 7
            for B in (3, 37):
                reqs = [SimpleNamespace(request_id=f"w{B}-{b}") for b in range(B)]
                enc = integer_frames(B, 16, torch.bfloat16, seed=B)
                strat.decode_streaming_batch(
                    reqs, {r.request_id: enc[b : b + 1] for b, r in enumerate(reqs)}
                )
        assert strat._beam_graphs is None
        assert strat.fused_stats == {"hits": 9, "fallbacks": 0, "overflows": 0}

    def test_a_beam_past_the_kernel_runs_the_frame_loop(self):
        """Beam 9 is past the kernel's register-resident rows: counted as a
        fallback, served by the replayed loop, and the same search."""
        from helpers.transducer import exact_transducer, integer_frames

        model = exact_transducer(torch.bfloat16, blank_bias=8.0, seed=4)
        enc = integer_frames(3, 20, torch.bfloat16, seed=4)
        lengths = torch.tensor([20, 13, 20], device="cuda")
        wide = self._strategy(model, beam=9, max_sym=1, graphs=True)
        eager = self._frame_loop(self._strategy(model, beam=9, max_sym=1))
        with torch.no_grad():
            got = wide.decode_offline(enc, lengths)
            want = eager.decode_offline(enc, lengths)
        assert wide.fused_stats["fallbacks"] == 1 and wide.fused_stats["hits"] == 0
        assert wide._beam_graphs is not None and wide._beam_graphs.stats()["hits"] == 1
        assert [o.tokens for o in got] == [o.tokens for o in want]


# --------------------------------------------------------------------------- #
# Predictor conv group size
# --------------------------------------------------------------------------- #


class TestPredictorConvGroupSize:
    """icefall's stateless predictor conv is grouped, not depthwise.

    ``nn.Conv1d(C, C, context_size, groups=C // group_size)``: group size 1 in the
    old ``pruned_transducer_stateless2/3/5`` recipes, **4** in every Zipformer one
    (``zipformer``, ``pruned_transducer_stateless7``).  Modelling it as fully
    depthwise made every real icefall release fail to load on that one tensor —
    4x the parameters, so no permute recovers it — which is why the size is
    carried in the config and read off the checkpoint rather than assumed.
    """

    @pytest.mark.parametrize("group_size", [1, 2, 4])
    def test_matches_icefall_grouped_conv1d(self, group_size):
        """The whole predictor, against icefall ``Decoder.forward`` verbatim.

        Compared with a tolerance rather than ``torch.equal`` on purpose: this is
        ``F.conv2d(groups=...)`` against ``F.conv1d(groups=...)``, two different
        algorithm choices, and their summation order need not agree.  Measured on
        this box, group sizes 1 and 4 come out bit-identical while 2 differs by
        2.4e-07 on 6 of 80 elements — so exactness here is incidental to the
        algorithm torch picks and is not the contract worth pinning.
        """
        import torch.nn.functional as F

        torch.manual_seed(0)
        vocab, dim, ctx = 32, 16, 2
        dec = StatelessDecoder(vocab, dim, context_size=ctx, conv_group_size=group_size).eval()
        # An icefall-layout weight for this group size, loaded through the hook.
        w_ice = torch.randn(dim, group_size, ctx)
        sd = dict(dec.state_dict())
        sd["conv.weight"] = w_ice
        dec.load_state_dict(sd)

        y = torch.randint(0, vocab, (5, ctx))
        with torch.inference_mode():
            got = dec(y)
            emb = F.embedding(y, dec.embedding.weight, padding_idx=0).permute(0, 2, 1)
            ref = F.conv1d(emb, w_ice, groups=dim // group_size).permute(0, 2, 1)
            ref = F.relu(ref)[:, -1, :]
        torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)

    def test_group_size_one_is_still_the_depthwise_layer(self):
        """The default must not change which operator the old configs get."""
        from oasr.layers import Conv2d, DepthwiseConv1d

        assert isinstance(StatelessDecoder(8, 16, context_size=2).conv, DepthwiseConv1d)
        assert isinstance(
            StatelessDecoder(8, 16, context_size=2, conv_group_size=4).conv,
            Conv2d,
        )

    def test_native_state_dict_round_trips_without_re_permuting(self):
        """The hook is gated on the 3-D icefall layout, not applied blindly.

        A native OASR checkpoint already holds the 4-D KRSC weight; re-permuting
        it on load would corrupt a round trip that looks successful.
        """
        torch.manual_seed(0)
        dec = StatelessDecoder(32, 16, context_size=2, conv_group_size=4).eval()
        reloaded = StatelessDecoder(32, 16, context_size=2, conv_group_size=4).eval()
        reloaded.load_state_dict(dec.state_dict())
        for k, v in dec.state_dict().items():
            assert torch.equal(v, reloaded.state_dict()[k]), k

    def test_bad_group_size_rejected(self):
        with pytest.raises(ValueError, match="divide decoder_dim"):
            StatelessDecoder(8, 12, context_size=2, conv_group_size=5)


# --------------------------------------------------------------------------- #
# The window before the first label
# --------------------------------------------------------------------------- #


class TestStartWindow:
    """The predictor starts from icefall's window, not from ``context_size`` blanks.

    icefall trains on ``[blank] + y`` with the embeddings left-padded by
    ``context_size - 1`` zero vectors, and decodes from ``[-1] * (context_size -
    1) + [blank]``, where a negative label embeds to zero.  A window of blanks
    puts blank's row where training had zeros.  That changes the first
    prediction wherever the row is nonzero, and a Zipformer predictor declares no
    ``padding_idx``, so its blank row is learned.
    """

    DIM = 16

    def _decoder(self, context, group, blank):
        torch.manual_seed(0)
        dec = StatelessDecoder(
            32, self.DIM, blank_id=blank, context_size=context, conv_group_size=group
        ).eval()
        w_ice = torch.randn(self.DIM, group, context)  # icefall's Conv1d layout
        sd = dict(dec.state_dict())
        sd["conv.weight"] = w_ice
        dec.load_state_dict(sd)
        return dec, w_ice

    @pytest.mark.parametrize("context", [1, 2, 3])
    @pytest.mark.parametrize("blank", [0, 5])
    def test_init_state_is_icefalls_start_window(self, context, blank):
        state = StatelessDecoder(32, 16, blank_id=blank, context_size=context).init_state(
            3, torch.device("cpu")
        )
        assert state.dtype == torch.long
        assert state.tolist() == [[-1] * (context - 1) + [blank]] * 3

    @pytest.mark.parametrize("context,group", [(2, 1), (2, 4), (3, 4)])
    @pytest.mark.parametrize("blank", [0, 5])
    def test_first_prediction_is_the_one_training_saw(self, context, group, blank):
        """icefall's ``Decoder.forward(need_pad=True)`` at the first position.

        The control at the end is what makes this a test of the start window:
        the blank-filled window this replaced gives a different prediction here.
        """
        import torch.nn.functional as F

        dec, w_ice = self._decoder(context, group, blank)
        assert dec.embedding.weight[blank].abs().max() > 0  # a learned blank row
        with torch.inference_mode():
            got = dec(dec.init_state(1, torch.device("cpu")))
            e = F.embedding(torch.tensor([[blank]]), dec.embedding.weight).permute(0, 2, 1)
            e = F.pad(e, (context - 1, 0))  # zeros, padded *after* the embedding
            e = F.conv1d(e, w_ice, groups=self.DIM // group)
            ref = F.relu(e.permute(0, 2, 1))[:, -1, :]
            blanks = dec(torch.full((1, context), blank))
        torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)
        assert not torch.allclose(blanks, ref, rtol=1e-3, atol=1e-3)

    def test_a_negative_label_embeds_to_zero_wherever_it_sits(self):
        """Not only at the front: the fused kernels zero any negative slot too."""
        dec, _ = self._decoder(3, 4, 0)
        with torch.no_grad():
            zeroed = dec(torch.tensor([[7, -1, 9]]))
            dec.embedding.weight[0].zero_()  # now label 0 embeds to zero as well
            assert torch.equal(zeroed, dec(torch.tensor([[7, 0, 9]])))


# --------------------------------------------------------------------------- #
# Real icefall checkpoint
# --------------------------------------------------------------------------- #


@pytest.mark.requires_assets("TRANSDUCER_CKPT")
class TestRealIcefallTransducer:
    """The architecture's first real weights — see `.artifacts/known_issues.md` §3.

    Everything else in this file runs on random weights, which structurally
    cannot catch a converter that mis-reads a real export (the ``audio_scale``
    class of bug) or a predictor whose operator is wrong.
    """

    @pytest.fixture(scope="class")
    def bundle(self):
        import assets

        from oasr.models.registry import load_checkpoint_bundle

        return load_checkpoint_bundle(assets.require("TRANSDUCER_CKPT"), architecture="transducer")

    def test_config_is_inferred_from_the_weights(self, bundle):
        _, b = bundle
        cfg = b.model_config
        assert (cfg.vocab_size, cfg.decoder_dim, cfg.joiner_dim, cfg.context_size) == (
            500,
            512,
            512,
            2,
        )
        # The field this checkpoint exists to pin: read, not assumed.
        assert cfg.decoder_conv_group_size == 4
        assert cfg.encoder_type == "zipformer"
        assert cfg.encoder.num_encoder_layers == (2, 2, 3, 4, 3, 2)
        assert cfg.encoder.encoder_dim == (192, 256, 384, 512, 384, 256)

    def test_every_weight_loads(self, bundle):
        from oasr.models.registry import instantiate_from_bundle

        arch, b = bundle
        _, _, report = instantiate_from_bundle(arch, b)
        assert not report.missing
        # Only the pruned-RNNT training heads are dropped.
        assert {k.split(".")[0] for k in report.dropped} == {"simple_am_proj", "simple_lm_proj"}

    def test_predictor_matches_icefall_verbatim(self, bundle):
        """Bit-exact against ``icefall/.../decoder.py::Decoder.forward``.

        The grouping convention is the thing at risk: get it wrong and decoding
        degrades quietly instead of failing, because the shapes still line up.
        Observed bit-identical with these weights, but asserted with a tolerance —
        the two sides are different conv algorithms, so summation order is not
        contractual (see ``test_matches_icefall_grouped_conv1d``).
        """
        import torch.nn.functional as F

        from oasr.models.registry import instantiate_from_bundle

        arch, b = bundle
        model, cfg, _ = instantiate_from_bundle(arch, b)
        model.eval()
        w_ice = b.state_dict["decoder.conv.weight"]
        emb_w = b.state_dict["decoder.embedding.weight"]
        assert tuple(w_ice.shape) == (512, 4, 2)  # as shipped, before the hook

        torch.manual_seed(0)
        y = torch.randint(0, cfg.vocab_size, (7, cfg.context_size))
        with torch.inference_mode():
            got = model.decoder(y)
            e = F.embedding(y, emb_w, padding_idx=0).permute(0, 2, 1)
            e = F.conv1d(e, w_ice, groups=cfg.decoder_dim // cfg.decoder_conv_group_size)
            ref = F.relu(e.permute(0, 2, 1))[:, -1, :]
        torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-6)

    @pytest.mark.requires_assets("STREAMING_ZIPFORMER_CKPT")
    def test_start_window_matches_icefalls_own_decoder(self, bundle):
        """The first prediction, against icefall's ``Decoder`` code itself.

        The streaming release's TorchScript export carries that code
        (``embedding(y.clamp(min=0)) * (y >= 0)``, then the window convolution).
        Its weights are swapped for this checkpoint's: the streaming release's
        blank row happens to be exactly zero, where the start window cannot
        matter, while this one's is not.  Observed bit-identical; asserted with
        a tolerance, as the other predictor checks are.
        """
        import os

        import assets

        from oasr.models.registry import instantiate_from_bundle

        arch, b = bundle
        model, cfg, _ = instantiate_from_bundle(arch, b)
        model.eval()
        emb_w = b.state_dict["decoder.embedding.weight"]
        assert emb_w[cfg.blank_id].abs().max() > 0
        export = os.path.join(
            assets.require("STREAMING_ZIPFORMER_CKPT"), "exp", "jit_script_chunk_16_left_128.pt"
        )
        icefall = torch.jit.load(export, map_location="cpu").decoder.eval()
        with torch.no_grad():
            icefall.embedding.weight.copy_(emb_w)
            icefall.conv.weight.copy_(b.state_dict["decoder.conv.weight"])

        start = [-1] * (cfg.context_size - 1) + [cfg.blank_id]
        with torch.inference_mode():
            got = model.decoder(model.decoder.init_state(1, torch.device("cpu")))
            want = icefall(torch.tensor([start]), need_pad=False)[:, -1, :]
            blanks = model.decoder(torch.full((1, cfg.context_size), cfg.blank_id))
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
        # The window this replaced: about 44% off in norm on these weights.
        assert (blanks - want).norm() > 0.3 * want.norm()

    @pytest.mark.slow
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
    def test_engine_transcribes_real_audio_and_beam1_is_greedy(self):
        """Also the gate that ``beam_size=1`` really is the greedy path.

        Pinned on real weights because a random-weight model emits near-uniform
        logits, where any tie-break ordering looks correct.
        """
        import assets
        import torchaudio

        from oasr.engine import ASREngine, EngineConfig

        ckpt = assets.require("TRANSDUCER_CKPT")
        wavs = assets.require_wavs(2)
        audios = [torchaudio.load(w)[0].squeeze(0) for w in wavs]

        def run(**opts):
            eng = ASREngine(
                EngineConfig(
                    ckpt_dir=ckpt,
                    architecture="transducer",
                    service_mode="offline",
                    dtype=torch.float16,
                    max_batch_size=2,
                    decode_options=opts,
                )
            )
            try:
                return eng.transcribe_offline(list(audios))
            finally:
                del eng
                torch.cuda.empty_cache()

        greedy = run()
        assert "printing in the only sense with which we are at present concerned" in (
            greedy[0].lower()
        )
        assert "in being comparatively modern" in greedy[1].lower()
        assert run(beam_size=1) == greedy


class TestPredictorStepGraph:
    """CUDA-graph capture of the predictor step (``oasr.engine.predictor_graph``).

    The step is nine launches for tens of microseconds of GPU work, so capturing
    it is worth ~1.3x on an offline Nemotron decode.  What has to be true is that
    it changes *nothing*: the captured graph runs the same kernels in the same
    order, so state, projections and transcripts must be bit-identical to the
    eager path.  Every test here is an equality, not a tolerance.
    """

    @staticmethod
    def _recurrent_model(vocab=24, enc_dim=16, hidden=32, layers=2, blank=0):
        """A tiny transducer whose predictor carries recurrent state."""
        from oasr.models.nemotron.predictor import NemotronRnntJoint, NemotronRnntPredictor

        torch.manual_seed(7)
        decoder = NemotronRnntPredictor(
            vocab_size=vocab, hidden_size=hidden, num_layers=layers, blank_id=blank
        )
        joiner = NemotronRnntJoint(enc_dim, hidden, vocab)
        return TransducerModel(nn.Identity(), decoder, joiner, blank_id=blank).eval()

    def _strategy(self, model, graphs, max_sym=3, loop_graphs=True):
        """``graphs`` gates capture at all; ``loop_graphs`` picks which capture
        serves a ``track=False`` loop — whole blocks of iterations
        (``oasr.engine.greedy_graph``) or only the predictor step, which is
        what the eager loop falls back to and what this class is named for."""
        cfg = SimpleNamespace(
            device="cuda",
            transducer_max_sym_per_frame=max_sym,
            partial_decode_interval=1,
            use_cuda_graphs=True,
            use_transducer_cuda_graphs=graphs,
            decode_options={"loop_graphs": loop_graphs},
        )
        detok = SimpleNamespace(
            detokenize=lambda ids: " ".join(map(str, ids)),
            new_state=lambda: {"ids": [], "text": ""},
            detokenize_incremental=lambda n, st: "",
        )
        return TransducerDecodeStrategy(cfg, detok, model)

    # -- contract, no CUDA needed ---------------------------------------

    def test_capturable_only_accepts_a_flat_cuda_tensor_state(self):
        from oasr.engine.predictor_graph import PredictorStepGraphCache as C

        assert not C.capturable(None)
        assert not C.capturable(())
        assert not C.capturable(torch.zeros(2))  # a bare tensor is not a state tuple
        assert not C.capturable((torch.zeros(2),))  # CPU
        assert not C.capturable(("x",))
        if torch.cuda.is_available():
            assert C.capturable((torch.zeros(2, device="cuda"),))
            assert not C.capturable((torch.zeros(2, device="cuda"), torch.zeros(2)))

    def test_detach_copies_every_tensor(self):
        from oasr.engine.predictor_graph import PredictorStepGraphCache as C

        src = (torch.zeros(2), torch.ones(3))
        out = C.detach(src)
        assert all(a is not b for a, b in zip(src, out))
        assert all(torch.equal(a, b) for a, b in zip(src, out))
        # A state shape it does not understand is handed back untouched.
        assert C.detach("opaque") == "opaque"

    # -- the graph reproduces the eager step exactly ---------------------

    @pytest.mark.cuda
    def test_graph_step_is_bit_identical_over_many_steps(self, device):
        """Replay must equal ``advance`` + ``decoder_proj``, step after step.

        Run the two arms forward together for several steps.  A single step could
        pass while the write-back into the graph's own input buffers is wrong; a
        chain cannot, because the second step would read the wrong state.
        """
        from oasr.engine.predictor_graph import PredictorStepGraphCache

        model = self._recurrent_model().to(device)
        decoder, joiner = model.decoder, model.joiner
        B = 4
        cache = PredictorStepGraphCache(decoder, joiner)
        with torch.inference_mode():
            eager = decoder.init_state(B, device)
            graphed = tuple(t.clone() for t in eager)
            for step in range(6):
                tok = torch.arange(B, device=device, dtype=torch.long) + step + 1
                emit = torch.tensor([True, False, True, True], device=device)
                eager = decoder.advance(eager, tok, emit)
                eager_proj = joiner.decoder_proj(decoder.predict(eager))
                got = cache.step(graphed, tok, emit)
                assert got is not None, "capture declined on a capturable state"
                graphed, proj = got
                for i, (a, b) in enumerate(zip(eager, graphed)):
                    assert torch.equal(a, b), f"state[{i}] diverged at step {step}"
                assert torch.equal(eager_proj, proj), f"projection diverged at step {step}"
                # Keep the eager arm's own copy: the graph's is about to be reused.
                graphed = cache.detach(graphed)
        assert cache.num_captured == 1

    @pytest.mark.cuda
    def test_steady_state_needs_no_input_copy(self, device):
        """Handing the graph's own state back must hit the copy-free path."""
        from oasr.engine.predictor_graph import PredictorStepGraphCache

        model = self._recurrent_model().to(device)
        cache = PredictorStepGraphCache(model.decoder, model.joiner)
        B = 2
        with torch.inference_mode():
            state = model.decoder.init_state(B, device)
            tok = torch.zeros(B, dtype=torch.long, device=device)
            emit = torch.ones(B, dtype=torch.bool, device=device)
            state, _ = cache.step(state, tok, emit)
            again, _ = cache.step(state, tok, emit)
        assert all(
            a is b for a, b in zip(state, again)
        ), "the cache must return its own buffers so the next call skips the copy"

    @pytest.mark.cuda
    def test_capture_budget_declines_rather_than_growing(self, device):
        from oasr.engine.predictor_graph import PredictorStepGraphCache

        model = self._recurrent_model().to(device)
        cache = PredictorStepGraphCache(model.decoder, model.joiner, max_captures=1)
        with torch.inference_mode():
            for B, expect in ((2, True), (3, False)):
                state = model.decoder.init_state(B, device)
                tok = torch.zeros(B, dtype=torch.long, device=device)
                emit = torch.ones(B, dtype=torch.bool, device=device)
                got = cache.step(state, tok, emit)
                assert (got is not None) is expect, f"B={B}"
        assert cache.num_captured == 1

    @pytest.mark.cuda
    def test_a_failed_capture_is_not_retried(self, device, monkeypatch):
        """A capture costs a warm-up forward, so a failure must be remembered."""
        from oasr.engine import predictor_graph as pg

        model = self._recurrent_model().to(device)
        cache = pg.PredictorStepGraphCache(model.decoder, model.joiner)
        calls = []

        def boom(*a, **k):
            calls.append(1)
            raise RuntimeError("nope")

        monkeypatch.setattr(model.decoder, "advance", boom)
        with torch.inference_mode():
            # Built by hand, not via ``init_state`` — that calls ``_step``, and
            # the patched ``advance`` is what has to be the thing that fails.
            state = (
                torch.zeros(2, 32, device=device),
                torch.zeros(2, 2, 32, device=device),
                torch.zeros(2, 2, 32, device=device),
            )
            tok = torch.zeros(2, dtype=torch.long, device=device)
            emit = torch.ones(2, dtype=torch.bool, device=device)
            assert cache.step(state, tok, emit) is None
            n = len(calls)
            assert cache.step(state, tok, emit) is None
        assert len(calls) == n, "a remembered failure must not pay for another warm-up"

    # -- a capture that runs out of memory -------------------------------

    @staticmethod
    def _watch_resets(cache):
        """Count ``graph.reset()`` on every graph ``cache`` holds now."""
        resets = []

        class _Graph:
            def __init__(self, graph):
                self._graph = graph

            def reset(self):
                resets.append(self._graph)
                self._graph.reset()

            def __getattr__(self, name):
                return getattr(self._graph, name)

        for captured in cache._captured.values():
            captured.graph = _Graph(captured.graph)
        return resets

    @staticmethod
    def _out_of_memory(monkeypatch, module):
        """Make the next capture in ``module`` run out of memory as it opens."""

        def refuse():
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

        monkeypatch.setattr(module, "capture_guard", refuse)

    @pytest.mark.cuda
    def test_a_predictor_capture_out_of_memory_frees_the_graphs_it_held(self, device, monkeypatch):
        """A cache that is off never replays, so the graphs it keeps only cost
        memory.  The decoder caches released theirs; this one, the greedy loop's
        and the beam's kept every graph for the life of the process."""
        from oasr.engine import predictor_graph as pg

        model = self._recurrent_model().to(device)
        cache = pg.PredictorStepGraphCache(model.decoder, model.joiner)

        def step(B):
            state = model.decoder.init_state(B, device)
            tok = torch.zeros(B, dtype=torch.long, device=device)
            emit = torch.ones(B, dtype=torch.bool, device=device)
            return cache.step(state, tok, emit)

        with torch.inference_mode():
            assert step(2) is not None and cache.num_captured == 1
            resets = self._watch_resets(cache)
            self._out_of_memory(monkeypatch, pg)
            assert step(3) is None
            assert cache.disabled and cache.fallback_disabled == 1
            assert cache.num_captured == 0 and len(resets) == 1
            # Off for good: the shape it had captured is not replayed either.
            assert step(2) is None

    @pytest.mark.cuda
    def test_a_greedy_loop_capture_out_of_memory_frees_the_graphs_it_held(
        self, device, monkeypatch
    ):
        from oasr.engine import greedy_graph as gg

        model = self._recurrent_model().to(device)
        strat = self._strategy(model, graphs=True, loop_graphs=True)

        def decode(batch):
            enc = torch.randn(batch, 9, 16, device=device)
            lengths = torch.full((batch,), 9, dtype=torch.long, device=device)
            state, proj = strat._init_state(batch, device)
            return strat._greedy_loop(enc, lengths, state, proj)[0]

        with torch.inference_mode():
            decode(2)
            cache = strat._loop_graphs
            assert cache is not None and cache.num_captured == 1
            resets = self._watch_resets(cache)
            self._out_of_memory(monkeypatch, gg)
            hyps = decode(3)  # the capture fails; the eager loop answers
            assert len(hyps) == 3
            assert cache.disabled and cache.stats()["fallback_disabled"] == 1
            assert cache.num_captured == 0 and len(resets) == 1
            hits = cache.stats()["hits"]
            decode(2)
            assert cache.stats()["hits"] == hits, "a disabled cache replayed"

    # -- end to end through the greedy loop ------------------------------

    @pytest.mark.cuda
    @pytest.mark.parametrize("batch", [1, 3])
    def test_offline_decode_matches_the_eager_path(self, device, batch):
        model = self._recurrent_model().to(device)
        torch.manual_seed(11)
        enc = torch.randn(batch, 9, 16, device=device)
        lengths = torch.full((batch,), 9, dtype=torch.long, device=device)
        off = self._strategy(model, graphs=False)
        on = self._strategy(model, graphs=True, loop_graphs=False)
        with torch.inference_mode():
            s0, p0 = off._init_state(batch, device)
            a = off._greedy_loop(enc, lengths, s0, p0)[0]
            s1, p1 = on._init_state(batch, device)
            b = on._greedy_loop(enc, lengths, s1, p1)[0]
        assert a == b
        assert on._pred_graphs is not None and on._pred_graphs.num_captured >= 1

    @pytest.mark.cuda
    @pytest.mark.parametrize("batch,frames,max_sym", [(1, 9, 3), (3, 9, 1), (5, 70, 3)])
    def test_offline_loop_graph_is_bit_identical_to_the_eager_loop(
        self, device, batch, frames, max_sym
    ):
        """The whole-loop replay is the eager iteration op for op, so everything
        it returns — hypotheses, predictor state, projection — must be *equal*.

        Ragged lengths put rows past their end while others still decode, so
        inactive rows read the static frame buffer's padding; ``frames=70``
        crosses the smallest capacity rung (64), so the buffer is wider than the
        utterance.  Both are inert by construction, and this is what says so.
        """
        model = self._recurrent_model().to(device)
        torch.manual_seed(17)
        enc = torch.randn(batch, frames, 16, device=device)
        lengths = torch.tensor(
            [frames - (3 * i) % max(1, frames // 2) for i in range(batch)],
            dtype=torch.long,
            device=device,
        )
        off = self._strategy(model, graphs=False, max_sym=max_sym)
        on = self._strategy(model, graphs=True, max_sym=max_sym, loop_graphs=True)
        with torch.inference_mode():
            s0, p0 = off._init_state(batch, device)
            ha, _, sa, pa = off._greedy_loop(enc, lengths, s0, p0)
            s1, p1 = on._init_state(batch, device)
            hb, _, sb, pb = on._greedy_loop(enc, lengths, s1, p1)
        assert on._loop_graphs is not None and on._loop_graphs.stats()["hits"] == 1
        assert ha == hb
        for i, (x, y) in enumerate(zip(sa, sb)):
            assert torch.equal(x, y), f"state[{i}] diverged"
        assert torch.equal(pa, pb)

    @pytest.mark.cuda
    def test_loop_graph_leaves_word_timings_to_the_eager_loop(self, device):
        """``track=True`` gates its snapshot per iteration on the host, which a
        replay cannot do; it must take the eager loop, and say so by not hitting."""
        model = self._recurrent_model().to(device)
        enc = torch.randn(2, 9, 16, device=device)
        lengths = torch.full((2,), 9, dtype=torch.long, device=device)
        strat = self._strategy(model, graphs=True, loop_graphs=True)
        with torch.inference_mode():
            s, p = strat._init_state(2, device)
            strat._greedy_loop(enc, lengths, s, p, track=True)
        assert strat._loop_graphs is None or strat._loop_graphs.stats()["hits"] == 0

    @pytest.mark.cuda
    def test_the_loop_syncs_per_iteration_only_for_word_timings(self, device):
        """``bool(emit.any())`` is a host sync inside the per-frame loop.

        Dropping it lets the loop run fully async: the predictor step is masked by
        ``emit`` either way, so a no-emission iteration mutates nothing — it only
        costs one more ``(B,)`` snapshot in ``emitted``, ~1.1 us per entry at the
        single readback after the loop, against a sync that makes the host wait
        out everything the iteration queued.  Worth 1.04-1.17x on nemotron.

        It is kept for word timings, where the per-step snapshot adds four eager
        launches (clone, gather, vocab-wide logsumexp, exp) to *every* iteration
        instead of to the emitting ones, and at batch 8 that costs more than the
        sync saves (0.995x).

        Counted, not timed: ``bool(tensor)`` goes through ``Tensor.__bool__``, so
        the number of per-iteration syncs is observable exactly.  The loop keeps
        one *other* sync — the termination check, once per
        ``_TERMINATION_CHECK_STRIDE`` iterations — so the assertion is that the
        no-timing path is bounded by that, not that it is zero.
        """
        from oasr.engine.decode import transducer as td_mod

        model = self._recurrent_model().to(device)
        strat = self._strategy(model, graphs=False, max_sym=3)
        B, T = 4, 12
        torch.manual_seed(11)
        enc = torch.randn(B, T, 16, device=device)
        lengths = torch.full((B,), T, dtype=torch.long, device=device)

        counter = {"n": 0}
        real_bool = torch.Tensor.__bool__

        def counting_bool(self):
            counter["n"] += 1
            return real_bool(self)

        def count(track):
            counter["n"] = 0
            state, proj = strat._init_state(B, device)
            torch.Tensor.__bool__ = counting_bool
            try:
                with torch.inference_mode():
                    hyps = strat._greedy_loop(enc, lengths, state, proj, track=track)[0]
            finally:
                torch.Tensor.__bool__ = real_bool
            return counter["n"], hyps

        n_plain, hyps_plain = count(False)
        n_timed, hyps_timed = count(True)

        # Same tokens either way: the two paths differ only in when the host looks.
        assert hyps_plain == hyps_timed

        stride = td_mod._TERMINATION_CHECK_STRIDE
        max_steps = T * (3 + 1) + B + 1
        budget = max_steps // stride + 4  # termination checks, plus slack
        assert n_plain <= budget, (
            f"the no-word-timing path made {n_plain} host syncs for at most "
            f"{max_steps} iterations; only the termination check (every {stride}) "
            f"should sync, so at most ~{budget}"
        )
        # And the word-timing path still branches per iteration, so it syncs more.
        assert n_timed > n_plain, (
            f"word-timing path made {n_timed} syncs vs {n_plain} without — the "
            "per-iteration branch it needs is gone"
        )

    @pytest.mark.cuda
    @pytest.mark.parametrize("loop_graphs", [False, True], ids=["step_graph", "loop_graph"])
    def test_two_session_groups_in_one_tick_do_not_share_graph_state(self, device, loop_graphs):
        """The state a group keeps must survive *another* group's replay.

        Streams are grouped by chunk length, so one tick can run
        ``_greedy_loop`` several times.  It hands back the graph's own buffers,
        and the streaming path stores per-session state sliced out with
        ``unstack_states`` — which for a recurrent predictor returns *views*.  So
        group A stores views, group B replays the same graph, and group A's
        stored state is now group B's.

        The single-group case cannot show this: ``stack_states`` copies, and it
        runs before the next replay.  Two groups per tick is what opens the
        window, which is why this keeps A's rows *unrestacked* across B's call.

        The assertion is on the **state tensors**, not on the transcript: a tiny
        randomly-initialised model's argmax barely depends on the predictor, so
        comparing hypotheses lets the corruption through.  Revert the ``detach``
        in ``_greedy_loop`` and this fails on the first tick.
        """
        model = self._recurrent_model().to(device)
        torch.manual_seed(13)
        a_chunks = [torch.randn(2, 5, 16, device=device) for _ in range(3)]
        b_chunks = [torch.randn(2, 5, 16, device=device) * 3 for _ in range(3)]
        lengths = torch.full((2,), 5, dtype=torch.long, device=device)

        def rollout(graphs):
            strat = self._strategy(model, graphs=graphs, loop_graphs=loop_graphs)
            with torch.inference_mode():
                sa, pa = strat._init_state(2, device)
                sb, pb = strat._init_state(2, device)
                trace = []
                for ca, cb in zip(a_chunks, b_chunks):
                    ha, _, sa, pa = strat._greedy_loop(ca, lengths, sa, pa)
                    # What the streaming path stores: per-session rows.
                    rows_a = model.decoder.unstack_states(sa)
                    proj_a = [pa[i : i + 1] for i in range(2)]
                    # ...and then another group runs in the same tick.
                    hb, _, sb, pb = strat._greedy_loop(cb, lengths, sb, pb)
                    # ...and only now does A restack what it stored.
                    sa = model.decoder.stack_states(rows_a)
                    pa = torch.cat(proj_a, dim=0)
                    trace.append(
                        (
                            [list(h) for h in ha],
                            [list(h) for h in hb],
                            [t.clone() for t in sa],
                            pa.clone(),
                        )
                    )
                return trace

        eager, graphed = rollout(False), rollout(True)
        for tick, (e, g) in enumerate(zip(eager, graphed)):
            assert e[0] == g[0], f"tick {tick}: group A hypotheses diverged"
            assert e[1] == g[1], f"tick {tick}: group B hypotheses diverged"
            for i, (x, y) in enumerate(zip(e[2], g[2])):
                assert torch.equal(x, y), f"tick {tick}: group A state[{i}] diverged"
            assert torch.equal(e[3], g[3]), f"tick {tick}: group A projection diverged"
