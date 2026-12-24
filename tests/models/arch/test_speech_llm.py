# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Speech-LLM (Qwen2-Audio) tests: converter, tokenizer, parity, strategy, engine.

Checkpoint-dependent tests use the tiny random fixture at ``SPEECH_LLM_TINY``
(real Qwen2-Audio tokenizer + 2+2-layer random weights, built by the Phase 4
fixture script; HF reference outputs under ``oasr_ref/ref.pt``) and skip when
absent.  ``TestRealCheckpoint`` additionally needs the full
Qwen2-Audio-7B-Instruct snapshot at ``SPEECH_LLM_CKPT``.
"""

import os

import assets
import pytest
import torch
from conftest import assert_native_weights_round_trip

# Declared once in tests/assets.py; the markers below gate through the same
# path, so --strict-assets can turn "fixture absent" into a failure.
SPEECH_LLM_TINY = assets.declared("SPEECH_LLM_TINY")
SPEECH_LLM_CKPT = assets.declared("SPEECH_LLM_CKPT")
WAV_DIR = assets.declared("WAV_DIR")

needs_tiny = pytest.mark.requires_assets("SPEECH_LLM_TINY")
needs_tiny_ref = pytest.mark.requires_assets("SPEECH_LLM_TINY", "SPEECH_LLM_TINY_REF")
needs_real = pytest.mark.requires_assets("SPEECH_LLM_CKPT")


# ---------------------------------------------------------------------------
# Config / registry seams (no checkpoint)
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_match_qwen2_audio_7b(self):
        from oasr.models.speech_llm import SpeechLlmModelConfig

        cfg = SpeechLlmModelConfig()
        assert cfg.model_type == "speech_llm"
        assert (cfg.audio_d_model, cfg.audio_encoder_layers, cfg.audio_num_mel_bins) == (
            1280,
            32,
            128,
        )
        assert cfg.audio_head_dim == 64
        assert cfg.eos_token_ids == [151643, 151645]
        assert "{prompt}" in cfg.prompt_suffix

    def test_from_dict_round_trip(self):
        import dataclasses

        from oasr.models.speech_llm import SpeechLlmModelConfig

        cfg = SpeechLlmModelConfig(vocab_size=1234, text_num_key_value_heads=4)
        d = dataclasses.asdict(cfg)
        cfg2 = SpeechLlmModelConfig.from_dict(d)
        assert cfg2 == cfg

    def test_the_default_user_turn_asks_for_a_transcript(self):
        """The template is the Instruct checkpoint's ChatML, which answers the base
        model's ASR prompt with a description of the audio (94.9 % WER)."""
        from oasr.models.speech_llm import SpeechLlmModelConfig
        from oasr.models.speech_llm.config import QWEN2_AUDIO_BASE_ASR_PROMPT

        prompt = SpeechLlmModelConfig().default_user_prompt
        assert prompt != QWEN2_AUDIO_BASE_ASR_PROMPT
        assert prompt.lower().startswith("transcribe")

    def test_a_bundle_storing_the_stale_default_loads_the_transcription_prompt(self, caplog):
        """``asdict`` wrote the old default into every native bundle exported before
        the fix, so a re-loaded quantized checkpoint would bring the defect back."""
        import dataclasses
        import logging

        from oasr.models.speech_llm import SpeechLlmModelConfig
        from oasr.models.speech_llm.config import (
            QWEN2_AUDIO_BASE_ASR_PROMPT,
            QWEN2_AUDIO_DEFAULT_USER_PROMPT,
        )

        stale = dataclasses.asdict(SpeechLlmModelConfig())
        stale["default_user_prompt"] = QWEN2_AUDIO_BASE_ASR_PROMPT
        with caplog.at_level(logging.WARNING):
            cfg = SpeechLlmModelConfig.from_dict(stale)
        assert cfg.default_user_prompt == QWEN2_AUDIO_DEFAULT_USER_PROMPT
        assert "Re-export the bundle" in caplog.text

    def test_a_bundle_storing_any_other_prompt_keeps_it(self):
        import dataclasses

        from oasr.models.speech_llm import SpeechLlmModelConfig
        from oasr.models.speech_llm.config import QWEN2_AUDIO_BASE_ASR_PROMPT

        base = dataclasses.asdict(SpeechLlmModelConfig())
        custom = {**base, "default_user_prompt": "Transcribe in French."}
        assert SpeechLlmModelConfig.from_dict(custom).default_user_prompt == "Transcribe in French."
        # The base prompt is only a stale default under the ChatML template it was
        # never written for; a bundle with its own template keeps it.
        plain = {
            **base,
            "default_user_prompt": QWEN2_AUDIO_BASE_ASR_PROMPT,
            "prompt_suffix": "<|audio_eos|>{prompt}:",
        }
        assert SpeechLlmModelConfig.from_dict(plain).default_user_prompt == (
            QWEN2_AUDIO_BASE_ASR_PROMPT
        )
        # A bundle older than the field gets the class default.
        legacy = {k: v for k, v in base.items() if k != "default_user_prompt"}
        assert SpeechLlmModelConfig.from_dict(legacy).default_user_prompt == (
            SpeechLlmModelConfig().default_user_prompt
        )

    def test_model_metadata(self):
        from oasr.models.speech_llm import SpeechLlmModel, SpeechLlmModelConfig

        cfg = SpeechLlmModelConfig(
            vocab_size=100,
            audio_num_mel_bins=8,
            audio_d_model=16,
            audio_encoder_layers=1,
            audio_encoder_attention_heads=2,
            audio_encoder_ffn_dim=32,
            audio_max_source_positions=10,
            text_hidden_size=32,
            text_num_hidden_layers=1,
            text_num_attention_heads=4,
            text_num_key_value_heads=2,
            text_intermediate_size=64,
        )
        m = SpeechLlmModel(cfg)
        assert m.default_decode_type == "llm"
        assert m.capabilities == frozenset({"llm"})
        assert m.streaming_kind == "none"
        assert m.decoder is m.language_model

    def test_canonical_key_layouts(self):
        from oasr.models.speech_llm.model import SpeechLlmModel

        f = SpeechLlmModel._canonical_key
        # HF 4.x published layout
        assert f("language_model.model.layers.0.mlp.up_proj.weight") == (
            "language_model.layers.0.mlp.up_proj.weight"
        )
        assert f("language_model.lm_head.weight") == "language_model.lm_head.weight"
        # HF 5.x resave (double-nested trunk)
        assert f("language_model.model.model.norm.weight") == "language_model.norm.weight"
        # 5.x internal layout with top-level lm_head
        assert f("model.audio_tower.conv1.weight") == "audio_tower.conv1.weight"
        assert f("lm_head.weight") == "language_model.lm_head.weight"
        # native (canonical) passes through
        assert f("audio_tower.layers.3.fc1.bias") == "audio_tower.layers.3.fc1.bias"


class TestTowerLengths:
    def test_hf_two_stage_formula(self):
        from oasr.models.speech_llm.audio_tower import Qwen2AudioTower

        mel = torch.tensor([3000, 300, 190, 1])
        feat = Qwen2AudioTower.feat_lengths(mel)
        out = Qwen2AudioTower.output_lengths(mel)
        assert feat.tolist() == [1500, 150, 95, 1]
        assert out.tolist() == [750, 75, 47, 0]

    def test_whisper_logmel_true_lengths(self):
        from oasr.features import FeatureConfig
        from oasr.features.whisper import batched_whisper_logmel

        cfg = FeatureConfig(feature_type="whisper_logmel", num_mel_bins=128, dither=0.0)
        wav = torch.randn(2, 16000 * 3)
        lengths = torch.tensor([16000 * 3, 16000 + 1])
        feats, flens = batched_whisper_logmel(wav, lengths, cfg)
        assert feats.shape == (2, 3000, 128)
        # ceil(len / hop): 48000/160 = 300; (16001 + 159) // 160 = 101.
        assert flens.tolist() == [300, 101]


# ---------------------------------------------------------------------------
# Converter / bundle / native format
# ---------------------------------------------------------------------------


@needs_tiny
class TestConverter:
    def test_detect_and_precedence(self):
        from oasr.models.registry import resolve_architecture
        from oasr.models.speech_llm import HFQwen2AudioConverter

        conv = HFQwen2AudioConverter()
        assert conv.detect(SPEECH_LLM_TINY)
        assert resolve_architecture(SPEECH_LLM_TINY) == "speech_llm"

    def test_detect_rejects_whisper(self, tmp_path):
        import json

        from oasr.models.speech_llm import HFQwen2AudioConverter

        (tmp_path / "config.json").write_text(json.dumps({"model_type": "whisper"}))
        assert not HFQwen2AudioConverter().detect(tmp_path)

    def test_bundle_complete(self):
        from oasr.models.registry import load_checkpoint_bundle

        arch, bundle = load_checkpoint_bundle(SPEECH_LLM_TINY)
        assert arch == "speech_llm"
        assert bundle.source_format == "huggingface"
        assert bundle.tokenizer.kind == "huggingface"
        assert "tokenizer_config" in bundle.tokenizer.files  # added-token source
        f = bundle.features
        assert (f.kind, f.feature_dim, f.audio_scale) == ("whisper_logmel", 128, 1.0)
        assert bundle.decoding.default_decode_type == "llm"
        cfg = bundle.model_config
        # tiny fixture dims + generation ids
        assert (cfg.text_hidden_size, cfg.text_num_key_value_heads) == (64, 2)
        assert cfg.audio_token_id == 151646
        assert cfg.eos_token_ids == [151643, 151645]

    def test_load_report_clean(self):
        from oasr.models.registry import instantiate_from_bundle, load_checkpoint_bundle

        arch, bundle = load_checkpoint_bundle(SPEECH_LLM_TINY)
        model, cfg, report = instantiate_from_bundle(arch, bundle)
        assert not report.missing
        assert not report.dropped
        assert sorted(model.capabilities) == ["llm"]

    def test_native_round_trip(self, tmp_path):
        """The weight comparison lives in ``conftest``; the tokenizer kind is ours."""
        bundle, _converted = assert_native_weights_round_trip(
            SPEECH_LLM_TINY, tmp_path, "speech_llm"
        )
        assert bundle.tokenizer.kind == "huggingface"


# ---------------------------------------------------------------------------
# Tokenizer: tokenizer_config added-token merge
# ---------------------------------------------------------------------------


@needs_tiny
class TestTokenizerAddedTokens:
    def _tok(self):
        from oasr.models.registry import load_checkpoint_bundle
        from oasr.tokenizers import build_tokenizer

        _, bundle = load_checkpoint_bundle(SPEECH_LLM_TINY)
        return build_tokenizer(bundle.tokenizer)

    def test_audio_specials_encode_as_single_tokens(self):
        tok = self._tok()
        assert tok.encode("<|AUDIO|>") == [151646]
        assert tok.encode("<|audio_bos|>") == [151647]
        assert tok.encode("<|audio_eos|>") == [151648]

    def test_specials_stripped_from_decode(self):
        tok = self._tok()
        ids = tok.encode("hello world")
        assert tok.decode(ids + [151645, 151643]) == "hello world"


# ---------------------------------------------------------------------------
# Parity vs the HF reference (tiny fixture, CPU fp32)
# ---------------------------------------------------------------------------


def _reference_wav(recorded: str) -> str:
    """The reference recorded the capturing box's absolute paths.  Elsewhere -- a
    CI asset volume -- the same LJSpeech clip is found by name under WAV_DIR."""
    if os.path.exists(recorded):
        return recorded
    return os.path.join(assets.require("WAV_DIR"), os.path.basename(recorded))


@needs_tiny
@needs_tiny_ref
class TestHFParityTinyFixture:
    @pytest.fixture(scope="class")
    def ref(self):
        return torch.load(os.path.join(SPEECH_LLM_TINY, "oasr_ref", "ref.pt"), weights_only=False)

    @pytest.fixture(scope="class")
    def loaded(self):
        from oasr.models.loaders import load_pretrained

        return load_pretrained(SPEECH_LLM_TINY, device="cpu", dtype=torch.float32)

    @pytest.fixture(scope="class")
    def prompt_ids(self, ref, loaded):
        """The template around the prompt the reference was generated with.

        Parity is about the template, the tower and the LM under one prompt, so it
        reads the prompt from the reference rather than from the default.  The
        default changed (to the transcription prompt) and the reference did not.
        """
        from oasr.models.speech_llm.config import (
            QWEN2_AUDIO_PROMPT_PREFIX,
            QWEN2_AUDIO_PROMPT_SUFFIX,
        )
        from oasr.tokenizers import build_tokenizer

        tok = build_tokenizer(loaded.tokenizer_spec)
        prefix = tok.encode(QWEN2_AUDIO_PROMPT_PREFIX)
        suffix = tok.encode(QWEN2_AUDIO_PROMPT_SUFFIX.format(prompt=ref["prompt"]))
        return prefix, suffix

    def test_features_match_hf(self, ref, loaded):
        import torchaudio

        from oasr.features.whisper import batched_whisper_logmel

        fcfg = loaded.feature_spec.to_feature_config()
        for i, row in enumerate(ref["rows"]):
            a = torchaudio.load(_reference_wav(ref["wavs"][i]))[0].squeeze(0)
            if i == 0:
                a = a[: 16000 * 3]
            feats, flens = batched_whisper_logmel(a.unsqueeze(0), torch.tensor([a.numel()]), fcfg)
            hf_mel = row["input_features"].transpose(1, 2)
            assert (feats - hf_mel).abs().max().item() < 5e-4
            assert int(flens[0]) == int(row["feature_attention_mask"].sum())

    def test_tower_projector_match_hf(self, ref, loaded):
        for row in ref["rows"]:
            mel = row["input_features"].transpose(1, 2)
            mlen = torch.tensor([int(row["feature_attention_mask"].sum())])
            with torch.no_grad():
                emb, elens = loaded.model.encode_offline(mel, mlen)
            L = int(elens[0])
            assert (emb[0, :L] - row["proj_out"][0, :L]).abs().max().item() < 1e-5

    def test_prompt_ids_match_processor(self, ref, loaded, prompt_ids):
        prefix, suffix = prompt_ids
        for row in ref["rows"]:
            hf_ids = row["input_ids"][0].tolist()
            n_audio = sum(1 for t in hf_ids if t == loaded.config.audio_token_id)
            ours = prefix + [loaded.config.audio_token_id] * n_audio + suffix
            assert ours == hf_ids

    def _greedy(self, loaded, prompt_ids, mels, mlens, max_new=24):
        prefix_ids, suffix_ids = prompt_ids
        model = loaded.model
        eos = set(loaded.config.eos_token_ids)
        with torch.no_grad():
            emb, elens = model.encode_offline(torch.cat(mels), torch.tensor(mlens))
        dec = model.decoder
        prefix = dec.embed_tokens(torch.tensor(prefix_ids))
        suffix = dec.embed_tokens(torch.tensor(suffix_ids))
        B = len(mels)
        totals = [len(prefix_ids) + int(elens[i]) + len(suffix_ids) for i in range(B)]
        P = max(totals)
        inputs = torch.zeros(B, P, emb.size(2))
        valid = torch.zeros(B, P, dtype=torch.bool)
        for i in range(B):
            inputs[i, P - totals[i] :] = torch.cat([prefix, emb[i, : int(elens[i])], suffix], dim=0)
            valid[i, P - totals[i] :] = True
        tokens = [[] for _ in range(B)]
        alive = list(range(B))
        with torch.no_grad():
            logits, state = dec.prefill(inputs, valid)
            for _ in range(max_new):
                nxt = logits.float().argmax(-1)
                done = []
                for r, t in enumerate(nxt.tolist()):
                    tokens[alive[r]].append(int(t))
                    if t in eos:
                        done.append(r)
                keep = [r for r in range(len(alive)) if r not in done]
                alive = [alive[r] for r in keep]
                if not alive:
                    break
                if done:
                    ki = torch.tensor(keep)
                    state = dec.select(state, ki)
                    nxt = nxt.index_select(0, ki)
                logits, state = dec.step(nxt, state)
        return tokens

    def test_greedy_token_exact_single(self, ref, loaded, prompt_ids):
        for row in ref["rows"]:
            mel = row["input_features"].transpose(1, 2)
            mlen = int(row["feature_attention_mask"].sum())
            ours = self._greedy(loaded, prompt_ids, [mel], [mlen])[0]
            assert ours == row["generated"]

    def test_greedy_token_exact_batched_left_padded(self, ref, loaded, prompt_ids):
        mels = [r["input_features"].transpose(1, 2) for r in ref["rows"]]
        mlens = [int(r["feature_attention_mask"].sum()) for r in ref["rows"]]
        ours = self._greedy(loaded, prompt_ids, mels, mlens)
        for i in range(len(ref["rows"])):
            assert ours[i] == ref["batched"]["generated"][i]


# ---------------------------------------------------------------------------
# Strategy over the incremental protocol (CPU, tiny fixture)
# ---------------------------------------------------------------------------


@needs_tiny
class TestLlmStrategy:
    def _strategy_and_model(self, **cfg_kwargs):
        from oasr.engine.config import EngineConfig
        from oasr.engine.decode import Detokenizer, build_decode_strategy
        from oasr.models.loaders import load_pretrained
        from oasr.tokenizers import build_tokenizer

        loaded = load_pretrained(SPEECH_LLM_TINY, device="cpu", dtype=torch.float32)
        cfg = EngineConfig(ckpt_dir=SPEECH_LLM_TINY, service_mode="offline", **cfg_kwargs)
        detok = Detokenizer(tokenizer=build_tokenizer(loaded.tokenizer_spec))
        strategy = build_decode_strategy("llm", cfg, detok, loaded.model)
        return strategy, loaded.model

    def test_kv_storage_auto_pages_only_where_steps_are_captured(self):
        """``auto`` is a trade, not a preference.

        Paging costs the block-table indirection and buys no capacity while
        admission reserves each row's ceiling; what it buys is a step CUDA graph,
        which needs addresses that outlive a batch.  So it must follow
        ``step_graphs`` — on for a decoder that declares it, off otherwise —
        rather than being chosen because paging sounds better.  An explicit
        value still wins, which is what makes the A/B possible.
        """
        strategy, _ = self._strategy_and_model()
        assert strategy.options.kv_storage == "auto"
        assert strategy._decoder().supports_step_graphs

        # Three conditions, and all three have to hold.  This fixture loads on
        # CPU, where there is no graph to capture and paging would be pure
        # indirection on a path production never runs — so the device is one of
        # them, and the CUDA case is checked below on the same weights.
        off, _ = self._strategy_and_model(decode_options={"step_graphs": False})
        assert off._resolve_storage(off._decoder()) == "dense"
        on, _ = self._strategy_and_model(decode_options={"step_graphs": True})
        assert on._resolve_storage(on._decoder()) == "dense"  # CPU

        if torch.cuda.is_available():
            cuda_on, model = self._strategy_and_model(decode_options={"step_graphs": True})
            model.cuda()
            assert cuda_on._resolve_storage(cuda_on._decoder()) == "paged"
            cuda_off, model = self._strategy_and_model(decode_options={"step_graphs": False})
            model.cuda()
            assert cuda_off._resolve_storage(cuda_off._decoder()) == "dense"

        # An explicit value wins in both directions, which is what makes the A/B
        # possible at all.
        forced, _ = self._strategy_and_model(
            decode_options={"step_graphs": True, "kv_storage": "dense"}
        )
        assert forced._resolve_storage(forced._decoder()) == "dense"
        assert forced.kv_manager() is None
        asked, _ = self._strategy_and_model(decode_options={"kv_storage": "paged"})
        assert asked._resolve_storage(asked._decoder()) == "paged"

    def test_the_prompt_estimate_is_a_full_windows_real_prompt(self):
        """The KV pool and the admission budget are sized from this estimate.

        It counted 375 audio embeddings for the 30 s window, applying the
        pooling halving twice; the tower emits 750.  So both were sized for
        half the audio, and concurrent clips past ~15 s failed their prefill.
        """
        from types import SimpleNamespace

        strategy, model = self._strategy_and_model()
        with torch.no_grad():
            emb, elens = model.encode_offline(torch.randn(1, 3000, 128), torch.tensor([3000]))
        _, _, totals = strategy._build_prompt([SimpleNamespace(decoding=None)], emb, elens)
        assert int(elens[0]) == 750
        assert strategy._prompt_len_estimate() == totals[0]

    def test_beam_search_stays_dense_even_asking_for_graphs(self):
        """A paged row's pages are its own, and a beam grid reorders onto its
        parents with repeated ``select`` indices — which would alias two slots
        onto one page.  Storage is decided for the strategy, so the refusal
        happens once here rather than being discovered mid-search."""
        strat, _ = self._strategy_and_model(
            decode_options={"step_graphs": True, "kv_storage": "paged", "beam_size": 2}
        )
        assert strat.kv_manager() is None

    def test_partials_then_finals(self):
        from types import SimpleNamespace

        from oasr.engine.generation import StepBudget

        strategy, model = self._strategy_and_model(max_new_tokens=12)
        mel = torch.randn(2, 3000, 128)
        mlens = torch.tensor([300, 190])
        with torch.no_grad():
            emb, elens = model.encode_offline(mel, mlens)
        reqs = [SimpleNamespace(request_id=f"r{i}") for i in range(2)]
        strategy.begin_offline(reqs, emb, elens)
        assert strategy.has_pending()

        partials, finals = {}, {}
        for _ in range(30):
            for out in strategy.advance(StepBudget(max_steps=4)):
                if out.finished:
                    finals[out.request_id] = out
                else:
                    partials.setdefault(out.request_id, []).append(len(out.tokens[0]))
            if not strategy.has_pending():
                break
        assert not strategy.has_pending()
        assert set(finals) == {"r0", "r1"}
        for rid in ("r0", "r1"):
            assert partials[rid], "no partials emitted"
            assert partials[rid] == sorted(partials[rid]), "non-monotonic partials"
            assert len(finals[rid].tokens[0]) <= 12

    def test_late_arrivals_are_absorbed_into_one_group(self):
        """A second prefill joins the group already generating.

        The transcripts must be *identical* to running with ``merge_groups=0``:
        merging changes how many decoder forwards it takes, never what is
        decoded.  Which is also the point — two groups cost about twice one group
        of the same total rows, because an AR step is weight-read bound.
        """
        from types import SimpleNamespace

        from oasr.engine.generation import StepBudget

        mel = torch.randn(3, 3000, 128)
        mlens = torch.tensor([300, 190, 240])

        def run(**opts):
            strategy, model = self._strategy_and_model(max_new_tokens=10, **opts)
            with torch.no_grad():
                emb, elens = model.encode_offline(mel, mlens)
            reqs = [SimpleNamespace(request_id=f"r{i}") for i in range(3)]
            strategy.begin_offline(reqs[:2], emb[:2], elens[:2])
            strategy.advance(StepBudget(max_steps=3))  # get the first group moving
            strategy.begin_offline(reqs[2:], emb[2:], elens[2:])
            groups = len(strategy._groups)
            finals = {}
            for _ in range(40):
                for out in strategy.advance(StepBudget(max_steps=4)):
                    if out.finished:
                        finals[out.request_id] = out.tokens[0]
                if not strategy.has_pending():
                    break
            assert not strategy.has_pending()
            return groups, finals

        merged_groups, merged = run()
        split_groups, split = run(decode_options={"merge_groups": False})
        assert merged_groups == 1 and split_groups == 2
        assert set(merged) == set(split) == {"r0", "r1", "r2"}
        for rid in merged:
            assert merged[rid] == split[rid], f"{rid} decoded differently after a merge"

    def test_free_session_aborts_row(self):
        from types import SimpleNamespace

        from oasr.engine.generation import StepBudget

        strategy, model = self._strategy_and_model(max_new_tokens=8)
        mel = torch.randn(2, 3000, 128)
        with torch.no_grad():
            emb, elens = model.encode_offline(mel, torch.tensor([300, 190]))
        reqs = [SimpleNamespace(request_id=f"r{i}") for i in range(2)]
        strategy.begin_offline(reqs, emb, elens)
        strategy.free_session(reqs[0])
        finals = set()
        for _ in range(20):
            for out in strategy.advance(StepBudget(max_steps=8)):
                if out.finished:
                    finals.add(out.request_id)
            if not strategy.has_pending():
                break
        assert finals == {"r1"}

    def test_llm_prompt_override(self):
        strategy_default, _ = self._strategy_and_model()
        strategy_custom, _ = self._strategy_and_model(llm_prompt="Transcribe.")
        assert strategy_custom._default_suffix_ids != strategy_default._default_suffix_ids
        assert strategy_custom._prefix_ids == strategy_default._prefix_ids

    def test_per_request_prompt_override(self):
        from types import SimpleNamespace

        from oasr.engine.request import DecodingOptions

        strategy, _ = self._strategy_and_model()
        default_req = SimpleNamespace(request_id="r0", decoding=None)
        custom_req = SimpleNamespace(
            request_id="r1", decoding=DecodingOptions(prompt="Transcribe.")
        )
        default_ids = strategy._suffix_ids_for(default_req)
        custom_ids = strategy._suffix_ids_for(custom_req)
        assert default_ids == strategy._default_suffix_ids
        assert custom_ids != default_ids
        # Memoised: same list object on repeat lookup.
        assert strategy._suffix_ids_for(custom_req) is custom_ids

    def test_per_request_max_new_tokens_and_finish_reason(self):
        from types import SimpleNamespace

        from oasr.engine.generation import StepBudget
        from oasr.engine.request import DecodingOptions

        # Engine default 64, request caps row 1 at 3 — the capped row must
        # stop with finish_reason="length" after exactly 3 tokens (the tiny
        # random fixture never emits EOS that early).
        strategy, model = self._strategy_and_model(max_new_tokens=64)
        mel = torch.randn(2, 3000, 128)
        with torch.no_grad():
            emb, elens = model.encode_offline(mel, torch.tensor([300, 190]))
        reqs = [
            SimpleNamespace(request_id="r0", decoding=None),
            SimpleNamespace(request_id="r1", decoding=DecodingOptions(max_new_tokens=3)),
        ]
        strategy.begin_offline(reqs, emb, elens)
        finals = {}
        for _ in range(100):
            for out in strategy.advance(StepBudget(max_steps=8)):
                if out.finished:
                    finals[out.request_id] = out
            if "r1" in finals:
                break
        assert "r1" in finals
        assert len(finals["r1"].tokens[0]) == 3
        assert finals["r1"].finish_reason == "length"

    def test_preallocated_kv_matches_cat_growth(self):
        """The in-place preallocated KV path (``prefill(capacity=...)``) must
        be logit- and token-identical to the legacy cat-growth path, across
        step and select (row drop)."""
        from oasr.models.loaders import load_pretrained

        loaded = load_pretrained(SPEECH_LLM_TINY, device="cpu", dtype=torch.float32)
        lm = loaded.model.language_model
        torch.manual_seed(0)
        B, P, D = 3, 17, loaded.model.config.text_hidden_size
        emb = torch.randn(B, P, D)
        valid = torch.ones(B, P, dtype=torch.bool)
        valid[0, :5] = False
        valid[2, :2] = False

        def run(capacity):
            with torch.no_grad():
                logits, state = lm.prefill(emb, valid, capacity=capacity)
                seq = [logits.clone()]
                toks = logits.argmax(-1)
                for step in range(6):
                    logits, state = lm.step(toks, state)
                    seq.append(logits.clone())
                    toks = logits.argmax(-1)
                    if step == 2:  # drop the middle row mid-generation
                        keep = torch.tensor([0, 2])
                        state = lm.select(state, keep)
                        toks = toks.index_select(0, keep)
            return seq

        legacy = run(None)
        prealloc = run(P + 16)
        for a, b in zip(legacy, prealloc):
            torch.testing.assert_close(a, b)

    def test_preallocated_kv_overflow_falls_back(self):
        """Stepping past the declared capacity must degrade to cat-growth,
        not corrupt the cache."""
        from oasr.models.loaders import load_pretrained

        loaded = load_pretrained(SPEECH_LLM_TINY, device="cpu", dtype=torch.float32)
        lm = loaded.model.language_model
        torch.manual_seed(0)
        P, D = 9, loaded.model.config.text_hidden_size
        emb = torch.randn(1, P, D)
        valid = torch.ones(1, P, dtype=torch.bool)

        def run(capacity):
            with torch.no_grad():
                logits, state = lm.prefill(emb, valid, capacity=capacity)
                out = [logits.clone()]
                toks = logits.argmax(-1)
                for _ in range(5):
                    logits, state = lm.step(toks, state)
                    out.append(logits.clone())
                    toks = logits.argmax(-1)
            return out

        legacy = run(None)
        tight = run(P + 2)  # overflows on the 3rd step
        for a, b in zip(legacy, tight):
            torch.testing.assert_close(a, b)

    def test_sampling_topk1_matches_greedy(self):
        from types import SimpleNamespace

        from oasr.engine.generation import StepBudget
        from oasr.engine.request import DecodingOptions

        # temperature>0 with top_k=1 is argmax-by-construction, so the sampled
        # row must produce exactly the greedy transcript — this exercises the
        # sampling code path deterministically.
        def run(decoding):
            strategy, model = self._strategy_and_model(max_new_tokens=8)
            torch.manual_seed(0)
            mel = torch.zeros(1, 3000, 128)
            with torch.no_grad():
                emb, elens = model.encode_offline(mel, torch.tensor([300]))
            req = SimpleNamespace(request_id="r0", decoding=decoding)
            strategy.begin_offline([req], emb, elens)
            for _ in range(50):
                for out in strategy.advance(StepBudget(max_steps=8)):
                    if out.finished:
                        return out.tokens[0]
            raise AssertionError("did not finish")

        greedy = run(None)
        sampled = run(DecodingOptions(temperature=2.0, top_k=1))
        assert sampled == greedy


# ---------------------------------------------------------------------------
# Engine end-to-end (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
@needs_tiny
class TestEngineE2E:
    def _audios(self, n=2):
        import torchaudio

        wavs = assets.require_wavs(n)
        return [torchaudio.load(w)[0].squeeze(0) for w in wavs]

    def test_offline_with_streaming_partials(self):
        from oasr.engine import ASREngine, EngineConfig

        audios = self._audios()
        cfg = EngineConfig(
            ckpt_dir=SPEECH_LLM_TINY,
            service_mode="offline",
            max_new_tokens=24,
            decode_steps_per_tick=4,
        )
        eng = ASREngine(cfg)
        ids = [eng.add_request(a, sample_rate=16000, streaming=False) for a in audios]
        partials, finals = {}, {}
        for _ in range(400):
            for o in eng.step():
                if o.finished:
                    finals[o.request_id] = o
                else:
                    partials.setdefault(o.request_id, []).append(len(o.tokens[0]))
            if len(finals) == len(ids):
                break
        assert len(finals) == len(ids)
        for rid in ids:
            assert partials.get(rid), "no token-streaming partials"
            assert partials[rid] == sorted(partials[rid])
            assert len(finals[rid].tokens[0]) <= 24

    def test_streaming_service_mode_rejected(self):
        from oasr.engine import ASREngine, EngineConfig

        with pytest.raises(ValueError, match="offline-only"):
            ASREngine(EngineConfig(ckpt_dir=SPEECH_LLM_TINY, service_mode="streaming"))

    def test_foreign_decode_method_rejected(self):
        from oasr.engine import ASREngine, EngineConfig

        with pytest.raises(ValueError, match="not a capability"):
            ASREngine(
                EngineConfig(ckpt_dir=SPEECH_LLM_TINY, service_mode="offline", decode_method="ctc")
            )

    def test_sustained_backlog_bounded_ticks_no_starvation(self):
        """Dispatcher-contract test under a sustained AR backlog.

        A one-model-per-process deployment's "mixed load" is a stream of LLM
        offline requests whose generations overlap fresh admissions.  The
        serving dispatcher runs ``engine.step()`` synchronously per tick, so
        the engine must guarantee (1) bounded work per tick — no request's
        transcript may grow by more than ``decode_steps_per_tick`` tokens
        between consecutive ticks; (2) the in-flight decode pool stays capped
        by ``max_decode_slots`` (+ one just-admitted batch); (3) late
        arrivals are neither dead-locked nor starved — everything finishes.
        """
        from oasr.engine import ASREngine, EngineConfig

        audios = self._audios()
        cfg = EngineConfig(
            ckpt_dir=SPEECH_LLM_TINY,
            service_mode="offline",
            max_batch_size=2,
            max_new_tokens=16,
            decode_steps_per_tick=2,
            max_decode_slots=2,
        )
        eng = ASREngine(cfg)
        n_req = 6
        ids = [
            eng.add_request(audios[i % len(audios)], sample_rate=16000, streaming=False)
            for i in range(n_req)
        ]
        finals = {}
        last_len = dict.fromkeys(ids, 0)
        for _ in range(600):
            outs = eng.step()
            # (2) pending decode pool bounded: slots + at most one fresh batch.
            assert eng.num_running <= cfg.max_decode_slots + cfg.max_batch_size
            for o in outs:
                # (1) bounded per-tick progress per request.
                grown = len(o.tokens[0]) - last_len[o.request_id]
                assert grown <= cfg.decode_steps_per_tick, (
                    f"request advanced {grown} tokens in one tick "
                    f"(budget {cfg.decode_steps_per_tick})"
                )
                last_len[o.request_id] = len(o.tokens[0])
                if o.finished:
                    finals[o.request_id] = o
            if len(finals) == n_req:
                break
        # (3) no starvation / deadlock.
        assert set(finals) == set(ids)


# ---------------------------------------------------------------------------
# Real checkpoint (GPU, 16 GB VRAM) — transcript sanity vs LJSpeech truth
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="engine requires CUDA")
@needs_real
class TestRealCheckpoint:
    def test_engine_transcribes_lj(self):
        import torchaudio

        from oasr.engine import ASREngine, EngineConfig

        wavs = assets.require_wavs(2)
        audios = [torchaudio.load(w)[0].squeeze(0) for w in wavs]
        cfg = EngineConfig(ckpt_dir=SPEECH_LLM_CKPT, service_mode="offline", max_new_tokens=96)
        eng = ASREngine(cfg)
        texts = eng.transcribe_offline(audios)
        # LJ001-0001/0002 ground truth (exact HF-vs-OASR token match is not
        # asserted in bf16 -- greedy near-ties on filler tokens flip; the
        # recognized content must not).
        assert (
            "printing in the only sense with which we are at present concerned" in texts[0].lower()
        )
        assert "in being comparatively modern" in texts[1].lower()

        # With no prompt given, the answer *is* the transcript, sometimes in quotes
        # (which the WER normalizer strips).  The base model's prompt, the old
        # default, got "The speech is in English, ..." or a description instead.
        def bare(text):
            return text.lower().lstrip("'\" ")

        assert bare(texts[0]).startswith("printing in the only sense"), texts[0]
        assert bare(texts[1]).startswith("in being comparatively modern"), texts[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestLmDecoderMerge:
    """Two speech-LLM groups joined into one forward.

    Harder than the AED case in one way: prompts are variable-length and
    *left*-padded, so the two groups differ in both the generation offset and the
    left-pad width, and the merged batch has to keep each row's own window.
    """

    @staticmethod
    def _lm():
        from oasr.models.speech_llm.config import SpeechLlmModelConfig
        from oasr.models.speech_llm.llm import Qwen2Lm

        torch.manual_seed(0)
        cfg = SpeechLlmModelConfig(
            vocab_size=64,
            text_hidden_size=2 * 16,
            text_num_attention_heads=2,
            text_num_key_value_heads=2,
            text_num_hidden_layers=2,
            text_intermediate_size=48,
        )
        return Qwen2Lm(cfg).eval()

    @staticmethod
    def _prompt(lm, batch, width, pad):
        """``(embeds, valid)`` for a left-padded prompt of ``width - pad`` tokens."""
        ids = torch.arange(batch * width).remainder(64).view(batch, width)
        valid = torch.ones(batch, width, dtype=torch.bool)
        valid[:, :pad] = False
        return lm.embed_tokens(ids), valid

    def _run(self, lm, prompt, steps, feed, start=0):
        logits, state = lm.prefill(*prompt, capacity=48)
        for t in range(steps):
            logits, state = lm.step(feed[:, start + t], state)
        return logits, state

    def test_merged_groups_match_separate_generation(self):
        lm = self._lm()
        feed_a = torch.randint(0, 64, (2, 12))
        feed_b = torch.randint(0, 64, (1, 12))
        pa = self._prompt(lm, 2, 11, 3)  # 8 real tokens, 3 left pads
        pb = self._prompt(lm, 1, 6, 0)  # 6 real tokens, none

        with torch.no_grad():
            _, sa = self._run(lm, pa, 5, feed_a)
            _, sb = self._run(lm, pb, 2, feed_b)
            separate = []
            for t in range(3):
                la, sa = lm.step(feed_a[:, 5 + t], sa)
                lb, sb = lm.step(feed_b[:, 2 + t], sb)
                separate.append(torch.cat([la, lb], dim=0))

            _, sa = self._run(lm, pa, 5, feed_a)
            _, sb = self._run(lm, pb, 2, feed_b)
            assert lm.can_merge(sa, sb)
            state = lm.merge(sa, sb)
            assert state["kv"].starts.tolist() == [3, 3, 0]
            assert state["kv"].lens_host == [16, 16, 8]
            for t, want in enumerate(separate):
                toks = torch.cat([feed_a[:, 5 + t], feed_b[:, 2 + t]])
                got, state = lm.step(toks, state)
                torch.testing.assert_close(want, got, atol=1e-5, rtol=1e-4)

    def test_positions_survive_the_merge(self):
        """Rotary positions are ``lens - starts``: the left pad must not count."""
        lm = self._lm()
        feed = torch.randint(0, 64, (1, 8))
        with torch.no_grad():
            _, sa = self._run(lm, self._prompt(lm, 1, 11, 3), 4, feed)
            _, sb = self._run(lm, self._prompt(lm, 1, 6, 0), 1, feed)
            merged = lm.merge(sa, sb)
        # 8 prompt tokens + 4 generated, and 6 + 1 -- both counted from the first
        # *real* token, not from the buffer's index 0.
        assert merged["kv"].positions().tolist() == [12, 7]

    def test_a_cat_grown_state_declares_itself_unmergeable(self):
        lm = self._lm()
        with torch.no_grad():
            _, grown = lm.prefill(*self._prompt(lm, 1, 6, 0))
            _, sized = lm.prefill(*self._prompt(lm, 1, 6, 0), capacity=48)
        assert not lm.can_merge(grown, sized)


@pytest.mark.cuda
class TestStepGraphs:
    """A decoder step replayed from a CUDA graph must be the *same* step.

    The gate is exactness, not closeness: a captured graph that picks a different
    kernel, reads a stale address, or masks a different key window returns
    plausible logits, and the only thing that catches it is comparing them
    against the eager path token for token.
    """

    @staticmethod
    def _lm(head_dim: int = 64):
        from oasr.models.speech_llm.config import SpeechLlmModelConfig
        from oasr.models.speech_llm.llm import Qwen2Lm

        torch.manual_seed(3)
        cfg = SpeechLlmModelConfig(
            vocab_size=128,
            text_hidden_size=2 * head_dim,
            text_num_attention_heads=2,
            text_num_key_value_heads=2,
            text_num_hidden_layers=2,
            text_intermediate_size=192,
        )
        return Qwen2Lm(cfg).cuda().to(torch.float16).eval()

    @staticmethod
    def _manager(lm, block_tokens=16):
        from oasr.cache.decoder_kv import DecoderKVCacheManager

        cfg = lm._cfg
        return DecoderKVCacheManager(
            DecoderKVCacheManager.build_pool(
                num_layers=cfg.text_num_hidden_layers,
                n_kv_head=cfg.text_num_key_value_heads,
                head_dim=cfg.text_head_dim,
                block_tokens=block_tokens,
                max_num_blocks=128,
                device=torch.device("cuda"),
                dtype=torch.float16,
            )
        )

    def _generate(self, lm, mgr, graphs, steps=24):
        B, P = 2, 20
        torch.manual_seed(5)
        ids = torch.randint(0, 128, (B, P), device="cuda")
        valid = torch.ones(B, P, dtype=torch.bool, device="cuda")
        valid[1, :4] = False
        feed = torch.randint(0, 128, (B, steps), device="cuda")
        with torch.no_grad():
            logits, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=64, kv_manager=mgr)
            out = [logits.float().cpu()]
            for t in range(steps):
                if graphs is not None:
                    replayed = graphs.step(feed[:, t], state["kv"])
                    assert replayed is not None, "step was not captured"
                    state["kv"].commit(1)
                    logits = replayed
                else:
                    logits, state = lm.step(feed[:, t], state)
                out.append(logits.float().cpu())
        state["kv"].free()
        return out

    @pytest.mark.parametrize("head_dim,block_tokens", [(32, 16), (64, 16), (128, 16), (64, 8)])
    def test_replayed_steps_match_eager_exactly(self, head_dim, block_tokens):
        """Across head dims, because that is what a second checkpoint changes.

        The only real speech-LLM this is measured on is Qwen2-Audio-7B, whose
        decoder is `head_dim 128`.  What a different checkpoint would vary is not
        the weights — a graph does not care — but the *geometry* the paged loader
        runs at, and this repo's two capture defects were both in that loader and
        both depended on `head_dim` and `block_size` together: the shared-memory
        write-after-write race at `head_dim 32`, and the block-table width that
        must be a whole number of K tiles.  32 is the one that has bitten, and an
        8-token page is the one that puts more than four pages in a K tile.
        """
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm(head_dim)
        eager = self._generate(lm, self._manager(lm, block_tokens), None)
        mgr = self._manager(lm, block_tokens)
        graphs = DecoderStepGraphCache(lm, mgr, width_pages=2)
        replayed = self._generate(lm, mgr, graphs)
        assert graphs.num_captured >= 2  # the table widened mid-run
        for a, b in zip(eager, replayed):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def _greedy(self, lm, mgr, loops=None, steps=24, width=4):
        """Greedy tokens from a left-padded batch, single steps or ``width`` per replay."""
        B, P = 2, 20
        torch.manual_seed(5)
        ids = torch.randint(0, 128, (B, P), device="cuda")
        valid = torch.ones(B, P, dtype=torch.bool, device="cuda")
        valid[1, :4] = False
        chosen = []
        with torch.no_grad():
            logits, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=64, kv_manager=mgr)
            fresh = torch.ones(B, dtype=torch.bool, device="cuda")
            for _ in range(steps // (width if loops is not None else 1)):
                if loops is not None:
                    served = loops.loop(state, logits, fresh, width)
                    assert served is not None, "the loop was not captured"
                    tokens, logits = served
                    state["kv"].commit(width)
                    chosen.append(tokens.cpu())
                    logits = logits.clone()
                else:
                    token = logits.float().argmax(dim=-1)
                    chosen.append(token[:, None].cpu())
                    logits, state = lm.step(token, state)
                fresh = torch.zeros_like(fresh)
            last = logits.float().cpu()
        state["kv"].free()
        return torch.cat(chosen, dim=1), last

    @pytest.mark.parametrize("head_dim", [32, 128])
    def test_a_device_loop_chooses_what_single_steps_choose(self, head_dim):
        """Greedy steps replayed four at a time from one graph, the token fed back
        on the device: the same tokens and the same final logits, bit for bit,
        across a page boundary and with a left-padded row."""
        from oasr.engine.decoder_graph import DecoderLoopGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm(head_dim)
        want_tokens, want_logits = self._greedy(lm, self._manager(lm), None)
        mgr = self._manager(lm)
        loops = DecoderLoopGraphCache(
            lm, mgr, logits_filter=lambda logits, fresh: logits, width_pages=2
        )
        got_tokens, got_logits = self._greedy(lm, mgr, loops)
        assert torch.equal(got_tokens, want_tokens)
        torch.testing.assert_close(got_logits, want_logits, atol=0, rtol=0)
        assert loops.num_captured >= 1
        assert mgr.num_active() == 0

    def _interleaved(self, lm, mgr, graphs, steps=24):
        """Two live states of *different* row counts, stepped alternately.

        Rows are the graph cache's exact shape key, so the two states capture
        two keys, and every step of the first after the second's capture is a
        replay that happened *after* a new capture in the same memory pool.
        """
        torch.manual_seed(11)
        states, feeds = [], []
        for rows, prompt in ((2, 20), (1, 12)):
            ids = torch.randint(0, 128, (rows, prompt), device="cuda")
            valid = torch.ones(rows, prompt, dtype=torch.bool, device="cuda")
            with torch.no_grad():
                _, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=64, kv_manager=mgr)
            states.append(state)
            feeds.append(torch.randint(0, 128, (rows, steps), device="cuda"))

        out = []
        with torch.no_grad():
            for t in range(steps):
                for i, state in enumerate(states):
                    if graphs is not None:
                        logits = graphs.step(feeds[i][:, t], state["kv"])
                        assert logits is not None, "step was not captured"
                        state["kv"].commit(1)
                    else:
                        logits, state = lm.step(feeds[i][:, t], state)
                        states[i] = state
                    out.append(logits.float().cpu())
        for state in states:
            state["kv"].free()
        return out

    def test_a_later_capture_does_not_invalidate_an_earlier_shape(self):
        """The rule everyone remembers is that a later *replay* invalidates the
        buffer.  The one that cost real transcripts is that a later **capture**
        does too: captures share one memory pool, so a capture at a new key can
        be handed the block an earlier capture's output buffer occupies.  In the
        streaming encoder's cache that deterministically lost 5 of 40 LJSpeech
        utterances their trailing words, graphs-only — see the
        ``nemotron_streaming`` comment in ``ci/wer-reference.json``.

        Two things keep it from happening here, and this drives both: the cache
        holds every capture's output buffer for its own lifetime, so the
        allocator cannot hand that block to the next capture, and :meth:`step`
        clones before returning.  Interleaving two row counts means each state
        replays *after* the other's capture.
        """
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        eager = self._interleaved(lm, self._manager(lm), None)
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr, width_pages=2)
        replayed = self._interleaved(lm, mgr, graphs)
        # Two row counts, and the table widens under a 2-page bucket: more keys
        # than states, which is the point — the later captures land mid-run.
        assert graphs.num_captured > 2
        for a, b in zip(eager, replayed):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_the_capture_ceiling_falls_back_to_eager(self):
        """Rows are an *exact* key, so shapes are not bounded by anything else.

        A pool whose row count changes every tick reaches many keys, and each
        one costs graph memory.  ``step_graph_max_captures`` is what bounds it:
        the cache never holds more shapes than that, and a step whose shape it
        does not hold runs eager — a ceiling that silently kept allocating would
        be worse than no ceiling, because it would look like it was holding.

        Two states take turns here against a ceiling of one, so the shape that
        is held replays between any two misses of the other and keeps its place.
        Under a 2-page bucket both tables then widen, and a shape that is no
        longer asked for gives its place to one that is, once that one has been
        turned away the times the rule asks for.
        """
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr, width_pages=2, max_captures=1)
        eager = self._interleaved(lm, self._manager(lm), None)
        mixed = self._interleaved_allowing_eager(lm, mgr, graphs)
        assert graphs.num_captured == 1
        # One shape held throughout: every capture after the first replaced one.
        assert graphs.captures == graphs.evictions + 1 and graphs.evictions >= 1
        # Every call is either a replay or an eager step counted as the full
        # cache's: 24 steps of each of two states.
        assert graphs.hits + graphs.fallback_saturated == 48
        assert graphs.hits > 0 and graphs.fallback_saturated > 0
        # Whatever ran eager must still agree with the eager reference exactly:
        # the fallback is a different code path, not a different answer.
        for a, b in zip(eager, mixed):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def _interleaved_allowing_eager(self, lm, mgr, graphs, steps=24):
        """:meth:`_interleaved` without the "must have been captured" assert."""
        torch.manual_seed(11)
        states, feeds = [], []
        for rows, prompt in ((2, 20), (1, 12)):
            ids = torch.randint(0, 128, (rows, prompt), device="cuda")
            valid = torch.ones(rows, prompt, dtype=torch.bool, device="cuda")
            with torch.no_grad():
                _, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=64, kv_manager=mgr)
            states.append(state)
            feeds.append(torch.randint(0, 128, (rows, steps), device="cuda"))
        out = []
        with torch.no_grad():
            for t in range(steps):
                for i, state in enumerate(states):
                    logits = graphs.step(feeds[i][:, t], state["kv"])
                    if logits is None:
                        logits, state = lm.step(feeds[i][:, t], state)
                        states[i] = state
                    else:
                        state["kv"].commit(1)
                    out.append(logits.float().cpu())
        for state in states:
            state["kv"].free()
        return out

    def _scheduled(self, lm, mgr, graphs, schedule):
        """Step two states of different row counts in the order ``schedule`` names.

        Rows are the cache's exact key, and one 8-page bucket holds either table
        for the whole run, so each state is one shape.  Returns every step's
        logits **as they were returned**, held to the end rather than copied
        out, and whether a replay served each.
        """
        torch.manual_seed(11)
        states, feeds = [], []
        for rows, prompt in ((2, 20), (1, 12)):
            ids = torch.randint(0, 128, (rows, prompt), device="cuda")
            valid = torch.ones(rows, prompt, dtype=torch.bool, device="cuda")
            with torch.no_grad():
                _, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=64, kv_manager=mgr)
            states.append(state)
            feeds.append(torch.randint(0, 128, (rows, len(schedule)), device="cuda"))
        out, served, taken = [], [], [0, 0]
        with torch.no_grad():
            for i in schedule:
                token = feeds[i][:, taken[i]]
                taken[i] += 1
                logits = graphs.step(token, states[i]["kv"]) if graphs is not None else None
                served.append(logits is not None)
                if logits is None:
                    logits, states[i] = lm.step(token, states[i])
                else:
                    states[i]["kv"].commit(1)
                out.append(logits)
        for state in states:
            state["kv"].free()
        return out, served

    def test_a_returned_step_outlives_every_later_replay(self):
        """Every shape writes its logits into one buffer, so what :meth:`step`
        returns has to be the caller's own: here each result is held while the
        other shape, and then its own, replay over that buffer.  A strategy
        keeps a group's logits across the tick in just this way."""
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        schedule = [0, 1] * 8
        eager, _ = self._scheduled(lm, self._manager(lm), None, schedule)
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr)
        replayed, served = self._scheduled(lm, mgr, graphs, schedule)
        assert all(served) and graphs.num_captured == 2 and graphs.hits == len(schedule)
        for want, got in zip(eager, replayed):
            assert torch.equal(want, got)

    def test_every_shape_writes_its_logits_into_one_buffer(self):
        """A captured shape used to keep ``(rows, V)`` logits of its own, which
        was all the tensor memory it held: 0.30 MiB a row at Qwen2-Audio's
        vocabulary, 1.5 GiB over the 197 shapes one server reached.  Now the
        cache holds the widest group's logits once, however many shapes."""
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        eager = self._interleaved(lm, self._manager(lm), None)
        mgr = self._manager(lm)
        # ``rows_hint`` is what the strategy passes: its decode slots.
        graphs = DecoderStepGraphCache(lm, mgr, width_pages=2, rows_hint=2)
        replayed = self._interleaved(lm, mgr, graphs)
        # Two row counts under a 2-page bucket whose tables widen mid-run.
        assert graphs.num_captured == 4
        buffers = {c.logits.untyped_storage().data_ptr() for c in graphs._captured.values()}
        assert len(buffers) == 1, "a captured shape kept logits of its own"
        vocab, fp16 = 128, 2
        assert graphs.stats()["io_bytes"] == 2 * vocab * fp16
        for a, b in zip(eager, replayed):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        graphs.release()
        assert graphs.stats()["io_bytes"] == 0 and graphs.num_captured == 0

    def test_a_wider_group_starts_a_new_buffer_and_the_old_shapes_keep_theirs(self):
        """Without a hint the buffer is sized by the first shape and doubles for
        a wider one.  A graph replays the addresses it was captured with, so the
        narrow shape goes on writing the buffer it was captured against, kept
        alive by its view, and both stay exact."""
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        schedule = [1, 0] * 6  # the one-row state first, then the two-row one
        eager, _ = self._scheduled(lm, self._manager(lm), None, schedule)
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr)
        replayed, served = self._scheduled(lm, mgr, graphs, schedule)
        assert all(served)
        vocab, fp16 = 128, 2
        sizes = sorted(c.logits.untyped_storage().nbytes() for c in graphs._captured.values())
        assert sizes == [1 * vocab * fp16, 2 * vocab * fp16]
        assert graphs.stats()["io_bytes"] == 3 * vocab * fp16
        for want, got in zip(eager, replayed):
            assert torch.equal(want, got)

    def test_a_shape_that_keeps_being_asked_for_takes_the_place_of_one_that_is_not(self):
        """A full cache used to refuse every later shape for the life of the
        process: whatever the first minutes of traffic brought stayed, and the
        shapes in use stepped eager.  With room for one shape, the two-row state
        is captured, then only the one-row state steps: it runs eager until it
        has been asked for ``REPLACE_AFTER_MISSES`` times, takes the place, and
        replays from then on.  And back again.  The same logits throughout."""
        from oasr.engine.decoder_graph import REPLACE_AFTER_MISSES, DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        wait = REPLACE_AFTER_MISSES - 1
        lm = self._lm()
        schedule = [0] * 3 + [1] * (wait + 3) + [0] * (wait + 2)
        eager, _ = self._scheduled(lm, self._manager(lm), None, schedule)
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr, max_captures=1)
        mixed, served = self._scheduled(lm, mgr, graphs, schedule)
        assert served == [True] * 3 + [False] * wait + [True] * 3 + [False] * wait + [True] * 2
        assert graphs.num_captured == 1 and graphs.captures == 3 and graphs.evictions == 2
        assert graphs.hits == 8 and graphs.fallback_saturated == 2 * wait
        for want, got in zip(eager, mixed):
            assert torch.equal(want, got)
        assert mgr.num_active() == 0

    def _greedy_in_turns(self, lm, mgr, loops, launches=4, width=4, allow_eager=False):
        """Greedy tokens of two groups of different widths, decoded in turns.

        ``width`` steps a launch from one loop graph, or that many single steps:
        with no cache, or for a launch the cache does not serve when
        ``allow_eager`` says that may happen.
        """
        torch.manual_seed(13)
        groups = []
        with torch.no_grad():
            for rows, prompt in ((2, 20), (1, 12)):
                ids = torch.randint(0, 128, (rows, prompt), device="cuda")
                valid = torch.ones(rows, prompt, dtype=torch.bool, device="cuda")
                logits, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=64, kv_manager=mgr)
                groups.append({"state": state, "logits": logits, "tokens": [], "fresh": True})
            for _ in range(launches):
                for group in groups:
                    rows = group["logits"].size(0)
                    fresh = torch.full((rows,), group["fresh"], dtype=torch.bool, device="cuda")
                    group["fresh"] = False
                    served = None
                    if loops is not None:
                        served = loops.loop(group["state"], group["logits"], fresh, width)
                        assert served is not None or allow_eager, "the loop was not captured"
                    if served is not None:
                        tokens, logits = served
                        group["state"]["kv"].commit(width)
                        # As the strategy does: the tokens leave for the host and
                        # the logits are cloned before any other loop replays.
                        group["tokens"].append(tokens.cpu())
                        group["logits"] = logits.clone()
                    else:
                        for _ in range(width):
                            token = group["logits"].float().argmax(dim=-1)
                            group["tokens"].append(token[:, None].cpu())
                            group["logits"], group["state"] = lm.step(token, group["state"])
        out = [(torch.cat(g["tokens"], dim=1), g["logits"].float().cpu()) for g in groups]
        for group in groups:
            group["state"]["kv"].free()
        return out

    def test_loops_of_two_widths_read_and_write_one_logits_buffer(self):
        """A loop graph reads the logits its first selection needs and leaves the
        last step's behind, and each key used to keep ``(rows, V)`` for that.
        Two groups of different widths decode in turns here, each loop starting
        from logits the other's replay has since written over: the same tokens
        and the same final logits as single steps, from one buffer."""
        from oasr.engine.decoder_graph import DecoderLoopGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        want = self._greedy_in_turns(lm, self._manager(lm), None)
        mgr = self._manager(lm)
        loops = DecoderLoopGraphCache(
            lm, mgr, logits_filter=lambda logits, fresh: logits, rows_hint=2
        )
        got = self._greedy_in_turns(lm, mgr, loops)
        for (want_tokens, want_logits), (got_tokens, got_logits) in zip(want, got):
            assert torch.equal(got_tokens, want_tokens)
            torch.testing.assert_close(got_logits, want_logits, atol=0, rtol=0)
        assert loops.num_captured == 2 and loops.hits == 8
        buffers = {c.logits.untyped_storage().data_ptr() for c in loops._loops.values()}
        assert len(buffers) == 1, "a loop kept logits of its own"
        vocab, fp16 = 128, 2
        assert loops.stats()["io_bytes"] == 2 * vocab * fp16
        assert mgr.num_active() == 0

    def test_a_failed_capture_is_not_retried(self):
        """Retrying a capture that already failed is the slowest outcome.

        A capture costs a warm-up forward before it records anything, so a shape
        that raises once would pay that on *every* step of that shape and then
        run eager regardless — strictly worse than never having tried.  With
        graphs on by default this is the difference between a bad configuration
        being slightly slower and being unusable.
        """
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr)
        with torch.no_grad():
            ids = torch.randint(0, 128, (1, 8), device="cuda")
            valid = torch.ones(1, 8, dtype=torch.bool, device="cuda")
            _, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=32, kv_manager=mgr)

        calls = {"n": 0}
        real_step = lm.step

        def exploding(tokens, st):
            calls["n"] += 1
            raise RuntimeError("capture is not going to work today")

        lm.step = exploding
        try:
            token = torch.zeros(1, dtype=torch.long, device="cuda")
            assert graphs.step(token, state["kv"]) is None
            assert calls["n"] == 1
            assert graphs.step(token, state["kv"]) is None
            assert calls["n"] == 1, "the failed shape was attempted a second time"
        finally:
            lm.step = real_step
            state["kv"].free()

    @staticmethod
    def _out_of_memory_capturing(lm, rows, seen):
        """An ``lm.step`` that runs out of memory while a graph of ``rows`` rows records.

        ``seen`` gets the device memory torch held when it raised and at the
        first step after it: what the cache did about it lies between the two.
        """
        real = lm.step

        def step(tokens, state):
            if tokens.size(0) == rows and torch.cuda.is_current_stream_capturing():
                seen["held"] = torch.cuda.memory_reserved()
                raise torch.cuda.OutOfMemoryError("simulated: the capture outgrew the card")
            if "held" in seen and "after" not in seen:
                seen["after"] = torch.cuda.memory_reserved()
            return real(tokens, state)

        return step, real

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_a_capture_out_of_memory_turns_the_cache_off_and_frees_its_graphs(self):
        """Running out of memory in a capture is a fact about the process, not
        about the shape, so the cache stops capturing.  It never replays again
        either, so the graphs it holds are memory only an eager step could use:
        it hands them back, their pool included.  Every step from then on runs
        eager, counted as the disabled cache's, with the logits eager returns."""
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        schedule = [0, 0, 0, 1, 1, 0, 1, 0]
        want, _ = self._scheduled(lm, self._manager(lm), None, schedule)
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr, rows_hint=2)
        seen = {}
        step, real = self._out_of_memory_capturing(lm, rows=1, seen=seen)
        lm.step = step
        try:
            got, served = self._scheduled(lm, mgr, graphs, schedule)
        finally:
            lm.step = real
        # The two-row shape replayed until the one-row shape's capture failed.
        assert served == [True] * 3 + [False] * 5
        for a, b in zip(want, got):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert graphs.captures == 1 and graphs.hits == 3
        assert graphs.fallback_disabled == 5
        assert graphs.num_captured == 0 and graphs.stats()["io_bytes"] == 0
        assert seen["after"] < seen["held"], "the graph pool is still reserved"
        assert mgr.num_active() == 0

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_a_loop_capture_out_of_memory_turns_loops_off_and_frees_them(self):
        """The same for the loop graphs: the launch whose capture ran out of
        memory, and every launch after it, decodes in single steps, to the same
        tokens, and the loop already captured goes back with its pool."""
        from oasr.engine.decoder_graph import DecoderLoopGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        want = self._greedy_in_turns(lm, self._manager(lm), None, launches=3)
        mgr = self._manager(lm)
        loops = DecoderLoopGraphCache(
            lm, mgr, logits_filter=lambda logits, fresh: logits, rows_hint=2
        )
        seen = {}
        step, real = self._out_of_memory_capturing(lm, rows=1, seen=seen)
        lm.step = step
        try:
            got = self._greedy_in_turns(lm, mgr, loops, launches=3, allow_eager=True)
        finally:
            lm.step = real
        for (want_tokens, want_logits), (got_tokens, got_logits) in zip(want, got):
            assert torch.equal(got_tokens, want_tokens)
            torch.testing.assert_close(got_logits, want_logits, atol=0, rtol=0)
        # Six launches: one replayed, the next ran out of memory capturing, and
        # that one and the four after it decoded in single steps.
        assert loops.captures == 1 and loops.hits == 1
        assert loops.fallback_disabled == 5
        assert loops.num_captured == 0 and loops.stats()["io_bytes"] == 0
        assert seen["after"] < seen["held"], "the graph pool is still reserved"
        assert mgr.num_active() == 0

    def test_dense_storage_is_refused(self):
        """A capacity buffer is allocated per group and moves with every prefill,
        so there is no address for a graph to have captured."""
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr)
        with torch.no_grad():
            ids = torch.randint(0, 128, (1, 8), device="cuda")
            valid = torch.ones(1, 8, dtype=torch.bool, device="cuda")
            _, dense = lm.prefill(lm.embed_tokens(ids), valid, capacity=32)
        assert not graphs.capturable(dense["kv"])
        assert graphs.step(torch.zeros(1, dtype=torch.long, device="cuda"), dense["kv"]) is None

    def test_a_decoder_that_does_not_declare_it_is_refused(self):
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        lm = self._lm()
        mgr = self._manager(lm)
        graphs = DecoderStepGraphCache(lm, mgr)
        with torch.no_grad():
            ids = torch.randint(0, 128, (1, 8), device="cuda")
            valid = torch.ones(1, 8, dtype=torch.bool, device="cuda")
            _, state = lm.prefill(lm.embed_tokens(ids), valid, capacity=32, kv_manager=mgr)
        assert graphs.capturable(state["kv"])
        graphs._decoder = object()  # a surface with no supports_step_graphs
        assert not graphs.capturable(state["kv"])
        state["kv"].free()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestDecoderCacheIsKernelSafe:
    """The capacity-preallocated KV cache is handed to the attention kernel
    *whole* (buffer + length), which is what lets it skip a per-layer copy of a
    stride-gapped slice.  That makes the buffer's untouched tail readable by the
    kernel's last partial K block, so it must be zeroed: uninitialized memory
    there can hold NaN, and a NaN in ``v`` survives any mask through ``P @ V``.

    The symptom is not a wrong answer on one run — it is *different* answers on
    repeated identical runs, which parity tests cannot see because each run
    looks plausible on its own.
    """

    def _lm(self):
        from oasr.models.speech_llm.config import SpeechLlmModelConfig
        from oasr.models.speech_llm.llm import Qwen2Lm

        torch.manual_seed(0)
        cfg = SpeechLlmModelConfig(
            vocab_size=256,
            text_hidden_size=4 * 64,
            text_num_attention_heads=4,
            text_num_key_value_heads=4,
            text_num_hidden_layers=2,
            text_intermediate_size=256,
        )
        return Qwen2Lm(cfg).cuda().to(torch.float16).eval()

    def test_preallocated_cache_tail_is_zeroed(self):
        lm = self._lm()
        B, P = 2, 96
        with torch.inference_mode():
            emb = lm.embed_tokens(torch.randint(0, 256, (B, P), device="cuda"))
            valid = torch.ones(B, P, dtype=torch.bool, device="cuda")
            _, state = lm.prefill(emb, valid, capacity=P + 40)
        kv = state["kv"]
        for buf in list(kv.k) + list(kv.v):
            tail = buf[:, :, P:]
            assert torch.isfinite(buf).all(), "cache holds non-finite values"
            torch.testing.assert_close(tail, torch.zeros_like(tail))

    def test_repeated_runs_agree(self):
        """Determinism, which is what the uninitialized tail actually broke."""
        lm = self._lm()
        B, P = 2, 96
        outs = []
        for _ in range(4):
            with torch.inference_mode():
                emb = lm.embed_tokens(torch.arange(B * P, device="cuda").remainder(256).view(B, P))
                valid = torch.ones(B, P, dtype=torch.bool, device="cuda")
                valid[1, :16] = False
                logits, state = lm.prefill(emb, valid, capacity=P + 8)
                toks = [logits.argmax(-1)]
                for _ in range(4):
                    logits, state = lm.step(toks[-1], state)
                    toks.append(logits.argmax(-1))
            outs.append(torch.stack(toks))
        for i, o in enumerate(outs[1:], 1):
            assert torch.equal(o, outs[0]), f"run {i} disagrees with run 0"


# ---------------------------------------------------------------------------
# Expected-length admission (kv_admission='expected') on the real LM
# ---------------------------------------------------------------------------


class TestLeftPaddingOnTheScratchPage:
    """A row's whole pages of left padding map to the pool's scratch page.

    Every row of a prefill is as long as its batch's longest prompt, so a short
    clip batched with a 30 s one held the long footprint.  The padding is never
    read unmasked, so moving it changes no logit -- on the CUDA kernels, eager
    and replayed, which load the scratch page for the masked tiles.
    """

    @pytest.mark.cuda
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graphs"])
    def test_no_logit_changes(self, graphs):
        from oasr.cache.decoder_kv import DecoderKVCacheManager
        from oasr.engine.decoder_graph import DecoderStepGraphCache

        lm = TestStepGraphs._lm()
        cfg = lm._cfg
        B, P, steps = 3, 70, 20
        torch.manual_seed(7)
        ids = torch.randint(0, 128, (B, P), device="cuda")
        valid = torch.ones(B, P, dtype=torch.bool, device="cuda")
        valid[1, :37] = False  # two whole pages of padding, and five positions
        valid[2, :64] = False  # four whole pages
        lens = valid.sum(1).tolist()
        feed = torch.randint(0, 128, (B, steps), device="cuda")

        def run(lead):
            mgr = DecoderKVCacheManager(
                DecoderKVCacheManager.build_pool(
                    num_layers=cfg.text_num_hidden_layers,
                    n_kv_head=cfg.text_num_key_value_heads,
                    head_dim=cfg.text_head_dim,
                    block_tokens=16,
                    max_num_blocks=64,
                    device=torch.device("cuda"),
                    dtype=torch.float16,
                    scratch_blocks=1,
                )
            )
            cache = DecoderStepGraphCache(lm, mgr, width_pages=1) if graphs else None
            with torch.no_grad():
                logits, state = lm.prefill(
                    lm.embed_tokens(ids),
                    valid,
                    capacity=P + steps + 1,
                    kv_manager=mgr,
                    valid_lens=lens if lead else None,
                )
                held = [state["kv"].held_pages(b) for b in range(B)]
                out = [logits.float().cpu()]
                for t in range(steps):
                    if cache is None:
                        logits, state = lm.step(feed[:, t], state)
                    else:
                        logits = cache.step(feed[:, t], state["kv"])
                        assert logits is not None, "step was not captured"
                        state["kv"].commit(1)
                    out.append(logits.float().cpu())
            state["kv"].free()
            return torch.stack(out), held

        padded, held_padded = run(lead=False)
        scratch, held_scratch = run(lead=True)
        assert torch.equal(padded, scratch)
        assert held_padded == [5, 5, 5]
        assert held_scratch == [5, 3, 1]


@needs_tiny
class TestSwappedRowsOnTheLm:
    """A row swapped out of the pool resumes with the K/V it left with.

    The real tiny LM on the paged fp32 path, three rows of very different
    prompt lengths, one swapped out mid-generation and back.
    """

    def _strategy(self):
        from oasr.engine.config import EngineConfig
        from oasr.engine.decode import Detokenizer, build_decode_strategy
        from oasr.models.loaders import load_pretrained
        from oasr.tokenizers import build_tokenizer

        loaded = load_pretrained(SPEECH_LLM_TINY, device="cpu", dtype=torch.float32)
        cfg = EngineConfig(
            ckpt_dir=SPEECH_LLM_TINY,
            service_mode="offline",
            max_new_tokens=24,
            decode_options={"kv_storage": "paged", "step_graphs": False},
        )
        detok = Detokenizer(tokenizer=build_tokenizer(loaded.tokenizer_spec))
        return build_decode_strategy("llm", cfg, detok, loaded.model), loaded.model

    def _decode(self, swap_at):
        from oasr.engine.generation import StepBudget
        from oasr.engine.request import Request

        strategy, model = self._strategy()
        torch.manual_seed(11)
        mel = torch.tensor([3000, 1500, 400])
        with torch.no_grad():
            enc, lens = model.encode_offline(torch.randn(3, 3000, 128), mel)
        reqs = [Request(audio=None, request_id=f"r{i}", streaming=False) for i in range(3)]
        strategy.begin_offline(reqs, enc, lens)
        kv = strategy._groups[0].state["kv"]
        held = [kv.held_pages(b) for b in range(3)]
        finals, tick = {}, 0
        while strategy.has_pending():
            if tick == swap_at:
                assert strategy._preempt_youngest([])
                assert [p.request.request_id for p in strategy._preempted] == ["r2"]
            for out in strategy.advance(StepBudget(max_steps=2)):
                if out.finished:
                    finals[out.request_id] = out.tokens[0]
            tick += 1
        pool = strategy.kv_manager().pool
        assert pool.num_free_blocks == pool.num_blocks
        return finals, held, strategy.preemptions

    def test_a_swapped_row_decodes_the_same_tokens(self):
        want, held, _ = self._decode(swap_at=None)
        got, _, swaps = self._decode(swap_at=3)
        assert swaps == 1
        assert held[0] > held[1] > held[2], "each row holds its own prompt, not the longest"
        assert got == want
