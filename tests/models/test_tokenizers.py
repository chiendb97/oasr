# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the tokenizer axis (registry, specs, implementations) — no GPU."""

from __future__ import annotations

import random
import time

import pytest

from oasr.tokenizers import (
    DEFAULT_SPECIAL_IDS,
    SentencePieceTokenizer,
    SymbolTableTokenizer,
    Tokenizer,
    TokenizerSpec,
    build_tokenizer,
    list_tokenizers,
    register_tokenizer,
)

UNITS = "<blank> 0\n<unk> 1\n▁he 2\n▁hel 3\nlo 4\n▁wor 5\nld 6\n<sos/eos> 29\n"


@pytest.fixture
def units_file(tmp_path):
    p = tmp_path / "units.txt"
    p.write_text(UNITS, encoding="utf-8")
    return p


class TestRegistry:
    def test_builtins_registered(self):
        kinds = list_tokenizers()
        assert {"symbol_table", "sentencepiece", "huggingface"} <= set(kinds)

    def test_unknown_kind_raises(self):
        with pytest.raises(KeyError, match="Unknown tokenizer kind"):
            build_tokenizer(TokenizerSpec(kind="does-not-exist"))

    def test_custom_registration(self, units_file):
        class Fixed(SymbolTableTokenizer):
            pass

        register_tokenizer("fixed-test", lambda spec: Fixed(spec.files["table"]))
        try:
            tok = build_tokenizer(
                TokenizerSpec(kind="fixed-test", files={"table": str(units_file)})
            )
            assert isinstance(tok, Fixed)
        finally:
            from oasr.tokenizers import registry

            del registry._REGISTRY["fixed-test"]


class TestTokenizerSpec:
    def test_dict_round_trip(self):
        spec = TokenizerSpec(
            kind="symbol_table",
            files={"table": "/x/units.txt"},
            options={"special_ids": [0, 1]},
        )
        assert TokenizerSpec.from_dict(spec.to_dict()) == spec

    def test_special_ids_default_and_override(self):
        assert TokenizerSpec(kind="symbol_table").special_ids() == DEFAULT_SPECIAL_IDS
        spec = TokenizerSpec(kind="symbol_table", options={"special_ids": [0, 7]})
        assert spec.special_ids() == frozenset({0, 7})


class TestSymbolTable:
    def test_decode_matches_legacy_detokenizer(self, units_file):
        """Bit-compatibility with the historical Detokenizer behavior."""
        from oasr.engine.decode.detokenize import Detokenizer

        tok = build_tokenizer(TokenizerSpec(kind="symbol_table", files={"table": str(units_file)}))
        detok = Detokenizer(None, str(units_file))
        for ids in ([0, 2, 4, 1, 5, 6], [3, 4], [0, 1], [], [2, 999, 4]):
            assert tok.decode(ids) == detok.detokenize(ids)
        assert tok.decode([0, 2, 4, 1, 5, 6]) == "lo world"  # 2 stripped as special

    def test_special_ids_override(self, units_file):
        spec = TokenizerSpec(
            kind="symbol_table",
            files={"table": str(units_file)},
            options={"special_ids": [0, 1]},
        )
        tok = build_tokenizer(spec)
        # id 2 is a real token under the overridden special set.
        assert tok.decode([0, 2, 4]) == "helo"

    def test_vocab_size_and_encode(self, units_file):
        tok = SymbolTableTokenizer(str(units_file))
        assert tok.vocab_size == 30  # max id 29 + 1
        with pytest.raises(NotImplementedError):
            tok.encode("hello")

    def test_detokenizer_fallback_without_table(self):
        from oasr.engine.decode.detokenize import Detokenizer

        detok = Detokenizer(None, None)
        assert detok.detokenize([0, 5, 1, 7]) == "5 7"
        assert detok.tokenizer is None


class TestSentencePiece:
    @pytest.fixture(scope="class")
    def sp_model(self, tmp_path_factory):
        spm = pytest.importorskip("sentencepiece")
        d = tmp_path_factory.mktemp("spm")
        corpus = d / "corpus.txt"
        corpus.write_text("hello world\nhello there\nworld peace\n" * 20)
        spm.SentencePieceTrainer.Train(
            input=str(corpus),
            model_prefix=str(d / "bpe"),
            vocab_size=16,  # tiny corpus caps the trainable vocab
            model_type="unigram",
        )
        return d / "bpe.model"

    def test_encode_decode_round_trip(self, sp_model):
        tok = build_tokenizer(
            TokenizerSpec(
                kind="sentencepiece",
                files={"model": str(sp_model)},
                options={"special_ids": [0, 1, 2]},
            )
        )
        ids = tok.encode("hello world")
        assert ids and all(isinstance(i, int) for i in ids)
        assert tok.decode(ids) == "hello world"
        assert tok.vocab_size == 16
        assert tok.decode([]) == ""

    def test_decode_drops_ids_past_the_piece_count(self, sp_model):
        """A CTC head padded wider than the tokenizer must not crash decode.

        icefall's zipformer-large ships ``ctc_lo`` with 504 rows against a
        500-piece ``bpe.model``, so the beam search can legitimately emit a
        class that is not a piece. SentencePiece answers those with
        ``Out of range: piece id is out of range``; letting that propagate
        turns one junk frame into a failed request.
        """
        tok = build_tokenizer(
            TokenizerSpec(
                kind="sentencepiece",
                files={"model": str(sp_model)},
                options={"special_ids": [0, 1, 2]},
            )
        )
        ids = tok.encode("hello world")
        pad_id = tok.vocab_size + 3  # GEMM-alignment padding class
        assert tok.decode(ids + [pad_id]) == tok.decode(ids)
        assert tok.decode([pad_id]) == ""
        assert tok.decode([-1]) == ""

    NO_ENDS = {"bos_id": -1, "eos_id": -1}

    @pytest.mark.parametrize(
        "layout, markers",
        [
            ({}, {0, 1, 2}),  # SentencePiece's own: <unk>, <s>, </s>
            ({"unk_piece": "[UNK]", "bos_piece": "[BOS]", "eos_piece": "[EOS]"}, {0, 1, 2}),
            # icefall
            ({**NO_ENDS, "unk_id": 2, "user_defined_symbols": "<blk>,<sos/eos>"}, {0, 1, 2}),
            ({**NO_ENDS, "unk_id": 0}, {0}),  # NeMo: 1 and 2 are pieces like any other
        ],
    )
    def test_undeclared_special_ids_are_not_text(self, sp_model, tmp_path, layout, markers):
        """They were 0 to 2 in every model, and ``hello world`` was ``heoword`` in NeMo's."""
        import sentencepiece as spm

        spm.SentencePieceTrainer.Train(
            input=str(sp_model.with_name("corpus.txt")),
            model_prefix=str(tmp_path / "m"),
            vocab_size=13 + len(markers),
            **layout,
        )
        spec = TokenizerSpec(kind="sentencepiece", files={"model": str(tmp_path / "m.model")})
        tok = build_tokenizer(spec)
        assert tok.special_ids == markers
        assert tok.decode([*range(len(markers)), *tok.encode("hello world")]) == "hello world"

    def test_a_directory_is_an_error(self, sp_model):
        """Handed one, SentencePiece ends the process instead of raising."""
        with pytest.raises(IsADirectoryError, match="is a directory, not a SentencePiece model"):
            SentencePieceTokenizer(str(sp_model.parent))

    def test_first_difference_from_a_table(self, sp_model):
        tok = SentencePieceTokenizer(str(sp_model))
        pieces = [line.split("\t")[0] for line in open(sp_model.with_suffix(".vocab"))]
        # Specials spelled another way and ids past the last piece tell nothing.
        alike = dict(enumerate(["<blank>", "<unk>", "<sos/eos>", *pieces[3:], "#0", "#1"]))
        assert tok.first_difference(alike) is None
        assert tok.first_difference({}) is None
        assert tok.first_difference({**alike, 9: "x", 5: "y"}) == (5, "y", pieces[5])


class TestHuggingFace:
    @pytest.fixture(scope="class")
    def hf_tokenizer_json(self, tmp_path_factory):
        tokenizers = pytest.importorskip("tokenizers")
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}
        tok = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        path = tmp_path_factory.mktemp("hf") / "tokenizer.json"
        tok.save(str(path))
        return path

    def test_encode_decode(self, hf_tokenizer_json):
        tok = build_tokenizer(
            TokenizerSpec(kind="huggingface", files={"tokenizer": str(hf_tokenizer_json)})
        )
        assert tok.encode("hello world") == [2, 3]
        assert tok.decode([2, 3]) == "hello world"
        assert tok.vocab_size == 4


# ---------------------------------------------------------------------------
# Registry-wide contract
# ---------------------------------------------------------------------------


class TestTokenizerContract:
    """Properties every registered kind must hold, checked over the registry.

    Pure metadata + a symbol-table instance: no optional deps, no checkpoints, so
    this runs everywhere.  Instance-level behaviour for the dependency-bearing
    kinds is covered by the per-kind tests above.
    """

    def test_registry_has_the_documented_kinds(self):
        from oasr.tokenizers import list_tokenizers

        assert set(list_tokenizers()) == {
            "symbol_table",
            "sentencepiece",
            "huggingface",
            "whisper",
            "funasr_char",
        }

    def test_supports_encode_is_declared_per_kind(self):
        """``hasattr(tok, "encode")`` cannot answer this — ``encode`` is abstract
        on the ABC, so it is always present even where it raises."""
        from oasr.tokenizers import SymbolTableTokenizer
        from oasr.tokenizers.base import Tokenizer

        assert Tokenizer.supports_encode is True  # opt-out, not opt-in
        assert SymbolTableTokenizer.supports_encode is False
        assert hasattr(SymbolTableTokenizer, "encode"), "the misleading attribute is still there"

    def test_decode_only_kind_raises_from_encode(self, tmp_path):
        table = tmp_path / "units.txt"
        table.write_text("<blank> 0\n<unk> 1\n<sos/eos> 2\nhi 3\n")
        tok = SymbolTableTokenizer(str(table))
        assert not tok.supports_encode
        with pytest.raises(NotImplementedError):
            tok.encode("hi")

    def test_special_ids_are_what_decode_strips(self, tmp_path):
        """The contract: filtering by ``special_ids`` yields what decode keeps."""
        table = tmp_path / "units.txt"
        table.write_text("<blank> 0\n<unk> 1\n<sos/eos> 2\n▁he 3\nllo 4\n")
        tok = SymbolTableTokenizer(str(table))
        ids = [0, 3, 4, 2, 1]
        assert tok.decode(ids) == tok.decode([i for i in ids if i not in tok.special_ids])

    def test_vocab_size_is_stable_and_cheap(self, tmp_path):
        table = tmp_path / "units.txt"
        table.write_text("\n".join(f"p{i} {i}" for i in range(64)))
        tok = SymbolTableTokenizer(str(table))
        assert tok.vocab_size == 64 == tok.vocab_size  # repeat reads agree


class TestIncrementalDecode:
    """T3: a partial must not re-decode the whole prefix every time.

    The contract is that incremental decoding is *indistinguishable* from full
    decoding — concatenating every delta equals ``decode(all_ids)``, and
    ``state["text"]`` holds the full transcript at every step.  Any override
    that trades correctness for speed fails here.
    """

    def _drive(self, tok, ids, chunk):
        """Feed ``ids`` through ``decode_incremental`` in chunks of ``chunk``."""
        state = tok.new_decode_state()
        deltas = []
        for i in range(0, len(ids), chunk):
            deltas.append(tok.decode_incremental(ids[i : i + chunk], state))
        return deltas, state

    @pytest.mark.parametrize("chunk", [1, 2, 3, 100])
    def test_symbol_table_matches_full_decode(self, units_file, chunk):
        tok = build_tokenizer(TokenizerSpec(kind="symbol_table", files={"table": str(units_file)}))
        ids = [2, 4, 5, 6, 3, 4]
        deltas, state = self._drive(tok, ids, chunk)
        assert state["text"] == tok.decode(ids)
        assert "".join(deltas) == tok.decode(ids)

    def test_symbol_table_skips_special_ids_incrementally(self, units_file):
        tok = build_tokenizer(TokenizerSpec(kind="symbol_table", files={"table": str(units_file)}))
        ids = [0, 2, 4, 1, 5, 6, 0]
        _, state = self._drive(tok, ids, 2)
        assert state["text"] == tok.decode(ids)

    def test_symbol_table_is_actually_incremental(self, units_file):
        """Not just correct — it must stop re-decoding the prefix.

        ``symbol_table`` rendering is piece-local, so the override exists; the
        guard is that it never calls the O(prefix) ``decode``.
        """
        tok = build_tokenizer(TokenizerSpec(kind="symbol_table", files={"table": str(units_file)}))
        calls = []
        original = tok.decode
        tok.decode = lambda ids: (calls.append(len(list(ids))), original(ids))[1]
        self._drive(tok, [2, 4, 5, 6], 1)
        assert not calls, "the fast path fell back to a full decode"

    @pytest.mark.parametrize("chunk", [1, 3])
    def test_huggingface_matches_full_decode(self, chunk):
        tokenizers = pytest.importorskip("tokenizers")
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {"[UNK]": 0, "hello": 1, "world": 2, "again": 3, "and": 4}
        t = tokenizers.Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        t.pre_tokenizer = Whitespace()
        import tempfile
        from pathlib import Path

        d = Path(tempfile.mkdtemp())
        t.save(str(d / "tokenizer.json"))
        tok = build_tokenizer(
            TokenizerSpec(kind="huggingface", files={"tokenizer": str(d / "tokenizer.json")})
        )
        ids = [1, 2, 4, 3, 1, 2, 4, 3, 1, 2] * 6  # long enough to force re-anchoring
        deltas, state = self._drive(tok, ids, chunk)
        assert "".join(deltas) == tok.decode(ids)
        assert state["text"] == tok.decode(ids)

    def test_default_fallback_is_correct_for_every_kind(self, units_file):
        """A kind with no override still returns deltas that sum to the whole."""

        class NoOverride(SymbolTableTokenizer):
            # Force the base-class fallback path.
            decode_incremental = Tokenizer.decode_incremental
            new_decode_state = Tokenizer.new_decode_state

        tok = NoOverride(str(units_file))
        ids = [2, 4, 5, 6]
        deltas, state = self._drive(tok, ids, 2)
        assert "".join(deltas) == tok.decode(ids)
        assert state["text"] == tok.decode(ids)


class TestByteLevelCharacterSplits:
    """A character spanning several byte-level tokens (CJK, emoji, accents).

    The first tokens render as U+FFFD until the last one completes the
    character.  The windowed decode diffed that U+FFFD in, so the completing
    token's rendering no longer extended the previous one: it fell back to a
    full re-decode and returned the whole transcript as its piece.  Word
    timestamps for Whisper and Qwen then held U+FFFD "words" and duplicated
    text, while the final transcript stayed right.
    """

    TEXTS = ["你好，世界。今天天气很好。", " Hello 🎉 world, naïve café", "👨‍👩‍👧 Việt Nam " * 8]

    @pytest.fixture(scope="class")
    def tok(self, tmp_path_factory):
        """Byte-level BPE with no merges: every UTF-8 byte is its own token, so
        every non-ASCII character is split."""
        tokenizers = pytest.importorskip("tokenizers")
        from tokenizers import decoders, models, pre_tokenizers

        vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        t = tokenizers.Tokenizer(models.BPE(vocab=vocab, merges=[]))
        t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder = decoders.ByteLevel()
        path = tmp_path_factory.mktemp("bytelevel") / "tokenizer.json"
        t.save(str(path))
        return build_tokenizer(TokenizerSpec(kind="huggingface", files={"tokenizer": str(path)}))

    @pytest.mark.parametrize("text", TEXTS)
    def test_pieces_concatenate_to_the_text(self, tok, text):
        ids = tok.encode(text)
        assert len(ids) > len(text), "fixture must split characters"
        pieces = tok.token_pieces(ids)
        assert "".join(pieces) == tok.decode(ids) == text
        assert not [p for p in pieces if "\ufffd" in p]

    def test_a_character_belongs_to_the_token_that_completes_it(self, tok):
        ids = tok.encode("a你")
        assert tok.token_pieces(ids) == ["a", "", "", "你"]

    @pytest.mark.parametrize("chunk", [1, 2, 5])
    def test_state_text_is_the_decode_at_every_step(self, tok, chunk):
        ids = tok.encode(self.TEXTS[2])
        state, deltas = tok.new_decode_state(), []
        for i in range(0, len(ids), chunk):
            deltas.append(tok.decode_incremental(ids[i : i + chunk], state))
            assert state["text"] == tok.decode(ids[: i + chunk])
        assert "".join(deltas) == tok.decode(ids)

    def test_a_sequence_cut_mid_character_keeps_its_tail(self, tok):
        """A generation stopped at its cap: the tail is the last token's."""
        ids = tok.encode("ok 🎉")[:-1]
        pieces = tok.token_pieces(ids)
        assert "".join(pieces) == tok.decode(ids)
        assert pieces[-1].endswith("\ufffd")

    def test_a_split_character_does_not_force_a_full_decode(self, tok):
        """Every decode stays inside the bounded window, as for plain text."""
        ids = tok.encode("你好世界" * 40)
        widest = []
        original = tok.decode
        tok.decode = lambda chunk: (widest.append(len(chunk)), original(chunk))[1]
        try:
            tok.token_pieces(ids)
        finally:
            del tok.decode
        assert max(widest) <= 2 * tok._INCREMENTAL_WINDOW + 1


class TestFunASRCharPieces:
    """FunASR's abbreviation merge rewrites text an earlier token already rendered.

    ``token_pieces`` used to come from the base class's incremental re-render,
    which gave the rewritten prefix to the merging token: ``b b c`` became
    ``['b', 'BB', 'C']``, joining to ``bBBC``, and a sentence before it was
    repeated inside the second letter's piece.  Paraformer word timings are cut
    from these pieces.  The re-render was also quadratic: 1 s at 2000 tokens.
    """

    #: Every branch of ``sentence_postprocess``: CJK, digits, single letters,
    #: whole words, ``@@`` pieces (one empty), apostrophes, punctuation, the
    #: stripped tokens, and tokens holding a space.
    VOCAB = [
        "<blank>", "<s>", "</s>", "<unk>", "<OOV>",
        "b", "c", "x", "Z", "news", "we", "it's", "'",
        "你", "好", "打", "2", "0", "，", "。", "a1",
        "hel@@", "lo", "i@@", "@@", "e@@", "pho", "中 文", " ",
    ]  # fmt: skip

    @pytest.fixture(scope="class")
    def tok(self, tmp_path_factory):
        import json

        path = tmp_path_factory.mktemp("funasr") / "tokens.json"
        path.write_text(json.dumps(self.VOCAB, ensure_ascii=False), encoding="utf-8")
        return build_tokenizer(
            TokenizerSpec(
                kind="funasr_char", files={"tokens": str(path)}, options={"special_ids": [0, 1, 2]}
            )
        )

    def _ids(self, *tokens):
        return [self.VOCAB.index(t) for t in tokens]

    @pytest.mark.parametrize(
        "tokens,pieces",
        [
            (("b", "b", "c"), ["B", "B", "C"]),
            (("we", "b", "b", "c", "news"), ["we", " B", "B", "C", " news"]),
            (("你", "好", "b", "b", "c", "打"), ["你", "好", "B", "B", "C", "打"]),
            (("<s>", "b", "x", "</s>", "<unk>"), ["", "B", "X", "", ""]),
        ],
    )
    def test_an_abbreviation_gives_each_letter_to_its_own_token(self, tok, tokens, pieces):
        ids = self._ids(*tokens)
        assert tok.token_pieces(ids) == pieces
        assert "".join(pieces) == tok.decode(ids)

    def test_a_late_fragment_joins_the_token_that_completes_its_word(self, tok):
        """A pending ``@@`` piece is written after a later CJK character, so it
        cannot keep its own place in token order."""
        ids = self._ids("i@@", "打", "pho")
        assert tok.decode(ids) == "打ipho"
        assert tok.token_pieces(ids) == ["", "打", "ipho"]

    def test_pieces_join_to_decode_on_random_sequences(self, tok):
        rng = random.Random(14)
        for _ in range(20000):
            ids = [rng.randrange(-1, len(self.VOCAB) + 1) for _ in range(rng.randrange(0, 14))]
            pieces = tok.token_pieces(ids)
            assert len(pieces) == len(ids), ids
            assert "".join(pieces) == tok.decode(ids), ids

    def test_one_pass_not_a_render_per_token(self, tok):
        calls = []
        original = tok.decode
        tok.decode = lambda ids: (calls.append(len(ids)), original(ids))[1]
        try:
            tok.token_pieces(self._ids("we", "b", "b", "c", "hel@@", "lo") * 50)
        finally:
            del tok.decode
        assert not calls


class TestSentencePieceIncremental:
    """SentencePiece re-renders a bounded window, not the whole prefix (audit #27).

    It inherited the base class's whole-prefix re-decode: every streaming
    partial was linear in the transcript (5.5 ms at 12k tokens, per stream, per
    tick, under the GIL) and ``token_pieces`` quadratic (0.9 s at 2k tokens).
    The window has one coupling to get right that byte-level BPE does not:
    SentencePiece drops the ``▁`` of the first visible piece of whatever it
    decodes, so a window whose context renders nothing would lose the space
    before its next word.  The oracle throughout is ``decode`` itself.
    """

    CORPUS = (
        "the cat sat on the mat 你好世界 今天天气很好 hello 🎉 naïve café Việt Nam\n"
        "printing differs from most arts 東京 in the exhibition 😀 ok\n"
    ) * 40

    @pytest.fixture(scope="class")
    def models(self, tmp_path_factory):
        spm = pytest.importorskip("sentencepiece")
        d = tmp_path_factory.mktemp("spm_incremental")
        (d / "en.txt").write_text(
            "hello world\nhello there\nworld peace\nthe quick brown fox\n" * 30
        )
        (d / "mixed.txt").write_text(self.CORPUS)
        # ``hard_vocab_limit=False``: how many pieces a corpus this small can
        # yield differs between sentencepiece releases (28 on 0.2.1, 26 on
        # 0.2.2), and a hard limit above it refuses to train.  Nothing below
        # depends on the exact size.
        spm.SentencePieceTrainer.Train(
            input=str(d / "en.txt"),
            model_prefix=str(d / "uni"),
            vocab_size=28,
            hard_vocab_limit=False,
            model_type="unigram",
        )
        # Byte fallback: characters outside the vocabulary arrive as UTF-8 byte
        # pieces, which render only once the character is complete.
        spm.SentencePieceTrainer.Train(
            input=str(d / "mixed.txt"),
            model_prefix=str(d / "bf"),
            vocab_size=400,
            hard_vocab_limit=False,
            model_type="bpe",
            byte_fallback=True,
            character_coverage=0.98,
            control_symbols=["<ctl>"],
            user_defined_symbols=["<user>"],
        )
        return {"unigram": str(d / "uni.model"), "byte_fallback": str(d / "bf.model")}

    @staticmethod
    def _tok(path):
        from oasr.tokenizers import SentencePieceTokenizer

        return SentencePieceTokenizer(path)

    @staticmethod
    def _sequences(tok, seed):
        """Random ids (specials and out-of-range ones included) and the traps."""
        rng = random.Random(seed)
        sp, n = tok._sp, tok.vocab_size
        seqs = [[rng.randrange(n + 3) for _ in range(rng.choice([40, 150]))] for _ in range(4)]
        words = [
            i for i in range(n) if sp.IdToPiece(i).startswith("▁") and len(sp.IdToPiece(i)) > 1
        ]
        silent = [0, 1, 2] + [i for i in range(n) if sp.IsControl(i)]
        visible = tok.encode("hello world the cat")
        # A word after more silent ids than the window holds: the window is then
        # nothing but ids that render nothing, so on its own it would render
        # that word without the space ``decode`` gives it.
        seqs.append(visible + [rng.choice(silent) for _ in range(50)] + words[:3] + visible)
        seqs.append(tok.encode(TestSentencePieceIncremental.CORPUS[:2000]))
        return seqs

    @pytest.mark.parametrize("kind", ["unigram", "byte_fallback"])
    @pytest.mark.parametrize("chunk", [1, 3, 17])
    def test_matches_full_decode_at_every_step(self, models, kind, chunk):
        tok = self._tok(models[kind])
        for ids in self._sequences(tok, seed=chunk):
            state, deltas = tok.new_decode_state(), []
            for i in range(0, len(ids), chunk):
                deltas.append(tok.decode_incremental(ids[i : i + chunk], state))
                assert state["text"] == tok.decode(ids[: i + chunk]), f"after {i + chunk} ids"
            # Deltas never re-emit text: what they add up to is a prefix of the
            # transcript, short of it only by bytes of a character in progress.
            emitted = "".join(deltas)
            assert state["text"].startswith(emitted)
            assert set(state["text"][len(emitted) :]) <= {"\ufffd"}

    @pytest.mark.parametrize("kind", ["unigram", "byte_fallback"])
    def test_pieces_concatenate_to_the_text(self, models, kind):
        """Byte fallback was also *wrong* before the window, not just slow.

        Re-rendering the prefix turns a byte piece's U+FFFD into its character
        once the last byte arrives, which the whole-prefix diff reads as a
        rewrite -- and it then returned the entire transcript as that token's
        piece, so the pieces repeated the text.
        """
        tok = self._tok(models[kind])
        for ids in self._sequences(tok, seed=7):
            assert "".join(tok.token_pieces(ids)) == tok.decode(ids)
        text = "你好 world 今天 the cat 🎉 sat 東京 ok"
        ids = tok.encode(text)
        pieces = tok.token_pieces(ids)
        assert "".join(pieces) == tok.decode(ids)
        if kind == "byte_fallback":  # without it, these characters encode as <unk>
            assert "".join(pieces) == text
            assert not [p for p in pieces if "\ufffd" in p], "a split character leaked as U+FFFD"

    def test_the_word_after_a_silent_run_keeps_its_space(self, models):
        tok = self._tok(models["unigram"])
        the = tok._sp.PieceToId("▁the")
        ids = tok.encode("hello world") + [0] * 50 + [the]
        assert tok.decode(ids).endswith("world the")
        assert "".join(tok.token_pieces(ids)) == tok.decode(ids)

    @pytest.mark.parametrize("kind", ["unigram", "byte_fallback"])
    def test_every_decode_stays_inside_the_window(self, models, kind):
        """The cost model, deterministically: no call decodes more than the window.

        Re-decoding the prefix is what made a partial linear in the transcript,
        so the span each ``decode`` sees is the thing to bound -- not a timing.
        """
        tok = self._tok(models[kind])
        ids = (tok.encode(self.CORPUS) * 3)[:3000]
        widest = []
        original = tok.decode
        tok.decode = lambda chunk: (widest.append(len(chunk)), original(chunk))[1]
        try:
            tok.token_pieces(ids)
            state = tok.new_decode_state()
            for i in range(0, len(ids), 4):
                tok.decode_incremental(ids[i : i + 4], state)
        finally:
            del tok.decode
        # The window, the ids of one call, and the primer in front of it.
        assert max(widest) <= 2 * tok._INCREMENTAL_WINDOW + 4 + 1

    @pytest.mark.requires_assets("STREAMING_ZIPFORMER_CKPT")
    def test_the_icefall_bpe_model(self):
        """The real ``lang_bpe_500/bpe.model`` the streaming Zipformer ships."""
        import os

        import assets

        ckpt = assets.require("STREAMING_ZIPFORMER_CKPT")
        tok = self._tok(os.path.join(ckpt, "data", "lang_bpe_500", "bpe.model"))
        rng = random.Random(0)
        ids = [rng.randrange(tok.vocab_size + 4) for _ in range(1200)]
        ids += tok.encode("PRINTING IN THE ONLY SENSE WITH WHICH WE ARE AT PRESENT CONCERNED")
        for chunk in (1, 4):
            state = tok.new_decode_state()
            for i in range(0, len(ids), chunk):
                tok.decode_incremental(ids[i : i + chunk], state)
                assert state["text"] == tok.decode(ids[: i + chunk]), f"after {i + chunk} ids"
        assert "".join(tok.token_pieces(ids)) == tok.decode(ids)


# ---------------------------------------------------------------------------
# The two incremental-decode properties ``TestIncrementalDecode`` does not cover
#
# Correctness -- deltas concatenating to ``decode(all_ids)`` and ``state["text"]``
# holding the transcript at every step -- is asserted above, against every
# registered kind.  What used to live in ``test_incremental_detokenize.py`` and
# is *not* covered there is the cost model and the state's independence.
# ---------------------------------------------------------------------------


PIECES = [
    "▁the",
    "▁quick",
    "▁brown",
    "▁fox",
    "s",
    "ing",
    "ed",
    "▁a",
    "▁of",
    "▁print",
    "er",
    "▁and",
    "▁to",
    "'",
    "▁",
    "▁in",
    "▁i",
]
SPECIAL = 99


def _tok() -> SymbolTableTokenizer:
    tok = SymbolTableTokenizer.__new__(SymbolTableTokenizer)
    tok._table = dict(enumerate(PIECES))
    tok._special_ids = {SPECIAL}
    return tok


def _feed(tok, ids, step):
    """Drive decode_incremental in ``step``-sized chunks -> (deltas, state)."""
    state, out = {}, ""
    for i in range(0, len(ids), step):
        out += tok.decode_incremental(ids[i : i + step], state)
    return out, state


class TestCostIsFlatInTranscriptLength:
    def test_per_partial_cost_does_not_grow_with_the_transcript(self):
        """The regression this file exists for.

        Times a fixed 4-token append against a short prefix and a long one. The
        old implementation was ~13x slower on the long prefix; a correct
        incremental one is flat. The threshold is loose because this is a timing
        test — it is there to catch a return to *linear*, not to police jitter.
        """
        tok = _tok()
        rng = random.Random(0)

        def per_append_us(prefix_tokens: int) -> float:
            best = None
            for _ in range(5):
                state = {}
                tok.decode_incremental(
                    [rng.randrange(len(PIECES)) for _ in range(prefix_tokens)], state
                )
                add = [rng.randrange(len(PIECES)) for _ in range(4)]
                t0 = time.perf_counter()
                for _ in range(300):
                    tok.decode_incremental(add, state)
                us = (time.perf_counter() - t0) / 300 * 1e6
                best = us if best is None else min(best, us)
            return best

        short = per_append_us(20)
        long = per_append_us(6400)
        assert long < short * 4, (
            f"per-partial cost grew {long / short:.1f}x from a 20-token prefix "
            f"({short:.2f} us) to a 6400-token one ({long:.2f} us) — "
            f"decode_incremental is linear in the transcript again"
        )


class TestStateIsSelfContained:
    def test_a_resumed_state_keeps_rendering_correctly(self):
        """The engine carries this dict across ticks; nothing may live outside it."""
        tok = _tok()
        rng = random.Random(3)
        ids = [rng.randrange(len(PIECES)) for _ in range(50)]
        state = {}
        for i in range(0, len(ids), 5):
            state = dict(state)  # as if it round-tripped through the request
            tok.decode_incremental(ids[i : i + 5], state)
        assert state["text"] == tok.decode(ids)
