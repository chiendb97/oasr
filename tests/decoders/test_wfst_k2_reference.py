# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The GPU WFST search agrees with k2 on a real HLG and a real model's log-probs.

``ctc_wfst`` scored above CTC prefix beam search (4.31 vs 3.77 % on LibriSpeech
test-clean), and with no reference decoder to compare against, nothing could say
whether the search or the graph was at fault.  k2's ``intersect_dense_pruned``
is that reference: fed the log-probs the engine hands our decoder, over the same
``HLG.pt``, it must find the same best path -- so a WER gap is the graph's (its
closed vocabulary, its LM weight), and a search defect shows up here as a diff.
Blank-skip is turned off on our side, because k2 has none.
"""

from __future__ import annotations

import os

import pytest
import torch

# One search configuration for both decoders: k2's names, our defaults.
SEARCH_BEAM, OUTPUT_BEAM, MIN_ACTIVE, MAX_ACTIVE = 20.0, 8.0, 30, 10000
N_UTTS = 24


def _k2_best_word_ids(k2, hlg, logp: torch.Tensor) -> list:
    segments = torch.tensor([[0, 0, logp.size(0)]], dtype=torch.int32)
    lattice = k2.intersect_dense_pruned(
        hlg,
        k2.DenseFsaVec(logp.unsqueeze(0), segments),
        search_beam=SEARCH_BEAM,
        output_beam=OUTPUT_BEAM,
        min_active_states=MIN_ACTIVE,
        max_active_states=MAX_ACTIVE,
    )
    best = k2.shortest_path(lattice, use_double_scores=True)
    aux = best.aux_labels
    if isinstance(aux, k2.RaggedTensor):
        return [int(x) for x in aux.remove_values_leq(0).values.tolist()]
    return [int(x) for x in aux.tolist() if x > 0]


@pytest.mark.cuda
@pytest.mark.slow
def test_the_gpu_search_finds_k2s_best_path(ckpt_dir, lang_dir, wav_dir, monkeypatch):
    k2 = pytest.importorskip("k2")
    import soundfile as sf

    import oasr.decoder.wfst_decoder as wfst
    from oasr.decode import DecoderConfig
    from oasr.engine import ASREngine, EngineConfig

    captured = []
    real = wfst.WfstDecoderSearch.decode_offline_batch

    def capture(self, enc_out, enc_lengths):
        lengths = enc_lengths.tolist() if torch.is_tensor(enc_lengths) else list(enc_lengths)
        for row, n in enumerate(lengths):
            captured.append(enc_out[row, : int(n)].detach().float().clone())
        return real(self, enc_out, enc_lengths)

    monkeypatch.setattr(wfst.WfstDecoderSearch, "decode_offline_batch", capture)
    fst = os.path.join(lang_dir, "HLG.pt")
    engine = ASREngine(
        EngineConfig(
            ckpt_dir=ckpt_dir,
            service_mode="offline",
            max_batch_size=1,
            decoder_type="ctc_wfst",
            fst_path=fst,
            wfst_decoder_config=DecoderConfig(
                search_type="wfst",
                wfst_search_beam=SEARCH_BEAM,
                wfst_output_beam=OUTPUT_BEAM,
                wfst_min_active_states=MIN_ACTIVE,
                wfst_max_active_states=MAX_ACTIVE,
                wfst_blank_skip_thresh=1.0,
            ),
        )
    )
    files = sorted(f for f in os.listdir(wav_dir) if f.endswith(".wav"))[:N_UTTS]
    ours = []
    try:
        captured.clear()  # construction's warm-up decode is not one of ours
        for f in files:  # one at a time: the capture order is the file order
            wav = torch.from_numpy(sf.read(os.path.join(wav_dir, f), dtype="float32")[0])
            out = engine.transcribe_outputs([wav], streaming=False)[0]
            assert out.finish_reason != "error", f
            ours.append([int(w) for w in (out.tokens[0] if out.tokens else [])])
    finally:
        engine.shutdown()
    assert len(captured) == len(files)

    hlg = k2.Fsa.from_dict(torch.load(fst, map_location="cpu", weights_only=False)).to("cuda")
    theirs = [_k2_best_word_ids(k2, hlg, lp.cuda()) for lp in captured]
    diffs = [f for f, a, b in zip(files, ours, theirs, strict=True) if a != b]
    assert sum(map(len, ours)) > 10 * len(files), "decoded almost nothing: nothing was compared"
    assert not diffs, f"{len(diffs)}/{len(files)} best paths differ from k2's: {diffs[:5]}"
