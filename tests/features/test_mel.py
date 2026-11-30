# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The in-tree Slaney mel filterbank is the table torchaudio and librosa build.

Whisper and Nemotron used to take it from ``torchaudio.functional.
melscale_fbanks``; torchaudio's last release does not load against torch 2.12,
so a PyPI install failed every request to either model.  The table must not
move by a bit: both checkpoints were trained on it.
"""

from __future__ import annotations

import pytest
import torch

from oasr.features.mel import slaney_mel_filterbank

# (n_fft, n_mels, sample_rate): Whisper (80 and large-v3's 128 bins at n_fft 400),
# Nemotron (128 at n_fft 512), and two that no shipped model uses.
CONFIGS = [
    (400, 80, 16000),
    (400, 128, 16000),
    (512, 128, 16000),
    (512, 80, 8000),
    (1024, 64, 22050),
]


def _torchaudio_melscale_fbanks():
    """torchaudio's function, or None.  Its import can raise OSError, not only
    ImportError -- a build for another torch fails to load its extension."""
    try:
        from torchaudio.functional import melscale_fbanks
    except Exception:  # noqa: BLE001 - any failure to import means "no oracle here"
        return None
    return melscale_fbanks


@pytest.mark.parametrize("n_fft, n_mels, sr", CONFIGS)
def test_bit_identical_to_torchaudio(n_fft, n_mels, sr):
    melscale_fbanks = _torchaudio_melscale_fbanks()
    if melscale_fbanks is None:
        pytest.skip("torchaudio is not importable here")
    ref = melscale_fbanks(
        n_fft // 2 + 1, 0.0, sr / 2.0, n_mels, sr, norm="slaney", mel_scale="slaney"
    )
    assert torch.equal(slaney_mel_filterbank(n_fft // 2 + 1, n_mels, sr), ref)


@pytest.mark.parametrize("n_fft, n_mels, sr", CONFIGS)
def test_matches_librosa(n_fft, n_mels, sr):
    """librosa computes in fp64 and is the upstream of both; the fp32 table is
    within accumulation-order error of it."""
    librosa = pytest.importorskip("librosa")
    ref = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)  # (n_mels, n_freqs)
    ours = slaney_mel_filterbank(n_fft // 2 + 1, n_mels, sr).t().double()
    assert torch.allclose(ours, torch.from_numpy(ref).double(), rtol=0, atol=1e-6)


def test_shape_orientation_and_area_normalization():
    fb = slaney_mel_filterbank(201, 80, 16000)
    assert fb.shape == (201, 80) and fb.dtype == torch.float32 and fb.device.type == "cpu"
    assert (fb >= 0).all() and (fb.max(dim=0).values > 0).all()
    # Slaney normalization: each triangle is scaled to unit area in Hz, so the
    # wide high-frequency filters have lower peaks than the narrow low ones.
    peaks = fb.max(dim=0).values
    assert peaks[-1] < peaks[0]


def test_an_empty_filter_is_refused():
    with pytest.raises(ValueError, match="mel filter is empty"):
        slaney_mel_filterbank(33, 128, 16000)
