# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
#
# The arithmetic below follows torchaudio's ``melscale_fbanks`` operation for
# operation, so the table is bit-identical to the one it built.  torchaudio is
# BSD-2-Clause, Copyright (c) 2017 Facebook Inc. (Soumith Chintala); see NOTICE
# and THIRD_PARTY_LICENSES.md.
"""The Slaney mel filterbank the Whisper and Nemotron frontends project onto.

It used to come from ``torchaudio.functional.melscale_fbanks(norm="slaney",
mel_scale="slaney")``.  torchaudio's last release is 2.11, and ``import
torchaudio`` loads a compiled extension that does not load against torch
2.12, so with the packages PyPI resolves for ``oasr-server`` every Whisper and
Nemotron request failed on the import.  The table is ~40 lines of arithmetic;
owning it removes torchaudio from the serving path.

It is also ``librosa.filters.mel``'s table (librosa is where torchaudio took
it from), which is what Whisper's assets and the Hugging Face feature
extractors ship.
"""

from __future__ import annotations

import math

import torch

__all__ = ["slaney_mel_filterbank"]

# The Slaney scale: linear below 1 kHz (200/3 Hz per mel), logarithmic above.
_F_MIN = 0.0
_F_SP = 200.0 / 3
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = (_MIN_LOG_HZ - _F_MIN) / _F_SP
_LOGSTEP = math.log(6.4) / 27.0


def _hz_to_mel(freq: float) -> float:
    mels = (freq - _F_MIN) / _F_SP
    if freq >= _MIN_LOG_HZ:
        mels = _MIN_LOG_MEL + math.log(freq / _MIN_LOG_HZ) / _LOGSTEP
    return mels


def _mel_to_hz(mels: torch.Tensor) -> torch.Tensor:
    freqs = _F_MIN + _F_SP * mels
    log_t = mels >= _MIN_LOG_MEL
    freqs[log_t] = _MIN_LOG_HZ * torch.exp(_LOGSTEP * (mels[log_t] - _MIN_LOG_MEL))
    return freqs


def slaney_mel_filterbank(
    n_freqs: int, n_mels: int, sample_rate: int, f_min: float = 0.0, f_max: float | None = None
) -> torch.Tensor:
    """Slaney-scale, Slaney-normalized triangular filters, ``(n_freqs, n_mels)`` fp32 on CPU.

    Frequency-major, as torchaudio returned it: ``spectrum @ fb`` projects a
    ``(..., n_freqs)`` power spectrum onto the mel bins.  *f_max* defaults to
    Nyquist.  Each filter is divided by its bandwidth (area normalization), so
    not every peak is 1 -- the librosa convention the checkpoints were trained on.
    """
    if f_max is None:
        f_max = sample_rate / 2.0
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    f_pts = _mel_to_hz(m_pts)

    # Overlapping triangles: each filter rises from point i to i+1, falls to i+2.
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = torch.max(torch.zeros(1), torch.min(down_slopes, up_slopes))

    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb *= enorm.unsqueeze(0)
    if (fb.max(dim=0).values == 0.0).any():
        raise ValueError(
            f"a mel filter is empty: n_mels={n_mels} is too many for n_freqs={n_freqs}"
        )
    return fb
