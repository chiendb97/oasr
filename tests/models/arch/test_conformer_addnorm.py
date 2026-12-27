"""The Conformer's fused residual add and its rollback (``OASR_FUSED_ADDNORM``).

A pre-norm macaron layer with a convolution module folds each residual add into
the layer norm that follows it (``oasr.add_layer_norm_residual``): one kernel
where there were two.  ``OASR_FUSED_ADDNORM=0`` builds the layer with separate
adds again, so a wrong transcript can be pinned on the fusion or cleared of it.
The switch is read once, at import, into ``_FUSED_ADDNORM_ENABLED``, and a layer
takes its value when it is built: nothing ran the "off" arm.
"""

from __future__ import annotations

import pytest
import torch
from helpers.quantization import tiny_conformer
from helpers.tolerances import tol

import oasr.models.conformer.model as conformer_model

pytestmark = pytest.mark.cuda


def _model(dtype: torch.dtype, fused: bool, monkeypatch) -> torch.nn.Module:
    monkeypatch.setattr(conformer_model, "_FUSED_ADDNORM_ENABLED", fused)
    model = tiny_conformer(output_size=64, attention_heads=4, linear_units=128)
    return model.to(device="cuda", dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_the_switch_decides_which_path_a_layer_is_built_with(dtype, monkeypatch):
    fused = _model(dtype, True, monkeypatch)
    plain = _model(dtype, False, monkeypatch)
    assert all(layer._fused_addnorm for layer in fused.encoder.encoders)
    assert not any(layer._fused_addnorm for layer in plain.encoder.encoders)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,frames", [(1, 67), (3, 200)])
def test_both_arms_encode_the_same(dtype, batch, frames, monkeypatch):
    fused = _model(dtype, True, monkeypatch)
    plain = _model(dtype, False, monkeypatch)
    # Same seed in `tiny_conformer`, so the same weights: only the path differs.
    for (name, a), (_, b) in zip(fused.state_dict().items(), plain.state_dict().items()):
        assert torch.equal(a, b), name

    torch.manual_seed(1)
    feats = torch.randn(batch, frames, 80, device="cuda", dtype=dtype)
    lengths = torch.tensor(
        [frames - 13 * i for i in range(batch)], device="cuda", dtype=torch.int32
    )
    with torch.no_grad():
        out_fused, len_fused = fused.forward_offline(feats, lengths)
        out_plain, len_plain = plain.forward_offline(feats, lengths)
    assert torch.equal(len_fused, len_plain)
    # The fused kernel adds before it normalizes, in fp32; the plain path rounds
    # the sum to the served dtype first.  Rounding, not a different function.
    for row, valid in enumerate(len_fused.tolist()):
        torch.testing.assert_close(
            out_fused[row, :valid].float(), out_plain[row, :valid].float(), **tol(dtype)
        )
