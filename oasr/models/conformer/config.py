# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Conformer model configuration.

Follows the config pattern used in vLLM model_executor (e.g. dedicated
config dataclass) while matching Conformer hyperparameters from WeNet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping, Optional

from ..base import BaseModelConfig, CacheSpec, coerce_config
from ..decoders.transformer_decoder import TransformerDecoderConfig


@dataclass
class ConformerEncoderConfig:
    """Configuration for the Conformer encoder (WeNet-style defaults)."""

    # Input / output
    input_size: int = 80
    output_size: int = 256
    num_blocks: int = 12

    # Attention
    attention_heads: int = 4

    # Feed-forward
    linear_units: int = 2048

    # Conformer-specific
    positionwise_conv_kernel_size: int = 1
    macaron_style: bool = True
    use_cnn_module: bool = True
    cnn_module_kernel: int = 15
    causal: bool = False
    # Whether the weights were trained to be decoded chunk by chunk (WeNet's
    # ``use_dynamic_chunk``).  A model trained on whole utterances only still
    # *runs* chunk by chunk, and transcribes badly without saying why, so the
    # encoder declares ``streaming_kind == "none"`` for one.  True by default: a
    # config or a native bundle written before this field existed keeps streaming.
    chunk_trained: bool = True
    cnn_module_norm: str = "batch_norm"
    conv_bias: bool = True
    conv_norm_eps: float = 1e-5
    conv_inner_factor: int = 2

    # Normalization
    normalize_before: bool = True
    final_norm: bool = True
    layer_norm_type: str = "layer_norm"
    norm_eps: float = 1e-5

    # Activation (Conformer typically uses swish)
    activation_type: str = "swish"

    # Input layer / subsampling: "conv2d" (4x), "conv2d2", "conv2d6", "conv2d8"
    input_layer: str = "conv2d"
    # Whether to apply LayerNorm after the embed linear projection
    embed_layer_norm: bool = True
    # Positional encoding: "rel_pos" for Conformer
    pos_enc_layer_type: str = "rel_pos"

    # Optional (MQA/GQA; usually not used in Conformer)
    n_kv_head: Optional[int] = None
    head_dim: Optional[int] = None


@dataclass
class ConformerModelConfig(BaseModelConfig):
    """Top-level Conformer model config (encoder + CTC head + optional AED decoder)."""

    model_type: str = "conformer"
    encoder: ConformerEncoderConfig = field(default_factory=ConformerEncoderConfig)
    # For ASR: vocab_size for the CTC head (inherited from BaseModelConfig).
    # U2++ attention-decoder branch (CTC+AED rescoring).  ``None`` (default) is
    # a pure-CTC model; the WeNet converter fills this from ``train.yaml``'s
    # ``decoder_conf`` when the checkpoint carries a (bi)transformer decoder.
    # Its ``vocab_size`` is the *raw* (unpadded) vocab — the AED branch is
    # plain torch linears, not the 8-aligned CTC GEMM head.
    decoder: Optional[TransformerDecoderConfig] = None

    @property
    def cache_spec(self) -> CacheSpec:
        """Streaming-cache descriptor derived from the encoder hyperparameters.

        Mirrors :attr:`ConformerEncoder.cache_spec` (the live-module path the
        engine uses) so a model built from this config sizes identical caches.
        """
        enc = self.encoder
        n_kv_head = enc.n_kv_head if enc.n_kv_head is not None else enc.attention_heads
        head_dim = (
            enc.head_dim if enc.head_dim is not None else enc.output_size // enc.attention_heads
        )
        conv_kernel = enc.cnn_module_kernel if enc.use_cnn_module else 1
        return CacheSpec(
            num_layers=enc.num_blocks,
            n_kv_head=n_kv_head,
            head_dim=head_dim,
            hidden_dim=enc.output_size,
            conv_kernel_size=conv_kernel,
        )

    # Accept both flat upstream encoder fields and the native nested layout.
    # Dataclass coercion preserves required fields that lack class attributes.
    _from_dict_overrides: ClassVar[Mapping[str, Any]] = {
        "encoder": lambda d: coerce_config(ConformerEncoderConfig, d.get("encoder", d)),
    }
