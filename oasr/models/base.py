# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Architecture-agnostic base classes for OASR ASR models.

This module defines the contract the inference engine relies on, so new
encoder architectures (Transformer, Branchformer, …) and decode heads (CTC,
Transducer, AED) can be added by *subclassing* rather than by editing the
engine.  The layering mirrors vLLM / SGLang ``model_executor``: small reusable
layers (:mod:`oasr.layers`) compose into an encoder (:class:`BaseEncoder`) plus
a head (:class:`BaseHead`), wrapped by a model (:class:`BaseAsrModel`) that the
engine drives through a stable interface.

What the engine touches on **every** model:

* :meth:`BaseAsrModel.from_config` / :meth:`load_weights` — construction;
* :attr:`BaseAsrModel.capabilities` / :attr:`default_decode_type` — which decode
  families this checkpoint can serve, and which one to run by default;
* :attr:`BaseAsrModel.cache_spec` (``None`` for offline-only encoders) and
  ``encoder.streaming_kind`` / ``subsampling_rate`` / ``right_context`` — cache
  sizing and streaming geometry;
* :meth:`encode_offline` (raw hidden) and/or the fused
  :meth:`forward_offline` / :meth:`forward_offline_packed` /
  :meth:`forward_chunk_paged` — which of these is called depends on the active
  strategy's ``consumes``.

Beyond that, **each decode family reaches for its own surface** — ``model.decoder``,
``model.joiner``, ``model.predict``/``nar_decode``, specific ``model.config`` fields.
That per-family requirement is not prose here: it is the declarative table in
:mod:`oasr.models.interfaces` (``CAPABILITIES``), which
``build_decode_strategy`` validates every model against once, and which
``tests/test_model_contract.py`` checks against every registered architecture.  Read
that table for the authoritative list; keep it in sync when a family's needs change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
from torch import nn

if TYPE_CHECKING:
    from oasr.cache.paged_kv import PagedKVCache
    from oasr.cache.slot_cnn import SlotCnnCache
    from oasr.cache.state import SlotTensor, StreamStateSpec
    from oasr.models.decoders import BaseDecoder
    from oasr.quantization.layout import QuantLayout

# Streaming-cache model an encoder uses, read by the engine to select a
# ``StreamingEncoderBackend``.  Values: "paged" (engine paged-KV + slot-CNN),
# "slot" (engine slot cache over the encoder's declared fixed-extent state),
# "stateful" (per-request state lists), or "none" (offline-only).
# Kept a plain ``str``.
StreamingKind = str

# Decode-path selector, resolved to a registered ``DecodeStrategy`` by
# ``oasr.engine.decode.build_decode_strategy``.  Kept a plain ``str`` so heads and
# decoders can declare it without importing an enum.  Wired families: "ctc"
# (splitting into ``ctc_cuda`` / ``ctc_wfst`` on ``EngineConfig.decoder_type``),
# "transducer", "ctc_aed_rescoring", "aed", "llm", "paraformer".
DecodeType = str


@dataclass(frozen=True)
class CacheSpec:
    """Architecture-agnostic descriptor the engine needs to size streaming caches.

    Replaces the engine reaching into Conformer-specific config fields.  An
    encoder with no convolutional left-context (e.g. a plain Transformer)
    reports ``conv_kernel_size == 1`` → zero CNN-cache frames.

    ``stream_states`` is the general form of ``conv_kernel_size``: any *further*
    fixed-extent per-stream tensor the encoder carries across chunks, declared
    rather than special-cased.  Nemotron's three subsampling-stage tails arrive
    this way; Conformer and Zipformer declare none and the axis costs them
    nothing.  See ``oasr/cache/state.py`` for why the single hardcoded CNN cache
    was not general enough.

    ``fixed_attention_window`` says the encoder's attention span is a **trained
    constant** rather than "as much history as fits" (Nemotron's
    ``sliding_window``).  It lets the engine pre-fill the paged K/V window at
    admission so every stream reports the same key length from its first chunk,
    which is what makes one shared relative-position table — and one CUDA graph
    per batch size — correct.  ``None`` keeps the grow-then-evict behaviour every
    other encoder has.

    ``cross_attention_len`` is the one decoder-only field (read from a model's
    ``decoder_cache_spec``): the fixed per-row cross-attention K/V an AED
    decoder carries next to its self-attention — the encoder output it attends,
    written once at prefill and never appended to.  With paged decoder KV it is
    paged into the same pool, so it counts toward each row's footprint there;
    ``0`` for a decoder with no cross-attention cache.
    """

    num_layers: int
    n_kv_head: int
    head_dim: int
    hidden_dim: int
    conv_kernel_size: int = 1
    stream_states: Tuple["StreamStateSpec", ...] = ()
    fixed_attention_window: Optional[int] = None
    cross_attention_len: int = 0


@dataclass
class LoadReport:
    """Weight-load accounting returned by :meth:`BaseAsrModel.load_weights`.

    Kills silent weight drops: every checkpoint key is either *mapped* into the
    model or listed in *dropped*; *missing* holds model keys the checkpoint did
    not fill (beyond declared computed buffers).  The registry cross-references
    *dropped* against the converter's ``expected_unused_prefixes`` /
    ``capability_drop_hints`` and logs a warning naming any capability lost.
    """

    mapped: List[str] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{len(self.mapped)} tensors loaded"]
        if self.dropped:
            parts.append(f"{len(self.dropped)} checkpoint tensors dropped")
        if self.missing:
            parts.append(f"{len(self.missing)} model tensors not filled")
        return "LoadReport: " + ", ".join(parts)

    @classmethod
    def build(
        cls,
        loaded: Mapping[str, Any],
        missing: Sequence[str],
        unexpected: Sequence[str],
        dropped: Optional[Sequence[str]] = None,
        expected_missing: Sequence[str] = (),
    ) -> "LoadReport":
        """Assemble a report from a ``load_state_dict`` result.

        One builder because the six models disagreed on two things that matter.
        *Membership*: four tested ``k not in unexpected`` against a **list**, so
        the accounting was O(n²) in checkpoint size — noticeable on an 8 B
        model. *Completeness*: only two folded ``unexpected`` into ``dropped``,
        so for the other four the registry's capability-drop check never saw the
        keys the model actually refused, which is exactly the silent weight drop
        :class:`LoadReport` exists to prevent.

        ``expected_missing`` names model keys a checkpoint is not required to
        fill (computed buffers such as Conformer's ``pos_enc.pe``); they are
        filtered out rather than reported.
        """
        unexpected_set = set(unexpected)
        skip = set(expected_missing)
        return cls(
            mapped=[k for k in loaded if k not in unexpected_set],
            dropped=list(dropped or ()) + list(unexpected),
            missing=[k for k in missing if k not in skip],
        )


#: Bias given to padding rows of an aligned output projection.  Large enough
#: that ``exp`` underflows to 0 in fp16 (whose max is 65504, so this is
#: representable), small enough not to be an inf that could make a softmax
#: denominator NaN.
PAD_LOGIT = -1e4


#: Dtypes a model computes in.  Quantized storage (int8, float8, packed fp4)
#: is not one of them, which is why "the first parameter's dtype" is not the
#: model's dtype once a layer is quantized.
COMPUTE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def first_compute_parameter(module: nn.Module) -> torch.Tensor:
    """The first parameter of *module* held in a compute dtype.

    Use it, not ``next(module.parameters())``, to infer the dtype (and device)
    a module runs in: a quantized layer's ``weight`` is int8 or float8 storage.
    Raises ``StopIteration`` if there is none.
    """
    return next(p for p in module.parameters() if p.dtype in COMPUTE_DTYPES)


def align_out_features(out_features: int, alignment: int = 8) -> int:
    """Round an output width up to what the GEMM kernels can address.

    CUTLASS 2.x alignment-8 iterators reject an unpadded vocabulary outright,
    so a projection of that width has no kernel at all.  Padding it is how the
    gap gets *closed* — the alternative, routing the call to torch, leaves the
    model permanently off the kernel path and hides the fact.
    """
    return ((out_features + alignment - 1) // alignment) * alignment


def init_pad_rows(projection: Any, raw_out_features: int) -> None:
    """Neutralize the padding rows of a freshly constructed aligned projection.

    :func:`pad_output_projection` establishes "a padding class can never win an
    argmax" when a *checkpoint* is loaded.  A module that has only been
    constructed has random values there, so the invariant would hold by load
    order rather than by construction — and a test (or any consumer that loads a
    state dict non-strictly) can observe a padding class winning.  Setting the
    rows here makes it true unconditionally; a subsequent load overwrites them
    with the same values.
    """
    with torch.no_grad():
        if projection.weight.shape[0] > raw_out_features:
            projection.weight[raw_out_features:].zero_()
        bias = getattr(projection, "bias", None)
        if bias is not None and bias.shape[0] > raw_out_features:
            bias[raw_out_features:].fill_(PAD_LOGIT)


def pad_output_projection(
    state_dict: MutableMapping[str, torch.Tensor],
    prefix: str,
    target_out: int,
) -> None:
    """Widen an output projection in a checkpoint to ``target_out`` rows, in place.

    Alignment happens **here**, when the checkpoint is loaded, rather than as a
    pad-and-slice inside the layer: the released weights keep their true width,
    the waist's :class:`~oasr.layers.linear.Linear` stays a plain projection,
    and the cost is paid once instead of per forward.

    Padding rows get zero weights and a :data:`PAD_LOGIT` bias, so a
    padding class emits a logit far below any real one and can never win an
    argmax or take meaningful mass in a softmax.  Zeroing the bias too — the
    obvious thing, and what this codebase did first — leaves the pad classes
    at logit ``0.0``, which beats every real class whenever they are all
    negative.  It has never been observed to bite, but it is free to rule out.

    ``prefix`` names the projection (``"decoder.output_layer."``); missing keys
    and already-wide keys are left alone, so this is safe to call
    unconditionally and safe to call on a native checkpoint that was already
    saved padded.
    """
    weight = state_dict.get(prefix + "weight")
    if weight is None or weight.shape[0] >= target_out:
        return
    pad = target_out - weight.shape[0]
    state_dict[prefix + "weight"] = torch.cat(
        [weight, weight.new_zeros(pad, weight.shape[1])], dim=0
    )
    bias = state_dict.get(prefix + "bias")
    if bias is not None:
        state_dict[prefix + "bias"] = torch.cat([bias, bias.new_full((pad,), PAD_LOGIT)], dim=0)


def coerce_config(cls: type, d: Mapping[str, Any]) -> Any:
    """Build dataclass ``cls`` from ``d``, coercing values by declared field type.

    The native checkpoint format writes configs with a generic ``asdict``
    (:mod:`oasr.checkpoints.native`) but every config hand-wrote the read side, in
    **four** different spellings of "filter to known fields": ``__dataclass_fields__``,
    ``hasattr(SomeConfig, k)`` (which admits properties and methods, and misses a field
    declared without a default — such a field is not a class attribute), a hardcoded
    ``known`` tuple of field names, and two of the six additionally hand-restoring
    tuples with ``tuple(v) if isinstance(v, list) else v``.

    None of them was losing data at the time this was written — checked, rather than
    assumed: no config had a defaultless field, ``ConformerEncoderConfig`` exposed no
    public non-field attribute, and the two configs with ``Tuple`` fields were the two
    that hand-restored them.  The problem is that each spelling fails on the *next*
    edit, differently and quietly: add a field and the hardcoded tuple drops it (it
    already omitted ``model_type`` / ``encoder_type``); add a ``Tuple`` field to a config
    without the ad-hoc restore and it comes back a ``list``, which compares unequal and
    breaks anything that indexes it as a tuple; add a property whose name collides with
    a checkpoint key and ``hasattr`` lets it through into the constructor.  One reader
    driven by the declared types removes the class of bug instead of the instances, and
    ``tests/test_config_round_trip.py`` now pins it for every registered architecture.

    Coercions, all derived from the annotation rather than from the value:

    * ``Tuple[X, ...]`` → ``tuple`` (JSON has no tuples, so every tuple field came
      back as a list — the reason two configs carried an ad-hoc
      ``tuple(v) if isinstance(v, list) else v``);
    * ``List[X]`` / ``Tuple[X, Y]`` → elements coerced recursively, which is how
      ``List[Tuple[int, int]]`` (Whisper's ``forced_decoder_ids``) round-trips;
    * a nested dataclass → recursed into;
    * ``Optional[X]`` → ``None`` passes through, anything else coerces to ``X``;
    * ``Any`` and primitives → left alone.

    Unknown keys are ignored (checkpoint configs legitimately carry extra keys).
    A field whose declared type cannot be resolved is passed through untouched
    rather than raising: a config is data, and refusing to load one because an
    annotation is exotic would be worse than under-coercing it.
    """
    import dataclasses
    import typing

    try:
        hints = typing.get_type_hints(cls)
    except Exception:  # pragma: no cover - unresolvable forward refs
        hints = {}

    overrides = getattr(cls, "_from_dict_overrides", {})
    kwargs: dict = {}
    for name in getattr(cls, "__dataclass_fields__", {}):
        if name in overrides:
            hook = overrides[name]
            if (out := hook(d)) is not _UNSET:
                kwargs[name] = out
            continue
        if name not in d:
            continue
        kwargs[name] = _coerce_value(hints.get(name, typing.Any), d[name], dataclasses, typing)
    return cls(**kwargs)


class _Unset:
    """Sentinel: an override hook declining to supply a value."""


_UNSET = _Unset()


def _coerce_value(hint: Any, value: Any, dataclasses, typing) -> Any:
    """Coerce one JSON value against one declared type hint."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)

    # Optional[X] / Union[...]: None passes through; otherwise try the first
    # non-None member.  Configs do not use genuinely ambiguous unions.
    if origin is typing.Union:
        if value is None:
            return None
        for arg in args:
            if arg is not type(None):
                return _coerce_value(arg, value, dataclasses, typing)
        return value

    if origin in (tuple, list) and isinstance(value, (list, tuple)):
        # Tuple[X, ...] is homogeneous; Tuple[X, Y] is positional.
        if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
            elem_hints = [args[0]] * len(value)
        elif origin is tuple and args:
            elem_hints = list(args)
        elif args:
            elem_hints = [args[0]] * len(value)
        else:
            elem_hints = [typing.Any] * len(value)
        coerced = [_coerce_value(h, v, dataclasses, typing) for h, v in zip(elem_hints, value)]
        return tuple(coerced) if origin is tuple else coerced

    if dataclasses.is_dataclass(hint) and isinstance(value, Mapping):
        return coerce_config(hint, value)

    return value


@dataclass
class BaseModelConfig:
    """Common model-config fields shared by every architecture.

    Architecture-specific configs subclass this and add their own
    hyperparameters (e.g. :class:`~oasr.models.conformer.ConformerModelConfig`).
    ``model_type`` keys the model registry; ``vocab_size`` is read by the engine
    and the serving layer.

    :meth:`from_dict` is inherited and type-driven (see :func:`coerce_config`), so a
    subclass normally needs no reader at all.  Override
    :attr:`_from_dict_overrides` — ``{field_name: hook(full_dict) -> value}`` — only
    for a field the annotation cannot describe: a polymorphic one
    (``TransducerModelConfig.encoder``, whose class depends on a sibling
    ``encoder_type`` key) or one read from a legacy flat layout.
    """

    model_type: str = "base"
    vocab_size: Optional[int] = None

    #: ``{field: hook(source_dict) -> value | _UNSET}``.  See the class docstring.
    _from_dict_overrides: ClassVar[Mapping[str, Any]] = {}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BaseModelConfig":
        """Build from a native ``oasr_config.json`` (or any superset dict)."""
        return coerce_config(cls, d)


class BaseHead(nn.Module, ABC):
    """Output (decode-side) head: projects encoder hidden states for decoding.

    ``decode_type`` tells the engine which decode algorithm to run (CTC beam
    search, transducer beam search, …).
    """

    decode_type: DecodeType = "ctc"
    #: Whether :meth:`forward` also takes ``out=``, a tensor to write its output
    #: into and return.  :meth:`BaseAsrModel.forward_offline` passes it only to
    #: a head that declares it, so a head written without it keeps working; the
    #: offline graph cache then copies that head's output into its static
    #: buffer instead, which costs ~1.5 % of a wide forward (U2++, B=32).
    takes_out: ClassVar[bool] = False

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Map encoder hidden ``(B, T, D)`` to the head's output tensor."""
        raise NotImplementedError


class BaseEncoder(nn.Module, ABC):
    """Acoustic encoder contract: offline, streaming-paged, and (optional) packed.

    The forward signatures match exactly what
    :class:`oasr.engine.model_runner.ModelRunner` and
    :class:`oasr.engine.graph_cache.EncoderGraphCache` call, so any conforming
    encoder plugs into the engine unchanged.  The introspection properties feed
    :class:`CacheSpec`.
    """

    #: Whether :meth:`forward_packed` is implemented (sequence packing).
    supports_packing: bool = False
    #: Whether :meth:`forward_chunk_paged` (paged-KV streaming) is implemented.
    #: Encoders using another streaming-cache model leave this false and expose
    #: their own streaming API instead.
    supports_paged_streaming: bool = False

    #: Whether :meth:`forward_chunk_paged` accepts ``shared_positions=True``: the
    #: host's guarantee that every row of the batch starts its keys at position
    #: 0, so one position table serves the whole batch instead of one per
    #: stream.  The paged runtime passes it only to an encoder that declares this,
    #: and only while no stream can have evicted history (a stream's first key
    #: position is ``offset - cache_seqlens``, which eviction moves).  An encoder
    #: whose positions are relative to the query never needs it.
    paged_shared_positions: bool = False

    @abstractmethod
    def forward(self, xs: torch.Tensor, xs_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Offline forward → ``(hidden (B, T_out, D), masks (B, 1, T_out) bool)``."""
        raise NotImplementedError

    def forward_chunk_paged(
        self,
        xs: torch.Tensor,
        offset: Union[int, torch.Tensor],
        att_caches: List["PagedKVCache"],
        cnn_cache: "SlotCnnCache",
        att_mask: torch.Tensor = torch.zeros((0, 0, 0)),
        cache_t1: int = -1,
        states: Optional[Mapping[str, "SlotTensor"]] = None,
        *,
        shared_positions: bool = False,
    ) -> torch.Tensor:
        """Streaming chunk forward (paged KV + slot CNN cache) → ``(B, chunk, D)``.

        Default: unsupported.  Only encoders whose streaming cache maps onto the
        engine's paged-KV + slot-CNN model implement this (``supports_paged_streaming
        = True``).  Other encoders expose their own streaming API.

        ``states`` carries any further fixed-extent per-stream tensors the encoder
        declared via :attr:`streaming_state_specs`, keyed by name.  ``cnn_cache``
        stays positional and is ``states["conv"]`` — an encoder that needs only the
        convolutional left-context can ignore ``states`` entirely, which is why
        every existing signature is unchanged.

        ``shared_positions`` is passed only to an encoder declaring
        :attr:`paged_shared_positions`; see there.
        """
        del xs, offset, att_caches, cnn_cache, att_mask, cache_t1, states, shared_positions
        raise NotImplementedError(f"{type(self).__name__} does not support paged-KV streaming")

    def forward_packed(
        self,
        xs: torch.Tensor,
        xs_lens: torch.Tensor,
        host_lens: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequence-packing offline forward (optional).  Default: unsupported.

        Returns what :meth:`forward` does.  ``host_lens``, when given, are
        ``xs_lens`` on the host, so that the packing can be planned without
        reading the device back.
        """
        del xs, xs_lens, host_lens
        raise NotImplementedError(f"{type(self).__name__} does not support sequence packing")

    # -- packing at fixed extents (the packed CUDA graphs) ----------------------
    # An encoder with ``supports_packing`` implements these four as well: the
    # engine's packed graph cache plans a batch's packed shape on the host
    # (``packed_extent``), picks a fixed ``packed_capacity`` for it, lays the
    # batch out at that capacity into a graph's static buffer
    # (``packed_layout``), and replays ``forward_packed_row`` -- the whole
    # forward over one packed input row, which reads no device value on the
    # host.  The objects are the encoder's own; the engine reads only the
    # attributes :mod:`oasr.models.conformer.packing` documents.

    def packed_extent(self, lengths: Sequence[int], input_width: int) -> Any:
        """The packed shape of rows of ``lengths`` valid input frames, on the host."""
        del lengths, input_width
        raise NotImplementedError(f"{type(self).__name__} does not support sequence packing")

    def packed_capacity(self, tokens: int, rows: int, seg_len: int) -> Any:
        """Fixed packed extents for ``tokens`` tokens from at most ``rows`` rows."""
        del tokens, rows, seg_len
        raise NotImplementedError(f"{type(self).__name__} does not support sequence packing")

    def packed_layout(
        self,
        extent: Any,
        device: torch.device,
        capacity: Any = None,
        into: Optional[torch.Tensor] = None,
    ) -> Any:
        """Lay ``extent`` out on ``device``, at its own extents or at ``capacity``."""
        del extent, device, capacity, into
        raise NotImplementedError(f"{type(self).__name__} does not support sequence packing")

    def forward_packed_row(self, x: torch.Tensor, layout: Any) -> torch.Tensor:
        """The encoder over one packed input row → ``(1, layout.num_tokens, D)``."""
        del x, layout
        raise NotImplementedError(f"{type(self).__name__} does not support sequence packing")

    # -- introspection used to build CacheSpec ------------------------------
    @property
    @abstractmethod
    def num_encoder_layers(self) -> int:
        """Number of encoder layers (== paged KV cache layers)."""
        raise NotImplementedError

    # These properties describe the engine's paged-KV layout.  Only encoders with
    # ``streaming_kind="paged"`` override them; the raising defaults make misuse
    # fail with the missing contract instead of an incidental attribute error.
    @property
    def n_kv_head(self) -> int:
        """Number of KV attention heads per layer (paged streaming only)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not declare a paged-KV layout "
            "(n_kv_head/head_dim); those are required only for "
            'streaming_kind="paged" encoders.'
        )

    @property
    def head_dim(self) -> int:
        """Per-head key/value dimension (paged streaming only)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not declare a paged-KV layout "
            "(n_kv_head/head_dim); those are required only for "
            'streaming_kind="paged" encoders.'
        )

    @property
    @abstractmethod
    def output_size(self) -> int:
        """Encoder hidden dimension."""
        raise NotImplementedError

    @property
    def conv_kernel_size(self) -> int:
        """Depthwise-conv kernel for streaming left-context; 1 == no CNN cache."""
        return 1

    @property
    def streaming_state_specs(self) -> Tuple["StreamStateSpec", ...]:
        """Fixed-extent per-stream tensors beyond the convolutional left-context.

        Declared here and allocated by the streaming backend as one persistent,
        slot-addressed buffer each; the encoder reads them back from the ``states``
        mapping its chunk forward receives.  Default ``()`` — an encoder whose only
        cross-chunk state is K/V plus the conv cache declares nothing and pays
        nothing.
        """
        return ()

    @property
    def slot_state_specs(self) -> Tuple["StreamStateSpec", ...]:
        """The **whole** streaming cache as slot declarations — the slot runtime's contract.

        For an encoder whose every cross-chunk tensor is fixed-extent (no K/V
        that grows), ``streaming_kind == "slot"`` hands the cache to the engine:
        one :class:`~oasr.cache.StreamStateSpec` per tensor **in the order of**
        :meth:`get_streaming_init_states`, each with its batch axis as
        ``slot_axis``, and all-zero as every tensor's initial value.  The slot
        runtime then gathers the active slots into that list, calls
        :meth:`streaming_forward`, and scatters the new list back, at stable
        addresses a CUDA graph can capture.

        Distinct from :attr:`streaming_state_specs`, which a *paged* encoder
        uses for the extras it carries beside paged K/V and the conv cache.
        Default ``()`` — not a slot encoder.
        """
        return ()

    @property
    def fixed_attention_window(self) -> Optional[int]:
        """Trained attention left-context in encoder frames, if it is a constant.

        Returns the number of *past* frames a query may attend to when that span is
        part of the trained mask rather than "whatever history fits" — Nemotron's
        ``sliding_window - 1``.  The engine then pre-fills the paged K/V window at
        admission so every stream reports the same key length from chunk one; see
        :class:`CacheSpec`.  ``None`` (the default) keeps the grow-then-evict
        behaviour.
        """
        return None

    # -- streaming spec (read by the engine to pick a StreamingEncoderBackend) --
    @property
    def streaming_kind(self) -> "StreamingKind":
        """Streaming-cache model this encoder uses.

        ``"paged"`` — the engine's paged-KV + slot-CNN cache (Conformer-style);
        the encoder implements :meth:`forward_chunk_paged`.
        ``"slot"`` — every cross-chunk tensor is fixed-extent and declared
        (:attr:`slot_state_specs`); the engine owns it in a slot cache and
        drives :meth:`get_streaming_init_states` / :meth:`streaming_forward`
        over it (Zipformer).
        ``"stateful"`` — per-request state lists threaded through that same
        list API, for an encoder that declares nothing further.
        ``"none"`` — offline only.

        Default derives from :attr:`supports_paged_streaming`; stateful encoders
        override this to return ``"stateful"``.
        """
        return "paged" if self.supports_paged_streaming else "none"

    @property
    def subsampling_rate(self) -> int:
        """Total temporal subsampling factor (input frames per encoder frame)."""
        return 1

    @property
    def right_context(self) -> int:
        """Extra future input frames the subsampling needs beyond one chunk."""
        return 0

    def streaming_geometry(self, chunk_size: int) -> Optional[Tuple[int, int]]:
        """``(decoding_window, stride)`` in **input** frames, or ``None`` to derive.

        ``None`` (the default) lets the streaming backend use the generic formula
        ``window = (chunk_size - 1) * subsampling_rate + right_context + 1``,
        ``stride = subsampling_rate * chunk_size`` — a centred subsampling
        front-end that needs a receptive field beyond its chunk.

        Overriding it is for a front-end whose geometry that formula does not
        describe: a *cached causal* subsampling consumes exactly
        ``chunk_size * subsampling_rate`` frames with no lookahead, so window and
        stride are equal.  This is also the natural place to **reject** a chunk
        size the encoder cannot serve, since the backend calls it once at
        construction.
        """
        del chunk_size
        return None

    # -- stateful streaming (``streaming_kind == "stateful"`` encoders) --------
    def get_streaming_init_states(
        self,
        batch_size: int = 1,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> List[torch.Tensor]:
        """Initial per-request streaming state for a stateful encoder.

        Default: unsupported.  Only ``streaming_kind == "stateful"`` encoders
        implement this (paged encoders use :meth:`forward_chunk_paged`).
        """
        del batch_size, device, dtype
        raise NotImplementedError(f"{type(self).__name__} does not expose a stateful streaming API")

    def streaming_forward(
        self,
        xs: torch.Tensor,
        xs_lens: torch.Tensor,
        states: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Stateful chunk forward → ``(hidden (B, chunk, D), out_lens, new_states)``.

        Default: unsupported (see :meth:`get_streaming_init_states`).
        """
        del xs, xs_lens, states
        raise NotImplementedError(f"{type(self).__name__} does not expose a stateful streaming API")

    @property
    def cache_spec(self) -> Optional[CacheSpec]:
        """Streaming cache descriptor derived from the live encoder dims.

        ``None`` for an offline-only encoder (``streaming_kind == "none"``): there
        is no streaming cache to size, and asking for one would mean reporting a
        paged-KV geometry the encoder does not have.  The engine skips building a
        ``CacheConfig`` in that case, so no paged pool is allocated.
        """
        if self.streaming_kind == "none":
            return None
        return CacheSpec(
            num_layers=self.num_encoder_layers,
            n_kv_head=self.n_kv_head,
            head_dim=self.head_dim,
            hidden_dim=self.output_size,
            conv_kernel_size=self.conv_kernel_size,
            stream_states=tuple(self.streaming_state_specs),
            fixed_attention_window=self.fixed_attention_window,
        )


class BaseAsrModel(nn.Module, ABC):
    """Encoder + head ASR model the engine drives.

    Subclasses set ``self.encoder`` (a :class:`BaseEncoder`) and expose
    ``self.head`` (a :class:`BaseHead`, possibly via a property aliasing a
    differently-named submodule for checkpoint compatibility), then implement
    :meth:`from_config` and :meth:`load_weights`.  The offline / packed /
    streaming entry points and the engine-facing :attr:`cache_spec` /
    :attr:`decode_type` are provided here so the runner stays
    architecture-agnostic.
    """

    encoder: BaseEncoder
    head: BaseHead
    # Autoregressive decoder (transducer / AED / LLM).  CTC models leave this
    # unset and use :attr:`head` instead; AR model subclasses register
    # ``self.decoder = <BaseDecoder>`` in ``__init__``.  Declared as a bare
    # annotation (no class-level value) so it never shadows the registered
    # submodule via ``nn.Module.__getattr__``; read it with
    # ``getattr(self, "decoder", None)``.
    decoder: Optional["BaseDecoder"]

    # -- construction & weights --------------------------------------------
    @classmethod
    @abstractmethod
    def from_config(cls, config: BaseModelConfig, **aux: Any) -> "BaseAsrModel":
        """Build a model (random weights) from its config + format aux buffers."""
        raise NotImplementedError

    @classmethod
    def from_pretrained(cls, model_id_or_path: str, **kwargs: Any) -> "BaseAsrModel":
        """Load a weight-loaded model from a local dir or HuggingFace Hub id.

        Thin convenience wrapper over :func:`oasr.models.from_pretrained` that
        **auto-detects** the architecture from the checkpoint (so the concrete
        subclass it is called on is advisory).  Returns the model only; use the
        module-level function if you also need the config object.
        """
        from oasr.models.loaders import from_pretrained as _from_pretrained

        model, _config = _from_pretrained(model_id_or_path, **kwargs)
        return model

    #: State-dict keys the model recomputes from config (e.g. positional-encoding
    #: tables).  The native checkpoint format skips them at save time and
    #: tolerates them missing at load time.  Suffix-matched against full keys.
    _computed_buffer_suffixes: Tuple[str, ...] = ()

    @abstractmethod
    def load_weights(
        self, state_dict: Mapping[str, torch.Tensor], *, strict: bool = False
    ) -> Optional["LoadReport"]:
        """Map an external checkpoint state-dict into this model's parameters.

        Each architecture owns the name-mapping / fusion knowledge (vLLM-style);
        in-module reshaping (e.g. fused QKV, conv reorder) is handled by the
        layers' ``_load_from_state_dict`` hooks.  Returns a :class:`LoadReport`
        (``None`` allowed for legacy implementations) so no checkpoint tensor is
        ever dropped silently.
        """
        raise NotImplementedError

    # -- engine-facing metadata --------------------------------------------
    @property
    def cache_spec(self) -> Optional[CacheSpec]:
        """Streaming cache descriptor, or ``None`` for an offline-only encoder."""
        return self.encoder.cache_spec

    # -- per-request encoder conditioning -----------------------------------
    #
    # A request option is normally the decode family's business (Whisper's
    # ``language`` is a decoder prompt token).  These four hooks are for a model
    # whose *encoder output* depends on one -- Nemotron's language prompt is fused
    # into the encoder representation -- so the option has to reach the forward,
    # per row, offline and streaming.  The defaults declare nothing, and a model
    # that declares nothing is driven exactly as before.

    @property
    def encoder_options(self) -> Tuple[str, ...]:
        """``DecodingOptions`` fields this model conditions its encoder on.

        Read by :meth:`DecodeStrategy.validate_options` as supported beside the
        family's own ``selective_options``, so a request naming one is admitted
        on this model and refused on a model without it (rule 9).
        """
        return ()

    def validate_encoder_options(self, options: Any) -> None:
        """Resolve this request's :attr:`encoder_options` now, or raise ``ValueError``.

        Called at admission, so an unknown value is refused for its own request
        rather than raised from a forward shared with other requests.
        """
        del options

    def encoder_conditioning(
        self, options: Sequence[Any], device: torch.device
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Keyword arguments for :meth:`encode_offline` / :meth:`forward_offline`.

        ``options`` holds one ``DecodingOptions`` (or ``None``) per batch row.
        ``None`` means every row takes the model's defaults, so the batch is driven
        with the two-argument call, which is the call an offline graph captures.
        """
        del options, device
        return None

    def stream_conditioning(self, options: Any) -> Dict[str, float]:
        """A stream's :attr:`StreamStateSpec.persistent` states, written at admission.

        Maps a declared persistent state's name to the value its slot row is
        filled with; the encoder's chunk forward reads it back from ``states``.
        """
        del options
        return {}

    #: The :class:`~oasr.quantization.QuantizationSpec` this instance was
    #: quantized with (set by the loader), or ``None``.
    quantization_spec: Any = None

    @property
    def compute_dtype(self) -> torch.dtype:
        """The dtype the model computes in (not its quantized storage dtype)."""
        return first_compute_parameter(self).dtype

    def adapt_to_compute_dtype(self) -> None:
        """Adjust this instance to the dtype it was just cast to.

        Called once by the loader (:func:`oasr.models.registry.materialize_model`)
        after the dtype cast and before quantized layers are bound.  The default
        does nothing.  An architecture whose activations exceed a dtype's range
        overrides it with a transformation that leaves its function unchanged --
        Paraformer scales its encoder's residual stream into fp16's range.  The
        change is in memory only: a checkpoint is never exported from an fp16
        instance, so it is never persisted.
        """

    def quantization_layout(self) -> "QuantLayout":
        """What this architecture's structure allows a quantizer to do.

        The default declares nothing smoothable and nothing that must stay full
        precision: online round-to-nearest quantization still works, SmoothQuant
        refuses the model by name.  An architecture overrides this with its
        :class:`~oasr.quantization.layout.SmoothGroup` s (which norm feeds which
        GEMMs, and how a smoothing scale is absorbed) and the layers it keeps at
        full precision.  Pure data — see ``oasr/quantization/layout.py``.
        """
        from oasr.quantization.layout import QuantLayout

        return QuantLayout()

    def calibration_forward(
        self, features: torch.Tensor, lengths: torch.Tensor, *, tokenizer: Any = None
    ) -> None:
        """One calibration utterance through every path a quantizer observes.

        ``oasr quantize``'s forward loop calls this per unpadded utterance with
        the checkpoint's own features; a calibration algorithm only sees the
        activations of the layers this reaches.  The default runs the encoder,
        which is everything a CTC or transducer model quantizes.  A model whose
        :meth:`quantization_layout` declares decoder groups overrides it to drive
        that decoder too (teacher-forced or greedy on its own output); *tokenizer*
        is the checkpoint's, for a decoder whose prompt is text.
        """
        del tokenizer
        self.encode_offline(features, lengths)

    @property
    def streaming_kind(self) -> "StreamingKind":
        """Streaming-cache model (delegates to the encoder)."""
        return self.encoder.streaming_kind

    @property
    def default_decode_type(self) -> DecodeType:
        """Decode family the engine runs when the caller picks none.

        AR models declare it via :attr:`decoder`; CTC models via :attr:`head`.
        Hybrid models (e.g. CTC + AED-rescoring) override this to name their
        production default and expose the rest via :attr:`capabilities`.
        """
        decoder = getattr(self, "decoder", None)
        if decoder is not None:
            return decoder.decode_type
        return self.head.decode_type

    @property
    def capabilities(self) -> frozenset:
        """Decode families this checkpoint's weights support.

        ``EngineConfig.decode_method`` must name one of these (``None`` selects
        :attr:`default_decode_type`).  Single-objective models get the derived
        one-element set for free; hybrids (U2++ CTC+AED) override to advertise
        every branch they loaded.
        """
        return frozenset({self.default_decode_type})

    @property
    def decode_type(self) -> DecodeType:
        """Compatibility alias for :attr:`default_decode_type`."""
        return self.default_decode_type

    # -- engine-facing forward entry points --------------------------------
    @staticmethod
    def _lengths_from_mask(masks: torch.Tensor) -> torch.Tensor:
        """``(B, 1, T)`` bool mask → ``(B,)`` int32 valid output lengths."""
        return masks.squeeze(1).sum(dim=-1).to(torch.int32)

    # -- encoder-only (acoustic hidden states; AR decode strategies use these) --
    def encode_offline(
        self, features: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched offline encode → ``(hidden (B, T, D), out_lengths (B,))``.

        Returns the raw encoder hidden states (no head/decoder).  CTC decoding
        goes through :meth:`forward_offline` (encoder+head fused for the
        CUDA-graph fast path); autoregressive families consume this hidden.
        """
        hidden, masks = self.encoder(features, lengths)
        return hidden, self._lengths_from_mask(masks)

    #: Whether :meth:`encode_offline_packed` and :meth:`encode_packed_row` take what
    #: :meth:`encoder_conditioning` returns -- per batch row, and per token.  The
    #: engine refuses to pack a model that conditions its encoder without it.
    packs_conditioning: bool = False

    def encode_offline_packed(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        host_lengths: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequence-packing offline encode → ``(hidden, out_lengths)``.

        ``host_lengths`` are ``lengths`` on the host, when the caller knows them
        exactly (see :meth:`BaseEncoder.forward_packed`).
        """
        if not self.encoder.supports_packing:
            raise NotImplementedError(
                f"{type(self).__name__} encoder does not support sequence packing"
            )
        hidden, masks = self.encoder.forward_packed(features, lengths, host_lengths)
        return hidden, self._lengths_from_mask(masks)

    def encode_chunk_paged(
        self,
        input_features: torch.Tensor,
        offset: Union[int, torch.Tensor],
        att_caches: List["PagedKVCache"],
        cnn_cache: "SlotCnnCache",
        att_mask: torch.Tensor = torch.zeros((0, 0, 0)),
        cache_t1: int = -1,
        states: Optional[Mapping[str, "SlotTensor"]] = None,
        *,
        shared_positions: bool = False,
    ) -> torch.Tensor:
        """Streaming chunk encode → encoder hidden ``(B, chunk, D)`` (no head)."""
        # ``states`` and ``shared_positions`` are forwarded only when set, so an
        # encoder whose cross-chunk state is only K/V plus the convolution cache,
        # and whose positions need no host guarantee, is called with the
        # narrower signature it declares.
        extra: Dict[str, Any] = {"shared_positions": True} if shared_positions else {}
        if states is None:
            return self.encoder.forward_chunk_paged(
                input_features, offset, att_caches, cnn_cache, att_mask, cache_t1, **extra
            )
        return self.encoder.forward_chunk_paged(
            input_features, offset, att_caches, cnn_cache, att_mask, cache_t1, states, **extra
        )

    # -- encoder + head fused (CTC fast path; CUDA-graph captured) -------------
    def forward_offline(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched offline forward → ``(log_probs (B, T, V), out_lengths (B,))``.

        ``out`` is where a head that declares :attr:`BaseHead.takes_out` writes
        the log-probs: the offline graph cache passes its shared output buffer
        so that the graph does not copy them there
        (:class:`~oasr.engine.offline_graph.GraphedOfflineForward`).  Any other
        head returns a tensor of its own, which that cache copies.
        """
        hidden, out_lengths = self.encode_offline(features, lengths)
        if out is not None and getattr(self.head, "takes_out", False):
            return self.head(hidden, out=out), out_lengths
        return self.head(hidden), out_lengths

    def forward_offline_packed(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        host_lengths: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequence-packing offline forward → ``(log_probs, out_lengths)``."""
        hidden, out_lengths = self.encode_offline_packed(features, lengths, host_lengths)
        return self.head(hidden), out_lengths

    def encode_packed_row(self, row: torch.Tensor, layout: Any) -> torch.Tensor:
        """The encoder over one packed input row → ``(1, N, D)`` hidden, every token's.

        The fixed-extent half of :meth:`encode_offline_packed`: ``row`` is the
        packed input row ``layout`` describes, and nothing is unpacked.  What
        the engine's packed CUDA graphs capture.
        """
        return self.encoder.forward_packed_row(row, layout)

    def forward_packed_row(
        self, row: torch.Tensor, layout: Any, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """:meth:`encode_packed_row` and the head → ``(1, N, V)`` log-probs, every token's.

        ``out`` is as in :meth:`forward_offline`: where a head that declares
        :attr:`BaseHead.takes_out` writes them.
        """
        hidden = self.encode_packed_row(row, layout)
        if out is not None and getattr(self.head, "takes_out", False):
            log_probs: torch.Tensor = self.head(hidden, out=out)
        else:
            log_probs = self.head(hidden)
        return log_probs

    def forward_chunk_paged(
        self,
        input_features: torch.Tensor,
        offset: Union[int, torch.Tensor],
        att_caches: List["PagedKVCache"],
        cnn_cache: "SlotCnnCache",
        att_mask: torch.Tensor = torch.zeros((0, 0, 0)),
        cache_t1: int = -1,
        states: Optional[Mapping[str, "SlotTensor"]] = None,
        *,
        shared_positions: bool = False,
    ) -> torch.Tensor:
        """Streaming chunk forward → head output ``(B, chunk, V)``."""
        # Forwarded only when set, as in ``encode_chunk_paged``: a model that
        # overrides that wrapper need not know the keyword.
        extra: Dict[str, Any] = {"shared_positions": True} if shared_positions else {}
        hidden = self.encode_chunk_paged(
            input_features, offset, att_caches, cnn_cache, att_mask, cache_t1, states, **extra
        )
        return self.head(hidden)
