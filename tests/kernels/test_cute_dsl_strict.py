# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The CuTe-DSL kernels compile clean under the DSL's own strict mode.

``CUTE_DSL_WARNINGS_AS_ERRORS`` (CuTe DSL 4.9) fails a compile on what the DSL
would otherwise only say, or not say at all:

* a **deprecated API**.  A deprecation warns per call site and the name is
  removed some releases later, so a kernel that uses one stops compiling on an
  upgrade nobody connected to it.  Four such names were in these kernels when
  the DSL moved to 4.9.
* a **register spill**: ptxas placing values in local memory, which is a kernel
  at a fraction of its speed with nothing wrong in its output.
* an **operator whose semantics are moving**.  Signed ``%`` is on its way to
  Python's semantics; every compile names ``--divmod-semantics``
  (``cute_dsl.compile_options``), and this is what holds each kernel to it.

The variable is part of what the DSL compiles and is read once per process, so
each check is a process of its own -- and with persistence off, because a kernel
loaded from the cache was compiled by another run under other settings.

The Hopper kernel is compiled from whatever GPU is here, for ``sm_90a``: a
cross-compile needs a CUDA device and no Hopper.  Nothing else traces that
kernel off an H100 (``test_fmha_cute_sm90.py`` runs it, so it skips), which is
how it kept a deprecated name that every other family's tests would have
reported.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytestmark = pytest.mark.cuda

_STRICT = {
    "CUTE_DSL_WARNINGS_AS_ERRORS": "1",
    # Compile here, now: a cached object says nothing about this compile.
    "OASR_CUTE_PERSIST": "0",
}

_PRELUDE = """
import sys
from oasr.jit import attention as A, cute_dsl, mlp, recurrent_cute as rc
from oasr.jit.core import _get_cuda_arch, sm_family

arch = tuple(int(v) for v in _get_cuda_arch())
compiled = []


def options():
    return cute_dsl.compile_options(export=True)


def fmha(label, **change):
    base = dict(
        arch=arch, head_dim=64, dtype_str="float16", num_heads=4, num_kv_heads=4, has_bias=False,
        paged=False, block_size=0, m_block=64, n_block=64, num_threads=128,
    )
    A._compile_fmha(**{**base, **change}, **options())
    compiled.append(label)
"""

#: The Ampere-class mainloop, the varlen entry point, the gated MLP and the
#: recurrent step, for the architecture of the device the test runs on.
_THIS_DEVICE = _PRELUDE + """
if sm_family(*arch) in A.CUTE_SM:
    fmha("dense")
    fmha("bf16", dtype_str="bfloat16")
    fmha("bias", has_bias=True, bias_aligned=True)
    fmha("bias-unaligned", has_bias=True)
    fmha("causal-seqstart", causal=True, has_seqstart=True)
    fmha("paged", paged=True, block_size=16)
    fmha("paged-bias", paged=True, block_size=16, has_bias=True, bias_aligned=True)
    fmha("gqa", num_heads=8, num_kv_heads=2)
    fmha("padded-head-dim", head_dim=72)
    A._compile_fmha_varlen(arch, 64, "float16", 4, 4, True, 64, 64, 128, **options())
    compiled.append("varlen")
if mlp._capability_probe() is not None:
    for activation, has_bias in (("silu", True), ("gelu_tanh", False)):
        tile = mlp.select_gated_mlp_tile(32, 2048)
        mlp._compile_gated_mlp(arch, "float16", activation, has_bias, tuple(tile), **options())
        compiled.append(f"gated-mlp-{activation}")
# The step's own table: one tile of each cell kind, as an ahead-of-time build asks for them.
kinds = {}
for spec in rc.aot_step_specs():
    if spec.params["dtype"] == "float16":
        kinds.setdefault(spec.params["activation"], spec)
for kind, spec in sorted(kinds.items()):
    spec.compile_fn(**options())
    compiled.append(f"step-{kind}")
print("COMPILED", len(compiled), " ".join(compiled))
"""

#: The warp-specialized Hopper kernel and its split-KV combine pass, for sm_90a.
_HOPPER = _PRELUDE + """
assert arch == (9, 0) and cute_dsl.compile_target() == "sm_90a", (arch, cute_dsl.compile_target())
hopper = dict(hopper=True, m_block=128, n_block=64)
fmha("dense", **hopper)
fmha("bf16", dtype_str="bfloat16", **hopper)
fmha("head-dim-128", head_dim=128, **hopper)
fmha("bias", has_bias=True, bias_aligned=True, **hopper)
fmha("causal", causal=True, **hopper)
fmha("seqstart", has_seqstart=True, **hopper)
fmha("paged", paged=True, block_size=16, **hopper)
fmha("paged-bias", paged=True, block_size=16, has_bias=True, bias_aligned=True, **hopper)
fmha("split", split=True, **hopper)
fmha("gqa", num_heads=8, num_kv_heads=2, **hopper)
fmha("tile-128x128", hopper=True, m_block=128, n_block=128)
A._compile_fmha_combine(64, "float16", **options())
compiled.append("combine")
print("COMPILED", len(compiled), " ".join(compiled))
"""


def _compile(program: str, env: dict) -> list:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        capture_output=True,
        text=True,
        env={**os.environ, **_STRICT, **env},
        timeout=1800,
    )
    assert done.returncode == 0, (done.stdout[-1500:] + "\n" + done.stderr[-4000:]).strip()
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("COMPILED ")][-1]
    return line.split()[2:]


@pytest.fixture(autouse=True)
def _needs_the_dsl_and_a_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")


def test_every_family_compiles_clean_for_this_device():
    from oasr.jit import attention
    from oasr.jit.core import _get_cuda_arch, sm_family

    kernels = _compile(_THIS_DEVICE, {})
    if sm_family(*_get_cuda_arch()) in attention.CUTE_SM:
        # Every attention variant the lane compiles, not the first one only.
        assert {"dense", "bias", "paged-bias", "causal-seqstart", "varlen"} <= set(kernels)


def test_the_hopper_kernel_compiles_clean_from_any_device():
    """Cross-compiled for ``sm_90a``: every variant of the warp-specialized kernel."""
    kernels = _compile(_HOPPER, {"OASR_CUDA_ARCH_LIST": "9.0", "CUTE_DSL_ARCH": "sm_90a"})
    assert len(kernels) == 12 and kernels[-1] == "combine", kernels


def test_strict_mode_is_what_refuses_a_deprecated_name():
    """The check has teeth: the same process fails on a name the DSL has deprecated."""
    program = """
    import cutlass
    import cutlass.utils

    cutlass.utils.SmemAllocator()
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        capture_output=True,
        text=True,
        env={**os.environ, **_STRICT},
        timeout=600,
    )
    assert done.returncode != 0 and "deprecated" in done.stderr, done.stderr[-2000:]
