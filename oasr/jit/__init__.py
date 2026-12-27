# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""JIT compilation infrastructure for OASR CUDA kernels.

Uses Ninja for parallel builds (``cpp_ext``), file-lock protected caching
(``cubin_loader``), and Jinja2 code generation (``templates``).
"""

from oasr.compilation_context import CompilationContext

from .core import JinjaJitSpec, JitSpec, clear_cache, gen_jinja_jit_spec, gen_jit_spec
from .cubin_loader import write_if_different


def __getattr__(name: str):
    # ``current_compilation_context``: the architecture list of a
    # multi-architecture build, made when first asked for.  It used to be built
    # here, at import, which queried every GPU through ``torch.cuda`` and so
    # initialized CUDA in every process that imported the package.
    if name == "current_compilation_context":
        context = CompilationContext()
        globals()[name] = context
        return context
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
