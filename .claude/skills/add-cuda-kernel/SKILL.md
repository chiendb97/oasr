---
name: add-cuda-kernel
description: Step-by-step tutorial for adding new CUDA kernels to Oasr
---

# Tutorial: Adding a New Kernel to Oasr

This tutorial walks through adding a simple element-wise scale operation to Oasr. We'll implement `scale(x, factor) = x * factor` to demonstrate the complete workflow, with references to real kernels (norm, activation, conv, gemm) throughout.

## Goal

Add a new operation that scales each element of a tensor by a scalar factor:

- Input: tensor `x` and scalar `factor`
- Output: `x * factor` (element-wise)
- Support multiple dtypes (FP16, BF16, FP32)

## Step 1: Define CUDA Kernel in `include/`

Create `include/oasr/scale.cuh`:

```cpp
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace oasr {

/*!
 * \brief Element-wise scale kernel
 * \tparam T Data type (half, __nv_bfloat16, float)
 * \param input Input tensor
 * \param output Output tensor
 * \param factor Scale factor
 * \param n Number of elements
 */
template <typename T>
__global__ void ScaleKernel(const T* input, T* output, T factor, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    output[idx] = input[idx] * factor;
  }
}

/*!
 * \brief Launch scale kernel
 * \tparam T Data type
 * \param input Input pointer
 * \param output Output pointer
 * \param factor Scale factor
 * \param n Number of elements
 * \param stream CUDA stream
 */
template <typename T>
cudaError_t ScaleLauncher(const T* input, T* output, T factor, int n,
                          cudaStream_t stream = nullptr) {
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;

  ScaleKernel<T><<<blocks, threads, 0, stream>>>(input, output, factor, n);

  return cudaGetLastError();
}

}  // namespace oasr
```

**Key points:**

- Framework-agnostic (no Torch headers)
- Uses raw pointers
- Template-based for dtype flexibility
- Only includes what's needed (cuda_runtime, cuda_fp16, cuda_bf16)
- Namespace follows `oasr::` pattern (or `oasr::<family>::` for larger families, e.g. `oasr::norm::`, `oasr::activation::`)

**Real examples:**

- `include/oasr/activation.cuh` -- `oasr::activation::GLU<T>()`, `oasr::activation::Swish<T>()`
- `include/oasr/norm.cuh` -- `oasr::norm::LayerNorm<T>()`, `oasr::norm::RMSNorm<T>()`
- `include/oasr/conv/conv1d.cuh` -- Depthwise/pointwise conv1d kernels
- `include/oasr/gemm/bmm.cuh` -- CUTLASS batched GEMM kernels
- `include/oasr/gemm/gemm.cuh` -- the GEMM entry points that pick a tile per architecture (`OASR_DISPATCH_SM`): one architecture when pinned, all of them when portable

## Step 2: Create Launcher in `csrc/`

Create `csrc/scale.cu`:

```cpp
#include <oasr/scale.cuh>

#include "tvm_ffi_utils.h"

using namespace oasr;

void scale_run(TensorView output, TensorView input, double factor) {
  CHECK_INPUT(input);
  CHECK_INPUT(output);

  int n = 1;
  for (int i = 0; i < input.ndim(); ++i) {
    n *= input.size(i);
  }

  cudaStream_t stream = get_stream(input.device());

  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, [&] {
    cudaError_t status = ScaleLauncher<c_type>(
      static_cast<const c_type*>(input.data_ptr()),
      static_cast<c_type*>(output.data_ptr()),
      static_cast<c_type>(factor),
      n,
      stream
    );
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "Failed to run ScaleLauncher: " << cudaGetErrorString(status);
    return true;
  });
}
```

**Key points:**

- Includes kernel header from `include/oasr/` and `"tvm_ffi_utils.h"` (TVM-FFI utils only in `csrc/`)
- Uses `TensorView` (alias for `tvm::ffi::TensorView`) as tensor type
- Uses `Optional` (alias for `tvm::ffi::Optional<TensorView>`) for optional tensors
- **Output tensor is the first parameter** in C++ launchers (destination-passing convention)
- Uses `CHECK_INPUT(x)` macro to verify tensor is on CUDA
- Gets CUDA stream via `get_stream(device)`
- Dispatches on dtype with `DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16` (handles FP32/FP16/BF16)
- Converts TensorView to raw pointers with `static_cast<T*>(x.data_ptr())`
- Checks kernel result with `TVM_FFI_ICHECK`
- Add descriptive error messages with `<<` operator

**Available validation macros** (from `csrc/tvm_ffi_utils.h`):

| Macro | Purpose |
|-------|---------|
| `CHECK_INPUT(x)` | Verify tensor is on CUDA |
| `CHECK_DIM(expected, x)` | Verify dimensionality |
| `CHECK_DEVICE(x, y)` | Same-device check |
| `CHECK_LAST_DIM_CONTIGUOUS_INPUT(x)` | Contiguity check |

**Available dispatch macros:**

| Macro | Dtypes |
|-------|--------|
| `DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(dtype, c_type, ...)` | FP32, FP16, BF16 |
| `DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, ...)` | Alias for the above |
| `DISPATCH_DLPACK_HALF_DTYPE(dtype, c_type, ...)` | FP16, BF16 only (for GEMM/conv) |

**TVM-FFI Error Handling:**

- `TVM_FFI_ICHECK(condition) << "message"` -- Assert with error message (used inside dispatch macros or when you need a simple assertion)
- `TVM_FFI_THROW(ValueError) << "message"` -- Throw ValueError with custom message (standard runtime error handling)
- `TVM_FFI_THROW(TypeError) << "message"` -- Throw TypeError
- Use `<<` to chain multiple values in the error message
- Errors are properly propagated back to Python

**When to use `TVM_FFI_THROW` vs `TVM_FFI_LOG_AND_THROW`:**

- **`TVM_FFI_THROW`**: Use for normal runtime error handling. This is the standard way to report errors that will be caught and propagated to Python.

  ```cpp
  void scale_run(TensorView output, TensorView input, double factor) {
    if (!input.device().device_type == kDLCUDA) {
      TVM_FFI_THROW(ValueError) << "Input must be a CUDA tensor";
    }
  }
  ```

- **`TVM_FFI_LOG_AND_THROW`**: Use only in cases where:
  1. The function may be called during object construction time (e.g., validation in constructors or setup methods)
  2. The exception may not be caught properly (e.g., during module initialization)
  3. The error condition almost never fails in practice (e.g., internal errors, unsupported dtype combinations in dispatch macros)

  This variant logs the error message before throwing, ensuring visibility even if the exception doesn't propagate correctly.

  ```cpp
  void check_weights_shape(std::string which_weights) const {
    if (which_weights != "gemm1" && which_weights != "gemm2") {
      // Internal error that should never happen - use LOG_AND_THROW
      TVM_FFI_LOG_AND_THROW(InternalError)
          << "Internal error: which_weights = " << which_weights;
    }
  }
  ```

**Real example** (from `csrc/activation.cu`):

```cpp
void glu(TensorView output, TensorView input) {
    CHECK_INPUT(input);
    CHECK_INPUT(output);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(input);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(output);

    unsigned int batch_size = input.size(0);
    unsigned int seq_len = input.size(1);
    unsigned int channels = input.size(2) / 2;

    cudaStream_t stream = get_stream(input.device());

    DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, [&] {
        cudaError_t status = activation::GLU<c_type>(
            static_cast<const c_type*>(input.data_ptr()),
            static_cast<c_type*>(output.data_ptr()),
            batch_size, seq_len, channels, stream);
        TVM_FFI_ICHECK(status == cudaSuccess)
            << "GLU kernel failed: " << cudaGetErrorString(status);
        return true;
    });
}
```

## Step 3: Create TVM-FFI Binding in `csrc/`

Create `csrc/scale_jit_binding.cu`:

```cpp
#include "tvm_ffi_utils.h"

// Forward declaration
void scale_run(TensorView output, TensorView input, double factor);

// Export to TVM-FFI
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, scale_run);
```

**Key points:**

- Include `"tvm_ffi_utils.h"` for TVM-FFI macros and type aliases
- Forward declare the launcher function(s)
- Export with `TVM_FFI_DLL_EXPORT_TYPED_FUNC(exported_name, function)` -- the exported name is how Python accesses it

**Real example** (from `csrc/activation_jit_binding.cu`):

```cpp
#include "tvm_ffi_utils.h"

// Forward declarations of launcher functions
void glu(TensorView output, TensorView input);
void swish(TensorView output, TensorView input);

// TVM-FFI symbol exports
TVM_FFI_DLL_EXPORT_TYPED_FUNC(glu, glu);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(swish, swish);
```

**Real example** (from `csrc/norm_jit_binding.cu`):

```cpp
#include "tvm_ffi_utils.h"

void layernorm(TensorView output, TensorView input, TensorView weight,
               Optional bias_opt, double eps);
void rmsnorm(TensorView output, TensorView input, TensorView weight,
             Optional bias_opt, double eps);
// ... more forward declarations ...

TVM_FFI_DLL_EXPORT_TYPED_FUNC(layernorm, layernorm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm, rmsnorm);
// ... more exports ...
```

Note: Multiple launcher functions can be exported from a single binding file, as the norm and activation families do.

## Step 4: Create JIT Generator in `oasr/jit/`

Create `oasr/jit/scale.py`:

```python
from .core import gen_jit_spec, JitSpec
from . import env


def gen_scale_module() -> JitSpec:
    """Generate JIT spec for scale kernel."""
    return gen_jit_spec(
        "scale",
        [
            env.OASR_CSRC_DIR / "scale.cu",
            env.OASR_CSRC_DIR / "scale_jit_binding.cu",
        ],
    )
```

**Key points:**

- Import `gen_jit_spec` and `JitSpec` from `.core`, paths from `.env`
- `gen_jit_spec()` auto-detects GPU architecture and sets default NVCC flags
- Source files are the launcher `.cu` + binding `.cu` from `csrc/`
- **NEVER write to package directories** -- JIT cache goes to `~/.cache/oasr/jit/`

**Real examples:**

```python
# oasr/jit/activation.py
def gen_activation_module() -> JitSpec:
    return gen_jit_spec(
        "activation",
        [env.OASR_CSRC_DIR / "activation.cu",
         env.OASR_CSRC_DIR / "activation_jit_binding.cu"],
    )

# oasr/jit/norm.py
def gen_norm_module() -> JitSpec:
    return gen_jit_spec(
        "norm",
        [env.OASR_CSRC_DIR / "norm.cu",
         env.OASR_CSRC_DIR / "norm_jit_binding.cu"],
    )
```

### (Optional) Architectures: pinned and portable modules

A module is built in one of two modes (`docs/kernels.md` § Pinned and portable modules).

**Pinned** is the default and what `gen_jit_spec()` gives you. The spec carries
`-DOASR_TARGET_SM=<family>` and one `-gencode` target: the device's, or the single
entry of `OASR_CUDA_ARCH_LIST` when cross-compiling.

```python
from oasr.jit.core import _get_target_sm, gen_jit_spec

def gen_my_universal_module():
    """Works on every architecture: nothing to say."""
    return gen_jit_spec("my_universal_kernel", sources)

#: The families the Hopper-and-up kernel is written for.
SUPPORTED_SM = (90, 100)

def gen_my_hopper_modules():
    """Hopper and up: no module at all elsewhere, so the AOT list skips it."""
    if _get_target_sm() not in SUPPORTED_SM:
        return []
    return [gen_jit_spec("my_hopper_kernel", sources)]
```

An architecture-restricted family is gated **in Python**, not by compiler flags:
the generator returns nothing on an architecture it does not serve (see
`oasr/jit/fmha.py::gen_fmha_sm90_modules`), the functional refuses or routes by a
declared rule, and `oasr.aot.gen_all_modules()` *extends* with the list. Do not
add `-gencode` flags to a pinned spec: it already has its one.

In the kernel, branch on `OASR_TARGET_SM` for what differs by architecture. It is
always defined in a pinned build.

**Portable** is for a launcher that should build once for several architectures
and choose at run time. Write the entry point against `OASR_DISPATCH_SM`
(`include/oasr/common/arch_dispatch.h`), as `include/oasr/gemm/gemm.cuh` does:

```cpp
#ifdef OASR_TARGET_SM
    constexpr int SM_VERSION = OASR_TARGET_SM;
    status = detail::dispatchScaleWithSmVersion<SM_VERSION, T>(...);
#else
    int sm = oasr::getDeviceSmVersion();
    OASR_DISPATCH_SM(sm, SM_VERSION, {
        status = detail::dispatchScaleWithSmVersion<SM_VERSION, T>(...);
    });
#endif
```

Then list the launcher in `oasr/jit/portable.py` (`PORTABLE_SOURCES` and
`PORTABLE_EXPORTS`). `gen_portable_jit_spec()` builds it with no
`OASR_TARGET_SM` and one `-gencode` per architecture of `OASR_CUDA_ARCH_LIST`
(or the visible devices). Every architecture's branch is compiled, so a branch
you cannot run locally is at least built: `tests/kernels/test_aot.py` fails on
a dispatching header that is in no portable module, and the `aot` workflow
compiles the portable modules for five architectures on every change.

| | Pinned | Portable |
|---|---|---|
| Generator | `gen_jit_spec(name, sources)` | `gen_portable_jit_spec(name, sources)` via `oasr.jit.portable` |
| `OASR_TARGET_SM` | defined | undefined |
| Targets | the device's | `OASR_CUDA_ARCH_LIST="8.0 9.0a 12.0a"` |
| Exports | whatever the binding names | fixed names, one tile per architecture |

**A launcher that picks a GEMM or Conv2D tile per architecture names the shared
default, never a tile.** `include/oasr/gemm/default_configs.inc` is one table
that C++ and Python both read (`docs/kernels.md` § One default configuration
per architecture):

```cpp
#include <oasr/gemm/default_config.h>

if constexpr (SM_VERSION == 80) {
    using Config = DefaultGemmConfig<80>::type;     // not CutlassGemmConfig<64, 128, ...>
    return CutlassGemmKernel<Config, ...>::run(...);
}
```

Python's `GEMM_DEFAULT` is the same line, so the fixed-symbol launcher and the
generated default variant are one kernel. Changing a line means re-running
`scripts/gemm_default_config.py` on that architecture's measurements; a test
fails on a line the architecture's generator does not emit.

**A portable module can stand in for its pinned one.** Where the pinned module
cannot be had -- nothing precompiled for this device and `OASR_DISABLE_JIT`
set -- `oasr.jit.fallback.load_module` loads the portable build instead and
records it. Opt a family in by loading its module through that function and
listing it in `fallback.STAND_INS`:

```python
@functools.cache
def _get_scale_module():
    from oasr.jit import fallback
    from oasr.jit.scale import gen_scale_module

    return fallback.load_module("scale", gen_scale_module())
```

Only do so if the portable build computes the same function. If the pinned
module exports per-configuration names and the portable one a fixed name, pass
`adapt=lambda m: fallback.PortableVariants(m, {"scale_": "scale"})`. Nothing
else may be stepped past: the rule engages on `JitDisabledError` alone, so a
module that fails to compile or to launch stays a failure.

## Step 5: Create Python API in `oasr/functionals`

Create `oasr/functionals/scale.py`:

```python
import functools
from typing import Optional

import torch

from .api_logging import oasr_api


@functools.cache
def _get_scale_module():
    """Get or compile scale module (cached)."""
    from oasr.jit.scale import gen_scale_module

    return gen_scale_module().build_and_load()


@oasr_api
def scale(input: torch.Tensor, factor: float,
          out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Element-wise scale operation.

    Parameters
    ----------
    input : torch.Tensor
        Input tensor (CUDA).
    factor : float
        Scale factor.
    out : Optional[torch.Tensor]
        Output tensor (if None, allocate new tensor).

    Returns
    -------
    output : torch.Tensor
        Scaled tensor (input * factor).

    Examples
    --------
    >>> import torch
    >>> import oasr
    >>> x = torch.randn(1024, dtype=torch.float16, device="cuda")
    >>> y = oasr.scale(x, 2.0)
    >>> torch.allclose(y, x * 2.0)
    True
    """
    if out is None:
        out = torch.empty_like(input)

    # Call TVM-FFI function (output first in C++ convention)
    _get_scale_module().run(out, input, float(factor))

    return out
```

**Key points:**

- Uses `@functools.cache` to cache the compiled module (compile once per process)
- `@oasr_api` decorator (from `oasr.api_logging`) enables debug logging
- **Destination-passing style**: Output tensor is an optional Python parameter (`out=None`) but **passed first** to the C++ TVM-FFI function
- Import the JIT module lazily inside the cached function to avoid import-time compilation

**Real example** (from `oasr/functionals/activation.py`):

```python
@functools.cache
def _get_activation_module():
    from oasr.jit.activation import gen_activation_module
    return gen_activation_module().build_and_load()


@oasr_api
def glu(input: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Gated Linear Unit activation."""
    if out is None:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device, dtype=input.dtype,
        )
    _get_activation_module().glu(out, input)  # output first!
    return out


@oasr_api
def swish(input: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Swish (SiLU) activation: x * sigmoid(x)."""
    if out is None:
        out = torch.empty_like(input)
    _get_activation_module().swish(out, input)
    return out
```

### (Advanced) Using `@backend_requirement` and `@supported_compute_capability` Decorators

For kernels with compute capability requirements or multiple backend choices, Oasr provides two decorators (in `oasr.utils`):

#### `@supported_compute_capability` Decorator

Marks a function with its supported CUDA compute capabilities:

```python
from oasr.utils import supported_compute_capability

@supported_compute_capability([80, 86, 89, 90, 100, 103, 110, 120])
def _my_check_function(input, output):
    """Supports SM80 (Ampere) through SM120 (Blackwell)."""
    # Validation logic here
    return True
```

#### `@backend_requirement` Decorator

Enforces backend and problem size requirements at runtime. There are three usage patterns:

**Pattern 1: Single Backend (No Backend Choices)**

For kernels with only one implementation:

```python
from oasr.utils import backend_requirement, supported_compute_capability

@supported_compute_capability([80, 86, 89, 90, 100, 103, 110, 120])
def _check_my_kernel(input, output):
    """Validate inputs. Must return True if valid."""
    if input.shape[-1] > 256:
        raise ValueError("Head dimension must be <= 256")
    return True

@backend_requirement(
    backend_checks={},  # Empty dict = no backend parameter
    common_check=_check_my_kernel,
)
def my_kernel(input, output):
    # Kernel implementation
    pass
```

**Pattern 2: Multiple Backends**

For kernels with multiple implementation backends (e.g., CUTLASS, cuDNN):

```python
@supported_compute_capability([80, 86, 89, 90])
def _cutlass_check(q, k, v, backend):
    """CUTLASS backend: Ampere through Hopper."""
    if q.shape[-1] > 256:
        raise ValueError("CUTLASS: head_dim must be <= 256")
    return True

@supported_compute_capability([75, 80, 86, 89, 90, 100])
def _cudnn_check(q, k, v, backend):
    """cuDNN backend: Turing through Blackwell."""
    return True

@backend_requirement(
    backend_checks={
        "cutlass": _cutlass_check,
        "cudnn": _cudnn_check,
    },
    common_check=None,  # Optional: shared validation for all backends
)
def attention(q, k, v, backend="cutlass"):
    if backend == "cutlass":
        # CUTLASS implementation
        pass
    elif backend == "cudnn":
        # cuDNN implementation
        pass
```

**Pattern 3: Auto Backend Selection**

For kernels that can automatically select the best backend:

```python
def _heuristic_func(suitable_backends, q, k, v, backend):
    """Return backends in order of preference."""
    if q.shape[-1] <= 128:
        preferred = ["cutlass", "cudnn"]
    else:
        preferred = ["cudnn", "cutlass"]
    return [b for b in preferred if b in suitable_backends]

@backend_requirement(
    backend_checks={
        "cutlass": _cutlass_check,
        "cudnn": _cudnn_check,
    },
    common_check=_common_validation,
    heuristic_func=_heuristic_func,  # Required when backend="auto" is used
)
def attention(q, k, v, backend="auto"):
    if backend == "auto":
        backend = attention.suitable_auto_backends[0]
    # ... rest of implementation
```

#### Features Added by `@backend_requirement`

The decorator adds these methods to the wrapped function:

```python
# Check if a backend is supported (optionally for a specific CC)
scale.is_backend_supported("cutlass")           # True/False
scale.is_backend_supported("cutlass", cc=90)    # True/False for Hopper

# Check if any backend supports this compute capability
scale.is_compute_capability_supported(90)       # True/False

# Check if a backend exists
scale.has_backend("cutlass")                    # True/False

# Check if there are multiple backend choices
scale.has_backend_choices()                     # True/False
```

#### `skip_check` Keyword Argument

The decorator adds a `skip_check` keyword argument to bypass validation for performance-critical code paths:

```python
# Normal call with validation
result = scale(x, 2.0)

# Skip validation for performance (use with caution!)
result = scale(x, 2.0, skip_check=True)
```

#### Check Function Requirements

Check functions must:
1. Accept the same arguments as the decorated function
2. Return `True` if validation passes
3. Raise `ValueError` with descriptive message if validation fails
4. Be decorated with `@supported_compute_capability` to specify supported architectures

## Step 6: Write Tests in `tests/`

Create tests following the flat `tests/test_<kernel>.py` layout. The `conftest.py` provides: `device` (CUDA, skips if unavailable), `dtype`/`dtype_all` fixtures, `batch_seq_hidden` common shapes, and `get_rtol_atol(dtype)` helper.

Create `tests/test_scale.py`:

```python
import pytest
import torch

import oasr


class TestScale:
    """Tests for oasr.scale() functional API."""

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("size", [128, 1024, 4096])
    def test_scale_correctness(self, dtype, size):
        """Test scale operation correctness."""
        x = torch.randn(size, dtype=dtype, device="cuda")
        factor = 3.14

        y = oasr.scale(x, factor)

        expected = x * factor
        if dtype == torch.float32:
            rtol, atol = 1e-5, 1e-6
        else:
            rtol, atol = 1e-3, 1e-3

        torch.testing.assert_close(y, expected, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_scale_destination_passing(self, dtype):
        """Test scale with pre-allocated output."""
        x = torch.randn(1024, dtype=dtype, device="cuda")
        out = torch.empty_like(x)
        factor = 2.0

        result = oasr.scale(x, factor, out=out)

        # Should return the same tensor
        assert result.data_ptr() == out.data_ptr()

        expected = x * factor
        torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-3)

    def test_scale_cpu_error(self):
        """Test that CPU tensors raise an error."""
        x = torch.randn(128, dtype=torch.float32)

        with pytest.raises(Exception):
            oasr.scale(x, 2.0)
```

**Key points:**

- Use `pytest.mark.parametrize` for multiple configurations
- Compare against reference implementation
- Set appropriate tolerances per dtype (use `get_rtol_atol()` from conftest)
- Test destination-passing style: verify `result.data_ptr() == out.data_ptr()`
- Test error cases

**Real example** (from `tests/test_activation.py`):

```python
class TestGLU:
    @pytest.mark.parametrize(
        "batch_size,seq_len,channels",
        [(2, 128, 256), (4, 256, 512)],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_glu(self, batch_size, seq_len, channels, dtype):
        x = torch.randn(batch_size, seq_len, 2 * channels, device="cuda", dtype=dtype)
        output = oasr.glu(x)
        expected = F.glu(x, dim=-1).to(dtype)
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)

    def test_glu_destination_passing(self, dtype):
        x = torch.randn(2, 128, 512, device="cuda", dtype=torch.float16)
        out = torch.empty(2, 128, 256, device="cuda", dtype=torch.float16)
        result = oasr.glu(x, out=out)
        assert result.data_ptr() == out.data_ptr()
```

### Testing with Architecture Requirements

When your kernel has architecture requirements, add skip checks:

```python
import pytest
import torch
from oasr.utils import is_sm90a_supported

def test_hopper_kernel():
    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("SM90a is not supported on this GPU")
    # Test code here
    ...
```

## Step 7: Register in AOT

Add the generator to `gen_all_modules()` in `oasr/aot.py`. That one list is what
an ahead-of-time build compiles (`python -m oasr.aot --out-dir DIR`), what
`oasr jit status` reports on and what `oasr tune prebuild --all` warms, so a
kernel that is missing from it is compiled on first use even in an image that
was meant to need no compiler -- and fails outright under `OASR_DISABLE_JIT=1`.

```python
def gen_all_modules() -> List:
    ...
    from oasr.jit.scale import gen_scale_module  # NEW

    modules = [
        gen_activation_module(),
        gen_norm_module(),
        ...
        gen_scale_module(),  # NEW
    ]
    # A family with one module per cell, or none on some architectures,
    # returns a list and extends:
    modules += gen_fmha_modules()
    return modules
```

Nothing else is needed for AOT: the build runs the same `JitSpec` the JIT does,
and a precompiled module is recognised by its sources and flags
(`JitSpec.source_key`), so there is no second set of sources to keep in step.
Check it:

```bash
python -m oasr.aot --list | grep scale        # it is in the set
python -m oasr.aot --out-dir /tmp/aot --module scale
OASR_AOT_DIR=/tmp/aot oasr jit status | grep scale     # "precompiled"
```

### A kernel written in the CuTe DSL

A CuTe-DSL kernel (`oasr/kernels/cute/`) is not a `JitSpec` -- the DSL compiles
it, not `nvcc` -- but it follows the same lifecycle through
`oasr.jit.cute_dsl.CuteDslJitSpec`: a provider, the JIT cache, a compile whose
result is exported and kept. The compile site never calls `cute.compile` for
its result. It describes the kernel and hands over the function that compiles
it (`oasr/jit/recurrent_cute.py` is the shortest example):

```python
def _scale_spec(arch, dtype_str, tile):
    from . import cute_dsl

    return cute_dsl.CuteDslJitSpec(
        "scale",                                    # family: the cache directory cute_scale/
        f"scale_{dtype_str}_{'x'.join(map(str, tile))}",   # a label for people
        {"arch": list(arch), "dtype": dtype_str, "tile": list(tile)},   # the WHOLE specialization
        functools.partial(_compile_scale, arch, dtype_str, tile),
        sources=(__file__,),                        # this module is part of what is compiled
    )

@functools.cache
def _compiled_scale(arch, dtype_str, tile):
    return _scale_spec(arch, dtype_str, tile).build_and_load()

def _compile_scale(arch, dtype_str, tile, **compile_options):
    ...                                             # the kernel object, its descriptors
    return cute.compile(inst, *args, stream, **compile_options)

cute_dsl.register_family("scale", lambda p: _scale_spec(tuple(p["arch"]), p["dtype"], tuple(p["tile"])))
```

Three rules, each a way to load a stale or a wrong kernel if broken:

- **`params` is everything the compiled kernel depends on that is not in its
  sources.** It names the object on disk. A value the compile reads from an
  environment variable or from a module outside `oasr/kernels/cute` and the
  compile site is not in the key.
- **Compile with the `compile_options` you are given.** They carry TVM-FFI and
  the target; the engine-less compile used for the export produces the same
  object.
- **Register the family**, so a recorded kernel can be rebuilt from its
  identity: that is how `python -m oasr.aot` packages the specializations a
  warm cache holds, and how `oasr jit status` reports them.

A family with a finite, model-independent set (the recurrent step's tile table)
also returns it from a function `oasr.aot.gen_cute_dsl_specs` calls. Test the
key the way `tests/kernels/test_cute_dsl_cache.py` does, and run the kernel in
two processes: the second must compile nothing and give the same bits.

## Step 8: Export API

Edit `oasr/__init__.py`:

```python
from .scale import scale as scale
```

Add `"scale"` to the `__all__` list.

## Step 9: Run and Test

```bash
# The kernel compiles automatically on first use
pytest tests/test_scale.py -v

# Run a single test
pytest tests/test_scale.py::TestScale::test_scale_correctness -v
```

## Step 10: Add Benchmark

**All new kernels should have benchmarks.** This helps track performance regressions and allows users to compare against other implementations.

Benchmarks follow the **family module** pattern: one file per `oasr/functionals/`
module under `benchmarks/kernels/`, registered in `benchmarks/core/registry.py`.
The shared driver owns config resolution, refcheck, the timed loop and the CSV
row, so a family declares only what is genuinely its own. Reference:
`benchmarks/kernels/activation.py`.

Create `benchmarks/kernels/scale.py`:

```python
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Scale -- ``oasr/functionals/scale.py``."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Dict

import torch

import oasr
from benchmarks.core.driver import Work, params_of
from benchmarks.core.metrics import dtype_size

SUBROUTINES = ["scale"]

DEFAULT_CONFIGS: Dict[str, list] = {
    "scale": [
        {"batch": 64, "seq": 250, "channels": 256},
        {"batch": 64, "seq": 250, "channels": 512},
    ],
}


def parse_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--seq", type=int, default=None)
    parser.add_argument("--channels", type=int, default=None)


def resolve_configs(args: argparse.Namespace, subroutine: str) -> list:
    if all(v is not None for v in (args.batch, args.seq, args.channels)):
        return [{"batch": args.batch, "seq": args.seq, "channels": args.channels}]
    return DEFAULT_CONFIGS[subroutine]


def build_fns(
    subroutine: str, cfg: dict, dtype: torch.dtype, args: argparse.Namespace
) -> Dict[str, Callable[[], Any]]:
    x = torch.randn(cfg["batch"], cfg["seq"], cfg["channels"], device="cuda", dtype=dtype)
    return {"cuda": lambda: oasr.scale(x, 2.0), "torch": lambda: x * 2.0}


def describe(subroutine: str, cfg: dict, dtype: torch.dtype) -> Work:
    b, s, c = cfg["batch"], cfg["seq"], cfg["channels"]
    # Memory-bound: declare bytes, leave flops None so the tflops cell stays
    # empty rather than reporting a misleading zero.
    return Work(
        shape=f"[{b}, {s}, {c}]",
        params=params_of(cfg),
        bytes=b * s * c * dtype_size(dtype) * 2,
    )
```

`SUBROUTINES`, `DEFAULT_CONFIGS`, `parse_args`, `resolve_configs`, `build_fns`
and `describe` are the whole contract. Optional module-level declarations:
`FORCE_DTYPE`, `REF_BACKEND`, `INTERLEAVE`, `TOLERANCES`, `NON_GATING_BACKENDS`.

Register it in `benchmarks/core/registry.py`:

```python
KERNEL_FAMILIES: Dict[str, str] = {
    ...
    "scale": "benchmarks.kernels.scale",
}
```

which makes this work:

```bash
python benchmarks/run.py --family scale --batch 64 --seq 250 --channels 512 --refcheck
```

Add a representative line to `benchmarks/testlists/all_kernels.txt` so the
family is covered by the sweep.

## Existing OASR Kernel Families

When adding a new kernel, look at these existing families as references:

| Family | Kernel Header | Launcher | Binding | JIT Generator | Python API |
|--------|--------------|----------|---------|---------------|------------|
| **Activation** | `include/oasr/activation.cuh` | `csrc/activation.cu` | `csrc/activation_jit_binding.cu` | `jit/activation.py` | `functionals/activation.py` |
| **Norm** | `include/oasr/norm.cuh` | `csrc/norm.cu` | `csrc/norm_jit_binding.cu` | `jit/norm.py` | `functionals/norm.py` |
| **Conv1D** | `include/oasr/conv/conv1d.cuh` | `csrc/conv.cu` | `csrc/conv_jit_binding.cu` | `jit/conv.py` | `functionals/conv.py` |
| **Conv2D** | `include/oasr/conv/conv2d.cuh` | `csrc/conv2d.cu` | `csrc/conv2d_jit_binding.cu` | `jit/conv.py` | `functionals/conv.py` |
| **GEMM** (tuned tiles) | `include/oasr/gemm/gemm_cutlass_template.h` | `csrc/templates/gemm_cutlass_template.cu.jinja`, rendered once per config (launcher and binding in one file) | -- | `jit/gemm.py` | `functionals/gemm.py` |
| **GEMM** (dispatching entry, portable) | `include/oasr/gemm/gemm.cuh` | `csrc/gemm.cu` | `csrc/gemm_jit_binding.cu` | `jit/portable.py` | `oasr.jit.portable.load("gemm")` |
| **BMM** | `include/oasr/gemm/bmm.cuh` | `csrc/bmm.cu` | `csrc/bmm_jit_binding.cu` | `jit/gemm.py` | `functionals/gemm.py` |
| **Group GEMM** (tuned tiles) | `include/oasr/gemm/gemm_cutlass_template.h` | `csrc/templates/group_gemm_cutlass_template.cu.jinja`, rendered once per config | -- | `jit/gemm.py` | `functionals/gemm.py` |
| **Group GEMM** (dispatching entry, portable) | `include/oasr/gemm/group_gemm.cuh` | `csrc/group_gemm.cu` | `csrc/group_gemm_jit_binding.cu` | `jit/portable.py` | `oasr.jit.portable.load("group_gemm")` |
| **Scaled GEMM** (8-bit, several lanes) | `include/oasr/scaled_mm/` (`*_cutlass_template.h` for the 2.x lanes, `*_sm90.h` for the native ones) | `csrc/templates/scaled_mm_cutlass_template{,_sm90}.cu.jinja`, rendered once per variant | -- | `jit/scaled_mm.py` | `functionals/scaled_mm.py`, bound per layer by `quantization/kernels/lanes.py` |

## Adding a kernel generation (a lane) to an existing family

A new CUTLASS generation for a GEMM that already exists -- the native wgmma / tcgen05 / TMA lanes
of the 8-bit `scaled_mm` are the worked example -- is not a new family. The launcher signature,
the Python API and the layer stay; what is added is a *lane*: a config space, a JIT module and
tuning entries of its own (`oasr/jit/scaled_mm.py`).

1. **Config header.** A schedule specialization in `include/oasr/scaled_mm/cutlass_scaled_mm_configs_sm90.h`,
   with a `static_assert` for every constraint CUTLASS's builder has (tile, cluster, element
   type). One variant that trips an assert fails its whole module.
2. **The same constraints in Python** (`_native_buildable`): nothing that would not build is ever
   rendered. Find the constraints by compiling candidates, not by reading: the sm120 mainloop
   needs two pipeline stages in shared memory, which only a build of 128x256 reveals.
3. **Lane id, schedules, tiles, module name**: `NATIVE_LANE_ID`, `_NATIVE_SCHEDULES`,
   `_NATIVE_TILES`, `NATIVE_MODULE_NAME`. One JIT module per lane: CUTLASS's one-time statics are
   GNU-unique across `.so` files, so two generations never share a library.
4. **Selection from measurements.** Sweep more candidates than you intend to ship against every
   variant of the lane being replaced, with `oasr.tune.build_scaled_mm.measure_case`, over the
   layer shapes of several architectures and M from 1 to 16384. Ship the smallest set within a
   few percent of the best, and write the rule per SM, not per output count.
5. **Does it replace the old lane or serve beside it?** Beside it only if the two compute the
   same bits (`_COMPANION_LANE`) -- then compare them bit for bit over tens of millions of outputs
   at K of every remainder, and encode what you find (`serves_shape`). Otherwise a mix per shape
   makes a row depend on its batch.
6. **The layer's lane class** in `oasr/quantization/kernels/lanes.py`, ahead of the lane it
   precedes in `_LANES`, and exported from the package.
7. **Rebuild the shipped tuning file** of the architecture. Its entries were measured before the
   lane existed and name the old lane's tiles for exactly the regions the new one wins. Keep the
   census files (`.artifacts/`), or the next rebuild starts by regenerating them.
8. **AOT and prebuild** follow from `gen_all_modules()` when the family's generator lists the
   lanes a device serves from (`served_lanes`); check `python -m oasr.aot --list` and
   `oasr jit status`.
9. **Tests**: the config space and the rule as pure functions (fake the device with
   `_device_capability`, so they run on any machine); on the device, every variant against the
   reference, the lanes against each other bitwise, batch independence *across* the lane
   boundary, graph replay, and the whole model with the new tile forced onto every GEMM it may
   serve. Watch the bitwise test fail with the rule switched off.
10. **Other architectures.** A shared header changed: cross-compile the other lanes'
    modules (`OASR_CUDA_ARCH_LIST=9.0`, `10.0`) and diff their SASS before and after
    (`cuobjdump -sass`); compile the new lane for its sibling capability (`12.1`) and count its
    MMA instructions. And build once with the toolkit CI uses (nvcc 13.0).

## Summary of Files Created/Modified

```
include/oasr/scale.cuh                  # NEW: CUDA kernel definition
csrc/scale.cu                           # NEW: TVM-FFI launcher
csrc/scale_jit_binding.cu               # NEW: TVM-FFI binding
oasr/jit/scale.py                       # NEW: JIT generator
oasr/functionals/scale.py                           # NEW: Python API
oasr/__init__.py                        # MODIFIED: Export API
oasr/aot.py                             # MODIFIED: Register AOT
tests/test_scale.py                     # NEW: Unit tests
benchmarks/kernels/scale.py             # NEW: Benchmark family module
benchmarks/core/registry.py             # MODIFIED: Register the family
benchmarks/bench_scale.py               # NEW: Standalone benchmark wrapper
```
