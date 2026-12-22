cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(oasr LANGUAGES CXX CUDA)

# =============================================================================
# Options
# =============================================================================
# Kernels are JIT-compiled; CMake builds the CPU decoder and Python bindings.
option(BUILD_PYTHON "Build Python bindings (_C pybind11 module)" ON)
option(OASR_USE_K2 "Enable K2 WFST beam search decoder (requires K2)" OFF)
option(OASR_WHEEL "Build for a distributable wheel: _C finds libtorch through the installed torch package" OFF)

# =============================================================================
# Global settings
# =============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# =============================================================================
# CUDA configuration
# =============================================================================
find_package(CUDAToolkit REQUIRED)

# Put -I flags in compile command (not in .rsp) so compile_commands.json and IntelliSense see them
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

# Turing is the floor: compute_70 was dropped by the toolchain (`nvcc
# --list-gpu-arch` starts at compute_75) and OASR has no CUTLASS arch binding
# for it.  Must stay in step with `_TARGET_SMS` in oasr/jit/core.py and
# `resolveSmVersion` in include/oasr/common/arch_dispatch.h.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 100 120)
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-fPIC")

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g -O0")
else()
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas=-v")
endif()

# =============================================================================
# Dependencies
# =============================================================================
# cuBLAS / cuBLAS-Lt / cuDNN / CUTLASS are consumed by JIT-compiled kernels at
# runtime (resolved by TVM-FFI / nvcc), not linked into oasr_core. No
# find_library() calls are needed here.

if(BUILD_PYTHON)
    # Development.Module, not Development: an extension module must not link
    # libpython (the interpreter that loads it provides the symbols), and the
    # manylinux interpreters a wheel is built with ship no libpython to embed.
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_FIND_RESULT
    )

    if(PYBIND11_FIND_RESULT EQUAL 0)
        list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_DIR})
        find_package(pybind11 CONFIG REQUIRED)
        message(STATUS "Found pybind11: ${pybind11_VERSION}")
    else()
        message(STATUS "pybind11 not found. Fetching from GitHub...")
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.11.1
        )
        FetchContent_MakeAvailable(pybind11)
    endif()

    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE TORCH_FIND_RESULT
    )
    if(TORCH_FIND_RESULT EQUAL 0)
        list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
    endif()
    find_package(Torch REQUIRED)
    find_library(TORCH_PYTHON_LIB torch_python
        PATHS "${TORCH_INSTALL_PREFIX}/lib"
        REQUIRED)
    message(STATUS "Found PyTorch: ${Torch_DIR}")
    message(STATUS "Found torch_python: ${TORCH_PYTHON_LIB}")

    # JIT CUDA launchers are not built by this CMake graph; emit a stub .cu so
    # compile_commands.json contains -I<tvm_ffi>/include for IDE/clangd.
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import tvm_ffi.libinfo as L; print(L.find_include_path())"
        OUTPUT_VARIABLE TVM_FFI_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE TVM_FFI_INCLUDE_FIND_RESULT
    )
    if(TVM_FFI_INCLUDE_FIND_RESULT EQUAL 0 AND EXISTS "${TVM_FFI_INCLUDE_DIR}/tvm/ffi/c_api.h")
        message(STATUS "Found TVM-FFI headers (IDE compile_commands): ${TVM_FFI_INCLUDE_DIR}")
        set(OASR_TVM_FFI_INTELLISENSE_STUB "${CMAKE_BINARY_DIR}/oasr_tvm_ffi_intellisense_stub.cu")
        file(WRITE ${OASR_TVM_FFI_INTELLISENSE_STUB}
            "// Generated by CMake — not linked; IDE/clangd compile_commands only.\n"
            "#include \"tvm_ffi_utils.h\"\n"
        )
        add_library(oasr_tvm_ffi_intellisense OBJECT ${OASR_TVM_FFI_INTELLISENSE_STUB})
        # The stub is compiled as part of `all`, so a header tvm_ffi_utils.h
        # includes but this list omits fails `pip install` in a fresh checkout.
        target_include_directories(oasr_tvm_ffi_intellisense PRIVATE
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/csrc
            ${TVM_FFI_INCLUDE_DIR}
            ${CUDAToolkit_INCLUDE_DIRS}
        )
    else()
        message(STATUS "TVM-FFI headers not found (optional). pip install apache-tvm-ffi for JIT/IDE.")
    endif()
endif()

# =============================================================================
# Source files
# =============================================================================
# ---------------------------------------------------------------------------
# oasr_core: only the decoder (CPU-side C++) is statically compiled.
# Kernel launchers + JIT bindings are compiled at runtime by the JIT system.
# ---------------------------------------------------------------------------
set(OASR_SOURCES
    csrc/alignment/word_timings.cc
    csrc/packing/packed_layout.cc
    csrc/tokenizers/symbol_table.cc
    csrc/decoder/ctc/cpu/common/utils.cc
    csrc/decoder/ctc/cpu/context_graph.cc
    csrc/decoder/ctc/cpu/ctc_prefix_beam_search.cc
    csrc/decoder/ctc/cpu/ctc_greedy_search.cc
)

set(OASR_HEADERS
    # Post-decode alignment + tokenizer rendering (CPU, no torch dependency)
    csrc/alignment/word_timings.h
    # A sequence-packed forward's host planning (CPU, no torch dependency)
    csrc/packing/packed_layout.h
    csrc/tokenizers/symbol_table.h

    # Common headers (used by JIT-compiled kernels at runtime)
    include/oasr/common/types.h
    include/oasr/common/vec_dtypes.h
    include/oasr/common/math.h
    include/oasr/common/arch_dispatch.h
    include/oasr/common/epilogue_functors.h

    # Decoder headers
    csrc/decoder/ctc/cpu/common/utils.h
    csrc/decoder/ctc/cpu/context_graph.h
    csrc/decoder/ctc/cpu/ctc_prefix_beam_search.h
    csrc/decoder/ctc/cpu/ctc_greedy_search.h
    csrc/decoder/ctc/cpu/ctc_wfst_beam_search.h
)

# =============================================================================
# Optional: K2 WFST decoder
# =============================================================================
if(OASR_USE_K2)
    # Pass k2_DIR when the package is outside CMake's search path.
    find_package(k2 REQUIRED)

    # Streaming uses internal headers absent from the installed package.
    if(NOT DEFINED K2_SOURCE_DIR AND DEFINED ENV{K2_SOURCE_DIR})
        set(K2_SOURCE_DIR "$ENV{K2_SOURCE_DIR}")
    endif()
    if(NOT DEFINED K2_SOURCE_DIR)
        message(FATAL_ERROR
            "K2_SOURCE_DIR is not set.\n"
            "Point it to the k2 source tree, e.g.:\n"
            "  cmake -DK2_SOURCE_DIR=/opt/k2-src ...")
    endif()

    list(APPEND OASR_SOURCES csrc/decoder/ctc/cpu/ctc_wfst_beam_search.cc)
    list(APPEND OASR_SOURCES csrc/decoder/ctc/cpu/ctc_wfst_streaming_decoder.cc)
    message(STATUS "K2 WFST decoder enabled (k2 version: ${k2_VERSION})")
endif()

# =============================================================================
# Library target (decoder only — kernel launchers are JIT-compiled at runtime)
# =============================================================================
add_library(oasr_core STATIC ${OASR_SOURCES} ${OASR_HEADERS})

target_include_directories(oasr_core PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/csrc
)

if(OASR_USE_K2)
    target_compile_definitions(oasr_core PUBLIC OASR_USE_K2 OASR_K2_STREAMING)
    # k2/torch_api.h includes torch/script.h, so oasr_core needs Torch headers.
    target_include_directories(oasr_core PUBLIC ${TORCH_INCLUDE_DIRS})
    # Public k2 API (torch_api.h) from the installed prefix.
    target_link_libraries(oasr_core PUBLIC k2_torch_api ${TORCH_LIBRARIES})
    # Internal k2 headers from the submodule source tree (not installed).
    # These are required by the streaming decoder (k2/csrc/intersect_dense_pruned.h, etc.)
    target_include_directories(oasr_core PUBLIC ${K2_SOURCE_DIR})
    # k2context: OnlineDenseIntersecter
    # k2_torch:  CreateDenseFsaVec, ShortestPath, GetTexts
    target_link_libraries(oasr_core PUBLIC k2context k2_torch)
    message(STATUS "K2 source dir (internal headers): ${K2_SOURCE_DIR}")
    message(STATUS "Linking oasr_core with K2 (offline + streaming decoders)")
endif()

# =============================================================================
# Python module
# =============================================================================
if(BUILD_PYTHON)
    set(PYBIND_SOURCES
        csrc/pybind/pybind_main.cpp
        # Needs ATen, so it belongs here rather than in ``oasr_core`` — that
        # library is deliberately torch-free (see OASR_SOURCES).
        csrc/streaming/feature_ring.cc
    )

    pybind11_add_module(_C ${PYBIND_SOURCES})

    target_include_directories(_C PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/csrc
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TORCH_INCLUDE_DIRS}
    )

    target_link_libraries(_C PRIVATE oasr_core ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIB})
    target_compile_options(_C PRIVATE ${TORCH_CXX_FLAGS})
    # Record only the libraries _C calls.  torch's CMake targets also hand the
    # link CUDA libraries _C never uses (libnvrtc); Ubuntu's linker drops them by
    # default, RHEL's -- the manylinux image's -- does not, and auditwheel then
    # vendored a 38 MB libnvrtc into the wheel.  torch wraps its own libraries
    # in --no-as-needed, so they stay.
    target_link_options(_C PRIVATE "LINKER:--as-needed")

    if(OASR_WHEEL)
        # A wheel's _C is site-packages/oasr/_C*.so, beside site-packages/torch/.
        # The default RUNPATH is the build machine's library directories -- its
        # torch and CUDA toolkit -- which mean nothing on the user's machine, or
        # worse, name a different CUDA there.  `import oasr` imports torch first,
        # so libtorch and libcudart are normally loaded already; this is the
        # fallback that does not depend on it.  libtorch is never vendored
        # (ci/wheels/build.sh tells auditwheel to leave it out).
        set_target_properties(_C PROPERTIES
            BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH "$ORIGIN/../torch/lib")
    endif()

    # Standalone builds keep generated modules outside the source tree.
    if(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
        set(PYTHON_MODULE_OUTPUT_DIR ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
    else()
        set(PYTHON_MODULE_OUTPUT_DIR ${CMAKE_BINARY_DIR}/oasr)
    endif()

    set_target_properties(_C PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${PYTHON_MODULE_OUTPUT_DIR}
    )

    message(STATUS "Python module will be built to: ${PYTHON_MODULE_OUTPUT_DIR}/_C${CMAKE_SHARED_LIBRARY_SUFFIX}")
endif()


# =============================================================================
# Install rules
# =============================================================================
install(TARGETS oasr_core
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
)

install(DIRECTORY include/oasr/
    DESTINATION include/oasr
    FILES_MATCHING PATTERN "*.h" PATTERN "*.cuh"
)

# =============================================================================
# Summary
# =============================================================================
message(STATUS "")
message(STATUS "=== OASR Build Configuration ===")
message(STATUS "Build type:         ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Python bindings:    ${BUILD_PYTHON}")
message(STATUS "K2 WFST decoder:    ${OASR_USE_K2}")
message(STATUS "================================")
message(STATUS "")
