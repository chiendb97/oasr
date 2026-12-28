# OASR serving image: oasr-server on CUDA 13, from the published wheel.
#
#   docker build -t oasr docker/                                 # oasr-server from PyPI
#   docker build -t oasr --build-arg OASR_VERSION=0.1.0 docker/  # a pinned release
#   docker build -t oasr --build-context wheels=dist/ docker/    # a wheel you built (cp312)
#
#   docker run --gpus all -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 \
#     -v oasr-cache:/cache oasr --ckpt-dir openai/whisper-tiny
#
# Published on the host's loopback there: the server inside listens on every
# interface (OASR_HTTP_BIND / OASR_GRPC_BIND below), so a port published
# without an address is open to whoever can reach the host.  For that, set
# OASR_API_KEY.
#
# The release workflow builds it the third way, from the wheel it just checked,
# so the image and PyPI ship the same bytes.  docker/Dockerfile.dev is the
# development image, a different one on the same base: the toolchains and the
# locked environment, with a checkout mounted at run time and no OASR in it
# (docs/development_image.md).

# The CUDA *devel* image, not -runtime: OASR compiles its kernels for the GPU
# it finds, on first use, with nvcc and the toolkit headers.  13.0 is the CUDA
# PyPI's torch 2.12 is built for.
ARG CUDA_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu24.04

# The wheel to install.  Empty unless a build passes `--build-context
# wheels=<dir>`, which replaces this stage; the image then installs from PyPI.
FROM scratch AS wheels

FROM ${CUDA_IMAGE}

# Empty: the latest release on PyPI.  Ignored when a wheel is passed.
ARG OASR_VERSION=
# The CuTeDSL compiler behind the fused attention kernels (the `attention`
# extra), pinned to the version of the CUTLASS headers the wheel carries: the
# two halves of CUTLASS are released together, and CI runs this pair.
ARG CUTLASS_DSL_VERSION=4.9.0

LABEL org.opencontainers.image.title="OASR" \
      org.opencontainers.image.description="oasr-server: CUDA speech recognition behind an OpenAI-compatible HTTP API, a realtime WebSocket and gRPC" \
      org.opencontainers.image.source="https://github.com/chiendb97/oasr" \
      org.opencontainers.image.documentation="https://chiendb97.github.io/oasr/" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

# python3 is Ubuntu 24.04's 3.12, which the cp312 wheel matches.  tini reaps
# what the server's children leave behind (a compiler killed mid-build, a
# replica of `--gpus`) and forwards signals; curl is the health check.
# Unpinned on purpose: Ubuntu's packages take security fixes within a release.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv tini curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# A virtual environment: Ubuntu's system Python refuses `pip install` (PEP 668).
RUN python3 -m venv /opt/oasr
ENV PATH=/opt/oasr/bin:$PATH

# Unpinned only when neither a wheel nor OASR_VERSION is given: the latest release.
# hadolint ignore=DL3013
RUN --mount=type=bind,from=wheels,target=/wheels \
    set -eu; \
    wheel=; \
    for w in /wheels/oasr_server-*-cp312-*.whl; do [ -e "$w" ] && wheel=$w; done; \
    if [ -n "$wheel" ]; then spec="${wheel}[all]"; \
    else spec="oasr-server[all]${OASR_VERSION:+==$OASR_VERSION}"; fi; \
    echo "installing $spec"; \
    pip install "$spec" "nvidia-cutlass-dsl==${CUTLASS_DSL_VERSION}"; \
    pip check

# The notices that ship with the wheel -- OASR's license and NOTICE, the
# third-party licenses (the Rust crates in oasr._core, pybind11, the PyTorch
# headers, derived sources) -- and the license of the CUTLASS headers the
# kernels are compiled from.
RUN set -eu; \
    site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'); \
    mkdir -p /usr/share/doc/oasr; \
    cp "$site"/oasr_server-*.dist-info/licenses/* /usr/share/doc/oasr/; \
    cp "$site/oasr/_data/3rdparty/cutlass/LICENSE.txt" /usr/share/doc/oasr/CUTLASS-LICENSE.txt; \
    ls /usr/share/doc/oasr

# Not root.  Ubuntu's image ships an `ubuntu` user at UID 1000; OASR takes the UID.
# /cache is group 0's as well, as in the development image: Kubernetes runs a
# pod's `runAsUser` with group 0 unless `runAsGroup` says otherwise, so a UID
# the image never created can still write the kernels and checkpoints.
RUN userdel --remove ubuntu 2>/dev/null || true; \
    useradd --create-home --uid 1000 --shell /usr/sbin/nologin oasr \
 && mkdir -p /cache/oasr-jit /cache/huggingface \
 && chown -R oasr:0 /cache && chmod -R g=u /cache

# Compiled kernels and downloaded checkpoints, in one directory to mount:
# `-v oasr-cache:/cache` keeps both across containers, so only the first start
# compiles and downloads.  A named volume takes this ownership on first use; a
# host directory must be writable by UID 1000, or by group 0 for another UID.
# The server's own default bind is the loopback, and a container's loopback
# reaches nobody: listening on every interface is this image's choice, stated
# here.  Which host addresses that becomes is `docker run -p`'s.
ENV OASR_JIT_DIR=/cache/oasr-jit \
    HF_HOME=/cache/huggingface \
    OASR_HTTP_BIND=0.0.0.0:8080 \
    OASR_GRPC_BIND=0.0.0.0:50051

# Numeric, so Kubernetes' runAsNonRoot can verify it without reading /etc/passwd.
USER 1000:1000
WORKDIR /home/oasr

# HTTP (OpenAI-compatible API, /v1/realtime, /metrics, probes) and gRPC.
EXPOSE 8080 50051

# /readyz answers 200 once the engine has loaded and answered its first
# heartbeat.  The start period covers a cold start: a checkpoint download and
# the first kernel compiles.  It assumes the default --http-bind.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
    CMD ["sh", "-c", "curl -fsS http://127.0.0.1:8080/readyz || exit 1"]

# No default arguments: every flag is also an `OASR_*` variable, so a container
# given only `-e OASR_CKPT_DIR=...` (or a chart's `env:`) serves.  One given
# neither a flag nor a variable says which is missing, and exits.
ENTRYPOINT ["tini", "--", "oasr-server"]
