#!/usr/bin/env bash
# Check an OASR development image from the inside (installed as oasr-dev-validate).
#
#   oasr-dev-validate                       the image: tools, Python environment,
#                                           compilers, permissions -- no GPU needed
#   oasr-dev-validate --runtime             + what the container runtime and the host
#                                           allow: signals, ptrace, perf events, GPU
#                                           performance counters (warnings, never
#                                           failures: the image cannot change them)
#   oasr-dev-validate --gpu                 + the GPU: driver, torch on CUDA, a
#                                           kernel nvcc builds and runs
#   oasr-dev-validate --gpu --source DIR --install [--smoke]
#                                           + build the checkout at DIR into the
#                                           environment (`pip install -e`), import it,
#                                           and with --smoke JIT-compile and test a
#                                           kernel family
#
# --install writes oasr/_C*.so and oasr/_core*.so into DIR and, when DIR has no
# CUTLASS headers, links 3rdparty/cutlass to the image's /opt/cutlass: point it at a
# scratch worktree, not at a checkout another environment builds into.
#
# Every probe is safe where signals or ptrace are denied: nothing waits on a stop,
# on a signal, or on a child that would not exit by itself.
#
# Exit status: 0 when every check passed (warnings allowed), 1 otherwise.
set -uo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

gpu=0 runtime=0 install=0 smoke=0 source_dir=
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu) gpu=1 ;;
        --runtime) runtime=1 ;;
        --install) install=1 ;;
        --smoke) smoke=1 ;;
        --source) source_dir=${2:?--source needs a directory}; shift ;;
        -h | --help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
if { [ "${install}" = 1 ] || [ "${smoke}" = 1 ]; } && [ -z "${source_dir}" ]; then
    echo "--install and --smoke need --source DIR" >&2
    exit 2
fi

if [ -t 1 ]; then
    green=$'\033[32m' red=$'\033[31m' yellow=$'\033[33m' bold=$'\033[1m' reset=$'\033[0m'
else
    green='' red='' yellow='' bold='' reset=''
fi
passed=0 failed=0 warned=0
section() { printf '\n%s== %s%s\n' "${bold}" "$*" "${reset}"; }
ok() { printf '  %sok%s    %s\n' "${green}" "${reset}" "$*"; passed=$((passed + 1)); }
fail() { printf '  %sFAIL%s  %s\n' "${red}" "${reset}" "$*"; failed=$((failed + 1)); }
warn() { printf '  %swarn%s  %s\n' "${yellow}" "${reset}" "$*"; warned=$((warned + 1)); }
# info: a fact about this container worth knowing, which is neither a pass nor a problem.
info() { printf '  %sinfo%s  %s\n' "${bold}" "${reset}" "$*"; }
# check NAME CMD...: run CMD; ok with the first line of its output, or FAIL with the last lines.
check() {
    local name=$1 out
    shift
    if out=$("$@" 2>&1); then
        ok "${name}${out:+  (${out%%$'\n'*})}"
    else
        fail "${name}"
        printf '%s\n' "${out}" | tail -n 8 | sed 's/^/          /'
    fi
}

tmp=$(mktemp -d)
trap 'rm -rf "${tmp}"' EXIT

# ---------------------------------------------------------------------------
section "image"
if [ -r /etc/oasr-dev/build-info ]; then
    ok "build info: $(tr '\n' ' ' </etc/oasr-dev/build-info)"
else
    warn "no /etc/oasr-dev/build-info: not the OASR development image?"
fi

missing=()
for tool in python pip uv nvcc gcc g++ cmake ninja ccache make git git-lfs gh rg fd jq tmux \
    gdb gdbserver cuda-gdb compute-sanitizer cuobjdump nvdisasm ncu valgrind eu-stack patchelf \
    strace ltrace perf pidstat mpstat iostat lstopo-no-graphics hwloc-bind lspci numactl \
    /usr/bin/time bc hyperfine stress-ng htop nvtop clang-format clangd shellcheck rustc cargo \
    rustfmt cargo-clippy rust-gdb cargo-deny cargo-about protoc grpcurl node npm tini ffmpeg \
    py-spy pyinstrument memray kernprof gdb-attach py-spy-attach pre-commit black isort ruff \
    mypy pytest mkdocs twine auditwheel check-wheel-contents modal sudo; do
    command -v "${tool}" >/dev/null 2>&1 || missing+=("${tool}")
done
if [ ${#missing[@]} -eq 0 ]; then ok "every expected tool is on PATH"; else fail "not on PATH: ${missing[*]}"; fi
if command -v nsys >/dev/null 2>&1; then ok "nsys ($(nsys --version 2>/dev/null))"; else warn "no nsys (built with NSYS_PACKAGE empty?)"; fi

check "python, torch and the CUDA they agree on" python - <<'EOF'
import re, subprocess, sys
import torch
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__.startswith("2.12."), f"torch {torch.__version__}: oasr._C needs 2.12"
nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True).stdout
toolkit = re.search(r"release (\d+)\.(\d+)", nvcc).groups()
assert torch.version.cuda.split(".")[0] == toolkit[0], f"torch CUDA {torch.version.cuda} vs nvcc {'.'.join(toolkit)}"
print(f"python {sys.version.split()[0]}, torch {torch.__version__} (CUDA {torch.version.cuda}), nvcc {'.'.join(toolkit)}")
EOF

check "Python packages import" python - <<'EOF'
import importlib
modules = [
    # oasr-server's dependencies and extras
    "torch", "numpy", "tvm_ffi", "jinja2", "yaml", "ninja", "filelock", "packaging",
    "soundfile", "soxr", "librosa", "httpx", "websockets", "huggingface_hub", "safetensors",
    "sentencepiece", "tokenizers", "cutlass", "cutlass.cute", "cuda.bindings.driver", "triton",
    # what the tests and benchmarks reach for
    "torchaudio", "torchaudio.compliance.kaldi", "torchcodec", "transformers", "typeguard",
    "scipy", "matplotlib", "pyarrow", "psutil", "pynvml", "grpc", "grpc_tools", "requests",
    # build backends and release checks
    "setuptools", "setuptools_rust", "pybind11", "wheel", "build", "twine", "auditwheel",
    # profilers, the Modal matrix, parallel tests
    "pyinstrument", "memray", "line_profiler", "nvtx", "modal", "aiohttp", "xdist",
]
failures = []
for name in modules:
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report every failure, not the first
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
if failures:
    raise SystemExit("\n".join(failures))
print(f"{len(modules)} modules")
EOF
check "no broken requirements (pip check)" python -m pip check
# The image is optional about k2 (WITH_K2); report it, never fail on it.
if python -c 'import k2' >/dev/null 2>&1; then
    ok "k2 ($(python -c 'import importlib.metadata as m; print(m.version("k2"))'))"
else
    warn "no k2 (built with WITH_K2=0)"
fi

cat >"${tmp}/probe.cu" <<'EOF'
#include <cstdio>
__global__ void fill(int* out) { out[threadIdx.x] = 2 * threadIdx.x; }
int main() {
    int* d = nullptr;
    int h[32];
    if (cudaMalloc(&d, sizeof h) != cudaSuccess) return 2;
    fill<<<1, 32>>>(d);
    if (cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
    for (int i = 0; i < 32; ++i)
        if (h[i] != 2 * i) return 4;
    std::printf("kernel ran on the device\n");
    return 0;
}
EOF
check "nvcc compiles for sm_80 and sm_120" \
    nvcc -c -gencode arch=compute_80,code=sm_80 -gencode arch=compute_120,code=sm_120 \
    -o "${tmp}/probe.o" "${tmp}/probe.cu"
check "cargo builds a crate" bash -c '
    set -e
    cargo new --quiet --vcs none --name probe "$1/probe"
    cd "$1/probe"
    CARGO_TARGET_DIR="$1/target" cargo build --quiet --offline
    "$1/target/debug/probe"
    rustc --version' _ "${tmp}"
check "CUTLASS headers at /opt/cutlass" \
    bash -c 'grep -m1 -E "define CUTLASS_(MAJOR|VERSION)" /opt/cutlass/include/cutlass/version.h'
# rust/proto imports google/protobuf/duration.proto; protoc finds it only when
# libprotobuf-dev is installed, and the gRPC crate (so oasr._core) fails without.
check "protoc resolves the protobuf well-known types" bash -c '
    printf "%s\n" "syntax = \"proto3\";" "import \"google/protobuf/duration.proto\";" \
        "message Probe { google.protobuf.Duration d = 1; }" >"$1/probe.proto"
    protoc -I "$1" --descriptor_set_out="$1/probe.pb" "$1/probe.proto" && protoc --version' _ "${tmp}"
check "valgrind runs a program" bash -c 'valgrind -q --error-exitcode=1 /bin/true && valgrind --version'
check "perf runs (whatever the host kernel)" perf --version
check "rust-src is installed" bash -c 'test -d "$(rustc --print sysroot)/lib/rustlib/src/rust/library" && echo rust-src'
check "gdb-attach and py-spy-attach carry CAP_SYS_PTRACE" bash -c '
    getcap /usr/bin/gdb-attach /usr/local/bin/py-spy-attach | grep -c cap_sys_ptrace | grep -qx 2 &&
        echo "file capability set (granted only where the runtime allows it: see --runtime)"'

# ---------------------------------------------------------------------------
section "user and permissions"
if name=$(whoami 2>/dev/null); then
    ok "running as ${name} ($(id))"
elif [ -w /etc/passwd ]; then
    fail "UID $(id -u) has no passwd entry (the entrypoint adds one: was it bypassed?)"
else
    warn "UID $(id -u) has no passwd entry, so whoami and ssh fail: run with group 0 (--group-add 0) for one"
fi
check "getpass.getuser() (torch.compile calls it)" python -c 'import getpass; print(getpass.getuser())'
if [ "$(id -u)" = 0 ]; then warn "running as root: fine for a container, but agents that refuse root will refuse"; fi
if [ "$(id -u)" != 0 ]; then
    if sudo -n true >/dev/null 2>&1; then
        ok "passwordless sudo"
    else
        info "no sudo here (no_new_privs, or allowPrivilegeEscalation: false); nothing in the image needs it"
    fi
fi
site_packages=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cache=${XDG_CACHE_HOME:-${HOME}/.cache}
# Every directory a session writes to.  Missing ones are created first, which is
# itself the test for those (uv's and pip's caches are made on first use).
for dir in "${HOME}" "${cache}" "${OASR_JIT_DIR:-${cache}/oasr/jit}" "${HF_HOME:-${cache}/huggingface}" \
    "${TRITON_CACHE_DIR:-${HOME}/.triton}" "${TORCHINDUCTOR_CACHE_DIR:-${cache}/torchinductor}" \
    "${cache}/uv" "${cache}/pip" "${CARGO_HOME:-${HOME}/.cargo}" "${RUSTUP_HOME:-${HOME}/.rustup}" \
    "${site_packages}" /workspace; do
    mkdir -p "${dir}" 2>/dev/null
    if probe=$(mktemp -p "${dir}" .oasr-dev-validate.XXXXXX 2>/dev/null); then
        rm -f "${probe}"
        ok "writable: ${dir}"
    else
        fail "not writable: ${dir}"
    fi
done
# Everything above is lost with the container unless /cache is a volume.
if command -v mountpoint >/dev/null && ! mountpoint -q "${cache}"; then
    info "${cache} is not a mounted volume: compiled kernels, downloads and crates go with the container"
fi

# ---------------------------------------------------------------------------
# What the runtime and the host allow.  None of it is the image's to change, so
# none of it fails: docs/development_image.md, "Without root", says what to ask
# for.  Each probe returns on its own: no waiting on a stop or on a signal.
if [ "${runtime}" = 1 ]; then
    section "runtime: what the container runtime and the host allow"
    while IFS=$'\t' read -r level message; do
        case "${level}" in
            ok) ok "${message}" ;;
            info) info "${message}" ;;
            *) warn "${message}" ;;
        esac
    done < <(python - <<'EOF'
import ctypes, errno, os, resource, signal, struct, subprocess


def say(level, message):
    print(f"{level}\t{message}", flush=True)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def status(field):
    for line in (read("/proc/self/status") or "").splitlines():
        if line.startswith(field + ":"):
            return line.split(":", 1)[1].strip()
    return "?"


def name(err):
    return errno.errorcode.get(err, str(err))


libc = ctypes.CDLL(None, use_errno=True)
label = read("/proc/self/attr/apparmor/current") or read("/proc/self/attr/current") or "none"
nnp = status("NoNewPrivs") == "1"
say("info", f"seccomp mode {status('Seccomp')}, NoNewPrivs {status('NoNewPrivs')}, "
            f"CapEff {status('CapEff')}, CapBnd {status('CapBnd')}, LSM label {label}")

# Signals: SIGTERM to a child that exits by itself in 2 s whatever happens.
child = subprocess.Popen(["sleep", "2"])
try:
    os.kill(child.pid, signal.SIGTERM)
    say("ok", "signals: a process can stop its own child (Popen.terminate, timeout, kill)")
except OSError as exc:
    say("warn", f"signals: kill() of an own child is refused ({name(exc.errno)}): Popen.terminate/kill "
                "and timeout fail, tests that stop a subprocess fail, servers a benchmark "
                "started cannot be stopped.  Usually the AppArmor profile")
child.wait()

# ptrace: a forked child asks to be traced, reports, and exits; it never stops.
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
libc.ptrace.restype = ctypes.c_long
r, w = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r)
    rc = libc.ptrace(0, 0, None, None)  # PTRACE_TRACEME
    os.write(w, str(ctypes.get_errno() if rc != 0 else 0).encode())
    os._exit(0)
os.close(w)
err = int(os.read(r, 16) or b"-1")
os.close(r)
os.waitpid(pid, 0)
if err == 0:
    say("ok", "ptrace: a process can trace its own child (gdb, cuda-gdb, py-spy record, ltrace, nsys)")
else:
    say("warn", f"ptrace: refused ({name(err)}): gdb, cuda-gdb, py-spy and ltrace cannot run a program, "
                "nsys cannot launch one, and strace can hang beyond reach -- do not run strace "
                "here.  Usually the AppArmor profile")

scope = read("/proc/sys/kernel/yama/ptrace_scope")
bounding = status("CapBnd")
cap_ptrace = bounding != "?" and int(bounding, 16) >> 19 & 1  # CAP_SYS_PTRACE is bit 19
if scope == "0":
    say("ok", "attach: any of your processes (py-spy dump --pid, gdb -p)")
elif nnp or not cap_ptrace:
    why = "no_new_privs is set" if nnp else "CAP_SYS_PTRACE is outside the bounding set"
    say("info", f"attach: only to your own descendants (ptrace_scope {scope}); {why}, so "
                "gdb-attach and py-spy-attach cannot lift that")
else:
    say("ok", f"attach: ptrace_scope {scope}, but gdb-attach and py-spy-attach get CAP_SYS_PTRACE")

# perf events: a user-space software counter on this process.
attr = bytearray(128)
struct.pack_into("<IIQ", attr, 0, 1, len(attr), 1)  # PERF_TYPE_SOFTWARE, size, SW_TASK_CLOCK
struct.pack_into("<Q", attr, 40, 1 | 1 << 5 | 1 << 6)  # disabled, exclude_kernel, exclude_hv
libc.syscall.restype = ctypes.c_long
buf = (ctypes.c_char * len(attr)).from_buffer(attr)
args = (ctypes.c_long(0), ctypes.c_long(-1), ctypes.c_long(-1), ctypes.c_long(0))  # self, any CPU
fd = libc.syscall(ctypes.c_long(298), buf, *args)  # perf_event_open
paranoid = read("/proc/sys/kernel/perf_event_paranoid")
if fd >= 0:
    os.close(fd)
    say("ok", f"perf events: perf and nsys CPU sampling can run (perf_event_paranoid {paranoid})")
else:
    say("warn", f"perf events: perf_event_open refused ({name(ctypes.get_errno())}, perf_event_paranoid "
                f"{paranoid}): no perf, no nsys CPU sampling.  Needs the host at 2 or below and a "
                "seccomp profile that allows the call")

# GPU performance counters: a driver option on the host.
params = read("/proc/driver/nvidia/params")
if params is None:
    say("info", "GPU counters: no NVIDIA driver visible")
elif "RmProfilingAdminOnly: 0" in params:
    say("ok", "GPU counters: ncu and nsys GPU metrics can read them")
else:
    say("warn", "GPU counters: administrators only (RmProfilingAdminOnly: 1): ncu fails with "
                "ERR_NVGPUCTRPERM -- and its program still runs to the end, so check for it")

shm = os.statvfs("/dev/shm")
size = shm.f_frsize * shm.f_blocks
if size < 1 << 30:
    say("warn", f"/dev/shm is {size >> 20} MiB: processes that share tensors fail (--shm-size)")
else:
    say("ok", f"/dev/shm {size >> 30} GiB")
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
say("info", f"open files: {soft} (hard limit {hard}); a loaded oasr-server wants tens of thousands")
EOF
)
fi

# ---------------------------------------------------------------------------
if [ "${gpu}" = 1 ]; then
    section "GPU"
    check "nvidia-smi sees a GPU" bash -c 'nvidia-smi -L | head -n 1; nvidia-smi -L | grep -q .'
    check "torch runs an fp16 GEMM on CUDA" python - <<'EOF'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
torch.manual_seed(0)
a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
torch.testing.assert_close((a @ b).float().cpu(), a.float().cpu() @ b.float().cpu(), atol=0.5, rtol=1e-2)
major, minor = torch.cuda.get_device_capability()
print(f"{torch.cuda.device_count()} device(s); {torch.cuda.get_device_name()} sm_{major}{minor}")
EOF
    check "nvcc builds and runs a kernel for this GPU" \
        bash -c 'nvcc -arch=native -o "$1/probe-kernel" "$1/probe.cu" && "$1/probe-kernel"' _ "${tmp}"
fi

# ---------------------------------------------------------------------------
if [ -n "${source_dir}" ]; then
    section "checkout at ${source_dir}"
    if [ -f "${source_dir}/pyproject.toml" ] && grep -q '^name = "oasr-server"' "${source_dir}/pyproject.toml"; then
        ok "an OASR checkout"
    else
        fail "no OASR checkout at ${source_dir}"
        install=0 smoke=0
    fi
    cutlass="${source_dir}/3rdparty/cutlass"
    if [ -f "${cutlass}/include/cutlass/version.h" ]; then
        ok "3rdparty/cutlass is populated"
    elif [ "${install}" = 1 ] && [ -f /opt/cutlass/include/cutlass/version.h ]; then
        # An uninitialised submodule is an empty directory; anything else is left alone.
        if [ -d "${cutlass}" ] && [ ! -L "${cutlass}" ] && [ -z "$(ls -A "${cutlass}")" ]; then rmdir "${cutlass}"; fi
        if [ ! -e "${cutlass}" ] && ln -s /opt/cutlass "${cutlass}"; then
            warn "3rdparty/cutlass was empty: linked it to /opt/cutlass"
        else
            fail "3rdparty/cutlass has no headers (git submodule update --init, or ln -s /opt/cutlass)"
        fi
    else
        warn "3rdparty/cutlass has no headers: the JIT needs them (git submodule update --init, or ln -s /opt/cutlass)"
    fi

    if [ "${install}" = 1 ]; then
        start=${SECONDS}
        if (cd "${source_dir}" && pip install --no-build-isolation --no-deps -e .) >"${tmp}/install.log" 2>&1; then
            ok "pip install --no-build-isolation --no-deps -e . ($((SECONDS - start)) s)"
        else
            fail "pip install --no-build-isolation --no-deps -e . (last lines of its log:)"
            tail -n 20 "${tmp}/install.log" | sed 's/^/          /'
        fi
        # -P: not from the current directory, which may be another checkout.
        check "oasr, oasr._C and oasr._core import from the checkout" \
            python -P -c 'import pathlib, sys, oasr, oasr._C, oasr._core
from oasr.jit import env
root = pathlib.Path(sys.argv[1]).resolve()
assert pathlib.Path(oasr.__file__).resolve().is_relative_to(root), oasr.__file__
assert env.OASR_SOURCE_KIND == "checkout", env.OASR_SOURCE_KIND
print("oasr", oasr.__version__, "from", oasr.__file__)' "${source_dir}"
        check "oasr-server starts (--help)" bash -c 'oasr-server --help | head -n 1'
    fi

    if [ "${smoke}" = 1 ]; then
        if [ "${gpu}" = 1 ] && python -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
            start=${SECONDS}
            if (cd "${source_dir}" && python -m pytest -q -x -p no:cacheprovider \
                tests/kernels/test_conv.py::TestDepthwiseConv1D) >"${tmp}/smoke.log" 2>&1; then
                ok "JIT smoke test: tests/kernels/test_conv.py::TestDepthwiseConv1D ($((SECONDS - start)) s)"
            else
                fail "JIT smoke test: tests/kernels/test_conv.py::TestDepthwiseConv1D (last lines:)"
                tail -n 20 "${tmp}/smoke.log" | sed 's/^/          /'
            fi
        else
            warn "--smoke needs --gpu and a visible GPU: skipped"
        fi
    fi
fi

printf '\n%s%d passed, %d failed, %d warnings%s\n' "${bold}" "${passed}" "${failed}" "${warned}" "${reset}"
[ "${failed}" = 0 ]
