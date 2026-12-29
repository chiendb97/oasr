# Deployment

How to run `oasr-server` for other machines: in a container, on several GPUs,
behind a proxy that terminates TLS, under something that restarts it. Every
flag is in [serving.md](serving.md); this page is the order to think in.

## The shape of a deployment

- **One server process per GPU.** One engine fills one GPU. `--gpus` starts a
  replica per device behind one pair of ports.
- **One model and one mode per server.** A server is either offline (the upload
  routes) or streaming (the realtime WebSocket and gRPC streams). Two models are
  two servers. Both modes of one model are two replicas, which one launcher puts
  at one address ([below](#several-gpus)).
- **The server is not the edge.** It has one API key and no TLS. Encryption,
  per-user access and rate limits belong to a proxy in front of it.
- **It exits when it cannot serve.** A GPU that no longer runs kernels takes the
  process down with a failure status, on purpose. Run it under something that
  restarts it.

## A container

```bash
docker run -d --name asr --gpus all --restart=on-failure \
    -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 \
    -v oasr-cache:/cache \
    -e OASR_API_KEY="$(openssl rand -hex 32)" \
    ghcr.io/chiendb97/oasr:0.1.0 --ckpt-dir whisper-large-v3-turbo
```

- **`/cache` is a volume, always.** The image sets `OASR_JIT_DIR` and `HF_HOME`
  inside it: the kernels compiled for your GPU and the downloaded checkpoints.
  Without the volume every start compiles for minutes and downloads again.
- **The first start is slow.** Kernels compile on first use. The image's health
  check allows 15 minutes before it counts a failing `/readyz` against the
  container. [Kernels built ahead of time](#kernels-built-ahead-of-time) removes
  the wait.
- **A checkpoint of your own** is a read-only mount:
  `-v /srv/models:/models:ro … --ckpt-dir /models/my-model`.
- **The container listens on every interface** (`OASR_HTTP_BIND=0.0.0.0:8080`,
  `OASR_GRPC_BIND=0.0.0.0:50051`), because its loopback reaches nobody. What
  that exposes is decided by `-p`: publish on the host's loopback, as above,
  when a proxy on the same host is the only client.
- It runs as UID 1000, not root, and needs the host's NVIDIA driver (R580 or
  newer) and the NVIDIA Container Toolkit.

## Kernels built ahead of time

By default a server compiles its kernels for the GPU it finds, the first time
it needs them, and keeps them in `/cache` -- the CuTe-DSL attention kernels
included, so only the first start on a machine pays for them. They can be
compiled once instead, on any machine with the CUDA toolkit, GPU or not:

```bash
# One directory per architecture: sm90a/ for H100, sm120a/ for an RTX 5090.
python -m oasr.aot --out-dir /srv/oasr-aot --arch "9.0a 12.0a"

docker run -d --gpus all -v /srv/oasr-aot:/aot:ro -e OASR_AOT_DIR=/aot \
    -e OASR_DISABLE_JIT=1 ... ghcr.io/chiendb97/oasr:0.1.0 --ckpt-dir whisper-large-v3-turbo
```

- **Build with the image you run.** A precompiled module is loaded only when
  it was built from the sources and flags of the running version, for the
  architecture of the running GPU. Anything else is passed over, and compiled
  as before. Building inside the same image (`docker run --rm -v
  /srv/oasr-aot:/aot --entrypoint python IMAGE -m oasr.aot --out-dir /aot
  --arch ...`) is the simple way to get that.
- **`OASR_DISABLE_JIT=1` makes it a contract.** Without it a module that was
  not precompiled is compiled on first use, and only the log says so. With it
  the server refuses to compile: a module with no stand-in (below) fails the
  first request that needs it, with an error naming it. `oasr jit status
  --require-prebuilt` checks the modules before traffic does. It lists the
  CuTe-DSL kernels too, and does not fail on them.
- **`--arch` takes the compute capability:** `7.5` (T4), `8.0` (A100), `8.6`
  (A10G), `8.9` (L4, L40S), `9.0a` (H100), `10.0f` (B200), `12.0a` (RTX 50).
  Each is its own directory, so one mount serves a mixed fleet.
- **The attention kernels need a GPU and a warm-up.** The CuTe-DSL kernels
  are specialized on a model (its head count and width), so the build packages
  the ones the machine's cache has recorded: start the server once with your
  checkpoint and send it a request, then build on that machine, which must
  have a GPU of the architecture being built for. Without one the build says
  so and packages everything else.
- **A gap degrades before it fails.** With `OASR_DISABLE_JIT=1`, a kernel no
  provider holds is served by the next backend that computes the same thing,
  where there is one: a portable module (`--portable` builds them, one binary
  for every architecture listed) in place of a tuned one, the C++ attention
  lane in place of a missing CuTe-DSL kernel. The log says so once per kernel
  family (`kernel family 'gemm': ... using the portable module`), and
  `oasr doctor` reports it before traffic does: a warning for a stand-in, a
  failure for a kernel that would be refused.
  [kernels.md § When a backend cannot be had](kernels.md#when-a-backend-cannot-be-had)
  has the order and the rules.

## Configuration from the environment

Every flag of `oasr-server` is also an environment variable, named after it:
`--max-batch-size 48` is `OASR_MAX_BATCH_SIZE=48`, `--ckpt-dir` is
`OASR_CKPT_DIR`. `oasr-server --help` prints each flag's variable.

```bash
docker run -d --name asr --gpus all --restart=on-failure \
    -p 127.0.0.1:8080:8080 -v oasr-cache:/cache \
    -e OASR_CKPT_DIR=whisper-large-v3-turbo \
    -e OASR_REQUEST_TIMEOUT_SECS=60 \
    -e OASR_API_KEY="$(openssl rand -hex 32)" \
    ghcr.io/chiendb97/oasr:0.1.0
```

- **A flag wins over its variable**, and the variable over the default. A value
  the flag would refuse is refused from the variable too, at start-up.
- **A switch** (`--log-transcripts`) is on for `true`, `1`, `yes` or `on`, and
  off for `false`, `0`, `no` or `off`.
- **A flag that can be repeated** takes its values comma-separated:
  `OASR_SERVED_MODEL_NAME=whisper,large-v3`. For the `KEY=VALUE` flags
  (`--decode-option`, `--vad-option`, `--quantization-option`) a comma ends a
  pair only where another `KEY=` follows, so a value keeps its own commas:
  `OASR_DECODE_OPTION=beam_size=8,blank_penalty=0.5`. The sets of
  `--replica-set` hold commas and spaces, so `OASR_REPLICA_SET` puts a `;`
  between them.
- **With `--gpus` or `--replica-set`**, the replicas inherit the launcher's
  environment, apart from the variables that make a launcher (`OASR_GPUS`,
  `OASR_PROCESSES_PER_GPU`, `OASR_REPLICA_SET`) and its two binds.
- These are the server's flags only. The variables that switch a kernel or an
  engine path (`OASR_ATTN_BACKEND` and the others in
  [Environment variables](environment.md)) are read by the engine itself and
  have no flag.

## Access

Outside a container the server listens on `127.0.0.1` until told otherwise.
To serve other machines, bind an address and set a key:

```bash
OASR_API_KEY="$(openssl rand -hex 32)" \
    oasr-server --ckpt-dir whisper-large-v3-turbo \
    --http-bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051
```

With a key, every route but the health probes asks for
`Authorization: Bearer <key>` (HTTP and WebSocket) or `authorization` metadata
(gRPC). Prefer the environment variable to `--api-key`: a flag is visible to
every user of the machine. There is **one** key: per-user keys, quotas and
audit belong to the proxy. A key sent over plain HTTP crosses the network in
the clear, which is what the next section is for.
[serving.md § Access](serving.md#access) has the details.

## TLS and a reverse proxy

The server speaks plain HTTP/1.1 and HTTP/2 (gRPC). Put a proxy in front for
TLS. Four things a proxy gets wrong by default:

1. **Upload size.** The server takes bodies up to `--max-audio-mib` (256 MiB).
   A proxy's default limit is far smaller (nginx: 1 MiB), and the client gets
   the proxy's `413` for an upload the server would have taken.
2. **Buffering.** `stream=true` answers with server-sent events. A proxy that
   buffers responses delivers them all at the end.
3. **WebSocket upgrade.** `/v1/realtime` is a WebSocket and needs the upgrade
   headers passed through, and an idle timeout longer than a pause in speech.
4. **Timeouts.** A request may take as long as `--request-timeout-secs` (300),
   and a stream lives as long as its audio. A 60-second proxy timeout cuts
   both.

### Caddy

Certificates are obtained and renewed automatically.

```
asr.example.com {
    request_body {
        max_size 256MiB
    }
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1
    }
}

grpc.asr.example.com {
    reverse_proxy h2c://127.0.0.1:50051
}
```

### nginx

```nginx
map $http_upgrade $connection_upgrade {
    default upgrade;
    ''      close;
}

server {
    listen 443 ssl;
    http2 on;
    server_name asr.example.com;
    ssl_certificate     /etc/letsencrypt/live/asr.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/asr.example.com/privkey.pem;

    client_max_body_size 256m;          # --max-audio-mib

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Upgrade $http_upgrade;             # /v1/realtime
        proxy_set_header Connection $connection_upgrade;
        proxy_request_buffering off;    # pass an upload on as it arrives
        proxy_buffering off;            # stream=true (server-sent events)
        proxy_read_timeout 330s;        # above --request-timeout-secs and --stream-idle-timeout-secs
        proxy_send_timeout 330s;
    }
}

server {
    listen 443 ssl;
    http2 on;
    server_name grpc.asr.example.com;
    ssl_certificate     /etc/letsencrypt/live/grpc.asr.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/grpc.asr.example.com/privkey.pem;

    location / {
        grpc_pass grpc://127.0.0.1:50051;
        grpc_read_timeout 330s;
        grpc_send_timeout 330s;
        client_max_body_size 256m;
    }
}
```

The proxy forwards the client's `Authorization` header unchanged, so the
server's key still applies. To authenticate at the proxy instead, leave the
server on the loopback with no key and let the proxy be the only thing that
can reach it.

A browser calling the API from another origin also needs
`--cors-allow-origin https://app.example.com`
([serving.md](serving.md#get-v1realtime-websocket)).

## Several GPUs

```bash
OASR_API_KEY=... oasr-server --gpus all --ckpt-dir whisper-large-v3-turbo \
    --http-bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051
```

`--gpus 0,1` or `--gpus all` turns the process into a launcher: it starts one
replica per GPU, routes each request to one of them, restarts a replica that
exits (after a backoff), and serves one merged `/metrics`. Every limit applies per replica, so
two replicas admit twice as much. In a container this is `--gpus all` twice:
once for Docker, once for the server.

A server process serves one mode. To take uploads and live sessions at one
address, give the launcher a replica set per mode:

```bash
OASR_API_KEY=... oasr-server --ckpt-dir /path/to/ckpt \
    --replica-set 'gpus=0 service-mode=offline' \
    --replica-set 'gpus=1 service-mode=streaming' \
    --http-bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051
```

Uploads then go to the offline replica and realtime sessions and gRPC streams
to the streaming one
([serving.md § Both modes behind one port](serving.md#both-modes-behind-one-port)).

Across hosts, run one server (or one launcher) per host behind your load
balancer, with `/readyz` as its health check.
[serving.md § Multi-GPU topology](serving.md#multi-gpu-topology) covers
routing, `--processes-per-gpu` and what a replica inherits.

## Health, restarts and shutdown

| Probe | Answers | Use it for |
|---|---|---|
| `GET /healthz` | 200 from the moment the port is bound, while the model loads included; 503 with the reason once the engine can never serve again | liveness |
| `GET /readyz` | 200 once the model is loaded and an engine can serve; 503 while loading, draining, wedged or stalled | readiness, load balancer health check |
| gRPC health service | `SERVING` / `NOT_SERVING`, the same state as `/readyz` | gRPC load balancers |

None of the three asks for the key.

- **Start-up takes minutes on a cold cache.** Give the orchestrator a start-up
  allowance (Kubernetes: a `startupProbe` on `/readyz` with
  `failureThreshold × periodSeconds` of 15 minutes or more) rather than a
  liveness probe that kills the container while it compiles.
- **A dead GPU ends the process** with status 1, after answering the requests
  in flight with an error. Restart on failure: `--restart=on-failure`, systemd
  `Restart=on-failure`, or a Deployment.
- **SIGTERM drains.** The server stops accepting, lets in-flight work finish
  for `--shutdown-grace-secs` (10), then stops its engines, which takes up to
  15 seconds more. Give it at least 30 seconds before SIGKILL
  (`docker stop -t 30`, `terminationGracePeriodSeconds: 30`).

## Kubernetes

The repository has a Helm chart, `charts/oasr`. It needs a cluster whose GPU
nodes run the NVIDIA device plugin (the pod asks for `nvidia.com/gpu: 1`).

```bash
kubectl create namespace asr
kubectl -n asr create secret generic oasr-key --from-literal=api-key="$(openssl rand -hex 32)"
helm install asr charts/oasr -n asr \
    --set model=whisper-large-v3-turbo \
    --set apiKey.existingSecret=oasr-key
kubectl -n asr rollout status statefulset/asr-oasr --timeout=20m
```

What the chart does, and why:

- **A StatefulSet with one cache volume per replica** (`cache.size`, 20 GiB).
  The compiled kernels and the downloaded checkpoint are kept across restarts,
  so only a replica's first start compiles and downloads.
- **Three probes.** A start-up probe on `/readyz` that waits 15 minutes
  (`startup.failureThreshold`) for the first compile; readiness on `/readyz`;
  liveness on `/healthz`, which fails only once the engine can never serve
  again. A liveness probe on `/readyz` would kill a pod for being busy.
- **A stop that loses nothing.** `preStopSeconds` (5) keeps the pod serving
  while the Service stops sending to it, then SIGTERM drains the requests in
  flight; `terminationGracePeriodSeconds` (60) covers both.
- **Configuration through the environment.** `config` takes a server flag by
  its name: `--set config.max-batch-size=48` becomes `OASR_MAX_BATCH_SIZE`. It
  refuses the flags the chart sets itself (the model, the two binds, the key)
  and the two that start a replica per GPU (`gpus`, `processes-per-gpu`).
- **Optional scraping and autoscaling.** `metrics.serviceMonitor.enabled` adds
  a Prometheus Operator `ServiceMonitor`. `autoscaling.enabled` adds a KEDA
  `ScaledObject` on the server's own numbers: `metric: queue` scales on
  requests waiting in the engine, for an offline server, and `metric:
  sessions` on open streaming sessions. Scaling out costs a cold start, so
  keep `minReplicas` at what the quiet hours need.

`helm show values charts/oasr` lists every value. One replica is one GPU and
one model, and two models are two releases. Both modes of one model can share
a pod and its GPU, through the launcher
([serving.md § Both modes behind one port](serving.md#both-modes-behind-one-port)):

```yaml
config:
  replica-set: "service-mode=offline; service-mode=streaming max-num-blocks=2048"
```

The chart is checked without a cluster: it lints, renders with the value sets
in `charts/oasr/ci/` and is validated against the Kubernetes schemas
(`ci/check_chart.sh`, in the lint workflow). It has not been installed by CI on
a cluster with a GPU.

## Limits worth setting

The defaults are generous. The ones to look at before exposing a server:

| Flag | Default | Lower it when |
|---|---|---|
| `--max-audio-mib` | 256 | uploads are short clips; also set the proxy's body limit to match |
| `--max-audio-seconds` | 14400 (4 h) | nobody should transcribe hours in one request |
| `--max-buffered-audio-mib` | 4096 | the host has little RAM; an upload that does not fit gets `503` with `Retry-After` |
| `--request-timeout-secs` | 300 | clients give up sooner than that anyway |
| `--max-concurrent-requests` | 256 | requests should be refused rather than queue |

[serving.md § Limits, timeouts and shutdown](serving.md#limits-timeouts-and-shutdown)
lists all of them.

## Watching it

- **`GET /metrics`** is Prometheus text: request rates and latencies per
  route, queue depth, batch sizes, time per engine stage, failures by stage. It
  asks for the key when one is set.
  [serving.md § What to alert on](serving.md#what-to-alert-on) names the
  signals.
- **Logs** go to stdout, and the error a server exits with to stderr;
  `--log-format json` writes one object per line. A request's line carries the
  length of its transcript, **not its text**: reading the logs is not reading
  what was said. `--log-transcripts` changes that, for debugging.
- **`oasr_requests_failed_total{stage}`** rising while the server stays ready
  is failure isolation working: individual requests failed and the rest did
  not. `/readyz` going 503 is the engine itself.

## Upgrading a deployment

`pip install -U oasr-server` or a new image tag, then a restart. The first
start on a new version compiles its kernels again. [Upgrading](upgrading.md)
lists what each release changes.
