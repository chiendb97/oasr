# Deployment

How to run `oasr-server` for other machines: in a container, on several GPUs,
behind a proxy that terminates TLS, under something that restarts it. Every
flag is in [serving.md](serving.md); this page is the order to think in.

## The shape of a deployment

- **One server process per GPU.** One engine fills one GPU. `--gpus` starts a
  replica per device behind one pair of ports.
- **One model and one mode per server.** A server is either offline (the upload
  routes) or streaming (the realtime WebSocket and gRPC streams). Two models, or
  both modes of one model, are two servers.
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
  container.
- **A checkpoint of your own** is a read-only mount:
  `-v /srv/models:/models:ro … --ckpt-dir /models/my-model`.
- **The container listens on every interface** (`OASR_HTTP_BIND=0.0.0.0:8080`,
  `OASR_GRPC_BIND=0.0.0.0:50051`), because its loopback reaches nobody. What
  that exposes is decided by `-p`: publish on the host's loopback, as above,
  when a proxy on the same host is the only client.
- It runs as UID 1000, not root, and needs the host's NVIDIA driver (R580 or
  newer) and the NVIDIA Container Toolkit.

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
   A proxy's default limit is far smaller (nginx: 1 MiB), and the client sees
   the proxy's `413`, not the server's.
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
        max_size 256MB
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
        proxy_request_buffering off;    # start decoding while the upload arrives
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

A Kubernetes container, in outline:

```yaml
containers:
  - name: oasr
    image: ghcr.io/chiendb97/oasr:0.1.0
    args: ["--ckpt-dir", "whisper-large-v3-turbo"]
    env:
      - name: OASR_API_KEY
        valueFrom: {secretKeyRef: {name: oasr, key: api-key}}
    ports: [{containerPort: 8080}, {containerPort: 50051}]
    resources: {limits: {nvidia.com/gpu: 1}}
    volumeMounts: [{name: cache, mountPath: /cache}]
    startupProbe:   {httpGet: {path: /readyz, port: 8080}, periodSeconds: 10, failureThreshold: 90}
    readinessProbe: {httpGet: {path: /readyz, port: 8080}, periodSeconds: 5}
    livenessProbe:  {httpGet: {path: /healthz, port: 8080}, periodSeconds: 10}
terminationGracePeriodSeconds: 30
```

with `cache` a PersistentVolumeClaim, so a rescheduled pod does not compile
again.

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
- **Logs** go to stderr; `--log-format json` writes one object per line. A
  request's line carries the length of its transcript, **not its text**:
  reading the logs is not reading what was said. `--log-transcripts` changes
  that, for debugging.
- **`oasr_requests_failed_total{stage}`** rising while the server stays ready
  is failure isolation working: individual requests failed and the rest did
  not. `/readyz` going 503 is the engine itself.

## Upgrading a deployment

`pip install -U oasr-server` or a new image tag, then a restart. The first
start on a new version compiles its kernels again. [Upgrading](upgrading.md)
lists what each release changes.
