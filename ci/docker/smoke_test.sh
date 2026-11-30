#!/bin/bash
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
#
# GPU smoke test of the OASR image, on a host with a GPU, Docker and the NVIDIA
# Container Toolkit:
#
#   ci/docker/smoke_test.sh ghcr.io/chiendb97/oasr:sha-1234567 speech.wav [speech.mp3]
#
# 1. A cold start on an empty cache volume: wait for /readyz, time it.
# 2. Transcribe each file through /v1/audio/transcriptions; the text must not be empty.
# 3. /metrics answers with OASR's metrics; Docker reports the container healthy.
# 4. SIGTERM: the server drains and exits 0.
# 5. A warm start on the same volume -- compiled kernels and the downloaded
#    checkpoint reused -- timed the same way, and one more transcription.
#
# CKPT (default openai/whisper-tiny) and PORT (default 18080) are overridable.
# The cache volume is removed at the end unless KEEP_CACHE=1.
set -euo pipefail

IMAGE=${1:?usage: smoke_test.sh IMAGE AUDIO [AUDIO...]}
shift
[ $# -ge 1 ] || { echo "give at least one audio file" >&2; exit 2; }
CKPT=${CKPT:-openai/whisper-tiny}
PORT=${PORT:-18080}
NAME=oasr-smoke-$$
VOLUME=oasr-smoke-cache-$$
URL=http://127.0.0.1:$PORT

log() { echo "== $(date -u +%H:%M:%S) $*"; }
cleanup() {
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    [ "${KEEP_CACHE:-0}" = 1 ] || docker volume rm -f "$VOLUME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

start() {
    docker run -d --name "$NAME" --gpus all -p "$PORT:8080" -v "$VOLUME:/cache" \
        "$IMAGE" --ckpt-dir "$CKPT" --service-mode offline >/dev/null
    local t0=$SECONDS
    until curl -fsS "$URL/readyz" >/dev/null 2>&1; do
        if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != true ]; then
            docker logs --tail 50 "$NAME" >&2
            echo "the server exited before it was ready" >&2
            exit 1
        fi
        if (( SECONDS - t0 > 1800 )); then echo "not ready after 30 min" >&2; exit 1; fi
        sleep 2
    done
    log "$1 start: ready after $(( SECONDS - t0 )) s"
}

transcribe() {
    local f=$1 t0=$SECONDS text
    text=$(curl -fsS "$URL/v1/audio/transcriptions" -F "file=@$f" -F model=whisper-1 \
        -F response_format=text)
    [ -n "${text//[[:space:]]/}" ] || { echo "empty transcript for $f" >&2; exit 1; }
    log "$(basename "$f") ($(( SECONDS - t0 )) s): ${text:0:100}"
}

stop() {
    docker kill --signal TERM "$NAME" >/dev/null
    local code
    code=$(docker wait "$NAME")
    [ "$code" = 0 ] || { docker logs --tail 50 "$NAME" >&2; echo "exit code $code after SIGTERM" >&2; exit 1; }
    docker rm "$NAME" >/dev/null
    log "SIGTERM: exited 0"
}

docker volume create "$VOLUME" >/dev/null
log "image $IMAGE, checkpoint $CKPT"
start cold
for f in "$@"; do transcribe "$f"; done

metrics=$(curl -fsS "$URL/metrics")
grep -q '^oasr_' <<<"$metrics" || { echo "/metrics has no oasr_ series" >&2; exit 1; }
log "/metrics: $(grep -c '^oasr_' <<<"$metrics") oasr_ samples"

# The health check runs every 30 s once the start period allows; the first one
# after /readyz turned 200 must pass.
for _ in $(seq 1 40); do
    health=$(docker inspect -f '{{.State.Health.Status}}' "$NAME")
    [ "$health" = healthy ] && break
    sleep 2
done
[ "$health" = healthy ] || { echo "docker health: $health" >&2; exit 1; }
log "docker health: healthy"

stop
start warm
transcribe "$1"
stop
log "passed"
