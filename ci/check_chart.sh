#!/usr/bin/env bash
# Lint the Helm chart, render it with every value set in charts/oasr/ci/, and
# check what comes out against the Kubernetes schemas.
#
#     ci/check_chart.sh                      # helm and kubeconform on PATH
#     HELM=/tmp/helm KUBECONFORM=/tmp/kubeconform ci/check_chart.sh
#
# No cluster and no GPU: this holds the chart to "it renders, and Kubernetes
# would accept it".  Whether a pod it creates serves is the image's test
# (ci/docker/smoke_test.sh), on a machine with a GPU.
set -euo pipefail

cd "$(dirname "$0")/.."
HELM=${HELM:-helm}
KUBECONFORM=${KUBECONFORM:-kubeconform}
chart=charts/oasr
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

for values in "$chart"/ci/*-values.yaml; do
    name=$(basename "$values" -values.yaml)
    echo "== $name"
    "$HELM" lint "$chart" --strict -f "$values"
    "$HELM" template release "$chart" --namespace asr -f "$values" > "$out/$name.yaml"
    # The CRDs (ServiceMonitor, ScaledObject) have no schema here: skipped,
    # and counted as skipped in the summary.
    "$KUBECONFORM" -strict -ignore-missing-schemas -summary "$out/$name.yaml"
done

# What the chart must refuse, and say why.
refused() {
    local why=$1
    shift
    if "$HELM" template release "$chart" "$@" > /dev/null 2> "$out/refusal.txt"; then
        echo "error: the chart rendered with $*" >&2
        exit 1
    fi
    grep -qF -- "$why" "$out/refusal.txt" || {
        echo "error: with $*, the chart did not say: $why" >&2
        cat "$out/refusal.txt" >&2
        exit 1
    }
}
refused 'set `model`'
refused 'is set by the chart' --set model=whisper-tiny --set config.http-bind=0.0.0.0:80
refused 'autoscaling.metric is' --set model=whisper-tiny --set autoscaling.enabled=true --set autoscaling.metric=cpu
echo "the chart lints, renders with every value set and refuses what it should"
