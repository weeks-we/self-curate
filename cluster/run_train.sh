#!/bin/sh
# Run a frozen baseline plan through the project's existing train/evaluate backend.
# The backend owns torchrun, FSDP2, resume and grading; this script only mounts
# the bundle and calls it inside the GPU image.
#
#   BUNDLE=/data/bundle PLAN_DIR=/data/plans BINDINGS=/data/bindings.json \
#   OUT=/data/runs GPU_TAG=self-curate-gpu:20261123 \
#   MODEL_DIR=/models ASSET_DIR=/assets sh cluster/run_train.sh
set -eu
: "${BUNDLE:?}" "${PLAN_DIR:?}" "${BINDINGS:?}" "${OUT:?}" "${GPU_TAG:?}"
: "${MODEL_DIR:?}" "${ASSET_DIR:?}"
mkdir -p "$OUT"

docker run --rm --network none --gpus all --ipc=host \
  -e SELF_CURATE_OFFLINE=1 \
  -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "$BUNDLE":/bundle:ro \
  -v "$PLAN_DIR":/plans:ro \
  -v "$BINDINGS":/bindings/bindings.json:ro \
  -v "$OUT":/out \
  -v "$MODEL_DIR":/models:ro \
  -v "$ASSET_DIR":/assets \
  --entrypoint python "$GPU_TAG" \
  -m self_curate.experiments.ordinary run \
    --plan /plans/plan.json \
    --bindings /bindings/bindings.json \
    ${RESUME:+--resume}

echo "results: $OUT"
