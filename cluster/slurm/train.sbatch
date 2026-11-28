#!/bin/bash
#SBATCH --job-name=sc-baselines-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=sc-train-%j.out
# Template only.  One node / 8 GPUs, which is the validated project shape.
# Multi-node is not validated; do not add nodes without a new acceptance.
set -euo pipefail

: "${BUNDLE:?}" "${PLAN_DIR:?}" "${BINDINGS:?}" "${OUT:?}" "${GPU_TAG:?}"
: "${MODEL_DIR:?}" "${ASSET_DIR:?}"

docker run --rm --network none --gpus all --ipc=host \
  -e SELF_CURATE_OFFLINE=1 -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "$BUNDLE":/bundle:ro -v "$PLAN_DIR":/plans:ro \
  -v "$BINDINGS":/bindings/bindings.json:ro -v "$OUT":/out \
  -v "$MODEL_DIR":/models:ro -v "$ASSET_DIR":/assets \
  --entrypoint python "$GPU_TAG" \
  -m self_curate.experiments.ordinary run \
    --plan /plans/plan.json --bindings /bindings/bindings.json ${RESUME:+--resume}
