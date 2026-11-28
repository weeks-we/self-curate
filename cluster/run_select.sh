#!/bin/sh
# Offline static selection in the CPU image.  No network namespace.
#
#   BUNDLE=/data/bundle POOL=/data/pool OUT=/data/runs METHOD=random_static \
#     CPU_TAG=self-curate-baselines-cpu:20261123 sh cluster/run_select.sh
set -eu
: "${BUNDLE:?}" "${POOL:?}" "${OUT:?}" "${METHOD:?}" "${CPU_TAG:?}"
CONFIG=${CONFIG:-/app/configs/baselines/exp-baselines.json}
mkdir -p "$OUT"

docker run --rm --network none \
  -e SELF_CURATE_OFFLINE=1 \
  -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "$BUNDLE":/bundle:ro \
  -v "$POOL":/data/pool:ro \
  -v "$OUT":/out \
  "$CPU_TAG" select \
    --config "$CONFIG" \
    --pool /data/pool \
    --method "$METHOD" \
    --out "/out/$METHOD"

echo "receipt: $OUT/$METHOD/selection_receipt.json"
