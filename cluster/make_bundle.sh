#!/bin/sh
# Assemble a transferable bundle: images + manifests + code hashes.
# Run on the networked workstation AFTER build_images.sh and asset preparation.
#
#   TAG=20261123 OUT=/data/bundle ASSETS=/data/assets MAPS=/data/assets.json \
#     sh cluster/make_bundle.sh
#
# The bundle contains no weights by default; it references them by absolute path
# and records their tree hash.  If the cluster cannot see those paths, copy the
# asset directories into $OUT/assets and pass ASSETS accordingly.
set -eu

: "${TAG:?set TAG}"
: "${OUT:?set OUT}"
REPO=${REPO:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}
IMAGES_JSON=${IMAGES_JSON:-$OUT/images.lock.json}
ASSETS_JSON=${ASSETS_JSON:-${MAPS:-}}

cd "$REPO"
python3 -m self_curate.baselines deploy --init \
  --root "$OUT" \
  --repo "$REPO" \
  --images-json "$IMAGES_JSON" \
  ${ASSETS_JSON:+--assets-json "$ASSETS_JSON"} \
  --profile transferred_core

echo
echo "Bundle initialized. Verify it on this host with the offline environment:"
echo "  SELF_CURATE_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\"
echo "  python3 -m self_curate.baselines deploy --verify --root $OUT"
