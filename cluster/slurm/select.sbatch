#!/bin/bash
#SBATCH --job-name=sc-baselines-select
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=sc-select-%j.out
# Template only: adjust partition/account to the company cluster and run
# cluster/build_images.sh + make_bundle.sh on the workstation first.
set -euo pipefail

: "${BUNDLE:?}" "${POOL:?}" "${OUT:?}" "${METHOD:?}" "${CPU_TAG:?}"
module load apptainer 2>/dev/null || true

# Apptainer alternative (no docker daemon on compute nodes):
if [ "${USE_APPTAINER:-0}" = "1" ]; then
  apptainer exec --cleanenv --containall --net --network none \
    --bind "$BUNDLE":/bundle:ro --bind "$POOL":/data/pool:ro --bind "$OUT":/out \
    "docker-daemon://${CPU_TAG}" \
    python -m self_curate.baselines select \
      --config /app/configs/baselines/exp-baselines.json \
      --pool /data/pool --method "$METHOD" --out "/out/$METHOD"
  exit 0
fi

docker run --rm --network none \
  -e SELF_CURATE_OFFLINE=1 \
  -v "$BUNDLE":/bundle:ro -v "$POOL":/data/pool:ro -v "$OUT":/out \
  "$CPU_TAG" select \
    --config /app/configs/baselines/exp-baselines.json \
    --pool /data/pool --method "$METHOD" --out "/out/$METHOD"
