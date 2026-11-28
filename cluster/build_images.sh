#!/bin/sh
# Build the two baseline images and save them for the offline cluster.
# Run on the networked workstation.  Nothing here runs on the cluster.
#
#   TAG=20261123 OUT=/data/bundle sh cluster/build_images.sh
#
# Outputs:
#   $OUT/images/cpu.tar, $OUT/images/gpu.tar
#   $OUT/images.lock.json   (tag, image id, tar sha256, base digest)
set -eu

: "${TAG:?set TAG, e.g. TAG=20261123}"
: "${OUT:?set OUT to the bundle directory}"
REPO=${REPO:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}
HERE="$REPO"
PLATFORM=${PLATFORM:-linux/amd64}

mkdir -p "$OUT/images"

CPU_BASE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["base_images"]["prepare_grader"])' "$REPO/configs/ordinary/environment-lock.json")
GPU_BASE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1],encoding="utf-8"))["base_images"]["gpu"])' "$REPO/configs/ordinary/environment-lock.json")

echo "[1/2] CPU image (baselines selection)"
CPU_TAG="self-curate-baselines-cpu:${TAG}"
docker build --platform "$PLATFORM" \
  --build-arg "CPU_BASE=${CPU_BASE}" \
  -f "$HERE/docker/Dockerfile.baselines" \
  -t "$CPU_TAG" "$HERE"
docker save "$CPU_TAG" -o "$OUT/images/cpu.tar"

echo "[2/2] GPU image (common SFT / IFD proxy / UDS)"
GPU_TAG="self-curate-gpu:${TAG}"
docker build --platform "$PLATFORM" \
  --build-arg "GPU_BASE=${GPU_BASE}" \
  --target gpu \
  -f "$HERE/docker/Dockerfile" \
  -t "$GPU_TAG" "$HERE"
docker save "$GPU_TAG" -o "$OUT/images/gpu.tar"

python3 - "$OUT" "$CPU_TAG" "$CPU_BASE" "$GPU_TAG" "$GPU_BASE" <<'PY'
import hashlib, json, os, subprocess, sys
out, cpu_tag, cpu_base, gpu_tag, gpu_base = sys.argv[1:6]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

images = []
for role, tag, base, tar in (
    ("cpu", cpu_tag, cpu_base, os.path.join(out, "images", "cpu.tar")),
    ("gpu", gpu_tag, gpu_base, os.path.join(out, "images", "gpu.tar")),
):
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True
    ).strip()
    images.append(
        {
            "role": role,
            "tag": tag,
            "base_digest": base,
            "image_id": image_id,
            "tar": os.path.abspath(tar),
            "tar_sha256": sha256(tar),
            "bytes": os.path.getsize(tar),
        }
    )
lock = {"schema": "baseline-images-v1", "platform": "linux/amd64", "images": images}
with open(os.path.join(out, "images.lock.json"), "w", encoding="utf-8", newline="\n") as fh:
    json.dump(lock, fh, indent=2, sort_keys=True)
    fh.write("\n")
print(json.dumps({"images": [i["tag"] for i in images], "lock": os.path.join(out, "images.lock.json")}, indent=2))
PY

echo "done. Next: cluster/make_bundle.sh (or deploy --init) on this workstation."
