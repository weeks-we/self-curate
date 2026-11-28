#!/bin/sh
# Load images on the air-gapped cluster and record their digests.
#   OUT=/data/bundle sh cluster/load_images.sh
set -eu
: "${OUT:?set OUT to the bundle directory}"
for tar in "$OUT"/images/*.tar; do
  [ -f "$tar" ] || continue
  echo "loading $tar"
  docker load -i "$tar"
done
python3 - "$OUT" <<'PY'
import json, os, subprocess, sys
out = sys.argv[1]
lock_path = os.path.join(out, "images.lock.json")
lock = json.load(open(lock_path, encoding="utf-8"))
rows = []
for image in lock["images"]:
    digest = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image["tag"]], text=True
    ).strip()
    rows.append({"role": image["role"], "tag": image["tag"], "loaded_digest": digest})
path = os.path.join(out, "preloaded.json")
with open(path, "w", encoding="utf-8", newline="\n") as fh:
    json.dump({"schema": "baseline-preloaded-v1", "images": rows}, fh, indent=2, sort_keys=True)
    fh.write("\n")
print(path)
PY
