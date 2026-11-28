"""Deployment bundle: what has to exist before the cluster starts.

The bundle is a directory plus a manifest of content hashes.  It is created on a
networked workstation and verified on the offline cluster.  Verification is
read-only and never downloads anything.

```
bundle/
  deployment.json        # this manifest (hashes last)
  images/*.tar           # docker save output (optional if pre-loaded)
  wheelhouse/            # optional offline wheels
  assets/<name>/...      # model/tokenizer snapshots (not committed)
  repo/                  # optional copy of src+configs+scripts+docs
```

Rules:

* every declared file/tar/asset must exist and match its hash;
* an image may be pinned by tar hash *or* by a pre-loaded digest recorded from
  ``docker image inspect`` (which must be produced on the cluster);
* ``SELF_CURATE_OFFLINE=1`` and the HF offline variables must be set when the
  check is run with ``require_offline``;
* a missing hash is a failure, not a warning, unless the entry was explicitly
  created with ``hash: "skipped"``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .common import digest, read_json, sha256_file, write_json
from .errors import BaselineError, Codes
from . import offline as offline_module

SCHEMA = "baseline-deployment-v1"
REQUIRED_ENV = ("SELF_CURATE_OFFLINE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")


def tree_hash(path, *, max_files=None):
    """Content hash over (relative path, size, sha256) in sorted order."""
    root = Path(path)
    rows = []
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        rows.append(
            {
                "path": str(file.relative_to(root)).replace("\\", "/"),
                "size": file.stat().st_size,
                "sha256": sha256_file(file),
            }
        )
        if max_files is not None and len(rows) >= max_files:
            raise BaselineError(
                Codes.BUDGET_EXHAUSTED,
                "Asset tree is larger than the configured file limit; raise the limit deliberately",
                path=str(root),
                files=len(rows),
            )
    return {"root": str(root), "files": len(rows), "entries_hash": digest(rows)}


def _entry(path, *, role, kind, revision=None, hash_mode="sha256", max_files=None):
    path = Path(path).resolve()
    entry = {"role": role, "kind": kind, "path": str(path), "revision": revision}
    if not path.exists():
        raise BaselineError(Codes.INTEGRITY, "Declared deployment path does not exist", path=str(path), role=role)
    if kind == "dir":
        if hash_mode == "tree":
            entry["hash"] = tree_hash(path, max_files=max_files)
        else:
            entry["hash"] = "skipped"
    else:
        entry["hash"] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    return entry


def init(
    root,
    *,
    files=(),
    images=(),
    assets=(),
    metadata=None,
    hash_mode="tree",
    max_asset_files=None,
):
    """Write ``deployment.json`` for an already-prepared directory tree.

    ``files``: iterable of (role, path) for code/config/docs to pin.
    ``images``: iterable of dicts with role/tag/tar/base_digest.
    ``assets``: iterable of dicts with role/kind/path/revision.
    """
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "deployment.json"
    if manifest_path.exists():
        raise BaselineError(Codes.INTEGRITY, "Deployment bundle already has a manifest", path=str(manifest_path))
    manifest = {
        "schema": SCHEMA,
        "bundle_root": str(root),
        "platform": "linux/amd64",
        "metadata": metadata or {},
        "files": [],
        "images": [],
        "assets": [],
        "environment": {key: os.environ.get(key) for key in REQUIRED_ENV},
    }
    for item in files:
        role, path = item[0], item[1]
        kind = item[2] if len(item) > 2 else "file"
        manifest["files"].append(
            _entry(
                path,
                role=role,
                kind=kind,
                hash_mode=hash_mode if kind == "dir" else "sha256",
                max_files=max_asset_files,
            )
        )
    for image in images:
        entry = {
            "role": image["role"],
            "tag": image["tag"],
            "base_digest": image.get("base_digest"),
            "tar": None,
            "tar_sha256": None,
            "preloaded_digest": image.get("preloaded_digest"),
        }
        tar = image.get("tar")
        if tar:
            tar_path = Path(tar).resolve()
            if not tar_path.is_file():
                raise BaselineError(Codes.INTEGRITY, "Image tar is missing; save it with docker save first", path=str(tar_path))
            entry["tar"] = str(tar_path)
            entry["tar_sha256"] = sha256_file(tar_path)
        if not entry["tar"] and not entry["preloaded_digest"]:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "An image needs either a saved tar or a pre-loaded digest from the cluster",
                tag=image["tag"],
            )
        manifest["images"].append(entry)
    for asset in assets:
        manifest["assets"].append(
            _entry(
                asset["path"],
                role=asset["role"],
                kind=asset.get("kind", "dir"),
                revision=asset.get("revision"),
                hash_mode=asset.get("hash_mode", hash_mode),
                max_files=max_asset_files,
            )
        )
    manifest["bundle_id"] = digest({k: v for k, v in manifest.items() if k != "bundle_id"})
    write_json(manifest_path, manifest)
    return manifest


def _check_hash(entry, *, allow_unhashed):
    path = Path(entry["path"])
    if not path.exists():
        return f"missing:{entry['role']}:{path}"
    recorded = entry.get("hash")
    if recorded == "skipped":
        return None if allow_unhashed else f"unhashed:{entry['role']}:{path}"
    if entry["kind"] == "dir":
        actual = tree_hash(path)
        if actual["entries_hash"] != recorded.get("entries_hash"):
            return f"tree_hash_mismatch:{entry['role']}:{path}"
        return None
    if sha256_file(path) != recorded.get("sha256"):
        return f"sha256_mismatch:{entry['role']}:{path}"
    return None


def verify(root, *, require_offline=True, allow_unhashed=False, check_images=True):
    root = Path(root)
    manifest_path = root / "deployment.json"
    if not manifest_path.exists():
        raise BaselineError(Codes.INTEGRITY, "Deployment manifest is missing", path=str(manifest_path))
    manifest = read_json(manifest_path)
    if manifest.get("schema") != SCHEMA:
        raise BaselineError(Codes.INTEGRITY, "Unsupported deployment schema", schema=manifest.get("schema"))
    body = {k: v for k, v in manifest.items() if k != "bundle_id"}
    if digest(body) != manifest.get("bundle_id"):
        raise BaselineError(Codes.INTEGRITY, "Deployment manifest was modified")
    problems = []
    for entry in manifest.get("files", []):
        problem = _check_hash(entry, allow_unhashed=allow_unhashed)
        if problem:
            problems.append(problem)
    for entry in manifest.get("assets", []):
        problem = _check_hash(entry, allow_unhashed=allow_unhashed)
        if problem:
            problems.append(problem)
    if check_images:
        for image in manifest.get("images", []):
            if image.get("tar"):
                if not Path(image["tar"]).is_file():
                    problems.append(f"missing_image_tar:{image['role']}")
                elif sha256_file(image["tar"]) != image.get("tar_sha256"):
                    problems.append(f"image_tar_sha256_mismatch:{image['role']}")
            elif not image.get("preloaded_digest"):
                problems.append(f"image_unpinned:{image['role']}")
    if require_offline:
        env = offline_module.describe()
        if not env["offline"]:
            problems.append("offline_env_not_set")
        for key in REQUIRED_ENV[1:]:
            if str(os.environ.get(key, "")).strip().lower() not in ("1", "true"):
                problems.append(f"env_missing:{key}")
    if problems:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Deployment bundle does not satisfy the offline contract",
            problems=problems,
            bundle=str(root),
        )
    return {
        "status": "verified",
        "bundle_id": manifest["bundle_id"],
        "files": len(manifest.get("files", [])),
        "assets": len(manifest.get("assets", [])),
        "images": [image["tag"] for image in manifest.get("images", [])],
        "offline": offline_module.describe(),
    }


def summary(root):
    manifest = read_json(Path(root) / "deployment.json")
    return {
        "bundle_id": manifest.get("bundle_id"),
        "platform": manifest.get("platform"),
        "files": [(row["role"], row["path"]) for row in manifest.get("files", [])],
        "images": [(row["role"], row["tag"], bool(row.get("tar")), row.get("preloaded_digest")) for row in manifest.get("images", [])],
        "assets": [(row["role"], row["path"], row.get("revision")) for row in manifest.get("assets", [])],
    }


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
