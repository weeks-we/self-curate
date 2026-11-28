"""Asset preparation on the networked workstation (never on the cluster).

Baselines need the target checkpoints the main project already prepares plus one
extra proxy model for Superfiltering: GPT-2.  This module resolves an exact
revision, snapshots the repository into a local directory, and records a tree
hash so the offline cluster can prove the files did not change.

It refuses to run in offline mode, and it refuses a branch name as ``revision``.
Nothing is downloaded implicitly by any selector.
"""

from __future__ import annotations

import re
from pathlib import Path

from .common import digest, read_json, write_json
from .deployment import tree_hash
from .errors import BaselineError, Codes
from .offline import require_network_allowed

SHA = re.compile(r"^[0-9a-f]{40}$")
SCHEMA = "baseline-assets-v1"

DEFAULT_ASSETS = (
    {
        "role": "ifd_proxy_gpt2",
        "repo_id": "openai-community/gpt2",
        "repo_type": "model",
        "revision": None,
        "note": "Superfiltering weak model; upstream default. A different proxy must be named explicitly.",
    },
)


def _hub():
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Asset preparation needs huggingface_hub on the networked workstation",
            error=str(exc),
        ) from exc
    return HfApi(), snapshot_download


def resolve_revision(repo_id, *, repo_type="model"):
    api, _ = _hub()
    try:
        if repo_type == "dataset":
            info = api.dataset_info(repo_id)
        else:
            info = api.model_info(repo_id)
    except Exception as exc:  # noqa: BLE001
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Cannot resolve the repository revision; prepare assets on a networked host",
            repo_id=repo_id,
            error=f"{type(exc).__name__}: {exc}",
        ) from exc
    sha = getattr(info, "sha", None)
    if not isinstance(sha, str) or not SHA.match(sha):
        raise BaselineError(Codes.INTEGRITY, "Hub did not return a commit sha", repo_id=repo_id, sha=sha)
    return sha


def prepare(entries, root, *, manifest_path=None):
    require_network_allowed("prepare_assets")
    _, snapshot_download = _hub()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": SCHEMA, "root": str(root), "assets": []}
    for entry in entries:
        repo_id = entry["repo_id"]
        repo_type = entry.get("repo_type", "model")
        pinned = entry.get("revision")
        revision = pinned if pinned else resolve_revision(repo_id, repo_type=repo_type)
        if not SHA.match(revision):
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "Assets must be pinned to a commit sha, never a branch or tag",
                repo_id=repo_id,
                revision=revision,
            )
        target = root / entry["role"]
        if target.exists() and any(target.iterdir()):
            raise BaselineError(Codes.INTEGRITY, "Asset directory already exists", path=str(target))
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=revision,
                local_dir=str(target),
            )
        except Exception as exc:  # noqa: BLE001
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Snapshot download failed; retry on the workstation",
                repo_id=repo_id,
                revision=revision,
                error=f"{type(exc).__name__}: {exc}",
            ) from exc
        hashed = tree_hash(target)
        manifest["assets"].append(
            {
                "role": entry["role"],
                "repo_id": repo_id,
                "repo_type": repo_type,
                "revision": revision,
                "note": entry.get("note"),
                "path": str(target),
                "files": hashed["files"],
                "entries_hash": hashed["entries_hash"],
            }
        )
    manifest["asset_id"] = digest({k: v for k, v in manifest.items() if k != "asset_id"})
    if manifest_path:
        write_json(manifest_path, manifest)
    return manifest


def verify(manifest_path, *, check_tree=True):
    manifest = read_json(manifest_path)
    if manifest.get("schema") != SCHEMA:
        raise BaselineError(Codes.INTEGRITY, "Unsupported asset manifest", schema=manifest.get("schema"))
    if digest({k: v for k, v in manifest.items() if k != "asset_id"}) != manifest.get("asset_id"):
        raise BaselineError(Codes.INTEGRITY, "Asset manifest was modified")
    problems = []
    for entry in manifest.get("assets", []):
        if not SHA.match(entry.get("revision", "")):
            problems.append(f"unpinned_revision:{entry.get('role')}")
        path = Path(entry["path"])
        if not path.exists():
            problems.append(f"missing:{entry.get('role')}")
            continue
        if check_tree:
            hashed = tree_hash(path)
            if hashed["entries_hash"] != entry.get("entries_hash"):
                problems.append(f"tree_hash_mismatch:{entry.get('role')}")
    if problems:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Prepared assets do not match their manifest",
            problems=problems,
            manifest=str(manifest_path),
        )
    return {"status": "verified", "asset_id": manifest["asset_id"], "assets": [a["role"] for a in manifest["assets"]]}


def entries_from_pairs(pairs):
    """``role=repo_id[@revision][:dataset]`` -> entry dicts."""
    entries = []
    for item in pairs:
        body = item
        repo_type = "model"
        if body.endswith(":dataset"):
            repo_type = "dataset"
            body = body[: -len(":dataset")]
        role, _, repo = body.partition("=")
        if not role or not repo:
            raise BaselineError(Codes.INVALID_CONFIG, "Asset entry must be role=repo_id[@revision]", value=item)
        revision = None
        if "@" in repo:
            repo, revision = repo.rsplit("@", 1)
        entries.append({"role": role, "repo_id": repo, "repo_type": repo_type, "revision": revision})
    return entries
