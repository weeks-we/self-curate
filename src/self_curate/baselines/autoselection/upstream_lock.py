"""Offline lock check for the vendored AutoSelection source.

Any missing file, wrong commit directory or hash mismatch is a hard refusal.
The vendored tree stays under the ignored ``runs/vendor`` directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..errors import BaselineError, Codes

LOCK = Path(__file__).resolve().parents[4] / "configs" / "baselines" / "autoselection_upstream.lock.json"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tree_sha256(root):
    digest = hashlib.sha256()
    files = 0
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == "src.zip":
            continue
        digest.update(str(path.relative_to(root)).replace("\\", "/").encode("utf-8"))
        digest.update(path.read_bytes())
        files += 1
    return digest.hexdigest(), files


def verify(root=None):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if root is None:
        candidates = sorted(Path(__file__).resolve().parents[4].glob("runs/vendor/autoselection-*/AutoSelection-*"))
        if not candidates:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "AutoSelection source is not vendored", expected=lock["commit"])
        root = candidates[-1]
    root = Path(root)
    expected_name = lock["archive"]["root"]
    if root.name != expected_name:
        raise BaselineError(
            Codes.INTEGRITY,
            "Vendored AutoSelection commit directory does not match the lock",
            expected=expected_name,
            actual=root.name,
        )
    for relative, expected in lock["files"].items():
        file = root / relative
        if not file.exists():
            raise BaselineError(Codes.BLOCKED_RESOURCE, "Vendored AutoSelection file is missing", file=relative)
        actual = _sha256(file)
        if actual != expected:
            raise BaselineError(
                Codes.INTEGRITY,
                "Vendored AutoSelection file hash mismatch",
                file=relative,
                expected=expected,
                actual=actual,
            )
    tree_hash, count = _tree_sha256(root)
    if tree_hash != lock["tree"]["sha256"] or count != int(lock["tree"]["files"]):
        raise BaselineError(
            Codes.INTEGRITY,
            "Vendored AutoSelection tree differs from the lock",
            expected=lock["tree"]["sha256"],
            actual=tree_hash,
            files=count,
        )
    license_file = root / "LICENSE"
    return {
        "status": "verified",
        "commit": lock["commit"],
        "root": str(root.resolve()),
        "license_file": str(license_file) if license_file.exists() else None,
        "license_status": lock["license"]["status"],
    }
