"""Fetch and verify the locked AutoSelection source for offline deployment.

Usage:
    python scripts/baselines/fetch_autoselection_upstream.py --out runs/vendor

Refuses when the archive hash, commit directory or key file hashes disagree with
configs/baselines/autoselection_upstream.lock.json.  The vendored tree is ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

LOCK = ROOT / "configs" / "baselines" / "autoselection_upstream.lock.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/vendor")
    parser.add_argument("--archive", help="existing local zip; download when omitted")
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    out = Path(args.out)
    target = out / f"autoselection-{lock['commit'][:7]}"
    archive = Path(args.archive) if args.archive else target / "src.zip"
    target.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(lock["archive"]["url"], archive)
    actual = sha256(archive)
    if actual != lock["archive"]["sha256"]:
        raise SystemExit(f"archive hash mismatch: {actual} != {lock['archive']['sha256']}")
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if not any(name.startswith(lock["archive"]["root"] + "/") for name in names):
            raise SystemExit("archive does not contain the locked commit directory")
        bundle.extractall(target)
    root = target / lock["archive"]["root"]
    for relative, expected in lock["files"].items():
        file = root / relative
        if not file.exists() or sha256(file) != expected:
            raise SystemExit(f"locked file mismatch: {relative}")
    print(json.dumps({"status": "verified", "commit": lock["commit"], "root": str(root)}, indent=2))


if __name__ == "__main__":
    main()
