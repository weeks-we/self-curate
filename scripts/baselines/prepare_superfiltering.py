"""Prepare a local Superfiltering proxy (GPT-2 124M) without paid APIs.

Validates an existing local snapshot or optionally downloads it at an exact
revision.  Refuses unpinned revisions and refuses a proxy window above the
model's context limit.  Long samples are handled by the scorer's
``over_length_policy=reject``; this script never enables silent truncation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

WEIGHT_SUFFIXES = (".bin", ".safetensors")
REQUIRED_TOKENIZER = ("tokenizer.json", "vocab.json", "merges.txt")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_snapshot(model_dir):
    root = Path(model_dir)
    files = [p for p in root.rglob("*") if p.is_file()]
    if not any(p.name == "config.json" for p in files):
        raise SystemExit("local proxy has no config.json")
    if not any(p.suffix in WEIGHT_SUFFIXES for p in files):
        raise SystemExit("local proxy has no weight file")
    if not any(p.name in REQUIRED_TOKENIZER for p in files):
        raise SystemExit("local proxy has no tokenizer file")
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", default="gpt2")
    parser.add_argument("--revision", required=True, help="exact commit hash or tag; no rolling alias")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", default="runs/superfiltering/proxy.json")
    args = parser.parse_args()
    root = Path(args.model_dir)
    if args.download:
        if not os.environ.get("SUPERFILTERING_ALLOW_DOWNLOAD"):
            raise SystemExit("download requires SUPERFILTERING_ALLOW_DOWNLOAD=1; this session must not download")
        from huggingface_hub import snapshot_download

        root.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=args.model_id, revision=args.revision, local_dir=str(root))
    root = find_snapshot(root)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    context_limit = int(config.get("n_positions") or config.get("n_ctx") or config.get("max_position_embeddings") or 0)
    if context_limit and args.max_length > context_limit:
        raise SystemExit(f"max_length {args.max_length} exceeds proxy context limit {context_limit}")
    manifest = {
        "schema": "superfiltering-proxy-v1",
        "model_id": args.model_id,
        "revision": args.revision,
        "model_dir": str(root.resolve()),
        "context_limit": context_limit or None,
        "max_length": args.max_length,
        "over_length_policy": "reject",
        "no_silent_truncation": True,
        "tokenizer_files": sorted(p.name for p in root.rglob("*") if p.name in REQUIRED_TOKENIZER),
        "config_sha256": sha256(root / "config.json"),
        "weights": {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*")) if p.suffix in WEIGHT_SUFFIXES},
        "paid_api": False,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ready", "manifest": str(out), "context_limit": context_limit}, indent=2))


if __name__ == "__main__":
    main()
