"""Runnable producer entry points for EXP002 baseline assets.

Each driver uses the same schema/identity validators as the formal consumer;
synthetic fixtures are explicitly marked and rejected by formal configurations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from self_curate.baselines.common import digest, write_json, write_jsonl
from self_curate.baselines.data import PoolView
from self_curate.baselines.errors import BaselineError, Codes
from self_curate.baselines.length_identity import (
    build_length_asset, build_length_asset_from_tokenizer, load_length_asset,
    tokenizer_files_hashes, write_length_asset,
)


def produce_length_asset(pool_dir, tokenizer_dir, *, model_key, model_id, revision,
                         family, output, synthetic_fixture=False,
                         synthetic_counts=None, synthetic_template_hash=None,
                         synthetic_tokenizer_hash=None):
    """Real tokenizer/template supervised-answer-token Length asset producer.

    The real path requires a local fast tokenizer and uses the project's exact
    ``last_assistant_only_v1`` supervision alignment.  A marked synthetic
    fixture path exists only for CPU control-flow tests.
    """
    pool = PoolView.load(pool_dir)
    meta = {"hf": model_id, "revision": revision, "family": family}
    if synthetic_fixture:
        if not synthetic_counts or set(synthetic_counts) != set(pool.ids):
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Synthetic Length fixture needs explicit counts for every pool ID")
        if not synthetic_tokenizer_hash or not synthetic_template_hash:
            raise BaselineError(Codes.INVALID_CONFIG,
                                "Synthetic Length fixture needs explicit tokenizer/template hashes")
        files = tokenizer_files_hashes(tokenizer_dir) if tokenizer_dir and Path(tokenizer_dir).is_dir() else {"fixture": digest({"synthetic": model_key})}
        asset = build_length_asset(
            pool, target_model_key=model_key, target_meta=meta,
            tokenizer_files=files, tokenizer_hash=synthetic_tokenizer_hash,
            template_hash=synthetic_template_hash,
            token_counts={k: int(v) for k, v in synthetic_counts.items()},
            synthetic=True, producer={"kind": "synthetic_length_producer_fixture"})
    else:
        if not tokenizer_dir or not Path(tokenizer_dir).is_dir():
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Length producer needs a local tokenizer directory",
                                tokenizer=str(tokenizer_dir))
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise BaselineError(Codes.BLOCKED_RESOURCE, "transformers required for Length tokenizer") from exc
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        if getattr(tokenizer, "is_fast", False) is not True:
            raise BaselineError(Codes.BLOCKED_RESOURCE,
                                "Length producer requires a real fast tokenizer with offsets")
        asset = build_length_asset_from_tokenizer(
            pool, tokenizer, target_model_key=model_key, target_meta=meta,
            tokenizer_path=tokenizer_dir, synthetic=False,
            notes="Full-record supervised answer token counts; no truncation/character fallback.")
    written = write_length_asset(output, asset)
    loaded = load_length_asset(
        output, pool, target_model_key=model_key, target_meta=meta,
        allow_synthetic=bool(synthetic_fixture))
    return {"schema": "length-asset-producer-summary-v1",
            "asset": str(Path(output).resolve()), "sha256": written["sha256"],
            "binding_hash": loaded["binding"]["binding_hash"],
            "model": model_key, "model_id": model_id, "revision": revision,
            "synthetic": bool(synthetic_fixture),
            "rows": len(loaded["rows_by_id"]),
            "producer": asset.get("producer")}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="exp002-producers")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("length-asset", help="produce per-model Length answer-token asset")
    p.add_argument("--pool", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--model-key", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--synthetic-fixture", action="store_true")
    p.add_argument("--synthetic-counts-json")
    p.add_argument("--synthetic-tokenizer-hash")
    p.add_argument("--synthetic-template-hash")
    args = parser.parse_args(argv)
    if args.command == "length-asset":
        counts = (json.loads(Path(args.synthetic_counts_json).read_text(encoding="utf-8"))
                  if args.synthetic_counts_json else None)
        result = produce_length_asset(
            args.pool, args.tokenizer, model_key=args.model_key, model_id=args.model_id,
            revision=args.revision, family=args.family, output=args.output,
            synthetic_fixture=bool(args.synthetic_fixture), synthetic_counts=counts,
            synthetic_tokenizer_hash=args.synthetic_tokenizer_hash,
            synthetic_template_hash=args.synthetic_template_hash)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
