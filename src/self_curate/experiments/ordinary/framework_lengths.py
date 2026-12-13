"""Count whole-record token lengths with one frozen real tokenizer.

No model/GPU is needed.  The command writes id -> length for the prepare step;
it never truncates and never falls back to another model's tokenizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer


def count(tokenizer, row):
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("length row needs complete messages")
    from self_curate.training.ordinary import encode_example
    return len(encode_example(row, tokenizer, 2**63 - 1, last_assistant_only=True)["input_ids"])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = [json.loads(line) for line in
            Path(args.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    lengths, over, missing = {}, [], []
    for row in rows:
        data_id = row.get("record_id") or row.get("id")
        if not data_id:
            missing.append("<no-id>")
            continue
        try:
            value = count(tokenizer, row)
        except Exception:
            missing.append(data_id)
            continue
        lengths[data_id] = value
        if value > args.max_length:
            over.append({"id": data_id, "length": value})
    from .common import digest, sha
    payload = {
        "schema": "framework-token-lengths-v1",
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "tokenizer_hash": hashlib.sha256(
            Path(args.tokenizer, "tokenizer.json").read_bytes()).hexdigest()
        if Path(args.tokenizer, "tokenizer.json").is_file() else None,
        "max_length": args.max_length,
        "rows": len(rows), "counted": len(lengths),
        "over_length": over, "missing": missing, "lengths": lengths,
        "pool_sha256": sha(args.rows),
    }
    identity = payload["identity"] = digest(payload)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"counted": len(lengths), "over": len(over),
                      "missing": len(missing), "identity": identity}))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
