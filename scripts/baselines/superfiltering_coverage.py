"""Report Superfiltering scorable coverage using the GPT-2 proxy tokenizer.

Counts prompt+answer with the **proxy tokenizer**, not the target-model token
counts stored in the pool.  A row is scorable only if the rendered prompt+answer
fits the proxy window; over-window rows are rejected by the scorer, never
truncated.  Scorable >= K is necessary but not sufficient: IFD filtering can
still leave fewer than K rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", action="append", required=True, help="domain=pool_dir")
    parser.add_argument("--tokenizer", required=True, help="local GPT-2 tokenizer directory")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("transformers is required for the GPT-2 proxy tokenizer") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision, local_files_only=True)
    report = {
        "schema": "superfiltering-coverage-v1",
        "tokenizer": args.tokenizer,
        "revision": args.revision,
        "max_length": args.max_length,
        "k": args.k,
        "note": "scorable>=K is necessary, not sufficient; IFD filtering may reduce below K",
        "domains": {},
    }
    for entry in args.pool:
        domain, _, directory = entry.partition("=")
        path = Path(directory) / "pool.jsonl"
        if not path.exists():
            raise SystemExit(f"missing pool: {path}")
        total = scorable = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            messages = row.get("messages") or []
            if len(messages) != 2:
                continue
            prompt = messages[0].get("content") or ""
            answer = messages[1].get("content") or ""
            tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + len(
                tokenizer(answer, add_special_tokens=False)["input_ids"]
            )
            if tokens <= args.max_length:
                scorable += 1
        report["domains"][domain] = {
            "total": total,
            "scorable": scorable,
            "coverage": (scorable / total) if total else 0.0,
            "k_feasible_before_ifd": scorable >= args.k,
            "shortfall_before_ifd": max(0, args.k - scorable),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
