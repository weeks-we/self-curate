"""Apply source-bound EXP001 native Math labels; never reuse old token lengths."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def rows(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def apply(mapping, manifest, records, output):
    meta = json.loads(Path(manifest).read_text(encoding="utf-8"))
    raw = Path(mapping).read_bytes()
    if (meta.get("schema") != "exp002-math-native-map-v1" or
            hashlib.sha256(raw).hexdigest() != meta["mapping_sha256"] or
            len(raw) != meta["bytes"]):
        raise ValueError("Math label manifest/hash mismatch")
    labels = {}
    for row in rows(mapping):
        if row["id"] in labels or row["domain"] != "math" or row["source"] != meta["source"]:
            raise ValueError("Math label identity/duplicate mismatch")
        labels[row["id"]] = row
    if len(labels) != meta["rows"]:
        raise ValueError("Math label count mismatch")
    target = Path(output)
    if target.exists():
        raise ValueError("Output exists; never overwrite a frozen pool")
    seen, result = set(), []
    for row in rows(records):
        key = row["id"]
        if key in seen or key not in labels:
            raise ValueError("Duplicate or unmapped Math pool ID: " + key)
        seen.add(key)
        label = labels[key]
        if row.get("content_hash") != label["content_hash"] or row.get("source") != label["source"]:
            raise ValueError("Math pool content/source mismatch: " + key)
        if row.get("domain") != "math":
            raise ValueError("Math domain mismatch")
        result.append({**row, **{k: label[k] for k in
                               ("skills", "raw_labels", "label_status", "label_version")}})
    if not result:
        raise ValueError("Empty Math pool")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        for row in result:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(result), "unused_mapping_rows": len(labels) - len(result),
            "mapping_sha256": meta["mapping_sha256"], "token_lengths_imported": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("mapping", "manifest", "records", "output"):
        parser.add_argument("--" + field, required=True)
    print(json.dumps(apply(**vars(parser.parse_args())), ensure_ascii=False))
