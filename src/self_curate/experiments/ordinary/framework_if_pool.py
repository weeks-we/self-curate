"""Rejoin the published IF skill index to the pinned, local train split."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from self_curate.experiments.ordinary.common import jsonl, read, sha, write
from self_curate.preparation.ordinary import adapt


def load_index(manifest_path):
    manifest = read(manifest_path)
    path = Path(str(manifest_path) + ".gz")
    if manifest["schema"] != "framework-if-labels-v1" or sha(path) != manifest["sha256"]:
        raise ValueError("Wrong IF label index schema or SHA")
    with gzip.open(path, "rt", encoding="utf8") as stream:
        index = json.load(stream)
    counts = Counter(skill for _, skills in index.values() for skill in skills)
    if len(index) != manifest["rows"] or dict(counts) != manifest["memberships"]:
        raise ValueError("IF label index coverage mismatch")
    return manifest, index


def restore(raw_rows, manifest, index, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    selected = {}
    skipped = Counter()
    for raw in raw_rows:
        try:
            row = adapt("if", raw, manifest["source"])
        except ValueError as exc:
            skipped[str(exc)] += 1
            continue
        key = row["id"]
        if key not in index:
            skipped["outside_publication"] += 1
            continue
        content, skills = index[key]
        if content != row["content_hash"]:
            skipped["other_answer_or_content"] += 1
            continue
        if (row["skills"] != skills or row["label_version"] != manifest["label_version"]
                or row["label_status"] != manifest["label_status"]):
            raise ValueError("Native skill mapping changed for " + key)
        if key in selected:
            raise ValueError("Duplicate published raw record " + key)
        row["record_id"] = key
        row["skills"] = skills
        selected[key] = row
    missing = index.keys() - selected.keys()
    if missing:
        raise ValueError(f"{len(missing)} IF identities unmatched, first={min(missing)}; exclusions={skipped}")
    jsonl(output, (selected[key] for key in index))
    receipt = {"source": manifest["source"], "label_sha256": manifest["sha256"],
               "rows": len(selected), "excluded": dict(skipped), "pool_sha256": sha(output)}
    write(str(output) + ".receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default="configs/ordinary/framework_if_labels.json")
    args = parser.parse_args()
    manifest, index = load_index(args.manifest)
    from datasets import load_dataset
    rows = load_dataset(str(Path(args.dataset).resolve(strict=True)), split=manifest["source"]["split"])
    print(json.dumps(restore(rows, manifest, index, args.output)))


if __name__ == "__main__":
    main()
