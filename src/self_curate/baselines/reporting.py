"""Publication of one baseline run.

A run directory is only complete when ``complete.json`` exists.  Everything is
written first, hashed, and the completion marker is last, so a partial directory
is visibly partial rather than quietly usable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import digest, sha256_file, write_json, write_jsonl
from .errors import BaselineError, Codes

ARTIFACTS = (
    "run_manifest.json",
    "selection_receipt.json",
    "selected_ids.jsonl",
    "scores.jsonl",
    "deviations.json",
    "metrics.json",
)


def publish_selection(
    output_dir,
    *,
    ctx,
    receipt,
    scores=None,
    deviations=(),
    metrics=None,
    artifacts=None,
    extra=None,
    before_complete=None,
):
    output = Path(output_dir)
    if (output / "complete.json").exists():
        raise BaselineError(Codes.INTEGRITY, "Run directory is already complete; use a new output", path=str(output))
    output.mkdir(parents=True, exist_ok=True)

    ids = list(receipt.get("ids") or [])
    write_jsonl(
        output / "selected_ids.jsonl",
        [{"schema": "baseline-selected-id-v1", "sample_id": sample_id, "rank": position + 1} for position, sample_id in enumerate(ids)],
    )
    if scores is not None:
        write_jsonl(output / "scores.jsonl", scores.to_rows())
    write_json(
        output / "selection_receipt.json",
        receipt,
    )
    write_json(
        output / "deviations.json",
        {
            "method": receipt["method"],
            "profile": receipt["profile"],
            "deviations": [
                d if isinstance(d, dict) else {"method": receipt["method"], "id": d, "changes_algorithm": True}
                for d in deviations
            ],
        },
    )
    write_json(output / "metrics.json", metrics or {})
    manifest = {
        "schema": "baseline-run-v1",
        "method": receipt["method"],
        "profile": receipt["profile"],
        "context": ctx.to_dict() if hasattr(ctx, "to_dict") else ctx,
        "identity": {
            "config_hash": receipt["config_hash"],
            "pool_hash": receipt["pool_hash"],
            "scores_hash": receipt["scores_hash"],
            "receipt_hash": receipt["receipt_hash"],
        },
        "artifacts": {},
        "extra": extra or {},
    }
    for name in ARTIFACTS:
        if name in ("run_manifest.json", "metrics.json"):
            continue
        path = output / name
        if path.exists():
            manifest["artifacts"][name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    if artifacts:
        manifest["artifacts"].update(artifacts)
    write_json(output / "run_manifest.json", manifest)

    outer_files = sorted(p.name for p in output.iterdir()
                         if p.is_file() and not p.name.startswith("."))
    body = {
        "schema": "baseline-complete-v1",
        "method": receipt["method"],
        "receipt_hash": receipt["receipt_hash"],
        "selected": len(ids),
        "manifest_sha256": sha256_file(output / "run_manifest.json"),
        "files": outer_files,
        "file_sha256": {name: sha256_file(output / name) for name in outer_files},
    }
    if isinstance(extra, dict) and "synthetic" in extra:
        if type(extra["synthetic"]) is not bool:
            raise BaselineError(Codes.INTEGRITY, "Complete marker synthetic must be boolean")
        body["synthetic"] = extra["synthetic"]
    if before_complete is not None:
        addition = before_complete(output, receipt, extra or {})
        if addition is not None:
            if not isinstance(addition, dict):
                raise BaselineError(Codes.INTEGRITY, "before_complete callback must return an object")
            body.update(addition)
    body["complete_hash"] = digest(body)
    write_json(output / "complete.json", body)
    return body


def write_matrix_csv(path, rows):
    """Stable CSV for the experiment matrix; pending rows stay pending."""
    columns = [
        "method",
        "profile",
        "model",
        "domain",
        "seed",
        "track",
        "status",
        "source",
        "planned_evaluations",
        "upstream_commit",
    ]
    lines = [",".join(columns)]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            text = "" if value is None else str(value)
            if any(ch in text for ch in ',"\n'):
                text = '"' + text.replace('"', '""') + '"'
            values.append(text)
        lines.append(",".join(values))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def feature_matrix_for_write(matrix):
    return np.asarray(matrix, dtype=np.float32)
