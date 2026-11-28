"""Immutable selection artifact: publish, load, verify, consume.

Layout::

    selection.jsonl       ordered sample_id rows, the training input
    identity.json         selection_identity(...) payload
    complete.json         written last; count and file hashes

Consumers must call ``consume_selection`` with the expected identity.  The
ordered list is returned verbatim; trainers must not re-run a selector.
"""

from __future__ import annotations

from pathlib import Path

from .common import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .errors import BaselineError, Codes


def publish_selection_artifact(output, *, ids, identity, method, metadata=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [{"sample_id": str(sample_id)} for sample_id in ids]
    if len(rows) != len({row["sample_id"] for row in rows}):
        raise BaselineError(Codes.INVALID_SCORE, "Selection artifact contains duplicate IDs")
    write_jsonl(output / "selection.jsonl", rows)
    write_json(output / "identity.json", identity)
    complete = {
        "schema": "selection-artifact-v1",
        "status": "completed",
        "method": str(method),
        "count": len(rows),
        "selection_sha256": sha256_file(output / "selection.jsonl"),
        "identity_sha256": sha256_file(output / "identity.json"),
        "identity_hash": identity.get("identity_hash"),
        "metadata": metadata or {},
    }
    write_json(output / "complete.json", complete)
    return {"output": str(output), **complete}


def load_selection_artifact(path):
    path = Path(path)
    complete_path = path / "complete.json"
    if not complete_path.exists():
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Selection artifact is incomplete", path=str(path))
    complete = read_json(complete_path)
    if complete.get("schema") != "selection-artifact-v1" or complete.get("status") != "completed":
        raise BaselineError(Codes.INTEGRITY, "Selection artifact has no completed marker", path=str(path))
    for name, expected in (
        ("selection.jsonl", complete.get("selection_sha256")),
        ("identity.json", complete.get("identity_sha256")),
    ):
        file = path / name
        if not file.exists() or sha256_file(file) != expected:
            raise BaselineError(Codes.INTEGRITY, "Selection artifact file hash mismatch", path=str(file))
    rows = read_jsonl(path / "selection.jsonl")
    ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(item, str) or not item for item in ids):
        raise BaselineError(Codes.INTEGRITY, "Selection artifact has an invalid ID row", path=str(path))
    if len(ids) != int(complete.get("count", -1)):
        raise BaselineError(Codes.INTEGRITY, "Selection artifact count mismatch", path=str(path))
    return {"ids": ids, "identity": read_json(path / "identity.json"), "complete": complete}


def consume_selection(path, *, expected_identity):
    loaded = load_selection_artifact(path)
    actual = loaded["identity"]
    from .reuse import SELECTION_IDENTITY_FIELDS

    changed = [field for field in SELECTION_IDENTITY_FIELDS if actual.get(field) != expected_identity.get(field)]
    if actual.get("identity_hash") != expected_identity.get("identity_hash"):
        changed.append("identity_hash")
    if changed:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Published selection does not match the training job's dependencies",
            mismatched=sorted(set(changed)),
        )
    return loaded["ids"]


def selection_job(base_job, *, artifact_path, expected_identity):
    """Return a training job that consumes exactly the published IDs."""
    ids = consume_selection(artifact_path, expected_identity=expected_identity)
    job = dict(base_job)
    job["ids"] = list(ids)
    job["count"] = len(ids)
    job["selection_artifact"] = str(Path(artifact_path).resolve())
    job["selection_identity"] = dict(expected_identity)
    return job


def verify_training_job(job):
    """Training-side gate: the job must consume the published order unchanged."""
    if not job.get("selection_artifact"):
        return None
    identity = job.get("selection_identity")
    if not isinstance(identity, dict):
        raise BaselineError(Codes.INTEGRITY, "Training job lacks the selection identity")
    ids = consume_selection(job["selection_artifact"], expected_identity=identity)
    if list(job.get("ids") or []) != ids:
        raise BaselineError(
            Codes.INTEGRITY,
            "Training job IDs differ from the published selection order",
            job=len(job.get("ids") or []),
            published=len(ids),
        )
    if int(job.get("count", -1)) != len(ids):
        raise BaselineError(Codes.INTEGRITY, "Training job count differs from the published selection")
    return ids
