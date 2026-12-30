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
    identity = read_json(path / "identity.json")
    from .reuse import verify_selection_identity_integrity
    verify_selection_identity_integrity(identity, context="selection artifact identity")
    if complete.get("identity_hash") != identity.get("identity_hash"):
        raise BaselineError(Codes.INTEGRITY, "Selection artifact complete marker disagrees with identity hash",
                            path=str(path))
    if complete.get("method") != identity.get("method"):
        raise BaselineError(Codes.INTEGRITY, "Selection artifact complete marker disagrees with method",
                            path=str(path))
    metadata = complete.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise BaselineError(Codes.INTEGRITY, "Selection artifact metadata is not an object", path=str(path))
    if "synthetic" in metadata:
        from .gip_sc.binding import strict_synthetic
        synthetic = strict_synthetic(metadata.get("synthetic"),
                                     field="selection artifact metadata.synthetic")
        extra = identity.get("extra") or {}
        scorer = identity.get("scorer")
        markers = []
        if isinstance(extra, dict) and "synthetic" in extra:
            markers.append(strict_synthetic(extra.get("synthetic"), field="identity.extra.synthetic"))
        if isinstance(scorer, dict) and "synthetic" in scorer:
            markers.append(strict_synthetic(scorer.get("synthetic"), field="identity.scorer.synthetic"))
        encoder = scorer.get("encoder") if isinstance(scorer, dict) else None
        if isinstance(encoder, dict) and "synthetic" in encoder:
            markers.append(strict_synthetic(encoder.get("synthetic"), field="identity.scorer.encoder.synthetic"))
        if any(marker != synthetic for marker in markers):
            raise BaselineError(Codes.INTEGRITY,
                                "Selection artifact synthetic marker conflicts with its identity",
                                metadata=synthetic, identity=markers, path=str(path))
    return {"ids": ids, "identity": identity, "complete": complete,
            "metadata": metadata, "path": str(path.resolve())}


def _validate_loaded_against_binding(loaded, binding, *, formal=False):
    if not isinstance(binding, dict):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Training consumption needs an explicit frozen selection binding")
    if binding.get("schema") == "gip-sc-selection-binding-v1" or binding.get("method") == "gip_sc":
        from .gip_sc.binding import verify_binding, strict_synthetic
        verify_binding(binding, loaded=loaded, formal=formal)
        metadata = loaded.get("metadata") or {}
        if "synthetic" not in metadata:
            raise BaselineError(Codes.INTEGRITY,
                                "GIP+SC selection artifact lacks an explicit synthetic marker")
        synthetic = strict_synthetic(metadata.get("synthetic"),
                                     field="selection artifact metadata.synthetic")
        if synthetic != binding.get("synthetic"):
            raise BaselineError(Codes.INTEGRITY,
                                "Selection artifact synthetic marker conflicts with frozen binding",
                                artifact=synthetic, binding=binding.get("synthetic"))
        return loaded["ids"]
    # Generic bindings, if supplied, pin at least the identity hash.
    identity = loaded["identity"]
    if binding.get("identity_hash") != identity.get("identity_hash"):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Published selection differs from frozen identity hash")
    return loaded["ids"]


def consume_selection(path, *, expected_identity=None, expected_binding=None):
    if expected_identity is None and expected_binding is None:
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Selection consumption requires a frozen expected identity or binding")
    loaded = load_selection_artifact(path)
    if expected_binding is not None:
        _validate_loaded_against_binding(loaded, expected_binding)
    if expected_identity is not None:
        from .reuse import verify_selection_reuse
        verify_selection_reuse(loaded["identity"], expected_identity)
    return loaded["ids"]


def selection_job(base_job, *, artifact_path, expected_identity=None,
                  expected_binding=None):
    """Return a training job that consumes exactly the published IDs."""
    ids = consume_selection(artifact_path, expected_identity=expected_identity,
                            expected_binding=expected_binding)
    job = dict(base_job)
    job["ids"] = list(ids)
    job["count"] = len(ids)
    job["selection_artifact"] = str(Path(artifact_path).resolve())
    if expected_identity is not None:
        job["selection_identity"] = dict(expected_identity)
    if expected_binding is not None:
        job["selection_binding"] = dict(expected_binding)
    return job


def job_declares_gip(job):
    """Detect a GIP+SC job without trusting only its self-declared method.

    A deleted method/binding/artifact must not turn a GIP job into a native
    no-artifact job.  The artifact identity file, target verification, binding
    schema, selection identity and method/baseline markers are all inspected.
    """
    if not isinstance(job, dict):
        return False
    if job.get("method") == "gip_sc":
        return True
    baseline = job.get("baseline")
    if isinstance(baseline, dict) and baseline.get("method") == "gip_sc":
        return True
    if isinstance(job.get("target_model_verification"), dict):
        return True
    if isinstance(job.get("gip_training_anchor"), dict):
        return True
    binding = job.get("selection_binding")
    if isinstance(binding, dict) and (
            binding.get("schema") == "gip-sc-selection-binding-v1"
            or binding.get("method") == "gip_sc"):
        return True
    identity = job.get("selection_identity")
    if isinstance(identity, dict) and identity.get("method") == "gip_sc":
        return True
    artifact = job.get("selection_artifact")
    if artifact:
        identity_path = Path(artifact) / "identity.json"
        if identity_path.is_file():
            try:
                raw = read_json(identity_path)
            except Exception:
                return False
            if isinstance(raw, dict) and raw.get("method") == "gip_sc":
                return True
    return False


def verify_selection_job_fields(job):
    """Base selection-artifact/order gate shared by final training gates."""
    if not isinstance(job, dict):
        raise BaselineError(Codes.INVALID_CONFIG, "Training job must be an object")
    if not job.get("selection_artifact"):
        raise BaselineError(Codes.BLOCKED_RESOURCE,
                            "Training job has no selection artifact to verify")
    identity = job.get("selection_identity")
    binding = job.get("selection_binding")
    if not isinstance(identity, dict) and not isinstance(binding, dict):
        raise BaselineError(Codes.INTEGRITY,
                            "Training job lacks a frozen selection identity/binding")
    if isinstance(binding, dict):
        loaded = load_selection_artifact(job["selection_artifact"])
        ids = _validate_loaded_against_binding(loaded, binding)
        if isinstance(identity, dict):
            from .reuse import verify_selection_reuse
            verify_selection_reuse(loaded["identity"], identity)
    else:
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


def verify_training_job(job):
    """Training-side gate: the job must consume the published order unchanged.

    GIP+SC jobs are routed to the strict target/plan gate even when method,
    artifact or binding fields were deleted.  Native jobs without an artifact
    retain their existing no-op behaviour.
    """
    if job_declares_gip(job):
        from .gip_sc.training_gate import verify_gip_training_job_standalone
        return verify_gip_training_job_standalone(job)
    if not job.get("selection_artifact"):
        return None
    return verify_selection_job_fields(job)
