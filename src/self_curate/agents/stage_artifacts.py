"""Artifact registry and paginated text tools for role stages.

Roles never receive server paths.  The coordinator registers an artifact with a
stable ID, scope, SHA and allowed roles; tools resolve that ID and return a
bounded page plus a cursor.  Large results are never string-truncated.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from self_curate.contracts import digest
from self_curate.contracts.types import require

MAX_LIMIT = 50
DEFAULT_LIMIT = 20


def _sha(value):
    import hashlib
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode()).hexdigest()


class ArtifactStore:
    def __init__(self, root, *, run_id="run"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.index_path = self.root / "assets-index.json"
        self.entries = {}
        if self.index_path.is_file():
            self.entries = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.entries = self.entries.get("artifacts") or {}

    def register(self, *, kind, value=None, path=None, scope=None, roles=(),
                 schema="json-v1", final=False, artifact_id=None):
        require(kind, "Artifact needs a kind")
        if path is not None:
            path = Path(path)
            require(path.is_file(), "Artifact path does not exist")
            body = path.read_bytes()
            artifact_id = artifact_id or ("art-" + _sha(
                {"kind": kind, "body": _sha(body), "scope": dict(scope or {})})[:24])
            stored = str(path.resolve())
        else:
            body = json.dumps(value, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode()
            artifact_id = artifact_id or ("art-" + _sha(
                {"kind": kind, "body": _sha(body), "scope": dict(scope or {})})[:24])
            folder = self.root / kind
            folder.mkdir(parents=True, exist_ok=True)
            stored = str((folder / (artifact_id + ".json")).resolve())
            import os
            temporary = Path(stored + ".tmp")
            temporary.write_bytes(body)
            os.replace(temporary, stored)
        entry = {"artifact_id": artifact_id, "kind": kind, "schema": schema,
                 "sha256": _sha(body), "path": stored,
                 "scope": dict(scope or {}), "roles": list(roles),
                 "final": bool(final)}
        previous = self.entries.get(artifact_id)
        if previous is not None and previous != entry:
            raise ValueError("Artifact ID collision with different identity")
        self.entries[artifact_id] = entry
        self._save()
        return {"artifact_id": artifact_id, "kind": kind, "schema": schema,
                "sha256": entry["sha256"], "scope": entry["scope"],
                "roles": entry["roles"]}

    def _save(self):
        from self_curate.training.recovery import atomic_json
        atomic_json(self.index_path,
                    {"schema": "framework-artifact-index-v1",
                     "run_id": self.run_id, "artifacts": self.entries})

    def entry(self, ref, *, role=None):
        artifact_id = ref.get("artifact_id") if isinstance(ref, dict) else ref
        entry = self.entries.get(str(artifact_id))
        if entry is None:
            raise ValueError("Unknown artifact reference: " + str(artifact_id))
        if entry["final"] and role in ("lopt", "lexec", "leval"):
            raise PermissionError("Final benchmark artifacts are outside role scope")
        if role is not None and entry["roles"] and role not in entry["roles"]:
            raise PermissionError("Artifact is not granted to this role")
        path = Path(entry["path"])
        if not path.is_file() or _sha(path.read_bytes()) != entry["sha256"]:
            raise ValueError("Artifact bytes changed: " + str(artifact_id))
        return entry

    def load(self, ref, *, role=None):
        entry = self.entry(ref, role=role)
        return json.loads(Path(entry["path"]).read_text(encoding="utf-8"))

    @staticmethod
    def _cursor(offset, query, entry, total):
        body = {"offset": int(offset), "query": query,
                "artifact_id": entry["artifact_id"], "total": int(total),
                "scope": entry["scope"]}
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    @staticmethod
    def _decode_cursor(token, query, entry, total):
        try:
            raw = base64.urlsafe_b64decode(str(token) + "=" * (-len(str(token)) % 4))
            body = json.loads(raw)
        except Exception as exc:
            raise ValueError("Invalid cursor encoding") from exc
        if (body.get("query") != query or body.get("artifact_id") != entry["artifact_id"]
                or int(body.get("total", -1)) != int(total)
                or body.get("scope") != entry["scope"]):
            raise ValueError("Cursor is bound to another reference/query/scope")
        return int(body["offset"])

    def page(self, ref, *, role, offset=0, limit=DEFAULT_LIMIT, query=None,
             rows=None, scope=None, cursor=None):
        entry = self.entry(ref, role=role)
        if rows is None:
            value = json.loads(Path(entry["path"]).read_text(encoding="utf-8"))
            if isinstance(value, dict):
                for key in ("rows", "items", "samples", "tasks", "events",
                            "observations", "training_order", "final_order"):
                    if isinstance(value.get(key), list):
                        rows = value[key]
                        break
                else:
                    rows = [value]
            else:
                rows = value
        rows = list(rows)
        query = dict(query or {})
        offset = (self._decode_cursor(cursor, query, entry, len(rows))
                  if cursor not in (None, "") else max(0, int(offset)))
        limit = max(1, min(MAX_LIMIT, int(limit)))
        next_cursor = (self._cursor(offset + limit, query, entry, len(rows))
                       if offset + limit < len(rows) else None)
        return {
            "schema": "framework-artifact-page-v1", "status": "ok",
            "artifact_ref": {"artifact_id": entry["artifact_id"],
                             "kind": entry["kind"], "sha256": entry["sha256"]},
            "total": len(rows), "offset": offset,
            "rows": rows[offset:offset + limit],
            "next_cursor": next_cursor,
            "has_more": offset + limit < len(rows),
            "scope": entry["scope"], "query": query,
            "result_hash": _sha(rows[offset:offset + limit]),
        }

    def error(self, code, message, *, retryable=False, context=None):
        return {"status": "error", "error_code": code,
                "retryable": bool(retryable), "message": str(message),
                "context": dict(context or {})}


def described_tools():
    """Exact request schemas for the stage tool surface."""
    return {
        "skill_report": {"report_ref": "artifact", "skill_ids": ["string"]},
        "pool_summary": {"pool_ref": "artifact", "skill_ids": ["string"],
                         "excluded_ref": "artifact|null"},
        "length_distribution": {"pool_ref": "artifact", "skill_ids": ["string"],
                                "measure": "input|answer|total"},
        "operator_catalog": {"operator_names": ["string"], "cursor": "string|null",
                             "limit": "integer"},
        "skill_distribution_summary": {
            "snapshot_ref": "artifact|null", "skill_ids": ["string"],
            "metric": "nll|entropy|null", "scope": "assistant|skill_evidence|null",
            "include_quantiles": "boolean", "include_sources": "boolean",
            "include_specs": "boolean", "cursor": "string|null",
            "limit": "integer"},
        "metric_coverage": {"snapshot_ref": "artifact", "skill_ids": ["string"],
                            "node_id": "string|null"},
        "preflight_summary": {"program_ref": "artifact", "context_ref": "artifact"},
        "node_summary": {"flow_ref": "artifact", "node_id": "string",
                         "cursor": "string|null", "limit": "integer"},
        "exclusion_reasons": {"flow_ref": "artifact", "node_id": "string",
                              "cursor": "string|null", "limit": "integer"},
        "node_samples": {"flow_ref": "artifact", "node_id": "string",
                         "cursor": "string|null", "limit": "integer"},
        "sample_path": {"flow_ref": "artifact", "data_id": "string",
                        "cursor": "string|null"},
        "batch_verification": {"batch_ref": "artifact", "context_ref": "artifact"},
        "nice_validity": {"nice_ref": "artifact"},
        "nice_distribution": {"nice_ref": "artifact", "skill_ids": ["string"]},
        "nice_sample_scores": {"nice_ref": "artifact", "skill": "string|null",
                               "order": "asc|desc", "cursor": "string|null",
                               "limit": "integer"},
        "representative_samples": {"nice_ref": "artifact",
                                   "strategy": "low_tail|median|high_tail",
                                   "skill": "string|null", "limit": "integer"},
        "round_best": {"round_ref": "artifact"},
        "round_history": {"history_ref": "artifact", "role": "lopt|lexec|leval",
                          "round": "integer|null", "stage_filter": ["string"],
                          "cursor": "string|null"},
        "metric_score_profile": {"nice_ref": "artifact", "skill_ids": ["string"]},
        "training_exposure": {"training_ref": "artifact"},
        "task_changes": {"before_ref": "artifact", "after_ref": "artifact",
                         "cursor": "string|null"},
        "output_failures": {"before_ref": "artifact", "after_ref": "artifact",
                            "cursor": "string|null"},
        "dry_run_program": {"complete_program": "object", "context_ref": "artifact"},
    }
