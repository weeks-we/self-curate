"""Per-role, per-round structured stage history with immutable facts."""
from __future__ import annotations

import json
from pathlib import Path

from self_curate.contracts import digest
from self_curate.contracts.types import require

EXPLANATION_FIELDS = ("situation", "action", "result", "impact", "hypotheses",
                      "limitations", "next_attention")


class StageHistory:
    def __init__(self, root, *, run_id="run"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.path = self.root / "stage-history.json"
        self.data = {"schema": "framework-stage-history-v1",
                     "run_id": run_id,
                     "roles": {"lopt": [], "lexec": [], "leval": []}}
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self):
        from self_curate.training.recovery import atomic_json
        atomic_json(self.path, self.data)

    def append(self, *, round, attempt, role, stage, model=None, program=None,
               batch=None, facts=None, explanation=None, evidence_refs=(), event_key=None):
        require(role in ("lopt", "lexec", "leval"), "Unknown history role")
        explanation = dict(explanation or {})
        unknown = sorted(set(explanation) - set(EXPLANATION_FIELDS))
        if unknown:
            raise ValueError("History explanation has code-owned fields: "
                             + str(unknown))
        events = self.data["roles"][role]
        previous = events[-1]["event_hash"] if events else "0" * 64
        event = {
            "event_id": role + "-r" + str(int(round)) + "-e" + str(len(events) + 1),
            "round": int(round), "attempt": int(attempt), "role": role,
            "stage": stage, "model": model, "program": program, "batch": batch,
            "facts": dict(facts or {}),
            "situation": explanation.get("situation", ""),
            "action": explanation.get("action", ""),
            "result": explanation.get("result", ""),
            "impact": explanation.get("impact", ""),
            "hypotheses": list(explanation.get("hypotheses") or []),
            "limitations": explanation.get("limitations", ""),
            "next_attention": explanation.get("next_attention", ""),
            "evidence_refs": list(evidence_refs or ()),
            "previous_hash": previous,
        }
        if event_key is not None:
            event["event_key"] = str(event_key)
            existing = next((e for e in events if e.get("event_key") == str(event_key)), None)
            if existing is not None:
                ignored = {"event_id", "previous_hash", "event_hash"}
                if ({k: v for k, v in existing.items() if k not in ignored}
                        != {k: v for k, v in event.items() if k not in ignored}):
                    raise ValueError("History idempotency key reused with different content")
                self._save()
                return existing
        event["event_hash"] = digest({k: v for k, v in event.items()
                                      if k != "event_hash"})
        events.append(event)
        self._save()
        return event

    def read(self, *, role, round, stages=None, offset=0, limit=20):
        require(role in ("lopt", "lexec", "leval"), "Unknown history role")
        events = [event for event in self.data["roles"][role]
                  if event["round"] == int(round)]
        if stages:
            wanted = set(stages)
            events = [event for event in events if event["stage"] in wanted]
        # Only current-round, role-specific events; full raw history stays on disk.
        offset = max(0, int(offset))
        limit = max(1, min(50, int(limit)))
        rows = events[offset:offset + limit]
        return {
            "schema": "framework-stage-history-page-v1", "status": "ok",
            "role": role, "round": int(round), "total": len(events),
            "offset": offset, "rows": rows,
            "has_more": offset + limit < len(events),
            "next_cursor": (offset + limit) if offset + limit < len(events) else None,
            "result_hash": digest(rows),
        }

    def ref(self, *, role, round):
        return {"artifact_id": "history-" + role + "-r" + str(int(round)),
                "kind": "stage_history", "role": role, "round": int(round),
                "sha256": digest(self.data["roles"][role])}

    def validate(self):
        for role, events in self.data["roles"].items():
            previous = "0" * 64
            for index, event in enumerate(events):
                require(event["event_id"].endswith("e" + str(index + 1)),
                        "History event sequence changed")
                require(event["previous_hash"] == previous,
                        "History hash chain broken")
                body = {k: v for k, v in event.items() if k != "event_hash"}
                require(event["event_hash"] == digest(body),
                        "History event hash changed")
                previous = event["event_hash"]
        return True
