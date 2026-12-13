"""Deterministic sample-flow traces over existing operator execution.

The trace is built from the real ``SelectionResult``/``NodeTrace`` produced by
``execute_program``; agents receive only bounded queries over this immutable
artifact.  It records node inputs/outputs, exclusions, decision fields, metric
cell versions and final BatchManifest identities.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from self_curate.contracts import digest
from self_curate.contracts.parsing import load_json
from self_curate.contracts.selection import verify_batch
from self_curate.data.pool import _publish, _staging_directory, file_sha256, write_json

SCHEMA = "exp002-sample-flow-v1"
STATIC_FIELDS = (
    "skills", "source_id", "supervised_tokens", "context_tokens",
    "assistant_turns", "tool_calls", "quality_status",
)


def _record_ref(view, data_id):
    record = view.record(data_id)
    return {
        "data_id": data_id,
        "content_hash": record.content_hash,
        "record_hash": digest(record.to_dict()),
        "tokenization_hash": digest(record.tokenization.to_dict()),
        "supervised_tokens": record.stats.supervised_tokens,
    }


def _metric_cells(view, data_id):
    record = view.record(data_id)
    cells = []
    for signal in record.signals:
        for field in ("nll", "entropy"):
            value = getattr(signal, field, None)
            cells.append({
                "field": field,
                "scope": signal.spec.scope,
                "skill": signal.spec.skill,
                "reduction": signal.spec.reduction,
                "log_base": signal.spec.log_base,
                "computation_id": signal.spec.computation_id,
                "computation_hash": signal.spec.computation_hash,
                "spec_hash": signal.spec.spec_hash,
                "model_hash": signal.model_ref.model_hash,
                "value": value,
                "missing": value is None,
                "provenance": [ref.to_dict() for ref in signal.provenance],
            })
    static = {}
    try:
        batch = view.static_batch([data_id], STATIC_FIELDS)
        for field in STATIC_FIELDS:
            static[field] = batch.column(field)[0]
    except Exception:
        for field in STATIC_FIELDS:
            static[field] = getattr(record, field, None)
    if static.get("skills") is None:
        try:
            from self_curate.data.view import skill_labels
            static["skills"] = skill_labels(record)
        except Exception:
            static["skills"] = None
    return {
        "data_id": data_id,
        "static": static,
        "signals": cells,
        "tokenizer_hash": record.tokenization.identity.tokenizer_hash,
        "template_hash": record.tokenization.identity.template_hash,
    }


def _nodes(selection, view):
    nodes = []
    for trace in selection.traces:
        details = trace.details
        input_ids = tuple(i for _, ids in trace.inputs for i in ids)
        input_refs = [_record_ref(view, i) for i in input_ids]
        output_refs = [_record_ref(view, i) for i in trace.output_ids]
        metric_ids = sorted(set(input_ids) | set(trace.output_ids))
        nodes.append({
            "node_id": trace.node_id,
            "operator": trace.operator,
            "parents": [name for name, _ in trace.inputs],
            "input_ids": list(input_ids),
            "input_records": input_refs,
            "output_ids": list(trace.output_ids),
            "output_records": output_refs,
            "exclusions": [
                {"data_id": i, "reason": reason, "detail": detail}
                for i, reason, detail in trace.exclusions
            ],
            "details": details,
            "params": details.get("params") or {},
            "params_hash": digest(details.get("params") or {}),
            "metrics": [_metric_cells(view, i) for i in metric_ids],
            "counts": {
                "inputs": len(input_ids),
                "outputs": len(trace.output_ids),
                "exclusions": len(trace.exclusions),
                "unique_inputs": len(set(input_ids)),
                "unique_outputs": len(set(trace.output_ids)),
            },
        })
    return nodes


def build_partial_flow(*, traces, view, run_id, program_hash, execution_hash,
                       outer_round, inner_attempt, base_model=None, reference_model=None):
    """Build a read-only flow view while execution is still in progress.

    Lexec may inspect already-computed nodes through the same bounded query
    object; the final BatchManifest is added only after successful packing.
    """
    selection = SimpleNamespace(traces=tuple(traces))
    flow = {
        "schema": SCHEMA,
        "header": {
            "run_id": run_id, "branch": "v3", "outer_round": int(outer_round),
            "inner_attempt": int(inner_attempt), "execution_id": execution_hash,
            "program_hash": program_hash, "execution_hash": execution_hash,
            "base_model": base_model, "reference_model": reference_model,
            "partial": True,
        },
        "nodes": _nodes(selection, view),
        "program_hash": program_hash,
        "execution_hash": execution_hash,
        "final_batch": None,
        "final_order": [],
        "selection_order": [],
        "batch_id": execution_hash,
        "training_data_hash": None,
    }
    flow["flow_id"] = digest(flow)
    return flow


def build_flow(prepared, *, run_id, branch, outer_round, inner_attempt,
               execution_id=None, base_model=None, reference_model=None,
               input_snapshot_hash=None, budget_policy=None, quality_policy=None,
               training_exposure=None, dev_report=None):
    """Build a trace from a real ``PreparedSelection`` or ``SelectionResult``.

    ``prepared`` normally has ``selection`` and ``context`` (P1).  Passing a
    SelectionResult directly is allowed only with an explicit view in the
    context-like object; normal production passes PreparedSelection.
    """
    selection = getattr(prepared, "selection", prepared)
    if selection is None or selection.status != "feasible" or selection.batch is None:
        raise ValueError("Sample flow needs a feasible selection result")
    context = getattr(prepared, "context", None)
    view = getattr(context, "view", None)
    if view is None:
        raise ValueError("Sample flow needs the original MetricView")
    model = getattr(context, "model_ref", None)
    header = {
        "run_id": run_id,
        "branch": branch,
        "outer_round": int(outer_round),
        "inner_attempt": int(inner_attempt),
        "execution_id": execution_id or selection.execution_hash,
        "program_id": getattr(getattr(prepared, "program", None), "program_id", None),
        "program_hash": selection.program_hash,
        "execution_hash": selection.execution_hash,
        "input_snapshot_hash": input_snapshot_hash or getattr(context, "snapshot_hash", None),
        "base_model": base_model,
        "reference_model": reference_model,
        "model_hash": getattr(model, "model_hash", None),
        "tokenizer_hash": getattr(getattr(model, "tokenizer", None), "tokenizer_hash", None),
        "template_hash": getattr(getattr(model, "tokenizer", None), "template_hash", None),
        "budget_policy": budget_policy or (getattr(context, "budget", None).to_dict() if context is not None else None),
        "quality_policy": quality_policy or (getattr(context, "quality", None).to_dict() if context is not None else None),
    }
    flow = {
        "schema": SCHEMA,
        "header": header,
        "nodes": _nodes(selection, view),
        "program_hash": selection.program_hash,
        "execution_hash": selection.execution_hash,
        "final_batch": selection.batch.to_dict(),
        "final_order": list(selection.batch.training_order),
        "selection_order": list(selection.batch.selection_order),
        "batch_id": selection.batch.batch_id,
        "training_data_hash": selection.batch.training_data_hash,
        "dev_report": dev_report,
        "training_exposure": training_exposure,
    }
    flow["flow_id"] = digest(flow)
    return flow


def publish_flow(root, flow, *, resume=False):
    root = Path(root).resolve()
    if root.exists() and not resume:
        raise FileExistsError("Sample flow output exists")
    if root.exists() and resume:
        existing = load_flow(root)
        if existing["flow_id"] != flow["flow_id"]:
            raise ValueError("Sample flow resume identity changed")
        return existing
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = _staging_directory(root)
    write_json(staging / "flow.json", flow)
    write_json(staging / "complete.json", {
        "schema": SCHEMA,
        "flow_id": flow["flow_id"],
        "file_sha256": file_sha256(staging / "flow.json"),
    })
    _publish(staging, root)
    return flow


def load_flow(root):
    root = Path(root)
    complete = load_json((root / "complete.json").read_text(encoding="utf-8"))
    if complete.get("schema") != SCHEMA or not complete.get("flow_id"):
        raise ValueError("Sample flow is incomplete")
    path = root / "flow.json"
    if not path.is_file() or file_sha256(path) != complete.get("file_sha256"):
        raise ValueError("Sample flow checksum changed")
    flow = load_json(path.read_text(encoding="utf-8"))
    if flow.get("flow_id") != digest({k: v for k, v in flow.items() if k != "flow_id"}):
        raise ValueError("Sample flow identity changed")
    return flow


def verify_flow(flow, *, view, batch):
    if flow.get("schema") != SCHEMA:
        raise ValueError("Unsupported sample flow")
    final_batch = flow.get("final_batch") or {}
    if flow.get("batch_id") != batch.batch_id or final_batch.get("batch_id") != batch.batch_id:
        raise ValueError("Sample flow belongs to another batch")
    if list(flow.get("final_order") or []) != list(batch.training_order):
        raise ValueError("Sample flow final training order changed")
    if flow.get("program_hash") != batch.program_hash or flow.get("execution_hash") != batch.execution_hash:
        raise ValueError("Sample flow program/execution changed")
    verify_batch(batch, view)
    pool_ids = set(view.data_ids)
    for node in flow["nodes"]:
        ids = set(node["input_ids"]) | set(node["output_ids"])
        if not ids.issubset(pool_ids):
            raise ValueError("Sample flow contains an ID outside its view")
        for cell in node.get("metrics", []):
            expected = _metric_cells(view, cell["data_id"])
            actual_signals = [
                (s.get("field"), s.get("model_hash"), s.get("spec_hash"), s.get("value"), s.get("missing"))
                for s in cell.get("signals", [])
            ]
            expected_signals = [
                (s.get("field"), s.get("model_hash"), s.get("spec_hash"), s.get("value"), s.get("missing"))
                for s in expected["signals"]
            ]
            if actual_signals != expected_signals:
                raise ValueError("Sample flow metric version/value changed")
    return True


class SampleFlowQuery:
    """Bounded read-only queries exposed as role tools."""

    def __init__(self, flow):
        self.flow = flow
        self.nodes = {node["node_id"]: node for node in flow["nodes"]}

    def summary(self):
        return {
            "flow_id": self.flow["flow_id"],
            "header": self.flow["header"],
            "batch_id": self.flow["batch_id"],
            "nodes": [
                {"node_id": n["node_id"], "operator": n["operator"], "counts": n["counts"]}
                for n in self.flow["nodes"]
            ],
            "final_order": list(self.flow["final_order"]),
        }

    def node(self, node_id, *, offset=0, limit=32):
        node = self.nodes.get(node_id)
        if node is None:
            raise ValueError("Unknown flow node")
        offset, limit = max(0, int(offset)), min(128, max(1, int(limit)))
        return {
            "node_id": node_id,
            "operator": node["operator"],
            "counts": node["counts"],
            "input_ids": node["input_ids"][offset:offset + limit],
            "output_ids": node["output_ids"][offset:offset + limit],
            "exclusions": node["exclusions"][offset:offset + limit],
            "params": node["params"],
            "decisions": node["details"],
        }

    def exclusions(self, node_id=None):
        nodes = [self.nodes[node_id]] if node_id else self.flow["nodes"]
        result = {}
        for node in nodes:
            for row in node["exclusions"]:
                result.setdefault(row["reason"], []).append({
                    "node_id": node["node_id"], "data_id": row["data_id"], "detail": row["detail"],
                })
        return {key: {"count": len(value), "examples": value[:20]}
                for key, value in sorted(result.items())}

    def sample_path(self, data_id):
        path = []
        for node in self.flow["nodes"]:
            if data_id not in set(node["input_ids"]) | set(node["output_ids"]):
                continue
            excluded = next((row for row in node["exclusions"] if row["data_id"] == data_id), None)
            path.append({
                "node_id": node["node_id"], "operator": node["operator"],
                "input": data_id in node["input_ids"],
                "output": data_id in node["output_ids"],
                "exclusion": excluded, "parents": node["parents"],
            })
        return {"data_id": data_id, "path": path,
                "final": data_id in set(self.flow["final_order"])}

    def node_samples(self, node_id, *, offset=0, limit=16):
        node = self.nodes.get(node_id)
        if node is None:
            raise ValueError("Unknown flow node")
        offset, limit = max(0, int(offset)), min(64, max(1, int(limit)))
        return {"node_id": node_id, "records": node["output_records"][offset:offset + limit]}

    def group_stats(self, field, node_id=None):
        if field == "skill":
            field = "skills"
        allowed = set(STATIC_FIELDS) | {"metric:nll", "metric:entropy"}
        if field not in allowed:
            raise ValueError("Unsupported group field")
        nodes = [self.nodes[node_id]] if node_id else self.flow["nodes"]
        ids = set()
        for node in nodes:
            ids.update(node["output_ids"])
        counts = {}
        for data_id in sorted(ids):
            cell = next((c for node in nodes for c in node["metrics"] if c["data_id"] == data_id), None)
            if cell is None:
                counts["missing"] = counts.get("missing", 0) + 1
                continue
            if field.startswith("metric:"):
                metric = field.split(":", 1)[1]
                rows = [s for s in cell["signals"] if s["field"] == metric]
                key = "missing" if not rows or all(s["missing"] for s in rows) else (
                    str(rows[0]["model_hash"]) if len({s["model_hash"] for s in rows}) == 1 else "mixed_versions")
            else:
                value = cell["static"].get(field)
                key = "missing" if value is None else str(value)
            counts[key] = counts.get(key, 0) + 1
        return {"field": field, "node_id": node_id, "counts": dict(sorted(counts.items()))}

    def metric_coverage(self, *, data_id=None, node_id=None, offset=0, limit=64):
        cells = []
        nodes = [self.nodes[node_id]] if node_id else self.flow["nodes"]
        for node in nodes:
            for cell in node["metrics"]:
                if data_id is not None and cell["data_id"] != data_id:
                    continue
                cells.append(cell)
        offset, limit = max(0, int(offset)), min(256, max(1, int(limit)))
        return {"cells": cells[offset:offset + limit], "total": len(cells)}

    def verify(self, *, view, batch):
        return {"flow_id": self.flow["flow_id"], "valid": verify_flow(self.flow, view=view, batch=batch)}


def verify_flow_against_batch(flow, *, view, batch):
    return verify_flow(flow, view=view, batch=batch)
