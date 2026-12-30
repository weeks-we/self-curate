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
    cache = getattr(view, "_flow_record_ref_cache", None)
    if cache is not None and data_id in cache:
        return cache[data_id]
    record = view.record(data_id)
    result = {
        "data_id": data_id,
        "content_hash": record.content_hash,
        "record_hash": digest(record.to_dict()),
        "tokenization_hash": digest(record.tokenization.to_dict()),
        "supervised_tokens": record.stats.supervised_tokens,
    }
    if cache is not None:
        cache[data_id] = result
    return result


def _metric_cells(view, data_id):
    cache = getattr(view, "_flow_metric_cells_cache", None)
    if cache is not None and data_id in cache:
        return cache[data_id]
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
    result = {
        "data_id": data_id,
        "static": static,
        "signals": cells,
        "tokenizer_hash": record.tokenization.identity.tokenizer_hash,
        "template_hash": record.tokenization.identity.template_hash,
    }
    if cache is not None:
        cache[data_id] = result
    return result


def _node_from_trace(trace, view):
    details = trace.details
    input_ids = tuple(i for _, ids in trace.inputs for i in ids)
    input_refs = [_record_ref(view, i) for i in input_ids]
    output_refs = [_record_ref(view, i) for i in trace.output_ids]
    metric_ids = sorted(set(input_ids) | set(trace.output_ids))
    return {
        "node_id": trace.node_id,
        "operator": trace.operator,
        "parents": [name for name, _ in trace.inputs],
        "input_ids": list(input_ids),
        "input_segments": [[name, len(ids)] for name, ids in trace.inputs],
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
            "overlap_removed": len(details.get("overlaps", ())),
            "unique_inputs": len(set(input_ids)),
            "unique_outputs": len(set(trace.output_ids)),
        },
    }


def _nodes(selection, view, node_cache=None):
    nodes = []
    for trace in selection.traces:
        node = None
        if node_cache is not None:
            cached = node_cache.get(id(trace))
            if cached is not None and cached[0] is trace:
                node = cached[1]
        if node is None:
            node = _node_from_trace(trace, view)
            if node_cache is not None:
                node_cache[id(trace)] = (trace, node)
        nodes.append(node)
    return nodes


def build_partial_flow(*, traces, view, run_id, program_hash, execution_hash,
                       outer_round, inner_attempt, base_model=None, reference_model=None,
                       node_cache=None):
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
        "nodes": _nodes(selection, view, node_cache),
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
               training_exposure=None, dev_report=None, node_cache=None):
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
        **({"length_policy": context.length_policy}
           if getattr(context, "length_policy", "strict") != "strict" else {}),
        **({"registered_signal_scopes": [
            {"scope": signal.spec.scope, "skill": signal.spec.skill}
            for signal in context.signals]}
           if getattr(context, "length_policy", "strict") != "strict" else {}),
    }
    if header.get("input_snapshot_hash") is None and context is not None:
        header["input_snapshot_hash"] = getattr(context, "snapshot_hash", None)
    flow = {
        "schema": SCHEMA,
        "trace_protocol": "framework-bidirectional-trace-v2",
        "header": header,
        "nodes": _nodes(selection, view, node_cache),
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


def sample_events(flow, wanted=None):
    """Invert execution events once. Branch rejection is local to a node."""
    paths = {}
    previous = {}
    header = flow.get("header") or {}
    for step, node in enumerate(flow["nodes"], 1):
        outputs = {key: i for i, key in enumerate(node["output_ids"], 1)}
        inputs = node.get("input_ids", node["output_ids"])
        rejected = {r["data_id"]: r for r in node.get("exclusions", ())}
        overlaps = {}
        for key, losing, owner in (node.get("details") or {}).get("overlaps", ()):
            overlaps.setdefault(key, {})[losing] = owner
        parents = node["parents"]
        segments = node.get("input_segments")
        if parents and all(p in previous for p in parents):
            expected = [[p, len(previous[p])] for p in parents]
            if segments is not None and segments != expected:
                raise ValueError("Operator input segmentation changed")
            if inputs != [item for p in parents for item in previous[p]]:
                raise ValueError("Operator inputs differ from parent outputs")
            segments = expected
        previous[node["node_id"]] = node["output_ids"]
        if set(outputs) - set(inputs) or len(outputs) != len(node["output_ids"]):
            raise ValueError("Invalid operator output in sample flow")
        cursor = 0
        for parent, count in segments or [[None, len(inputs)]]:
            for pos, key in enumerate(inputs[cursor:cursor + count], 1):
                if wanted is not None and key not in wanted:
                    continue
                lost = parent in overlaps.get(key, ())
                passed = key in outputs and not lost
                exclusion = rejected.get(key)
                if lost:
                    exclusion = dict(data_id=key, reason="OVERLAP_OTHER_BRANCH", detail=overlaps[key][parent])
                if not passed and not exclusion:
                    raise ValueError("Operator omitted exclusion reason: " + node["node_id"])
                event = dict(
                    step=step, node_sequence=step, node_id=node["node_id"],
                    operator=node["operator"],
                    outer_round=header.get("outer_round"),
                    inner_attempt=header.get("inner_attempt"),
                    execution_id=header.get("execution_id"),
                    program_hash=header.get("program_hash") or flow.get("program_hash"),
                    model_hash=header.get("model_hash"),
                    snapshot_hash=header.get("input_snapshot_hash"),
                    parents=node["parents"], source=parent, input=True, input_position=pos,
                    output=passed, output_position=outputs.get(key) if passed else None,
                    exclusion=exclusion if not passed else None,
                    outcome="passed" if passed else "excluded")
                paths.setdefault(key, []).append(event)
            cursor += count
        if cursor != len(inputs):
            raise ValueError("Flow input segments do not cover operator inputs")
    return paths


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
    paths = sample_events(flow)
    final = {key: i for i, key in enumerate(flow.get("final_order", ()), 1)}
    header = flow.get("header") or {}
    with (staging / "sample-paths.jsonl").open("w", encoding="utf-8") as stream:
        for key, events in paths.items():
            row = dict(
                flow_id=flow["flow_id"], data_id=key,
                training_position=final.get(key), final=key in final, path=events,
                outer_round=header.get("outer_round"),
                inner_attempt=header.get("inner_attempt"),
                execution_id=header.get("execution_id"),
                program_hash=header.get("program_hash") or flow.get("program_hash"),
                model_hash=header.get("model_hash"),
                snapshot_hash=(flow.get("final_batch") or {}).get("snapshot_hash")
                or header.get("input_snapshot_hash"))
            if flow.get("trace_protocol") == "framework-bidirectional-trace-v2":
                stream.write(json.dumps(row, ensure_ascii=False,
                                        separators=(",", ":")) + "\n")
            else:
                stream.write(json.dumps({k: row[k] for k in
                                         ("flow_id", "data_id", "training_position", "path")},
                                        ensure_ascii=False, separators=(",", ":")) + "\n")
    write_json(staging / "complete.json", {
        "schema": SCHEMA,
        "flow_id": flow["flow_id"],
        "file_sha256": file_sha256(staging / "flow.json"),
        "paths_sha256": file_sha256(staging / "sample-paths.jsonl"),
    })
    _publish(staging, root)
    return flow


def load_flow(root):
    root = Path(root)
    complete = load_json((root / "complete.json").read_text(encoding="utf-8"))
    if complete.get("schema") != SCHEMA or not complete.get("flow_id"):
        raise ValueError("Sample flow is incomplete")
    if complete.get("paths_sha256") and file_sha256(root / "sample-paths.jsonl") != complete["paths_sha256"]:
        raise ValueError("Per-sample path checksum changed")
    path = root / "flow.json"
    if not path.is_file() or file_sha256(path) != complete.get("file_sha256"):
        raise ValueError("Sample flow checksum changed")
    flow = load_json(path.read_text(encoding="utf-8"))
    if flow.get("flow_id") != digest({k: v for k, v in flow.items() if k != "flow_id"}):
        raise ValueError("Sample flow identity changed")
    if flow.get("trace_protocol") == "framework-bidirectional-trace-v2":
        paths_dir = root / "sample-paths.jsonl"
        if not paths_dir.is_file():
            raise ValueError("Sample flow per-sample paths are missing")
        expected_paths = sample_events(flow)
        final = {key: i for i, key in enumerate(flow.get("final_order", ()), 1)}
        header = flow.get("header") or {}
        expected_iter = (
            {
                "flow_id": flow["flow_id"], "data_id": key,
                "training_position": final.get(key), "final": key in final,
                "path": events,
                "outer_round": header.get("outer_round"),
                "inner_attempt": header.get("inner_attempt"),
                "execution_id": header.get("execution_id"),
                "program_hash": header.get("program_hash") or flow.get("program_hash"),
                "model_hash": header.get("model_hash"),
                "snapshot_hash": (flow.get("final_batch") or {}).get("snapshot_hash")
                or header.get("input_snapshot_hash")}
            for key, events in expected_paths.items())
        with paths_dir.open(encoding="utf-8") as stream:
            saved_iter = (json.loads(line) for line in stream if line.strip())
            sentinel = object()
            for saved, expected in zip(saved_iter, expected_iter):
                if saved != expected:
                    raise ValueError("Sample flow per-sample paths do not match executed node events")
            if next(saved_iter, sentinel) is not sentinel or next(expected_iter, sentinel) is not sentinel:
                raise ValueError("Sample flow per-sample paths count changed")
    return flow


def verify_flow(flow, *, view, batch):
    if flow.get("schema") != SCHEMA:
        raise ValueError("Unsupported sample flow")
    if flow.get("flow_id") != digest({k: v for k, v in flow.items() if k != "flow_id"}):
        raise ValueError("Sample flow identity changed")
    final_batch = flow.get("final_batch") or {}
    if flow.get("batch_id") != batch.batch_id or final_batch.get("batch_id") != batch.batch_id:
        raise ValueError("Sample flow belongs to another batch")
    if digest(final_batch) != digest(batch.to_dict()):
        raise ValueError("Sample flow final batch differs from the system-owned manifest")
    if list(flow.get("final_order") or []) != list(batch.training_order):
        raise ValueError("Sample flow final training order changed")
    if (flow.get("program_hash") != batch.program_hash
            or flow.get("execution_hash") != batch.execution_hash):
        raise ValueError("Sample flow program/execution changed")
    header = flow.get("header") or {}
    if header.get("program_hash") not in (None, batch.program_hash):
        raise ValueError("Sample flow header program identity changed")
    if header.get("execution_hash") not in (None, batch.execution_hash):
        raise ValueError("Sample flow header execution identity changed")
    if (header.get("input_snapshot_hash") not in (None, batch.snapshot_hash)
            or final_batch.get("snapshot_hash") != batch.snapshot_hash):
        raise ValueError("Sample flow snapshot identity changed")
    if header.get("model_hash") not in (None, batch.model_hash):
        raise ValueError("Sample flow model identity changed")
    verify_batch(batch, view)
    pool_ids = set(view.data_ids)
    record_refs, metric_cells = {}, {}
    def record_ref(data_id):
        if data_id not in record_refs:
            record_refs[data_id] = _record_ref(view, data_id)
        return record_refs[data_id]
    def metric_cell(data_id):
        if data_id not in metric_cells:
            metric_cells[data_id] = _metric_cells(view, data_id)
        return metric_cells[data_id]
    outputs_by_node = {}
    for node in flow["nodes"]:
        node_id = node.get("node_id")
        if not isinstance(node_id, str) or not node_id or node_id in outputs_by_node:
            raise ValueError("Sample flow node identity is missing or duplicated")
        ids = set(node["input_ids"]) | set(node["output_ids"])
        if not ids.issubset(pool_ids):
            raise ValueError("Sample flow contains an ID outside its view")
        counts = node.get("counts") or {}
        input_ids = node.get("input_ids") or []
        output_ids = node.get("output_ids") or []
        output_set = set(output_ids)
        exclusions = node.get("exclusions") or []
        overlaps = (node.get("details") or {}).get("overlaps") or []
        expected_counts = {
            "inputs": len(input_ids), "outputs": len(output_ids),
            "exclusions": len(exclusions), "overlap_removed": len(overlaps),
            "unique_inputs": len(set(input_ids)), "unique_outputs": len(set(output_ids))}
        if any(counts.get(k) != v for k, v in expected_counts.items()):
            raise ValueError("Sample flow node counts disagree with its recorded inputs/outputs")
        if set(output_ids) - set(input_ids):
            raise ValueError("Sample flow node output outside its input")
        # Node linkage and input order are part of the deterministic execution
        # trace: a node consumes its parents' recorded outputs in whose order
        # they were produced. QualityGate canonicalizes the root by data ID;
        # storage/shard restoration order is not the executed root order.
        params = node.get("params") or {}
        if node.get("params_hash") != digest(params):
            raise ValueError("Sample flow node parameters changed")
        segments = node.get("input_segments") or []
        if [row[0] for row in segments if isinstance(row, (list, tuple)) and len(row) == 2] != list(node.get("parents") or []):
            raise ValueError("Sample flow node parent segments changed")
        expected_inputs = []
        for segment in segments:
            if not isinstance(segment, (list, tuple)) or len(segment) != 2:
                raise ValueError("Sample flow input segment is malformed")
            parent, length = segment
            if parent == "pool":
                if (node_id != "eligible_pool" or node.get("operator") != "QualityGate"
                        or list(node.get("parents") or []) != ["pool"] or len(segments) != 1):
                    raise ValueError("Only the entry QualityGate may consume the root pool")
                parent_ids = sorted(view.data_ids)
            elif parent in outputs_by_node:
                parent_ids = outputs_by_node[parent]
            else:
                raise ValueError("Sample flow node references an unknown parent")
            if type(length) is not int or length < 0 or len(parent_ids) != length:
                raise ValueError("Sample flow input segment length changed")
            expected_inputs.extend(parent_ids)
        if list(input_ids) != expected_inputs:
            mismatch = next((i for i, (actual, expected) in enumerate(zip(input_ids, expected_inputs))
                             if actual != expected), min(len(input_ids), len(expected_inputs)))
            raise ValueError("Sample flow node input order or linkage changed"
                             f" (node={node_id}, position={mismatch})")
        expected_input_records = [record_ref(data_id) for data_id in input_ids]
        if node.get("input_records") != expected_input_records:
            raise ValueError("Sample flow input record identities changed")
        expected_output_records = [record_ref(data_id) for data_id in output_ids]
        if node.get("output_records") != expected_output_records:
            raise ValueError("Sample flow output record identities changed")
        excluded_ids = {row.get("data_id") for row in exclusions}
        overlap_ids = {row[0] for row in overlaps if isinstance(row, (list, tuple)) and len(row) >= 2}
        if not excluded_ids.issubset(set(input_ids)) or not overlap_ids.issubset(set(input_ids)):
            raise ValueError("Sample flow exclusion references an input outside the node")
        removed_ids = excluded_ids | overlap_ids
        for data_id in input_ids:
            if data_id not in output_set and data_id not in removed_ids:
                raise ValueError("Sample flow omitted a local exclusion reason")
        expected_metric_ids = sorted(set(input_ids) | set(output_ids))
        expected_metrics = [metric_cell(data_id) for data_id in expected_metric_ids]
        actual_metrics = node.get("metrics") or []
        if ([cell.get("data_id") for cell in actual_metrics] != expected_metric_ids
                or [digest(cell) for cell in actual_metrics]
                != [digest(cell) for cell in expected_metrics]):
            raise ValueError("Sample flow metric version/value changed")
        outputs_by_node[node_id] = list(output_ids)
    if not flow["nodes"] or flow["nodes"][-1].get("operator") != "BudgetPack":
        raise ValueError("Sample flow lacks a final BudgetPack node")
    if list(flow["nodes"][-1].get("output_ids") or []) != list(batch.selection_order):
        raise ValueError("Sample flow final packing order differs from the manifest")
    events = sample_events(flow)
    if set(events) != pool_ids:
        raise ValueError("Sample flow does not cover every entry-pool record")
    final_ids = [key for key, rows in events.items()
                 if any(row.get("operator") == "BudgetPack" and row.get("output") for row in rows)]
    if set(final_ids) != set(batch.training_order) or len(final_ids) != len(batch.training_order):
        raise ValueError("Sample flow final selection differs from the manifest order")
    for key, rows in events.items():
        if not rows:
            raise ValueError("Sample flow contains an unvisited sample record")
        for row in rows:
            if not row.get("output") and not row.get("exclusion"):
                raise ValueError("Sample flow passes or excludes without local reason")
            if row.get("output") and not (1 <= int(row.get("output_position") or 0)):
                raise ValueError("Passed sample lacks output order")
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
            "input_segments": node.get("input_segments"),
            "input_order": node["input_ids"][offset:offset + limit],
            "output_order": node["output_ids"][offset:offset + limit],
            "input_ids": node["input_ids"][offset:offset + limit],
            "output_ids": node["output_ids"][offset:offset + limit],
            "exclusions": node["exclusions"][offset:offset + limit],
            "params": node["params"],
            "params_hash": node.get("params_hash"),
            "decisions": {k: v[offset:offset + limit] if isinstance(v, (tuple, list)) else v
                          for k, v in node["details"].items()},
        }

    def exclusions(self, node_id=None):
        nodes = [self.nodes[node_id]] if node_id else self.flow["nodes"]
        result = {}
        for node in nodes:
            for key, lost, owner in node.get("details", {}).get("overlaps", ()):
                result.setdefault("OVERLAP_OTHER_BRANCH", []).append({
                    "node_id": node["node_id"], "data_id": key, "source": lost, "detail": owner})
            for row in node["exclusions"]:
                result.setdefault(row["reason"], []).append({
                    "node_id": node["node_id"], "data_id": row["data_id"], "detail": row["detail"],
                })
        return {key: {"count": len(value), "examples": value[:20]}
                for key, value in sorted(result.items())}

    def sample_path(self, data_id):
        path = sample_events(self.flow, {data_id}).get(data_id, [])
        order = list(self.flow.get("final_order") or ())
        return {"data_id": data_id, "path": path,
                "final": data_id in set(order),
                "training_position": (order.index(data_id) + 1 if data_id in order else None),
                "flow_id": self.flow.get("flow_id"),
                "outer_round": (self.flow.get("header") or {}).get("outer_round"),
                "inner_attempt": (self.flow.get("header") or {}).get("inner_attempt")}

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
