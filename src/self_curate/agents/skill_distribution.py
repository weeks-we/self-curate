"""Checked read-only aggregate skill distributions from existing in-memory views.

This module never scores, refreshes, persists an operator index or reads a
record file.  It projects already-loaded ``TrajectoryRecord`` objects and a
frozen ``MetricSnapshot`` (built by ``build_snapshot`` when not supplied) into
per-skill aggregates.  Multi-label denominators overlap and are never summed
into a pool total.  Missing values stay missing and are never filled with zero.
"""
from __future__ import annotations

import math

from self_curate.contracts import digest
from self_curate.data.view import MetricView
from self_curate.signals.metric_snapshot import (
    MetricEntry,
    MetricSnapshot,
    build_snapshot,
    definition_hash as spec_definition_hash,
    metric_key,
    validate_snapshot,
)

METRICS = ("nll", "entropy")
SCOPES = ("assistant", "skill_evidence")
PROBES = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50),
          ("p75", 0.75), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99))
SUMMARY_SCHEMA = "skill-distribution-summary-v1"
QUANTILE_METHOD = "linear_interpolation_position_(n-1)*p_float64"
TIE_DEFINITION = ("count of observed values exactly equal (float64) to the "
                  "computed quantile value; interpolation between distinct "
                  "values yields 0")
FRESHNESS_RULE = ("stale means the value was produced by another model hash, "
                  "another SignalSpec hash, or before the current round; stale "
                  "values remain visible but never count as fresh")
SMALL_SAMPLE_RULE = ("n_valid=0 => all_missing/no_eligible_rows; n_valid=1 => "
                     "single_value with repeated value; 1<n_valid<5 => "
                     "small_sample; quantiles are never imputed")
DENOMINATOR_RULE = ("multi-label skill denominators may overlap; each skill "
                    "row counts the current legal eligible pool members carrying "
                    "that skill; leaders are not summed; missing is not zero")


def _finite(value):
    return (type(value) in (int, float) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _unit(spec):
    if spec is None:
        return "unknown"
    reduction = spec.get("reduction") if isinstance(spec, dict) else getattr(spec, "reduction", None)
    log_base = spec.get("log_base") if isinstance(spec, dict) else getattr(spec, "log_base", None)
    base = "nats" if log_base in (None, "e") else "bits" if log_base == "2" else str(log_base)
    suffix = "per_token" if reduction == "token_mean" else "sum" if reduction == "token_sum" else str(reduction)
    return f"{base}_{suffix}"


def quantiles(values):
    """Deterministic sorted-input quantiles with explicit ties and small-n rules."""
    vals = sorted(float(v) for v in values if _finite(v))
    n = len(vals)
    if n == 0:
        return None, {}, {"n_valid": 0, "small_sample": False}
    result = {}
    ties = {}
    for name, p in PROBES:
        if n == 1:
            q = vals[0]
        else:
            pos = (n - 1) * p
            lo, hi = int(math.floor(pos)), int(math.ceil(pos))
            if lo == hi:
                q = vals[lo]
            else:
                left, right = vals[lo], vals[hi]
                q = left if left == right else left + (right - left) * (pos - lo)
        # Normalize -0.0 to 0.0 without changing numeric values.
        q = 0.0 if q == 0 else q
        result[name] = q
        ties[name] = sum(1 for v in vals if v == q)
    return result, ties, {"n_valid": n, "small_sample": n < 5}


def _spec_dict(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return None


def _collect_specs(records, current_model_hash, explicit=None):
    """Return canonical SignalSpec dictionaries for configured scope/metric pairs."""
    found = {}
    if explicit:
        candidates = explicit if isinstance(explicit, list) else list(explicit.values())
        for item in candidates:
            spec = _spec_dict(item)
            if not spec:
                continue
            scope = spec.get("scope")
            skill = spec.get("skill")
            key = (scope, skill)
            spec_hash = spec.get("spec_hash") or digest(spec)
            score = (1 if spec.get("model_hash") == current_model_hash else 0,
                     1 if spec.get("scope") == "assistant" else 0,
                     str(spec_hash))
            if key not in found or score > found[key][0]:
                found[key] = (score, spec, spec_hash)
    for record in records:
        for signal in getattr(record, "signals", ()) or ():
            spec = _spec_dict(signal.spec)
            if not spec:
                continue
            if spec.get("scope") == "skill_evidence":
                keys = [("skill_evidence", spec.get("skill"))]
            else:
                keys = [("assistant", None)]
            model_hash = getattr(getattr(signal, "model_ref", None), "model_hash", None)
            spec_hash = spec.get("spec_hash") or digest(
                {k: v for k, v in spec.items() if k != "spec_hash"})
            for key in keys:
                score = (1 if model_hash == current_model_hash else 0,
                         -int(spec.get("scope") == "assistant"), str(spec_hash))
                if key not in found or score > found[key][0]:
                    found[key] = (score, spec, spec_hash)
    return {key: {"spec": value[1], "spec_hash": value[2]}
            for key, value in found.items()}


def _skill_labels(records):
    view = MetricView(tuple(records))
    if not view.data_ids:
        return view, {record.data_id: frozenset() for record in records}
    rows = view.static_batch(list(view.data_ids), ("skills",)).column("skills")
    labels = {data_id: frozenset(values or ())
              for data_id, values in zip(view.data_ids, rows)}
    return view, labels


def _validate_snapshot_subset(snapshot, records):
    """Validate a current legal-pool subset against a frozen superset snapshot.

    The frozen snapshot may still carry rows that left the legal pool as
    exposed candidates.  Rows are aggregated only for the supplied current
    records, while identity stays bound to the original snapshot hash.
    """
    by_id = {r.data_id: r for r in records}
    missing = sorted(set(by_id) - set(snapshot.mapping))
    if missing:
        raise ValueError("Current legal pool is missing from bound snapshot: " + str(missing[:5]))
    for i, record in by_id.items():
        for metric, entry in snapshot.mapping[i].items():
            if entry.content_hash != record.content_hash:
                raise ValueError(f"Content changed for {i}/{metric}")
            if entry.tokenization_hash != digest(record.tokenization.to_dict()):
                raise ValueError(f"Tokenization changed for {i}/{metric}")
    return True


def build_skill_distribution_summary(records, *, current_model_hash, round_index,
                                     skill_catalog, snapshot=None,
                                     snapshot_ref=None, program_hash="",
                                     exposure_hash="", signal_specs=None,
                                     allow_snapshot_superset=False):
    """Build one immutable aggregate summary from already-loaded records.

    ``records`` is the current legal eligible pool.  When ``snapshot`` is
    omitted a new ``MetricSnapshot`` is constructed in memory from the records
    (no inference).  A supplied snapshot must bind these records by
    content/tokenization identity; ``allow_snapshot_superset=True`` permits a
    frozen snapshot that still contains already-exposed rows outside the
    current legal pool, while aggregating only the supplied current records.
    """
    records = tuple(records)
    skills = tuple(skill_catalog)
    if not isinstance(current_model_hash, str) or not current_model_hash:
        raise ValueError("Skill distribution requires a bound current model hash")
    if type(round_index) is not int or round_index < 1:
        raise ValueError("Skill distribution requires a positive integer round")
    if not skills or any(not isinstance(s, str) or not s for s in skills):
        raise ValueError("Skill distribution requires a nonempty skill catalog")
    if len(set(skills)) != len(skills):
        raise ValueError("Skill distribution catalog contains duplicates")
    if snapshot is None:
        snapshot = build_snapshot(
            records, round_index=round_index, model_hash=current_model_hash,
            program_hash=program_hash or digest(sorted(r.data_id for r in records)),
            exposure_hash=exposure_hash or digest(
                sorted((r.data_id, r.content_hash) for r in records)))
    else:
        if not isinstance(snapshot, MetricSnapshot):
            raise ValueError("Skill distribution snapshot must be a MetricSnapshot")
        if allow_snapshot_superset:
            _validate_snapshot_subset(snapshot, records)
        else:
            validate_snapshot(snapshot, records)
    view, labels = _skill_labels(records)
    specs = _collect_specs(records, current_model_hash, explicit=signal_specs)
    pool_hash = digest(sorted((r.data_id, r.content_hash, digest(r.tokenization.to_dict()))
                              for r in records))
    source_index = {}
    source_order = []

    def source_id(entry, *, scope, skill, metric, spec):
        cleanup_entry(entry)
        spec = spec or {}
        key = (entry.model_hash, entry.produced_round, entry.spec_hash,
               entry.definition_hash, scope,
               skill if scope == "skill_evidence" else None)
        if key not in source_index:
            sid = "src" + str(len(source_order) + 1)
            source_index[key] = sid
            source_order.append(sid)
            source_meta[sid] = {
                "id": sid,
                "model_hash": entry.model_hash,
                "produced_round": entry.produced_round,
                "spec_hash": entry.spec_hash,
                "definition_hash": entry.definition_hash,
                "scope": scope,
                "skill": skill if scope == "skill_evidence" else None,
                "unit": _unit(spec),
                "stale": False,
            }
        return source_index[key]

    source_meta = {}
    rows = []
    for skill in skills:
        members = [record for record in records if skill in labels.get(record.data_id, ())]
        n_total = len(members)
        for scope in SCOPES:
            for metric in METRICS:
                spec_entry = specs.get((scope, skill if scope == "skill_evidence" else None))
                spec = spec_entry["spec"] if spec_entry else None
                expected_spec_hash = spec_entry["spec_hash"] if spec_entry else None
                expected_def_hash = (spec_definition_hash(_to_spec(spec))
                                     if spec is not None else None)
                unit = _unit(spec)
                key = (metric if scope == "assistant"
                       else f"{metric}@skill_evidence:{skill}")
                if snapshot is not None and expected_spec_hash is not None:
                    # A bound mixed snapshot may contain cells produced by the
                    # current model/round under a different computation
                    # identity than the explicit default spec.  Derive the
                    # current producer spec only from cells that actually match
                    # this model/round/definition; other producer identities
                    # remain stale rather than being hidden.
                    current_specs = []
                    for record in members:
                        entry = snapshot.mapping.get(record.data_id, {}).get(key)
                        if (entry is not None
                                and _finite(getattr(entry, "value", None))
                                and entry.definition_hash == expected_def_hash
                                and entry.model_hash == current_model_hash
                                and entry.produced_round == round_index):
                            current_specs.append(entry.spec_hash)
                    if current_specs:
                        counts = {}
                        for value in current_specs:
                            counts[value] = counts.get(value, 0) + 1
                        expected_spec_hash = sorted(
                            counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
                values, sources = [], {}
                n_missing = n_stale = 0
                missing_reasons = {}
                for record in members:
                    entry = snapshot.mapping.get(record.data_id, {}).get(key)
                    if entry is None:
                        n_missing += 1
                        missing_reasons["MISSING_IN_SNAPSHOT"] = missing_reasons.get(
                            "MISSING_IN_SNAPSHOT", 0) + 1
                        continue
                    if not _finite(getattr(entry, "value", None)):
                        n_missing += 1
                        missing_reasons["NONFINITE"] = missing_reasons.get("NONFINITE", 0) + 1
                        continue
                    if expected_def_hash is not None and entry.definition_hash != expected_def_hash:
                        n_missing += 1
                        missing_reasons["SPEC_DEFINITION_MISMATCH"] = missing_reasons.get(
                            "SPEC_DEFINITION_MISMATCH", 0) + 1
                        continue
                    if expected_spec_hash is not None and entry.spec_hash != expected_spec_hash:
                        # Same definition under another computation identity is
                        # stale but still a real observed value, not zero.
                        pass
                    stale = bool(
                        entry.model_hash != current_model_hash
                        or entry.spec_hash != expected_spec_hash and expected_spec_hash is not None
                        or entry.produced_round != round_index)
                    sid = source_id(entry, scope=scope, skill=skill, metric=metric, spec=spec)
                    values.append(float(entry.value))
                    n_stale += int(stale)
                    row_source = sources.setdefault(sid, {"source_id": sid, "count": 0,
                                                          "stale_count": 0})
                    row_source["count"] += 1
                    row_source["stale_count"] += int(stale)
                    if stale:
                        source_meta[sid]["stale"] = True
                q, ties, qinfo = quantiles(values)
                n_valid = qinfo["n_valid"]
                n_fresh = max(0, n_valid - n_stale)
                if n_valid == 0:
                    freshness = "missing"
                elif n_stale == 0:
                    freshness = "fresh"
                elif n_stale == n_valid:
                    freshness = "historical_only"
                else:
                    freshness = "mixed"
                if n_total == 0:
                    availability, reason = "no_eligible_rows", "NO_ELIGIBLE_ROWS"
                elif n_valid == 0:
                    availability, reason = "all_missing", "NO_VALID_VALUES"
                elif n_valid == 1:
                    availability, reason = "single_value", "SINGLE_VALID_VALUE"
                elif n_valid < 5:
                    availability, reason = "small_sample", "SMALL_SAMPLE_LT_5"
                else:
                    availability, reason = "available", None
                rows.append({
                    "skill": skill,
                    "metric": metric,
                    "scope": scope,
                    "unit": unit,
                    "n_total": n_total,
                    "n_valid": n_valid,
                    "n_missing": n_missing,
                    "n_stale": n_stale,
                    "n_fresh": n_fresh,
                    "freshness": freshness,
                    "stale_share": (n_stale / n_valid) if n_valid else None,
                    "availability": availability,
                    "reason": reason,
                    "quantiles": q,
                    "ties": ties,
                    "min": min(values) if values else None,
                    "max": max(values) if values else None,
                    "source_counts": {k: {"count": sources[k]["count"],
                                          "stale_count": sources[k]["stale_count"]}
                                      for k in sorted(sources)},
                    **({"missing_reasons": missing_reasons} if missing_reasons else {}),
                })
    valid_rows = [row for row in rows if row["n_valid"] > 0]
    if not valid_rows:
        summary_freshness = "missing"
    elif all(row["n_stale"] == 0 for row in valid_rows):
        summary_freshness = "fresh"
    elif all(row["n_stale"] == row["n_valid"] for row in valid_rows):
        summary_freshness = "historical_only"
    else:
        summary_freshness = "mixed"
    return {
        "status": "ok",
        "schema": SUMMARY_SCHEMA,
        "snapshot_ref": snapshot_ref,
        "snapshot_hash": snapshot.snapshot_hash,
        "current_model_hash": current_model_hash,
        "round": round_index,
        "pool_hash": pool_hash,
        "skill_catalog": list(skills),
        "freshness": summary_freshness,
        "quantile_method": QUANTILE_METHOD,
        "tie_definition": TIE_DEFINITION,
        "small_sample_rule": SMALL_SAMPLE_RULE,
        "denominator_rule": DENOMINATOR_RULE,
        "freshness_rule": FRESHNESS_RULE,
        "sources": [source_meta[k] for k in source_order],
        "rows": rows,
    }


def cleanup_entry(entry):
    if not isinstance(entry, MetricEntry):
        raise ValueError("Skill distribution requires traced MetricEntry values")


def _to_spec(spec):
    if spec is None:
        return None
    from self_curate.contracts import SignalSpec
    return SignalSpec(
        scope=spec["scope"], reduction=spec["reduction"], log_base=spec["log_base"],
        computation_id=spec.get("computation_id") or "unknown",
        computation_hash=spec.get("computation_hash") or "0" * 64,
        skill=spec.get("skill"),
    )


def project_summary(summary, *, skill_ids=None, metric=None, scope=None,
                    include_quantiles=True, include_sources=True, include_specs=True):
    """Return a derived summary with requested slice/presentation only.

    The source summary is already bound to the current in-memory snapshot and
    legal pool.  Filtering never rescans records and never fabricates a row.
    """
    if not isinstance(summary, dict) or summary.get("schema") != SUMMARY_SCHEMA:
        raise ValueError("Invalid skill distribution summary")
    if skill_ids is not None:
        if (not isinstance(skill_ids, list) or not skill_ids
                or any(not isinstance(s, str) or not s for s in skill_ids)
                or len(set(skill_ids)) != len(skill_ids)):
            raise ValueError("skill_ids must be a nonempty list of unique skill IDs")
        unknown = sorted(set(skill_ids) - set(summary["skill_catalog"]))
        if unknown:
            raise ValueError("skill_ids outside bound skill catalog: " + str(unknown))
    if metric is not None and metric not in METRICS:
        raise ValueError("metric must be nll or entropy or null")
    if scope is not None and scope not in SCOPES:
        raise ValueError("scope must be assistant or skill_evidence or null")
    allowed = set(skill_ids) if skill_ids is not None else None
    rows = []
    for row in summary["rows"]:
        if allowed is not None and row["skill"] not in allowed:
            continue
        if metric is not None and row["metric"] != metric:
            continue
        if scope is not None and row["scope"] != scope:
            continue
        item = {
            "skill": row["skill"], "metric": row["metric"], "scope": row["scope"],
            "unit": row["unit"], "n_total": row["n_total"],
            "n_valid": row["n_valid"], "n_missing": row["n_missing"],
            "n_stale": row["n_stale"],
            **({k: row[k] for k in ("n_fresh", "freshness") if k in row}),
            "stale_share": row["stale_share"],
            "availability": row["availability"], "reason": row["reason"],
        }
        if include_quantiles:
            item["quantiles"] = row["quantiles"]
            item["ties"] = row["ties"]
        if include_sources:
            item["source_counts"] = row.get("source_counts", {})
            if row.get("missing_reasons"):
                item["missing_reasons"] = row["missing_reasons"]
        if include_specs:
            item["min"], item["max"] = row["min"], row["max"]
        rows.append(item)
    result = {k: v for k, v in summary.items() if k != "rows"}
    if include_sources:
        used = {sid for row in rows for sid in (row.get("source_counts") or {})}
        result["sources"] = [src for src in (summary.get("sources") or [])
                             if src.get("id") in used]
    else:
        result.pop("sources", None)
    result["rows"] = rows
    result["projection"] = {
        "skill_ids": list(skill_ids) if skill_ids is not None else None,
        "metric": metric, "scope": scope,
        "include_quantiles": bool(include_quantiles),
        "include_sources": bool(include_sources),
        "include_specs": bool(include_specs),
    }
    return result


def validate_skill_distribution_row(row):
    """Strict producer-schema validation for one aggregate row."""
    if not isinstance(row, dict) or not row:
        raise ValueError("skill_distribution_summary row must be a nonempty object")
    for key in ("skill", "metric", "scope", "unit", "availability"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"skill_distribution_summary row lacks {key}")
    if row["metric"] not in METRICS or row["scope"] not in SCOPES:
        raise ValueError("skill_distribution_summary row has invalid metric/scope")
    for key in ("n_total", "n_valid", "n_missing", "n_stale"):
        value = row.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"skill_distribution_summary.{key} must be nonnegative integer")
    if row["n_valid"] + row["n_missing"] != row["n_total"]:
        raise ValueError("skill distribution valid+missing must equal n_total")
    if row["n_stale"] > row["n_valid"]:
        raise ValueError("skill distribution stale exceeds valid")
    if "n_fresh" in row and (type(row["n_fresh"]) is not int
                             or row["n_fresh"] != row["n_valid"] - row["n_stale"]):
        raise ValueError("skill distribution n_fresh disagrees with n_valid-n_stale")
    if "freshness" in row:
        expected_fresh = ("missing" if row["n_valid"] == 0 else
                          "fresh" if row["n_stale"] == 0 else
                          "historical_only" if row["n_stale"] == row["n_valid"] else
                          "mixed")
        if row["freshness"] != expected_fresh:
            raise ValueError("skill distribution freshness classification disagrees")
        if row["availability"] == "available" and expected_fresh == "historical_only":
            # Availability describes valid historical rows; it never asserts freshness.
            pass
    share = row.get("stale_share")
    if row["n_valid"] == 0:
        if share is not None:
            raise ValueError("stale_share must be null when n_valid=0")
    else:
        if not _finite(share) or not 0.0 <= float(share) <= 1.0:
            raise ValueError("stale_share must be finite 0..1")
        if not math.isclose(float(share), row["n_stale"] / row["n_valid"],
                            rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("stale_share disagrees with n_stale/n_valid")
    availability = row["availability"]
    if availability not in ("available", "single_value", "small_sample",
                            "all_missing", "no_eligible_rows"):
        raise ValueError("unsupported distribution availability status")
    if row["availability"] == "all_missing" and row["n_valid"] != 0:
        raise ValueError("all_missing row has valid values")
    if row["availability"] == "no_eligible_rows" and row["n_total"] != 0:
        raise ValueError("no_eligible_rows row has denominator")
    if row["availability"] == "single_value" and row["n_valid"] != 1:
        raise ValueError("single_value row must have exactly one valid value")
    if row["availability"] == "small_sample" and not (1 < row["n_valid"] < 5):
        raise ValueError("small_sample row has wrong valid count")
    q = row.get("quantiles")
    if row["n_valid"] == 0:
        if q is not None:
            raise ValueError("missing distribution must have null quantiles")
        if row.get("min") is not None or row.get("max") is not None:
            raise ValueError("missing distribution must have null min/max")
    else:
        if not isinstance(q, dict) or set(q) != {name for name, _ in PROBES}:
            raise ValueError("valid distribution requires complete quantiles")
        for name, value in q.items():
            if not _finite(value):
                raise ValueError(f"quantile {name} must be finite")
        if any(q["p10"] > q["p25"] or q["p25"] > q["p50"] or q["p50"] > q["p75"]
               or q["p75"] > q["p90"] or q["p90"] > q["p95"] or q["p95"] > q["p99"]
               for _ in (0,)):
            raise ValueError("quantiles must be nondecreasing")
        if not (_finite(row.get("min")) and _finite(row.get("max"))
                and row["min"] <= q["p10"] and q["p99"] <= row["max"]):
            raise ValueError("quantiles must lie within observed min/max")
        if row["n_valid"] == 1 and any(float(v) != float(row["min"]) for v in q.values()):
            raise ValueError("single_value quantiles must equal the observed value")
        ties = row.get("ties")
        if not isinstance(ties, dict) or set(ties) != {name for name, _ in PROBES}:
            raise ValueError("valid distribution requires tie counts")
        for name, count in ties.items():
            if type(count) is not int or count < 0 or count > row["n_valid"]:
                raise ValueError("invalid quantile tie count")
            if count and not any(math.isclose(float(v), float(q[name]),
                                               rel_tol=1e-12, abs_tol=1e-12)
                                 for v in (row["min"], row["max"], q[name])):
                raise ValueError("tie count must match the computed quantile")
    for key in ("source_ids", "source_counts", "missing_reasons", "signal_spec_hash",
                "reduction", "log_base", "min", "max", "reason", "ties", "quantiles"):
        pass
    if "source_counts" in row:
        srcs = row["source_counts"]
        if not isinstance(srcs, dict):
            raise ValueError("source_counts must be an object")
        total = 0
        for sid, item in srcs.items():
            if not isinstance(sid, str) or not sid or not isinstance(item, dict):
                raise ValueError("source_counts entry is malformed")
            if type(item.get("count")) is not int or item["count"] < 0:
                raise ValueError("source_counts count must be nonnegative integer")
            if type(item.get("stale_count")) is not int or item["stale_count"] < 0 \
                    or item["stale_count"] > item["count"]:
                raise ValueError("source_counts stale_count is invalid")
            total += item["count"]
        if total != row["n_valid"]:
            raise ValueError("row source_counts disagree with n_valid")
    return row


def validate_skill_distribution_result(result):
    """Validate top-level binding and every returned row."""
    if not isinstance(result, dict) or result.get("status") != "ok":
        raise ValueError("skill_distribution_summary result must be status=ok")
    if result.get("schema") != SUMMARY_SCHEMA:
        raise ValueError("skill_distribution_summary schema mismatch")
    for key in ("snapshot_hash", "current_model_hash", "pool_hash", "quantile_method"):
        if not isinstance(result.get(key), str) or not result[key]:
            raise ValueError(f"skill_distribution_summary lacks {key}")
    if result.get("snapshot_ref") is not None and (
            not isinstance(result.get("snapshot_ref"), str) or not result["snapshot_ref"]):
        raise ValueError("skill_distribution_summary.snapshot_ref must be text or null")
    if type(result.get("round")) is not int or result["round"] < 1:
        raise ValueError("skill_distribution_summary.round must be positive integer")
    if "freshness" in result and result["freshness"] not in (
            "fresh", "mixed", "historical_only", "missing"):
        raise ValueError("skill_distribution_summary freshness is invalid")
    rows = result.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("skill_distribution_summary returned no rows")
    seen = set()
    for row in rows:
        validate_skill_distribution_row(row)
        key = (row["skill"], row["metric"], row["scope"])
        if key in seen:
            raise ValueError("skill_distribution_summary returned duplicate row")
        seen.add(key)
    if result.get("has_more"):
        if not isinstance(result.get("next_cursor"), str) or not result["next_cursor"]:
            raise ValueError("skill_distribution_summary incomplete page lacks cursor")
    return result
