"""Versioned dynamic data-value experiment (Qwen3-4B + Coding, 8 branches).

User-confirmed design (2026-11-06 extension and 2026-12-30 v2):
* parents are the actual accepted M2 and M3 ModelRefs of the SAME formal full
  framework run (full-SFT, no LoRA) and are read-only;
* one frozen eligible Coding TRAIN pool, excluding dev/final-test/family
  collisions and prior training exposure of both parents when verifiable;
* delta = assistant-token-mean NLL(M3) - NLL(M2) with identical tokenizer,
  template, mask and precision;
* K = floor(0.05 * N) for nll_down / nll_up / stable / random(seed42); down,
  up and stable are mutually exclusive, random is independent and may overlap;
* 4 groups x 2 parents = 8 independent fresh-optimizer SFT branches trained on
  the same manifest/order for both parents, never chained or promoted.

This module is deliberately independent of the formal framework state machine;
it reuses the ordinary backend training/evaluation interface and exposes a
small CLI for new-OS-process CPU synthetic verification.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha, write

PLAN_SCHEMA = "exp002-dynamic-value-plan-v1"
SELECTION_SCHEMA = "exp002-dynamic-value-selection-v1"
BRANCH_SCHEMA = "exp002-dynamic-value-branch-state-v1"
RECEIPT_SCHEMA = "exp002-dynamic-value-branch-receipt-v1"
SUMMARY_SCHEMA = "exp002-dynamic-value-summary-v1"
GROUPS = ("nll_down", "nll_up", "stable", "random")
PARENTS = ("M2", "M3")
BENCHMARKS = ("livecodebench", "mbpp_plus", "bigcodebench")


class DynamicError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = details


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _canonical_hash(value):
    return digest(value)


def _model_ref_from_parent(parent):
    if not isinstance(parent, dict):
        raise DynamicError("missing_parent", "parent must be an object")
    ref = parent.get("model_ref") if isinstance(parent.get("model_ref"), dict) else parent
    required = ("base_model_id", "revision", "weights_hash", "tokenizer")
    missing = [k for k in required if not ref.get(k)]
    if missing:
        raise DynamicError("incomplete_model_ref", "parent ModelRef lacks fields", missing=missing)
    if ref.get("parameterization") not in (None, "full"):
        raise DynamicError("parent_not_full_sft", "parent must be full-SFT without LoRA",
                           parameterization=ref.get("parameterization"))
    if ref.get("adapter_hash") or parent.get("adapter_hash"):
        raise DynamicError("parent_has_lora_adapter", "formal full-SFT parent must not carry a LoRA adapter")
    return ref


def validate_parent_refs(m2, m3):
    """Validate the two actual accepted round-end refs from the same run."""
    r2, r3 = _model_ref_from_parent(m2), _model_ref_from_parent(m3)
    for label, parent in (("M2", m2), ("M3", m3)):
        if parent.get("accepted") is not True:
            raise DynamicError("parent_not_accepted", "parent must be an actual accepted ref", parent=label)
        if parent.get("role") not in (None, label):
            raise DynamicError("parent_role_mismatch", "parent role differs", parent=label)
    if not m2.get("run_id") or m2.get("run_id") != m3.get("run_id"):
        raise DynamicError("parent_run_mismatch", "M2 and M3 must come from the same formal run")
    if int(m2.get("round", 0)) != 2 or int(m3.get("round", 0)) != 3:
        raise DynamicError("parent_round_mismatch", "parents must be round 2 and round 3 end refs")
    for label, parent in (("M2", m2), ("M3", m3)):
        if not parent.get("round_receipt_hash") or not _valid_sha(str(parent["round_receipt_hash"])):
            raise DynamicError("parent_receipt_missing", "parent lacks accepted round receipt hash",
                               parent=label)
    if r2["weights_hash"] == r3["weights_hash"] or _canonical_hash(r2) == _canonical_hash(r3):
        raise DynamicError("degenerate_identical_parent_refs",
                           "M2 and M3 actual accepted ModelRefs are identical; dynamic design is degenerate",
                           model_hash=r2["weights_hash"])
    if r2.get("base_model_id") != r3.get("base_model_id") or r2.get("revision") != r3.get("revision"):
        raise DynamicError("parent_base_model_mismatch", "M2/M3 base model or revision differs")
    if r2.get("tokenizer") != r3.get("tokenizer"):
        raise DynamicError("parent_tokenizer_mismatch", "M2/M3 tokenizer identity differs")
    return {"M2": r2, "M3": r3}


def _fraction_decimal(value):
    if isinstance(value, dict):
        if value.get("unit") not in (None, "fraction"):
            raise DynamicError("invalid_fraction", "fraction unit must be fraction")
        value = value.get("value")
    if isinstance(value, bool) or value is None:
        raise DynamicError("invalid_fraction", "fraction missing/invalid", value=repr(value))
    try:
        dec = Decimal(str(value))
    except Exception as exc:
        raise DynamicError("invalid_fraction", "fraction not numeric", value=repr(value)) from exc
    if dec <= 0 or dec > 1:
        raise DynamicError("invalid_fraction", "fraction must be in (0,1]", value=str(value))
    return dec


def compute_k(n, fraction):
    dec = _fraction_decimal(fraction)
    k = int((Decimal(int(n)) * dec).to_integral_value(rounding=ROUND_FLOOR))
    if k < 1:
        raise DynamicError("empty_k", "floor(N*fraction) is zero", N=int(n), fraction=str(dec))
    return k


def _read_verified_receipt(path, expected_sha=None, *, label="receipt"):
    if not path:
        raise DynamicError("exposure_receipt_missing", f"{label} path missing")
    p = Path(str(path))
    if not p.is_file():
        raise DynamicError("exposure_receipt_missing", f"{label} file missing", path=str(p))
    if expected_sha is not None and sha(p) != expected_sha:
        raise DynamicError("exposure_receipt_tampered", f"{label} checksum differs", path=str(p))
    try:
        body = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DynamicError("exposure_receipt_invalid", f"{label} unreadable", path=str(p)) from exc
    if not isinstance(body, dict) or not isinstance(body.get("ids"), list):
        raise DynamicError("exposure_receipt_invalid", f"{label} lacks IDs list", path=str(p))
    return p, body


def _pool_prepare(plan):
    rows = plan.get("pool_rows")
    if not isinstance(rows, list) or not rows:
        raise DynamicError("pool_missing", "plan needs frozen pool_rows")
    identity = plan.get("signal_identity") or {}
    for key in ("tokenizer_hash", "template_hash", "mask_version", "precision"):
        if not identity.get(key):
            raise DynamicError("signal_identity_incomplete", "signal identity field missing", field=key)
    excluded_dev_test_family = 0
    excluded_history = 0
    rejected = []
    seen = set()
    train_rows = []
    dev_test_ids = set(plan.get("dev_ids") or []) | set(plan.get("final_test_ids") or [])
    family_keys = set(plan.get("excluded_family_keys") or [])
    for row in rows:
        if not isinstance(row, dict) or not row.get("id"):
            raise DynamicError("pool_row_invalid", "pool row lacks id")
        rid = str(row["id"])
        if rid in seen:
            raise DynamicError("pool_duplicate_id", "pool rows repeat ID", id=rid)
        seen.add(rid)
        if row.get("split") != "train":
            excluded_dev_test_family += 1
            rejected.append({"id": rid, "reason": "not_train_split"})
            continue
        if rid in dev_test_ids:
            excluded_dev_test_family += 1
            rejected.append({"id": rid, "reason": "dev_or_final_test_id"})
            continue
        fam = row.get("family_hash") or row.get("question_hash")
        if fam and fam in family_keys:
            excluded_dev_test_family += 1
            rejected.append({"id": rid, "reason": "family_pollution"})
            continue
        if row.get("final_test") is True or row.get("dev") is True:
            excluded_dev_test_family += 1
            rejected.append({"id": rid, "reason": "dev_or_final_flag"})
            continue
        train_rows.append(row)
    # Exposure history of both parents must be verifiable; otherwise selection
    # is blocked explicitly rather than assuming unseen data.
    receipts = plan.get("exposure_receipts")
    history_verified = True
    seen_by_parent = set()
    history_gaps = []
    if not isinstance(receipts, list) or not receipts:
        history_verified = False
        history_gaps.append("parent_training_exposure_receipts_not_supplied")
    else:
        by_parent = {str(r.get("parent")): r for r in receipts if isinstance(r, dict)}
        for label in PARENTS:
            rec = by_parent.get(label)
            if rec is None:
                history_verified = False
                history_gaps.append(label + "_training_exposure_receipt_missing")
                continue
            try:
                _p, body = _read_verified_receipt(rec.get("receipt") or rec.get("path"),
                                                  rec.get("sha256"),
                                                  label=label + "_training_exposure")
                if body.get("parent") not in (None, label):
                    raise DynamicError("exposure_receipt_parent_mismatch",
                                       "exposure receipt belongs to another parent", parent=label)
                if body.get("complete") is not True:
                    raise DynamicError("exposure_receipt_incomplete",
                                       "exposure receipt is not complete", parent=label)
                seen_by_parent.update(str(x) for x in body.get("ids") or [])
            except DynamicError as exc:
                history_verified = False
                history_gaps.append(exc.code + ":" + label)
    eligible = []
    if history_verified:
        for row in train_rows:
            if str(row["id"]) in seen_by_parent:
                excluded_history += 1
                rejected.append({"id": str(row["id"]), "reason": "seen_by_parent_training_history"})
            else:
                eligible.append(row)
    else:
        eligible = []
    original_n = len(rows)
    prepared = {
        "schema": "exp002-dynamic-eligible-pool-v1",
        "original_rows": original_n,
        "train_rows_after_dev_test_family_exclusion": len(train_rows),
        "excluded_dev_final_family_count": excluded_dev_test_family,
        "excluded_parent_history_exposure_count": excluded_history,
        "eligible_rows": eligible,
        "eligible_rows_count": len(eligible),
        "eligible_ids": [str(r["id"]) for r in eligible],
        "eligible_ids_sha256": _canonical_hash([str(r["id"]) for r in eligible]) if eligible else None,
        "exposure_history_verified": history_verified,
        "exposure_history_gaps": history_gaps,
        "rejected_sample": rejected[:50],
        "rejected_count": len(rejected),
        "pretraining_seen_claim": "not_claimed; only this experiment's parent training history is verified",
        "exclusion_rule": "TRAIN only; dev/final-test/family excluded; IDs consumed by either parent's "
                          "own experiment training history excluded before fixing N/K",
    }
    return prepared


def validate_scores(plan, scores):
    """Validate signal scores against the frozen eligible pool and identity."""
    if not isinstance(scores, dict) or not scores:
        raise DynamicError("scores_missing", "scores mapping is required")
    identity = plan["signal_identity"]
    prepared = _pool_prepare(plan)
    if not prepared["exposure_history_verified"]:
        raise DynamicError("exposure_history_unverifiable",
                           "cannot verify common unseen parent history; selection blocked",
                           gaps=prepared["exposure_history_gaps"])
    eligible_ids = set(prepared["eligible_ids"])
    rows_by_id = {str(r["id"]): r for r in prepared["eligible_rows"]}
    unknown = sorted(set(map(str, scores)) - eligible_ids)
    if unknown:
        raise DynamicError("score_id_not_eligible",
                           "scores include rows outside the frozen TRAIN eligible pool",
                           sample=unknown[:5], count=len(unknown))
    accepted, excluded = [], []
    for sid in prepared["eligible_ids"]:
        row = rows_by_id[sid]
        value = scores.get(sid)
        if value is None:
            excluded.append({"id": sid, "reason": "missing_score"})
            continue
        if not isinstance(value, dict):
            raise DynamicError("invalid_score_record", "score record must be object", id=sid)
        if value.get("complete") is False or value.get("truncated") is True or row.get("truncated") is True:
            excluded.append({"id": sid, "reason": "truncated_or_incomplete_excluded_not_compared"})
            continue
        if value.get("mask_hash") != identity.get("mask_hash") and identity.get("mask_hash"):
            raise DynamicError("mask_hash_mismatch", "score mask differs from frozen supervision mask", id=sid)
        for field, key in (("tokenizer_hash", "tokenizer_hash"), ("template_hash", "template_hash"),
                           ("mask_version", "mask_version"), ("precision", "precision")):
            if value.get(field) != identity.get(key):
                raise DynamicError("signal_identity_mismatch",
                                   "score identity differs from frozen signal identity",
                                   id=sid, field=field, expected=identity.get(key), actual=value.get(field))
        m2_nll = value.get("nll_m2", value.get("m2_nll"))
        m3_nll = value.get("nll_m3", value.get("m3_nll"))
        if m2_nll is None or m3_nll is None:
            excluded.append({"id": sid, "reason": "missing_parent_nll"})
            continue
        for label, val in (("m2_nll", m2_nll), ("m3_nll", m3_nll)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise DynamicError("nonfinite_nll", "NLL must be finite numeric; zero-filling forbidden",
                                   id=sid, field=label, value=repr(val))
        tokens = value.get("assistant_tokens", row.get("assistant_tokens"))
        if type(tokens) is not int or tokens < 1:
            raise DynamicError("assistant_tokens_invalid", "assistant_tokens must be positive int", id=sid)
        if value.get("token_mean") is False:
            raise DynamicError("not_token_mean_nll", "signal must be assistant-token-mean NLL", id=sid)
        delta = float(m3_nll) - float(m2_nll)
        accepted.append({
            "id": sid, "row": row, "nll_m2": float(m2_nll), "nll_m3": float(m3_nll),
            "delta_nll": delta, "assistant_tokens": tokens,
            "length": int(value.get("length", row.get("length") or 0)),
            "skills": list(row.get("skills") or []),
            "source": row.get("source"),
        })
    return prepared, accepted, excluded


def _quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return float(values[0])
    pos = (len(values) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(values[lo])
    return float(values[lo] + (values[hi] - values[lo]) * (pos - lo))


def _group_stats(rows, all_rows):
    deltas = [r["delta_nll"] for r in rows]
    return {
        "count": len(rows),
        "delta_min": min(deltas) if deltas else None,
        "delta_max": max(deltas) if deltas else None,
        "delta_quantiles": {"p05": _quantile(deltas, 0.05), "p25": _quantile(deltas, 0.25),
                            "median": _quantile(deltas, 0.5), "p75": _quantile(deltas, 0.75),
                            "p95": _quantile(deltas, 0.95)},
        "nll_m2_mean": sum(r["nll_m2"] for r in rows) / len(rows) if rows else None,
        "nll_m3_mean": sum(r["nll_m3"] for r in rows) / len(rows) if rows else None,
        "delta_mean": sum(deltas) / len(rows) if rows else None,
        "assistant_tokens_total": sum(r["assistant_tokens"] for r in rows),
        "assistant_tokens_mean": (sum(r["assistant_tokens"] for r in rows) / len(rows)) if rows else None,
        "length_mean": (sum(r["length"] for r in rows) / len(rows)) if rows else None,
        "skills": _counts([s for r in rows for s in r["skills"]]),
        "sources": _counts([json.dumps(r["source"], sort_keys=True, ensure_ascii=False)
                            if isinstance(r["source"], dict) else str(r["source"]) for r in rows]),
    }


def _counts(values):
    out = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return out


def _overlap(a, b):
    sa, sb = set(a), set(b)
    inter = sa & sb
    union = sa | sb
    return {
        "intersection_count": len(inter),
        "intersection_ids_sample": sorted(inter)[:10],
        "jaccard": (len(inter) / len(union)) if union else None,
        "duplicate_membership": len(inter),
    }


def select_groups(plan, scores):
    """Deterministic four-group selection from frozen N/K and signal scores."""
    if plan.get("schema") != PLAN_SCHEMA:
        raise DynamicError("plan_schema", "unsupported dynamic value plan schema")
    if plan.get("status") not in ("executable_plan", "selected_plan"):
        raise DynamicError("plan_not_executable", "plan status is not executable",
                           status=plan.get("status"))
    fraction = plan.get("fraction_per_group", 0.05)
    if _fraction_decimal(fraction) != Decimal("0.05"):
        raise DynamicError("fraction_not_confirmed", "user-confirmed group fraction is 5%")
    parents = validate_parent_refs(plan["parents"]["M2"], plan["parents"]["M3"])
    prepared, scored, excluded = validate_scores(plan, scores)
    if not scored:
        raise DynamicError("no_scoreable_rows", "no common scoreable rows remain")
    N = len(scored)
    K = compute_k(N, fraction)
    if plan.get("global_k_override") is not None:
        if int(plan["global_k_override"]) != K:
            raise DynamicError("global_k_override_mismatch", "explicit K differs from floor(0.05N)",
                               explicit=plan["global_k_override"], computed=K)
    if plan.get("recomputed_common_N") not in (None, N) or plan.get("recomputed_common_K") not in (None, K):
        raise DynamicError("frozen_n_k_mismatch", "common scoreable N/K differs from frozen plan",
                           expected_N=plan.get("recomputed_common_N"), actual_N=N,
                           expected_K=plan.get("recomputed_common_K"), actual_K=K)
    ids_by = {r["id"]: r for r in scored}
    negatives = [r for r in scored if r["delta_nll"] < 0]
    positives = [r for r in scored if r["delta_nll"] > 0]
    if len(negatives) < K:
        raise DynamicError("insufficient_negative_delta_rows",
                           "nll_down needs K strictly negative deltas; no sign mixing or shrinking",
                           available=len(negatives), K=K)
    if len(positives) < K:
        raise DynamicError("insufficient_positive_delta_rows",
                           "nll_up needs K strictly positive deltas; no sign mixing or shrinking",
                           available=len(positives), K=K)
    down = sorted(negatives, key=lambda r: (r["delta_nll"], r["id"]))[:K]
    up = sorted(positives, key=lambda r: (-r["delta_nll"], r["id"]))[:K]
    used = {r["id"] for r in down} | {r["id"] for r in up}
    remaining = [r for r in scored if r["id"] not in used]
    if len(remaining) < K:
        raise DynamicError("insufficient_stable_rows",
                           "not enough rows remain for stable control after excluding up/down",
                           available=len(remaining), K=K)
    stable = sorted(remaining, key=lambda r: (abs(r["delta_nll"]), r["id"]))[:K]
    rng = random.Random(int(plan.get("random_seed", 42)))
    ordered_ids = sorted(ids_by)
    random_ids = rng.sample(ordered_ids, K)
    random_rows = [ids_by[i] for i in random_ids]
    groups = {
        "nll_down": down,
        "nll_up": up,
        "stable": stable,
        "random": random_rows,
    }
    groups_ids = {g: [r["id"] for r in rows] for g, rows in groups.items()}
    # Deterministic same order/IDs stored for both parents.
    for g in GROUPS:
        groups_ids[g] = list(groups_ids[g])
    stable_threshold = plan.get("stable_max_abs_delta")
    stable_max_abs = max((abs(r["delta_nll"]) for r in stable), default=0.0)
    near_zero_eps = float(plan.get("near_zero_epsilon", 1e-6))
    warnings = []
    if stable_threshold is not None and stable_max_abs > float(stable_threshold):
        warnings.append({
            "code": "stable_group_exceeds_fixed_threshold",
            "threshold": float(stable_threshold),
            "actual_max_abs_delta": stable_max_abs,
            "action": "reported, group size kept at K; no silent shrink or sign mixing",
        })
    deltas_all = [r["delta_nll"] for r in scored]
    near_zero_count = sum(1 for d in deltas_all if abs(d) <= near_zero_eps)
    tie_info = {}
    for g, rows in groups.items():
        if g == "random":
            continue
        key_values = [abs(r["delta_nll"]) if g == "stable" else r["delta_nll"] for r in rows]
        tie_info[g] = {
            "tie_break_rule": "sample ID lexicographic",
            "duplicate_delta_values": len(key_values) - len(set(key_values)),
        }
    overlaps = {}
    for a in GROUPS:
        for b in GROUPS:
            if a < b:
                overlap = _overlap(groups_ids[a], groups_ids[b])
                overlaps[a + "__" + b] = overlap
    random_overlap = {
        other: _overlap(groups_ids["random"], groups_ids[other])
        for other in ("nll_down", "nll_up", "stable")
    }
    selection = {
        "schema": SELECTION_SCHEMA,
        "plan_hash": plan.get("plan_hash"),
        "parent_refs": parents,
        "parent_refs_hash": _canonical_hash(parents),
        "signal_identity": copy.deepcopy(plan["signal_identity"]),
        "delta_definition": "delta = NLL_M3 - NLL_M2; assistant-token-mean NLL on identical mask/precision",
        "fraction_per_group": "0.05",
        "N_original_pool": prepared["original_rows"],
        "N_eligible_after_exclusions": prepared["eligible_rows_count"],
        "N_common_scoreable": N,
        "K": K,
        "floor_rule": "floor(N_common_scoreable * 0.05) re-fixed after scoreability exclusion",
        "pool_preparation": prepared,
        "scoreability_exclusions": excluded,
        "scoreability_exclusion_counts": _counts([e["reason"] for e in excluded]),
        "delta_stats": {
            "min": min(deltas_all), "max": max(deltas_all),
            "p05": _quantile(deltas_all, 0.05), "p25": _quantile(deltas_all, 0.25),
            "median": _quantile(deltas_all, 0.5), "p75": _quantile(deltas_all, 0.75),
            "p95": _quantile(deltas_all, 0.95),
            "near_zero_epsilon": near_zero_eps, "near_zero_count": near_zero_count,
            "negative_count": len(negatives), "positive_count": len(positives),
            "zero_count": sum(1 for d in deltas_all if d == 0.0),
            "ties": tie_info,
        },
        "groups": {
            g: {
                "ids": groups_ids[g], "count": len(groups_ids[g]),
                "selection_rule": {
                    "nll_down": "K most negative deltas; ID tie-break; strictly negative required",
                    "nll_up": "K most positive deltas; ID tie-break; strictly positive required",
                    "stable": "K smallest absolute deltas outside up/down; ID tie-break",
                    "random": "seed42 uniform sample of K from the same frozen pool; independent of other groups",
                }[g],
                "stats": _group_stats(groups[g], scored),
                **({"stable_max_abs_delta": stable_max_abs,
                    "stable_threshold": stable_threshold}
                   if g == "stable" else {}),
            } for g in GROUPS
        },
        "overlap_matrix": overlaps,
        "random_overlap": random_overlap,
        "random_group_policy": "independent draw from full pool; overlaps allowed and reported; "
                               "not resampled from residual pool",
        "warnings": warnings,
        "final_benchmark_used_in_selection": False,
        "selection_signal_only": True,
        "delta_is_evidence_limitation": "NLL change may reflect difficulty/length; grouping alone is not value evidence; "
                                        "post-training held-out benchmark gain is required",
        "matched_length_skill_sensitivity_interface": {
            "available": True, "auto_expanded": False,
            "note": "optional sensitivity analysis may stratify by length/skill later; not launched here",
        },
    }
    selection["selection_hash"] = _canonical_hash(
        {k: v for k, v in selection.items() if k != "selection_hash"})
    return selection


def make_branches(plan, selection):
    parents = selection["parent_refs"]
    training = plan.get("branch_training") or {}
    required = {"learning_rate": 5e-6, "epochs": 1, "global_batch_size": 32,
                "parameterization": "full", "optimizer": "fresh_adamw_same_recipe",
                "scheduler": "fresh_cosine_same_recipe", "seed": 42}
    for key, expected in required.items():
        if training.get(key) != expected:
            raise DynamicError("branch_training_not_confirmed",
                               "branch training protocol differs from user-confirmed recipe",
                               field=key, expected=expected, actual=training.get(key))
    if float(training["learning_rate"]) != 5e-6 or int(training["epochs"]) != 1:
        raise DynamicError("branch_training_not_confirmed", "LR5e-6 epochs1 required")
    branches = []
    for parent_label in PARENTS:
        p_ref = parents[parent_label]
        for group in GROUPS:
            ids = list(selection["groups"][group]["ids"])
            manifest_hash = _canonical_hash(ids)
            branch_id = parent_label + "__" + group
            branch = {
                "branch_id": branch_id,
                "parent_label": parent_label,
                "parent_model_ref": copy.deepcopy(p_ref),
                "parent_model_ref_hash": _canonical_hash(p_ref),
                "group": group,
                "manifest_ids": ids,
                "manifest_order": ids,
                "manifest_hash": manifest_hash,
                "order_hash": manifest_hash,
                "count": len(ids),
                "expected_tokens": selection["groups"][group]["stats"]["assistant_tokens_total"],
                "training": {
                    "learning_rate": 5e-6, "epochs": 1, "global_batch_size": 32,
                    "parameterization": "full", "optimizer": "fresh_adamw_same_recipe",
                    "scheduler": "fresh_cosine_same_recipe", "seed": 42,
                    "fresh_optimizer": True, "fresh_scheduler": True,
                    "initialized_from_parent_checkpoint": False,
                    "chained_from_previous_group": False,
                    "same_manifest_order_for_both_parents": True,
                    "promote_to_framework": False,
                    "parent_read_only": True,
                },
                "output_dir": str((Path(plan.get("output_root", "runs/exp002-dynamic-value")) /
                                   parent_label / group).resolve()),
                "state": "planned_not_run",
                "selection_hash": selection["selection_hash"],
            }
            branch["branch_identity"] = _canonical_hash({
                "schema": "exp002-dynamic-branch-identity-v1",
                **{k: v for k, v in branch.items() if k != "branch_identity"},
            })
            branches.append(branch)
    # Cross-parent manifest equality (same IDs/order for same group).
    for group in GROUPS:
        same = {b["parent_label"]: (b["manifest_ids"], b["manifest_hash"])
                for b in branches if b["group"] == group}
        if len({(tuple(v[0]), v[1]) for v in same.values()}) != 1:
            raise DynamicError("cross_parent_manifest_mismatch",
                               "same group manifest differs between parents", group=group)
    if len(branches) != 8 or len({b["branch_id"] for b in branches}) != 8:
        raise DynamicError("branch_count_invalid", "dynamic design requires exactly 8 independent branches")
    return branches


def build_plan(spec, *, output=None):
    """Build an executable plan from an explicit site/synthetic spec."""
    if not isinstance(spec, dict):
        raise DynamicError("spec_invalid", "plan spec must be object")
    required = {"model": "qwen3_4b", "dataset": "coding_opencodeinstruct"}
    for key, expected in required.items():
        if spec.get(key) != expected:
            raise DynamicError("scope_not_confirmed", "dynamic value scope is Qwen3-4B + Coding",
                               field=key, expected=expected, actual=spec.get(key))
    if spec.get("synthetic") is not True and spec.get("approved") is not True:
        raise DynamicError("plan_not_approved", "formal executable plan requires explicit approval")
    if spec.get("synthetic") is True and spec.get("approved") is True:
        raise DynamicError("synthetic_approved_conflict", "synthetic plan cannot be approved formal")
    parents = validate_parent_refs((spec.get("parents") or {}).get("M2"),
                                   (spec.get("parents") or {}).get("M3"))
    if not isinstance(spec.get("pool_rows"), list) or not spec["pool_rows"]:
        raise DynamicError("pool_missing", "spec needs pool_rows")
    identity = copy.deepcopy(spec.get("signal_identity") or {})
    for key in ("tokenizer_hash", "template_hash", "mask_version", "precision"):
        if not identity.get(key):
            raise DynamicError("signal_identity_incomplete", "signal identity field missing", field=key)
    plan = {
        "schema": PLAN_SCHEMA,
        "status": "executable_plan",
        "synthetic": bool(spec.get("synthetic")),
        "approved": bool(spec.get("approved")),
        "model": "qwen3_4b",
        "dataset": "coding_opencodeinstruct",
        "domain": "coding",
        "parents": {"M2": copy.deepcopy(spec["parents"]["M2"]),
                    "M3": copy.deepcopy(spec["parents"]["M3"])},
        "parent_source_policy": "same formal full framework run actual accepted round-end refs; full-SFT no LoRA",
        "signal_identity": identity,
        "delta_definition": "assistant_token_mean_NLL(M3) - assistant_token_mean_NLL(M2)",
        "fraction_per_group": "0.05",
        "random_seed": 42,
        "near_zero_epsilon": spec.get("near_zero_epsilon", 1e-6),
        "stable_max_abs_delta": spec.get("stable_max_abs_delta"),
        "global_k_override": spec.get("global_k_override"),
        "recomputed_common_N": spec.get("recomputed_common_N"),
        "recomputed_common_K": spec.get("recomputed_common_K"),
        "pool_rows": copy.deepcopy(spec["pool_rows"]),
        "dev_ids": list(spec.get("dev_ids") or []),
        "final_test_ids": list(spec.get("final_test_ids") or []),
        "excluded_family_keys": list(spec.get("excluded_family_keys") or []),
        "exposure_receipts": copy.deepcopy(spec.get("exposure_receipts") or []),
        "branch_training": {
            "learning_rate": 5e-6, "epochs": 1, "global_batch_size": 32,
            "parameterization": "full", "optimizer": "fresh_adamw_same_recipe",
            "scheduler": "fresh_cosine_same_recipe", "seed": 42,
            "world_size": int(spec.get("world_size", 4)),
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 32 // int(spec.get("world_size", 4)),
            "max_length": int(spec.get("max_length", 8192)),
            "supervision_policy": "last_assistant_only_v1",
            "weight_decay": 0.01, "warmup_ratio": 0.03,
            "lr_scheduler_type": "cosine", "max_grad_norm": 1.0,
        },
        "benchmarks": list(spec.get("benchmarks") or BENCHMARKS),
        "evaluation_protocol": {
            "reuse_parent_same_protocol": True,
            "missing_parent_eval": "run separate protocol-matched baseline evaluation; never fabricate",
            "final_test_isolated_from_selection": True,
            "single_seed_no_confidence_interval_claim": True,
            "domain_aggregation": "equal-weight across included Coding benchmarks; missing blocks avg",
        },
        "output_root": str(Path(spec.get("output_root", "runs/exp002-dynamic-value")).resolve()),
        "parent_evaluations": copy.deepcopy(spec.get("parent_evaluations") or {}),
        "runtime_path": spec.get("runtime_path"),
        "bindings_path": spec.get("bindings_path"),
        "signal_scores_path": spec.get("signal_scores_path"),
        "selection_hash": None,
        "branches": [],
    }
    plan["plan_hash"] = _canonical_hash({k: v for k, v in plan.items() if k != "plan_hash"})
    if output is not None:
        write(Path(output), plan)
    return plan


def load_plan(path_or_obj):
    plan = read(path_or_obj) if isinstance(path_or_obj, (str, Path)) else copy.deepcopy(path_or_obj)
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise DynamicError("plan_schema", "unsupported dynamic value plan")
    if plan.get("plan_hash") != _canonical_hash({k: v for k, v in plan.items() if k != "plan_hash"}):
        raise DynamicError("plan_tampered", "dynamic plan hash changed")
    return plan


def apply_selection(plan, selection):
    if selection.get("parent_refs_hash") != _canonical_hash(
            validate_parent_refs(plan["parents"]["M2"], plan["parents"]["M3"])):
        raise DynamicError("parent_selection_mismatch", "selection parent refs differ from plan")
    branches = make_branches(plan, selection)
    out = copy.deepcopy(plan)
    out["status"] = "selected_plan"
    out["selection"] = copy.deepcopy(selection)
    out["selection_hash"] = selection["selection_hash"]
    out["branches"] = branches
    out["plan_hash"] = _canonical_hash({k: v for k, v in out.items() if k != "plan_hash"})
    return out


def _branch_hash(branch):
    return _canonical_hash({
        "schema": "exp002-dynamic-branch-identity-v1",
        **{k: v for k, v in branch.items() if k != "branch_identity"},
    })


def _parent_path(branch):
    ref = branch["parent_model_ref"]
    return ref.get("checkpoint_path") or branch.get("parent_path")


def _verify_branch(plan, branch_id):
    selection = plan.get("selection")
    if not selection or selection.get("selection_hash") != plan.get("selection_hash"):
        raise DynamicError("selection_missing_or_tampered", "selected plan lacks matching selection")
    if _canonical_hash({k: v for k, v in selection.items() if k != "selection_hash"}) != selection["selection_hash"]:
        raise DynamicError("selection_hash_mismatch", "selection content changed")
    branch = next((b for b in plan.get("branches") or [] if b.get("branch_id") == branch_id), None)
    if branch is None:
        raise DynamicError("branch_missing", "unknown dynamic branch", branch_id=branch_id)
    if _branch_hash(branch) != branch.get("branch_identity"):
        raise DynamicError("branch_tampered", "branch identity/hash changed", branch_id=branch_id)
    if branch.get("manifest_hash") != _canonical_hash(branch["manifest_ids"]) or \
            branch.get("manifest_order") != branch["manifest_ids"]:
        raise DynamicError("manifest_order_tampered", "branch manifest IDs/order changed", branch_id=branch_id)
    for other in plan.get("branches") or []:
        if other["branch_id"] == branch_id:
            continue
        if other.get("output_dir") and Path(other["output_dir"]).resolve() == Path(branch["output_dir"]).resolve():
            raise DynamicError("branch_output_collision", "dynamic branch output paths collide")
    return selection, branch


def _initial_parent_model(branch):
    ref = branch["parent_model_ref"]
    return {
        "identity": ref["weights_hash"],
        "model_ref": copy.deepcopy(ref),
        "base_path": ref.get("checkpoint_path") or branch.get("parent_path"),
        "loader": "AutoModelForCausalLM",
        "parameterization": "full",
        "adapter": None,
        "read_only": True,
    }


def _training_config(plan, branch, runtime=None):
    tr = branch["training"]
    training = {
        "method": "full", "parameterization": "full",
        "learning_rate": 5e-6, "epochs": 1,
        "world_size": int(plan["branch_training"].get("world_size", 4)),
        "micro_batch_size": 1,
        "gradient_accumulation_steps": int(plan["branch_training"].get("gradient_accumulation_steps", 8)),
        "global_batch_size": 32,
        "max_length": int(plan["branch_training"].get("max_length", 8192)),
        "supervision_policy": "last_assistant_only_v1",
        "weight_decay": 0.01, "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine", "max_grad_norm": 1.0,
        "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
        "optimizer": "adamw_torch_fused",
        "gradient_checkpointing": True, "bf16": True,
        "save_strategy": "epoch", "save_total_limit": 1,
        "dataloader_num_workers": 0, "logging_steps": 1,
        "pad_to_multiple_of": 8, "seed": 42,
        "fresh_optimizer": True, "fresh_scheduler": True,
        "initialized_from_parent_checkpoint": False,
    }
    if isinstance(runtime, dict):
        rt_training = runtime.get("training") or {}
        for key in ("world_size", "micro_batch_size", "gradient_accumulation_steps", "global_batch_size",
                    "max_length", "learning_rate", "epochs", "seed", "save_strategy", "save_total_limit",
                    "dataloader_num_workers", "logging_steps", "optimizer"):
            if key in rt_training and rt_training[key] is not None:
                training[key] = rt_training[key]
    cfg = {
        "model": plan["model"],
        "seed": 42,
        "approved": bool(plan.get("approved") and not plan.get("synthetic")),
        "synthetic": bool(plan.get("synthetic")),
        "profile": "ordinary_full",
        "training": training,
        "fresh_optimizer_scheduler": True,
        "optimizer_state_initialized_from_parent": False,
        "parent_read_only": True,
        "promote_to_framework": False,
    }
    if isinstance(runtime, dict):
        if isinstance(runtime.get("evaluation"), dict):
            cfg["evaluation"] = copy.deepcopy(runtime["evaluation"])
        if isinstance(runtime.get("runtime"), dict):
            cfg["runtime"] = copy.deepcopy(runtime["runtime"])
        hw = runtime.get("hardware") or {}
        if hw.get("gpu_uuids"):
            cfg["hardware"] = {"gpu_uuids": list(hw["gpu_uuids"])}
    elif branch.get("runtime"):
        cfg.update(copy.deepcopy(branch["runtime"]))
    return cfg


def build_backend_from_runtime(plan, *, runtime_path=None, bindings_path=None,
                               backend_factory=None, execution_profile="ordinary_full"):
    """Build a real ServerBackend (or injected factory) for dynamic branches.

    The real path requires explicit site runtime/bindings and approved formal
    plan; synthetic CPU tests may inject a backend factory or explicit synthetic
    backend.  No paid API or real GPU is started by this helper itself.
    """
    if runtime_path is None:
        runtime_path = plan.get("runtime_path") or os.environ.get("SELF_CURATE_RUNTIME")
    if bindings_path is None:
        bindings_path = plan.get("bindings_path") or os.environ.get("SELF_CURATE_BINDINGS")
    if not runtime_path or not Path(runtime_path).is_file():
        raise DynamicError("runtime_missing", "real dynamic execution requires explicit runtime file",
                           path=runtime_path)
    if not bindings_path or not Path(bindings_path).is_file():
        raise DynamicError("bindings_missing", "real dynamic execution requires explicit bindings file",
                           path=bindings_path)
    runtime = read(runtime_path)
    bindings = read(bindings_path)
    if backend_factory is not None:
        backend = backend_factory(bindings=bindings, runtime=runtime,
                                  execution_profile=execution_profile)
        return backend, runtime
    if plan.get("synthetic") or not plan.get("approved"):
        # The synthetic CLI path uses SyntheticDynamicBackend; a formal approved
        # plan is required for the real ServerBackend route.
        if plan.get("synthetic") and backend_factory is None:
            raise DynamicError("synthetic_requires_synthetic_backend",
                               "synthetic plan cannot construct a real ServerBackend")
        if not plan.get("approved") and not plan.get("synthetic"):
            raise DynamicError("plan_not_approved", "formal dynamic real execution requires approved plan")
    from self_curate.experiments.ordinary.backend import ServerBackend
    backend = ServerBackend(bindings, execution_profile=execution_profile)
    return backend, runtime


def _manifest_rows(plan, branch):
    rows_by = {str(r["id"]): r for r in plan.get("pool_rows") or []}
    missing = [sid for sid in branch["manifest_ids"] if sid not in rows_by]
    if missing:
        raise DynamicError("manifest_rows_missing", "branch manifest IDs absent from frozen pool",
                           sample=missing[:5])
    return [copy.deepcopy(rows_by[sid]) for sid in branch["manifest_ids"]]


def _parent_fingerprint(branch):
    path = _parent_path(branch)
    if not path or not Path(path).exists():
        return {"path": path, "exists": False, "read_only_unverified": True}
    p = Path(path)
    if p.is_dir():
        files = {str(f.relative_to(p)): sha(f) for f in sorted(p.rglob("*")) if f.is_file()}
        return {"path": str(p.resolve()), "exists": True, "tree_hash": _canonical_hash(files)}
    return {"path": str(p.resolve()), "exists": True, "sha256": sha(p)}


def train_branch(plan, branch_id, backend, *, output=None, resume=False, runtime=None):
    """Train one branch from its parent with fresh optimizer/scheduler."""
    from self_curate.training.ordinary import validate_batch_geometry
    plan = load_plan(plan)
    selection, branch = _verify_branch(plan, branch_id)
    out = Path(output or branch["output_dir"])
    parent_path = _parent_path(branch)
    if parent_path:
        try:
            if out.resolve().is_relative_to(Path(parent_path).resolve()):
                raise DynamicError("output_inside_parent", "branch output cannot live inside read-only parent")
        except ValueError:
            pass
    if not plan.get("synthetic"):
        if getattr(backend, "kind", None) in ("mock", "synthetic_cpu_dynamic"):
            raise DynamicError("formal_forbids_synthetic_backend", "formal dynamic branch forbids synthetic backend")
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    manifest_path = out / "manifest.jsonl"
    rows = _manifest_rows(plan, branch)
    manifest_text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    expected_manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    if manifest_path.is_file():
        if sha(manifest_path) != expected_manifest_sha:
            raise DynamicError("manifest_file_tampered", "materialized manifest differs from frozen order")
    else:
        manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    cfg = _training_config(plan, branch, runtime=runtime)
    validate_batch_geometry(cfg["training"], cfg["training"]["world_size"])
    identity = _canonical_hash({
        "schema": "exp002-dynamic-branch-state-v1",
        "plan_hash": plan["plan_hash"], "selection_hash": selection["selection_hash"],
        "branch_identity": branch["branch_identity"],
        "manifest_hash": expected_manifest_sha,
        "parent_model_ref_hash": branch["parent_model_ref_hash"],
        "training": cfg["training"],
    })
    state = read(state_path) if state_path.is_file() else None
    if state is not None:
        if state.get("identity") != identity:
            raise DynamicError("branch_state_identity_mismatch", "existing branch state identity changed")
        if state.get("complete") is True:
            if not resume:
                raise DynamicError("branch_already_complete", "completed branch requires resume/no-op path")
            receipt_path = Path(state["receipt"])
            if not receipt_path.is_file() or sha(receipt_path) != state.get("receipt_sha256"):
                raise DynamicError("completed_receipt_tampered", "completed receipt checksum changed")
            return {"branch_id": branch_id, "status": "already_complete",
                    "receipt": str(receipt_path), "backend_train_called": False,
                    "backend_evaluate_called": False}
        if not resume:
            raise DynamicError("incomplete_state_requires_resume", "use resume for incomplete branch state")
    else:
        state = {
            "schema": BRANCH_SCHEMA, "identity": identity,
            "plan_hash": plan["plan_hash"], "selection_hash": selection["selection_hash"],
            "branch_identity": branch["branch_identity"], "branch_id": branch_id,
            "training_complete": False, "evaluation_complete": False,
            "complete": False, "evaluations": {}, "synthetic": bool(plan.get("synthetic")),
        }
    parent_before = _parent_fingerprint(branch)
    train_job = {
        "job_id": "dynamic:" + branch_id,
        "method": "dynamic_branch", "model": plan["model"],
        "domain": "coding", "dataset": plan["dataset"], "seed": 42,
        "data": str(manifest_path.resolve()), "data_sha256": expected_manifest_sha,
        "count": len(rows), "ids": list(branch["manifest_ids"]),
        "benchmarks": list(plan.get("benchmarks") or BENCHMARKS),
        "epochs": 1, "learning_rate": 5e-6,
        "init_model": _initial_parent_model(branch),
        "fresh_optimizer": True, "fresh_scheduler": True,
        "initialized_from_parent_checkpoint": False,
        "parent_model_ref_hash": branch["parent_model_ref_hash"],
        "branch_id": branch_id, "group": branch["group"],
        "parent_label": branch["parent_label"],
        "preview": False, "tokenized": True,
    }
    if not state.get("training_complete"):
        trained = backend.train(train_job, cfg, out, resume=bool(resume and state.get("training_started")))
        state["training_started"] = True
        if not isinstance(trained, dict) or not trained.get("identity"):
            raise DynamicError("training_result_invalid", "backend returned no model identity")
        order = trained.get("training_order")
        if order is not None and list(order) != list(branch["manifest_ids"]):
            raise DynamicError("training_order_changed",
                               "trainer order differs from frozen branch manifest order")
        parent_after = _parent_fingerprint(branch)
        if parent_before != parent_after:
            raise DynamicError("parent_model_modified", "branch training modified read-only parent")
        state.update({
            "training_complete": True, "training_result": trained,
            "parent_before": parent_before, "parent_after": parent_after,
            "fresh_optimizer_scheduler": True,
            "optimizer_state_initialized_from_parent": False,
            "tokens_seen": int(trained.get("supervised_tokens")
                               or sum(int(r.get("assistant_tokens") or 0) for r in rows)),
            "sample_exposures": len(rows),
            "cost": trained.get("cost") or {
                "status": "synthetic" if plan.get("synthetic") else "from_training_receipt",
                "wall_seconds": trained.get("elapsed_seconds"),
            },
        })
        write(state_path, state)
    trained = state["training_result"]
    # Evaluate after fixed selection/training; final benchmark not used for selection.
    if not state.get("evaluation_complete"):
        model = trained.get("epoch_checkpoints", [{"model": trained}])[-1].get("model", trained)
        evals = {}
        for benchmark in plan.get("benchmarks") or BENCHMARKS:
            result = backend.evaluate(train_job, cfg, model, benchmark, out / "eval", resume=resume)
            if hasattr(backend, "verify_result"):
                backend.verify_result(result)
            body = read(result["path"]) if result.get("path") and Path(result["path"]).is_file() else {}
            metric = body.get("score")
            if metric is None and isinstance(body.get("metrics"), dict):
                metric = body["metrics"].get(benchmark, body["metrics"].get("primary"))
            evals[benchmark] = {
                "result": result, "score": metric,
                "synthetic": bool(body.get("synthetic", plan.get("synthetic"))),
            }
        state["evaluations"] = evals
        state["evaluation_complete"] = True
    receipt_body = {
        "schema": RECEIPT_SCHEMA,
        "plan_hash": plan["plan_hash"], "selection_hash": selection["selection_hash"],
        "branch_identity": branch["branch_identity"], "branch_id": branch_id,
        "parent_label": branch["parent_label"], "group": branch["group"],
        "parent_model_ref": branch["parent_model_ref"],
        "parent_model_ref_hash": branch["parent_model_ref_hash"],
        "manifest_ids": branch["manifest_ids"], "manifest_order": branch["manifest_order"],
        "manifest_hash": branch["manifest_hash"], "order_hash": branch["order_hash"],
        "manifest_file": str(manifest_path.resolve()), "manifest_file_sha256": expected_manifest_sha,
        "training": cfg["training"],
        "fresh_optimizer_scheduler": True,
        "optimizer_state_initialized_from_parent": False,
        "chained_from_previous_group": False,
        "promote_to_framework": False,
        "parent_read_only": True,
        "parent_fingerprint_before": state.get("parent_before"),
        "parent_fingerprint_after": state.get("parent_after"),
        "training_result": state.get("training_result"),
        "evaluations": state.get("evaluations") or {},
        "tokens_seen": state.get("tokens_seen"),
        "sample_exposures": state.get("sample_exposures"),
        "cost": state.get("cost"),
        "synthetic": bool(plan.get("synthetic")),
        "formal": not bool(plan.get("synthetic")),
        "final_benchmark_used_in_selection": False,
    }
    receipt_body["receipt_hash"] = _canonical_hash(receipt_body)
    receipt_path = out / "branch-receipt.json"
    write(receipt_path, receipt_body)
    state["complete"] = True
    state["receipt"] = str(receipt_path.resolve())
    state["receipt_sha256"] = sha(receipt_path)
    state["training_complete"] = True
    state["evaluation_complete"] = True
    write(state_path, state)
    return {"branch_id": branch_id, "status": "completed", "receipt": str(receipt_path),
            "receipt_hash": receipt_body["receipt_hash"], "state": str(state_path),
            "backend_train_called": True, "backend_evaluate_called": True}


def _parent_evals(plan):
    return copy.deepcopy(plan.get("parent_evaluations") or {})


def summarize(plan, *, output=None):
    plan = load_plan(plan)
    if plan.get("status") != "selected_plan":
        raise DynamicError("plan_not_selected", "summary requires a selected plan")
    selection = plan["selection"]
    expected_hash = plan.get("selection_hash")
    if _canonical_hash({k: v for k, v in selection.items() if k != "selection_hash"}) != expected_hash:
        raise DynamicError("selection_tampered", "selection content differs from selection_hash")
    parent_evals = _parent_evals(plan)
    branch_rows = []
    for branch in plan.get("branches") or []:
        _selection, verified_branch = _verify_branch(plan, branch["branch_id"])
        out = Path(branch["output_dir"])
        receipt_path = out / "branch-receipt.json"
        receipt = read(receipt_path) if receipt_path.is_file() else None
        valid_receipt = False
        if isinstance(receipt, dict):
            valid_receipt = (receipt.get("receipt_hash") == _canonical_hash(
                {k: v for k, v in receipt.items() if k != "receipt_hash"})
                and receipt.get("branch_identity") == branch["branch_identity"]
                and receipt.get("manifest_hash") == branch["manifest_hash"]
                and receipt.get("order_hash") == branch["order_hash"]
                and receipt.get("synthetic") == bool(plan.get("synthetic")))
        scores = {}
        if valid_receipt:
            for benchmark in plan.get("benchmarks") or BENCHMARKS:
                entry = (receipt.get("evaluations") or {}).get(benchmark) or {}
                scores[benchmark] = entry.get("score")
        parent_label = branch["parent_label"]
        parent_scores = parent_evals.get(parent_label) or {}
        per_bench = {}
        for benchmark in plan.get("benchmarks") or BENCHMARKS:
            p_score = parent_scores.get(benchmark)
            g_score = scores.get(benchmark) if valid_receipt else None
            delta = (float(g_score) - float(p_score)) if isinstance(p_score, (int, float)) and \
                isinstance(g_score, (int, float)) else None
            per_bench[benchmark] = {
                "parent_score": p_score if p_score is not None else "missing",
                "post_training_score": g_score if g_score is not None else "missing",
                "delta_score": delta if delta is not None else "missing",
            }
        # equal-weight coding average only if every benchmark present
        vals_parent = [parent_scores.get(b) for b in plan.get("benchmarks") or BENCHMARKS]
        vals_group = [scores.get(b) for b in plan.get("benchmarks") or BENCHMARKS]
        def _avg(vals):
            if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                return sum(float(v) for v in vals) / len(vals)
            return None
        branch_rows.append({
            "branch_id": branch["branch_id"], "parent_label": parent_label,
            "group": branch["group"], "manifest_hash": branch["manifest_hash"],
            "order_hash": branch["order_hash"], "manifest_count": len(branch["manifest_ids"]),
            "status": "complete" if valid_receipt else "missing_or_invalid",
            "receipt_valid": valid_receipt,
            "receipt": str(receipt_path) if receipt_path.is_file() else None,
            "per_benchmark": per_bench,
            "coding_equal_weight_parent": _avg(vals_parent),
            "coding_equal_weight_post_training": _avg(vals_group),
            "coding_equal_weight_delta": (_avg(vals_group) - _avg(vals_parent))
            if _avg(vals_group) is not None and _avg(vals_parent) is not None else None,
            "tokens_seen": valid_receipt and receipt.get("tokens_seen"),
            "sample_exposures": valid_receipt and receipt.get("sample_exposures"),
            "cost": valid_receipt and receipt.get("cost"),
            "failures": [] if valid_receipt else ["receipt_missing_or_tampered"],
        })
    by_key = {(r["parent_label"], r["group"]): r for r in branch_rows}
    comparisons = []
    for parent_label in PARENTS:
        for group in GROUPS:
            row = by_key.get((parent_label, group))
            random_row = by_key.get((parent_label, "random"))
            comparisons.append({
                "parent_label": parent_label, "group": group,
                "branch_id": parent_label + "__" + group,
                "delta_score": row["coding_equal_weight_delta"] if row else None,
                "delta_score_vs_random": ((row["coding_equal_weight_delta"] -
                                           random_row["coding_equal_weight_delta"])
                                          if row and random_row and
                                          row["coding_equal_weight_delta"] is not None and
                                          random_row["coding_equal_weight_delta"] is not None else None),
                "status": row["status"] if row else "missing",
            })
    cross = []
    for group in GROUPS:
        m2 = by_key.get(("M2", group))
        m3 = by_key.get(("M3", group))
        d2 = m2["coding_equal_weight_delta"] if m2 else None
        d3 = m3["coding_equal_weight_delta"] if m3 else None
        cross.append({
            "group": group,
            "delta_M2": d2, "delta_M3": d3,
            "cross_stage_difference_M3_minus_M2": (d3 - d2) if d2 is not None and d3 is not None else None,
            "relative_random_M2": (d2 - by_key[("M2", "random")]["coding_equal_weight_delta"])
            if d2 is not None and ("M2", "random") in by_key and
            by_key[("M2", "random")]["coding_equal_weight_delta"] is not None else None,
            "relative_random_M3": (d3 - by_key[("M3", "random")]["coding_equal_weight_delta"])
            if d3 is not None and ("M3", "random") in by_key and
            by_key[("M3", "random")]["coding_equal_weight_delta"] is not None else None,
        })
    summary = {
        "schema": SUMMARY_SCHEMA,
        "plan_hash": plan["plan_hash"], "selection_hash": selection["selection_hash"],
        "parent_refs_hash": selection["parent_refs_hash"],
        "N_common_scoreable": selection["N_common_scoreable"], "K": selection["K"],
        "design_scope": "Qwen3-4B + Coding; 4 groups x M2/M3 = 8 independent branches",
        "branches": branch_rows,
        "comparisons": comparisons,
        "cross_stage_and_random_comparisons": cross,
        "parent_evaluations_used": parent_evals,
        "caveats": [
            "Delta NLL is a selection signal, not proof of value; post-training held-out benchmark gain is the value evidence.",
            "Single seed: no confidence interval or multi-seed significance is claimed.",
            "NLL changes may confound difficulty/length; report tokens and cost; optional matched length/skill sensitivity not auto-run.",
            "No branch is promoted to framework; parents remain unchanged and read-only.",
            "Missing benchmark makes equal-weight Coding average missing; never renormalized.",
            "Final benchmark never used for group/checkpoint/threshold selection or early stopping.",
        ],
        "synthetic": bool(plan.get("synthetic")),
        "formal": not bool(plan.get("synthetic")),
    }
    summary["summary_hash"] = _canonical_hash(summary)
    if output is not None:
        write(Path(output), summary)
    return summary


def design_document():
    """Frozen design document for delivery (site assets pending, not design pending)."""
    branches = []
    for parent_label in PARENTS:
        for group in GROUPS:
            branches.append({
                "branch_id": parent_label + "__" + group,
                "parent_label": parent_label,
                "group": group,
                "manifest_ids": "pending_site", "manifest_hash": "pending_site",
                "order_hash": "pending_site",
                "training": {
                    "learning_rate": 5e-6, "epochs": 1, "global_batch_size": 32,
                    "parameterization": "full", "fresh_optimizer": True,
                    "fresh_scheduler": True, "chained_from_previous_group": False,
                    "same_manifest_order_for_both_parents": True,
                    "parent_read_only": True, "promote_to_framework": False,
                },
                "state": "planned_not_run",
            })
    return {
        "schema": PLAN_SCHEMA,
        "status": "design_frozen_site_assets_pending",
        "design_status": "user_confirmed_not_pending",
        "model": "qwen3_4b",
        "dataset": "coding_opencodeinstruct",
        "domain": "coding",
        "parents": {
            "M2": {"label": "M2", "source": "same formal full framework run actual accepted round-2 end ModelRef",
                   "status": "pending_site_actual_modelref", "parameterization": "full",
                   "accepted": "pending_site", "round": 2},
            "M3": {"label": "M3", "source": "same formal full framework run actual accepted round-3 end ModelRef",
                   "status": "pending_site_actual_modelref", "parameterization": "full",
                   "accepted": "pending_site", "round": 3},
        },
        "identical_parent_guard": "if actual M2/M3 accepted ModelRefs have the same identity, mark degenerate and block dynamic conclusion; never fabricate model change",
        "signal": {
            "definition": "delta = NLL_M3 - NLL_M2 (assistant-token-mean NLL)",
            "same_tokenizer_template_mask_precision": True,
            "missing_score_policy": "exclude explicitly; never fill zero",
            "overlong_policy": "exclude complete sample explicitly; never truncate to compare different answers",
        },
        "pool": {
            "split": "TRAIN only; exclude dev/final-test and family-pollution collisions",
            "common_unseen_policy": "use rows not consumed by either parent's own experiment training history when verifiable; "
                                    "record gaps rather than relax or fabricate exposure; no claim about full pretraining",
            "fraction_per_group": "0.05", "K_rate_formula": "floor(N*0.05) after fixing common scoreable pool",
            "status": "pending_site_pool_and_history_receipts",
        },
        "groups": {
            "nll_down": "K most negative deltas; require K strictly negative rows; ID tie-break",
            "nll_up": "K most positive deltas; require K strictly positive rows; ID tie-break",
            "stable": "K smallest absolute deltas outside up/down; ID tie-break; report actual range/threshold flags",
            "random": "seed42 uniform K from the same frozen pool; independent; overlap allowed and reported",
        },
        "exclusivity": "down/up/stable mutually exclusive; random independent and may overlap; report intersections/Jaccard/duplicate counts",
        "branch_count": 8,
        "branch_training": {
            "learning_rate": 5e-6, "epochs": 1, "global_batch_size": 32,
            "parameterization": "full", "optimizer": "fresh_adamw_same_recipe",
            "scheduler": "fresh_cosine_same_recipe", "seed": 42,
            "parent_read_only": True, "no_chaining": True, "no_framework_promotion": True,
            "same_manifest_order_for_both_parents": True,
        },
        "evaluation": {
            "reuse_parent_same_protocol": True,
            "missing_parent_eval": "run separate protocol-matched baseline evaluation; never fabricate",
            "benchmarks": list(BENCHMARKS),
            "metrics": ["parent scores", "post-training scores", "Delta_score(parent,group)",
                        "cross-stage Delta(M3,g)-Delta(M2,g)", "gain relative to random",
                        "per-benchmark", "equal-weight Coding average", "tokens/exposures/cost/failures"],
            "final_test_isolated_from_selection": True,
            "no_selection_on_final_benchmark": True,
            "single_seed_no_ci": True,
        },
        "branches": branches,
        "branch_table_columns": ["branch_id", "parent", "group", "manifest/order", "training",
                                 "state", "note"],
        "site_pending": [
            "actual M2/M3 ModelRefs, weights/adapter (full-SFT no LoRA), rounds/training/exposure receipts",
            "frozen eligible TRAIN pool, dev/final-test/family exclusions, parent exposure history receipts",
            "signal scores with matching tokenizer/template/mask/precision",
            "parent same-protocol benchmark evaluations or explicit supplement",
            "real GPU training/evaluation/cost execution",
        ],
        "user_confirmed_not_pending": ["Qwen3-4B+Coding", "M2/M3 same formal run", "delta NLL M3-M2",
                                       "5% K per group", "nll_down/nll_up/stable/random(seed42)",
                                       "8 independent branches", "LR5e-6 1 epoch global32 fresh optimizer"],
    }


class SyntheticDynamicBackend:
    """Explicit synthetic CPU backend for new-OS-process combination checks only."""
    kind = "synthetic_cpu_dynamic"
    synthetic = True

    def __init__(self, *, seed=42, fail_after_train=False):
        self.seed = int(seed)
        self.fail_after_train = bool(fail_after_train)
        self.calls = {"train": 0, "evaluate": 0}

    def train(self, job, config, output, *, resume):
        from self_curate.experiments.ordinary.backend import MockBackend
        self.calls["train"] += 1
        order = list(job.get("ids") or [])
        if not order:
            raise ValueError("Synthetic dynamic training needs explicit IDs")
        # Reuse MockBackend consumption/training evidence contract.
        value = MockBackend().train(job, config, output, resume=resume)
        value["synthetic"] = True
        value["parent_model_ref_hash"] = job.get("parent_model_ref_hash")
        value["fresh_optimizer_scheduler"] = True
        value["optimizer_state_initialized_from_parent"] = False
        value["experiment"] = "exp002_dynamic_synthetic_cpu"
        value["identity"] = digest({"dynamic": value["identity"], "parent": job.get("parent_model_ref_hash"),
                                    "branch": job.get("branch_id"), "group": job.get("group")})
        value["cost"] = {"status": "synthetic_cpu", "wall_seconds": 0.0,
                         "gpu_hours": 0.0, "monetary_cost": 0.0}
        write(Path(output) / "training-identity.json", {
            "identity": value["identity"], "parent": job.get("parent_model_ref_hash"),
            "branch": job.get("branch_id"), "order_sha256": digest(order),
            "fresh_optimizer_scheduler": True,
        })
        return value

    def evaluate(self, job, config, model, benchmark, output, *, resume):
        self.calls["evaluate"] += 1
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        path = out / (benchmark + "-synthetic-dynamic.json")
        base = int(hashlib.sha256((str(model.get("identity")) + ":" + benchmark +
                                   ":" + str(self.seed)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        score = round(0.2 + 0.6 * base, 6)
        write(path, {"benchmark": benchmark, "synthetic": True, "score": score,
                     "metrics": {benchmark: score, "primary": score},
                     "model": model, "branch_id": job.get("branch_id"),
                     "parent_model_ref_hash": job.get("parent_model_ref_hash"),
                     "data_sha256": job.get("data_sha256")})
        return {"path": str(path.resolve()), "sha256": sha(path), "synthetic": True, "score": score}

    def verify_result(self, value):
        if value.get("path") and sha(value["path"]) != value.get("sha256"):
            raise ValueError("Saved synthetic dynamic evaluation changed")


def _load_backend(plan_path, branch_id, synthetic_backend, *, runtime_path=None,
                  bindings_path=None, backend_factory=None):
    plan = load_plan(plan_path)
    if synthetic_backend:
        return SyntheticDynamicBackend(), None
    return build_backend_from_runtime(plan, runtime_path=runtime_path,
                                      bindings_path=bindings_path,
                                      backend_factory=backend_factory)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="exp002-dynamic")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("design"); p.add_argument("--out", required=True)
    p = sub.add_parser("create-plan"); p.add_argument("--spec", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("select"); p.add_argument("--plan", required=True); p.add_argument("--scores", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("run-branch"); p.add_argument("--plan", required=True); p.add_argument("--branch", required=True)
    p.add_argument("--synthetic-backend", action="store_true"); p.add_argument("--resume", action="store_true")
    p.add_argument("--runtime"); p.add_argument("--bindings"); p.add_argument("--execution-profile", default="ordinary_full")
    p.add_argument("--output")
    p = sub.add_parser("summary"); p.add_argument("--plan", required=True); p.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "design":
        write(Path(args.out), design_document()); return 0
    if args.command == "create-plan":
        plan = build_plan(read(args.spec), output=None)
        write(Path(args.out), plan); return 0
    if args.command == "select":
        plan = load_plan(args.plan)
        selection = select_groups(plan, read(args.scores))
        selected = apply_selection(plan, selection)
        write(Path(args.out), selected)
        write(Path(args.out).with_name("DYNAMIC_VALUE_SELECTION.json"), selection)
        print(json.dumps({"status": "selected", "selection_hash": selection["selection_hash"],
                          "N": selection["N_common_scoreable"], "K": selection["K"],
                          "groups": {g: selection["groups"][g]["count"] for g in GROUPS}}))
        return 0
    if args.command == "run-branch":
        plan = load_plan(args.plan)
        backend, runtime = _load_backend(args.plan, args.branch, args.synthetic_backend,
                                         runtime_path=args.runtime, bindings_path=args.bindings)
        result = train_branch(plan, args.branch, backend, output=args.output,
                              resume=args.resume, runtime=runtime)
        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0
    if args.command == "summary":
        plan = load_plan(args.plan)
        value = summarize(plan, output=args.out)
        print(json.dumps({"status": "summarized", "summary_hash": value["summary_hash"],
                          "complete_branches": sum(1 for b in value["branches"] if b["receipt_valid"])}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
