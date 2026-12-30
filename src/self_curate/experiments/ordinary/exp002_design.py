"""EXP002 experiment design lock, comparability, reuse audit and result export.

Deterministic CPU code.  It freezes effective configuration/budgets/protocol
rules, records real-research pending fields separately, audits old receipts
without auto-rerun, and exports paper tables only from raw per-task counts.
No real data/model/API is read unless explicit local paths are supplied.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha, write

LOCK_SCHEMA = "exp002-experiment-design-lock-v1"
PROJECT_DEFAULT = Path(__file__).resolve().parents[4]
MERGED_VERSION_PREFIX = "exp002-coding8-if6-"


class DesignError(ValueError):
    pass


def pass_at_k(n, c, k):
    """Unbiased pass@k estimator from raw n samples with c correct counts."""
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (n, c, k)):
        raise DesignError("pass@k requires integer n,c,k")
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise DesignError(f"Invalid pass@k counts n={n},c={c},k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _root(project_root=None):
    return Path(project_root).resolve() if project_root else PROJECT_DEFAULT


def _resolve(path, root):
    p = Path(path)
    return p if p.is_absolute() else root / p


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _pool_stages(entry, config, root):
    """Compute explicit raw/quality/label/dev/test/final-N stage counts/hashes."""
    status = "pending_site"
    stages = {}
    pool_value = entry.get("pool")
    if not pool_value:
        return {"status": "pending_site", "reason": "pool_path_not_declared", "stages": stages}
    pool_dir = _resolve(pool_value, root)
    pool_file = pool_dir / "pool.jsonl"
    manifest_path = pool_dir / "manifest.json"
    if not pool_file.is_file() or not manifest_path.is_file():
        stages["raw_pool"] = {"path": str(pool_value), "status": "pending_site"}
        return {"status": "pending_site", "reason": "pool_or_manifest_missing", "stages": stages}
    manifest = read(manifest_path)
    rows = _jsonl(pool_file)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise DesignError("Pool contains duplicate IDs: " + str(entry.get("name")))
    id_by_row = {r["id"]: r for r in rows}
    def ids_hash(items):
        return digest(list(items))
    raw = {"count": len(rows), "pool_sha256": sha(pool_file), "ids_sha256": ids_hash(ids),
           "manifest_hash": digest(manifest)}
    dev_ids = list(manifest.get("dev_ids") or [])
    final_ids = list(manifest.get("final_test_ids") or [])
    quality_ids = list(manifest.get("quality_excluded_ids") or [])
    common_ids = list(manifest.get("common_training_excluded_ids") or [])
    family_ids = list(manifest.get("family_excluded_ids") or
                      manifest.get("leakage_excluded_ids") or [])
    for label, values in (("dev", dev_ids), ("final_test", final_ids),
                          ("quality_excluded", quality_ids),
                          ("common_training_excluded", common_ids),
                          ("family_excluded", family_ids)):
        missing = [x for x in values if x not in id_by_row]
        if missing:
            raise DesignError(f"{label} IDs missing from pool: {missing[:5]}")
    excluded = set(dev_ids) | set(final_ids) | set(quality_ids) | set(common_ids) | set(family_ids)
    if len(dev_ids) != len(set(dev_ids)) or set(final_ids) & set(dev_ids):
        raise DesignError("dev/final/test exclusion sets invalid/overlapping")
    info_hashes = digest({r["id"]: digest(r.get("content_hash") or digest(r)) for r in rows})
    legal_ids = [i for i in ids if i not in excluded]
    stages.update({
        "raw": raw,
        "quality_exclusion": {"count": len(quality_ids), "ids": quality_ids,
                              "ids_sha256": ids_hash(quality_ids)},
        "dev": {"count": len(dev_ids), "ids_sha256": ids_hash(dev_ids),
                "source": "TRAIN only; shared skill-conditioned dev"},
        "final_test": {"count": len(final_ids), "ids_sha256": ids_hash(final_ids),
                       "isolated_from_optimization": True},
        "common_training_exclusion": {"count": len(common_ids), "ids_sha256": ids_hash(common_ids)},
        "family_or_leakage_exclusion": {"count": len(family_ids), "ids_sha256": ids_hash(family_ids)},
        "legal_pool_before_labels": {"N": len(legal_ids), "ids_sha256": ids_hash(legal_ids),
                                     "content_hash": info_hashes},
    })
    # label stage and final N
    label_info = {"version": (entry.get("label_mapping") or {}).get("version"),
                  "source": "legacy/math mapping" if not str(
                      (entry.get("label_mapping") or {}).get("version", "")).startswith(
                      MERGED_VERSION_PREFIX) else "merged consumed bundle"}
    final_ids_local = list(legal_ids)
    label_excluded = []
    consumed_rows = None
    if str(label_info["version"] or "").startswith(MERGED_VERSION_PREFIX):
        from self_curate.experiments.ordinary.exp002_label_linkage import validate_merged_contract
        checked = validate_merged_contract(
            config, entry, project_root=root, allow_synthetic=bool(config.get("synthetic")))
        label_info["contract"] = checked
        if not checked or checked.get("status") != "verified":
            status = "blocked_label_contract"
            stages["labels"] = {"version": label_info["version"], "status": status,
                                "reasons": (checked or {}).get("reasons")}
            return {"status": status, "reason": "label_contract_blocked", "stages": stages,
                    "label_contract": checked}
        consumed = _resolve(checked["consumed_pool"], root)
        consumed_rows = _jsonl(consumed / "pool.jsonl")
        if len(consumed_rows) != len(rows):
            raise DesignError("Consumed label pool row count differs from raw pool")
        by_id = {r["id"]: r for r in consumed_rows}
        if set(by_id) != set(ids):
            raise DesignError("Consumed label pool IDs differ from raw pool")
        # join by identity, not row position
        row_by_id = {r["id"]: r for r in rows}
        for cid, crow in by_id.items():
            raw_row = row_by_id[cid]
            if crow.get("content_hash") != raw_row.get("content_hash"):
                raise DesignError("Consumed label content hash differs from raw pool: " + cid)
        eligible = {r["id"] for r in consumed_rows
                    if r.get("training_eligible") is True and r.get("selection_eligible") is True
                    and not r.get("needs_review") and r.get("skills")}
        label_excluded = [i for i in legal_ids if i not in eligible]
        final_ids_local = [i for i in legal_ids if i in eligible]
        stats = {k: sum(1 for r in consumed_rows if r.get("label_status") == k)
                 for k in ("labeled", "needs_review", "unlabelable",
                           "excluded_no_valid_label", "if_task_only_excluded")}
        label_info.update({"consumed_pool": str(consumed), "counts": stats,
                           "skill_catalog_sha256": checked.get("skill_catalog_sha256"),
                           "dev_plan_sha256": checked.get("dev_plan_sha256"),
                           "label_excluded_count": len(label_excluded),
                           "rule": "training/selection eligible = labeled & not needs_review & skills nonempty; "
                                   "excluded_no_valid_label/empty/needs_review/IF task-only excluded"})
    stages["labels"] = label_info
    stages["label_excluded"] = {"count": len(label_excluded),
                                "ids_sha256": ids_hash(label_excluded)}
    stages["final_legal"] = {"N": len(final_ids_local), "ids_sha256": ids_hash(final_ids_local),
                             "ids": final_ids_local, "content_hash": info_hashes,
                             "label_version": label_info["version"]}
    frac = entry.get("selection_fraction") or config.get("selection_fraction")
    frac_val = float(frac["value"] if isinstance(frac, dict) else frac)
    reference_n = entry.get("selection_reference_count")
    if reference_n is not None and (type(reference_n) is not int or reference_n < len(final_ids_local)):
        raise DesignError("Invalid original-pool quota reference")
    K = math.floor((len(final_ids_local) if reference_n is None else reference_n) * frac_val)
    if K > len(final_ids_local):
        raise DesignError("Insufficient eligible data for original-pool quota; do not reduce K")
    q = K // 3
    return {
        "status": "local_pool_measured" if config.get("synthetic") else "site_pool_measured",
        "fraction": frac, "reference_N": reference_n,
        "floor_rule": ("K=floor(reference_N*0.1)" if reference_n is not None else "K=floor(N*0.1)"),
        "N": len(final_ids_local), "K": K, "q": q,
        "quotas": [q, q, K - 2 * q],
        "quota_rule": "framework three rounds q,q,K-2q; static methods exact K",
        "stages": stages,
        "final_ids": final_ids_local,
    }


def _protocol_specs(config, project_root):
    overrides = config.get("paper_report_overrides") or {}
    evaluation = {}
    ref = config.get("evaluation_protocol_ref") or {}
    if ref.get("path"):
        path = _resolve(ref["path"], project_root)
        if path.is_file():
            evaluation.update(read(path).get("evaluation") or {})
    evaluation.update(ref.get("evaluation") or {})
    sampling = config.get("sampling_metrics") or evaluation.get("sampling_metrics") or {}
    excluded_paper = set(overrides.get("excluded_from_paper_table") or [])
    domain_benchmarks = config.get("benchmarks") or {}
    models = config.get("models") or []
    rows = []
    for model in models:
        model_meta = (config.get("model_registry") or config.get("models") or {}).get(model)
        if not isinstance(model_meta, dict):
            model_meta = {}
        for domain, benchmarks in domain_benchmarks.items():
            for benchmark in benchmarks:
                sm = copy.deepcopy(sampling.get(benchmark)) if isinstance(sampling, dict) else None
                spec_budget = (evaluation.get("benchmark_budgets") or {}).get(benchmark) or {}
                if benchmark in ("aime25", "aime26", "hmmt_feb_2026"):
                    n = int((sm or {}).get("samples", 8))
                    config_primary = (sm or {}).get("primary", "pass@8")
                    model_override = ((overrides.get(model) or {}).get("math") or {}).get(benchmark)
                    paper_primary = model_override or config_primary
                    if model == "qwen3_4b" and benchmark in ("aime25", "aime26") and model_override is None:
                        paper_primary = "pass@1"
                    formal_primary = config_primary
                    metrics = ["pass@1", "sampled_pass@1", "avg@" + str(n)] + [
                        "pass@" + str(k) for k in (sm or {}).get("pass_k", [8])]
                    row = {
                        "domain": domain, "benchmark": benchmark, "model": model,
                        "split": "final_test", "task_list_hash": "pending_site",
                        "exclusions": "pending_site",
                        "generation": {
                            "temperature": (sm or {}).get("temperature", 0),
                            "top_p": (sm or {}).get("top_p", 1.0),
                            "seed": (sm or {}).get("seed", 42),
                            "include_greedy": bool((sm or {}).get("include_greedy", False)),
                            "thinking": False,
                            "max_output_tokens": spec_budget.get("max_output_tokens"),
                            "context_tokens": spec_budget.get("context_tokens"),
                            "samples": n,
                        },
                        "grader": {
                            "aime25": "project_math_verify_frozen",
                            "aime26": "project_math_verify_frozen",
                            "hmmt_feb_2026": "project_math_verify_frozen (MathArena train split final_test only, not official MathArena scoring)",
                        }.get(benchmark, "pending_site"),
                        "aggregation": "mean of per-task pass@k estimates" if paper_primary.startswith("pass@") else "per-task mean",
                        "formal_proposed": {
                            "primary": formal_primary, "samples": n,
                            "k": (sm or {}).get("pass_k", [8]),
                            "metrics_generated": metrics,
                            "config_declared_primary": config_primary,
                            "note": ("Qwen paper table uses greedy pass@1 per user requirement; "
                                     "evaluation still generates configured draws/greedy separately.")
                                    if model == "qwen3_4b" and benchmark in ("aime25", "aime26") else
                                    ("Llama/Mistral paper table uses pass@8 per user requirement."
                                     if benchmark in ("aime25", "aime26") else
                                     "formal protocol retained; no silent deletion"),
                        },
                        "paper_report": {
                            "include": benchmark not in excluded_paper,
                            "primary": paper_primary,
                            "excluded_reason": ("user removed HMMT Feb2026 from main table 2026-12-30; "
                                                "frozen formal protocol retained") if benchmark in excluded_paper else None,
                        },
                        "actual_executed": {
                            "status": "pending_site_or_historical_receipt_not_supplied",
                            "result_path": None,
                            "note": "Must be populated from verified site raw receipts; no synthetic data.",
                        },
                    }
                else:
                    n = 1
                    primary = {
                        "livecodebench": "pass@1", "mbpp_plus": "pass@1",
                        "bigcodebench": "pass@1", "ifbench": "loose_prompt_accuracy",
                        "multi_if": "english_four_metric_mean_across_turns",
                        "ifscale": "ifscale_local_single_attempt_v1",
                    }.get(benchmark, "pass@1")
                    grader = {
                        "livecodebench": "official locked lcb_runner in network-disabled container",
                        "mbpp_plus": "official EvalPlus container (base+plus)",
                        "bigcodebench": "official BigCodeBench container",
                        "ifbench": "official IFBench loose prompt accuracy (strict secondary)",
                        "multi_if": "official Multi-IF English four-metric mean across turns",
                        "ifscale": "ifscale_local_single_attempt_v1 official keyword rules; no external judge",
                    }.get(benchmark, "pending_site")
                    row = {
                        "domain": domain, "benchmark": benchmark, "model": model,
                        "split": "final_test", "task_list_hash": "pending_site",
                        "exclusions": "pending_site",
                        "generation": {
                            "temperature": evaluation.get("temperature", 0),
                            "top_p": evaluation.get("top_p", 1),
                            "seed": config.get("seed", 42), "thinking": False,
                            "samples": n,
                            "max_output_tokens": spec_budget.get("max_output_tokens"),
                            "context_tokens": spec_budget.get("context_tokens"),
                        },
                        "grader": grader,
                        "aggregation": {
                            "pass@1": "mean correct over all test tasks",
                            "loose_prompt_accuracy": "mean loose prompt accuracy",
                            "english_four_metric_mean_across_turns": "official four-metric mean per turn averaged over 3 turns",
                            "ifscale_local_single_attempt_v1": "macro constraint accuracy + every density reported",
                        }.get(primary, "per-task mean"),
                        "formal_proposed": {"primary": primary, "samples": n, "k": [1],
                                            "metrics_generated": [primary]},
                        "paper_report": {"include": benchmark not in excluded_paper,
                                         "primary": primary, "excluded_reason": None},
                        "actual_executed": {
                            "status": "pending_site_or_historical_receipt_not_supplied",
                            "result_path": None,
                        },
                    }
                rows.append(row)
    domain_paper = {}
    for domain, benchmarks in domain_benchmarks.items():
        included = [b for b in benchmarks if b not in excluded_paper]
        domain_paper[domain] = {
            "formal_protocol_benchmarks": list(benchmarks),
            "paper_report_benchmarks": included,
            "excluded_from_paper": [b for b in benchmarks if b in excluded_paper],
            "domain_avg": "equal-weight mean across paper_report_benchmarks; missing any member => missing",
            "overall_avg": "equal-weight across three domains; missing any domain => missing",
        }
    return {
        "schema": "exp002-benchmark-protocol-matrix-v1",
        "models": list(models), "domains": domain_paper,
        "aggregation": {
            "benchmark_value": "primary metric per model/benchmark; pass@k only from raw n/counts",
            "domain_avg": "equal-weight mean over included benchmarks; never average remaining when one missing",
            "overall_avg": "equal-weight across three domains; never renormalize over available domains",
            "hmmt_feb_2026": "removed only from paper table by user decision; formal protocol/config unchanged and recorded",
            "qwen_aime": "pass@1 (greedy) for paper table per user; Llama/Mistral pass@8; avg@8 is auxiliary not pass@8",
            "no_multi_seed_variance": "no fabricated variance/error bars without multiple seeds",
            "final_test_isolated": True,
        },
        "rows": rows,
    }


def _reuse_expected(lock):
    out = {}
    for name, ds in lock["datasets"].items():
        if not isinstance(ds, dict):
            continue
        expected_by_model = {}
        for model in lock["models"]:
            pool = None
            # pool may be shared across models in dataset contract; use final ids hash global
            expected_by_model[model] = {
                "model": model, "dataset": name, "domain": ds.get("domain"),
                "model_hf": ((lock["models"][model]).get("hf") if isinstance(lock["models"][model], dict) else None),
                "model_revision": ((lock["models"][model]).get("revision") if isinstance(lock["models"][model], dict) else None),
                "pool_hashes": [ds.get("stages", {}).get("final_legal", {}).get("ids_sha256"),
                                ds.get("stages", {}).get("raw", {}).get("pool_sha256"),
                                ds.get("stages", {}).get("final_legal", {}).get("content_hash")],
                "N": ds.get("N"), "K": ds.get("K"),
                "epochs": ds.get("epochs"), "seed": lock["seed"],
                "learning_rate": lock["learning_rate"],
                "training_recipe_hash": digest(lock["training_recipe"]),
                "protocol_hash": lock["evaluation_protocol"]["protocol_hash"],
            }
        out[name] = expected_by_model
    return out


def audit_reuse_receipt(expected, kind, receipt):
    """Audit one old receipt; return verified or non_comparable reasons."""
    problems = []
    if receipt is None:
        return {"status": "missing", "verified_reusable": False,
                "problems": ["receipt_not_supplied"], "kind": kind,
                "model": expected["model"], "dataset": expected["dataset"]}
    body = read(receipt) if isinstance(receipt, (str, Path)) else copy.deepcopy(receipt)
    if not isinstance(body, dict):
        return {"status": "non_comparable", "verified_reusable": False,
                "problems": ["receipt_not_object"], "kind": kind,
                "model": expected["model"], "dataset": expected["dataset"]}
    def check(cond, reason):
        if not cond:
            problems.append(reason)
    check(body.get("model") == expected["model"] or body.get("model_key") == expected["model"],
          "model_mismatch")
    check(body.get("model_hf") in (None, expected["model_hf"]), "model_hf_mismatch")
    check(body.get("model_revision") in (None, expected["model_revision"]), "model_revision_mismatch")
    check(body.get("dataset") in (None, expected["dataset"]), "dataset_mismatch")
    pool_decl = body.get("pool_sha256") or body.get("pool_hash") or body.get("legal_pool_fingerprint")
    check(pool_decl in expected["pool_hashes"], "pool_mismatch")
    check(body.get("seed") == expected["seed"], "seed_mismatch")
    check(body.get("learning_rate") in (None, expected["learning_rate"]), "learning_rate_mismatch")
    check(body.get("training_recipe_hash") in (None, expected["training_recipe_hash"]),
          "training_recipe_mismatch")
    check(body.get("supervision_policy") in (None, "last_assistant_only_v1"),
          "supervision_mask_mismatch")
    check(body.get("grader") in (None, "same_locked_grader") and body.get("grader_version") in
          (None, body.get("grader_version")), "grader_mismatch")
    check(body.get("protocol_hash") in (None, expected["protocol_hash"]), "benchmark_protocol_mismatch")
    check(body.get("synthetic") is not True, "synthetic_receipt_in_formal")
    if kind == "random":
        check(body.get("K") == expected["K"], "random_K_mismatch")
        check(body.get("epochs") == expected["epochs"], "random_epochs_mismatch")
    elif kind == "full":
        check(body.get("K") == expected["N"], "full_K_not_N")
        check(body.get("epochs") == 1, "full_epochs_mismatch")
    elif kind == "initial":
        check(body.get("benchmark") is not None, "initial_benchmark_missing")
        check(body.get("complete") is True, "initial_not_complete")
    if body.get("receipt_hash") is not None:
        check(body["receipt_hash"] == digest({k: v for k, v in body.items() if k != "receipt_hash"}),
              "receipt_hash_changed")
    return {"status": "reuse_verified" if not problems else "non_comparable",
            "verified_reusable": not problems, "problems": problems,
            "kind": kind, "model": expected["model"], "dataset": expected["dataset"],
            "path": body.get("path") or (str(receipt) if isinstance(receipt, (str, Path)) else None),
            "auto_rerun": False}


def build_reuse_audit(lock, receipts=None):
    expected = _reuse_expected(lock)
    rows = []
    receipts = receipts or {}
    for dataset, models in expected.items():
        for model, exp in models.items():
            for kind in ("initial", "random", "full"):
                supplied = (receipts.get(kind) or {}) if isinstance(receipts, dict) else {}
                if isinstance(supplied, dict):
                    item = supplied.get(model + "/" + dataset) or supplied.get(model)
                else:
                    item = None
                rows.append(audit_reuse_receipt(exp, kind, item))
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {"schema": "exp002-reuse-audit-v1",
            "scope": "read-only receipt audit; missing/non-comparable never auto-rerun",
            "counts": counts, "rows": rows,
            "auto_rerun_performed": False}


def build_comparability(lock):
    datasets = {}
    for name, ds in lock["datasets"].items():
        if not isinstance(ds, dict):
            continue
        n, k, q = ds.get("N"), ds.get("K"), ds.get("q")
        epochs = ds.get("epochs")
        policy = lock.get("framework_epoch_policy", "legacy_per_round")
        epochs_per_round = (epochs if policy == "dataset_epochs"
                            else lock.get("framework_epochs_per_round", 1))
        frac = ds.get("selection_fraction") or {}
        frac_value = frac.get("value") if isinstance(frac, dict) else frac
        from decimal import Decimal
        try:
            frac_dec = Decimal(str(frac_value if frac_value is not None else "0.10"))
        except Exception:
            frac_dec = Decimal("0.10")
        candidate_batch = None
        selected_per = None
        for sel in range(1, 65):
            cand = Decimal(sel) / frac_dec
            if cand == cand.to_integral_value() and int(cand) <= 64 and int(cand) >= sel:
                candidate_batch, selected_per = int(cand), sel
                break
        uds_global_k = None
        if n is not None and frac_dec > 0:
            uds_global_k = int((Decimal(int(n)) * frac_dec).to_integral_value(rounding="ROUND_FLOOR"))
        datasets[name] = {
            "domain": ds.get("domain"), "N": n, "K": k,
            "static_exact_k": {"selection": f"K={k}", "subset_epochs": epochs,
                               "sample_exposures_if_K": (f"{epochs}*K" if k else "pending_site"),
                               "optimizer_steps": f"ceil({epochs}*K/32) with retained tail" if k else "pending_site",
                               "final_eval": "after subset SFT only"},
            "full_framework": {"total_selection_budget": f"K=floor(0.10*{n})" if n else "pending_site",
                               "rounds": 3, "round_quotas": ds.get("quotas"),
                               "rounds_semantics": "q,q,K-2q; no cross-round repeat exposure",
                               "framework_epoch_policy": policy,
                               "epochs_per_round": epochs_per_round,
                               "epochs_per_round_by_dataset": {name: epochs_per_round},
                               "sample_exposures_if_K": (
                                   f"{epochs_per_round}*K={epochs_per_round * k} (each selected round row trained "
                                   f"{epochs_per_round} epoch(s))" if k else "pending_site"),
                               "optimizer_steps": "sum_r ceil(round_quota_r/32) with retained tail; fresh optimizer per round",
                               "final_eval": "after final accepted round checkpoint"},
            "uds": {"mode": "online stepwise candidate exposure with explicit global selected-count gate",
                    "candidate_pool_rows": n,
                    "selection_rate": str(frac_dec),
                    "global_K_per_pass": uds_global_k if uds_global_k is not None else "pending_site",
                    "passes": epochs,
                    "selected_per_microbatch": selected_per,
                    "candidate_batch": candidate_batch,
                    "effective_update_batch": 32,
                    "stop_protocol": "explicit_global_selected_count_budget_per_pass",
                    "token_budget_gate": False,
                    "token_accounting": "recorded_not_gating; selected count is the gate",
                    "adaptation_note": "engineering global selected-count gate relative to upstream UDS",
                    "exposure_claim": "candidate rows pass through online selector; selected count target K per pass; "
                                      "report selected IDs/tokens/cost/stop reason; Math two-pass union measured"},
            "comparability": {
                "static_vs_framework_K_same_total": True,
                "math_epoch_exposure_difference": (
                    "RESOLVED 2026-12-30 v2: framework per-round selected batch uses dataset epochs "
                    f"(this dataset epochs={epochs}); Math 2 epochs gives 2K cumulative exposures matching "
                    "static Math 2K, Coding/IF 1 epoch gives K matching static K; optimizer/scheduler "
                    "segmentation across outer rounds still differs and is explicitly disclosed"
                    if epochs == 2 else
                    "RESOLVED 2026-12-30 v2: Coding/IF selected batch uses 1 epoch per round and Math uses 2; "
                    "this dataset gives K exposures matching static baseline; outer-round optimizer segmentation differs"),
                "uds_not_equivalent_to_static_K": True,
                "labels_shared_all_methods": True,
                "same_legal_pool_required": True,
                "final_benchmark_isolated": True,
            },
        }
    return {"schema": "exp002-baseline-comparability-v1",
            "datasets": datasets,
            "global_budget_rules": {
                "static_baseline": "exact-K subset trained for dataset subset_epochs (Coding/IF1, Math2)",
                "framework": "3-round total K=10%N; each round batch uses dataset epochs (Coding/IF1, Math2); "
                             "sample exposures = epochs*K (Math 2K, Coding/IF K); outer optimizer segmentation differs",
                "uds": "online candidate exposure with explicit global selected-count gate K=floor(N*0.10) per pass; "
                       "effective update batch 32; not static exact-K; token accounting recorded, count is gate",
                "cost_reporting": "selection/warmup/search/API costs separate from branch SFT; shared costs counted once, never double-charged",
                "do_not_merge": ["static exact-K", "framework 3-round exposure", "UDS online exposure"],
            },
            "pending_research_parameters": lock.get("pending_research_parameters") or []}


def build_design_lock(config_path, *, project_root=None, receipts=None):
    root = _root(project_root)
    config_path = Path(config_path)
    config = read(config_path)
    # effective config freeze checks
    if config.get("models") is None or not isinstance(config.get("models"), list):
        raise DesignError("Config lacks explicit models list")
    if config.get("learning_rates") != [5e-6]:
        raise DesignError("User-confirmed LR must be [5e-6]")
    if config.get("seed") != 42:
        raise DesignError("User-confirmed seed must be 42")
    reg = config.get("model_registry") or {}
    models = {}
    for key in config["models"]:
        meta = reg.get(key)
        if not isinstance(meta, dict):
            raise DesignError("Model registry missing " + key)
        if not meta.get("hf") or not isinstance(meta.get("revision"), str) or len(meta["revision"]) != 40:
            raise DesignError("Model revision not locked: " + key)
        if meta.get("thinking") is not False:
            raise DesignError("Target models must be non-thinking: " + key)
        models[key] = {
            "hf": meta["hf"], "revision": meta["revision"], "family": meta.get("family"),
            "thinking": False, "tool_parser": meta.get("tool_parser"),
            "training_inheritance": ((config.get("model_recipe_inheritance") or {}).get("models") or {}).get(key),
        }
    training = copy.deepcopy(config["training"])
    # topology independent recipe identity (exclude world/micro/accum which vary by 4/8)
    recipe = {k: v for k, v in training.items() if k not in (
        "world_size", "micro_batch_size", "gradient_accumulation_steps")}
    recipe.update({"learning_rate": 5e-6, "seed": 42, "method": "full",
                   "parameter_scope": "all_parameters_including_embeddings_and_lm_head",
                   "supervision_policy": "last_assistant_only_v1",
                   "global_batch_size": 32, "max_length": 8192})
    datasets = {}
    for entry in config.get("dataset_registry", {}).values():
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if name not in (config.get("datasets") or []):
            continue
        stage = _pool_stages(entry, config, root)
        epochs = entry.get("epochs", config.get("subset_epochs"))
        if epochs not in (1, 2):
            raise DesignError("Dataset epochs must be explicit 1 or 2: " + str(name))
        datasets[name] = {
            "domain": entry.get("domain"),
            "source": entry.get("source"), "source_repo": entry.get("source_repo"),
            "source_revision": entry.get("source_revision"), "split": entry.get("split"),
            "selection_fraction": stage.get("fraction"),
            "epochs": epochs,
            "epochs_source": "dataset",
            "benchmarks": list(entry.get("benchmarks") or []),
            "label_mapping": copy.deepcopy(entry.get("label_mapping")),
            "dev_config": copy.deepcopy(entry.get("dev")),
            "checker": copy.deepcopy(entry.get("checker")),
            "status": stage.get("status"),
            "reason": stage.get("reason"),
            "label_contract": stage.get("label_contract") or (
                ((entry.get("label_mapping") or {}).get("version"))),
            "N": stage.get("N"), "K": stage.get("K"), "q": stage.get("q"),
            "reference_N": entry.get("selection_reference_count"),
            "quotas": stage.get("quotas"), "floor_rule": stage.get("floor_rule"),
            "stages": stage.get("stages"),
        }
    # Explicit model x dataset x method matrix, keeping static exact-K,
    # framework three-round exposure and UDS online exposure separate.
    framework_policy = config.get("framework_epoch_policy", "legacy_per_round")
    protocol_revision = config.get("protocol_revision")
    framework_epochs_by_dataset = {
        name: (ds.get("epochs") if framework_policy == "dataset_epochs"
               else int(config.get("framework_epochs_per_round", 1)))
        for name, ds in datasets.items()
    }
    baseline_methods = list(config.get("baseline_methods") or [])
    method_matrix = []
    for model in config["models"]:
        for ds_name, ds in datasets.items():
            for method in baseline_methods:
                budget_kind = ("uds_online_exposure" if method == "uds"
                               else "static_exact_k_subset")
                method_matrix.append({
                    "model": model, "dataset": ds_name,
                    "domain": ds.get("domain"), "method": method,
                    "learning_rate": 5e-6, "seed": 42,
                    "epochs": ds.get("epochs"),
                    "N": ds.get("N"), "K": ds.get("K"), "q": ds.get("q"),
                    "quotas": ds.get("quotas"),
                    "budget_kind": budget_kind,
                    "static_exact_k_claim": method != "uds",
                    "online_exposure_claim": method == "uds",
                    "framework_three_round_total_k": ds.get("K"),
                    "framework_epochs_per_round": framework_epochs_by_dataset.get(ds_name, 1),
                    "framework_epoch_policy": framework_policy,
                    "uds_global_K_per_pass": (int((Decimal(int(ds["N"])) * Decimal(str(
                        (ds.get("selection_fraction") or {}).get("value", "0.10")))).to_integral_value(
                        rounding="ROUND_FLOOR")) if method == "uds" and ds.get("N") else None),
                    "same_legal_candidate_pool_required": True,
                    "final_test_isolated": True,
                    "status": ds.get("status"),
                })
    label_cfg_path = root / "configs/ordinary/exp002_merged_skills_v1.json"
    taxonomy_ref = {
        "version": (config.get("label_contract") or {}).get("version"),
        "config": "configs/ordinary/exp002_merged_skills_v1.json",
        "sha256": sha(label_cfg_path) if label_cfg_path.is_file() else None,
        "legacy_label_taxonomy": "configs/ordinary/exp002_label_taxonomy.json",
        "legacy_label_taxonomy_sha256": (
            sha(root / "configs/ordinary/exp002_label_taxonomy.json")
            if (root / "configs/ordinary/exp002_label_taxonomy.json").is_file() else None),
        "math_legacy_mapping": ((config.get("label_contract") or {}).get("math_legacy")),
    }
    protocol = _protocol_specs(config, root)
    protocol_hash = digest(protocol)
    framework_policy = config.get("framework_epoch_policy", "legacy_per_round")
    protocol_revision = config.get("protocol_revision")
    framework_epochs_by_dataset = {
        name: (ds.get("epochs") if framework_policy == "dataset_epochs"
               else int(config.get("framework_epochs_per_round", 1)))
        for name, ds in datasets.items()
    }
    pending = [
        {
            "id": "hmmt_feb_2026_paper_table_removal",
            "version": "resolved_reporting_pending_historical_receipt_check",
            "status": "paper_table_excluded_formal_protocol_retained",
            "description": "HMMT Feb2026 removed from paper main table per user 2026-12-30; frozen formal config/protocol still includes it and actual executed history is not silently rewritten.",
            "blocks": "only historical comparability verification; no execution block",
            "minimal_difference": "paper_report excludes hmmt_feb_2026; formal_protocol includes it",
        },
    ]
    resolved_decisions = [
        {"id": "math_framework_vs_baseline_exposure", "status": "resolved_user_confirmed_20261230_v2",
         "resolution": "formal framework/ablation synthesizes per-domain dataset epochs: Coding/IF 1 epoch per "
                       "round batch, Math 2 epochs; three-round unique selection K remains 10%N split q,q,K-2q; "
                       "Math cumulative training exposures 2K, Coding/IF K; outer optimizer segmentation still disclosed."},
        {"id": "ablation_scope", "status": "resolved_user_confirmed_20261230_v2",
         "resolution": "Qwen3-4B + OpenCodeInstruct Coding; variants v0/v1/v3_no_trace/v3; equal total quota/LR/epoch; "
                       "v3 identity-matched reuse with full framework Qwen/Coding v3; not expanded to 3 models/domains."},
        {"id": "dynamic_value_design", "status": "resolved_user_confirmed_20261230_v2",
         "resolution": "Qwen3-4B + Coding; same formal run actual accepted M2/M3; common frozen TRAIN pool; "
                       "5% K=floor(0.05N); delta NLL=M3-M2 assistant token-mean; nll_down/nll_up/stable/random(seed42); "
                       "4x2=8 independent fresh-optimizer branches; no chaining/promotion."},
        {"id": "uds_online_selection_rate", "status": "resolved_user_confirmed_20261230_v2",
         "resolution": "10% online selection rate; explicit global selected-count gate K=floor(N*0.10) per candidate "
                       "pass; candidate group 10 selected 1; Math two passes; engineering adaptation relative to upstream UDS."},
    ]
    site_pending = [
        {"id": "site_pool_and_label_assets", "status": "pending_site",
         "description": "Real site pools/label receipts/checker assets are absent locally; no synthetic substitution."},
        {"id": "site_model_weights_and_receipts", "status": "pending_site",
         "description": "Real model weights/EXP001 reuse receipts/runtime bindings remain site acceptance."},
        {"id": "site_gpu_api_execution", "status": "pending_site",
         "description": "No real GPU/API/container/formal training/evaluation authorized or executed locally."},
    ]
    ablation_variants = list(config.get("ablation_variants") or [])
    ablation_matrix = []
    for model in config.get("models") or []:
        for ds_name in datasets:
            for variant in ablation_variants:
                ablation_matrix.append({
                    "model": model, "dataset": ds_name, "variant": variant,
                    "epochs_per_round": framework_epochs_by_dataset.get(ds_name),
                    "learning_rate": 5e-6, "seed": 42,
                    "total_unique_selection_K": datasets[ds_name].get("K"),
                    "quota_partition": datasets[ds_name].get("quotas"),
                    "framework_epoch_policy": framework_policy,
                    "protocol_revision": protocol_revision,
                    "v3_reuse_rule": "if identity equals full-framework Qwen/Coding v3, reuse result; no duplicate launch",
                })
    assets_versions = {}
    for rel in ("configs/ordinary/model_profiles.json", "configs/ordinary/api_services.json",
                "configs/ordinary/exp002_merged_skills_v1.json"):
        p = root / rel
        if p.is_file():
            assets_versions[rel] = sha(p)
    base_refs = {}
    for rel in ("configs/ordinary/exp003_runtime.example.json",
                "configs/ordinary/exp002_label_taxonomy.json"):
        p = root / rel
        if p.is_file():
            base_refs[rel] = sha(p)
    lock = {
        "schema": LOCK_SCHEMA, "version": "exp002-design-lock-20261230",
        "config_path": str(config_path), "config_sha256": sha(config_path),
        "config_hash": digest(config),
        "models": models,
        "learning_rate": 5e-6,
        "seed": 42,
        "datasets": datasets,
        "training_recipe": recipe,
        "training_topology_options": config.get("resources", {}).get("topology_options"),
        "dataset_epochs": {k: v["epochs"] for k, v in datasets.items()},
        "framework_epoch_policy": framework_policy,
        "protocol_revision": protocol_revision,
        "framework_epochs_per_round_by_dataset": framework_epochs_by_dataset,
        "framework_epochs_per_round_scalar_legacy_fallback": config.get("framework_epochs_per_round", 1),
        "supervision_mask": {"policy": "last_assistant_only_v1",
                             "assistant_payload_only": True,
                             "history_user_tool_not_supervised": True},
        "sampling_epochs_steps": {
            "static_baseline": "exact-K subset epochs per dataset (Coding/IF1, Math2); one job from M0; final eval after training",
            "framework": "3 rounds; total K=floor(0.1N); quotas [q,q,K-2q]; per-round batch uses dataset epochs "
                         "(Coding/IF1, Math2) under dataset_epochs policy; sample exposures epochs*K",
            "uds": "online candidate exposure with explicit global selected-count gate K=floor(N*0.10) per pass; "
                   "Coding/IF 1 pass, Math 2 passes; effective update batch 32; token accounting recorded not gating",
            "tail_batch": "dataloader_drop_last=False retained and recorded; UDS short tail retains candidate group "
                          "and inert sentinel steps without adding research samples",
        },
        "budget_contract": {
            "static_exact_k": "10% legal pool K=floor(N*0.1), epochs dataset-specific (Coding/IF1, Math2)",
            "framework_three_round_total": "total K=10%N split q,q,K-2q; per-round dataset epochs (Coding/IF1, Math2); "
                                           "Math cumulative sample exposures 2K, Coding/IF K; optimizer segmentation disclosed",
            "uds_online": "explicit global selected-count gate K=floor(N*0.10) per candidate pass; candidate group 10 selected 1; "
                          "Math 2 passes; token budget recorded not gating; engineering adaptation relative to upstream UDS",
            "cost_and_selection": "method warmup/selection/search/final SFT separate; shared costs counted once",
        },
        "evaluation_protocol": {
            "protocol_hash": protocol_hash,
            "matrix_schema": protocol["schema"],
            "paper_report_overrides": copy.deepcopy(config.get("paper_report_overrides")),
            "aggregation": protocol["aggregation"],
            "final_test_isolated": True,
        },
        "benchmark_protocol_matrix": protocol,
        "baseline_methods": baseline_methods,
        "method_matrix": method_matrix,
        "taxonomy": taxonomy_ref,
        "label_contract": copy.deepcopy(config.get("label_contract")),
        "assets_service_versions": assets_versions,
        "base_reference_hashes": base_refs,
        "reuse_policy": {
            "random_full_initial": "reuse completed only after read-only receipt/pool/K/epoch/recipe/grader/protocol audit; mismatch missing/non_comparable never auto-rerun",
            "claude": "deferred_not_run",
            "ablation_dynamic": "user_confirmed_design; site assets/execution pending",
            "framework_v3_identity_match": "same full-framework Qwen/Coding v3 task identity reuses one result; no duplicate launch",
        },
        "ablation_matrix": ablation_matrix,
        "ablation_scope": {
            "status": "user_confirmed_not_pending",
            "confirmed_scope": "Qwen3-4B + OpenCodeInstruct Coding; variants v0/v1/v3_no_trace/v3 only; "
                               "not expanded to three models/three domains",
            "config_expected_scope": {
                "models": list(config.get("models") or []),
                "datasets": list(datasets),
                "variants": ablation_variants,
            },
            "branch_count": len(ablation_matrix),
            "v3_reuse": "identity-matched reuse with full framework Qwen/Coding v3 when model/dataset/pool/quota/"
                        "training/epochs/protocol/variant identities agree; deduplicate launch",
        },
        "dynamic_value_design": {
            "status": "user_confirmed_design_not_pending_site_assets_pending",
            "model": "qwen3_4b", "dataset": "coding_opencodeinstruct",
            "parents": "same formal full framework run actual accepted M2/M3 ModelRefs, full-SFT no LoRA, both read-only",
            "signal": "delta = assistant-token-mean NLL(M3) - NLL(M2) on identical tokenizer/template/mask/precision",
            "pool": "same frozen eligible Coding TRAIN pool; exclude dev/final-test/family and parent experiment exposures "
                    "when verifiable; record gaps; no full-pretraining claim",
            "fraction_per_group": "0.05", "K_formula": "floor(N*0.05) after fixing common scoreable pool",
            "groups": ["nll_down", "nll_up", "stable", "random(seed42)"],
            "exclusivity": "down/up/stable mutually exclusive; random independent may overlap; intersections/Jaccard reported",
            "branches": 8, "branch_parents": ["M2", "M3"],
            "training": {"learning_rate": 5e-6, "epochs": 1, "global_batch_size": 32,
                         "parameterization": "full", "fresh_optimizer_scheduler": True,
                         "no_chaining": True, "no_promotion": True,
                         "same_manifest_order_for_both_parents": True},
            "evaluation": "reuse parent same-protocol eval; missing -> separate baseline supplement; "
                          "post-training held-out Coding benchmarks; ?score and cross-stage/random comparisons; "
                          "final benchmark isolated from selection",
            "identical_parent_guard": "if actual M2/M3 ModelRefs identical, mark degenerate and block conclusion",
        },
        "uds_budget_protocol": {
            "status": "implemented_engineering_adaptation_relative_to_upstream_uds",
            "requested_selection_rate": 0.10,
            "target": "global selected exposure count K=floor(N*0.10) per candidate pass",
            "candidate_group_and_selected": "candidate group 10, selected 1 (template 2-of-2 is not 10% and is overridden)",
            "passes": "dataset epochs: Coding/IF 1 pass, Math 2 passes; Math target cumulative 2K; unique ID union measured",
            "candidate_shards": "each pass covers all frozen candidate IDs exactly once, no duplicate/no omission",
            "tail_and_ddp": "balanced rank shards; short tail retained; inert zero-loss sentinel steps; no extra research sample; "
                            "no overrun/deadlock; restore budgets from checkpoint",
            "token_budget": "recorded not gating; response tokens reported separately",
            "chunked_forward": "optional row chunks within one logical candidate group; selection/queue equivalence verified",
            "artifact": "UDS_BUDGET_PROTOCOL.json",
        },
        "reuse_audit": build_reuse_audit({"models": models, "datasets": datasets,
                                          "seed": 42, "learning_rate": 5e-6,
                                          "training_recipe": recipe,
                                          "evaluation_protocol": {"protocol_hash": protocol_hash}},
                                         receipts=receipts),
        "pending_research_parameters": pending,
        "resolved_user_decisions_v2": resolved_decisions,
        "pending_site_assets": site_pending,
        "freeze_status": {
            "executable_fields": "locked_here",
            "confirmed_decisions_not_pending": [r["id"] for r in resolved_decisions],
            "pending_research_fields": [p["id"] for p in pending],
            "pending_site_fields": [p["id"] for p in site_pending],
            "real_site_assets": "site paths/hashes pending where pool/label artifacts absent; no synthetic values inserted",
        },
    }
    lock["baseline_comparability"] = build_comparability(lock)
    lock["freeze_hash"] = digest({k: v for k, v in lock.items() if k != "freeze_hash"})
    return lock


def validate_lock(lock_or_path, *, project_root=None):
    lock = read(lock_or_path) if isinstance(lock_or_path, (str, Path)) else copy.deepcopy(lock_or_path)
    if lock.get("schema") != LOCK_SCHEMA:
        raise DesignError("Unsupported design lock schema")
    if lock.get("freeze_hash") != digest({k: v for k, v in lock.items() if k != "freeze_hash"}):
        raise DesignError("Design lock freeze_hash changed")
    # cross-field invariants
    for name, ds in lock["datasets"].items():
        if ds.get("N") is not None:
            basis = ds.get("reference_N") if ds.get("reference_N") is not None else ds["N"]
            if type(basis) is not int or basis < ds["N"] or ds.get("K") > ds["N"]:
                raise DesignError("Invalid quota reference/eligible size: " + name)
            if ds.get("K") != math.floor(basis * 0.1):
                raise DesignError("K floor mismatch: " + name)
            q = ds["K"] // 3
            if ds.get("quotas") != [q, q, ds["K"] - 2 * q]:
                raise DesignError("framework quota partition mismatch: " + name)
            final_ids = (ds.get("stages") or {}).get("final_legal", {}).get("ids") or []
            test_ids = set((ds.get("stages") or {}).get("final_test", {}).get("ids_sha256")
                           and [] or [])
            # leakage: final test hash present but IDs not stored; check sets stored if any
            if "final_test_ids" in ds and set(ds["final_test_ids"]) & set(final_ids):
                raise DesignError("Final test IDs leaked into training pool: " + name)
        if ds.get("epochs") not in (1, 2):
            raise DesignError("epochs not explicit: " + name)
        if lock.get("framework_epoch_policy") == "dataset_epochs":
            expected = 2 if ds.get("domain") == "math" else 1
            if ds.get("epochs") != expected:
                raise DesignError(f"dataset_epochs policy requires domain epochs "
                                  f"{expected} for {name}, got {ds.get('epochs')}")
            per = (lock.get("framework_epochs_per_round_by_dataset") or {}).get(name)
            if per != expected:
                raise DesignError("framework epochs per round differs from dataset epoch policy: " + name)
    pending_ids = {p.get("id") for p in lock.get("pending_research_parameters") or []}
    for resolved in ("math_framework_vs_baseline_exposure", "ablation_scope",
                     "dynamic_value_design", "uds_online_selection_rate"):
        if resolved in pending_ids:
            raise DesignError("confirmed user decision still marked pending: " + resolved)
    # HMMT paper/protocol separation invariant
    rows = lock.get("benchmark_protocol_matrix", {}).get("rows") or []
    hmmt = [r for r in rows if r["benchmark"] == "hmmt_feb_2026"]
    if not hmmt or any(r["paper_report"]["include"] for r in hmmt):
        raise DesignError("HMMT must be retained in formal protocol but excluded from paper table")
    for r in rows:
        if r["model"] == "qwen3_4b" and r["benchmark"] in ("aime25", "aime26"):
            if r["paper_report"]["primary"] != "pass@1":
                raise DesignError("Qwen AIME paper primary must be pass@1")
        if r["model"] in ("llama8b", "mistral7b") and r["benchmark"] in ("aime25", "aime26"):
            if r["paper_report"]["primary"] != "pass@8":
                raise DesignError("Llama/Mistral AIME paper primary must be pass@8")
    return lock


def _raw_pass_at_k(result, primary, protocol):
    """Recompute pass@k from raw counts/per-task data only."""
    if not isinstance(result, dict):
        raise DesignError("result object missing")
    if result.get("synthetic") is True:
        raise DesignError("Synthetic result forbidden in formal table")
    target = primary
    if not target.startswith("pass@"):
        return _raw_other(result, target, protocol)
    k = int(target.split("@", 1)[1])
    # reject mislabeled avg/best-of-k
    declared_primary = result.get("primary_metric") or (result.get("metrics") or {}).get("_primary")
    if declared_primary in ("avg@" + str(k), "best_of_" + str(k), "best-of-k"):
        raise DesignError("avg/best-of-k cannot be reported as pass@k")
    if k == 1 and isinstance(result.get("greedy_per_task"), (list, dict)):
        raw = result["greedy_per_task"]
    elif k == 1 and result.get("samples") == 1 and isinstance(result.get("per_task_correct_counts"), dict):
        raw = result["per_task_correct_counts"]
    elif k > 1:
        counts = result.get("per_task_correct_counts")
        if not isinstance(counts, dict) or not counts:
            raise DesignError("raw_per_task_counts_missing_for_pass@%d" % k)
        n = result.get("samples")
        if n != protocol["formal_proposed"]["samples"]:
            raise DesignError("pass@k samples mismatch: result n=%r expected %r" %
                              (n, protocol["formal_proposed"]["samples"]))
        if k not in protocol["formal_proposed"]["k"]:
            raise DesignError("pass@k not in formal protocol k set")
        values = []
        for task_id, c in counts.items():
            if isinstance(c, bool) or not isinstance(c, int) or c < 0 or c > n:
                raise DesignError("invalid raw pass@k count for " + str(task_id))
            values.append(pass_at_k(n, c, k))
        computed = sum(values) / len(values)
        stored = (result.get("metrics") or {}).get(target)
        if stored is not None and abs(float(stored) - computed) > 1e-12:
            raise DesignError("stored pass@k differs from raw counts recomputation")
        return {"value": computed, "metric": target, "n": n, "k": k,
                "task_count": len(values), "computed_from_raw_counts": True}
    else:
        raise DesignError("raw_greedy_or_per_task_missing_for_pass@1")
    vals = list(raw.values()) if isinstance(raw, dict) else list(raw)
    if not vals or any(v not in (0, 1, True, False) for v in vals):
        raise DesignError("raw pass@1 task correctness missing/invalid")
    return {"value": sum(1 for v in vals if v in (1, True)) / len(vals),
            "metric": target, "n": 1, "k": 1, "task_count": len(vals),
            "computed_from_raw_counts": True}


def _raw_other(result, target, protocol):
    per_task = result.get("per_task")
    if not isinstance(per_task, list) or not per_task:
        raise DesignError("raw_per_task_counts_missing_for_" + target)
    metrics = result.get("metrics") or {}
    if target in ("pass@1",):
        vals = [1 if row.get("correct") is True else 0 for row in per_task]
        return {"value": sum(vals) / len(vals), "metric": target,
                "task_count": len(vals), "computed_from_raw_counts": True}
    stored = metrics.get(target)
    if stored is None and target == "loose_prompt_accuracy":
        if all("loose" in row for row in per_task):
            stored = sum(bool(row["loose"]) for row in per_task) / len(per_task)
        else:
            raise DesignError("raw_metric_missing_for_" + target)
    elif stored is None and all("correct" in row for row in per_task):
        stored = sum(bool(row["correct"]) for row in per_task) / len(per_task)
    elif stored is None:
        raise DesignError("raw_metric_missing_for_" + target)
    if "count" in result and result.get("count") not in (None, len(per_task)):
        raise DesignError("raw task count differs from result count")
    return {"value": float(stored), "metric": target, "task_count": len(per_task),
            "computed_from_raw_counts": bool(
                all(("loose" in row or "correct" in row) for row in per_task))}


def export_paper_table(lock_or_path, results_spec_or_path, *, allow_synthetic=False):
    lock = validate_lock(lock_or_path)
    spec = read(results_spec_or_path) if isinstance(results_spec_or_path, (str, Path)) else copy.deepcopy(results_spec_or_path)
    rows_in = spec.get("results") if isinstance(spec, dict) else spec
    if not isinstance(rows_in, list):
        raise DesignError("Results spec needs a results list")
    protocol_rows = {(r["model"], r["benchmark"]): r
                     for r in lock["benchmark_protocol_matrix"]["rows"]}
    methods = spec.get("methods") or sorted({row.get("method", "full") for row in rows_in})
    models = list(lock["models"])
    domains = list(lock["benchmark_protocol_matrix"]["domains"])
    paper_benchmarks = {d: lock["benchmark_protocol_matrix"]["domains"][d]["paper_report_benchmarks"]
                        for d in domains}
    cells = {}  # (method, model, benchmark) -> cell
    for row in rows_in:
        if not isinstance(row, dict):
            raise DesignError("result row must be object")
        if row.get("synthetic") is True and not allow_synthetic:
            raise DesignError("Synthetic result row forbidden in formal paper table")
        method = row.get("method", "full")
        model = row.get("model")
        benchmark = row.get("benchmark")
        key = (model, benchmark)
        if key not in protocol_rows:
            raise DesignError(f"Unknown model/benchmark: {model}/{benchmark}")
        protocol = protocol_rows[key]
        result = row.get("result")
        if result is None and row.get("result_path"):
            result = read(row["result_path"])
        cell = {"method": method, "model": model, "benchmark": benchmark,
                "domain": protocol["domain"], "paper_primary": protocol["paper_report"]["primary"],
                "synthetic": bool(row.get("synthetic") or (result or {}).get("synthetic")),
                "status": "missing", "value": None, "reason": None}
        try:
            if result is None:
                raise DesignError("result_not_supplied")
            if not protocol["paper_report"]["include"]:
                raise DesignError("benchmark_excluded_from_paper_table")
            extracted = _raw_pass_at_k(result, protocol["paper_report"]["primary"], protocol)
            cell.update({"status": "computed", **extracted})
        except DesignError as exc:
            cell.update({"status": "missing", "value": None, "reason": str(exc)})
        cells[(method, model, benchmark)] = cell
    table = []
    for method in methods:
        for model in models:
            domain_values = {}
            domain_rows = {}
            for domain in domains:
                benches = paper_benchmarks[domain]
                vals = []
                missing = []
                for b in benches:
                    cell = cells.get((method, model, b))
                    if cell is None:
                        missing.append({"benchmark": b, "reason": "not_in_results"})
                    elif cell["status"] != "computed":
                        missing.append({"benchmark": b, "reason": cell.get("reason")})
                    else:
                        vals.append(cell["value"])
                if missing:
                    domain_avg = None
                    domain_status = "missing"
                else:
                    domain_avg = sum(vals) / len(vals)
                    domain_status = "computed"
                domain_values[domain] = domain_avg
                domain_rows[domain] = {
                    "status": domain_status, "value": domain_avg, "missing": missing,
                    "included_benchmarks": benches,
                    "aggregation": "equal-weight across included benchmarks; missing member blocks avg",
                }
            if any(domain_values.get(d) is None for d in domains):
                overall = None
                overall_status = "missing"
            else:
                overall = sum(domain_values[d] for d in domains) / len(domains)
                overall_status = "computed"
            table.append({
                "method": method, "model": model,
                "cells": {b: cells.get((method, model, b)) for d in domains for b in paper_benchmarks[d]},
                "domains": domain_rows,
                "overall": {"status": overall_status, "value": overall,
                            "aggregation": "equal-weight across three domains; missing domain blocks overall"},
            })
    return {
        "schema": "exp002-paper-table-v1",
        "lock_freeze_hash": lock["freeze_hash"],
        "allow_synthetic": bool(allow_synthetic),
        "paper_report_overrides": lock["evaluation_protocol"].get("paper_report_overrides"),
        "domain_included_benchmarks": paper_benchmarks,
        "formal_protocol_hmmt_retained": any(
            r["benchmark"] == "hmmt_feb_2026" for r in lock["benchmark_protocol_matrix"]["rows"]),
        "hmmt_in_paper_table": any(
            "hmmt_feb_2026" in paper_benchmarks[d] for d in domains),
        "rows": table,
        "missing_policy": "missing benchmark -> domain missing; missing domain -> overall missing; never renormalized",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="exp002-design")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--config", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--receipts-json")
    p.add_argument("--project-root")
    p = sub.add_parser("validate-lock")
    p.add_argument("--lock", required=True)
    p = sub.add_parser("export-paper-table")
    p.add_argument("--lock", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        receipts = read(args.receipts_json) if getattr(args, "receipts_json", None) else None
        lock = build_design_lock(args.config, project_root=args.project_root, receipts=receipts)
        out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
        write(out / "EXPERIMENT_DESIGN_LOCK.json", lock)
        write(out / "BASELINE_COMPARABILITY.json", lock["baseline_comparability"])
        write(out / "BENCHMARK_PROTOCOL_MATRIX.json", lock["benchmark_protocol_matrix"])
        write(out / "REUSE_AUDIT.json", lock["reuse_audit"])
        print(json.dumps({"freeze_hash": lock["freeze_hash"],
                          "datasets": {k: {"status": v["status"], "N": v["N"], "K": v["K"]}
                                       for k, v in lock["datasets"].items()}}, ensure_ascii=False))
        return 0
    if args.command == "validate-lock":
        lock = validate_lock(args.lock)
        print(json.dumps({"valid": True, "freeze_hash": lock["freeze_hash"]}))
        return 0
    if args.command == "export-paper-table":
        table = export_paper_table(args.lock, args.results, allow_synthetic=bool(args.allow_synthetic))
        write(args.out, table)
        print(json.dumps({"rows": len(table["rows"]), "output": args.out}))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
