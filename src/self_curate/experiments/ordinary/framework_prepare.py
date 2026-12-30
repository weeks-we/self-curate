"""Prepare one skill-conditioned framework bundle from explicit server assets.

The command is deterministic and does not download weights/tokenizers, call a
model or start training.  It freezes the 10% quota, the per-skill development
set and the base program scaffold, writes the bundle, then runs the normal
server preflight so every missing asset is explicit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from self_curate.contracts import digest
from self_curate.contracts.program import parse_program
from self_curate.experiments.ordinary.common import read, sha, write
from self_curate.experiments.ordinary.exp003_bundle import make_bundle
from self_curate.experiments.ordinary.framework_skill_protocol import (
    DEV_PER_SKILL, freeze_training_pool, select_skill_dev, validate_label_rows,
)


def _rows(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def base_program(skills, size, seed=42):
    program = {
        "schema_version": "1", "program_id": "framework-base-program",
        "seed": int(seed), "output": "sample", "parent_id": None,
        "nodes": [
            {"id": "skills", "op": "SkillSelect", "inputs": ["eligible_pool"],
             "params": {"skills": list(skills), "match": "any",
                        "missing_policy": "exclude"}},
            {"id": "dedup", "op": "DedupSelect", "inputs": ["skills"],
             "params": {"mode": "exact"}},
            {"id": "sample", "op": "SampleSelect", "inputs": ["dedup"],
             "params": {"method": "uniform", "size": int(size),
                        "seed": int(seed), "missing_policy": "error"}},
        ],
    }
    parse_program(program)
    return program


def parse_framework_program(value):
    """Translate only the exact legacy scaffold, without rewriting frozen inputs."""
    if isinstance(value, dict) and value.get("program_id") == "framework-base-program":
        try:
            nodes = value["nodes"]
            if nodes[1]["params"] == {"key": "content_hash"}:
                current = base_program(nodes[0]["params"]["skills"],
                                       nodes[2]["params"]["size"], value["seed"])
                legacy = json.loads(json.dumps(current))
                legacy["nodes"][1]["params"] = {"key": "content_hash"}
                if digest(value) == digest(legacy):
                    return parse_program(current)
        except (KeyError, IndexError, TypeError, ValueError):
            pass  # Let the normal contract report malformed programs.
    return parse_program(value)


def prepare(*, config, output, rows_path, model_path, tokenizer, bindings,
            model_key, model_family, revision, skills, lengths_path=None,
            benchmark_ids=(), role_endpoint=None, role_model_id=None,
            initial_adapter=None, initial_adapter_hash=None,
            scoring_assets=None, dev_per_skill=DEV_PER_SKILL, seed=42,
            allow_oversize=False, test_profile=False, world_size=None, gpu_uuids=None,
            role_identity_check=None, role_gpu_uuid=None, compute_gpu_uuid=None,
            require_smoke=True):
    raw_rows = _rows(rows_path)
    from self_curate.experiments.ordinary.exp002_merged_labels import validate_framework_rows
    label_version = validate_framework_rows(raw_rows, skills=skills, source_path=rows_path)
    # Merged Coding8/IF6 consumed rows carry explicit eligibility/needs_review
    # flags.  Training pool and development holdout must use exactly the same
    # eligible rows as the label consumer; needs_review, unlabelable, missing,
    # IF task-only and non-selection rows stay in the audit but never enter
    # training or the skill development plan.
    eligibility_filter = None
    if any(("training_eligible" in row or "selection_eligible" in row
             or "needs_review" in row) for row in raw_rows):
        rows = [row for row in raw_rows
                if row.get("training_eligible") is True
                and row.get("selection_eligible") is True
                and not row.get("needs_review")
                and bool(row.get("skills"))]
        eligibility_filter = {
            "raw_rows": len(raw_rows), "eligible_rows": len(rows),
            "excluded_rows": len(raw_rows) - len(rows),
            "rule": "training_eligible is True and selection_eligible is True and not needs_review and skills nonempty",
            "status_counts": {
                str(status): sum(1 for row in raw_rows
                                 if str(row.get("label_status") or "unknown") == str(status))
                for status in sorted({str(row.get("label_status") or "unknown")
                                      for row in raw_rows})},
        }
    else:
        rows = raw_rows
    labels = validate_label_rows(rows, required_skills=skills)
    style = "style" in skills
    if style and labels["coverage"].get("style", 0) == 0:
        raise ValueError("style has no labelled data; keep it out of the executable "
                         "policy set instead of fabricating 20 tasks")
    lengths = {}
    if lengths_path:
        values = read(lengths_path)
        if values.get("schema") == "framework-token-lengths-v1":
            from .common import digest as receipt_digest, sha
            if (values.get("identity") != receipt_digest({k: v for k, v in values.items() if k != "identity"})
                    or values.get("pool_sha256") != sha(rows_path)
                    or values["missing"] or values["counted"] != len(rows)
                    or values["tokenizer"] != str(Path(tokenizer).resolve())
                    or values["tokenizer_hash"] != sha(Path(tokenizer) / "tokenizer.json")):
                raise ValueError("Length receipt incomplete or tokenizer changed")
            values = values["lengths"]
            if set(values) != {row["id"] for row in rows}:
                raise ValueError("Length receipt IDs differ from IF pool")
        lengths = {str(key): int(value) for key, value in values.items()}
    else:
        for row in rows:
            if row.get("length") is not None:
                lengths[row.get("record_id") or row["id"]] = int(row["length"])
    dev = select_skill_dev(rows, skills=skills, per_skill=dev_per_skill,
                           benchmark_ids=benchmark_ids, seed=seed)
    from self_curate.experiments.ordinary.exp002_label_linkage import (
        validate_framework_dev_linkage,
    )
    dev_linkage = validate_framework_dev_linkage(
        rows_path, skills, dev, label_version=label_version)
    if dev["gaps"]:
        raise ValueError("Per-skill development set is incomplete: " + str(dev["gaps"]))
    dev_ids = set(dev["unique_ids"])
    pool_rows = []
    for row in rows:
        item = dict(row)
        item.setdefault("record_id", row.get("id"))
        pool_rows.append(item)
    config_value = read(config)
    lora = dict(config_value.get("lora") or {})
    training = dict(config_value.get("training") or {})
    max_length = int(lora.get("max_length") or training.get("max_length", 8192))
    if allow_oversize:
        max_length = None
    elif not lengths:
        raise ValueError("Length admission needs a real per-model length file; "
                         "do not fall back to old Qwen lengths")
    pool = freeze_training_pool(pool_rows, max_length=max_length,
                                length_by_id=lengths,
                                excluded_ids=dev_ids,
                                benchmark_ids=benchmark_ids)
    if not pool["admitted_ids"]:
        raise ValueError("Training pool is empty after dedup/development split")
    output = Path(output)
    dev_path = output / "dev-rows.jsonl"
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    dev_rows = []
    for row in rows:
        if row["id"] not in dev_ids:
            continue
        messages = list(row.get("messages") or [])
        users = [item for item in messages if item.get("role") == "user"]
        assistants = [item for item in messages if item.get("role") == "assistant"]
        if not users or not assistants:
            raise ValueError("Development row needs user and assistant turns: "
                             + str(row.get("id")))
        item = dict(row)
        item["instruction"] = users[-1]["content"]
        item["output"] = assistants[-1]["content"]
        item["history"] = messages[:-2]
        dev_rows.append(item)
    dev_path.write_text("".join(json.dumps(row) + "\n" for row in dev_rows),
                        encoding="utf-8")
    program_path = output / "base-program.json"
    program = base_program(skills, pool["quotas"][0], seed=seed)
    write(program_path, program)
    profile = config_value["profile"]
    m = int(config_value.get("nice_rollouts", 1 if "lora" in profile else 4))
    assets = {
        "role_identity_check": role_identity_check,
        "world_size": world_size, "gpu_uuids": gpu_uuids,
        "pool": str(output / "frozen-pool"), "program": str(program_path),
        "bindings": str(bindings), "model_path": str(model_path),
        "tokenizer": str(tokenizer), "revision": str(revision),
        "skill_catalog": list(skills), "model_key": model_key,
        "model_family": model_family, "pool_size": len(pool["admitted_ids"]),
        "role_endpoint": role_endpoint, "role_model_id": role_model_id,
        "initial_adapter": initial_adapter,
        "initial_adapter_hash": initial_adapter_hash,
        "refresh_module": "self_curate.experiments.ordinary.framework_production_site",
        "if_generator_module": "self_curate.experiments.ordinary.framework_production_site",
        "if_checker_module": "self_curate.experiments.ordinary.framework_if_checker",
        "nice_evaluator_module": "self_curate.experiments.ordinary.framework_nice_evaluator",
        "if_dev_rows": str(dev_path), "if_dev_usage": str(output / "dev-usage.json"),
        "scoring_assets": dict(scoring_assets or {}),
        "role_gpu_uuid": role_gpu_uuid,
        "compute_gpu_uuid": compute_gpu_uuid,
    }
    admitted = set(pool["admitted_ids"])
    (output / "frozen-pool").mkdir(parents=True, exist_ok=True)
    frozen_pool_file = output / "frozen-pool" / "pool.jsonl"
    frozen_pool_file.write_text(
        "".join(json.dumps(row) + "\n" for row in rows
                if row["id"] in admitted), encoding="utf-8")
    (output / "dev-usage.json").write_text("{}\n", encoding="utf-8")
    calibration_summary = None
    raw_calibration = config_value.get("scoring_calibration")
    if raw_calibration is not None:
        from self_curate.experiments.ordinary.framework_scoring_assets import (
            build_scoring_calibration_binding, normalize_scoring_calibration_config,
        )
        calibration_cfg = normalize_scoring_calibration_config(
            raw_calibration, source=str(config))
        if calibration_cfg and calibration_cfg.get("enabled"):
            if not lengths_path:
                raise ValueError(
                    "Unattended/opt-in scoring calibration requires a frozen length receipt")
            cal_dir = output / "scoring-calibration"
            cal_dir.mkdir(parents=True, exist_ok=True)
            bench_file = cal_dir / "benchmark-excluded-ids.txt"
            bench_values = sorted({str(value).strip() for value in benchmark_ids
                                   if str(value).strip()})
            bench_file.write_text(
                "".join(value + "\n" for value in bench_values), encoding="utf-8")
            preview_file = cal_dir / "preview.json"
            write(preview_file, {
                "schema": "framework-scoring-calibration-preview-v1",
                "pool_sha256": sha(frozen_pool_file),
                "dev": dev,
            })
            from transformers import AutoTokenizer
            from self_curate.preparation.ordinary_tokenization import renderer
            tokenizer_obj = AutoTokenizer.from_pretrained(
                str(tokenizer), local_files_only=True)
            tokenizer_identity = renderer(tokenizer_obj).identity
            binding = build_scoring_calibration_binding(
                config, config_value, pool=frozen_pool_file, lengths=lengths_path,
                benchmark_ids=bench_file, preview=preview_file,
                tokenizer_path=tokenizer, tokenizer_identity=tokenizer_identity)
            assets["scoring_calibration"] = binding
            calibration_summary = {
                "mode": binding["mode"], "plan_identity": binding["plan_identity"],
                "pool_sha256": binding["pool_sha256"],
                "lengths_identity": binding["lengths_identity"],
                "benchmark_excluded_ids_sha256": binding["benchmark_excluded_ids_sha256"],
                "tokenizer_identity": binding["tokenizer_identity"],
                "config_sha256": binding["config_sha256"],
            }
    bundle = make_bundle(config, output / "bundle", assets=assets,
                         test_profile=bool(test_profile))
    from self_curate.experiments.ordinary.v3_production import (
        preflight_server_v3_bundle,
    )
    preflight = preflight_server_v3_bundle(
        output / "bundle" / "bundle.json",
        output=output / "preflight", require_smoke=require_smoke)
    quota_path = output / "quota.json"
    write(quota_path, {**pool, "dev": dev, "labels": {
        "rows": labels["rows"], "unique_ids": labels["unique_ids"],
        "coverage": labels["coverage"], "style_status": labels["style_status"],
        "join_key": labels["join_key"]}})
    summary = {
        "schema": "framework-skill-bundle-prepare-v1",
        "profile": profile, "model_key": model_key, "family": model_family,
        "revision": revision, "skills": list(skills),
        "nice_rollouts": m, "dev_per_skill": dev_per_skill,
        "pool_size": len(pool["admitted_ids"]), "K": pool["K"],
        "quotas": pool["quotas"], "quota_identity": pool["quota_identity"],
        "dev_identity": dev["identity"], "dev_unique": dev["unique_tasks"],
        "skill_catalog_version": label_version,
        "bundle": str(output / "bundle" / "bundle.json"),
        "bundle_identity": bundle["bundle_identity"],
        "label_version": label_version,
        "dev_plan_linkage": dev_linkage,
        **({"label_eligibility_filter": eligibility_filter}
           if eligibility_filter is not None else {}),
        "missing_assets": sorted(set(bundle["missing_assets"])
                                 | set(preflight["missing"])),
        "pending_before_formal": sorted(set(preflight.get("pending_before_formal") or ())),
        "preflight_status": preflight["status"],
        "identity": digest({"bundle": bundle["bundle_identity"],
                            "quota": pool["quota_identity"],
                            "dev": dev["identity"]}),
        **({"scoring_calibration": calibration_summary}
           if calibration_summary else {}),
    }
    write(output / "prepare.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--lengths")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--bindings", required=True)
    parser.add_argument("--world-size", type=int, choices=(1, 4, 8))
    parser.add_argument("--gpu-uuid", action="append")
    parser.add_argument("--role-gpu-uuid")
    parser.add_argument("--compute-gpu-uuid")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--skill", action="append", required=True)
    parser.add_argument("--benchmark-id", action="append", default=[])
    parser.add_argument("--role-endpoint")
    parser.add_argument("--role-model-id")
    parser.add_argument("--role-identity-check")
    parser.add_argument("--initial-adapter")
    parser.add_argument("--initial-adapter-hash")
    parser.add_argument("--scoring-assets")
    parser.add_argument("--dev-per-skill", type=int, default=DEV_PER_SKILL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-oversize", action="store_true")
    parser.add_argument("--test-profile", action="store_true")
    parser.add_argument("--allow-provisional-bindings", action="store_true",
                        help="Prepare a bundle whose bindings still await the real "
                             "framework smoke receipt (bootstrap only).")
    args = parser.parse_args(argv)
    scoring = read(args.scoring_assets) if args.scoring_assets else {}
    value = prepare(
        config=args.config, output=args.output, rows_path=args.rows,
        model_path=args.model_path, tokenizer=args.tokenizer,
        bindings=args.bindings, model_key=args.model_key,
        model_family=args.model_family, revision=args.revision,
        skills=list(args.skill), lengths_path=args.lengths,
        benchmark_ids=tuple(args.benchmark_id),
        role_identity_check=args.role_identity_check,
        role_endpoint=args.role_endpoint, role_model_id=args.role_model_id,
        initial_adapter=args.initial_adapter,
        initial_adapter_hash=args.initial_adapter_hash,
        scoring_assets=scoring, dev_per_skill=args.dev_per_skill,
        seed=args.seed, allow_oversize=args.allow_oversize,
        test_profile=args.test_profile, world_size=args.world_size, gpu_uuids=args.gpu_uuid,
        role_gpu_uuid=args.role_gpu_uuid, compute_gpu_uuid=args.compute_gpu_uuid,
        require_smoke=not args.allow_provisional_bindings)
    print(json.dumps(value, indent=2))
    return 0 if not value["missing_assets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
