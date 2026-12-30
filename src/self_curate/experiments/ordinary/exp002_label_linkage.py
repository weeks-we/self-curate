"""Explicit linkage of merged Coding8/IF6 consumed label artifacts.

Formal/framework consumers must use the same versioned skill catalog,
prompt skill table and dev plan produced by ``exp002_merged_labels`` rather
than the legacy global skills.json/10-class mapping.  This module validates the
binding and returns the active contract for plan/lock/agent use.
"""
from __future__ import annotations

import json
from pathlib import Path

from self_curate.contracts import digest
from self_curate.experiments.ordinary.common import read, sha

MERGED_VERSION_PREFIX = "exp002-coding8-if6-"
MERGED_CONFIG = "configs/ordinary/exp002_merged_skills_v1.json"


class LabelLinkageError(ValueError):
    pass


def _root(project_root=None):
    return Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[4]


def _resolve(path, root):
    path = Path(path)
    return path if path.is_absolute() else root / path


def merged_contract_for_dataset(config, dataset_entry, *, project_root=None):
    """Return the declared merged-label contract or None for legacy/Math data."""
    root = _root(project_root)
    name = dataset_entry.get("name")
    mapping = dataset_entry.get("label_mapping") or {}
    configured = ((config.get("label_contract") or {}).get("datasets") or {}).get(name) or {}
    version = configured.get("version") or mapping.get("version")
    if not isinstance(version, str) or not version.startswith(MERGED_VERSION_PREFIX):
        return None
    config_path = configured.get("config") or MERGED_CONFIG
    consumed = configured.get("consumed_pool") or mapping.get("consumed_pool")
    catalog = configured.get("skill_catalog") or mapping.get("skill_catalog")
    dev_plan = configured.get("dev_plan") or mapping.get("dev_plan")
    if not consumed or not catalog or not dev_plan:
        raise LabelLinkageError(
            f"Merged label version {version} requires consumed_pool, skill_catalog and dev_plan paths for {name}")
    return {
        "version": version, "config_path": str(config_path),
        "consumed_pool": str(consumed), "skill_catalog": str(catalog),
        "dev_plan": str(dev_plan), "dataset": name,
        "root": str(root),
        "raw_config_path": mapping.get("path"),
        "source_mapping_version": mapping.get("version"),
    }


def validate_merged_contract(config, dataset_entry, *, project_root=None,
                             allow_synthetic=False):
    """Validate consumed artifacts, catalog/prompt table and dev plan linkage."""
    root = _root(project_root)
    contract = merged_contract_for_dataset(config, dataset_entry, project_root=root)
    if contract is None:
        return None
    reasons = []
    name = dataset_entry.get("name")
    # merged config authority
    merge_cfg_path = _resolve(contract["config_path"], root)
    merge_cfg = read(merge_cfg_path) if merge_cfg_path.is_file() else None
    if merge_cfg is None:
        reasons.append("label_merge_config_missing")
    else:
        if merge_cfg.get("version") != contract["version"]:
            reasons.append("label_merge_config_version_drift")
        domain = dataset_entry.get("domain")
        if domain not in (merge_cfg.get("domains") or {}):
            reasons.append("label_merge_domain_missing")
    consumed_dir = _resolve(contract["consumed_pool"], root)
    manifest_path = consumed_dir / "manifest.json"
    manifest = read(manifest_path) if manifest_path.is_file() else None
    if manifest is None:
        reasons.append("label_consumed_pool_missing")
        return {"status": "blocked", "reasons": reasons, **contract}
    if manifest.get("schema") != "exp002-merged-label-consumed-pool-v1":
        reasons.append("label_consumed_pool_schema")
    if manifest.get("version") != contract["version"]:
        reasons.append("label_consumed_version_drift")
    if manifest.get("domain") != dataset_entry.get("domain"):
        reasons.append("label_consumed_domain_drift")
    pool_path = consumed_dir / "pool.jsonl"
    if not pool_path.is_file() or sha(pool_path) != manifest.get("pool_sha256"):
        reasons.append("label_consumed_pool_hash_changed")
    catalog_path = _resolve(contract["skill_catalog"], root)
    dev_plan_path = _resolve(contract["dev_plan"], root)
    if catalog_path != consumed_dir / "skill-catalog.json":
        reasons.append("label_skill_catalog_path_not_consumed_catalog")
    if dev_plan_path != consumed_dir / "dev-plan.json":
        reasons.append("label_dev_plan_path_not_consumed_dev_plan")
    catalog = read(catalog_path) if catalog_path.is_file() else None
    dev_plan = read(dev_plan_path) if dev_plan_path.is_file() else None
    if catalog is None:
        reasons.append("label_skill_catalog_missing")
    else:
        if catalog.get("schema") != "exp002-merged-skill-catalog-v1":
            reasons.append("label_skill_catalog_schema")
        if catalog.get("version") != contract["version"]:
            reasons.append("label_skill_catalog_version_drift")
        if catalog.get("merge_config_hash") != manifest.get("merge_config_hash"):
            reasons.append("label_skill_catalog_merge_hash_drift")
        if catalog_path.is_file() and sha(catalog_path) != manifest.get("skill_catalog_sha256"):
            reasons.append("label_skill_catalog_hash_changed")
        table = catalog.get("prompt_skill_table") or []
        if not table or any(row.get("version") != contract["version"] for row in table):
            reasons.append("label_prompt_skill_table_version_drift")
        if list(catalog.get("requested_skills") or []) != [r.get("skill") for r in table]:
            reasons.append("label_prompt_skill_table_incomplete")
    if dev_plan is None:
        reasons.append("label_dev_plan_missing")
    else:
        if dev_plan.get("schema") != "exp002-merged-dev-plan-v1":
            reasons.append("label_dev_plan_schema")
        if dev_plan.get("version") != contract["version"]:
            reasons.append("label_dev_plan_version_drift")
        if dev_plan_path.is_file() and sha(dev_plan_path) != manifest.get("dev_plan_sha256"):
            reasons.append("label_dev_plan_hash_changed")
        unique = dev_plan.get("skill_ids") or {}
        all_ids = [i for ids in unique.values() for i in ids]
        if len(all_ids) != len(set(all_ids)) or int(dev_plan.get("unique_tasks", -1)) != len(set(all_ids)):
            reasons.append("label_dev_plan_duplicate_or_count_drift")
        if dev_plan.get("gaps") and not isinstance(dev_plan.get("gaps"), dict):
            reasons.append("label_dev_plan_gaps_invalid")
    if dataset_entry.get("label_mapping", {}).get("version") != contract["version"]:
        reasons.append("label_dataset_mapping_version_drift")
    # synthetic marker: consumed pool has no synthetic flag; reject missing formal marker only when required
    if not allow_synthetic and manifest.get("synthetic") is True:
        reasons.append("synthetic_label_consumed_pool_forbidden")
    return {"status": "verified" if not reasons else "blocked", "reasons": sorted(set(reasons)),
            **contract, "manifest_pool_sha256": manifest.get("pool_sha256"),
            "manifest_hash": digest(manifest),
            "skill_catalog_sha256": manifest.get("skill_catalog_sha256"),
            "dev_plan_sha256": manifest.get("dev_plan_sha256"),
            "label_version": manifest.get("version"),
            "training_eligible": manifest.get("training_eligible"),
            "prompt_skills": [r.get("skill") for r in (catalog or {}).get("prompt_skill_table") or []]}


def validate_framework_dev_linkage(rows_path, skills, dev, *, label_version, project_root=None):
    """For merged rows, require dev-plan.json to match the consumed plan."""
    if not isinstance(label_version, str) or not label_version.startswith(MERGED_VERSION_PREFIX):
        return None
    dev_plan_path = Path(rows_path).parent / "dev-plan.json"
    if not dev_plan_path.is_file():
        raise LabelLinkageError("Merged framework rows require consumed dev-plan.json")
    saved = read(dev_plan_path)
    if saved.get("version") != label_version:
        raise LabelLinkageError("Framework rows/dev-plan label version drift")
    if saved.get("identity") != dev.get("identity"):
        raise LabelLinkageError("Framework dev selection differs from consumed dev-plan identity")
    if list(saved.get("skills") or []) != list(skills):
        raise LabelLinkageError("Framework skills differ from consumed dev-plan skills")
    if saved.get("gaps") != dev.get("gaps"):
        raise LabelLinkageError("Framework dev gaps differ from consumed dev-plan")
    return {"dev_plan_sha256": sha(dev_plan_path), "version": saved["version"],
            "identity": saved["identity"], "unique_tasks": saved.get("unique_tasks"),
            "gaps": saved.get("gaps") or {}}
