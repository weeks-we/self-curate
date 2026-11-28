"""Upstream pins via the GitHub tree API.

A git blob sha (sha1 over ``blob <len>\\0`` + content) identifies the exact file
at the pinned commit without downloading it.  That is enough to prove *identity*
for the audit, and it is what this module persists.  ``--fetch-content`` also
stores sha256 when the network allows; a partial content fetch never erases the
tree-based pin.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

from .common import write_json
from .errors import BaselineError, Codes

SCHEMA = "baseline-upstream-lock-v2"

REPOSITORIES = {
    "superfiltering": {
        "repo": "https://github.com/tianyi-lab/Superfiltering",
        "commit": "f0764afa536ec910b994d1d6aa2b883354505f4f",
        "files": [
            "code_ifd/data_analysis.py",
            "code_ifd/put_analysis_to_data.py",
            "code_ifd/select_data.py",
            "scripts/step1_select_data_analysis_gpt2.sh",
            "scripts/step3_select_data.sh",
        ],
    },
    "less": {
        "repo": "https://github.com/princeton-nlp/LESS",
        "commit": "8abf9628b9a814ac3045445eebc8ba3c908fdc78",
        "files": [
            "less/data_selection/collect_grad_reps.py",
            "less/data_selection/matching.py",
            "less/data_selection/get_info.py",
            "less/data_selection/write_selected_data.py",
            "less/scripts/train/warmup_lora_train.sh",
            "less/scripts/train/base_training_args.sh",
            "less/scripts/data_selection/matching.sh",
            "run/unnormalized_grad/matching.sh",
        ],
    },
    "nice": {
        "repo": "https://github.com/JTWang2000/NICE",
        "commit": "9516c140158299e5d5c3ba82e235ed2d69132ed0",
        "files": [
            "nice/data_selection/collect_grad_reps.py",
            "nice/data_selection/matching_nice.py",
            "nice/data_selection/write_selected_data.py",
            "running_commands.sh",
            "nice/scripts/get_info/grad/get_eval_generations.sh",
        ],
    },
    "uds": {
        "repo": "https://github.com/gfyddha/UDS",
        "commit": "ca7fd019ecfd1d3cacccfef6bebce84787e68343",
        "files": ["UDSamplingTrainer.py", "finetune.py", "scripts/run_mmlu.sh"],
    },
    "autoselection": {
        "repo": "https://github.com/w253/AutoSelection",
        "commit": "28be1ffb84fa7d1870de18c66d170ba279cdd80a",
        "files": [
            "examples/recipes/operator_catalog.yaml",
            "src/recipe_sandbox/search/budgeted_search.py",
            "src/recipe_sandbox/surrogate/model.py",
            "src/recipe_sandbox/feedback/state_vector.py",
            "src/recipe_sandbox/evaluation/lora_evaluator.py",
            "runs/run_mcts_e2e.sh",
        ],
    },
}

LICENSE_HINTS = (
    ("Apache License", "Apache-2.0"),
    ("MIT License", "MIT"),
    ("Permission is hereby granted, free of charge", "MIT"),
    ("GNU AFFERO GENERAL PUBLIC LICENSE", "AGPL"),
    ("GNU GENERAL PUBLIC LICENSE", "GPL"),
    ("BSD 3-Clause", "BSD-3-Clause"),
    ("Creative Commons", "CC"),
)


def _request(url, *, timeout):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "self-curate-upstream-lock",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read()


def _tree(repo, commit, timeout):
    slug = repo.split("github.com/", 1)[1]
    url = f"https://api.github.com/repos/{slug}/git/trees/{commit}?recursive=1"
    status, payload = _request(url, timeout=timeout)
    body = json.loads(payload.decode("utf-8"))
    if body.get("truncated"):
        raise BaselineError(Codes.NOT_RUN, "GitHub tree listing was truncated", repo=repo)
    return status, {row["path"]: row for row in body.get("tree", []) if row.get("type") == "blob"}


def _detect_license(text):
    for needle, spdx in LICENSE_HINTS:
        if needle in text:
            return spdx
    return None


def refresh(output, *, timeout=20, fetch_content=False, log=print):
    lock = {
        "schema": SCHEMA,
        "vendored": False,
        "verification": {
            "method": "GitHub tree API at the pinned commit; git blob sha (sha1 object id) per file",
            "git_blob_sha_persisted": True,
            "sha256_persisted": False,
        },
        "repositories": {},
    }
    missing = []
    for method, entry in REPOSITORIES.items():
        repo, commit = entry["repo"], entry["commit"]
        record = {"repo": repo, "commit": commit, "files": {}}
        try:
            status, tree = _tree(repo, commit, timeout)
            record["tree_http_status"] = status
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            missing.extend(f"{method}:*")
            log(f"{method} TREE ERROR {exc}")
            lock["repositories"][method] = record
            continue
        license_candidates = [path for path in tree if path.lower() in ("license", "license.md", "license.txt", "copying")]
        license_path = license_candidates[0] if license_candidates else None
        record["license"] = {"path": license_path, "spdx_detected": None}
        if license_path:
            record["license"]["git_blob_sha"] = tree[license_path]["sha"]
            record["license"]["size"] = tree[license_path]["size"]
            if fetch_content:
                try:
                    raw = f"https://raw.githubusercontent.com/{repo.split('github.com/')[1]}/{commit}/{license_path}"
                    _, payload = _request(raw, timeout=timeout)
                    record["license"]["sha256"] = hashlib.sha256(payload).hexdigest()
                    record["license"]["spdx_detected"] = _detect_license(payload.decode("utf-8", "replace"))
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    record["license"]["content_error"] = f"{type(exc).__name__}: {exc}"
        for path in entry["files"]:
            row = tree.get(path)
            if row is None:
                record["files"][path] = {"error": "not present at this commit"}
                missing.append(f"{method}:{path}")
                log(f"{method} {path} MISSING")
                continue
            record["files"][path] = {
                "git_blob_sha": row["sha"],
                "size": row["size"],
                "blob_url": row["url"],
                "raw_url": f"https://raw.githubusercontent.com/{repo.split('github.com/')[1]}/{commit}/{path}",
            }
            log(f"{method} {path} blob={row['sha'][:12]} size={row['size']}")
            if fetch_content:
                try:
                    _, payload = _request(record["files"][path]["raw_url"], timeout=timeout)
                    record["files"][path]["sha256"] = hashlib.sha256(payload).hexdigest()
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    record["files"][path]["content_error"] = f"{type(exc).__name__}: {exc}"
        lock["repositories"][method] = record
    lock["verification"]["sha256_persisted"] = bool(lock["repositories"]) and all(
        "sha256" in row
        for record in lock["repositories"].values()
        for row in record.get("files", {}).values()
        if "git_blob_sha" in row
    )
    lock["claude_code"] = {
        "repo": "https://code.claude.com/docs/en/cli-reference",
        "commit": None,
        "vendored": False,
        "pinned_at_runtime": ["claude --version", "claude --help", "returned model field", "reported total_cost_usd"],
        "note": "Commercial CLI; no public source snapshot is claimed.",
    }
    if missing:
        lock["verification"]["missing"] = missing
    write_json(Path(output), lock)
    if missing:
        raise BaselineError(
            Codes.NOT_RUN,
            "Upstream lock is incomplete; fix the paths or fetch the pinned commit",
            missing=missing,
            path=str(output),
        )
    return lock
