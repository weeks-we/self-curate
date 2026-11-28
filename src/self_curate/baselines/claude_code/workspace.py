"""Materialize the agent workspace from handoff §11.3.

Layout (agent-writable only where marked):

    task.md                 prompt (written by the caller)
    data/pool_index.jsonl   IDs + safe statistics, no answers (read-only)
    manifests/pool.json     fingerprint, counts, K, feature list (read-only)
    tools/README.md         broker tool surface (read-only, no server code)
    feedback/history.jsonl  feedback returned so far (append)
    recipes/                agent-writable
    output/                 agent-writable

Answers are *not* copied by default: the agent must call ``read_samples`` so the
read budget is enforced.  Final-test data is refused if it would be visible.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..common import digest, write_json, write_jsonl
from ..errors import BaselineError, Codes

DIRECTORIES = ("data", "manifests", "tools", "feedback", "recipes", "output")


def materialize(
    root,
    pool,
    *,
    k,
    features=None,
    task_text=None,
    include_answers=False,
    forbidden_paths=(),
):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise BaselineError(Codes.INTEGRITY, "Agent workspace must be empty or absent", path=str(root))
    for forbidden in forbidden_paths:
        path = Path(forbidden).resolve()
        if path == root or root in path.parents or path in root.parents:
            raise BaselineError(
                Codes.INTEGRITY,
                "Final test data would be visible inside the agent workspace",
                path=str(path),
            )
    root.mkdir(parents=True, exist_ok=True)
    for name in DIRECTORIES:
        (root / name).mkdir(exist_ok=True)
    index = []
    for example in pool.examples():
        row = {
            "sample_id": example.sample_id,
            "skills": list(example.skills),
            "answer_chars": example.answer_chars,
            "answer_tokens": example.answer_tokens,
            "prompt_tokens": example.prompt_tokens,
        }
        if include_answers:
            row["prompt"] = example.prompt
            row["answer"] = example.answer
        index.append(row)
    write_jsonl(root / "data" / "pool_index.jsonl", index)
    manifest = {
        "schema": "baseline-agent-workspace-v1",
        "pool_fingerprint": pool.fingerprint(),
        "domain": pool.domain,
        "rows": len(pool),
        "k": int(k),
        "features": sorted((features or {}).keys()),
        "permissions": {
            "agent_writable": ["recipes", "output", "feedback/history.jsonl"],
            "read_only": ["data", "manifests", "tools"],
            "answers_in_index": bool(include_answers),
            "final_test_mounted": False,
        },
        "tools": [
            "describe_pool",
            "read_samples",
            "inspect_features",
            "materialize_selection",
            "evaluate_selection",
            "get_history",
            "finalize_selection",
        ],
        "workspace_hash": digest({"rows": [(row["sample_id"], row["answer_tokens"]) for row in index], "k": int(k)}),
    }
    write_json(root / "manifests" / "pool.json", manifest)
    (root / "tools" / "README.md").write_text(
        "\n".join(
            [
                "# Broker tools",
                "",
                "These tools are served by the external runner; no server code lives here.",
                "",
                *[f"- `{name}`" for name in manifest["tools"]],
                "",
                "The agent cannot raise its own read/evaluation budget, cannot add IDs",
                "outside the pool, and cannot rewrite samples. Final test is not mounted.",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    (root / "feedback" / "history.jsonl").write_text("", encoding="utf-8")
    if task_text:
        write_task(root, task_text)
    return manifest


def write_task(root, task_text):
    if "final_test" in task_text:
        raise BaselineError(Codes.INVALID_CONFIG, "Task text must not mention the final test")
    path = Path(root) / "task.md"
    path.write_text(task_text.rstrip() + "\n", encoding="utf-8", newline="\n")
    return path


def append_feedback(root, rows):
    path = Path(root) / "feedback" / "history.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def read_selection(root, filename="output/selection.json"):
    path = Path(root) / filename
    if not path.exists():
        raise BaselineError(Codes.NOT_RUN, "Agent produced no selection artifact", path=str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root, *, expected=None):
    root = Path(root)
    manifest_path = root / "manifests" / "pool.json"
    if not manifest_path.exists():
        raise BaselineError(Codes.INTEGRITY, "Workspace has no manifest", path=str(root))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected is not None:
        for key in ("pool_fingerprint", "k", "workspace_hash"):
            if manifest.get(key) != expected.get(key):
                raise BaselineError(Codes.STALE_CACHE, "Workspace belongs to another pool/K", field=key)
    if manifest.get("permissions", {}).get("final_test_mounted"):
        raise BaselineError(Codes.INTEGRITY, "Final test must never be mounted in an agent workspace")
    return manifest
