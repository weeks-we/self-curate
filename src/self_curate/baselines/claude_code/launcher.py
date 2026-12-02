"""Run the real ``claude`` CLI, or refuse.

Design rules enforced here:

* Exact CLI version and model ID are recorded, never an auto-updating alias.
* No shell; argument vector only.
* ``--max-budget-usd`` and ``--max-turns`` are *client-side* limits.  The run
  ledger remains the authority and the caller must reserve headroom.
* A hard USD budget is mandatory before launch; a run without a reported cost is
  recorded as unverified and cannot be used as a formal result.
* One workspace selects one dataset once; the selection is model-independent and
  is reused by every student model.
* Credentials come from the environment and are never written to configs or logs.
* The workspace may not contain the final test set.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from ..common import digest, write_json
from ..errors import BaselineError, Codes


def check_cli(cli_path="claude"):
    resolved = shutil.which(cli_path)
    if resolved is None:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "Claude Code CLI is not installed on this machine; mock runs only",
            cli=cli_path,
        )
    try:
        completed = subprocess.run([resolved, "--version"], capture_output=True, text=True, timeout=30)
    except OSError as exc:
        raise BaselineError(Codes.BLOCKED_RESOURCE, "Cannot execute the Claude CLI", error=str(exc)) from exc
    if completed.returncode != 0:
        raise BaselineError(
            Codes.BLOCKED_RESOURCE,
            "`claude --version` failed",
            exit_code=completed.returncode,
            stderr=completed.stderr[:300],
        )
    return {"path": resolved, "version": completed.stdout.strip() or completed.stderr.strip()}


def build_command(*, cli_path, task_text, model_id, max_turns, max_cost_usd, output_format="json", extra_args=()):
    if not model_id or "<" in str(model_id):
        raise BaselineError(Codes.INVALID_CONFIG, "An exact controller model ID is required (no alias)", value=model_id)
    if not isinstance(max_turns, int) or max_turns < 1:
        raise BaselineError(Codes.INVALID_CONFIG, "max_turns must be a positive integer")
    if max_cost_usd is not None and (not isinstance(max_cost_usd, (int, float)) or max_cost_usd <= 0):
        raise BaselineError(Codes.INVALID_CONFIG, "max_cost_usd must be positive or null")
    if output_format not in ("json", "stream-json", "text"):
        raise BaselineError(Codes.INVALID_CONFIG, "Unsupported output format", value=output_format)
    command = [
        cli_path,
        "-p",
        task_text,
        "--model",
        str(model_id),
        "--output-format",
        output_format,
        "--max-turns",
        str(max_turns),
    ]
    if max_cost_usd is not None:
        command += ["--max-budget-usd", str(max_cost_usd)]
    command += list(extra_args)
    return command


class ClaudeCodeAgent:
    method = "claude_code_fixed_pool"
    selection_mode = "agent"

    def __init__(
        self,
        *,
        workspace,
        model_id,
        cli_path="claude",
        max_turns=30,
        max_cost_usd=None,
        timeout_seconds=3600,
        output_format="json",
        extra_args=(),
        forbidden_paths=(),
        env_keys=("ANTHROPIC_API_KEY",),
        process_env=None,
        provider="anthropic",
        ledger=None,
        max_searches=1,
        max_input_tokens=None,
        max_output_tokens=None,
    ):
        self.workspace = Path(workspace)
        self.model_id = model_id
        self.cli_path = cli_path
        self.max_turns = int(max_turns)
        self.max_cost_usd = max_cost_usd
        self.timeout_seconds = int(timeout_seconds)
        self.output_format = output_format
        self.extra_args = tuple(extra_args)
        self.forbidden_paths = tuple(forbidden_paths)
        self.env_keys = tuple(env_keys)
        self.process_env = process_env
        self.provider = provider
        self.ledger = ledger
        self.max_searches = int(max_searches)
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.sessions = []

    def identity(self):
        return {
            "method": self.method,
            "model_id": self.model_id,
            "cli_path": self.cli_path,
            "max_turns": self.max_turns,
            "max_cost_usd": self.max_cost_usd,
            "max_searches": self.max_searches,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "selection_scope": "per_dataset_once",
            "model_dependence": "none",
            "output_format": self.output_format,
            "workspace": str(self.workspace),
        }

    def preflight(self):
        from ..offline import enabled as offline_enabled

        if self.max_cost_usd is None or float(self.max_cost_usd) <= 0:
            raise BaselineError(
                Codes.INVALID_CONFIG,
                "A hard USD budget (max_cost_usd) must be set before launching the agent",
            )
        if len(self.sessions) >= self.max_searches:
            raise BaselineError(
                Codes.BUDGET_EXHAUSTED,
                "This dataset already consumed its one-time selection budget",
                searches=len(self.sessions),
                max_searches=self.max_searches,
            )
        if offline_enabled():
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Offline mode: the Claude CLI needs network; run the mock broker or skip this baseline",
            )
        cli = check_cli(self.cli_path)
        if not self.workspace.exists():
            raise BaselineError(Codes.INVALID_CONFIG, "Agent workspace does not exist", path=str(self.workspace))
        for forbidden in self.forbidden_paths:
            path = Path(forbidden).resolve()
            workspace = self.workspace.resolve()
            if path == workspace or workspace in path.parents or path in workspace.parents:
                raise BaselineError(
                    Codes.INTEGRITY,
                    "Final test data would be visible to the agent; refuse to launch",
                    path=str(path),
                )
        missing = [key for key in self.env_keys if not os.environ.get(key)]
        if missing:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Controller credentials are not present in the environment",
                missing=missing,
            )
        return cli

    def run(self, task_text, *, session_id=None, run_dir=None, resume=False):
        cli = self.preflight()
        command = build_command(
            cli_path=cli["path"],
            task_text=task_text,
            model_id=self.model_id,
            max_turns=self.max_turns,
            max_cost_usd=self.max_cost_usd,
            output_format=self.output_format,
            extra_args=self.extra_args,
        )
        if resume:
            if not session_id:
                raise BaselineError(Codes.INVALID_CONFIG, "Resume requires the exact session id, never 'most recent'")
            command += ["--resume", session_id]
        run_dir = Path(run_dir or (self.workspace / "runs" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        record = {
            "cli": cli,
            "model_id": self.model_id,
            "provider": self.provider,
            "cash_charge_usd": None,
            "cost_basis": "CLI estimate, not Go subscription/cash receipt" if self.provider == "opencode_go" else "CLI reported cost",
            "command_sha256": digest(command[1:]),
            "task_sha256": digest(task_text),
            "started_unix": int(started),
            "resume": bool(resume),
            "session_id": session_id,
        }
        try:
            completed = subprocess.run(
                command,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=self.process_env,
            )
        except subprocess.TimeoutExpired as exc:
            record.update({"status": "timeout", "timeout_seconds": self.timeout_seconds})
            write_json(run_dir / "launch.json", record)
            raise BaselineError(Codes.BUDGET_EXHAUSTED, "Claude CLI exceeded its wall-clock limit") from exc
        stdout_path = run_dir / "stdout.txt"
        stderr_path = run_dir / "stderr.txt"
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        returned_session = None
        returned_model = None
        cost = None
        usage = {}
        if self.output_format in ("json", "stream-json"):
            try:
                payload = json.loads(completed.stdout) if self.output_format == "json" else None
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                returned_session = payload.get("session_id")
                returned_model = payload.get("model")
                cost = payload.get("total_cost_usd")
                usage = payload.get("usage") or {}
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        cache_read_tokens = usage.get("cache_read_input_tokens")
        spent_before = sum(float(row.get("reported_cost_usd") or 0) for row in self.sessions)
        if cost is None:
            budget_status = "cost_not_reported"
        elif spent_before + float(cost) > float(self.max_cost_usd):
            budget_status = "exceeded"
        else:
            budget_status = "within_budget"
        record.update(
            {
                "status": "completed" if completed.returncode == 0 else "failed",
                "exit_code": completed.returncode,
                "wall_seconds": round(time.time() - started, 3),
                "returned_session_id": returned_session,
                "returned_model": returned_model,
                "reported_cost_usd": cost,
                "spent_before_usd": spent_before,
                "hard_budget_usd": self.max_cost_usd,
                "budget_status": budget_status,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_input_tokens": cache_read_tokens,
                },
                "stdout_sha256": digest(completed.stdout),
                "stderr_tail": completed.stderr[-1000:],
            }
        )
        write_json(run_dir / "launch.json", record)
        self.sessions.append(record)
        if self.ledger is not None:
            self.ledger.append(
                "controller_call",
                controller_model=self.model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_input_tokens=cache_read_tokens,
                cost_usd=cost,
                cumulative_cost_usd=spent_before + float(cost or 0),
                hard_budget_usd=self.max_cost_usd,
                budget_status=budget_status,
                session_id=returned_session,
            )
        if completed.returncode != 0:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Claude CLI exited nonzero; inspect the recorded logs",
                exit_code=completed.returncode,
                run_dir=str(run_dir),
            )
        if cost is None:
            raise BaselineError(
                Codes.BLOCKED_RESOURCE,
                "Claude CLI did not report cost; a hard budget cannot be verified",
                run_dir=str(run_dir),
            )
        if budget_status == "exceeded":
            raise BaselineError(
                Codes.BUDGET_EXHAUSTED,
                "Claude CLI exceeded the hard USD budget",
                reported_cost_usd=cost,
                spent_before_usd=spent_before,
                hard_budget_usd=self.max_cost_usd,
                run_dir=str(run_dir),
            )
        if self.max_input_tokens is not None and input_tokens is not None and int(input_tokens) > int(self.max_input_tokens):
            raise BaselineError(
                Codes.BUDGET_EXHAUSTED,
                "Claude CLI exceeded the input-token cap",
                input_tokens=input_tokens,
                max_input_tokens=self.max_input_tokens,
            )
        if self.max_output_tokens is not None and output_tokens is not None and int(output_tokens) > int(self.max_output_tokens):
            raise BaselineError(
                Codes.BUDGET_EXHAUSTED,
                "Claude CLI exceeded the output-token cap",
                output_tokens=output_tokens,
                max_output_tokens=self.max_output_tokens,
            )
        return record

    # -- SearchController ------------------------------------------------
    def propose(self, state, history, ctx):
        """One full agent session; the result must be a finalized selection artifact."""
        task_text = state.get("task_text")
        if not task_text:
            raise BaselineError(Codes.INVALID_CONFIG, "propose() needs the rendered task text in state")
        record = self.run(task_text, session_id=state.get("session_id"), run_dir=state.get("run_dir"), resume=bool(state.get("session_id")))
        output_file = Path(state.get("output_file") or (self.workspace / "output" / "selection.json"))
        if not output_file.exists():
            raise BaselineError(
                Codes.NOT_RUN,
                "Agent finished but produced no selection artifact",
                expected=str(output_file),
            )
        return json.loads(output_file.read_text(encoding="utf-8"))
