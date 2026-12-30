"""Minimal real-server guided-role acceptance entry (Qwen3-4B first).

This module launches only its own vLLM service on one user-specified GPU UUID,
forwards every request through a transparent recording proxy, reuses the
existing GuidedSteps/SmolSharedRoleClient/RoleRuntime/EvidenceToolbox/
LevalSession validators and frozen server evidence, and records bounded real
model requests/tool calls/tokens/time.  It never scripts model responses,
re-evaluates development data, computes gradients, trains or runs full search.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

from self_curate.agents.context import ContextPolicy, TokenAccount, tokenizer_counter
from self_curate.agents.dispatch_budget import (
    DispatchBudget, DispatchBudgetExceeded,
)
from self_curate.agents.response_validation import ProviderResponseRejected
from self_curate.agents.guided_steps import GuidedSteps
from self_curate.agents.lopt_tasks import (
    validate_initial_program, validate_inner_revision, validate_round_policy,
)
from self_curate.agents.ordinary import _tool_definitions, build_runtime
from self_curate.agents.prompts import load_prompts
from self_curate.agents.runtime import RoleRuntime
from self_curate.agents.smol_client import SmolSharedRoleClient
from self_curate.agents.stage_artifacts import ArtifactStore
from self_curate.agents.stage_protocol import build_work
from self_curate.analysis.evidence import (
    EvidenceToolbox, LiveToolbox, _report_hash, validate_report,
    validate_skill_feedback,
)
from self_curate.analysis.sessions import LevalSession
from self_curate.contracts import ContractError, ModelRef, digest
from self_curate.experiments.ordinary.common import write
from self_curate.experiments.ordinary.device_env import (
    child_env, process_group_pids, terminate_process_group,
)
from self_curate.experiments.ordinary.guided_acceptance_evidence import (
    EXPECTED_CASES, AcceptanceBlocked, AcceptanceError,
    fingerprint_tree, compare_fingerprints, inspect_old_run,
    load_acceptance_config, load_frozen_evidence, validate_output_isolation,
    verify_read_hashes,
)
from self_curate.experiments.ordinary.guided_acceptance_proxy import (
    RecordingProxy, direct_urlopen, _summarize_request,
)
from self_curate.experiments.ordinary.model_profiles import (
    MODEL_PROFILES, ModelProfileError, build_vllm_launch_args, profile,
    validate_launch_environment, validate_model_directory,
    validate_repo_configs, validate_tokenizer_profile,
)


_GIB = 1024 ** 3
_GPU_RE = re.compile(r"^GPU-[A-Za-z0-9-]+$")
_SAFE_CASE = re.compile(r"^[a-z0-9_]+$")


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def resolve_settings(config, *, environ=None, overrides=None):
    env = os.environ if environ is None else environ
    ov = dict(overrides or {})

    def pick(name, env_name, *, required=True):
        value = ov.get(name)
        if value in (None, ""):
            value = env.get(env_name)
        if required and value in (None, ""):
            raise AcceptanceBlocked("Missing explicit acceptance setting",
                                    setting=name, env=env_name)
        return value

    profile_key = pick("model_profile", "GUIDED_ACCEPT_MODEL_PROFILE", required=False) \
        or config["acceptance_profile"]
    if profile_key not in MODEL_PROFILES:
        raise AcceptanceBlocked("Unknown acceptance model profile", profile=profile_key)
    if profile_key not in config["enabled_for_run"]:
        raise AcceptanceBlocked("Model profile is not enabled by acceptance config",
                                profile=profile_key,
                                enabled=config["enabled_for_run"])
    expected = profile(profile_key)
    model_path = pick("model_path", "GUIDED_ACCEPT_MODEL_PATH")
    tokenizer = pick("tokenizer", "GUIDED_ACCEPT_TOKENIZER")
    pool = pick("pool", "GUIDED_ACCEPT_POOL")
    source_run = pick("source_run", "GUIDED_ACCEPT_SOURCE_RUN")
    gpu_uuid = pick("gpu_uuid", "GUIDED_ACCEPT_GPU_UUID")
    role_model_id = pick("role_model_id", "GUIDED_ACCEPT_ROLE_MODEL_ID")
    base_model_id = pick("base_model_id", "GUIDED_ACCEPT_BASE_MODEL_ID", required=False) \
        or profile_key
    revision = pick("revision", "GUIDED_ACCEPT_REVISION", required=False) \
        or expected["revision"]
    if revision != expected["revision"]:
        raise AcceptanceBlocked("Revision differs from explicit model profile",
                                expected=expected["revision"], actual=revision)
    port_raw = pick("port", "GUIDED_ACCEPT_PORT")
    try:
        port = int(str(port_raw))
    except Exception as exc:
        raise AcceptanceBlocked("GUIDED_ACCEPT_PORT must be an integer",
                                value=port_raw) from exc
    if not 0 < port < 65536:
        raise AcceptanceBlocked("Acceptance port is outside 1..65535", port=port)
    output = pick("output", "GUIDED_ACCEPT_OUTPUT")
    adapter = pick("adapter", "GUIDED_ACCEPT_ADAPTER", required=False)
    adapter_hash = pick("adapter_hash", "GUIDED_ACCEPT_ADAPTER_HASH", required=False)
    dev_report = pick("dev_report", "GUIDED_ACCEPT_DEV_REPORT", required=False)
    flow_dir = pick("flow_dir", "GUIDED_ACCEPT_FLOW_DIR", required=False)
    nice_report = pick("nice_report", "GUIDED_ACCEPT_NICE_REPORT", required=False)
    program = pick("program", "GUIDED_ACCEPT_PROGRAM", required=False)
    raw_old = ov.get("old_runs")
    if raw_old in (None, ""):
        raw_old = env.get("GUIDED_ACCEPT_OLD_RUNS", "")
    if isinstance(raw_old, str):
        old_runs = [item.strip() for item in re.split(r"[;,\n]+", raw_old) if item.strip()]
    elif isinstance(raw_old, (list, tuple)):
        old_runs = [str(item).strip() for item in raw_old if str(item).strip()]
    else:
        raise AcceptanceBlocked("GUIDED_ACCEPT_OLD_RUNS must be text or a list")
    old_runs = list(dict.fromkeys([str(Path(source_run))] + old_runs))
    domain_raw = pick("domain", "GUIDED_ACCEPT_DOMAIN", required=False) or "if"
    from self_curate.agents.knowledge_forms import resolve_domain
    try:
        domain = resolve_domain(bundle_domain=domain_raw)
    except Exception as exc:
        raise AcceptanceBlocked("Acceptance domain is invalid", domain=domain_raw,
                                error=str(exc)) from exc
    if not _GPU_RE.fullmatch(str(gpu_uuid)):
        raise AcceptanceBlocked("GUIDED_ACCEPT_GPU_UUID must start with GPU- and name one UUID",
                                gpu_uuid=gpu_uuid)
    if "," in str(gpu_uuid):
        raise AcceptanceBlocked("Exactly one GPU UUID is allowed", gpu_uuid=gpu_uuid)
    for name, value in (("model_path", model_path), ("tokenizer", tokenizer),
                        ("pool", pool), ("source_run", source_run),
                        ("output", output)):
        if not value:
            raise AcceptanceBlocked("Missing acceptance path", field=name)
    if not Path(model_path).is_dir():
        raise AcceptanceBlocked("Model path is missing", path=str(model_path))
    if not Path(tokenizer).is_dir():
        raise AcceptanceBlocked("Tokenizer path is missing", path=str(tokenizer))
    if not Path(pool).is_file():
        raise AcceptanceBlocked("Frozen pool is missing", path=str(pool))
    if not Path(source_run).is_dir():
        raise AcceptanceBlocked("Frozen source run is missing", path=str(source_run))
    if adapter and not Path(adapter).is_dir():
        raise AcceptanceBlocked("Adapter path is missing", path=str(adapter))
    # Runtime profile override is allowed only among enabled profiles. Serving
    # parameters belong to the selected profile; never reuse Qwen's memory
    # fraction or context reserve for Llama/Mistral.
    effective_config = copy.deepcopy(config)
    profile_serving = profile(profile_key)["serving"]
    effective_config["serving"] = {
        key: profile_serving[key] for key in config["serving"] if key in profile_serving
    }
    if int(config["bounds"]["max_tokens"]) != int(
            profile_serving["context_output_reserve"]):
        raise AcceptanceBlocked("bounds.max_tokens differs from selected profile reserve",
                                profile=profile_key,
                                max_tokens=config["bounds"]["max_tokens"],
                                context_output_reserve=profile_serving["context_output_reserve"])
    return {
        "config": effective_config,
        "model_profile": profile_key,
        "model_path": str(Path(model_path).resolve()),
        "tokenizer": str(Path(tokenizer).resolve()),
        "pool": str(Path(pool).resolve()),
        "source_run": str(Path(source_run).resolve()),
        "gpu_uuid": str(gpu_uuid),
        "role_model_id": str(role_model_id),
        "base_model_id": str(base_model_id),
        "revision": str(revision),
        "port": port,
        "output": str(Path(output).resolve()),
        "adapter": str(Path(adapter).resolve()) if adapter else None,
        "adapter_hash": adapter_hash,
        "dev_report": str(Path(dev_report).resolve()) if dev_report else None,
        "flow_dir": str(Path(flow_dir).resolve()) if flow_dir else None,
        "nice_report": str(Path(nice_report).resolve()) if nice_report else None,
        "program": str(Path(program).resolve()) if program else None,
        "old_runs": old_runs,
        "domain": domain,
    }


def prepare_assets(settings):
    key = settings["model_profile"]
    expected = profile(key)
    model_check = validate_model_directory(settings["model_path"], key)
    tokenizer_dir = Path(settings["tokenizer"])
    if not any((tokenizer_dir / name).is_file()
               for name in ("tokenizer.json", "tokenizer_config.json")):
        raise AcceptanceBlocked("Tokenizer directory lacks tokenizer files",
                                path=str(tokenizer_dir))
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), local_files_only=True)
    except Exception as exc:
        raise AcceptanceBlocked("Local tokenizer load failed",
                                path=str(tokenizer_dir), error=str(exc)) from exc
    tokenizer_check = validate_tokenizer_profile(tokenizer, key)
    from self_curate.preparation.ordinary_tokenization import (
        RequestTemplateTokenizer, renderer,
    )
    from self_curate.training.artifacts import checkpoint_fingerprint
    renderer_obj = renderer(tokenizer)
    tokenizer_identity = renderer_obj.identity
    request_tokenizer = RequestTemplateTokenizer(
        tokenizer,
        chat_template_kwargs=copy.deepcopy(expected["request_chat_template_kwargs"]),
        identity=tokenizer_identity)
    tokenizer_file_hashes = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "special_tokens_map.json", "vocab.json", "merges.txt"):
        path = Path(settings["tokenizer"]) / name
        if path.is_file():
            tokenizer_file_hashes[name] = _sha_file(path)
    try:
        weights_hash, base_files = checkpoint_fingerprint(Path(settings["model_path"]))
    except Exception as exc:
        raise AcceptanceBlocked("Base model fingerprint failed",
                                error=str(exc)) from exc
    adapter_fp = None
    adapter_files = 0
    parameterization = "full"
    if settings.get("adapter"):
        try:
            adapter_fp, files = checkpoint_fingerprint(Path(settings["adapter"]))
        except Exception as exc:
            raise AcceptanceBlocked("Adapter fingerprint failed", error=str(exc)) from exc
        if settings.get("adapter_hash") and settings["adapter_hash"] != adapter_fp:
            raise AcceptanceBlocked("Adapter hash differs from actual adapter fingerprint",
                                    expected=settings["adapter_hash"], actual=adapter_fp)
        adapter_files = len(files)
        parameterization = "lora"
    model_ref = ModelRef(
        base_model_id=settings["base_model_id"],
        revision=settings["revision"],
        weights_hash=weights_hash,
        tokenizer=tokenizer_identity,
        parameterization=parameterization,
        adapter_hash=adapter_fp,
    )
    return {
        "profile_key": key,
        "profile": expected,
        "model_path": settings["model_path"],
        "tokenizer_path": settings["tokenizer"],
        "tokenizer": tokenizer,
        "renderer": renderer_obj,
        "request_tokenizer": request_tokenizer,
        "tokenizer_identity": tokenizer_identity,
        "tokenizer_files_sha256": tokenizer_file_hashes,
        "tokenizer_provenance_verified": False,
        "tokenizer_provenance_note": (
            "local tokenizer files were hashed and their template/protocol was "
            "probed; provenance from the declared HF revision is not proven"),
        "weights_hash": weights_hash,
        "base_file_count": len(base_files),
        "adapter": settings.get("adapter"),
        "adapter_hash": adapter_fp,
        "adapter_file_count": adapter_files,
        "parameterization": parameterization,
        "model_ref": model_ref,
        "model_directory_check": model_check,
        "tokenizer_profile_check": tokenizer_check,
    }


def _error_summary(exc):
    details = getattr(exc, "details", None)
    code = getattr(exc, "code", None)
    if hasattr(code, "value"):
        code = code.value
    return {
        "type": type(exc).__name__,
        "message": str(exc)[:3000],
        "code": code,
        "details": details if isinstance(details, (dict, list, str, int, float, bool, type(None)))
        else str(details)[:2000],
    }


_FORMAT_MARKERS = (
    "json", "must be a json", "jsondecode", "must be an object", "must be a list",
    "must be nonempty", "must be a nonempty", "missing", "lacks", "required",
    "field=", "invalid action", "invalid tool", "answer must be", "include all",
    "submit final_answer", "provide ", "expected task", "expected field",
    "must be boolean", "must be an array", "must be a string", "is not an object",
    "is not a string", "is not a list", "not valid json", "bad json",
    "unexpected fields", "unknown fields", "extra fields",
)
_POLICY_MARKERS = (
    "unknown or out-of-scope", "out-of-scope", "unknown finding",
    "another report", "another parent", "does not match the parent",
    "no remaining candidates", "fixed branch", "changed branches",
    "no_change", "must cite", "citation", "insufficient evidence",
    "single example", "population statistic", "low quality",
    "unsupported change", "target skills differ", "changed branch",
    "exceeds", "quota", "different from the parent",
)
_SERVICE_MARKERS = (
    "endpoint no longer", "endpoint identity", "connection", "timed out",
    "timeout", "http", "status ", "upstream", "model does not exist",
    "agent exhausted steps", "multiple_tool_calls", "transport", "name or service",
)


def classify_text(text):
    lower = (text or "").lower()
    if ("budget exhausted" in lower or "request budget exhausted" in lower
            or "model request budget" in lower):
        return "budget_exhausted"
    if any(marker in lower for marker in ("multiple_tool_calls",
                                          "multiple native tool call",
                                          "endpoint no longer serves",
                                          "endpoint identity changed")):
        return "service_protocol_failure"
    if any(marker in lower for marker in _SERVICE_MARKERS):
        if any(marker in lower for marker in (
                "http", "connection", "timeout", "timed out", "upstream",
                "transport")):
            return "service_protocol_failure"
    if any(marker in lower for marker in _POLICY_MARKERS):
        return "policy_content_rejection"
    if any(marker in lower for marker in _FORMAT_MARKERS):
        return "output_format_failure"
    if any(marker in lower for marker in _SERVICE_MARKERS):
        return "service_protocol_failure"
    return "policy_content_rejection"


def classify_failure(exc, *, events=None, proxy_rows=None, stage=None, context=None):
    events = list(events or [])
    proxy_rows = list(proxy_rows or [])
    if isinstance(exc, DispatchBudgetExceeded):
        return {"category": "budget_exhausted",
                "reason": str(exc)[:1000],
                "details": getattr(exc, "details", None)}
    cursor = exc
    seen_exc = set()
    while cursor is not None and id(cursor) not in seen_exc:
        seen_exc.add(id(cursor))
        if isinstance(cursor, ProviderResponseRejected):
            classification = getattr(cursor, "classification", {}) or {}
            return {"category": classification.get("category"),
                    "layer": classification.get("layer"),
                    "reason": str(classification.get("reason"))[:1000],
                    "disposition": classification.get("disposition"),
                    "finish_reason": classification.get("finish_reason"),
                    "truncated": bool(classification.get("truncated")),
                    "classification": classification}
        cursor = getattr(cursor, "__cause__", None)
    exc_text = str(exc).lower()
    details_value = getattr(exc, "details", None)
    if isinstance(details_value, (dict, list, str)):
        exc_text += " " + json.dumps(details_value, ensure_ascii=False, default=str).lower()
    if "budget exhausted" in exc_text or "request budget exhausted" in exc_text:
        return {"category": "budget_exhausted",
                "reason": str(exc)[:1000],
                "details": details_value}
    for row in proxy_rows:
        if row.get("path") != "/v1/chat/completions":
            continue
        classification = row.get("response_classification")
        if isinstance(classification, dict) and not classification.get("ok", False):
            category = classification.get("category") or "service_protocol_failure"
            return {"category": category,
                    "reason": str(classification.get("reason"))[:1000],
                    "layer": classification.get("layer"),
                    "finish_reason": classification.get("finish_reason"),
                    "truncated": bool(classification.get("truncated")),
                    "http_record": row.get("evidence_file")}
        if row.get("response_status") != 200:
            return {"category": "service_protocol_failure",
                    "reason": "chat completion returned HTTP " + str(row.get("response_status")),
                    "http_record": row.get("evidence_file")}
        if row.get("upstream_error"):
            return {"category": "service_protocol_failure",
                    "reason": "recording proxy upstream error",
                    "http_record": row.get("evidence_file")}
        if row.get("persisted") is False or row.get("recording_error"):
            return {"category": "acceptance_evidence_failure",
                    "reason": "HTTP evidence record was not persisted: "
                              + str(row.get("recording_error")),
                    "http_record": row.get("evidence_file")}
        response = row.get("response_summary") or {}
        if not isinstance(response.get("usage"), dict) or any(
                type(response["usage"].get(key)) is not int
                or response["usage"].get(key) < 0
                for key in ("prompt_tokens", "completion_tokens")):
            return {"category": "service_protocol_failure",
                    "reason": "provider response lacks token usage",
                    "http_record": row.get("evidence_file")}
        if response.get("finish_reason") == "length":
            return {"category": "truncated_output",
                    "reason": "provider stopped at length limit",
                    "finish_reason": "length", "truncated": True,
                    "http_record": row.get("evidence_file")}
        if response.get("finish_reason") == "content_filter":
            return {"category": "provider_content_filter",
                    "reason": "provider content_filter stopped the response",
                    "finish_reason": "content_filter",
                    "http_record": row.get("evidence_file")}
        request = row.get("request_summary") or {}
        choice = request.get("tool_choice")
        if isinstance(choice, dict):
            fn = (choice.get("function") or {}) if isinstance(choice, dict) else {}
            forced = fn.get("name") if isinstance(fn, dict) else None
            calls = response.get("tool_calls") or []
            if forced:
                if len(calls) != 1 or calls[0].get("name") != forced \
                        or (not calls[0].get("arguments_json_object") and not (
                            isinstance(classification, dict) and classification.get("ok") is True
                            and classification.get("wrapped_arguments") is True)):
                    return {"category": "service_protocol_failure",
                            "reason": "forced named tool_choice/parallel_tool_calls=false was not honored",
                            "forced_tool": forced,
                            "observations": {"tool_call_count": len(calls),
                                             "tool_names": [c.get("name") for c in calls]},
                            "http_record": row.get("evidence_file")}
    names = [row.get("event") for row in events if isinstance(row, dict)]
    for row in events:
        if not isinstance(row, dict):
            continue
        if row.get("event") == "transport_error":
            return {"category": "service_protocol_failure",
                    "reason": "transport error: " + str(row.get("reason"))}
        if row.get("event") == "provider_response_rejected":
            category = row.get("category") or "service_protocol_failure"
            return {"category": category,
                    "layer": row.get("layer"),
                    "reason": str(row.get("reason"))[:1000],
                    "disposition": row.get("disposition"),
                    "finish_reason": row.get("finish_reason"),
                    "truncated": bool(row.get("truncated")),
                    "classification": row.get("classification")}
        if row.get("event") == "guided_invalid_response":
            code = row.get("code")
            category = ("service_protocol_failure" if code == "MULTIPLE_TOOL_CALLS"
                        else "output_format_failure")
            return {"category": category,
                    "reason": "guided invalid response: " + str(code)}
        if row.get("event") == "guided_requirement_missing":
            return {"category": "coordinator_precondition_failure",
                    "reason": "guided evidence requirement failed before HTTP",
                    "details": {"missing": row.get("missing"),
                                "invalid": row.get("invalid")}}
    invalid = [row for row in events if str(row.get("event", "")).startswith("invalid_")]
    if invalid:
        reason = str(invalid[-1].get("reason") or invalid[-1].get("message") or "")
        category = classify_text(reason)
        if "FINAL_VALIDATION" in str(invalid[-1].get("reason")) and category == "policy_content_rejection":
            category = "policy_content_rejection"
        return {"category": category, "reason": reason[:2000],
                "rejected_count": len(invalid)}
    if isinstance(exc, TimeoutError) or "deadline" in str(exc).lower():
        return {"category": "timeout", "reason": str(exc)[:1000]}
    if isinstance(exc, ModelProfileError):
        return {"category": "coordinator_precondition_failure", "reason": str(exc)}
    if isinstance(exc, AcceptanceError):
        lower_message = str(exc).lower()
        if ("not observed" in lower_message or "not exercised" in lower_message
                or "did not observe" in lower_message):
            return {"category": "acceptance_case_not_exercised",
                    "reason": str(exc)[:1000]}
        return {"category": "coordinator_precondition_failure",
                "reason": str(exc)[:1000]}
    message = str(exc)
    if context:
        message = context + ": " + message
    category = classify_text(message)
    if isinstance(exc, ContractError):
        details = getattr(exc, "details", None)
        if isinstance(details, dict) and details.get("error"):
            nested = details["error"]
            if isinstance(nested, dict):
                nested_message = str(nested.get("message") or "")
                if nested_message:
                    category = classify_text(nested_message)
                    message = nested_message
    return {"category": category, "reason": message[:2000]}


def check_port_free(port, host="127.0.0.1"):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, int(port)))
        return True
    except OSError as exc:
        raise AcceptanceBlocked("Requested acceptance port is not free",
                                port=int(port), host=host, error=str(exc)) from exc
    finally:
        sock.close()


def _wait_owned_gpu_processes(gpu_uuid, owned_pids_fn, *, timeout=30.0):
    from self_curate.experiments.ordinary.framework_dual4090 import device_snapshot
    deadline = time.monotonic() + float(timeout)
    last = None
    while time.monotonic() < deadline:
        owned = {int(pid) for pid in owned_pids_fn()}
        snap = device_snapshot(gpu_uuid, None)
        processes = snap.get("processes") or []
        foreign = [row for row in processes if int(row.get("pid", 0) or 0) not in owned]
        last = {"snapshot": snap, "owned_pids": sorted(owned),
                "foreign_processes": foreign}
        if foreign:
            raise AcceptanceError("Foreign process on assigned GPU; refusing to touch it",
                                  gpu_uuid=gpu_uuid, mapping=last)
        if processed_ok(processes, owned):
            return last
        time.sleep(0.5)
    raise AcceptanceError("Owned GPU process was not observed on assigned UUID",
                          gpu_uuid=gpu_uuid, mapping=last)


def processed_ok(processes, owned):
    return bool(processes) and all(int(row.get("pid", 0) or 0) in owned for row in processes)


class OwnedService:
    def __init__(self, settings, assets, config, *, global_deadline=None,
                 dispatch_budget=None):
        self.settings = settings
        self.assets = assets
        self.config = config
        self.output = Path(settings["output"])
        self.root = self.output / "service"
        self.process = None
        self.log_stream = None
        self.proxy = None
        self.receipt = {}
        self.stop_receipt = {}
        self.identity_check = None
        self.global_deadline = global_deadline
        if self.global_deadline is None:
            self.global_deadline = (time.monotonic()
                                    + float(config["bounds"]["max_total_wall_seconds"]))
        self.dispatch_budget = dispatch_budget

    def set_case_deadline(self, deadline):
        if self.proxy is None:
            return None
        effective = min(float(self.global_deadline), float(deadline))
        self.proxy.set_deadline(effective)
        if self.dispatch_budget is not None:
            self.dispatch_budget.set_case_deadline(effective)
        return effective

    def clear_case_deadline(self):
        if self.proxy is not None:
            self.proxy.set_deadline(float(self.global_deadline))
        if self.dispatch_budget is not None:
            self.dispatch_budget.clear_case_deadline()

    def start(self):
        from self_curate.experiments.ordinary.framework_dual4090 import device_snapshot
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.assets["profile"]
        host = p["serving"]["host"]
        port = int(self.settings["port"])
        gpu_uuid = self.settings["gpu_uuid"]
        check_port_free(port, host)
        before = device_snapshot(gpu_uuid, None)
        if before.get("processes"):
            raise AcceptanceBlocked("Assigned GPU is not idle at acceptance preflight",
                                    gpu_uuid=gpu_uuid, processes=before.get("processes"))
        required_free = float(self.config["serving"]["required_free_gpu_gb"]) * _GIB
        if float(before.get("memory_free_bytes") or 0) < required_free:
            raise AcceptanceBlocked("Assigned GPU lacks required free memory",
                                    gpu_uuid=gpu_uuid,
                                    free_bytes=before.get("memory_free_bytes"),
                                    required_bytes=required_free)
        role_id = self.settings["role_model_id"]
        if self.assets.get("adapter"):
            served_name = role_id + "-base"
            client_model_id = role_id
            lora_name = role_id
        else:
            served_name = role_id
            client_model_id = role_id
            lora_name = None
        self.client_model_id = client_model_id
        self.served_model_name = served_name
        try:
            command, launch = build_vllm_launch_args(
                self.assets["profile_key"], python=sys.executable,
                model_path=self.assets["model_path"],
                served_model_name=served_name, host=host, port=port,
                serving=self.config["serving"], adapter=self.assets.get("adapter"),
                lora_name=lora_name,
                max_lora_rank=self.config["serving"]["max_lora_rank"])
        except ModelProfileError as exc:
            raise AcceptanceBlocked("Final vLLM launch arguments were rejected",
                                    details=exc.details) from exc
        sampler = os.environ.get("GUIDED_ACCEPT_VLLM_USE_FLASHINFER_SAMPLER", "0")
        extra_env = {
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VLLM_USE_FLASHINFER_SAMPLER": str(sampler),
            "PYTHONUNBUFFERED": "1",
        }
        env = child_env(gpu_uuid, ray_tmpdir=self.root / "ray-tmp", extra=extra_env)
        env_check = validate_launch_environment(
            env, gpu_uuid=gpu_uuid,
            required_extra=("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "VLLM_USE_FLASHINFER_SAMPLER"))
        log_path = self.root / "vllm.log"
        if log_path.exists():
            raise AcceptanceBlocked("Acceptance service log already exists",
                                    path=str(log_path))
        self.receipt = {
            "schema": "ordinary-guided-acceptance-service-launch-v1",
            "profile": self.assets["profile_key"],
            "gpu_uuid": gpu_uuid,
            "host": host, "port": port,
            "served_model_name": served_name,
            "client_model_id": client_model_id,
            "adapter": self.assets.get("adapter"),
            "adapter_hash": self.assets.get("adapter_hash"),
            "command": command,
            "launch_validation": launch,
            "environment_check": env_check,
            "vllm_use_flashinfer_sampler": str(sampler),
            "nvml_before": before,
            "model_directory_check": self.assets["model_directory_check"],
            "tokenizer_profile_check": self.assets["tokenizer_profile_check"],
            "model_ref": self.assets["model_ref"].to_dict(),
            "process_owner": "acceptance_entry_only",
            "note": "Only the process group started here is terminated; no other GPU is queried.",
        }
        write(self.root / "launch-plan.json", self.receipt)
        self.log_stream = log_path.open("a", encoding="utf-8")
        self.process = subprocess.Popen(
            command, env=env, stdout=self.log_stream, stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt")
        self.receipt["pid"] = int(self.process.pid)
        try:
            self._wait_health(host, port)
            models = self._check_models(host, port)
            self.receipt["models"] = models
            ownership = _wait_owned_gpu_processes(
                gpu_uuid, lambda: process_group_pids(self.process), timeout=30.0)
            self.receipt["process_gpu_mapping"] = ownership
            self.proxy = RecordingProxy(
                f"http://{host}:{port}", self.root / "proxy",
                timeout_seconds=float(self.config["bounds"]["request_timeout_seconds"]),
                deadline=float(self.global_deadline),
                join_timeout=min(10.0, float(self.config["bounds"]["stop_timeout_seconds"]))
            ).start()
            self.receipt["recording_proxy_endpoint"] = self.proxy.endpoint
            self.identity_check = make_identity_check(
                self.proxy.endpoint, self.assets["model_ref"], client_model_id,
                dispatch_budget=self.dispatch_budget,
                timeout_seconds=min(15.0, float(
                    self.config["bounds"]["request_timeout_seconds"])))
            if not self.identity_check(self.assets["model_ref"], client_model_id):
                raise AcceptanceError("Endpoint identity probe failed after service start",
                                      endpoint=self.proxy.endpoint,
                                      model_id=client_model_id)
            self.receipt["identity_check_passed"] = True
            write(self.root / "launch-receipt.json", self.receipt)
            return self
        except BaseException as exc:
            try:
                self.stop()
            except BaseException as cleanup_exc:
                try:
                    setattr(exc, "cleanup_failure", _error_summary(cleanup_exc))
                except Exception:
                    pass
            raise

    def _wait_health(self, host, port):
        timeout = float(self.config["bounds"]["startup_timeout_seconds"])
        health_timeout = float(self.config["bounds"]["health_timeout_seconds"])
        deadline = min(time.monotonic() + timeout, float(self.global_deadline))
        last_error = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AcceptanceError("Owned vLLM exited before health check",
                                      returncode=self.process.returncode,
                                      log=str((self.root / "vllm.log").resolve()))
            probe_started = time.monotonic()
            try:
                with direct_urlopen(
                        f"http://{host}:{port}/health",
                        timeout=min(health_timeout, max(0.01, deadline - time.monotonic()))
                ) as response:
                    if response.status == 200:
                        if self.dispatch_budget is not None:
                            self.dispatch_budget.record_non_model_request(
                                "service_health", duration_seconds=time.monotonic() - probe_started,
                                ok=True, detail="GET /health")
                        return True
            except Exception as exc:
                last_error = type(exc).__name__ + ": " + str(exc)
            if self.dispatch_budget is not None:
                self.dispatch_budget.record_non_model_request(
                    "service_health", duration_seconds=time.monotonic() - probe_started,
                    ok=False, detail=last_error)
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        raise TimeoutError("Owned vLLM health timeout: " + str(last_error))

    def _check_models(self, host, port):
        url = f"http://{host}:{port}/v1/models"
        probe_started = time.monotonic()
        timeout = min(float(self.config["bounds"]["health_timeout_seconds"]),
                      max(0.01, float(self.global_deadline) - time.monotonic()))
        with direct_urlopen(url, timeout=timeout) as response:
            status = response.status
            payload = json.loads(response.read().decode("utf-8"))
        if self.dispatch_budget is not None:
            self.dispatch_budget.record_non_model_request(
                "service_models", duration_seconds=time.monotonic() - probe_started,
                ok=status == 200, detail="GET /v1/models")
        if status != 200 or not isinstance(payload, dict):
            raise AcceptanceError("vLLM /v1/models did not return an object", status=status)
        entries = payload.get("data")
        if not isinstance(entries, list) or not entries:
            raise AcceptanceError("vLLM /v1/models has no served entries", payload=payload)
        ids = {row.get("id") for row in entries if isinstance(row, dict)}
        if self.client_model_id not in ids:
            raise AcceptanceError("vLLM did not serve the requested model/LoRA module id",
                                  requested=self.client_model_id, served=sorted(str(x) for x in ids))
        lengths = [int(row.get("max_model_len")) for row in entries
                   if isinstance(row, dict) and row.get("max_model_len") is not None]
        required_len = int(self.config["serving"]["max_model_len"])
        if not lengths or min(lengths) < required_len:
            raise AcceptanceError("vLLM served max_model_len is smaller than required",
                                  required=required_len, observed=lengths)
        return payload

    def stop(self):
        from self_curate.experiments.ordinary.framework_dual4090 import device_snapshot
        if self.proxy is not None:
            try:
                self.proxy.stop()
            except Exception:
                pass
        owned_pids = process_group_pids(self.process) if self.process is not None else []
        cleaned = True
        if self.process is not None:
            cleaned = terminate_process_group(
                self.process, timeout=float(self.config["bounds"]["stop_timeout_seconds"]),
                kill_timeout=10.0)
            try:
                self.process.wait(timeout=5)
            except Exception:
                pass
        if self.log_stream is not None:
            try:
                self.log_stream.close()
            except Exception:
                pass
        if self.process is not None:
            snapshot = device_snapshot(self.settings["gpu_uuid"], None)
            wait_deadline = time.monotonic() + min(
                float(self.config["bounds"]["stop_timeout_seconds"]), 30.0)
            remaining_owned = [row for row in (snapshot.get("processes") or [])
                               if int(row.get("pid", 0) or 0) in set(owned_pids)]
            while remaining_owned and time.monotonic() < wait_deadline:
                time.sleep(0.5)
                snapshot = device_snapshot(self.settings["gpu_uuid"], None)
                remaining_owned = [row for row in (snapshot.get("processes") or [])
                                   if int(row.get("pid", 0) or 0) in set(owned_pids)]
            foreign = [row for row in (snapshot.get("processes") or [])
                       if int(row.get("pid", 0) or 0) not in set(owned_pids)]
            process_stopped = self.process.poll() is not None
            cleanup_verified = bool(cleaned and process_stopped and not remaining_owned)
            self.stop_receipt = {
                "schema": "ordinary-guided-acceptance-service-stop-v1",
                "pid": int(self.process.pid),
                "returncode": self.process.returncode,
                "owned_process_group_pids": owned_pids,
                "process_stopped": process_stopped,
                "cleanup_verified": cleanup_verified,
                "remaining_owned_processes": remaining_owned,
                "foreign_processes_after_stop": foreign,
                "nvml_after": snapshot,
                "only_owned_process_group_terminated": True,
                "gpu_uuid": self.settings["gpu_uuid"],
            }
            write(self.root / "stop-receipt.json", self.stop_receipt)
            if not cleanup_verified:
                raise AcceptanceError("Owned acceptance service cleanup was not verified",
                                      details=self.stop_receipt)
        else:
            self.stop_receipt = {"cleanup_verified": True, "process_started": False}
        return self.stop_receipt


def make_identity_check(endpoint, expected_ref, expected_model_id, *,
                        dispatch_budget=None, timeout_seconds=15.0):
    def check(model_ref_arg, model_id):
        if model_ref_arg != expected_ref or model_id != expected_model_id:
            if dispatch_budget is not None:
                dispatch_budget.record_non_model_request(
                    "identity_probe", duration_seconds=0.0, ok=False,
                    detail="model_ref_or_id_mismatch")
            return False
        started = time.monotonic()
        timeout = float(timeout_seconds)
        if dispatch_budget is not None:
            remaining = dispatch_budget.remaining_seconds()
            if remaining <= 0:
                dispatch_budget.record_non_model_request(
                    "identity_probe", duration_seconds=0.0, ok=False,
                    detail="deadline_exhausted_before_probe")
                return False
            timeout = min(timeout, max(0.001, remaining))
        from self_curate.experiments.ordinary.framework_site_identity import (
            check_identity,
        )
        keys = ("FRAMEWORK_ROLE_ENDPOINT", "FRAMEWORK_ROLE_MODEL_ID",
                "FRAMEWORK_DEV_ENDPOINT", "FRAMEWORK_DEV_MODEL_ID", "ROLE_ENDPOINT")
        previous = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["FRAMEWORK_ROLE_ENDPOINT"] = endpoint
            os.environ["FRAMEWORK_ROLE_MODEL_ID"] = expected_model_id
            ok = bool(check_identity(model_ref_arg, expected_model_id,
                                     timeout=timeout))
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        if dispatch_budget is not None:
            dispatch_budget.record_non_model_request(
                "identity_probe", duration_seconds=time.monotonic() - started,
                ok=ok, detail=expected_model_id)
        return ok
    return check


def _scope_for(case_dir, evidence, *, stage):
    header = evidence["flow"].get("header") or {}
    return {
        "run": str(Path(case_dir).resolve()),
        "round": int(header.get("outer_round") or 1),
        "attempt": int(header.get("inner_attempt") or 1),
        "stage": stage,
        "model_hash": evidence["model_hash"],
        "batch_id": evidence["flow"].get("batch_id"),
        "program_hash": header.get("program_hash"),
        "snapshot_hash": header.get("input_snapshot_hash"),
        "execution_id": header.get("execution_id"),
    }


def _view_batch(flow):
    view = SimpleNamespace(data_ids=tuple(flow.get("final_order") or ()))
    batch = SimpleNamespace(
        batch_id=flow.get("batch_id"),
        training_order=tuple(flow.get("final_order") or ()),
        to_dict=lambda: copy.deepcopy(flow.get("final_batch") or {}))
    return view, batch


def _acceptance_distribution_summary(evidence, scope, store):
    """Honest all-missing summary from frozen pool membership; no inference."""
    from self_curate.agents.skill_distribution import (
        SUMMARY_SCHEMA, QUANTILE_METHOD, TIE_DEFINITION, SMALL_SAMPLE_RULE,
        DENOMINATOR_RULE, FRESHNESS_RULE,
    )
    pool = evidence.get("pool_summary") or {}
    skills = list(pool.get("skills") or evidence.get("skills") or [])
    counts = pool.get("skill_counts") or {}
    model_hash = evidence.get("model_hash")
    binding = {
        "schema": "skill-distribution-binding-v1",
        "snapshot_hash": digest({"frozen_evidence": evidence.get("flow", {}).get("flow_id"),
                                 "model_hash": model_hash, "round": scope.get("round"),
                                 "pool": evidence.get("pool_summary")}),
        "pool_hash": digest({"pool_rows": len(evidence.get("pool_rows") or []),
                             "skills": skills, "counts": counts}),
        "model_hash": model_hash,
        "round": int(scope.get("round") or 1),
        "skill_catalog": skills,
    }
    snap_ref = store.register(kind="skill_distribution_binding", value=binding,
                              scope=scope, roles=("lopt",))
    rows = []
    for skill in skills:
        n = int(counts.get(skill) or 0)
        for scope_name in ("assistant", "skill_evidence"):
            for metric in ("nll", "entropy"):
                rows.append({
                    "skill": skill, "metric": metric, "scope": scope_name,
                    "unit": "unknown", "n_total": n, "n_valid": 0,
                    "n_missing": n, "n_stale": 0, "stale_share": None,
                    "availability": "all_missing" if n else "no_eligible_rows",
                    "reason": "NO_VALID_VALUES" if n else "NO_ELIGIBLE_ROWS",
                    "quantiles": None, "ties": {}, "min": None, "max": None,
                    "signal_spec_hash": None, "reduction": None, "log_base": None,
                    "source_ids": [], "sources": [],
                    "missing_reasons": ({"MISSING_IN_SNAPSHOT": n} if n else {}),
                })
    summary = {
        "schema": SUMMARY_SCHEMA, "snapshot_ref": snap_ref["artifact_id"],
        "snapshot_hash": binding["snapshot_hash"],
        "current_model_hash": model_hash, "round": binding["round"],
        "pool_hash": binding["pool_hash"], "skill_catalog": skills,
        "quantile_method": QUANTILE_METHOD, "tie_definition": TIE_DEFINITION,
        "small_sample_rule": SMALL_SAMPLE_RULE,
        "denominator_rule": DENOMINATOR_RULE,
        "freshness_rule": FRESHNESS_RULE, "sources": [], "rows": rows,
        "binding": binding,
    }
    summary_ref = store.register(kind="skill_distribution", value=summary,
                                 scope=scope, roles=("lopt",))
    summary_copy = {**summary, "_artifact_id": summary_ref["artifact_id"],
                    "summary_ref": summary_ref["artifact_id"]}
    return summary_copy, snap_ref, summary_ref


def _make_toolbox(case_dir, evidence, *, scope, trace_enabled=True,
                  extra_stage_data=None, artifacts=None, guided_forms=False):
    flow = evidence["flow"]
    store = artifacts or ArtifactStore(Path(case_dir) / "artifacts",
                                       run_id=Path(case_dir).name)
    view, batch = _view_batch(flow)
    stage_data = {"scope": copy.deepcopy(scope), **(extra_stage_data or {})}
    if guided_forms:
        summary, snap_ref, summary_ref = _acceptance_distribution_summary(
            evidence, scope, store)
        stage_data.update({
            "skill_distribution": summary,
            "capabilities": {"task_identity_available": False,
                             "semantic_similarity": False},
            "reference_groups": {},
        })
        refs = dict(stage_data.get("input_refs") or {})
        refs.update({"snapshot_ref": snap_ref, "distribution_ref": summary_ref})
        stage_data["input_refs"] = refs
    live = LiveToolbox(output=Path(case_dir) / "toolbox", max_result_chars=6000)
    box = EvidenceToolbox(
        flow=flow, view=view, batch=batch, artifacts=store,
        trace_enabled=bool(trace_enabled), stage_data=stage_data,
        output=Path(case_dir) / "toolbox", max_result_chars=6000)
    live.bind(box)
    return live, box, store, view, batch


def _make_runtime(case_dir, name, assets, config, settings, tools_by_role, *,
                  max_steps=None, proxy_endpoint=None, deadline=None,
                  prompts_dir=None):
    model_ref = assets["model_ref"]
    request_tokenizer = assets["request_tokenizer"]
    tokenizer_identity = assets["tokenizer_identity"]
    serving = config["serving"]
    counter = tokenizer_counter(request_tokenizer, kind="transformers")
    account = TokenAccount(
        limit=int(serving["max_model_len"]),
        output_reserve=int(serving["context_output_reserve"]),
        margin_tokens=int(serving["context_margin"]),
        counter=counter, tokenizer=request_tokenizer,
        tokenizer_identity=str(tokenizer_identity.tokenizer_hash),
        receipts_path=Path(case_dir) / "context.jsonl",
        model_hash=model_ref.model_hash, fallback="error",
        estimator="transformers", chat_template_kwargs={})
    context_policy = ContextPolicy(
        limit=int(serving["max_model_len"]),
        output_reserve=int(serving["context_output_reserve"]),
        margin_tokens=int(serving["context_margin"]),
        estimator="transformers", counter_kind="transformers")
    dispatch_budget = settings.get("_dispatch_budget")
    if dispatch_budget is not None and deadline is not None:
        dispatch_budget.set_case_deadline(min(float(deadline),
                                              float(dispatch_budget._deadline)))
    prompts_dir = Path(prompts_dir or (Path(__file__).resolve().parents[4]
                                       / "configs" / "ordinary" / "prompts"))
    runtime = build_runtime(
        model_ref, endpoint=proxy_endpoint, model_id=settings["_client_model_id"],
        output=Path(case_dir) / "roles", session_id=name,
        identity_check=settings["_identity_check"], tools_by_role=tools_by_role,
        prompts_directory=prompts_dir, proxy_test=False,
        context_policy=context_policy, token_counter=counter, attempt_id=name,
        token_account=account, max_tokens=int(serving["context_output_reserve"]),
        model_profile=assets["profile_key"],
        guided_forms=settings.get("_guided_forms_block"),
        dispatch_budget=dispatch_budget,
        max_steps=int(max_steps or config["bounds"]["max_steps"]))
    client = runtime.shared_client
    if deadline is not None:
        runtime = _DeadlineRuntime(runtime, deadline)
    return client, runtime, account


class _DeadlineRuntime:
    def __init__(self, inner, deadline):
        self._inner = inner
        self._deadline = float(deadline)

    def generate(self, role, work, *, timeout_seconds=30, validator=None):
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Acceptance case deadline exhausted")
        if role == "leval" and work.get("task_card_id", "").startswith("leval_"):
            # This probe exercises the mandatory evidence chain. Native READ
            # tools still run; do not loop on redundant inner action=call.
            work = {**work, "coordinator_reads_only": True}
        return self._inner.generate(
            role, work, timeout_seconds=min(float(timeout_seconds), remaining),
            validator=validator)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def call_with_deadline(runtime, role, work, *, deadline, timeout_seconds):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Acceptance case deadline exhausted")
    return runtime.generate(
        role, work, timeout_seconds=min(float(timeout_seconds), remaining))


def _read_events_under(case_dir):
    events = []
    for path in sorted(Path(case_dir).rglob("events.jsonl")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        row = dict(row)
                        row["_file"] = str(path.relative_to(case_dir)).replace("\\", "/")
                        events.append(row)
        except Exception:
            continue
    return events


def _find_guided_state_files(root):
    found = []
    root = Path(root)
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(base) / d).is_symlink())
        if "guided-state" not in Path(base).parts and "form-state" not in Path(base).parts:
            continue
        for name in sorted(files):
            if name.endswith(".json"):
                found.append(Path(base) / name)
    return found


def _scan_case_outputs(case_dir):
    case_dir = Path(case_dir)
    events = _read_events_under(case_dir)
    event_names = {}
    for row in events:
        name = str(row.get("event"))
        event_names[name] = event_names.get(name, 0) + 1
    wires = []
    for path in sorted(case_dir.rglob("*-guided-wire.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        wires.append({
            "path": str(path.relative_to(case_dir)).replace("\\", "/"),
            "sha256": _sha_file(path),
            "role": value.get("role"), "stage": value.get("stage"),
            "mode": value.get("mode"), "step": value.get("step"),
            "state": value.get("state"),
            "tool_names": [schema.get("function", {}).get("name")
                           for schema in (value.get("tools") or ())
                           if isinstance(schema, dict)],
            "guided_step": ((value.get("messages") or [{}])[-1].get("content")
                            if isinstance(value.get("messages"), list) else None),
        })
    # Keep wire summaries compact but preserve exact files/hashes.
    for row in wires:
        content = row.pop("guided_step", None)
        if isinstance(content, str):
            try:
                body = json.loads(content)
                step = _summarize_request({"messages": [{"role": "user", "content": content}]}).get("guided_step")
                if isinstance(step, dict):
                    row["guided_step"] = {key: step.get(key) for key in (
                        "schema_version", "mode", "stage", "step", "state",
                        "allowed_actions", "remaining_operator_lookups",
                        "tool", "arguments")}
            except Exception:
                row["guided_step"] = None
        else:
            row["guided_step"] = None
    usages = []
    for path in sorted(case_dir.rglob("usage.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            usages.append({"path": str(path.relative_to(case_dir)).replace("\\", "/"),
                           "usage": value})
        except Exception:
            continue
    states = []
    for path in _find_guided_state_files(case_dir):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            completed = value.get("completed") or []
            extra_reads = value.get("extra_reads") or []
            states.append({
                "path": str(path.relative_to(case_dir)).replace("\\", "/"),
                "sha256": _sha_file(path),
                "state": value.get("state"),
                "decision_hash": value.get("decision_hash") or value.get("compiled_hash"),
                "completed": len(completed),
                "extra_reads": len(extra_reads),
                "completed_tools": [row.get("tool") for row in completed
                                    if isinstance(row, dict)],
                "extra_read_tools": [row.get("tool") for row in extra_reads
                                     if isinstance(row, dict)],
                "identity": value.get("identity"),
                "substeps_accepted": len(value.get("substep_results") or {}),
                "acceptance_receipt_hash": (value.get("acceptance_receipt") or {}).get("acceptance_hash"),
            })
        except Exception:
            continue
    invalid = [row for row in events
               if str(row.get("event", "")).startswith("invalid_")]
    return {
        "event_counts": event_names,
        "events_file_count": len(list(case_dir.rglob("events.jsonl"))),
        "invalid_validation_events": [
            {"event": row.get("event"), "reason": str(row.get("reason"))[:1000],
             "file": row.get("_file")} for row in invalid],
        "wire_files": wires,
        "wire_count": len(wires),
        "usage_files": usages,
        "guided_states": states,
        "result_files": [
            {"path": str(path.relative_to(case_dir)).replace("\\", "/"),
             "sha256": _sha_file(path)}
            for path in sorted(case_dir.rglob("result.json"))],
    }


def _http_rows(proxy, start_seq):
    return proxy.range_since(start_seq)


def _chat_rows(rows):
    return [row for row in rows if row.get("path") == "/v1/chat/completions"]


def _sum_usage(chat_rows):
    prompt = completion = total = 0
    missing = 0
    for row in chat_rows:
        usage = (row.get("response_summary") or {}).get("usage")
        if (not isinstance(usage, dict)
                or any(type(usage.get(key)) is not int or usage.get(key) < 0
                       for key in ("prompt_tokens", "completion_tokens"))):
            missing += 1
            continue
        row_total = usage.get("total_tokens")
        if row_total is None:
            row_total = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
        elif (type(row_total) is not int or row_total < 0
              or row_total != int(usage["prompt_tokens"]) + int(usage["completion_tokens"])):
            missing += 1
            continue
        prompt += int(usage["prompt_tokens"])
        completion += int(usage["completion_tokens"])
        total += int(row_total)
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": total, "missing_usage_responses": missing,
            "usage_known_responses": len(chat_rows) - missing}


def _model_tool_calls(rows):
    result = []
    for row in rows:
        if row.get("path") != "/v1/chat/completions":
            continue
        response = row.get("response_summary") or {}
        for call in response.get("tool_calls") or ():
            result.append({"http_seq": row.get("seq"),
                           "http_record": row.get("evidence_file"),
                           "name": call.get("name"),
                           "arguments": call.get("arguments"),
                           "arguments_json_object": call.get("arguments_json_object")})
    return result


def _wire_sequence(rows):
    sequence = []
    for row in _chat_rows(rows):
        request = row.get("request_summary") or {}
        guided = request.get("guided_step") or {}
        response = row.get("response_summary") or {}
        sequence.append({
            "http_seq": row.get("seq"),
            "mode": guided.get("mode"),
            "stage": guided.get("stage"),
            "step": guided.get("step"),
            "state": guided.get("state"),
            "allowed_actions": guided.get("allowed_actions"),
            "remaining_operator_lookups": guided.get("remaining_operator_lookups"),
            "required_tool": guided.get("tool"),
            "required_arguments": guided.get("arguments"),
            "tool_choice": request.get("tool_choice"),
            "parallel_tool_calls": request.get("parallel_tool_calls"),
            "provider_tool_names": request.get("tools"),
            "model_tool_calls": [
                {"name": call.get("name"), "arguments": call.get("arguments")}
                for call in response.get("tool_calls") or ()],
            "finish_reason": response.get("finish_reason"),
            "usage": response.get("usage"),
            "response_chars": response.get("content_chars"),
        })
    return sequence


def _finalize_case(name, case_dir, proxy, start_seq, started, *, status="completed",
                   checks=None, error=None, extra=None):
    elapsed = round(time.monotonic() - started, 6)
    rows = _http_rows(proxy, start_seq)
    chat_rows = _chat_rows(rows)
    non_persisted = [row.get("seq") for row in rows if row.get("persisted") is False]
    classification_failures = []
    recovered_classification_failures = []
    fatal_classification_failures = []
    for index, row in enumerate(chat_rows):
        classification = row.get("response_classification")
        if isinstance(classification, dict) and not classification.get("ok", False):
            recoverable = bool(
                classification.get("recoverable")
                and classification.get("category") == "output_format_failure"
                and classification.get("layer") == "tool_call")
            later_valid = any(
                isinstance(later.get("response_classification"), dict)
                and later["response_classification"].get("ok") is True
                for later in chat_rows[index + 1:])
            entry = {
                "seq": row.get("seq"),
                "category": classification.get("category"),
                "layer": classification.get("layer"),
                "reason": classification.get("reason"),
                "finish_reason": classification.get("finish_reason"),
                "truncated": bool(classification.get("truncated")),
                "recoverable": recoverable,
                "later_valid_response": later_valid,
            }
            classification_failures.append(entry)
            if recoverable and later_valid:
                recovered_classification_failures.append(entry)
            else:
                fatal_classification_failures.append(entry)
    if non_persisted and status in ("passed", "not_exercised"):
        status = "failed"
        if error is None:
            error = AcceptanceError(
                "Recording proxy failed to persist HTTP records; evidence is incomplete",
                non_persisted_seqs=non_persisted)
    if fatal_classification_failures and status in ("passed", "not_exercised"):
        status = "failed"
        if error is None:
            error = AcceptanceError(
                "Provider response classification rejected a chat completion; "
                "truncation/transport/schema failure cannot be accepted silently",
                classifications=fatal_classification_failures)
    outputs = _scan_case_outputs(case_dir)
    final_classification = (chat_rows[-1].get("response_classification")
                            if chat_rows else None)
    classification_status = (
        "fatal" if fatal_classification_failures else
        "recovered_after_observed_schema_rejection"
        if recovered_classification_failures else "no_failures")
    record = {
        "schema": "ordinary-guided-acceptance-case-result-v1",
        "case": name,
        "status": status,
        "passed": status == "passed",
        "case_dir": str(Path(case_dir).resolve()),
        "elapsed_seconds": elapsed,
        "http_request_count": len(rows),
        "chat_completion_request_count": len(chat_rows),
        "non_persisted_proxy_records": non_persisted,
        "response_classification_failures": classification_failures,
        "recovered_response_classification_failures": recovered_classification_failures,
        "fatal_response_classification_failures": fatal_classification_failures,
        "response_classification_status": classification_status,
        "initial_response_classification": (
            chat_rows[0].get("response_classification") if chat_rows else None),
        "final_response_classification": final_classification,
        "requests": rows,
        "chat_completions": chat_rows,
        "wire_sequence": _wire_sequence(rows),
        "model_tool_calls": _model_tool_calls(rows),
        "provider_usage": _sum_usage(chat_rows),
        "checks": checks or {},
        "outputs": outputs,
        "error": _error_summary(error) if error is not None else None,
    }
    if error is not None:
        record["failure"] = classify_failure(
            error, events=_read_events_under(case_dir), proxy_rows=rows,
            stage=(extra or {}).get("stage"),
            context=(extra or {}).get("context"))
    if extra:
        record["extra"] = extra
    write(Path(case_dir) / "case-result.json", record)
    return record


def _common_case_bootstrap(output, name, evidence, assets, config, settings,
                           *, trace_enabled=True, extra_stage_data=None):
    case_dir = Path(output) / "cases" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    return case_dir


def _scope_and_register(case_dir, evidence, *, stage, trace_enabled=True):
    scope = _scope_for(case_dir, evidence, stage=stage)
    return scope


def _run_case1_read_evidence(output, evidence, assets, config, settings, service):
    name = "read_evidence_decide"
    started = time.monotonic()
    start_seq = service.proxy.snapshot()["request_count"]
    case_dir = Path(output) / "cases" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    result_internal = {"name": name, "case_dir": case_dir}
    deadline = started + float(config["bounds"]["max_case_wall_seconds"])
    service.set_case_deadline(deadline)
    try:
        scope = _scope_for(case_dir, evidence, stage="round_policy")
        new_protocol = config["interaction_protocol"] == "guided-knowledge-forms-v1"
        live, box, store, view, batch = _make_toolbox(
            case_dir, evidence, scope=scope, trace_enabled=True,
            guided_forms=new_protocol)
        dev = evidence["dev_report"]
        pool = evidence["pool_summary"]
        stale_skills = sorted(s for s in (dev.get("skill_counts") or {})
                              if int((pool.get("skill_counts") or {}).get(s) or 0) <= 0)
        skills = sorted(s for s in (dev.get("skill_counts") or {})
                        if int((pool.get("skill_counts") or {}).get(s) or 0) > 0)
        if not skills:
            raise AcceptanceBlocked("No development skill has remaining frozen-pool candidates",
                                    stale_skills=stale_skills)
        report_ref = store.register(
            kind="ability_dev", value=dev, scope=scope, roles=("lopt",))
        pool_ref = store.register(
            kind="pool_summary", value=pool, scope=scope, roles=("lopt",))
        feedback_id = "guided-accept-round-policy-" + digest({
            "model": evidence["model_hash"], "report": dev.get("report_hash"),
            "stage": "round_policy"})[:16]
        quota = int(pool.get("quota") or 1)
        work = build_work(
            stage="round_policy",
            scope=scope,
            inputs={"report_ref": report_ref, "pool_ref": pool_ref},
            budget={"selected_records": quota, "quota": quota,
                    "per_round_selected_records": [quota], "epochs": 1},
            feedback_id=feedback_id)
        development_result = {
            "result_id": dev.get("report_hash") or dev.get("result_id"),
            "model_hash": dev.get("model_hash"),
            "overall": copy.deepcopy(dev.get("counts")),
            "per_skill": copy.deepcopy(dev.get("skill_counts")),
        }
        work.update({
            "kind": "lopt_round_policy",
            "pool_summary": copy.deepcopy(pool),
            "visible_evidence_ids": sorted({feedback_id, report_ref["artifact_id"],
                                            pool_ref["artifact_id"],
                                            str(development_result["result_id"])}),
            "task": "round_policy", "outer_round": 1, "trace_enabled": True,
            "mode": "V3", "prompt_version": "framework-skill-protocol-v2",
            "accepted_model_ref": {"model_hash": evidence["model_hash"]},
            "development_result": development_result,
            "history": [],
            "system_state": {"quota": pool.get("quota"), "budgets": [quota],
                             "epochs": 1, "protocol": "skill_conditioned_v1"},
            "skill_catalog": skills,
            "metric_catalog": ["selection_dev"],
            "budget": {"selected_records": quota, "quota": quota,
                       "per_round_selected_records": [quota], "epochs": 1},
            "feedback_id": feedback_id,
            "constraints": {"final_benchmark": "unavailable",
                            "choose_main_skills_now": True,
                            "freeze_after_policy": True,
                            "prior_round_history": "excluded"},
        })
        if new_protocol:
            refs = box.stage_data.get("input_refs") or {}
            work["inputs"].update(refs)
            work["visible_evidence_ids"] = sorted(
                set(work["visible_evidence_ids"])
                | {ref["artifact_id"] for ref in refs.values()})
            work["domain"] = settings["domain"]
            work["capabilities"] = copy.deepcopy(box.stage_data.get("capabilities") or {})
            work["reference_groups"] = {}
            work["round_budgets"] = [quota]
        tools = live.tools_by_role()
        client, runtime, account = _make_runtime(
            case_dir, "guided-accept-read-evidence-decide", assets, config, settings,
            tools, proxy_endpoint=service.proxy.endpoint, deadline=deadline)
        reply = call_with_deadline(
            runtime, "lopt", work, deadline=deadline,
            timeout_seconds=config["bounds"]["request_timeout_seconds"])
        content = copy.deepcopy(reply.content)
        validate_round_policy(
            content, skill_ids=skills,
            visible_evidence_ids=work["visible_evidence_ids"], quota=quota,
            pool_counts=pool.get("skill_counts"))
        if content.get("cited_feedback_id") != feedback_id:
            raise ValueError("Round policy cites another feedback id")
        rows = _http_rows(service.proxy, start_seq)
        seq = _wire_sequence(rows)
        expected_read_tools = (["skill_report", "pool_summary", "skill_distribution_summary"]
                               if new_protocol else ["skill_report", "pool_summary"])
        successful_tools = [row.get("tool") for row in live.calls
                            if row.get("tool") in expected_read_tools
                            and "cursor" not in (row.get("request") or {})
                            and isinstance(row.get("observation"), dict)
                            and row["observation"].get("status") == "ok"]
        outputs = _scan_case_outputs(case_dir)
        states = outputs.get("guided_states") or []
        state = states[-1] if states else {}
        wire_read_calls_all = [
            call.get("name") for item in seq if item.get("mode") == "READ"
            for call in (item.get("model_tool_calls") or ())]
        wire_read_calls = [name for name in wire_read_calls_all
                           if name in expected_read_tools]
        checks = {
            "final_validated": True,
            "guided_sequence": seq,
            "successful_read_tools": successful_tools,
            "expected_read_tools": expected_read_tools,
            "exact_read_order": successful_tools == expected_read_tools,
            "wire_read_calls_all": wire_read_calls_all,
            "wire_read_calls": wire_read_calls,
            "wire_read_calls_match": wire_read_calls == expected_read_tools,
            "decide_after_reads": bool(seq) and seq[-1]["mode"] == "DECIDE",
            "all_requests_have_provider_usage": _sum_usage(_chat_rows(rows))["missing_usage_responses"] == 0,
            "tool_calls": [
                {"tool": row.get("tool"), "request": row.get("request"),
                 "status": (row.get("observation") or {}).get("status")
                 if isinstance(row.get("observation"), dict) else None}
                for row in live.calls],
            "committed": True,
            "visible_prompt_scope": scope,
            "decision": content,
        }
        checks["guided_state_committed"] = bool(state) and state.get("state") == "COMMITTED"
        checks["guided_state_reads"] = state.get("completed_tools")
        passed = bool(
            checks["final_validated"] and checks["exact_read_order"]
            and checks["wire_read_calls_match"]
            and checks["decide_after_reads"]
            and checks["all_requests_have_provider_usage"]
            and checks["guided_state_committed"]
            and checks["guided_state_reads"] == expected_read_tools)
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started,
            status="passed" if passed else "failed", checks=checks,
            error=None if passed else AcceptanceError(
                "Read/evidence/decide case did not observe exact guided sequence and commit",
                checks={k: checks[k] for k in (
                    "exact_read_order", "decide_after_reads",
                    "guided_state_committed", "all_requests_have_provider_usage")}),
            extra={"stage": "round_policy", "context": "read_evidence_decide",
                   "decision_content": content})
        result_internal.update({
            "work": copy.deepcopy(work), "tools": tools, "scope": copy.deepcopy(scope),
            "evidence_snapshot": {
                "dev_report": copy.deepcopy(dev),
                "pool_summary": copy.deepcopy(pool)},
            "content": content, "passed": passed,
        })
        return result, result_internal
    except BaseException as exc:
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started, status="failed",
            error=exc, extra={"stage": "round_policy",
                              "context": "read_evidence_decide"})
        result_internal["passed"] = False
        if not isinstance(exc, Exception):
            raise
        return result, result_internal


def _with_acceptance_card_note(work, note):
    updated = copy.deepcopy(work)
    card = updated.get("task_card")
    if not isinstance(card, dict):
        raise AcceptanceError("Acceptance work lacks a coordinator stage card")
    card["body"] = (str(card.get("body") or "") + " " + str(note)).strip()
    card["card_hash"] = digest({key: card.get(key) for key in (
        "stage", "title", "body", "tools", "output_schema", "prompt_protocol")})
    updated["task_card_hash"] = card["card_hash"]
    updated["work_notes"] = str(note)
    return updated


def _build_inner_revision_work(evidence, scope, *, report_ref=None, nice_ref=None):
    feedback = evidence["feedback"]
    findings = copy.deepcopy(feedback.get("findings") or [])
    observation_rows = []
    for finding in findings:
        skill = finding.get("skill")
        supports = finding.get("supports") or ([skill] if skill else [])
        observation_rows.append({
            "id": finding["evidence_id"], "evidence_id": finding["evidence_id"],
            "statement_type": finding.get("statement_type"), "skill": skill,
            "supports": list(supports), "value": finding.get("value"),
            "numerator": finding.get("numerator"),
            "denominator": finding.get("denominator"),
            "sample_scope": finding.get("sample_scope")})
    parent = evidence["program"]
    main_skills = list(evidence["parent_skills"])
    report_hash = ((evidence.get("leval_report") or {}).get("report_hash")
                   or feedback.get("scope_hash"))
    evidence_report = evidence.get("leval_report")
    if not isinstance(evidence_report, dict):
        evidence_report = {
            "report_hash": report_hash, "flow_id": evidence["flow"]["flow_id"],
            "batch_id": evidence["flow"]["batch_id"], "observations": [],
            "hypotheses": [], "unresolved": [], "recommended_changes": [],
            "insufficient_evidence": False, "questions": []}
    else:
        evidence_report = copy.deepcopy(evidence_report)
    inputs = {}
    if report_ref is not None:
        inputs["report_ref"] = report_ref
    if nice_ref is not None:
        inputs["nice_ref"] = nice_ref
    feedback_id = report_hash
    quota = int(evidence.get("quota") or 1)
    stage_work = build_work(
        stage="inner_revision", scope=scope, inputs=inputs,
        history_refs=[], extra={"history": []},
        budget={"revision_retry": 1, "max_retries_including_first": 1,
                "quota": quota},
        feedback_id=feedback_id)
    work = {
        **stage_work,
        "kind": "lopt_inner_revision", "task": "inner_revision",
        "trace_enabled": True, "mode": "V3",
        "parent_program": parent.to_dict(),
        "parent_program_id": parent.program_id,
        "parent_recipe_hash": parent.recipe_hash,
        "findings": findings,
        "visible_finding_ids": [f["evidence_id"] for f in findings],
        "change_intent_schema": "change-intent-v1",
        "evidence_report": evidence_report,
        "observations": observation_rows,
        "main_skills": main_skills,
        "require_skill_branches": False,
        "round_quota": quota,
        "skill_catalog": list(evidence["skills"]),
        "operator_catalog": sorted(_catalog_reference().keys()),
        "attempt_index": 1, "revision_retry": 1,
        "max_revision_retries_including_first": 1,
        "validation_metric": "nice_batch",
        "previous_errors": [],
        "constraints": {"final_benchmark": "unavailable",
                        "complete_program": True},
        "capabilities": {}, "reference_groups": {}, "round_budgets": [quota],
        "visible_evidence_ids": sorted(
            set(f["evidence_id"] for f in findings)
            | {feedback_id}
            | ({report_ref["artifact_id"]} if report_ref else set())
            | ({nice_ref["artifact_id"]} if nice_ref else set())),
    }
    return work, parent, main_skills, feedback_id, findings


def _catalog_reference():
    from self_curate.experiments.ordinary.v3_production import ServerV3BundleRuntime
    return ServerV3BundleRuntime._operator_catalog()


def _probe_program_stage(evidence, new_protocol):
    if new_protocol:
        from self_curate.search.skill_direction import skill_branches
        try:
            skill_branches(evidence["program"], evidence["parent_skills"])
        except ValueError as exc:
            if (os.environ.get("GUIDED_ACCEPT_LEGACY_INITIAL_DESIGN") != "1"
                    or "start each branch with one SkillSelect" not in str(exc)):
                raise
            # No evaluated per-skill parent exists in this legacy run. Exercise
            # lookup/correction on a real fresh design, never relabel old NICE.
            return "initial_program"
    return "inner_revision"


def _probe_program_work(evidence, scope, settings):
    if scope["stage"] == "inner_revision":
        return _build_inner_revision_work(evidence, scope)
    from self_curate.search.skill_direction import branch_template
    policy = settings.get("_validated_probe_policy")
    if not policy:
        raise AcceptanceBlocked("Legacy program requires a successful live round policy before initial design")
    skills = list(policy["main_skills"])
    policy_hash = policy.get("policy_hash") or digest(policy)
    feedback_id = "initial-program-" + digest({"scope": scope, "policy": policy_hash})
    quota = int(evidence["quota"])
    work = build_work(stage="initial_program", scope=scope, inputs={}, history_refs=[],
                      budget={"quota": quota, "epochs": 1}, feedback_id=feedback_id)
    work.update(kind="lopt_initial_program", task="initial_program", mode="V3",
                outer_round=scope["round"], trace_enabled=True,
                base_program=branch_template(evidence["program"], skills),
                round_policy=copy.deepcopy(policy), policy_hash=policy_hash,
                main_skills=skills, require_skill_branches=True, history=[],
                skill_catalog=list(evidence["skills"]), round_quota=quota,
                pool_summary=evidence["pool_summary"], feedback_id=feedback_id,
                visible_evidence_ids=[policy_hash, feedback_id],
                budget={"selected_records": quota, "per_round_selected_records": [quota],
                        "epochs": 1})
    return work, None, skills, feedback_id, []


def _validate_probe_program(content, parent, skills, findings, work):
    if parent is None:
        return validate_initial_program(content, policy_hash=work["policy_hash"], skills=skills)
    return validate_inner_revision(
        content, parent_program=parent, mode="V3", attempt_index=1, max_attempts=1,
        main_skills=skills, visible_evidence_ids={row["evidence_id"] for row in findings},
        finding_catalog={row["evidence_id"]: row for row in findings},
        require_change_intent=True)


def _run_case2_operator_supplement(output, evidence, assets, config, settings, service):
    name = "operator_supplement_read"
    started = time.monotonic()
    start_seq = service.proxy.snapshot()["request_count"]
    case_dir = Path(output) / "cases" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    deadline = started + float(config["bounds"]["max_case_wall_seconds"])
    service.set_case_deadline(deadline)
    try:
        new_protocol = config["interaction_protocol"] == "guided-knowledge-forms-v1"
        stage = _probe_program_stage(evidence, new_protocol)
        scope = _scope_for(case_dir, evidence, stage=stage)
        if stage == "initial_program":
            for key in ("execution_id", "batch_id", "program_hash"):
                scope.pop(key, None)
        catalog = _catalog_reference()
        live, box, store, view, batch = _make_toolbox(
            case_dir, evidence, scope=scope, trace_enabled=True,
            extra_stage_data={"operator_catalog": catalog} if stage == "initial_program" else {"operator_catalog": catalog,
                              "findings": copy.deepcopy(evidence["feedback"]["findings"]),
                              "finding_catalog_required": True,
                              "scope_hash": evidence["feedback"]["scope_hash"]},
            guided_forms=new_protocol)
        work, parent, main_skills, feedback_id, findings = _probe_program_work(
            evidence, scope, settings)
        if new_protocol:
            work["acceptance_operator_lookup"] = True
            refs = box.stage_data.get("input_refs") or {}
            work["inputs"].update(refs)
            work["domain"] = settings["domain"]
            work["capabilities"] = copy.deepcopy(box.stage_data.get("capabilities") or {})
            work["reference_groups"] = {}
            work["round_budgets"] = [int(evidence.get("quota") or 1)]
        if not new_protocol:
            work = _with_acceptance_card_note(
            work,
            "Acceptance supplement check: before submitting final_answer, use the "
            "explicitly permitted operator_catalog supplement once (for example "
            "request operator_names=[\"SampleSelect\"]), then return to the updated "
            "step and submit final_answer. If no edit is supported, return the exact "
            "parent program with no_change=true and change_intent changes=[].")
        tools = live.tools_by_role()
        client, runtime, account = _make_runtime(
            case_dir, "guided-accept-operator-supplement", assets, config, settings,
            tools, proxy_endpoint=service.proxy.endpoint, deadline=deadline)
        reply = call_with_deadline(
            runtime, "lopt", work, deadline=deadline,
            timeout_seconds=config["bounds"]["request_timeout_seconds"])
        content = copy.deepcopy(reply.content)
        normalized = _validate_probe_program(content, parent, main_skills, findings, work)
        if content.get("cited_feedback_id") != feedback_id:
            raise ValueError("Inner revision cites another feedback id")
        rows = _http_rows(service.proxy, start_seq)
        seq = _wire_sequence(rows)
        states = _scan_case_outputs(case_dir).get("guided_states") or []
        state = states[-1] if states else {}
        extra_read_observed = []
        for item in seq:
            for call in item.get("model_tool_calls") or ():
                if call.get("name") == "operator_catalog":
                    extra_read_observed.append({
                        "http_seq": item.get("http_seq"),
                        "mode": item.get("mode"),
                        "allowed_actions": item.get("allowed_actions"),
                        "remaining_operator_lookups": item.get("remaining_operator_lookups"),
                        "tool_choice": item.get("tool_choice"),
                        "parallel_tool_calls": item.get("parallel_tool_calls"),
                        "arguments": call.get("arguments")})
        supplement_allowed_and_used = bool(
            extra_read_observed
            and any("operator_catalog" in (row.get("allowed_actions") or ())
                    for row in extra_read_observed)
            and any((row.get("remaining_operator_lookups") or 0) > 0
                    for row in extra_read_observed)
            and int(state.get("extra_reads") or 0) >= 1
            and state.get("state") == "COMMITTED")
        checks = {
            "final_validated": True,
            "program_stage": stage, "revision_exercised": parent is not None,
            "no_change": normalized.get("no_change"),
            "supplement_observed": bool(extra_read_observed),
            "supplement_allowed_and_used": supplement_allowed_and_used,
            "supplement_requests": extra_read_observed,
            "guided_sequence": seq,
            "guided_state": state,
            "all_requests_have_provider_usage": _sum_usage(_chat_rows(rows))["missing_usage_responses"] == 0,
            "tool_calls": [
                {"tool": row.get("tool"), "request": row.get("request"),
                 "status": (row.get("observation") or {}).get("status")
                 if isinstance(row.get("observation"), dict) else None}
                for row in live.calls],
        }
        passed = bool(
            checks["final_validated"] and checks["supplement_allowed_and_used"]
            and checks["all_requests_have_provider_usage"]
            and state.get("state") == "COMMITTED")
        error = None if passed else AcceptanceError(
            "Permitted operator_catalog DECIDE supplement was not observed with valid commit"
            if not extra_read_observed else
            "Operator supplement permissions or final revision validation failed")
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started,
            status="passed" if passed else "failed", checks=checks,
            error=error, extra={"stage": stage,
                                "context": "operator_supplement_read",
                                "decision_content": content})
        return result
    except BaseException as exc:
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started, status="failed",
            error=exc, extra={"stage": locals().get("stage", "inner_revision"),
                              "context": "operator_supplement_read"})
        if not isinstance(exc, Exception):
            raise
        return result


class _DynamicTraceLevalSession(LevalSession):
    """Use the real LevalSession but let GuidedSteps schedule trace reads.

    Only the code-owned trace preflight is skipped once; all interactive model
    calls, tool execution, report validation and persistence remain real.
    """

    def _stage_has_success(self, stage):
        if (stage == "leval_trace"
                and not getattr(self, "_acceptance_trace_preflight_skipped", False)
                and not any(row.get("tool") == "sample_path" for row in self.observations)):
            self._acceptance_trace_preflight_skipped = True
            return True
        return super()._stage_has_success(stage)


def _leval_workspace(case_dir, evidence, scope, *, trace_enabled):
    feedback = (evidence["feedback"] if trace_enabled else
                _skill_feedback_trace(evidence, trace=False))
    return feedback


def _skill_feedback_trace(evidence, *, trace):
    from self_curate.analysis.evidence import skill_feedback
    feedback, audit = skill_feedback(
        evidence["nice"], evidence["flow"], trace=trace,
        include_internal_audit=True)
    validate_skill_feedback(feedback, flow=evidence["flow"], nice=evidence["nice"])
    return feedback


def _run_leval_cases(output, evidence, assets, config, settings, service, *,
                     trace_enabled):
    name = ("leval_representative_sample_path_feedback" if trace_enabled
            else "no_trace_permissions")
    started = time.monotonic()
    start_seq = service.proxy.snapshot()["request_count"]
    case_dir = Path(output) / "cases" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    deadline = started + float(config["bounds"]["max_case_wall_seconds"])
    service.set_case_deadline(deadline)
    try:
        stage = "leval_trace" if trace_enabled else "leval_evidence"
        scope = _scope_for(case_dir, evidence, stage=stage)
        feedback = _skill_feedback_trace(evidence, trace=trace_enabled)
        live, box, store, view, batch = _make_toolbox(
            case_dir, evidence, scope=scope, trace_enabled=trace_enabled,
            extra_stage_data={
                "findings": copy.deepcopy(feedback.get("findings") or []),
                "finding_catalog_required": True,
                "scope_hash": feedback.get("scope_hash"),
            })
        nice_ref = store.register(
            kind="nice_raw", value=evidence["nice"], scope=scope,
            roles=("leval", "lopt"))
        input_refs = {"nice_ref": nice_ref}
        flow_ref = None
        if trace_enabled:
            flow_ref = store.register(
                kind="flow", value=evidence["flow"], scope=scope,
                roles=("lexec", "leval", "lopt"))
            input_refs["flow_ref"] = flow_ref
        current = live.current
        current.stage_data["input_refs"] = input_refs
        current.stage_data["nice"] = copy.deepcopy(evidence["nice"])
        current.stage_data["skill_report"] = copy.deepcopy(evidence["dev_report"])
        tools = live.tools_by_role()
        client, runtime, account = _make_runtime(
            case_dir, "guided-accept-" + name, assets, config, settings,
            tools, proxy_endpoint=service.proxy.endpoint, deadline=deadline)
        session_cls = _DynamicTraceLevalSession if trace_enabled else LevalSession
        session = session_cls(
            runtime, live,
            max_steps=int(config["bounds"]["leval_max_steps"]),
            max_tool_calls=int(config["bounds"]["leval_max_tool_calls"]),
            timeout_seconds=min(float(config["bounds"]["request_timeout_seconds"]),
                                max(1.0, deadline - time.monotonic())),
            history_refs=[], state_path=case_dir / "leval-session.json",
            allow_trace=bool(trace_enabled))
        session.inner_mode = "nice"
        session.skill_feedback = feedback
        report = session.investigate()
        validate_report(report, flow_id=evidence["flow"]["flow_id"])
        if report.get("report_hash") != _report_hash(report):
            raise ValueError("Leval report hash differs from content")
        # Per-skill feedback is code-owned deterministic deterministic output.
        validated_feedback = _skill_feedback_trace(evidence, trace=trace_enabled)
        completion = {row.get("stage"): row.get("status")
                      for row in report.get("stage_completion") or []}
        rows = _http_rows(service.proxy, start_seq)
        seq = _wire_sequence(rows)
        checks = {
            "report_validated": True,
            "report_hash": report.get("report_hash"),
            "flow_id": report.get("flow_id"),
            "batch_id": report.get("batch_id"),
            "stage_completion": completion,
            "per_skill_feedback_validated": True,
            "per_skill_feedback_summary": {
                "scope_hash": validated_feedback.get("scope_hash"),
                "batch_surrogate": validated_feedback.get("batch_surrogate"),
                "skills_low_to_high": validated_feedback.get("skills_low_to_high"),
                "findings_count": len(validated_feedback.get("findings") or []),
            },
            "guided_sequence": seq,
            "tool_calls": [
                {"tool": row.get("tool"), "request": row.get("request"),
                 "status": (row.get("observation") or {}).get("status")
                 if isinstance(row.get("observation"), dict) else None}
                for row in live.calls],
            "all_requests_have_provider_usage": _sum_usage(_chat_rows(rows))["missing_usage_responses"] == 0,
        }
        if trace_enabled:
            observed_tools = [row["tool"] for row in live.calls]
            representative = next((row for row in live.calls
                                   if row.get("tool") == "representative_samples"), None)
            sample_path = next((row for row in live.calls
                                if row.get("tool") == "sample_path"), None)
            sample_id = None
            if representative is not None:
                try:
                    result = representative.get("observation") or {}
                    if isinstance(result, dict):
                        sample_row = (result.get("rows") or [{}])[0] or {}
                        sample_id = sample_row.get("sample_id") or sample_row.get("data_id")
                except Exception:
                    sample_id = None
            sample_path_request = sample_path.get("request") if sample_path else None
            sample_path_ok = bool(
                sample_path and isinstance(sample_path_request, dict)
                and sample_path_request.get("data_id") == sample_id
                and sample_path_request.get("flow_ref") == flow_ref["artifact_id"]
                and isinstance((sample_path.get("observation") or {}).get("path"), list)
                and (sample_path.get("observation") or {}).get("path"))
            checks.update({
                "tool_order": observed_tools,
                "representative_sample_id": sample_id,
                "sample_path_request": sample_path_request,
                "sample_path_verified": sample_path_ok,
                "representative_before_sample_path": (
                    observed_tools.index("representative_samples")
                    < observed_tools.index("sample_path")
                    if "representative_samples" in observed_tools
                    and "sample_path" in observed_tools else False),
                "trace_stage_complete": completion.get("leval_trace") == "complete",
                "all_other_stages_complete": all(
                    completion.get(key) == "complete" for key in (
                        "leval_nice_validity", "leval_distribution", "leval_evidence")),
            })
            passed = bool(
                checks["report_validated"] and checks["per_skill_feedback_validated"]
                and checks["sample_path_verified"]
                and checks["representative_before_sample_path"]
                and checks["trace_stage_complete"] and checks["all_other_stages_complete"]
                and checks["all_requests_have_provider_usage"])
        else:
            sample_ids = sorted(str(key) for key in
                                ((evidence["nice"].get("sample_scores") or {}).keys()))
            wire_parts = []
            for row in _chat_rows(rows):
                evidence_path = row.get("evidence_file")
                if evidence_path and Path(evidence_path).is_file():
                    try:
                        full = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
                        wire_parts.append(json.dumps(full.get("request_body"),
                                                     ensure_ascii=False, sort_keys=True))
                    except Exception:
                        pass
                wire_parts.append(json.dumps(row.get("request_summary"),
                                             ensure_ascii=False, sort_keys=True))
            wire_text = "\n".join(wire_parts)
            report_text = json.dumps(report, ensure_ascii=False, sort_keys=True)
            leaked = [sid for sid in sample_ids if sid in wire_text or sid in report_text]
            trace_markers = [marker for marker in (
                "sample_path", "representative_samples", "nice_sample_scores",
                "round_history") if marker in wire_text or marker in report_text]
            denied_before = len(live.calls)
            blocked = live.call(
                "leval", "sample_path",
                {"flow_ref": "unavailable-in-no-trace", "data_id": "unavailable"},
                source="acceptance_permission_check")
            checks.update({
                "no_trace_block_response": blocked,
                "no_trace_permission_denied": (
                    isinstance(blocked, dict)
                    and blocked.get("status") == "blocked"
                    and blocked.get("error_code") == "TRACE_DISABLED_BY_VARIANT"),
                "no_trace_block_added_no_call": len(live.calls) == denied_before,
                "leaked_sample_ids": leaked,
                "trace_markers_in_wire_or_report": trace_markers,
                "all_declared_tools_final_answer_only": all(
                    set((row.get("request_summary") or {}).get("tools") or ()) <= {"final_answer"}
                    for row in _chat_rows(rows)),
                "trace_stage_disabled": completion.get("leval_trace") == "disabled_by_variant",
                "observed_tools": [row.get("tool") for row in live.calls
                                   if row.get("source") != "acceptance_permission_check"],
            })
            passed = bool(
                checks["report_validated"] and checks["per_skill_feedback_validated"]
                and checks["no_trace_permission_denied"]
                and checks["no_trace_block_added_no_call"]
                and not leaked and not trace_markers
                and checks["all_declared_tools_final_answer_only"]
                and checks["trace_stage_disabled"]
                and checks["all_requests_have_provider_usage"])
        error = None if passed else AcceptanceError(
            "Leval trace/per-skill feedback case failed its structural checks"
            if trace_enabled else
            "No-trace permission/non-leakage checks failed")
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started,
            status="passed" if passed else "failed", checks=checks,
            error=error, extra={"stage": stage, "context": name,
                                "report": report})
        return result
    except BaseException as exc:
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started, status="failed",
            error=exc, extra={"stage": stage, "context": name})
        if not isinstance(exc, Exception):
            raise
        return result


def _run_case4_error_correction(output, evidence, assets, config, settings, service):
    name = "error_correction"
    started = time.monotonic()
    start_seq = service.proxy.snapshot()["request_count"]
    case_dir = Path(output) / "cases" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    deadline = started + float(config["bounds"]["max_case_wall_seconds"])
    service.set_case_deadline(deadline)
    try:
        new_protocol = config["interaction_protocol"] == "guided-knowledge-forms-v1"
        stage = _probe_program_stage(evidence, new_protocol)
        scope = _scope_for(case_dir, evidence, stage=stage)
        if stage == "initial_program":
            for key in ("execution_id", "batch_id", "program_hash"):
                scope.pop(key, None)
        catalog = _catalog_reference()
        live, box, store, view, batch = _make_toolbox(
            case_dir, evidence, scope=scope, trace_enabled=True,
            extra_stage_data={"operator_catalog": catalog} if stage == "initial_program" else {"operator_catalog": catalog,
                              "findings": copy.deepcopy(evidence["feedback"]["findings"]),
                              "finding_catalog_required": True,
                              "scope_hash": evidence["feedback"]["scope_hash"]},
            guided_forms=new_protocol)
        work, parent, main_skills, feedback_id, findings = _probe_program_work(
            evidence, scope, settings)
        if new_protocol:
            refs = box.stage_data.get("input_refs") or {}
            work["inputs"].update(refs)
            work["domain"] = settings["domain"]
            work["capabilities"] = copy.deepcopy(box.stage_data.get("capabilities") or {})
            work["reference_groups"] = {}
            work["round_budgets"] = [int(evidence.get("quota") or 1)]
        # No forced mistake is requested here.  The real model submits its
        # ordinary answer; schema/business validation may naturally trigger the
        # correction loop.  A valid first answer is recorded as not_exercised
        # rather than failed.  Synthetic fault-injected correction checks live
        # in the local check script and never alter a real model response.
        tools = live.tools_by_role()
        client, runtime, account = _make_runtime(
            case_dir, "guided-accept-error-correction", assets, config, settings,
            tools, proxy_endpoint=service.proxy.endpoint, deadline=deadline)
        reply = call_with_deadline(
            runtime, "lopt", work, deadline=deadline,
            timeout_seconds=config["bounds"]["request_timeout_seconds"])
        content = copy.deepcopy(reply.content)
        _validate_probe_program(content, parent, main_skills, findings, work)
        if content.get("cited_feedback_id") != feedback_id:
            raise ValueError("Inner revision cites another feedback id")
        rows = _http_rows(service.proxy, start_seq)
        seq = _wire_sequence(rows)
        events = _read_events_under(case_dir)
        invalid = [row for row in events
                   if str(row.get("event", "")).startswith("invalid_")]
        recoverable_rejections = [
            row for row in events
            if row.get("event") == "provider_response_rejected"
            and row.get("recoverable") is True]
        correction_observed = (
            (len(invalid) >= 1 or len(recoverable_rejections) >= 1)
            and len(_chat_rows(rows)) >= 2)
        checks = {
            "final_validated": True,
            "program_stage": stage, "revision_exercised": parent is not None,
            "correction_observed": bool(correction_observed),
            "validation_rejections": len(invalid),
            "recoverable_provider_schema_rejections": len(recoverable_rejections),
            "rejected_reasons": [str(row.get("reason"))[:1000] for row in invalid] + [
                str(row.get("reason"))[:1000] for row in recoverable_rejections],
            "guided_sequence": seq,
            "guided_requests": len(_chat_rows(rows)),
            "all_requests_have_provider_usage": _sum_usage(_chat_rows(rows))["missing_usage_responses"] == 0,
            "tool_calls": [
                {"tool": row.get("tool"), "request": row.get("request"),
                 "status": (row.get("observation") or {}).get("status")
                 if isinstance(row.get("observation"), dict) else None}
                for row in live.calls],
        }
        # The correction path is exercised only when a real validator rejection
        # was followed by a corrected valid answer.  A valid first attempt is
        # recorded as not_exercised, distinct from failed and from covered.
        passed = bool(checks["final_validated"] and correction_observed
                      and checks["all_requests_have_provider_usage"])
        status = "passed" if passed else (
            "not_exercised" if checks["final_validated"] else "failed")
        if status == "not_exercised":
            checks["note"] = ("Model produced a valid answer without triggering the correction path; "
                              "this run did not exercise error correction.")
            checks["not_exercised_reason"] = "no_natural_validation_rejection_observed"
        error = None if status != "failed" else AcceptanceError(
            "Error correction case did not finish with a valid corrected answer")
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started, status=status,
            checks=checks, error=error,
            extra={"stage": stage, "context": "error_correction",
                   "decision_content": content})
        return result
    except BaseException as exc:
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started, status="failed",
            error=exc, extra={"stage": locals().get("stage", "inner_revision"),
                              "context": "error_correction"})
        if not isinstance(exc, Exception):
            raise
        return result


def zero_dispatch_recovery_gate(global_deadline, *, now=None):
    """Gate completed-step recovery on wall time only.

    Recovery returns an already-committed decision and must not dispatch a
    model request, so an exhausted chat request budget must never block it.
    Only a true wall-clock timeout blocks the case, with that exact reason.
    """
    current = time.monotonic() if now is None else float(now)
    if current >= float(global_deadline):
        return False, {
            "category": "timeout",
            "reason": "Global wall time bound exhausted before recovery case",
        }
    return True, None


def _run_case6_recovery(output, evidence, assets, config, settings, service,
                        case1_result, case1_internal):
    name = "completed_step_recovery"
    started = time.monotonic()
    start_seq = service.proxy.snapshot()["request_count"]
    case_dir = Path(output) / "cases" / name
    case_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not case1_result.get("passed") or not case1_internal.get("passed"):
            return _finalize_case(
                name, case_dir, service.proxy, start_seq, started,
                status="blocked", error=AcceptanceBlocked(
                    "Completed-step recovery needs a passed READ/DECIDE case"),
                extra={"stage": "round_policy", "context": name})
        case1_dir = Path(case1_internal["case_dir"])
        states = sorted(_find_guided_state_files(case1_dir))
        if not states:
            raise AcceptanceError("Read/decide guided state file is missing")
        state_path = states[-1]
        state_before = state_path.read_bytes()
        state_sha_before = hashlib.sha256(state_before).hexdigest()
        scope = case1_internal["scope"]
        work = case1_internal["work"]
        dev = case1_internal["evidence_snapshot"]["dev_report"]
        pool = case1_internal["evidence_snapshot"]["pool_summary"]
        store = ArtifactStore(case_dir / "artifacts", run_id=case1_dir.name)
        report_ref = store.register(
            kind="ability_dev", value=dev, scope=scope, roles=("lopt",))
        pool_ref = store.register(
            kind="pool_summary", value=pool, scope=scope, roles=("lopt",))
        # Registering the same values with the same scope reproduces the same
        # artifact IDs; verify identically bound refs before recovery.
        if (work["inputs"]["report_ref"]["artifact_id"] != report_ref["artifact_id"]
                or work["inputs"]["pool_ref"]["artifact_id"] != pool_ref["artifact_id"]):
            raise AcceptanceError("Recovery artifact identities differ from original work")
        new_protocol = config["interaction_protocol"] == "guided-knowledge-forms-v1"
        live, box, store2, view, batch = _make_toolbox(
            case_dir, evidence, scope=scope, trace_enabled=True,
            artifacts=store, extra_stage_data={}, guided_forms=new_protocol)
        tools = live.tools_by_role()
        deadline = started + float(config["bounds"]["max_case_wall_seconds"])
        service.set_case_deadline(deadline)
        client, runtime, account = _make_runtime(
            case1_dir, "guided-accept-read-evidence-decide", assets, config, settings,
            tools, proxy_endpoint=service.proxy.endpoint, deadline=deadline)
        reply = call_with_deadline(
            runtime, "lopt", work, deadline=deadline,
            timeout_seconds=config["bounds"]["request_timeout_seconds"])
        content = copy.deepcopy(reply.content)
        state_after = state_path.read_bytes()
        rows = _http_rows(service.proxy, start_seq)
        chat_rows = _chat_rows(rows)
        events = _read_events_under(case1_dir)
        recovery_events = [row for row in events
                           if row.get("event") == "guided_committed_recovery"]
        usage = reply.usage
        checks = {
            "recovered_exact_decision": content == case1_internal["content"],
            "state_bytes_unchanged": state_after == state_before,
            "state_sha256_before": state_sha_before,
            "state_sha256_after": hashlib.sha256(state_after).hexdigest(),
            "chat_completion_requests_during_recovery": len(chat_rows),
            "model_calls_zero_chat": len(chat_rows) == 0,
            "recovery_usage": {
                "agent_input_tokens": usage.agent_input_tokens,
                "agent_output_tokens": usage.agent_output_tokens,
            },
            "recovery_zero_tokens": (
                (usage.agent_input_tokens or 0) == 0
                and (usage.agent_output_tokens or 0) == 0),
            "guided_committed_recovery_events": len(recovery_events),
            "recovery_event_zero_calls": bool(recovery_events) and all(
                row.get("model_calls") == 0 and row.get("tool_calls") == 0
                for row in recovery_events),
            "all_non_model_http_requests": [
                {"seq": row.get("seq"), "path": row.get("path"),
                 "status": row.get("response_status")} for row in rows],
        }
        passed = bool(
            checks["recovered_exact_decision"] and checks["state_bytes_unchanged"]
            and checks["model_calls_zero_chat"] and checks["recovery_zero_tokens"]
            and checks["recovery_event_zero_calls"])
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started,
            status="passed" if passed else "failed", checks=checks,
            error=None if passed else AcceptanceError(
                "Completed-step recovery did not return the exact committed decision with zero calls"),
            extra={"stage": "round_policy", "context": name,
                   "recovery_role_root": str((case1_dir / "roles").resolve()),
                   "source_guided_state": str(state_path.resolve())})
        return result
    except BaseException as exc:
        result = _finalize_case(
            name, case_dir, service.proxy, start_seq, started, status="failed",
            error=exc, extra={"stage": "round_policy", "context": name})
        if not isinstance(exc, Exception):
            raise
        return result


def _preflight_outputs(output, settings, config, assets, evidence, old_inspections):
    write(Path(output) / "preflight.json", {
        "schema": "ordinary-guided-role-acceptance-preflight-v1",
        "time_utc": _utc_now(),
        "profile": settings["model_profile"],
        "config_path": config["config_path"],
        "config_sha256": config["config_sha256"],
        "model_profiles_path": config["model_profiles_path"],
        "model_path": settings["model_path"],
        "tokenizer": settings["tokenizer"],
        "pool": settings["pool"],
        "source_run": settings["source_run"],
        "gpu_uuid": settings["gpu_uuid"],
        "port": settings["port"],
        "output": settings["output"],
        "adapter": settings.get("adapter"),
        "adapter_hash": assets.get("adapter_hash"),
        "model_ref": assets["model_ref"].to_dict(),
        "model_directory_check": assets["model_directory_check"],
        "tokenizer_profile_check": assets["tokenizer_profile_check"],
        "tokenizer_files_sha256": assets.get("tokenizer_files_sha256"),
        "tokenizer_provenance_verified": False,
        "tokenizer_provenance_note": assets.get("tokenizer_provenance_note"),
        "weights_provenance_verified": False,
        "identity_basis": ("local model directory config/dtype/model_type and "
                           "fingerprint are self-consistent with declared revision; "
                           "cryptographic provenance from the declared HF repository "
                           "revision is not independently proven by local files"),
        "frozen_evidence": {
            "model_hash": evidence["model_hash"],
            "dev_report_source": evidence["dev_report_source"],
            "dev_report_hash": (evidence["dev_report"].get("report_hash")),
            "flow_dir": evidence["flow_dir"],
            "flow_id": evidence["flow"].get("flow_id"),
            "batch_id": evidence["flow"].get("batch_id"),
            "nice_source": evidence["nice_source"],
            "leval_report_source": evidence.get("leval_report_source"),
            "feedback_scope_hash": evidence["feedback"].get("scope_hash"),
            "pool_path": evidence["pool_path"],
            "pool_summary": evidence["pool_summary"],
            "program_source": evidence["program_source"],
            "parent_skills": evidence["parent_skills"],
        },
        "old_runs": old_inspections,
        "config_check": validate_repo_configs(),
        "model_profile_contract": MODEL_PROFILES[settings["model_profile"]],
    })


def _preflight_service_checks(service, config, settings, assets, evidence):
    return {
        "schema": "ordinary-guided-role-acceptance-runtime-v1",
        "config_profile": settings["model_profile"],
        "launch_receipt": service.receipt,
        "recording_proxy": service.proxy.snapshot(),
        "service_gpu_uuid": settings["gpu_uuid"],
        "bounds": config["bounds"],
        "frozen_evidence_summary": evidence["feedback_summary"],
        "no_dev_evaluation": True,
        "no_gradients_or_training": True,
    }


def classify_suite_outcome(case_statuses):
    """Distinguish passed, incomplete/not exercised and failed suites."""
    statuses = list(case_statuses.values()) if isinstance(case_statuses, dict) else list(case_statuses)
    failed = [status for status in statuses if status not in ("passed", "not_exercised")]
    not_exercised = [status for status in statuses if status == "not_exercised"]
    if failed:
        return "failed"
    if not_exercised:
        return "incomplete_not_exercised"
    return "passed"


def exit_code_for_status(status):
    return (0 if status == "passed" else
            3 if status == "incomplete_not_exercised" else
            2 if status == "blocked" else 1)


def run_acceptance(config_path, *, environ=None, overrides=None, root=None):
    """Execute one bounded real-server acceptance run in a fresh directory."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[4]
    config = load_acceptance_config(config_path, root=root)
    settings = resolve_settings(config, environ=environ, overrides=overrides)
    if config["interaction_protocol"] == "guided-knowledge-forms-v1":
        os.environ["SELF_CURATE_GUIDED_FORMS"] = "1"
        os.environ.pop("SELF_CURATE_GUIDED_STEPS", None)
        settings["_guided_forms_block"] = {
            "enabled": True, "protocol": config["interaction_protocol"],
            "knowledge_forms_version": config["knowledge_forms_version"],
            "resource_sha256": config.get("resource_sha256"),
            "domain": settings["domain"],
        }
        guided_env = "SELF_CURATE_GUIDED_FORMS=1"
    else:
        os.environ["SELF_CURATE_GUIDED_STEPS"] = "1"
        os.environ.pop("SELF_CURATE_GUIDED_FORMS", None)
        guided_env = "SELF_CURATE_GUIDED_STEPS=1"
    output = Path(settings["output"])
    old_roots = list(settings["old_runs"])
    validate_output_isolation(output, old_roots)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "schema": "ordinary-guided-role-acceptance-result-v1",
        "started_utc": _utc_now(),
        "synthetic": False,
        "local_cpu_only": False,
        "real_model_required": True,
        "output": str(output.resolve()),
        "config": config["config_path"],
        "profile": settings["model_profile"],
        "gpu_uuid": settings["gpu_uuid"],
        "guided_env": guided_env,
        "interaction_protocol": config["interaction_protocol"],
        "guided_step_schema": config["guided_step_schema"],
        "status": "running",
        "passed": False,
        "cases": {},
    }
    started_all = time.monotonic()
    global_deadline = started_all + float(config["bounds"]["max_total_wall_seconds"])
    fatal_base_exception = None
    dispatch_budget = DispatchBudget(
        max_requests=int(config["bounds"]["max_model_requests"]),
        deadline=global_deadline,
        max_case_seconds=float(config["bounds"]["max_case_wall_seconds"]),
        default_request_timeout=float(config["bounds"]["request_timeout_seconds"]),
        label="guided_acceptance_chat_dispatch")
    settings["_dispatch_budget"] = dispatch_budget
    service = None
    read_hashes = {}
    old_fingerprints = {}
    evidence = None
    try:
        old_inspections = []
        for old_root in old_roots:
            before = fingerprint_tree(old_root)
            old_fingerprints[str(old_root)] = before
            old_inspections.append(inspect_old_run(
                old_root, acceptance_root=output / "old-run-check"
                / hashlib.sha256(str(Path(old_root).resolve()).encode()).hexdigest()[:12]))
        for item in old_inspections:
            legacy = item.get("legacy_v2_check") or {}
            if legacy.get("status") == "accepted_or_unclassified":
                raise AcceptanceError("Legacy guided-step-v2 checkpoint was not rejected",
                                      old_run=item.get("root"), legacy=legacy)
        result["old_runs"] = old_inspections
        write(output / "old-runs-readonly.json", {
            "schema": "ordinary-guided-acceptance-old-runs-v1", "old_runs": old_inspections})
        assets = prepare_assets(settings)
        evidence = load_frozen_evidence(
            settings["source_run"], model_ref=assets["model_ref"],
            overrides={key: settings.get(key) for key in (
                "dev_report", "flow_dir", "nice_report", "pool", "program")
                if settings.get(key)},
            read_hashes=read_hashes)
        _preflight_outputs(output, settings, config, assets, evidence, old_inspections)
        service = OwnedService(
            settings, assets, config, global_deadline=global_deadline,
            dispatch_budget=dispatch_budget).start()
        settings["_client_model_id"] = service.client_model_id
        settings["_identity_check"] = service.identity_check
        runtime_checks = _preflight_service_checks(
            service, config, settings, assets, evidence)
        write(output / "runtime-preflight.json", runtime_checks)
        write(output / "frozen-evidence-summary.json", {
            "schema": "ordinary-guided-acceptance-evidence-summary-v1",
            "source_run": evidence["source_run"],
            "model_hash": evidence["model_hash"],
            "dev_report": evidence["dev_report"],
            "flow_id": evidence["flow"].get("flow_id"),
            "batch_id": evidence["flow"].get("batch_id"),
            "nice_batch_id": evidence["nice"].get("batch_id"),
            "feedback_summary": evidence["feedback_summary"],
            "pool_summary": evidence["pool_summary"],
            "program_source": evidence["program_source"],
            "program_hash": evidence["program"].recipe_hash,
            "parent_skills": evidence["parent_skills"],
            "read_hashes": read_hashes,
            "note": "Frozen evidence was read only; no dev evaluation, gradient, training or NICE scoring was run.",
        })
        case_results = {}
        case1_result, case1_internal = _run_case1_read_evidence(
            output, evidence, assets, config, settings, service)
        case_results["read_evidence_decide"] = case1_result
        if case1_result.get("passed") and case1_internal.get("passed"):
            settings["_validated_probe_policy"] = copy.deepcopy(case1_internal["content"])
        write(output / "cases" / "read_evidence_decide" / "case-result.json", case1_result)
        # Stop remaining model work if total request/wall bounds are exhausted.
        def within_global_budget():
            return (dispatch_budget.remaining_requests() > 0
                    and time.monotonic() < global_deadline)
        for case_name, runner in (
                ("operator_supplement_read",
                 lambda: _run_case2_operator_supplement(
                     output, evidence, assets, config, settings, service)),
                ("leval_representative_sample_path_feedback",
                 lambda: _run_leval_cases(
                     output, evidence, assets, config, settings, service,
                     trace_enabled=True)),
                ("error_correction",
                 lambda: _run_case4_error_correction(
                     output, evidence, assets, config, settings, service)),
                ("no_trace_permissions",
                 lambda: _run_leval_cases(
                     output, evidence, assets, config, settings, service,
                     trace_enabled=False))):
            if not within_global_budget():
                failed = {
                    "schema": "ordinary-guided-acceptance-case-result-v1",
                    "case": case_name, "status": "blocked", "passed": False,
                    "error": {"type": "AcceptanceBlocked",
                              "message": "Global acceptance request/wall bound exhausted"},
                    "failure": {"category": "timeout",
                                "reason": "Global acceptance request/wall bound exhausted"},
                    "checks": {}, "requests": [], "chat_completions": []}
                case_results[case_name] = failed
                continue
            case_results[case_name] = runner()
        recovery_allowed, recovery_failure = zero_dispatch_recovery_gate(
            global_deadline)
        if recovery_allowed:
            case_results["completed_step_recovery"] = _run_case6_recovery(
                output, evidence, assets, config, settings, service,
                case1_result, case1_internal)
        else:
            case_results["completed_step_recovery"] = {
                "schema": "ordinary-guided-acceptance-case-result-v1",
                "case": "completed_step_recovery", "status": "blocked",
                "passed": False,
                "error": {"type": "AcceptanceBlocked",
                          "message": recovery_failure["reason"]},
                "failure": recovery_failure,
                "checks": {}, "requests": [], "chat_completions": []}
        result["cases"] = {name: case_results.get(name) for name in EXPECTED_CASES}
        # Persist the internal snapshot needed by the final report without large work bodies.
        write(output / "case-suite.json", result["cases"])
        case_statuses = {name: (result["cases"].get(name) or {}).get("status")
                         for name in EXPECTED_CASES}
        result["case_statuses"] = case_statuses
        all_passed = all(status == "passed" for status in case_statuses.values())
        failed_cases = [name for name, status in case_statuses.items()
                        if status not in ("passed", "not_exercised")]
        not_exercised_cases = [name for name, status in case_statuses.items()
                               if status == "not_exercised"]
        result["all_cases_passed"] = bool(all_passed)
        result["not_exercised_cases"] = not_exercised_cases
        result["failed_cases"] = failed_cases
        result["suite_complete"] = bool(not failed_cases)
        result["suite_outcome"] = classify_suite_outcome(case_statuses)
    except BaseException as exc:
        result["failure"] = _error_summary(exc)
        result["failure"]["category"] = classify_failure(
            exc, events=_read_events_under(output) if output.is_dir() else [],
            proxy_rows=[]).get("category")
        if isinstance(exc, AcceptanceBlocked):
            result["status"] = "blocked"
        else:
            result["status"] = "failed"
        if not isinstance(exc, Exception):
            fatal_base_exception = exc
            result["cancelled_or_interrupted"] = True
            result["fatal_exception_type"] = type(exc).__name__
    finally:
        stop_receipt = None
        if service is not None:
            try:
                stop_receipt = service.stop()
            except BaseException as exc:
                result.setdefault("cleanup_failure", _error_summary(exc))
                result["passed"] = False
        result["service_stop"] = stop_receipt
        budget_snapshot = dispatch_budget.snapshot()
        result["dispatch_budget"] = budget_snapshot
        try:
            write(output / "dispatch-budget.json", budget_snapshot)
        except BaseException as exc:
            result.setdefault("dispatch_receipt_write_failure", _error_summary(exc))
            result["passed"] = False
        if evidence is not None:
            try:
                verify_read_hashes(read_hashes)
                result["frozen_read_hashes_unchanged"] = True
            except BaseException as exc:
                result["frozen_read_hashes_unchanged"] = False
                result["readonly_failure"] = _error_summary(exc)
            result["frozen_read_hashes"] = read_hashes
        old_checks = []
        for root_text, before in old_fingerprints.items():
            after = fingerprint_tree(root_text)
            unchanged, differences = compare_fingerprints(before, after)
            old_checks.append({"root": root_text, "unchanged": unchanged,
                               "differences": differences})
            if not unchanged:
                result["passed"] = False
        result["old_runs_unchanged"] = all(item["unchanged"] for item in old_checks) \
            if old_checks else True
        result["old_runs_tree_check"] = old_checks
        result["elapsed_seconds"] = round(time.monotonic() - started_all, 6)
        if result.get("status") == "running":
            suite_outcome = result.get("suite_outcome")
            all_passed = bool(result.get("all_cases_passed"))
            readonly_ok = bool(result.get("frozen_read_hashes_unchanged", True)
                               and result.get("old_runs_unchanged", True)
                               and not result.get("cleanup_failure"))
            result["passed"] = bool(all_passed and readonly_ok)
            if suite_outcome == "incomplete_not_exercised" and readonly_ok:
                result["status"] = "incomplete_not_exercised"
            elif all_passed and readonly_ok:
                result["status"] = "passed"
            else:
                result["status"] = "failed"
        result["exit_code"] = exit_code_for_status(result.get("status"))
        result["finished_utc"] = _utc_now()
        write(output / "result.json", result)
    if fatal_base_exception is not None:
        raise fatal_base_exception
    return result
