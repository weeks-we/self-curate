"""One frozen model client, fixed role prompts, and independent role histories."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import RLock
from time import perf_counter
from types import MappingProxyType
import uuid

from self_curate.contracts import (
    ArtifactRef,
    ComputeCost,
    ContractError,
    CostEvent,
    CostLedger,
    ErrorCode,
    ModelRef,
    ResourceUsage,
    canonical_json,
    digest,
    parse_contract,
)
from self_curate.contracts.parsing import fields, load_json, model_ref
from self_curate.contracts.types import integer, require, text
from self_curate.contracts.workflow import finite
from self_curate.data.pool import _publish, _staging_directory, write_json, file_sha256
from .prompts import ROLES, PromptTemplate, default_prompts
from .context import ContextPolicy, char_token_counter, pack_role_context, tool_token_estimate
from .history import RoleHistory
from .client import SharedModelClient
from .scope import RoleScope, parse_role_scope, infer_scope
from self_curate.experiments.ordinary.observability import (
    current_observer, role_trace,
)


def _safe_observe(function, *args, **kwargs):
    """Output-only hooks must never change workflow behavior."""
    try:
        return function(*args, **kwargs)
    except Exception:
        return None

TOOL_NAMES = {
    "lexec": ("execute_selection",),
    "leval": ("interpret_validation",),
    "lopt": ("optimize_program",),
}


@dataclass(frozen=True)
class RoleReply:
    role: str
    call_id: str
    content_json: str
    usage: ResourceUsage

    def __post_init__(self):
        require(
            self.role in ROLES and isinstance(self.usage, ResourceUsage),
            "Invalid role reply identity/usage",
        )
        text(self.call_id, "reply call_id")
        require(
            type(self.content_json) is str
            and type(load_json(self.content_json)) is dict,
            "Role reply must contain immutable JSON object",
        )

    @property
    def content(self):
        return load_json(self.content_json)


class RoleRuntime:
    """The client must be stateless: each call receives its complete role context.

    Parameter identity is pinned here; an actual remote client must additionally
    attest the revision loaded by its service. This module never loads weights.
    """

    def __init__(
        self,
        client: SharedModelClient,
        *,
        model: ModelRef,
        session_id: str,
        prompts=None,
        backend: str,
        history_window: int = 8,
        attempt_id=None,
        tool_names=None,
        task_states=None,
        context_token_budget=None,
        token_counter=None,
        context_policy=None,
        tool_definitions=None,
        guided_forms=None,
    ):
        require(isinstance(model, ModelRef), "Expected pinned ModelRef")
        text(session_id, "session_id")
        require(backend in ("mock", "real"), "Declare execution backend")
        if attempt_id is not None:
            text(attempt_id, "attempt_id")
        require(
            backend != "real" or model.tokenizer.backend != "fixture",
            "Fixture model cannot be real",
        )
        integer(history_window, "history_window")
        require(history_window <= 256, "History context window is too large")
        require(
            client is not None and client.model_ref == model,
            "Shared client must match pinned ModelRef",
            ErrorCode.STALE_CACHE,
        )
        templates = default_prompts() if prompts is None else dict(prompts)
        require(
            set(templates) == set(ROLES)
            and all(
                isinstance(templates[r], PromptTemplate) and templates[r].role == r
                for r in ROLES
            ),
            "Provide one prompt for each role",
        )
        self._model = model
        self._client = client
        self._session_id = session_id
        self._backend = backend
        self._attempt_id = attempt_id
        self._scope = RoleScope()
        self._task_states = {role: dict((task_states or {}).get(role) or {}) for role in ROLES}
        if context_policy is None and context_token_budget is not None:
            context_policy = ContextPolicy(limit=int(context_token_budget))
        elif context_policy is not None and not isinstance(context_policy, ContextPolicy):
            context_policy = ContextPolicy(**dict(context_policy))
        if context_policy is not None and context_policy.counter_kind is None:
            context_policy = replace(
                context_policy,
                counter_kind=getattr(token_counter or char_token_counter, "kind", "callable"),
            )
        client_max = getattr(client, "max_tokens", None)
        if context_policy is not None and client_max is not None:
            require(
                int(client_max) == int(context_policy.output_reserve),
                "Context output reserve differs from the client max_tokens",
                ErrorCode.INVALID_CONFIG,
                context_output_reserve=context_policy.output_reserve,
                client_max_tokens=client_max,
            )
        self._context_policy = context_policy
        self._context_token_budget = (
            None if context_policy is None else int(context_policy.limit)
        )
        self._token_counter = token_counter or (
            char_token_counter if context_policy is not None else None
        )
        self._tool_definitions = {
            role: list((tool_definitions or {}).get(role) or ()) for role in ROLES
        }
        if guided_forms is not None:
            from .knowledge_forms import normalize_guided_forms_config
            guided_forms = normalize_guided_forms_config(guided_forms, source="runtime guided_forms")
        self._guided_forms = guided_forms
        self._tool_names = {
            role: tuple(TOOL_NAMES[role]) + tuple((tool_names or {}).get(role, ()))
            for role in ROLES
        }
        self._prompts = MappingProxyType(templates)
        self._window = history_window
        self._histories = {
            r: RoleHistory(
                r,
                self.namespace(r),
                model.model_hash,
                templates[r].prompt_hash,
                backend,
            )
            for r in ROLES
        }
        self._active = set()
        self._lock = RLock()

    @property
    def model_ref(self):
        return self._model

    @property
    def session_id(self):
        return self._session_id

    @property
    def attempt_id(self):
        return self._attempt_id or self._session_id

    def bind_attempt(self, attempt_id):
        text(attempt_id, "attempt_id")
        with self._lock:
            require(
                self._attempt_id is None or self._attempt_id == attempt_id,
                "Role session cannot mix outer attempts",
                ErrorCode.ARTIFACT_MISMATCH,
            )
            require(
                self._attempt_id is not None
                or not any(h.event_count for h in self._histories.values())
                or attempt_id == self._session_id,
                "Existing role work cannot be relabelled to another attempt",
                ErrorCode.ARTIFACT_MISMATCH,
            )
            self._attempt_id = attempt_id

    @property
    def backend(self):
        return self._backend

    @property
    def scope(self):
        return self._scope

    def bind_scope(self, scope):
        with self._lock:
            self._scope = self._scope.merge(scope)

    @property
    def prompts(self):
        return self._prompts

    @property
    def shared_client(self):
        return self._client

    def set_task_state(self, role, state):
        require(role in ROLES and isinstance(state, dict), "Invalid role task state")
        with self._lock:
            self._task_states[role] = json.loads(canonical_json(state))

    def task_state(self, role):
        require(role in ROLES, "Unknown role")
        return dict(self._task_states[role])

    def namespace(self, role):
        require(role in ROLES, "Unknown role")
        return (
            "roles/"
            + digest(self._session_id)
            + "/"
            + self._model.model_hash
            + "/"
            + role
            + "/"
            + self._prompts[role].prompt_hash
        )

    def history(self, role):
        require(role in ROLES, "Unknown role")
        with self._lock:
            return self._histories[role].events

    def history_context(self, role):
        require(role in ROLES, "Unknown role")
        with self._lock:
            return self._histories[role].context(self._window)

    def _check_ready(self):
        require(
            self._client.model_ref == self._model,
            "Shared client changed model parameters",
            ErrorCode.STALE_CACHE,
        )
        interrupted = [
            e.call_id
            for history in self._histories.values()
            for e in history.pending()
            if e.call_id not in self._active
        ]
        require(
            not interrupted,
            "Unresolved interrupted calls; reconcile explicitly before continuing",
            ErrorCode.ENVIRONMENT_FAILURE,
            call_ids=interrupted,
        )

    def _begin(self, role, operation, payload):
        self._check_ready()
        if self._attempt_id is None:
            self._attempt_id = self._session_id
        history = self._histories[role]
        call_id = "call-" + digest(
            {
                "namespace": history.namespace,
                "sequence": history.event_count,
                "parent": history.root_hash,
                "invocation": uuid.uuid4().hex,
            }
        )
        history.append(call_id, operation, "before", payload)
        self._active.add(call_id)
        return call_id

    def _finish(
        self,
        role,
        call_id,
        operation,
        *,
        result=None,
        error=None,
        usage=None,
        raw_reply=None,
    ):
        try:
            return self._histories[role].append(
                call_id,
                operation,
                "after",
                {
                    "status": "completed" if error is None else "failed",
                    "result": result,
                    "error": error,
                    "usage": (usage or ResourceUsage()).to_dict(),
                    "raw_reply": raw_reply,
                },
            )
        finally:
            self._active.discard(call_id)

    @staticmethod
    def _error(exc):
        return (
            exc.to_dict()
            if isinstance(exc, ContractError)
            else {
                "code": ErrorCode.ENVIRONMENT_FAILURE.value,
                "message": str(exc),
                "details": {"exception": type(exc).__name__},
            }
        )

    def _guided_wire_account(self):
        from .smol_client import SmolSharedRoleClient
        from .context import TokenAccount
        owner = getattr(self._client, "wire_budget_owner", None)
        if owner is None:
            owner = getattr(self._client, "inner", self._client)
        account = getattr(owner, "token_account", None)
        policy = self._context_policy
        if (policy is not None and isinstance(owner, SmolSharedRoleClient)
                and isinstance(account, TokenAccount)
                and account.limit <= policy.limit
                and account.output_reserve >= policy.output_reserve
                and account.margin_tokens >= policy.margin_tokens):
            return account
        return None

    def require_guided_wire_budget(self):
        """Check the actual sender's guard before expensive producer stages."""
        account = self._guided_wire_account()
        if account is None:
            raise ContractError(ErrorCode.INVALID_CONFIG,
                                "Guided role client lacks a compatible per-request TokenAccount")
        return {"accounting": "per_guided_request", "limit": account.limit,
                "output_reserve": account.output_reserve,
                "margin_tokens": account.margin_tokens}

    def generate(self, role, work, *, timeout_seconds=30, validator=None):
        import os
        require(role in ROLES, "Unknown role")
        finite(timeout_seconds, "timeout_seconds", 0)
        require(timeout_seconds > 0, "Timeout must be positive")
        require(type(work) is dict, "Role work must be JSON object")
        from .knowledge_forms import (
            resolve_guided_config_for_work, GUIDED_FORMS_PROTOCOL,
            KNOWLEDGE_FORMS_VERSION,
        )
        form_config = resolve_guided_config_for_work(
            work, explicit_config=self._guided_forms, environ=os.environ)
        if form_config and form_config.get("enabled"):
            existing = work.get("interaction_protocol")
            if existing not in (None, GUIDED_FORMS_PROTOCOL):
                raise ValueError("Guided forms cannot relabel work protocol " + str(existing))
            work = {**work, "interaction_protocol": GUIDED_FORMS_PROTOCOL,
                    "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION}
            if work.get("domain") is None and form_config.get("domain"):
                work["domain"] = form_config["domain"]
            if work.get("guided_policy") is None:
                from .guided_steps import DEFAULT_GUIDED_POLICY
                work["guided_policy"] = dict(DEFAULT_GUIDED_POLICY)
            if form_config.get("policy") is not None:
                from .guided_steps import normalize_guided_policy
                normalized_policy = normalize_guided_policy(work["guided_policy"])
                if normalized_policy != form_config["policy"]:
                    raise ValueError("Role work guided_policy differs from explicit guided forms config")
                work["guided_policy"] = normalized_policy
        elif os.environ.get("SELF_CURATE_GUIDED_STEPS") == "1":
            from .guided_steps import DEFAULT_GUIDED_POLICY, GUIDED_PROTOCOL
            existing = work.get("interaction_protocol")
            if existing not in (None, GUIDED_PROTOCOL):
                raise ValueError("Guided interaction cannot relabel work protocol " + str(existing))
            work = {**work, "interaction_protocol": GUIDED_PROTOCOL}
            work.setdefault("guided_policy", dict(DEFAULT_GUIDED_POLICY))
        elif work.get("interaction_protocol") == "guided-read-decide-v1":
            raise ValueError("Guided work requires SELF_CURATE_GUIDED_STEPS=1")
        with self._lock:
            self._check_ready()
            work = load_json(canonical_json(work))
            # Staged work carries its own structured observations and round memory.
            # Never replay nested raw requests from the audit log.
            history = ([] if work.get("task_card_id") else
                       self._histories[role].context(self._window))
            compact_stage_work(work)
            system = self._prompts[role].render()
            if work.get("task_card_id"):
                from .stage_protocol import system_for
                system = system_for(role)
            # For guided Smol, work is a coordinator envelope. Only the separate
            # READ/DECIDE cards are sent, each checked by fit_messages.
            wire_budget = False
            if (self._context_policy is not None and work.get("task_card_id")
                    and work.get("interaction_protocol") == GUIDED_FORMS_PROTOCOL):
                account = self._guided_wire_account()
                wire_budget = account is not None
            if self._context_policy is None or wire_budget:
                payload = {
                    "schema": "role-work-v1",
                    "role": role,
                    "session_id": self._session_id,
                    "model_ref": self._model.to_dict(),
                    "memory_namespace": self.namespace(role),
                    "prompt_hash": self._prompts[role].prompt_hash,
                    "work": work,
                    "history": history,
                    "task_state": self.task_state(role),
                }
                decision = ({"accounting": "per_guided_request", "limit": account.limit,
                             "output_reserve": account.output_reserve,
                             "margin_tokens": account.margin_tokens}
                            if wire_budget else None)
                history = payload["history"]
            else:
                # Include preflight refusals, which occur before the normal role event.
                def audit_pack(status, details):
                    client = getattr(self._client, "inner", self._client)
                    output = getattr(client, "output", None)
                    if output is not None and work.get("task_card_id"):
                        from self_curate.experiments.ordinary.common import event
                        event(output, "context_pack", role=role, stage=work["task_card_id"],
                              session=self._session_id, status=status, decision=details)

                try:
                    tool_definitions = self._tool_definitions.get(role)
                    if work.get("interaction_protocol") == "guided-read-decide-v1":
                        from .guided_steps import guided_possible_tools
                        allowed_tools = guided_possible_tools(work)
                        tool_definitions = [
                            item for item in (tool_definitions or ())
                            if (item.get("name") if isinstance(item, dict)
                                else getattr(item, "name", None)) in allowed_tools]
                    elif work.get("interaction_protocol") == GUIDED_FORMS_PROTOCOL:
                        from .guided_forms import form_possible_tools
                        allowed_tools = form_possible_tools(
                            work, list((self._tool_names or {}).get(role, ())) + [
                                item.get("name") if isinstance(item, dict)
                                else getattr(item, "name", None)
                                for item in (tool_definitions or ())])
                        tool_definitions = [
                            item for item in (tool_definitions or ())
                            if (item.get("name") if isinstance(item, dict)
                                else getattr(item, "name", None)) in allowed_tools]
                    payload, decision = pack_role_context(
                        role=role,
                        system_prompt=system,
                        work=work,
                        history=history,
                        task_state=self.task_state(role),
                        namespace=self.namespace(role),
                        prompt_hash=self._prompts[role].prompt_hash,
                        model_ref=self._model.to_dict(),
                        session_id=self._session_id,
                        context_policy=self._context_policy,
                        counter=self._token_counter,
                        tool_definitions=tool_definitions,
                    )
                except ContractError as exc:
                    audit_pack("blocked_before_http", exc.details)
                    raise
                audit_pack("packed", decision)
                history = payload["history"]
            call_id = self._begin(
                role,
                "model",
                {
                    "work": work,
                    "system_prompt": system,
                    "history_call_ids": [v["call_id"] for v in history],
                    "history_hash": digest(history),
                    "timeout_seconds": timeout_seconds,
                    "context_budget": decision,
                },
            )
            usage = ResourceUsage()
            raw_reply = None
            started = perf_counter()
            observer = current_observer()
            role_task = str(work.get("task_card_id") or work.get("task")
                            or work.get("kind") or "role_work")
            role_key = (_safe_observe(observer.role_started, role, role_task)
                        if observer is not None else None)
            role_started = perf_counter()
            trace_value = None
            role_status, role_error = "失败", None
            try:
                with role_trace(role, role_task) as trace_value:
                    reply = self._client.generate_json(
                        role=role,
                        system_prompt=system,
                        payload=load_json(canonical_json(payload)),
                        timeout_seconds=timeout_seconds,
                    )
                if type(reply) is dict and "usage" in reply:
                    usage = parse_contract("ResourceUsage", reply["usage"])
                raw_reply = load_json(canonical_json(reply))
                require(
                    self._client.model_ref == self._model,
                    "Shared client changed model during generation",
                    ErrorCode.STALE_CACHE,
                )
                fields(reply, ("content",), ("usage",))
                content = (
                    load_json(reply["content"])
                    if type(reply["content"]) is str
                    else load_json(canonical_json(reply["content"]))
                )
                require(type(content) is dict, "Role response must be a JSON object")
                if (work.get("task_card_id") and set(content) == {"answer"}
                        and isinstance(content["answer"], dict)):
                    content = content["answer"]
                if validator is not None:
                    validator(content)
                if usage.compute.wall_seconds is None:
                    usage = replace(
                        usage,
                        compute=replace(
                            usage.compute,
                            wall_seconds=max(0.0, perf_counter() - started),
                        ),
                    )
                self._finish(
                    role,
                    call_id,
                    "model",
                    result=content,
                    usage=usage,
                    raw_reply=raw_reply,
                )
                role_status = "成功"
                if observer is not None:
                    trace_info = trace_value.snapshot() if trace_value is not None else {}
                    _safe_observe(
                        observer.role_finished,
                        role, role_task, status=role_status,
                        elapsed=perf_counter() - role_started,
                        input_tokens=usage.agent_input_tokens or 0,
                        output_tokens=usage.agent_output_tokens or 0,
                        tools=trace_info.get("tools", ()),
                        tool_calls=trace_info.get("tool_calls", 0),
                        model_calls=trace_info.get("model_calls", 0),
                        key=role_key,
                    )
                return RoleReply(role, call_id, canonical_json(content), usage)
            except BaseException as exc:
                if isinstance(getattr(exc,"usage",None), ResourceUsage):
                    usage=exc.usage
                if usage.compute.wall_seconds is None:
                    usage = replace(
                        usage,
                        compute=replace(
                            usage.compute,
                            wall_seconds=max(0.0, perf_counter() - started),
                        ),
                    )
                error = self._error(exc)
                role_error = str(error)[:300]
                if observer is not None and role_status != "成功":
                    trace_info = trace_value.snapshot() if trace_value is not None else {}
                    _safe_observe(
                        observer.role_finished,
                        role, role_task, status="失败",
                        elapsed=perf_counter() - role_started,
                        input_tokens=usage.agent_input_tokens or 0,
                        output_tokens=usage.agent_output_tokens or 0,
                        tools=trace_info.get("tools", ()),
                        tool_calls=trace_info.get("tool_calls", 0),
                        model_calls=trace_info.get("model_calls", 0),
                        error=role_error, key=role_key,
                    )
                self._finish(
                    role,
                    call_id,
                    "model",
                    error=error,
                    usage=usage,
                    raw_reply=raw_reply,
                )
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, ContractError):
                    raise
                raise ContractError(
                    ErrorCode.ENVIRONMENT_FAILURE,
                    "Role backend call failed",
                    role=role,
                    error=error,
                ) from exc

    def run_tool(self, role, tool, work, function, summarize):
        require(
            role in ROLES and tool in self._tool_names.get(role, ()),
            "Tool is not allowed for this role",
        )
        require(type(work) is dict, "Tool work must be JSON object")
        with self._lock:
            observer = current_observer()
            role_task = "tool:" + str(tool)
            role_key = (_safe_observe(observer.role_started, role, role_task)
                        if observer is not None else None)
            role_started = perf_counter()
            call_id = self._begin(
                role, "tool:" + tool, {"work": load_json(canonical_json(work))}
            )
            started = perf_counter()
            try:
                result = function()
                require(
                    self._client.model_ref == self._model,
                    "Shared client changed model during tool work",
                    ErrorCode.STALE_CACHE,
                )
                summary = load_json(canonical_json(summarize(result)))
                usage = ResourceUsage(
                    ComputeCost(max(0.0, perf_counter() - started), 0, 0),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
                self._finish(role, call_id, "tool:" + tool, result=summary, usage=usage)
                if observer is not None:
                    _safe_observe(
                        observer.role_finished,
                        role, role_task, status="成功",
                        elapsed=perf_counter() - role_started,
                        tools=(tool,), tool_calls=1, model_calls=0, key=role_key,
                    )
                return result
            except BaseException as exc:
                usage = ResourceUsage(
                    ComputeCost(max(0.0, perf_counter() - started), 0, 0),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
                error = self._error(exc)
                self._finish(
                    role, call_id, "tool:" + tool, error=error, usage=usage
                )
                if observer is not None:
                    _safe_observe(
                        observer.role_finished,
                        role, role_task, status="失败",
                        elapsed=perf_counter() - role_started,
                        tools=(tool,), tool_calls=1, model_calls=0,
                        error=str(error)[:300], key=role_key,
                    )
                raise

    def resolve_interrupted(self, role, call_id, *, reason):
        require(role in ROLES, "Unknown role")
        text(reason, "interruption reason")
        with self._lock:
            event = next(
                (e for e in self._histories[role].pending() if e.call_id == call_id),
                None,
            )
            require(
                event is not None and call_id not in self._active,
                "Call is not an unresolved interruption",
            )
            self._finish(
                role,
                call_id,
                event.operation,
                error={
                    "code": ErrorCode.ENVIRONMENT_FAILURE.value,
                    "message": reason,
                    "details": {"interrupted": True},
                },
                usage=ResourceUsage(),
            )

    def ledger(self):
        """Model-call costs only. Tool work keeps its existing P1/business ledger."""
        with self._lock:
            events = []
            for role in ROLES:
                for event in self._histories[role].events:
                    if event.operation == "model" and event.phase == "after":
                        payload = event.payload
                        events.append(
                            CostEvent(
                                event.call_id,
                                self.attempt_id,
                                "role_call",
                                role,
                                self._model.model_hash,
                                payload["status"],
                                parse_contract("ResourceUsage", payload["usage"]),
                                ArtifactRef(
                                    "record://role-history/" + event.record_hash,
                                    event.record_hash,
                                ),
                                self._backend,
                            )
                        )
            return CostLedger(
                "roles-"
                + digest((self._session_id, self._model.model_hash, self.attempt_id)),
                tuple(events),
                self._backend,
            )

    def save(self, output):
        with self._lock:
            output = Path(output).resolve()
            require(
                not output.exists(), "History snapshot exists", ErrorCode.OUTPUT_EXISTS
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            staging = _staging_directory(output)
            meta = {
                "schema_version": "1",
                "session_id": self._session_id,
                "attempt_id": self._attempt_id,
                "scope": self._scope.to_dict(),
                "model_ref": self._model.to_dict(),
                "backend": self._backend,
                "history_window": self._window,
                "prompts": {r: self._prompts[r].to_dict() for r in ROLES},
                "prompt_hashes": {r: self._prompts[r].prompt_hash for r in ROLES},
                "tool_names": {r: list(self._tool_names[r]) for r in ROLES},
                "task_states": {r: self._task_states[r] for r in ROLES},
                "context_token_budget": self._context_token_budget,
                "context_policy": None if self._context_policy is None else self._context_policy.to_dict(),
                "tool_definitions": {r: self._tool_definitions[r] for r in ROLES},
            }
            payloads = {
                "session.json": meta,
                "ledger.json": self.ledger().to_dict(),
                **{r + ".json": self._histories[r].to_dict() for r in ROLES},
            }
            for name, value in payloads.items():
                write_json(staging / name, value)
            write_json(
                staging / "checksums.json",
                {name: file_sha256(staging / name) for name in payloads},
            )
            _publish(staging, output)
            return {
                "session_id": self._session_id,
                "model_hash": self._model.model_hash,
                "roles": list(ROLES),
                "output": str(output),
            }

    @classmethod
    def restore(
        cls,
        path,
        client,
        *,
        expected_model,
        expected_prompts=None,
        expected_session_id=None,
        expected_attempt_id=None,
        expected_backend=None,
        expected_scope=None,
        token_counter=None,
        expected_context_policy=None,
    ):
        try:
            return cls._restore(
                path,
                client,
                expected_model=expected_model,
                expected_prompts=expected_prompts,
                expected_session_id=expected_session_id,
                expected_attempt_id=expected_attempt_id,
                expected_backend=expected_backend,
                expected_scope=expected_scope,
                token_counter=token_counter,
                expected_context_policy=expected_context_policy,
            )
        except ContractError:
            raise
        except (
            FileNotFoundError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            UnicodeError,
        ) as exc:
            raise ContractError(
                ErrorCode.ARTIFACT_MISMATCH,
                "Missing or malformed role history snapshot",
                reason=type(exc).__name__,
            ) from exc

    @classmethod
    def _restore(
        cls,
        path,
        client,
        *,
        expected_model,
        expected_prompts=None,
        expected_session_id=None,
        expected_attempt_id=None,
        expected_backend=None,
        expected_scope=None,
        token_counter=None,
        expected_context_policy=None,
    ):
        require(isinstance(expected_model, ModelRef), "Expected pinned ModelRef")
        root = Path(path)
        checks = load_json((root / "checksums.json").read_text(encoding="utf-8"))
        names = {"session.json", "ledger.json", *(r + ".json" for r in ROLES)}
        require(
            type(checks) is dict
            and set(checks) == names
            and {p.name for p in root.iterdir()} == names | {"checksums.json"},
            "Incomplete/unknown history snapshot files",
            ErrorCode.ARTIFACT_MISMATCH,
        )
        for name, sha in checks.items():
            require(
                file_sha256(root / name) == sha,
                "History file checksum mismatch",
                ErrorCode.ARTIFACT_MISMATCH,
                file=name,
            )
        meta = fields(
            load_json((root / "session.json").read_text(encoding="utf-8")),
            (
                "schema_version",
                "session_id",
                "attempt_id",
                "model_ref",
                "backend",
                "history_window",
                "prompts",
                "prompt_hashes",
            ),
            ("scope", "tool_names", "task_states", "context_token_budget",
             "context_policy", "tool_definitions"),
        )
        for name, expected in (
            ("session_id", expected_session_id),
            ("attempt_id", expected_attempt_id),
            ("backend", expected_backend),
        ):
            if expected is not None:
                require(
                    meta[name] == expected,
                    "History differs from independent session anchor",
                    ErrorCode.ARTIFACT_MISMATCH,
                    field=name,
                )
        require(
            meta["schema_version"] == "1"
            and model_ref(meta["model_ref"]) == expected_model,
            "History belongs to another model",
            ErrorCode.STALE_CACHE,
        )
        require(
            type(meta["prompts"]) is dict
            and set(meta["prompts"]) == set(ROLES)
            and type(meta["prompt_hashes"]) is dict
            and set(meta["prompt_hashes"]) == set(ROLES),
            "Missing role prompt identities",
        )
        prompt_keys = (
            "schema_version",
            "role",
            "template_id",
            "revision",
            "instructions",
            "input_format",
            "tasks_config",
            "task_ids",
            "manual_id",
            "manual_revision",
            "manual_hash",
        )
        prompts = {}
        for r in ROLES:
            raw = fields(
                meta["prompts"][r],
                ("schema_version", "role", "template_id", "revision"),
                tuple(k for k in prompt_keys if k not in ("schema_version", "role", "template_id", "revision")),
            )
            raw["task_ids"] = tuple(raw.get("task_ids") or ())
            raw.setdefault("instructions", "")
            raw.setdefault("input_format", "role-work-v1")
            raw["manual_id"] = raw.get("manual_id") or ""
            raw["manual_revision"] = raw.get("manual_revision") or ""
            raw["manual_hash"] = raw.get("manual_hash") or ""
            prompts[r] = PromptTemplate(**raw)
        require(
            {r: prompts[r].prompt_hash for r in ROLES} == meta["prompt_hashes"],
            "Prompt protocol identity changed",
            ErrorCode.STALE_CACHE,
        )
        if expected_prompts is not None:
            require(
                dict(expected_prompts) == prompts,
                "History prompt configuration changed",
                ErrorCode.STALE_CACHE,
            )
        meta_policy = meta.get("context_policy")
        policy = None if meta_policy is None else ContextPolicy(**dict(meta_policy))
        if policy is not None:
            if token_counter is None:
                raise ContractError(
                    ErrorCode.INVALID_CONFIG,
                    "Restoring a budgeted role session requires the token counter/tokenizer",
                    session_id=meta["session_id"],
                )
            if expected_context_policy is not None:
                expected = (
                    expected_context_policy.to_dict()
                    if isinstance(expected_context_policy, ContextPolicy)
                    else dict(expected_context_policy)
                )
                require(
                    {k: policy.to_dict().get(k) for k in expected} == expected,
                    "History context budget/policy changed",
                    ErrorCode.STALE_CACHE,
                )
        runtime = cls(
            client,
            model=expected_model,
            session_id=meta["session_id"],
            prompts=prompts,
            backend=meta["backend"],
            history_window=meta["history_window"],
            attempt_id=meta["attempt_id"],
            tool_names=meta.get("tool_names"),
            task_states=meta.get("task_states"),
            context_token_budget=meta.get("context_token_budget"),
            token_counter=token_counter,
            context_policy=policy,
            tool_definitions=meta.get("tool_definitions"),
        )
        for role in ROLES:
            history = RoleHistory.from_dict(
                load_json((root / (role + ".json")).read_text(encoding="utf-8"))
            )
            require(
                (
                    history.role,
                    history.namespace,
                    history.model_hash,
                    history.prompt_hash,
                    history.backend,
                )
                == (
                    role,
                    runtime.namespace(role),
                    expected_model.model_hash,
                    prompts[role].prompt_hash,
                    runtime.backend,
                ),
                "History file belongs to another role/session/model",
                ErrorCode.ARTIFACT_MISMATCH,
            )
            runtime._histories[role] = history
            require(
                meta["attempt_id"] is not None or history.event_count == 0,
                "Nonempty role history needs a bound outer attempt",
                ErrorCode.ARTIFACT_MISMATCH,
            )
            require(
                all(
                    e.payload["system_prompt"] == prompts[role].render()
                    for e in history.events
                    if e.operation == "model" and e.phase == "before"
                ),
                "History call used another role prompt",
                ErrorCode.ARTIFACT_MISMATCH,
            )
        ledger = parse_contract(
            "CostLedger", load_json((root / "ledger.json").read_text(encoding="utf-8"))
        )
        require(
            ledger == runtime.ledger(),
            "History model costs differ from events",
            ErrorCode.ARTIFACT_MISMATCH,
        )
        observed = infer_scope(runtime._histories.values())
        if "scope" in meta:
            declared = parse_role_scope(meta["scope"])
            require(
                declared.merge(observed) == declared,
                "Saved session scope omits observed conditions",
                ErrorCode.ARTIFACT_MISMATCH,
            )
            runtime._scope = declared
        else:
            runtime._scope = observed
        if expected_scope is not None:
            require(
                runtime.scope.merge(expected_scope) == runtime.scope,
                "History lacks required session scope anchors",
                ErrorCode.ARTIFACT_MISMATCH,
            )
        return runtime


def compact_stage_work(work):
    """Project the JSON copy sent to a role. Keep original evidence and call IDs."""
    stage = work.get("task_card_id")
    card = work.get("task_card")
    if isinstance(card, dict):
        if work.get("trace_enabled") is False:
            from self_curate.analysis.evidence import EvidenceToolbox
            denied = EvidenceToolbox.NO_TRACE_TOOLS
            for container, key in ((card, "tools"), (work, "tools"), (work, "available_tools")):
                if key in container:
                    container[key] = [t for t in container[key] if t not in denied]
            if stage == "leval_distribution":
                card["next"] = ["leval_evidence"]
            from .stage_protocol import NO_TRACE_ADDITIONS
            if NO_TRACE_ADDITIONS not in card["body"]:
                card["body"] += " " + NO_TRACE_ADDITIONS
            if stage.startswith("lexec_") and "aggregate counts only" not in card["body"].lower():
                card["body"] += " Only aggregate counts are available in this variant."
        hash_fields = ["stage", "title", "body", "tools", "output_schema"]
        if card.get("prompt_protocol"):
            hash_fields.append("prompt_protocol")
        card["card_hash"] = digest({k: card.get(k) for k in hash_fields})
        work["task_card_hash"] = card["card_hash"]
    if stage == "inner_revision":
        for event in work.get("history", []):
            if isinstance(event, dict):
                for key in ("event_hash", "model", "batch", "evidence_refs"):
                    event.pop(key, None)
    if stage not in {"inner_revision", "lexec_node_review", "leval_nice_validity",
                     "leval_distribution", "leval_trace", "leval_evidence"}:
        return
    seen = {}
    for item in work.get("observations", []):
        if not isinstance(item, dict):
            continue
        for field in ("params", "request"):
            for key, value in (item.get(field) or {}).items():
                if key.endswith("_ref") and isinstance(value, dict) and value.get("artifact_id"):
                    item[field][key] = value["artifact_id"]
        if stage == "inner_revision":
            continue
        if "call" not in item or "observation" not in item:
            continue
        key = digest([item.get("tool"), item["observation"]])
        if key in seen:
            item["observation"] = {"same_result_as_call": seen[key]}
        else:
            seen[key] = item["call"]
