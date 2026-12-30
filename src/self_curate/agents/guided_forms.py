"""Recoverable multi-substep knowledge/form session (knowledge_forms_v1).

The session is a subclass of the existing bounded READ plumbing but owns a
new protocol identity, state schema, strict substep event chain, dynamic
English cards from the bundled resource and deterministic parent compilation.
Legacy ``guided-step-v3`` checkpoints are never read, migrated or reused.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from self_curate.contracts import digest
from .guided_steps import (
    GuidedSteps, GUIDED_MAX_REJECTIONS, GUIDED_STEP_SCHEMA, GUIDED_PROTOCOL,
    GUIDED_CORRECTION_SCHEMA, NEED_READ, READY_TO_DECIDE, BLOCKED, COMMITTED,
    _step_identity, _step_identity as _base_step_identity, _resolve_work_observations,
    _receipt_entries, _same_request, _validate_scope_mapping,
    _nonneg_int, _finite_number,
)
from .knowledge_forms import (
    GUIDED_FORMS_PROTOCOL, GUIDED_FORMS_STEP_SCHEMA, GUIDED_FORMS_STATE_SCHEMA,
    GUIDED_FORMS_ACCEPTANCE_SCHEMA, GUIDED_FORMS_CORRECTION_SCHEMA,
    KNOWLEDGE_FORMS_VERSION, FORM_STAGES, LEVAL_STAGES,
    TOOL_CONTRACT_VERSION, PROMPT_CONTRACT_VERSION,
    prompt_contract_metadata,
    KnowledgeFormCompiler, KnowledgeFormsError, FormValidationError,
    load_knowledge_forms, stage_substeps, form_read_steps, compile_initial_program,
    active_skills_for, summarize_preview, _summary_rows_from, render_prompt,
)
from .response_validation import (
    PROVIDER_RESPONSE_VALIDATION_CONTRACT,
    validate_provider_validation_receipt,
)
from .skill_distribution import validate_skill_distribution_result


def _wire_sanitize(value, host_tokens=()):
    """Replace host paths in model-visible payloads with logical names.

    Full identities remain in program-side state, events and guided_wire files.
    """
    if isinstance(value, str):
        cleaned = value
        for token, label in host_tokens:
            if token and token in cleaned:
                cleaned = cleaned.replace(token, label)
        return cleaned
    if isinstance(value, list):
        return [_wire_sanitize(item, host_tokens) for item in value]
    if isinstance(value, dict):
        return {str(k): _wire_sanitize(v, host_tokens) for k, v in value.items()}
    return value


class GuidedFormRequirementError(ValueError):
    def __init__(self, stage, message, *, missing=(), invalid=()):
        self.stage = stage
        self.missing = list(missing)
        self.invalid = list(invalid)
        super().__init__(f"Guided form {stage} input requirement failed: {message}")


class KnowledgeFormSteps(GuidedSteps):
    protocol = GUIDED_FORMS_PROTOCOL
    step_schema = GUIDED_FORMS_STEP_SCHEMA

    def __init__(self, work, tools, *, role=None, model_ref=None, prompt_hash=None,
                 policy=None, audit=None, state_path=None, preview_service=None):
        self.preview_service = preview_service
        super().__init__(work, tools, role=role, model_ref=model_ref,
                         prompt_hash=prompt_hash, policy=policy, audit=audit,
                         state_path=state_path)

    # -- identity / init hooks -------------------------------------------
    def execute(self, name, request):
        if name == "operator_catalog":
            if (self._current_substep() or {}).get("kind") == "allocation":
                self.blocked = "Allocation permits final_answer only; operator definitions are already supplied"
                raise ValueError(self.blocked)
            attempted = getattr(self, "_catalog_attempts", 0)
            limit = int(self.policy["operator_read_rounds"])
            if attempted >= limit:
                raise ValueError("Operator catalog attempt budget exhausted; submit the current validated form")
            self._catalog_attempts = attempted + 1
        try:
            return super().execute(name, request)
        finally:
            if name == "operator_catalog" and not self._restoring:
                self._save()

    def _prompt_contract_fields(self):
        resource = load_knowledge_forms()
        contract = prompt_contract_metadata(resource["document"])
        return {
            "schema": self.step_schema,
            "base_prompt_hash": self.prompt_hash,
            "stage_responsibility": _stage_responsibility(self.stage),
            "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
            "resource_content_sha256": resource["content_sha256"],
            "resource_file_sha256": resource["file_sha256"],
            **contract,
            "tool_contract_sha256": digest({
                "contract": TOOL_CONTRACT_VERSION,
                "read_arguments": "coordinator-bound-empty-v1",
                "strategy_projection": "schema-only-skill-availability-v1",
                "allocation_tools": "final-answer-only-v1",
                **({"catalog_arguments": "native-operator-names-fixed-seed-echo-v2"}
                   if self.stage in ("initial_program", "inner_revision") else {}),
                "allocation_input": "relative-integer-weights-v1",
                "policy_steps": "selection-then-single-intents-v1",
                **({"revision_steps": "action-choice-then-bound-parameters-v1"}
                   if self.stage == "inner_revision" else {}),
                "leval_intermediate": "compact-v1" if self.work.get("coordinator_reads_only") else "standard",
                **({"observation_scope": "leval-finding-bound-v2"} if self.stage in LEVAL_STAGES else {}),
                "stage": self.stage,
                "role": self.role,
                "tools": {name: getattr(tool, "description", "")
                          for name, tool in sorted(self.tools.items())},
            }),
        }

    def _before_refresh(self):
        self.substeps = stage_substeps(self.work, self.stage)
        self.substep_results = {}
        self.compiled_stage = None
        self.compiled_hash = None
        self.compiled_program = None
        self.acceptance_receipt = None
        self.form_meta = {}
        self._restore_form_state = None
        self._last_form_schema_hash = None
        self._last_substep = None
        self._last_allowed = None

    def _refresh_plan(self):
        observations = self._verified_observations()
        plan = form_read_steps(self.work, self.stage, observations, self.tools)
        if len(plan) > self.policy["max_stage_reads"]:
            raise ValueError("Guided stage requires more READ steps than its configured bound")
        identities = set()
        scope = self.work.get("scope")
        for step in plan:
            if step["tool"] not in self.tools:
                raise ValueError("Guided prerequisite tool missing: " + str(step["tool"]))
            if step["tool"] == "skill_distribution_summary":
                import math as _math
                requested = step["request"].get("skill_ids") or []
                limit = int(step["request"].get("limit") or 4)
                pages = _math.ceil((len(requested) * 4) / max(1, limit))
                if pages > self.policy["max_pagination_pages"]:
                    raise ValueError(
                        "skill_distribution_summary would need " + str(pages)
                        + " pages, exceeding max_pagination_pages="
                        + str(self.policy["max_pagination_pages"])
                        + "; refusing before any model dispatch")
            step["identity"] = _step_identity(scope, step, self.step_schema)
            if step["identity"] in identities:
                raise ValueError("Guided plan contains duplicate pending step identities")
            identities.add(step["identity"])
        self.plan = plan

    # -- read validation (new summary binding) ---------------------------
    def _validate_result(self, name, request, result, step):
        merged, pages = super()._validate_result(name, request, result, step)
        if name == "skill_distribution_summary":
            try:
                validate_skill_distribution_result(merged)
            except ValueError as exc:
                raise ValueError("skill_distribution_summary invalid: " + str(exc)) from exc
            requested_skills = request.get("skill_ids")
            if isinstance(requested_skills, list):
                if any(row.get("skill") not in requested_skills for row in merged["rows"]):
                    raise ValueError("skill_distribution_summary returned an unrequested skill row")
            if request.get("metric") is not None and any(
                    row.get("metric") != request["metric"] for row in merged["rows"]):
                raise ValueError("skill_distribution_summary returned an unrequested metric")
            if request.get("scope") is not None and any(
                    row.get("scope") != request["scope"] for row in merged["rows"]):
                raise ValueError("skill_distribution_summary returned an unrequested scope")
            supplied = request.get("snapshot_ref")
            actual = merged.get("snapshot_ref")
            if supplied is not None and supplied != actual:
                raise ValueError("skill_distribution_summary snapshot_ref binding differs from request")
            expected_model = (self.work.get("scope") or {}).get("model_hash")
            if expected_model and merged.get("current_model_hash") != expected_model:
                raise ValueError("skill_distribution_summary model hash differs from current scope")
            if merged.get("round") != ((self.work.get("scope") or {}).get("round")
                                       or self.work.get("outer_round") or merged.get("round")):
                raise ValueError("skill_distribution_summary round differs from current scope")
        return merged, pages

    # -- system prompt and compact cards ---------------------------------
    def system_prompt(self, base_system=None):
        resource = load_knowledge_forms()
        doc = resource["document"]
        # One selected system paragraph only; no duplicated coordinator rules.
        return doc["system"]

    def _host_tokens(self):
        tokens = []
        scope = self.work.get("scope") or {}
        run = scope.get("run") if isinstance(scope, dict) else None
        if isinstance(run, str) and run and run not in ("logical_run", "run://main"):
            tokens.append((run, "logical_run"))
        return tokens

    def _ordered_payload(self, *, mode, state, substep, form_id, form_hash,
                         role_and_decision, domain_and_skill, verified_facts,
                         guidance, allowed_choices, answer_shape, tool_call,
                         allowed_actions, extra=None):
        # Display order: CURRENT STEP, VERIFIED FACTS, TEACHING NOTE, LEGAL
        # CHOICES, ANSWER SHAPE, ONE CALL. Audit hashes/paths stay in events
        # and the separate guided_wire file, never in the user payload.
        scope = self.work.get("scope") or {}
        current_step = {
            "role": self.role,
            "stage": self.stage,
            "round": scope.get("round") if isinstance(scope, dict) else None,
            "attempt": scope.get("attempt") if isinstance(scope, dict) else None,
            "skill": ((substep.get("skill") if isinstance(substep, dict) else None)
                      or domain_and_skill.get("current_skill")),
            "mode": mode,
            "state": state,
            "step": (extra or {}).get("step", 0),
        }
        guidance = [str(item) for item in dict.fromkeys(
            str(item) for item in guidance if item)]
        payload = {
            "current_step": current_step,
            "role_and_decision": role_and_decision,
            "domain_and_skill": domain_and_skill,
            "verified_facts": verified_facts,
            "guidance_and_limits": guidance,
            "allowed_choices": allowed_choices,
            "answer_shape": answer_shape,
        }
        if extra:
            payload.update(extra)
        payload["form_id"] = form_id
        payload = _wire_sanitize(payload, self._host_tokens())
        card_hash_body = {k: payload[k] for k in (
            "current_step", "verified_facts", "guidance_and_limits",
            "allowed_choices", "answer_shape", "form_id") if k in payload}
        card_hash_body["tool_call"] = _wire_sanitize(tool_call, self._host_tokens())
        payload["card_hash"] = digest(card_hash_body)
        # ONE CALL is the final displayed block; coordinator bookkeeping stays
        # before it in the payload object.
        payload["tool_call"] = _wire_sanitize(tool_call, self._host_tokens())
        return payload

    def _current_substep(self):
        if self.stage == "round_policy":
            self.substeps = stage_substeps(self.work, self.stage, self.substep_results)
        for substep in self.substeps:
            if substep["step_id"] not in self.substep_results:
                return substep
        return None

    def current_form_schema(self):
        """Return the active visible answer schema, or None for READ steps."""
        try:
            substep = self._current_substep()
            if substep is None or self.current is not None:
                return None
            return copy.deepcopy(self._compiler().build_form(substep).get("schema"))
        except Exception:
            return None

    def _compiler(self):
        return KnowledgeFormCompiler(
            self.work, self.stage, tools=self.tools,
            receipts=self._verified_observations(),
            substeps_done=self.substep_results,
            preview_service=self.preview_service,
            remaining_operator_lookups=(
                max(0, self.policy["operator_read_rounds"] - max(len(self.extra_reads), getattr(self, "_catalog_attempts", 0)))
                if self.stage in ("initial_program", "inner_revision") else 0),
        )

    def _domain_block(self, compiler, skill=None):
        info = compiler.domain_info
        row = {
            "domain": info["domain"],
            "domain_card": info["domain_card"],
        }
        if skill is not None:
            row["current_skill"] = skill
            row["skill_semantics"] = copy.deepcopy(info["skills"][skill])
        else:
            row["current_skill"] = None
        return row

    def _read_payload(self, step):
        resource = load_knowledge_forms()
        doc = resource["document"]
        substep = self._current_substep() or {"step_id": self.stage, "form_id": self.stage, "kind": "stage"}
        try:
            compiler = self._compiler()
            domain_block = self._domain_block(compiler, substep.get("skill"))
            form_hash = digest({"stage": self.stage, "substep": substep["step_id"],
                                "read_tool": step["tool"], "request": step["request"],
                                "domain": compiler.domain_info["domain"],
                                "prompt_contract": doc["prompt_contract"],
                                "resource_content_sha256": resource["content_sha256"]})
        except Exception as exc:
            raise GuidedFormRequirementError(
                self.stage, "domain/skill knowledge binding failed: " + str(exc),
                invalid=["domain_or_skill"]) from exc
        refs = {k: v for k, v in step["request"].items()
                if k.endswith("_ref") and isinstance(v, str)}
        purpose = step.get("meaning") or step["tool"]
        read_instruction = (
            f"Read resource:{step['tool']} for {purpose}. The coordinator has bound "
            "the query shown in bound_query. Call the required tool once with {}. "
            "Do not copy the query into arguments. Wait for checked evidence.")
        role_and_decision = (
            f"Current decision: READ required evidence for stage {self.stage}, "
            f"role {self.role}, substep {substep['step_id']}.")
        guidance = []
        if self.work.get("trace_enabled") is False:
            from .stage_protocol import NO_TRACE_ADDITIONS
            guidance.append(NO_TRACE_ADDITIONS.replace("finding IDs", "finding aliases"))
        allowed_choices = {
            "tool": step["tool"],
            "arguments": {},
            "authorized_refs": refs,
            "bound_query": copy.deepcopy(step["request"]),
            "read_fields": "verified, scope-bound fields returned by this tool",
        }
        tool_call = {
            "allowed_calls": [step["tool"]],
            "required_call": {"tool": step["tool"], "arguments": {}},
            "rule": read_instruction,
        }
        self._last_form_schema_hash = form_hash
        self._last_substep = copy.deepcopy(substep)
        self._last_form_id = "read"
        self._last_allowed = [step["tool"]]
        payload = self._ordered_payload(
            mode="READ", state=NEED_READ, substep=substep, form_id="read",
            form_hash=form_hash,
            role_and_decision=role_and_decision,
            domain_and_skill=domain_block,
            verified_facts=[],
            guidance=guidance,
            allowed_choices=allowed_choices,
            answer_shape={"required": None, "note": "No answer is submitted on a READ turn."},
            tool_call=tool_call,
            allowed_actions={step["tool"]},
            extra={"step": len(self.completed), "tool": step["tool"],
                   "arguments": {},
                   "meaning": purpose,
                   "step_identity": step["identity"]},
        )
        return payload

    def _validate_form_example(self, form):
        from .response_validation import validate_arguments_schema_details
        schema = form.get("schema")
        example = form.get("example")
        details = validate_arguments_schema_details(example, schema, "answer")
        if details:
            raise GuidedFormRequirementError(
                self.stage,
                "form example violates its own answer schema: " + str(details),
                invalid=["example_schema"])
        if example is not None:
            text = json.dumps(example, ensure_ascii=False)
            if "evi-" in text and not (form.get("ref_aliases") or {}):
                raise GuidedFormRequirementError(
                    self.stage,
                    "form example exposes a long evidence hash without an alias table",
                    invalid=["alias_table"])
            if "<JSON object" in text or "<one fact" in text:
                raise GuidedFormRequirementError(
                    self.stage, "form example contains a placeholder", invalid=["example_placeholder"])
        return True

    def _decide_payload(self):
        resource = load_knowledge_forms()
        doc = resource["document"]
        substep = self._current_substep()
        if substep is None:
            if self._committed and isinstance(self.compiled_stage, dict):
                substep = {"step_id": "committed", "form_id": self.stage, "kind": "stage", "index": len(self.substeps)}
            else:
                raise KnowledgeFormsError("All substeps are accepted but the parent stage is not compiled/committed")
        compiler = self._compiler()
        try:
            form = compiler.build_form(substep)
        except KnowledgeFormsError as exc:
            raise GuidedFormRequirementError(
                self.stage, str(exc), invalid=["domain_or_skill_or_facts"]) from exc
        self._validate_form_example(form)
        try:
            if substep.get("kind") != "policy_selection":
                compiler.compile_answer(substep, copy.deepcopy(form.get("example")))
        except FormValidationError as exc:
            raise GuidedFormRequirementError(
                self.stage,
                "form example does not compile under the current compiler: " + str(exc),
                invalid=["example_compile"]) from exc
        allowed = {"final_answer"}
        remaining = 0
        if (self.stage in ("initial_program", "inner_revision")
                and substep.get("kind") != "allocation"
                and substep.get("kind") != "revision_parameters"
                and "operator_catalog" in self.tools
                and max(0, self.policy["operator_read_rounds"] - max(len(self.extra_reads), getattr(self, "_catalog_attempts", 0))) > 0):
            allowed.add("operator_catalog")
            remaining = max(0, self.policy["operator_read_rounds"] - max(len(self.extra_reads), getattr(self, "_catalog_attempts", 0)))
        facts = copy.deepcopy(form.get("verified_facts") or [])
        if form.get("unavailable"):
            facts.append({"kind": "unavailable", "ref": None,
                          **copy.deepcopy(form["unavailable"])})
        guidance = []
        if self.work.get("trace_enabled") is False:
            from .stage_protocol import NO_TRACE_ADDITIONS
            guidance.append(NO_TRACE_ADDITIONS.replace("finding IDs", "finding aliases"))
        if isinstance(self.work.get("work_notes"), str) and self.work["work_notes"].strip():
            guidance.append(self.work["work_notes"])
        guidance.extend(copy.deepcopy(form.get("guidance_and_limits") or []))
        if getattr(self, "_catalog_attempts", 0) > len(self.extra_reads):
            guidance.append(
                "An optional catalog lookup failed. Its result is not accepted evidence. "
                "Use the complete allowed operator definitions on this card. "
                "When no lookup remains, submit final_answer only.")
        if self.stage in ("initial_program", "inner_revision"):
            guidance.append(
                "Operator catalog examples describe executable operators. The current form "
                "schema is the authority for model output. Never invent seed or copy node IDs, "
                "program_id, parent_id, recipe hashes or wiring into steps. "
                "The coordinator inserts fixed execution fields. Omit seed or echo only its exact fixed schema value.")
        try:
            if "operator_catalog" in allowed:
                decision_rule = render_prompt(doc, "decide_lookup", remaining=remaining)
            else:
                decision_rule = doc["decide_fixed"]
        except KnowledgeFormsError as exc:
            raise GuidedFormRequirementError(
                self.stage, str(exc), missing=["prompt_template_value"]) from exc
        role_text = doc["roles"].get(self.role or "lopt", doc["roles"]["lopt"])
        scope = self.work.get("scope") or {}
        role_and_decision = (
            f"You are {self.role}. {role_text} Current decision: stage {self.stage}, "
            f"form {form['form_id']}, substep {substep['step_id']} "
            f"(index {int(substep.get('index', 0)) + 1} of {len(self.substeps)}), "
            f"round {scope.get('round') if isinstance(scope, dict) else None}, "
            f"attempt {scope.get('attempt') if isinstance(scope, dict) else None}. "
            "Decide only this single work target; the coordinator compiles the parent stage after all required substeps.")
        if form.get("skill"):
            role_and_decision += f" Current skill: {form['skill']}."
        domain_block = self._domain_block(compiler, form.get("skill"))
        if self.stage == "round_policy":
            domain_block["skill_semantics_note"] = (
                "Round policy selects from the eligible skill catalog; per-skill semantics are "
                "represented by the explicit registry IDs and counts in allowed_choices.")
        allowed_choices = copy.deepcopy(form.get("allowed_choices") or {})
        allowed_choices["form_id"] = form["form_id"]
        allowed_choices["ref_aliases"] = copy.deepcopy(form.get("ref_aliases") or {})
        if self.stage == "round_policy":
            allowed_choices["domain_skill_semantics"] = {
                skill: {k: info.get(k) for k in ("label", "focus", "common_confusion",
                                                 "risk")}
                for skill, info in compiler.domain_info["skills"].items()
            }
        answer_shape = {
            "schema": copy.deepcopy(form["schema"]),
            "example": copy.deepcopy(form.get("example")),
            "example_validated_against_schema": True,
            "example_is_illustrative_not_observation": True,
            "wrapper": "final_answer.answer must be a JSON object matching this schema; no string-wrapped JSON.",
            "extra_fields": "rejected",
            "numbers": "finite JSON numbers; booleans are never numbers",
        }
        if "operator_catalog" in allowed:
            tool_call = {
                "allowed_calls": sorted(allowed),
                "rule": decision_rule,
                "lookup_contract": {
                    "tool": "operator_catalog",
                    "argument_name": "operator_names",
                    "arguments_are_one_json_object_with_key": "operator_names",
                    "max_names": int(self.policy["operators_per_read"]),
                    "when": "only if a needed operator option is unclear; wait for updated card",
                    "lookups_left": remaining,
                },
                "final_answer_contract": {
                    "tool": "final_answer",
                    "answer": "JSON object matching answer_shape.schema",
                    "additional_properties": False,
                },
            }
        else:
            tool_call = {
                "allowed_calls": ["final_answer"],
                "required_tool": "final_answer",
                "rule": decision_rule,
                "answer": "JSON object matching answer_shape.schema",
            }
        # Display the outer function arguments, not just the inner form. A
        # bare action/report object is not a valid final_answer invocation.
        if self.stage in {"round_policy", "initial_program", "inner_revision"}:
            # Keep the compiler witness private. It must never choose the model's strategy.
            for key in ("example", "example_validated_against_schema",
                        "example_is_illustrative_not_observation"):
                answer_shape.pop(key, None)
            tool_call["argument_structure"] = {
                "only_key": "answer", "value_type": "object",
                "required_fields_inside_answer": list(form["schema"].get("required", []))}
        else:
            tool_call["final_answer_arguments_example"] = {"answer": copy.deepcopy(answer_shape["example"])}
        tool_call["wrapper_rule"] = (
            "The only top-level key for final_answer is answer. Put every form field "
            "inside that object. Do not output the inner form by itself.")
        if self.work.get("acceptance_operator_lookup") and "operator_catalog" in allowed:
            if not self.extra_reads:
                guidance.append("This test requires one operator lookup before the first decision.")
                tool_call["rule"] = (
                    'For this acceptance test, first call operator_catalog once with '
                    'arguments {"operator_names":["SampleSelect"]}. '
                    'Wait for the checked definition before submitting final_answer.')
            else:
                tool_call["rule"] = "The lookup is complete. Submit final_answer now."
        extra = {
            "step": len(self.completed),
            "meaning": f"DECIDE {form['form_id']} for substep {substep['step_id']}",
            "success_condition": "the form answer validates against this schema and all parent/stage constraints in the current scope",
            "failure_action": "the coordinator returns the exact field path/expected/actual; correct only the allowed fields within remaining correction budget",
        }
        payload = self._ordered_payload(
            mode="DECIDE", state=READY_TO_DECIDE, substep=substep,
            form_id=form["form_id"], form_hash=form["form_schema_hash"],
            role_and_decision=role_and_decision,
            domain_and_skill=domain_block,
            verified_facts=facts,
            guidance=guidance,
            allowed_choices=allowed_choices,
            answer_shape=answer_shape,
            tool_call=tool_call,
            allowed_actions=allowed,
            extra=extra,
        )
        self._last_form_schema_hash = form["form_schema_hash"]
        self._last_substep = copy.deepcopy(substep)
        self._last_form_id = form["form_id"]
        self._last_allowed = sorted(allowed)
        return payload, form

    def request(self, original_payload, tool_schemas):
        if self.blocked:
            raise ValueError(self.blocked)
        if self._committed:
            raise ValueError("Guided form stage already committed")
        if self.current is not None:
            payload = self._read_payload(self.current)
            allowed = {self.current["tool"]}
            form = None
        else:
            payload, form = self._decide_payload()
            allowed = set(self._last_allowed or ["final_answer"])
        schemas = []
        for schema in tool_schemas:
            name = (schema.get("function") or {}).get("name")
            if name not in allowed:
                continue
            item = copy.deepcopy(schema)
            if self.current is not None:
                # Pin only coordinator READs. Optional lookups remain model choices.
                item["function"]["description"] = "Read the coordinator-bound query. Call with {} only."
                item["function"]["parameters"] = {
                    "type": "object", "additionalProperties": False, "properties": {},
                }
            elif name == "operator_catalog":
                from self_curate.contracts.program import OPERATOR_NAMES
                item["function"]["description"] = "Read definitions. Pass operator_names directly as an array."
                item["function"]["parameters"] = {
                    "type": "object", "required": ["operator_names"], "additionalProperties": False,
                    "properties": {"operator_names": {
                        "type": "array", "minItems": 1,
                        "maxItems": int(self.policy["operators_per_read"]), "uniqueItems": True,
                        "items": {"type": "string", "enum": sorted(OPERATOR_NAMES)}}}}
            if name == "final_answer":
                if form is None:
                    # READ turn never exposes final_answer
                    continue
                item["function"]["description"] = (
                    "Submit the current form as a JSON object in answer. No prose answer.")
                item["function"]["parameters"] = {
                    "type": "object", "required": ["answer"],
                    "additionalProperties": False,
                    "properties": {"answer": copy.deepcopy(form["schema"])},
                }
            schemas.append(item)
        if not schemas:
            raise ValueError("Guided form wire tool schema is missing")
        tool_names = sorted((s.get("function") or {}).get("name") for s in schemas)
        if tool_names != sorted(allowed):
            raise ValueError("Guided form wire tool list differs from allowed calls")
        if any((payload.get("tool_call") or {}).get("allowed_calls") != tool_names
               for _ in (0,)):
            raise ValueError("Guided form payload allowed calls differ from wire tools")
        if form is not None:
            from .response_validation import validate_arguments_schema_details
            final_schema = next((s.get("function", {}).get("parameters") for s in schemas
                                 if (s.get("function") or {}).get("name") == "final_answer"), None)
            details = validate_arguments_schema_details(
                {"answer": copy.deepcopy(form.get("example"))}, final_schema, "arguments")
            if details:
                raise GuidedFormRequirementError(
                    self.stage,
                    "form example violates actual final_answer tool schema: " + str(details),
                    invalid=["example_tool_schema"])
        step_view = payload.get("current_step") or {}
        self.audit(kind="guided_request", mode=step_view.get("mode"),
                   step=step_view.get("step", 0),
                   state=step_view.get("state"),
                   allowed=sorted(allowed), policy=copy.deepcopy(self.policy),
                   payload_hash=digest(payload), identity=self.identity,
                   substep=copy.deepcopy(self._last_substep),
                   form_schema_hash=self._last_form_schema_hash,
                   card_hash=payload.get("card_hash"))
        return payload, schemas

    # -- acceptance and persistence --------------------------------------
    def _substep_identity(self, substep, form, *, visible_hash):
        previous = [self.substep_results[s["step_id"]]["subdecision_hash"]
                    for s in self.substeps if s["step_id"] in self.substep_results]
        skill = form.get("skill") if form else substep.get("skill")
        parent = self.work.get("parent_program") or {}
        snapshot = ((self.work.get("scope") or {}).get("snapshot_hash")
                    or self.work.get("snapshot_hash"))
        return digest({
            "schema": self.step_schema,
            "protocol": self.protocol,
            "identity": self.identity,
            "stage": self.stage,
            "role": self.role,
            "substep": substep["step_id"],
            "form_id": form.get("form_id") if form else "read",
            "form_schema_hash": form.get("form_schema_hash") if form else None,
            "skill": skill,
            "parent_program_id": parent.get("program_id") if isinstance(parent, dict) else None,
            "parent_recipe_hash": self.work.get("parent_recipe_hash"),
            "decision_version": self.work.get("decision_version", "1"),
            "snapshot_hash": snapshot,
            "visible_evidence_hash": visible_hash,
            "previous_substep_hashes": previous,
        })

    def _visible_evidence_hash(self):
        observations = self._verified_observations()
        return digest({
            "visible_evidence_ids": sorted(str(v) for v in (self.work.get("visible_evidence_ids") or ())),
            "completed": [(r.get("tool"), r.get("step_identity"), r.get("observation_hash"))
                          for r in self.completed],
            "extra": [(r.get("tool"), r.get("step_identity"), r.get("observation_hash"))
                      for r in self.extra_reads],
            "work_observations": digest(observations),
        })

    def _state_body(self):
        body = {
            "schema": GUIDED_FORMS_STATE_SCHEMA,
            "protocol": self.protocol,
            "step_schema": self.step_schema,
            "identity": self.identity,
            "identity_fields": copy.deepcopy(self.identity_fields),
            "state": self.state,
            "completed": copy.deepcopy(self.completed),
            "extra_reads": copy.deepcopy(self.extra_reads),
            "catalog_attempts": getattr(self, "_catalog_attempts", len(self.extra_reads)),
            "substeps": copy.deepcopy(self.substeps),
            "substep_results": copy.deepcopy(self.substep_results),
            "form_meta": copy.deepcopy(self.form_meta),
        }
        if self.blocked:
            body["blocked_reason"] = self.blocked
        if self._committed:
            body["compiled_stage"] = copy.deepcopy(self.compiled_stage)
            body["compiled_hash"] = self.compiled_hash
            body["acceptance_receipt"] = copy.deepcopy(self.acceptance_receipt)
        return body

    def _save(self):
        if self.state_path is None or self._restoring:
            return
        from self_curate.training.recovery import atomic_json
        body = self._state_body()
        atomic_json(self.state_path, {**body, "hash": digest(body)})

    def _restore_prior_file(self, prior):
        if self.state_path is None:
            return
        try:
            if prior is None:
                if self.state_path.is_file():
                    self.state_path.unlink()
            else:
                self.state_path.write_bytes(prior)
        except OSError:
            pass

    def _acceptance_event_root(self):
        if self.state_path is None or not self.role:
            return None
        parent = self.state_path.parent
        if parent.name != self.role or parent.parent.name != "form-state":
            return None
        return parent.parent.parent

    def correction_state_path(self):
        if self.state_path is None:
            return None
        return self.state_path.with_name(self.state_path.stem + ".correction.json")

    def load_correction_state(self):
        path = self.correction_state_path()
        if path is None or not path.is_file():
            return None
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError("Guided correction checkpoint is unreadable; refusing silent reset",
                             str(exc)) from exc
        if not isinstance(saved, dict):
            raise ValueError("Guided correction checkpoint is not an object")
        body = {k: v for k, v in saved.items() if k != "hash"}
        if saved.get("hash") != digest(body):
            raise ValueError("Guided correction checkpoint content changed")
        if body.get("schema") != GUIDED_FORMS_CORRECTION_SCHEMA:
            raise ValueError("Unsupported guided correction checkpoint schema")
        if body.get("identity") != self.identity:
            raise ValueError("Guided correction checkpoint belongs to another task identity")
        rejected = body.get("rejected_policy")
        if (not isinstance(rejected, list)
                or not all(isinstance(item, str) for item in rejected)
                or len(rejected) > GUIDED_MAX_REJECTIONS):
            raise ValueError("Guided correction checkpoint has an invalid rejected_policy")
        pending = body.get("pending_correction")
        if pending is not None and not isinstance(pending, dict):
            raise ValueError("Guided correction checkpoint has an invalid pending_correction")
        saved_substep = body.get("substep")
        current_substep = (self._current_substep() or {}).get("step_id")
        if saved_substep != current_substep:
            if saved_substep in self.substep_results:
                # Commit of a subdecision may precede correction-file cleanup.
                # Its validated state supersedes only that substep's failures.
                return None
            raise ValueError("Guided correction checkpoint belongs to another substep")
        return {
            "identity": self.identity,
            "rejected_policy": list(rejected),
            "pending_correction": copy.deepcopy(pending),
            "rejected_count": len(rejected),
            "max_rejections": GUIDED_MAX_REJECTIONS,
            "remaining_budget": max(0, GUIDED_MAX_REJECTIONS - len(rejected)),
            "status": "exhausted" if len(rejected) >= GUIDED_MAX_REJECTIONS else "active",
            "path": str(path),
        }

    def save_correction_state(self, rejected_policy, pending_correction,
                              *, max_rejections=GUIDED_MAX_REJECTIONS):
        path = self.correction_state_path()
        rejected = [str(item) for item in (rejected_policy or ())]
        body = {
            "schema": GUIDED_FORMS_CORRECTION_SCHEMA,
            "identity": self.identity,
            "role": self.role,
            "stage": self.stage,
            "substep": copy.deepcopy((self._current_substep() or {}).get("step_id")),
            "rejected_policy": rejected,
            "rejected_count": len(rejected),
            "max_rejections": int(max_rejections),
            "remaining_budget": max(0, int(max_rejections) - len(rejected)),
            "status": "exhausted" if len(rejected) >= int(max_rejections) else "active",
            "pending_correction": (copy.deepcopy(pending_correction)
                                   if pending_correction is not None else None),
        }
        if path is not None:
            from self_curate.training.recovery import atomic_json
            atomic_json(path, {**body, "hash": digest(body)})
        return {**body, "path": str(path) if path is not None else None}

    def correction_text(self, pending=None):
        doc = load_knowledge_forms()["document"]
        if not isinstance(pending, dict):
            raise GuidedFormRequirementError(
                self.stage, "correction template requires pending correction facts",
                missing=["pending_correction"])
        from .response_validation import safe_actual_value
        field_path = pending.get("field_path") or "answer"
        expected = pending.get("expected_type") or "valid value"
        allowed_action = (pending.get("allowed_action")
                          or pending.get("tool") or "final_answer")
        safe_actual = pending.get("safe_actual")
        if safe_actual is None:
            safe_actual = safe_actual_value(pending.get("actual"), field_path)
        try:
            message = render_prompt(
                doc, "correct", field_path=field_path, expected=expected,
                safe_actual=safe_actual, allowed_action=allowed_action)
            if isinstance(pending.get('repair_facts'),dict):
                from .correction_guidance import render_repair
                message = render_repair(pending['repair_facts']) + ' ' + message
            schema = self.current_form_schema()
            properties = pending.get('allowed_fields')
            if not isinstance(properties, list) and isinstance(schema, dict):
                properties = sorted((schema.get("properties") or {}).keys())
            required_fields = pending.get('required_fields')
            if not isinstance(required_fields, list) and isinstance(schema, dict):
                required_fields = list(schema.get("required") or [])
            if isinstance(properties, list):
                message += (
                    " LEGAL FIELDS: " + json.dumps(properties, ensure_ascii=False)
                    + " (required: " + json.dumps(required_fields or [], ensure_ascii=False)
                    + "). MODIFIABLE SCOPE: "
                    + str(pending.get("modifiable_scope")
                          or "only the fields in this current form schema")
                    + ". IMMUTABLE: "
                    + ", ".join(pending.get("immutable_fields") or
                                ["fixed coordinator IDs", "evidence facts", "seed"])
                    + ".")
            # Put the rejected value next to the actual field, before generic
            # guidance. A weak model should not have to recover it from history.
            actual = pending.get('actual')
            if self.stage == 'inner_revision' and 'actual' in pending and (
                    actual is None or isinstance(actual, (int, float, bool, list))):
                encoded = json.dumps(actual, ensure_ascii=False, allow_nan=False)
                if len(encoded) <= 300:
                    message += (
                        " REJECTED VALUE for " + str(field_path) + " = " + encoded
                        + ". Do not submit this value again in this correction. "
                        "Changing only numeric formatting (1 versus 1.0) does not change a value. "
                        "Choose a different valid value supported by the current evidence; "
                        "do not change only the explanation.")
            if self.stage == 'initial_program':
                message += (
                    " Return the COMPLETE branch answer, not a patch. LengthSelect is optional. "
                    "If you intend no length restriction, REMOVE the whole LengthSelect step "
                    "from answer.steps; do not submit four null ranges or [null,null]. "
                    "Preserve the other valid steps and references. If length filtering is "
                    "intended, choose a supported integer bound from the supplied evidence "
                    "for at least one range. Do not invent a threshold merely to pass validation. "
                    "Never undo a previously bypassed length filter to repair a quota failure.")
            if self.stage in LEVAL_STAGES:
                message += (
                    " Submit the COMPLETE corrected answer, not a patch. For action=final, report must "
                    "contain observations, hypotheses, unresolved, recommended_changes and "
                    "insufficient_evidence. The first four are JSON arrays; if no supported content "
                    "exists use [], never omit them or use null. insufficient_evidence is boolean. "
                    "Do not invent a hypothesis to fill an empty list. Preserve valid cited content "
                    "and obey the current schema's item limits. Never include skill in observations. "
                    "If you duplicated the alias in skill, remove skill and keep evidence_alias. "
                    "A cited finding needs only evidence_alias and conclusion.")
            if self.stage == "inner_revision":
                step = self._current_substep()
                form = self._compiler().build_form(step)
                schema = form["schema"]
                message += (
                    " Current revision step is " + str(step["step_id"])
                    + ". Output only these answer keys: " + json.dumps(sorted(schema["properties"]))
                    + "; required keys: " + json.dumps(schema.get("required") or [])
                    + ". Remove keys from other steps. The accepted action/target cannot be changed here. "
                    "Use the current field_guide and schema; do not invent a skill, node or token_shares field.")
                message += (
                    " Before submitting, compare the proposed parameter with the current node value. "
                    "Numerically equal values such as 1 and 1.0 are identical. Repeating the current "
                    "interval or changing only the explanation is not a revision. For a range edit, "
                    "at least one bound must differ, the lower bound must not exceed the upper bound, "
                    "and the change must be supported by the visible metric units and evidence. "
                    "Return the complete current substep answer. Do not copy an example's old bounds. "
                    "Do not invent a threshold merely to satisfy the inequality.")
            return message
        except KnowledgeFormsError as exc:
            raise GuidedFormRequirementError(
                self.stage, str(exc), missing=["correction_template_value"]) from exc

    def require_decision(self):
        if self.blocked:
            raise ValueError("Guided step is blocked: " + str(self.blocked))
        if self._committed:
            raise ValueError("Guided step is already committed")
        if self.current is not None:
            step = self.current
            message = ("Read the current prerequisite before final_answer: call tool="
                       + str(step["tool"]) + " with the displayed native arguments.")
            self._record_error("NEED_READ", message)
            raise ValueError(message)

    def _rollback_substep(self, step_id, prior):
        self.substep_results.pop(step_id, None)
        if self.stage == "round_policy":
            self.substeps = stage_substeps(self.work, self.stage, self.substep_results)
        self._restore_prior_file(prior)

    def accept_form_answer(self, answer, *, provider_validation, parent_validator=None):
        """Validate one model form answer, persist subdecision, and commit when complete.

        Returns ``{"status": "substep_accepted"|"stage_committed", "content": ...}``.
        Raises FormValidationError (or ValueError) for bounded correction; a
        rejected answer never mutates accepted substeps or the state file.
        """
        if self.blocked:
            raise ValueError("Guided form is blocked")
        if self._committed:
            raise ValueError("Guided form stage is already committed")
        self.require_decision()
        if not isinstance(answer, dict):
            raise FormValidationError("answer must be a JSON object", path="answer",
                                      expected="object", actual=type(answer).__name__,
                                      code="WRONG_TYPE")
        if not isinstance(provider_validation, dict):
            raise ValueError("Accepted form answer lacks provider response validation receipt")
        validate_provider_validation_receipt(provider_validation)
        substep = self._current_substep()
        if substep is None:
            raise ValueError("No pending form substep")
        compiler = self._compiler()
        try:
            form = compiler.build_form(substep)
            compiled_result = compiler.compile_answer(substep, answer)
        except FormValidationError:
            raise
        except KnowledgeFormsError as exc:
            raise FormValidationError(str(exc), path="answer", expected="valid current form",
                                      actual=answer, code="FORM_BUILD") from exc
        if self.stage not in FORM_STAGES and parent_validator is not None:
            try:
                parent_validator(copy.deepcopy(compiled_result["answer"]))
            except Exception as exc:
                raise FormValidationError(str(exc), path="answer",
                                          expected="valid " + self.stage + " answer",
                                          actual=answer, code="PARENT_VALIDATION") from exc
        # Stage final compilation tests before mutating state.
        stage_complete = False
        stage_compiled = None
        stage_program = None
        stage_meta = None
        if self.stage == "round_policy":
            records = {**self.substep_results, substep["step_id"]: {"raw_answer": answer}}
            plan = stage_substeps(self.work, self.stage, records)
            stage_complete = all(step["step_id"] in records for step in plan)
            if stage_complete:
                assembled = compiler.assemble_policy(records)
                stage_compiled = assembled["answer"]
                stage_meta = assembled.get("meta")
                if parent_validator is not None:
                    parent_validator(copy.deepcopy(stage_compiled))
        elif self.stage == "initial_program":
            if substep["kind"] == "branch":
                # single branch finishes immediately; multi branch needs allocation
                if len(self.substeps) == 1:
                    forms = {substep["step_id"]: answer}
                    try:
                        output = compile_initial_program(self.work, compiler, forms)
                    except FormValidationError:
                        raise
                    except Exception as exc:
                        raise FormValidationError(str(exc), path="answer",
                                                  expected="valid initial_program",
                                                  actual=answer, code="PROGRAM_VALIDATION") from exc
                    stage_compiled = output["compiled"]
                    stage_program = output["program"]
                    stage_meta = output["metadata"]
                    if parent_validator is not None:
                        try:
                            parent_validator(copy.deepcopy(stage_compiled))
                        except Exception as exc:
                            raise FormValidationError(str(exc), path="answer",
                                                      expected="valid initial_program",
                                                      actual=answer, code="PARENT_VALIDATION") from exc
                    stage_complete = True
            else:
                forms = {s["step_id"]: copy.deepcopy(r["raw_answer"])
                         for s, r in ((s, self.substep_results[s["step_id"]])
                                      for s in self.substeps if s["step_id"] in self.substep_results)}
                forms[substep["step_id"]] = answer
                try:
                    output = compile_initial_program(self.work, compiler, forms)
                except FormValidationError:
                    raise
                except Exception as exc:
                    raise FormValidationError(str(exc), path="answer",
                                              expected="valid initial_program",
                                              actual=answer, code="PROGRAM_VALIDATION") from exc
                stage_compiled = output["compiled"]
                stage_program = output["program"]
                stage_meta = output["metadata"]
                if parent_validator is not None:
                    try:
                        parent_validator(copy.deepcopy(stage_compiled))
                    except Exception as exc:
                        raise FormValidationError(str(exc), path="answer",
                                                  expected="valid initial_program",
                                                  actual=answer, code="PARENT_VALIDATION") from exc
                stage_complete = True
        elif self.stage == "inner_revision" and substep["kind"] == "revision_choice":
            # The choice binds a target only. No program or parent decision commits yet.
            stage_meta = compiled_result.get("meta")
        elif self.stage in FORM_STAGES or self.stage in LEVAL_STAGES or self.stage.startswith("lexec_") or self.stage == "after_training":
            stage_compiled = compiled_result["answer"]
            stage_meta = compiled_result.get("meta")
            if parent_validator is not None and self.stage in FORM_STAGES:
                try:
                    parent_validator(copy.deepcopy(stage_compiled))
                except Exception as exc:
                    raise FormValidationError(str(exc), path="answer",
                                              expected="valid " + self.stage,
                                              actual=answer, code="PARENT_VALIDATION") from exc
            stage_complete = True
        else:
            stage_compiled = compiled_result["answer"]
            stage_meta = compiled_result.get("meta")
            stage_complete = True
        visible_hash = self._visible_evidence_hash()
        substep_identity = self._substep_identity(substep, form, visible_hash=visible_hash)
        normalized = copy.deepcopy(compiled_result.get("normalized", {}))
        subdecision = {
            "step_id": substep["step_id"],
            "form_id": form["form_id"],
            "form_schema_hash": form["form_schema_hash"],
            "skill": form.get("skill"),
            "substep_identity": substep_identity,
            "normalized": normalized,
            "raw_answer_hash": digest(answer),
            "provider_validation": copy.deepcopy(provider_validation),
        }
        subdecision_hash = digest({
            "substep_identity": substep_identity,
            "normalized": normalized,
            "provider_validation": provider_validation,
        })
        record = {
            "step_id": substep["step_id"],
            "form_id": form["form_id"],
            "form_schema_hash": form["form_schema_hash"],
            "substep_identity": substep_identity,
            "raw_answer": copy.deepcopy(answer),
            "raw_answer_hash": digest(answer),
            "validated_subdecision": normalized,
            "subdecision_hash": subdecision_hash,
            "provider_validation": copy.deepcopy(provider_validation),
            "form": {"form_id": form["form_id"], "form_schema_hash": form["form_schema_hash"],
                     "form_kind": form.get("form_kind"), "skill": form.get("skill")},
            "compile_meta": copy.deepcopy(compiled_result.get("meta") or stage_meta),
        }
        prior = None
        if self.state_path is not None and self.state_path.is_file():
            prior = self.state_path.read_bytes()
        self.substep_results[substep["step_id"]] = record
        if self.stage == "round_policy":
            self.substeps = stage_substeps(self.work, self.stage, self.substep_results)
        self.form_meta.setdefault("forms", {})[substep["step_id"]] = {
            "form_schema_hash": form["form_schema_hash"],
            "card_hash": None,
            "status": "accepted",
        }
        try:
            self._save()
            self.audit(kind="form_subdecision_complete", identity=self.identity,
                       substep=copy.deepcopy(substep), substep_identity=substep_identity,
                       form_id=form["form_id"], form_schema_hash=form["form_schema_hash"],
                       decision_hash=subdecision_hash, raw_answer_hash=record["raw_answer_hash"],
                       response_sha256=provider_validation.get("response_sha256"),
                       request_id=provider_validation.get("request_id"),
                       dispatch_id=provider_validation.get("dispatch_id"),
                       provider_validation=copy.deepcopy(provider_validation),
                       state=READY_TO_DECIDE)
        except BaseException:
            self._rollback_substep(substep["step_id"], prior)
            raise
        if not stage_complete:
            return {"status": "substep_accepted", "substep": copy.deepcopy(substep),
                    "subdecision_hash": subdecision_hash, "compiled": None}
        return self._commit_stage(stage_compiled, stage_program, prior, substep["step_id"])

    def _commit_stage(self, stage_compiled, stage_program, prior, final_substep_id):
        compiled_hash = digest(stage_compiled)
        substeps_receipts = []
        for step in self.substeps:
            rec = self.substep_results.get(step["step_id"])
            if rec is None:
                self._rollback_substep(final_substep_id, prior)
                raise ValueError("Cannot commit stage with missing accepted substep: " + step["step_id"])
            substeps_receipts.append({
                "step_id": rec["step_id"], "form_id": rec["form_id"],
                "form_schema_hash": rec["form_schema_hash"],
                "substep_identity": rec["substep_identity"],
                "subdecision_hash": rec["subdecision_hash"],
                "raw_answer_hash": rec["raw_answer_hash"],
                "provider_validation": copy.deepcopy(rec["provider_validation"]),
            })
        receipt_body = {
            "schema": GUIDED_FORMS_ACCEPTANCE_SCHEMA,
            "contract": "guided-form-acceptance-receipt-v1",
            "identity": self.identity,
            "protocol": self.protocol,
            "step_schema": self.step_schema,
            "role": self.role, "stage": self.stage,
            "scope": copy.deepcopy(self.work.get("scope") or {}),
            "model_ref": copy.deepcopy(self.model_ref),
            "prompt_hash": self.prompt_hash,
            "policy": copy.deepcopy(self.policy),
            "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
            "substeps": substeps_receipts,
            "compiled_decision_hash": compiled_hash,
            "compiled_program_hash": (stage_program.recipe_hash if stage_program is not None else None),
        }
        receipt = {**receipt_body, "acceptance_hash": digest(receipt_body)}
        prior_commit = None
        if self.state_path is not None and self.state_path.is_file():
            prior_commit = self.state_path.read_bytes()
        self.compiled_stage = copy.deepcopy(stage_compiled)
        self.compiled_hash = compiled_hash
        self.compiled_program = stage_program
        self.acceptance_receipt = copy.deepcopy(receipt)
        self.decision = copy.deepcopy(stage_compiled)
        self.decision_hash = compiled_hash
        self.provider_validation = None
        self._committed = True
        try:
            self._save()
            self.audit(kind="form_parent_compiled", identity=self.identity,
                       stage=self.stage, compiled_decision_hash=compiled_hash,
                       substep_decision_hashes=[r["subdecision_hash"] for r in substeps_receipts],
                       compiled_program_hash=receipt_body["compiled_program_hash"],
                       acceptance_receipt_hash=receipt["acceptance_hash"])
            self.audit(kind="guided_decision_complete", identity=self.identity,
                       protocol=self.protocol, state=COMMITTED,
                       decision_hash=compiled_hash,
                       acceptance_receipt_hash=receipt["acceptance_hash"],
                       substep_decision_hashes=[r["subdecision_hash"] for r in substeps_receipts],
                       response_sha256=None)
        except BaseException:
            self._committed = False
            self.compiled_stage = None
            self.compiled_hash = None
            self.compiled_program = None
            self.acceptance_receipt = None
            self.decision = None
            self.decision_hash = None
            # The accepted final substep remains durable in the prior state
            # file; a new process can finalize the parent with zero HTTP.
            self._restore_prior_file(prior_commit)
            raise
        self.clear_correction_state()
        return {"status": "stage_committed", "content": copy.deepcopy(stage_compiled),
                "compiled_hash": compiled_hash, "acceptance_receipt": copy.deepcopy(receipt)}

    def finalize_restored_stage(self, *, parent_validator=None):
        """Zero-HTTP completion when all substeps were accepted before a commit fault."""
        if self._committed:
            return {"status": "stage_committed", "content": copy.deepcopy(self.compiled_stage),
                    "compiled_hash": self.compiled_hash,
                    "acceptance_receipt": copy.deepcopy(self.acceptance_receipt)}
        if self.blocked:
            raise ValueError("Guided form is blocked")
        if self.current is not None:
            raise ValueError("Pending READ steps remain; cannot finalize restored stage")
        if self._current_substep() is not None:
            raise ValueError("Restored stage still has pending substeps")
        if set(self.substep_results) != {s["step_id"] for s in self.substeps}:
            raise ValueError("Restored stage substeps are incomplete")
        prior = None
        if self.state_path is not None and self.state_path.is_file():
            prior = self.state_path.read_bytes()
        compiler = KnowledgeFormCompiler(
            self.work, self.stage, tools=self.tools,
            receipts=self._verified_observations(),
            substeps_done=self.substep_results, preview_service=None)
        program = None
        if self.stage == "round_policy":
            compiled = compiler.assemble_policy(self.substep_results)["answer"]
        elif self.stage == "initial_program":
            forms = {s["step_id"]: self.substep_results[s["step_id"]]["raw_answer"]
                     for s in self.substeps}
            output = compile_initial_program(self.work, compiler, forms)
            compiled = output["compiled"]
            program = output["program"]
        else:
            step = self.substeps[-1] if self.stage == "inner_revision" else self.substeps[0]
            compiler.build_form(step)
            result = compiler.compile_answer(step, self.substep_results[step["step_id"]]["raw_answer"])
            compiled = result["answer"]
            if self.stage == "inner_revision":
                # reconstruct child program object for receipt metadata
                from self_curate.contracts.program import parse_program
                program = parse_program(compiled["program"])
        if parent_validator is not None:
            parent_validator(copy.deepcopy(compiled))
        # final_substep_id is the last substep; rollback on audit failure removes
        # only a committed marker but keeps accepted substeps? We restore prior
        # file bytes and drop the last record only if it was not previously
        # present; in finalize it is present and must remain.  Use a wrapper
        # that re-adds it on rollback.
        last_id = self.substeps[-1]["step_id"]
        saved_record = self.substep_results[last_id]
        try:
            return self._commit_stage(compiled, program, prior, last_id)
        except BaseException:
            self.substep_results[last_id] = saved_record
            raise

    def mark_committed(self, decision, *, provider_validation=None):
        raise ValueError("knowledge_forms_v1 accepts substeps through accept_form_answer; legacy mark_committed is disabled")

    # -- recovery ---------------------------------------------------------
    def _validate_receipt_shape(self, receipt):
        return GuidedSteps._validate_receipt_shape(receipt)

    def _restore(self):
        if not (self.state_path and self.state_path.is_file()):
            return
        try:
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError("Guided form checkpoint is unreadable; refusing silent reset",
                             str(exc)) from exc
        if not isinstance(saved, dict):
            raise ValueError("Guided form checkpoint is not an object")
        body = {k: v for k, v in saved.items() if k != "hash"}
        if saved.get("hash") != digest(body):
            raise ValueError("Guided form checkpoint identity or content changed")
        if body.get("schema") != GUIDED_FORMS_STATE_SCHEMA or \
                body.get("identity_fields", {}).get("schema") != self.step_schema:
            raise ValueError("Legacy or foreign guided checkpoint schema; refusing silent reuse or migration")
        saved_fields = body.get("identity_fields")
        if not isinstance(saved_fields, dict) or \
                saved_fields.get("provider_response_validation") != PROVIDER_RESPONSE_VALIDATION_CONTRACT:
            raise ValueError("Guided form checkpoint lacks provider response validation contract")
        if body.get("identity") != self.identity or saved_fields != self.identity_fields:
            details = []
            if isinstance(saved_fields, dict):
                for key in sorted(set(self.identity_fields) | set(saved_fields)):
                    if saved_fields.get(key) != self.identity_fields.get(key):
                        details.append(key)
            raise ValueError(
                "Guided form checkpoint version, resource, prompt, projection, alias table, "
                "template, tool contract, role, model or scope changed"
                + (" (" + ", ".join(details) + ")" if details else "")
                + "; incompatible resume refused. Old saved results remain readable as "
                  "historical evidence only and cannot bind a new decision.")
        completed_saved = body.get("completed")
        extra_saved = body.get("extra_reads")
        substeps_saved = body.get("substeps")
        results_saved = body.get("substep_results")
        if (not isinstance(completed_saved, list) or not isinstance(extra_saved, list)
                or not isinstance(substeps_saved, list) or not isinstance(results_saved, dict)):
            raise ValueError("Guided form checkpoint lacks verified read/substep records")
        if self.stage == "round_policy":
            self.substeps = stage_substeps(self.work, self.stage, results_saved)
        if substeps_saved != self.substeps:
            raise ValueError("Guided form checkpoint substep plan differs from current work")
        if set(results_saved) - {step["step_id"] for step in self.substeps}:
            raise ValueError("Guided form checkpoint contains an unplanned subdecision")
        for step_id, rec in results_saved.items():
            if not isinstance(rec, dict) or not isinstance(rec.get("raw_answer"), dict) \
                    or not isinstance(rec.get("validated_subdecision"), dict) \
                    or not isinstance(rec.get("provider_validation"), dict) \
                    or not isinstance(rec.get("substep_identity"), str) \
                    or not isinstance(rec.get("subdecision_hash"), str):
                raise ValueError("Guided form checkpoint substep record is malformed")
        self._restoring = True
        try:
            # Replay completed read tools in exact order; evidence changes reject.
            for receipt in completed_saved:
                self._validate_receipt_shape(receipt)
                if self.current is None:
                    raise ValueError("Guided form checkpoint receipt order differs from pending plan")
                expected = self.current
                expected_identity = _step_identity(self.work.get("scope"), expected, self.step_schema)
                if (receipt.get("step_identity") != expected_identity
                        or receipt.get("tool") != expected["tool"]
                        or not _same_request(receipt.get("request"), expected["request"])):
                    raise ValueError("Guided form checkpoint receipt differs from current step identity")
                raw = self.execute(receipt["tool"], receipt["request"])
                observation = json.loads(raw) if isinstance(raw, str) else raw
                if digest(observation) != receipt["observation_hash"]:
                    raise ValueError("Guided form checkpoint evidence changed")
            for receipt in extra_saved:
                self._validate_receipt_shape(receipt)
                if self.current is not None:
                    raise ValueError("Guided form checkpoint extra read occurred before pending reads finished")
                raw = self.execute(receipt["tool"], receipt["request"])
                observation = json.loads(raw) if isinstance(raw, str) else raw
                if digest(observation) != receipt["observation_hash"]:
                    raise ValueError("Guided form checkpoint evidence changed")
            attempts = body.get("catalog_attempts", len(extra_saved))
            if (type(attempts) is not int or attempts < len(extra_saved)
                    or attempts > self.policy["operator_read_rounds"]):
                raise ValueError("Guided form catalog attempt count is invalid")
            self._catalog_attempts = attempts
            # Rebuild/verify accepted substeps in order against current cards/compile.
            self.substep_results = {}
            compiler = KnowledgeFormCompiler(
                self.work, self.stage, tools=self.tools,
                receipts=self._verified_observations(),
                substeps_done={}, preview_service=None)
            ordered_results = {}
            for step in self.substeps:
                if step["step_id"] not in results_saved:
                    # State with partial progress: no later substep may be present.
                    later = [s["step_id"] for s in self.substeps[self.substeps.index(step) + 1:]
                             if s["step_id"] in results_saved]
                    if later:
                        raise ValueError("Guided form checkpoint has out-of-order substeps")
                    break
                rec = copy.deepcopy(results_saved[step["step_id"]])
                compiler.substeps_done = ordered_results
                try:
                    form = compiler.build_form(step)
                    compiled_result = compiler.compile_answer(step, rec["raw_answer"])
                except Exception as exc:
                    raise ValueError("Accepted substep no longer validates against current work/card: " + str(exc)) from exc
                if form["form_schema_hash"] != rec.get("form_schema_hash"):
                    raise ValueError("Guided form card/schema changed for accepted substep")
                if compiled_result.get("normalized", {}) != rec.get("validated_subdecision"):
                    raise ValueError("Accepted substep subdecision differs from recompiled value")
                # Recompute substep identity using prior accepted results.
                self.substep_results = ordered_results
                visible_hash = self._visible_evidence_hash()
                recomputed_identity = self._substep_identity(step, form, visible_hash=visible_hash)
                if recomputed_identity != rec.get("substep_identity"):
                    raise ValueError("Accepted substep identity/card/evidence binding changed")
                expected_hash = digest({
                    "substep_identity": recomputed_identity,
                    "normalized": rec["validated_subdecision"],
                    "provider_validation": rec["provider_validation"],
                })
                if expected_hash != rec.get("subdecision_hash"):
                    raise ValueError("Accepted substep decision hash changed")
                ordered_results[step["step_id"]] = rec
            self.substep_results = ordered_results
            saved_state = body.get("state")
            if saved_state == COMMITTED:
                if set(ordered_results) != {s["step_id"] for s in self.substeps}:
                    raise ValueError("Committed guided form checkpoint misses accepted substeps")
                compiled = body.get("compiled_stage")
                compiled_hash = body.get("compiled_hash")
                receipt = body.get("acceptance_receipt")
                if (not isinstance(compiled, dict) or digest(compiled) != compiled_hash
                        or not isinstance(receipt, dict)
                        or receipt.get("schema") != GUIDED_FORMS_ACCEPTANCE_SCHEMA
                        or receipt.get("identity") != self.identity
                        or receipt.get("compiled_decision_hash") != compiled_hash
                        or receipt.get("acceptance_hash") != digest(
                            {k: v for k, v in receipt.items() if k != "acceptance_hash"})):
                    raise ValueError("Guided form committed payload or acceptance receipt changed")
                if receipt.get("substeps") != [
                        {"step_id": ordered_results[s["step_id"]]["step_id"],
                         "form_id": ordered_results[s["step_id"]]["form_id"],
                         "form_schema_hash": ordered_results[s["step_id"]]["form_schema_hash"],
                         "substep_identity": ordered_results[s["step_id"]]["substep_identity"],
                         "subdecision_hash": ordered_results[s["step_id"]]["subdecision_hash"],
                         "raw_answer_hash": ordered_results[s["step_id"]]["raw_answer_hash"],
                         "provider_validation": ordered_results[s["step_id"]]["provider_validation"]}
                        for s in self.substeps]:
                    raise ValueError("Guided form acceptance receipt differs from accepted substeps")
                # Recompile complete parent decision from accepted raw answers.
                if self.stage == "initial_program":
                    forms = {s["step_id"]: ordered_results[s["step_id"]]["raw_answer"]
                             for s in self.substeps}
                    fresh = compile_initial_program(self.work, compiler, forms)["compiled"]
                    program = compile_initial_program(self.work, compiler, forms)["program"]
                elif self.stage == "round_policy":
                    fresh = compiler.assemble_policy(ordered_results)["answer"]
                    program = None
                elif self.stage == "inner_revision":
                    fresh_compiler = KnowledgeFormCompiler(
                        self.work, self.stage, tools=self.tools,
                        receipts=self._verified_observations(),
                        substeps_done=ordered_results, preview_service=None)
                    step = self.substeps[-1]
                    fresh = fresh_compiler.build_form(step)
                    fresh = fresh_compiler.compile_answer(step, ordered_results[step["step_id"]]["raw_answer"])["answer"]
                    program = None
                elif self.stage == "after_training":
                    fresh_compiler = KnowledgeFormCompiler(
                        self.work, self.stage, tools=self.tools,
                        receipts=self._verified_observations(),
                        substeps_done=ordered_results, preview_service=None)
                    step = self.substeps[0]
                    fresh_compiler.build_form(step)
                    fresh = fresh_compiler.compile_answer(step, ordered_results[step["step_id"]]["raw_answer"])["answer"]
                    program = None
                else:
                    fresh_compiler = KnowledgeFormCompiler(
                        self.work, self.stage, tools=self.tools,
                        receipts=self._verified_observations(),
                        substeps_done=ordered_results, preview_service=None)
                    step = self.substeps[0]
                    fresh_compiler.build_form(step)
                    result = fresh_compiler.compile_answer(step, ordered_results[step["step_id"]]["raw_answer"])
                    fresh = result["answer"]
                    program = None
                if digest(fresh) != compiled_hash:
                    raise ValueError("Committed compiled decision differs from recompilation")
                if receipt.get("compiled_program_hash") is not None:
                    if program is None or program.recipe_hash != receipt.get("compiled_program_hash"):
                        raise ValueError("Committed compiled program hash differs from recompilation")
                # Independent persistent acceptance-event chain verification.
                validate_form_acceptance_events(
                    self._acceptance_event_root(), self.role, identity=self.identity,
                    receipt=receipt, stage=self.stage)
                self.compiled_stage = copy.deepcopy(compiled)
                self.compiled_hash = compiled_hash
                self.acceptance_receipt = copy.deepcopy(receipt)
                self.compiled_program = program
                self.decision = copy.deepcopy(compiled)
                self.decision_hash = compiled_hash
                self.provider_validation = None
                self._committed = True
            elif saved_state == BLOCKED:
                self.blocked = body.get("blocked_reason") or "Saved guided form is blocked"
            elif saved_state not in (NEED_READ, READY_TO_DECIDE):
                raise ValueError("Guided form checkpoint has an unknown state")
            elif saved_state != self.state:
                raise ValueError("Guided form checkpoint state disagrees with verified reads/substeps")
        finally:
            self._restoring = False

    def recovery_records(self):
        return {
            "substeps": copy.deepcopy(self.substep_results),
            "compiled": copy.deepcopy(self.compiled_stage),
            "acceptance_receipt": copy.deepcopy(self.acceptance_receipt),
        }


# ---- Independent event-chain verifier ---------------------------------------

def _event_rows(path):
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except Exception:
        return rows
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except Exception:
            continue
        if isinstance(value, dict):
            rows.append((index, value))
    return rows


def validate_form_acceptance_events(output_root, role, *, identity, receipt, stage=None):
    """Require independent strict event chains for each substep and final commit.

    For every accepted substep:
      guided_request(identity,substep_identity) < dispatch < response
      < provider_response_validated < form_subdecision_complete
    and for the compiled parent:
      form_parent_compiled < guided_decision_complete(COMMITTED)
    matching the acceptance receipt hashes and response identities.  Missing,
    reordered, conflicting duplicate or foreign events are rejected.
    """
    if output_root is None or not isinstance(role, str) or not role:
        raise ValueError("Guided form checkpoint lacks a persistent acceptance-event root")
    if not isinstance(receipt, dict) or receipt.get("schema") != GUIDED_FORMS_ACCEPTANCE_SCHEMA:
        raise ValueError("Guided form acceptance receipt is missing or malformed")
    body = {k: v for k, v in receipt.items() if k != "acceptance_hash"}
    if receipt.get("acceptance_hash") != digest(body):
        raise ValueError("Guided form acceptance receipt integrity changed")
    if receipt.get("identity") != identity:
        raise ValueError("Guided form acceptance receipt identity differs")
    if stage is not None and receipt.get("stage") != stage:
        raise ValueError("Guided form acceptance receipt stage differs")
    role_root = Path(output_root) / role
    paths = sorted(role_root.glob("*/events.jsonl")) if role_root.is_dir() else []
    if not paths:
        raise ValueError("Guided form committed checkpoint lacks persistent events.jsonl")
    files = [(path, _event_rows(path)) for path in paths]
    receipts = receipt.get("substeps")
    if not isinstance(receipts, list) or not receipts:
        raise ValueError("Guided form acceptance receipt lacks substeps")
    for substep in receipts:
        identity_value = substep.get("substep_identity")
        decision_hash = substep.get("subdecision_hash")
        pv = substep.get("provider_validation")
        if not isinstance(pv, dict) or pv.get("contract") != PROVIDER_RESPONSE_VALIDATION_CONTRACT:
            raise ValueError("Substep acceptance lacks provider validation contract")
        request_id = pv.get("request_id")
        dispatch_id = pv.get("dispatch_id")
        response_sha = pv.get("response_sha256")
        matches = []
        errors = []
        for path, rows in files:
            guided_reqs = [(n, row) for n, row in rows
                           if row.get("event") == "guided" and row.get("kind") == "guided_request"
                           and row.get("identity") == identity
                           and (row.get("substep") or {}).get("step_id") == substep.get("step_id")]
            if not guided_reqs:
                continue
            dispatches = [(n, row) for n, row in rows
                          if row.get("event") == "dispatch" and row.get("request_id") == request_id]
            responses = [(n, row) for n, row in rows
                         if row.get("event") == "response" and row.get("request_id") == request_id]
            validated = [(n, row) for n, row in rows
                         if row.get("event") == "provider_response_validated"
                         and row.get("request_id") == request_id]
            completed = [(n, row) for n, row in rows
                         if row.get("event") == "guided" and row.get("kind") == "form_subdecision_complete"
                         and row.get("identity") == identity
                         and (row.get("substep") or {}).get("step_id") == substep.get("step_id")]
            if len(dispatches) != 1 or len(responses) != 1 or len(validated) != 1 or len(completed) != 1:
                if validated or completed or dispatches or responses:
                    errors.append("missing/conflicting substep event counts")
                continue
            d_line, dispatch = dispatches[0]
            r_line, response = responses[0]
            v_line, validated_row = validated[0]
            c_line, complete = completed[0]
            if not (dispatch.get("role") in (None, role)
                    and dispatch.get("stage") in (None, stage)
                    and dispatch.get("dispatch_id") == dispatch_id
                    and validated_row.get("dispatch_id") == dispatch_id
                    and validated_row.get("response_sha256") == response_sha
                    and validated_row.get("finish_reason") == pv.get("finish_reason")
                    and bool(validated_row.get("usage_known")) is bool(pv.get("usage_known"))):
                errors.append("dispatch/validated fields differ from substep receipt")
                continue
            req_lines = [n for n, row in guided_reqs
                         if n < d_line and (row.get("form_schema_hash") == substep.get("form_schema_hash")
                                            or row.get("form_schema_hash") is None)]
            if not req_lines:
                errors.append("no matching guided_request precedes dispatch")
                continue
            if not (d_line < r_line < v_line < c_line):
                errors.append("substep event order must be dispatch < response < provider_response_validated < form_subdecision_complete")
                continue
            if (complete.get("substep_identity") != identity_value
                    or complete.get("decision_hash") != decision_hash
                    or complete.get("response_sha256") != response_sha
                    or complete.get("request_id") != request_id
                    or complete.get("dispatch_id") != dispatch_id):
                errors.append("form_subdecision_complete does not bind substep decision/response")
                continue
            matches.append({"file": str(path), "complete_line": c_line,
                            "request_id": request_id, "substep": substep.get("step_id")})
        if len(matches) > 1:
            raise ValueError("Ambiguous duplicate substep acceptance events for " + str(substep.get("step_id")))
        if len(matches) != 1:
            raise ValueError("Persistent events do not bind accepted substep "
                             + str(substep.get("step_id")) + ": " + (errors[-1] if errors else "no chain"))
        if matches[0]["complete_line"] and matches[0]["file"]:
            # ensure stream also has a matching guided_request identity not belonging to a foreign substep
            pass
    # Final compiled parent commit event chain.
    compiled_hash = receipt.get("compiled_decision_hash")
    acceptance_hash = receipt.get("acceptance_hash")
    final_matches = []
    final_errors = []
    for path, rows in files:
        compiled_rows = [(n, row) for n, row in rows
                         if row.get("event") == "guided" and row.get("kind") == "form_parent_compiled"
                         and row.get("identity") == identity
                         and row.get("compiled_decision_hash") == compiled_hash
                         and row.get("acceptance_receipt_hash") == acceptance_hash]
        decision_rows = [(n, row) for n, row in rows
                         if row.get("event") == "guided" and row.get("kind") == "guided_decision_complete"
                         and row.get("identity") == identity]
        if not decision_rows and not compiled_rows:
            continue
        if len(compiled_rows) != 1:
            final_errors.append("form_parent_compiled missing or conflicting")
            continue
        if len(decision_rows) != 1:
            final_errors.append("guided_decision_complete missing or conflicting")
            continue
        p_line, compiled_row = compiled_rows[0]
        d_line, decision = decision_rows[0]
        if decision.get("state") != COMMITTED or decision.get("protocol") != GUIDED_FORMS_PROTOCOL:
            final_errors.append("guided_decision_complete state/protocol mismatch")
            continue
        if (decision.get("decision_hash") != compiled_hash
                or decision.get("acceptance_receipt_hash") != acceptance_hash
                or decision.get("substep_decision_hashes")
                != [r.get("subdecision_hash") for r in receipts]):
            final_errors.append("guided_decision_complete does not bind receipt/compiled hashes")
            continue
        if compiled_row.get("substep_decision_hashes") != [r.get("subdecision_hash") for r in receipts]:
            final_errors.append("form_parent_compiled does not bind substep hashes")
            continue
        # final commit must follow every provider_response_validated for this
        # identity's substeps present in the same file
        pv_lines = []
        for substep in receipts:
            pv = substep.get("provider_validation") or {}
            for n, row in rows:
                if (row.get("event") == "provider_response_validated"
                        and row.get("request_id") == pv.get("request_id")):
                    pv_lines.append(n)
        if pv_lines and not (max(pv_lines) < p_line < d_line):
            final_errors.append("final commit order precedes validated substep response")
            continue
        if not (p_line < d_line):
            final_errors.append("guided_decision_complete must follow form_parent_compiled")
            continue
        final_matches.append({"file": str(path), "compiled_line": p_line,
                              "decision_line": d_line})
    if len(final_matches) > 1:
        raise ValueError("Ambiguous duplicate final form acceptance events")
    if len(final_matches) != 1:
        raise ValueError("Persistent events do not bind final form acceptance: "
                         + (final_errors[-1] if final_errors else "missing final event chain"))
    return {"contract": "guided-form-acceptance-events-v1", **final_matches[0]}


def _stage_responsibility(stage):
    from .stage_protocol import _BODIES
    if stage in _BODIES:
        return _BODIES[stage]
    return "complete the current stage using only verified facts"

def form_possible_tools(work, available_names=()):
    """Conservative tool set for pre-dispatch context accounting."""
    from .guided_steps import _resolve_work_observations
    stage = work.get("task_card_id")
    available = {name for name in (available_names or ()) if isinstance(name, str) and name}
    names = {"final_answer"}
    try:
        entries = _resolve_work_observations(work)
        steps = form_read_steps(work, stage, entries, available)
        names.update(step["tool"] for step in steps)
    except Exception:
        names.update(available)
    if stage in ("initial_program", "inner_revision") and "operator_catalog" in available:
        names.add("operator_catalog")
    return names

