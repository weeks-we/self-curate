"""Versioned teacher prompt resource, evidence cards and structured form compiler.

The model chooses skills, intents, ordered branch operators and parameters,
token shares, hypotheses and delta revisions.  This module owns the bundled
English teaching resource, domain/skill/metric knowledge, dynamic option
menus, strict schemas, deterministic program assembly and validation.  It never
calls a model, scores data, refreshes signals or reads a dataset.
"""
from __future__ import annotations

import copy
import json
import math
import hashlib
import re
from functools import lru_cache
from pathlib import Path

from self_curate.contracts import digest
from self_curate.contracts.program import (
    OPERATOR_NAMES, normalize_params, parse_program,
)
from self_curate.contracts.types import canonical_json

KNOWLEDGE_FORMS_VERSION = "knowledge_forms_v1"
GUIDED_FORMS_PROTOCOL = "guided-knowledge-forms-v1"
GUIDED_FORMS_STEP_SCHEMA = "guided-form-step-v1"
GUIDED_FORMS_STATE_SCHEMA = "guided-form-state-v1"
GUIDED_FORMS_ACCEPTANCE_SCHEMA = "guided-form-acceptance-receipt-v1"
GUIDED_FORMS_CORRECTION_SCHEMA = "guided-form-correction-state-v1"
GUIDED_FORMS_WIRE_SCHEMA = "guided-wire-v3"
PROMPT_CONTRACT_VERSION = "guided-prompt-contract-v2"
TEMPLATE_VERSION = "prompt-templates-v2"
PROJECTION_CONTRACT_VERSION = "form-projection-v2"
ALIAS_CONTRACT_VERSION = "short-alias-table-v1"
TOOL_CONTRACT_VERSION = "guided-tool-contract-v2"
REVISION_CONTEXT_CONTRACT = "revision-action-then-fields-v2-nonnoop"
LEVAL_STAGES = ("leval_nice_validity", "leval_distribution",
                "leval_trace", "leval_evidence")
PLACEHOLDER_CONCLUSIONS = frozenset({
    "State one supported fact from this scope.",
    "State one supported fact for this stage.",
    "The supplied deterministic aggregate finding applies to this batch.",
})

PROMPT_RESOURCE = Path(__file__).resolve().parents[1] / "resources" / "teacher_prompts.en.json"
FORM_STAGES = ("round_policy", "initial_program", "inner_revision", "after_training")
FORM_REGISTRY = ("round_policy", "initial_program.branch", "initial_program.allocation",
                 "inner_revision.choice", "inner_revision.parameters", "after_training")
BRANCH_OPERATORS = ("NLLSelect", "EntropySelect", "LengthSelect",
                    "DedupSelect", "TaskLimitSelect", "SampleSelect")
SCORE_OPERATORS = ("NLLSelect", "EntropySelect")
INTENTS = ("coverage", "exploration", "evidence_adjustment")
BASES = ("empirical", "exploration")
LENGTH_FIELDS = ("context_token_range", "supervised_token_range",
                 "assistant_turn_range", "tool_call_range")
STRATA_FIELDS = ("source_id", "repository", "task_type", "skills")
MISSING_POLICIES = ("error", "exclude", "request", "include")
DEDUP_MODES = ("exact", "annotated_group", "semantic")
SHARE_MIN = 0.01
SHARE_MAX = 0.99
SHARE_SUM_TOL = 1e-9

DOMAIN_ALIASES = {
    "coding": "coding", "code": "coding", "program": "coding",
    "math": "math", "mathematics": "math", "maths": "math",
    "if": "if", "instruction_following": "if", "instruction-following": "if",
    "instruction following": "if", "ifeval": "if", "if_eval": "if",
}

# The runtime taxonomy mirrors configs/ordinary/skills.json exactly.  The
# source registry is verified at load time when present; no skill label is
# guessed from a free-form string.
REGISTRY_DOMAINS = {
    "coding": {
        "amortized_analysis": "Amortized analysis",
        "bit_manipulation": "Bit manipulation",
        "complete_search": "Complete search",
        "data_structures": "Data structures",
        "dynamic_programming": "Dynamic programming",
        "greedy_algorithms": "Greedy algorithms",
        "range_queries": "Range queries",
        "sorting": "Sorting",
    },
    "math": {
        "algebra": "Algebra and inequalities",
        "geometry": "Geometry",
        "number_theory": "Number theory",
        "combinatorics": "Combinatorics",
        "probability": "Probability and statistics",
        "calculus": "Calculus and limits",
        "logic": "Logic",
    },
    "if": {
        "lexical": "lexical",
        "format": "format",
        "length": "length",
        "required_content": "required_content",
        "boundary": "boundary",
        "language": "language",
        "case": "case",
        "punctuation": "punctuation",
        "composition": "composition",
        "style": "style",
    },
}

SKILL_SEMANTICS = {
    "amortized_analysis": {
        "focus": "Bound total work over a sequence of operations rather than one worst-case call.",
        "common_confusion": "Mixing a single-step worst case with an aggregate sequence bound.",
        "verifiable_evidence": "The registered problem skill label and trusted test outcomes when present; syntax alone is not execution success.",
        "risk": "Labels are multi-label and available tests may cover only a subset of cases.",
    },
    "bit_manipulation": {
        "focus": "Reason about binary representations, masks and bitwise identities.",
        "common_confusion": "Treating signed or arbitrary-precision shifts and overflow like fixed-width machine integers.",
        "verifiable_evidence": "The registered problem skill label plus trusted test outcomes on edge inputs.",
        "risk": "Short code can hide an integer-width or sign assumption not exercised by visible tests.",
    },
    "complete_search": {
        "focus": "Exhaustively enumerate a bounded search space with valid pruning.",
        "common_confusion": "Pruning states that are still needed for correctness or exceeding the intended constraint bounds.",
        "verifiable_evidence": "The registered skill label and trusted tests, especially small exhaustive cases.",
        "risk": "A seemingly clean search may time out on larger inputs not covered by visible tests.",
    },
    "data_structures": {
        "focus": "Choose and maintain a data structure with correct invariants and operations.",
        "common_confusion": "Confusing logical behavior with the required asymptotic cost of updates or queries.",
        "verifiable_evidence": "The registered skill label and trusted tests for both correctness and bounds.",
        "risk": "Correctness tests can pass while an operation has an unintended complexity.",
    },
    "dynamic_programming": {
        "focus": "Define states, transitions and a valid order for overlapping subproblems.",
        "common_confusion": "Using a transition that misses a case or an order that reads unready states.",
        "verifiable_evidence": "The registered skill label and trusted tests across small and boundary instances.",
        "risk": "A plausible recurrence may still have missing states or memory issues on hidden cases.",
    },
    "greedy_algorithms": {
        "focus": "Apply a local rule with a valid exchange or structural justification.",
        "common_confusion": "Assuming a greedy choice is optimal without checking the exchange argument.",
        "verifiable_evidence": "The registered skill label and trusted test outcomes, including adversarial shapes when available.",
        "risk": "Tests may not expose a counterexample to an unjustified greedy choice.",
    },
    "range_queries": {
        "focus": "Answer interval queries correctly with appropriate preprocessing or online structure.",
        "common_confusion": "Mixing inclusive and half-open bounds or rebuild costs across updates.",
        "verifiable_evidence": "The registered skill label and trusted tests on boundary intervals.",
        "risk": "Off-by-one errors may survive simple examples and appear only at interval edges.",
    },
    "sorting": {
        "focus": "Order records by the required key with stable or explicit tie handling.",
        "common_confusion": "Sorting by the wrong key, direction or tie-break rule.",
        "verifiable_evidence": "The registered skill label and trusted tests, including duplicate keys when available.",
        "risk": "Duplicate-key behavior may be untested, and sorting does not itself solve the outer task.",
    },
    "algebra": {
        "focus": "Manipulate expressions, equations and inequalities validly over the intended domain.",
        "common_confusion": "Dividing by a possibly-zero expression, extraneous roots or sign errors in inequalities.",
        "verifiable_evidence": "The source problem_type mapping and reference-answer equivalence when evaluation is eligible.",
        "risk": "An unverified explanation can reach a correct-looking answer through an invalid step; proofs are not auto-evaluated.",
    },
    "geometry": {
        "focus": "Use spatial relations, coordinates or synthetic arguments with stated configurations.",
        "common_confusion": "Assuming a diagram configuration, ignoring degenerate cases or sign/orientation errors.",
        "verifiable_evidence": "The registered problem_type label and, for non-proof tasks, verified final-answer equivalence.",
        "risk": "A single diagram or numeric match does not validate all configurations.",
    },
    "number_theory": {
        "focus": "Reason about divisibility, primes, modular structure and integer constraints.",
        "common_confusion": "Ignoring zero/negative cases, non-coprime assumptions or modular inverses that do not exist.",
        "verifiable_evidence": "The registered topic label and verified final answer when the problem is auto-evaluable.",
        "risk": "Guessed constructions or omitted cases may still produce a matching final value.",
    },
    "combinatorics": {
        "focus": "Count or prove combinatorial structures with clear cases and bijections.",
        "common_confusion": "Double counting, missing symmetric cases or treating labeled and unlabeled objects alike.",
        "verifiable_evidence": "The registered topic label and verified final answer for auto-evaluable problems.",
        "risk": "A formula can match an answer for the wrong reason or miss edge sizes.",
    },
    "probability": {
        "focus": "Handle sample spaces, conditioning, independence and statistical summaries carefully.",
        "common_confusion": "Confusing conditional and joint probabilities or assuming independence without support.",
        "verifiable_evidence": "The registered probability/statistics label and verified final answer when eligible.",
        "risk": "Correct arithmetic with a mis-specified sample space remains incorrect.",
    },
    "calculus": {
        "focus": "Reason about limits, continuity, differentiation or integration on the stated domain.",
        "common_confusion": "Ignoring domain restrictions, one-sided limits or conditions for a theorem.",
        "verifiable_evidence": "The registered topic label and verified final value where an answer check exists.",
        "risk": "Formal proof steps are not certified by a final-answer checker.",
    },
    "logic": {
        "focus": "Derive conclusions from stated logical constraints and quantifiers.",
        "common_confusion": "Reversing an implication or overlooking an edge assignment.",
        "verifiable_evidence": "The registered topic label and verified final answer when eligible.",
        "risk": "An explanation may look coherent while hiding an unchecked case split.",
    },
    "lexical": {
        "focus": "Obey required or forbidden words, keywords and keyword counts.",
        "common_confusion": "Counting a substring or the wrong case instead of the requested lexical unit.",
        "verifiable_evidence": "Native constraint labels when available and trusted per-skill checker outcomes; labels describe the instruction, not proof of response success.",
        "risk": "A fluent answer can fail a rare keyword constraint, and token statistics over the response do not isolate lexical tokens.",
    },
    "format": {
        "focus": "Obey requested structure, wrapping, bullet or formatting patterns.",
        "common_confusion": "Producing the content but omitting the exact structural markers or count.",
        "verifiable_evidence": "Native constraint labels and deterministic checker results on the response format.",
        "risk": "Formatting constraints can interact with length and composition constraints.",
    },
    "length": {
        "focus": "Respect explicit length requirements in the requested unit.",
        "common_confusion": "Confusing words, sentences, paragraphs and tokens or counting markup incorrectly.",
        "verifiable_evidence": "Native length constraint labels and checker results; tokenization unit is separate from the instruction unit.",
        "risk": "A short or long answer may still fail another constraint, and length is not quality.",
    },
    "required_content": {
        "focus": "Include the exact required information, topic or answer form requested.",
        "common_confusion": "Mentioning related content without including the required element.",
        "verifiable_evidence": "Native content constraint labels and deterministic checker evidence when present.",
        "risk": "Semantic style judgments can be mistaken for verified content compliance.",
    },
    "boundary": {
        "focus": "Place required starting or ending content exactly at the requested boundary.",
        "common_confusion": "Putting a phrase inside the response rather than at the first or last position.",
        "verifiable_evidence": "Native boundary/start-end labels and deterministic checker outcomes.",
        "risk": "Punctuation or whitespace near the boundary may change compliance.",
    },
    "language": {
        "focus": "Respond in the explicitly requested language.",
        "common_confusion": "Mixing languages or treating a translation request as a language constraint.",
        "verifiable_evidence": "Native language labels and checker evidence when a deterministic detector is supplied.",
        "risk": "Script detection and short answers can be noisy without verified checker outcomes.",
    },
    "case": {
        "focus": "Apply the requested upper, lower or mixed case rule.",
        "common_confusion": "Changing only part of the response or violating case when quoting required words.",
        "verifiable_evidence": "Native case labels and deterministic case-checker outcomes.",
        "risk": "Case constraints can conflict with exact lexical requirements.",
    },
    "punctuation": {
        "focus": "Use or avoid the requested punctuation marks or counts.",
        "common_confusion": "Counting punctuation inside abbreviations, markup or code differently from the checker.",
        "verifiable_evidence": "Native punctuation labels and deterministic checker outcomes.",
        "risk": "Punctuation needed by another format constraint may conflict with avoidance rules.",
    },
    "composition": {
        "focus": "Satisfy multiple instructions jointly, including order or response-count relations.",
        "common_confusion": "Satisfying each constraint separately while breaking an interaction between them.",
        "verifiable_evidence": "Native combination labels and per-constraint checker outcomes with complete coverage.",
        "risk": "Checking only one constraint or a partial response can miss interaction failures.",
    },
    "style": {
        "focus": "Respect the requested tone or style constraint when it is verifiable from the instruction.",
        "common_confusion": "Treating subjective fluency as proof that a style constraint passed.",
        "verifiable_evidence": "Native style labels and only deterministic checker outcomes that actually exist; no hidden coherence judge.",
        "risk": "Many style claims are not automatically verifiable, so unverified style quality must stay a hypothesis.",
    },
}

METRIC_CONTRACTS = {
    "nll": {
        "definition": "Negative log-likelihood of the observed reference token under the scoring model given the complete preceding reference context.",
        "unit": "nats per scored token for log_base=e and token_mean (bits per token for log_base=2); nats/bits sum for token_sum.",
        "token_mask": "Only supervised assistant payload positions selected by SignalSpec; assistant scope covers all supervised assistant positions, skill_evidence scope intersects them with that skill's annotation spans.",
        "scope": "Bound to SignalSpec scope/skill, model_ref and computation identity; compare only compatible scopes and model versions.",
        "higher_lower": "Higher values mean lower probability assigned to observed tokens; lower values can reflect familiarity or useful practice. Surprisal is not measured learning gain.",
        "noise": "Extreme values can reflect label errors, rare notation or distribution shift; check tails, coverage and supervision reliability.",
    },
    "entropy": {
        "definition": "Predictive entropy of the model's next-token distribution at the same scored positions.",
        "unit": "nats per scored token for log_base=e and token_mean (bits for log_base=2); sum for token_sum.",
        "token_mask": "Same supervised assistant positions and SignalSpec scopes as NLL; predictive uncertainty is not reference correctness.",
        "scope": "Bound to SignalSpec scope/skill, model_ref and computation identity.",
        "higher_lower": "Low entropy is concentration, including confident mistakes; high entropy can reflect uncertainty, ambiguity or many valid continuations.",
        "noise": "A directional rank or band should follow an explicit hypothesis and consider coverage loss.",
    },
    "joint": {
        "definition": "A joint pattern compares NLL and entropy on the same scope, positions and model version.",
        "limit": "Marginal summaries are not a paired cross-tabulation; never claim how many rows are high-high or low-high without paired statistics; sequence means can hide token-position differences.",
        "hypotheses": "Low NLL with low entropy can signal familiar material; low NLL with high entropy a plausible reference among alternatives; high NLL with low entropy confident disagreement or weak supervision; high both difficulty, ambiguity or noise.",
    },
    "length": {
        "definition": "Length fields have distinct units: supervised tokens, context tokens, assistant turns and tool calls.",
        "limit": "Length affects cost and packing; longer is not necessarily harder or better; never truncate trajectories to fit a budget.",
    },
    "freshness": {
        "definition": "Every signal carries its generating model, SignalSpec and snapshot identity; stale mixed-snapshot values remain explicitly marked.",
        "limit": "Missing values are unknown, not zero; coverage is not quality; compare only compatible populations.",
    },
    "nice": {
        "definition": "NICE estimates alignment with task directions under the current scoring definition; it is a proxy, not the observed effect of training.",
        "limit": "Only shown after a legal evaluation exists; zero reward, missing data and negative alignment differ; excluded unscored samples have unknown NICE quality.",
    },
}

FORM_DESCRIPTIONS = {
    "scope": "Select a nonempty set of eligible skills. Use only the listed IDs. Coverage of every skill is allowed. Check the counts before focusing on a small group.",
    "intent": "For this skill choose one allowed intent, supporting references when required and a short reason. A low score is evidence of weakness, not proof of its cause.",
    "branch": "Choose an ordered sequence from the legal operations for this skill. Use only the displayed parameter forms. The coordinator supplies membership filters and wiring. Avoid unintended cancellation of earlier rankings.",
    "parameters": "Fill only the active fields for this operation. Read the unit and the reference population. Distinguish a range, a ranking direction and a retained fraction. Do not invent a reference group.",
    "allocation": "Allocate the displayed total across all listed branches using the specified token-share unit. Check feasibility, overlap and the effect on other skills. Submit all shares together.",
    "revision": "Select an allowed edit on the displayed parent. Give the changed fields, affected skills and cited findings. State one observable expected effect. A larger score is not guaranteed.",
    "unavailable": "No verified distribution is available for this decision. Do not claim observed quantiles or a current model trend. Use only the supported choices shown here. Label exploratory reasoning as such.",
    "preview": "Review the compiled effect for this skill, including changes in membership and order when known. Resolve only the reported conflict within the allowed edit scope. Preserve the fixed budget.",
}


class KnowledgeFormsError(ValueError):
    """Invalid resource, config, domain, skill or knowledge binding."""


class GuidedFormsConfigError(ValueError):
    """Explicit opt-in/config violation; never silently fall back."""


class FormValidationError(ValueError):
    """Structured form rejection with a field path for bounded correction."""

    def __init__(self, message, *, path="answer", expected=None, actual=None,
                 code="FORM_VALIDATION", details=None):
        self.path = path
        self.expected = expected
        self.actual = actual
        self.code = code
        self.details = dict(details or {})
        preview = str(actual)
        if len(preview) > 240:
            preview = preview[:240] + "..."
        super().__init__(f"field={path}; code={code}; {message}; expected={expected}; actual={preview}")


# ---- Bundled English resource ------------------------------------------------

def _substantive(value, label):
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeFormsError(f"Teacher prompt resource field {label} must be nonempty text")
    if any(token in value for token in ("{{", "}}", "<placeholder", "TODO", "TBD")):
        raise KnowledgeFormsError(f"Teacher prompt resource field {label} has a placeholder")
    return value


def _template(value, label, placeholders):
    value = _substantive(value, label)
    found = set(re.findall(r"\{([a-z_]+)\}", value))
    if found != set(placeholders):
        raise KnowledgeFormsError(
            f"Teacher prompt template {label} placeholders differ: "
            f"expected {sorted(placeholders)}, found {sorted(found)}")
    return value


PROMPT_TOP_LEVEL = {
    "version", "prompt_contract", "template_version", "projection_version",
    "alias_contract", "tool_contract", "system", "read", "decide_fixed",
    "decide_lookup", "correct", "round_policy", "branch", "branch_nll_entropy",
    "branch_historical", "allocation", "lexec", "leval", "revision",
    "after_training", "roles", "domain", "metrics", "operators", "forms",
}
PROMPT_TEMPLATES = {
    "read": ("resource_label", "purpose", "tool"),
    "decide_lookup": ("remaining",),
    "correct": ("field_path", "expected", "safe_actual", "allowed_action"),
    "branch": ("skill",),
    "branch_historical": ("stale", "valid", "fresh", "missing"),
}


def validate_prompt_document(document):
    if not isinstance(document, dict):
        raise KnowledgeFormsError("Teacher prompt resource must be a JSON object")
    if set(document) != PROMPT_TOP_LEVEL:
        raise KnowledgeFormsError(
            "Teacher prompt resource fields differ: missing="
            + str(sorted(PROMPT_TOP_LEVEL - set(document)))
            + " extra=" + str(sorted(set(document) - PROMPT_TOP_LEVEL)))
    if document.get("version") != KNOWLEDGE_FORMS_VERSION:
        raise KnowledgeFormsError("Teacher prompt resource version mismatch")
    expected_contract = {
        "prompt_contract": PROMPT_CONTRACT_VERSION,
        "template_version": TEMPLATE_VERSION,
        "projection_version": PROJECTION_CONTRACT_VERSION,
        "alias_contract": ALIAS_CONTRACT_VERSION,
        "tool_contract": TOOL_CONTRACT_VERSION,
    }
    for key, expected in expected_contract.items():
        if document.get(key) != expected:
            raise KnowledgeFormsError(f"Teacher prompt resource {key} differs; refusing old prompts")
    for key in ("system", "decide_fixed", "round_policy", "branch_nll_entropy",
                "allocation", "lexec", "revision", "after_training"):
        _substantive(document.get(key), key)
    for key, placeholders in PROMPT_TEMPLATES.items():
        _template(document.get(key), key, placeholders)
    leval = document.get("leval")
    if not isinstance(leval, dict) or set(leval) != {"validity", "distribution", "trace", "evidence"}:
        raise KnowledgeFormsError("Teacher prompt leval cards must be exactly validity/distribution/trace/evidence")
    for key, value in leval.items():
        _substantive(value, "leval." + key)
    roles = document.get("roles")
    if not isinstance(roles, dict) or set(roles) != {"lopt", "lexec", "leval"}:
        raise KnowledgeFormsError("Teacher prompt roles must be exactly lopt/lexec/leval")
    for key, value in roles.items():
        _substantive(value, "roles." + key)
    domain = document.get("domain")
    if not isinstance(domain, dict) or set(domain) != {"if", "coding", "math"}:
        raise KnowledgeFormsError("Teacher prompt domain cards must be exactly if/coding/math")
    for key, value in domain.items():
        _substantive(value, "domain." + key)
    metrics = document.get("metrics")
    needed_metrics = {"nll", "entropy", "nll_entropy", "joint", "length", "freshness", "nice"}
    if not isinstance(metrics, dict) or set(metrics) != needed_metrics:
        raise KnowledgeFormsError("Teacher prompt metric cards are incomplete")
    for key, value in metrics.items():
        _substantive(value, "metrics." + key)
    operators = document.get("operators")
    if not isinstance(operators, dict) or set(operators) != set(OPERATOR_NAMES):
        raise KnowledgeFormsError("Teacher prompt operator cards must cover all registered operators")
    for key, value in operators.items():
        _substantive(value, "operators." + key)
    forms = document.get("forms")
    if not isinstance(forms, dict) or set(forms) != set(FORM_DESCRIPTIONS):
        raise KnowledgeFormsError("Teacher prompt form cards are incomplete")
    for key, value in forms.items():
        _substantive(value, "forms." + key)
    return copy.deepcopy(document)


def _prompt_value(document, key):
    value = document
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KnowledgeFormsError("Prompt template is missing: " + key)
        value = value[part]
    return value


def render_prompt(document, key, **values):
    """Render one validated template from already checked objects; missing fails."""
    template = _prompt_value(document, key)
    if not isinstance(template, str):
        raise KnowledgeFormsError("Prompt card is not a template: " + key)
    placeholders = set(re.findall(r"\{([a-z_]+)\}", template))
    missing = sorted(placeholders - set(values))
    if missing:
        raise KnowledgeFormsError(
            "Prompt template " + key + " lacks required value(s): " + str(missing))
    for name in placeholders:
        value = values[name]
        if value is None or (isinstance(value, str) and not value.strip()):
            raise KnowledgeFormsError(
                "Prompt template " + key + " has empty required value: " + name)
    rendered = template
    for name in placeholders:
        rendered = rendered.replace("{" + name + "}", str(values[name]))
    if "{" in rendered or "}" in rendered:
        raise KnowledgeFormsError("Rendered prompt retains unresolved placeholders: " + key)
    return rendered


def stage_prompt_key(stage):
    return {
        "round_policy": "round_policy",
        "initial_program": "branch",
        "inner_revision": "revision",
        "after_training": "after_training",
        "leval_nice_validity": "leval.validity",
        "leval_distribution": "leval.distribution",
        "leval_trace": "leval.trace",
        "leval_evidence": "leval.evidence",
        "lexec_preflight": "lexec",
        "lexec_node_review": "lexec",
        "lexec_shortfall": "lexec",
        "lexec_final_batch": "lexec",
    }.get(stage)


def prompt_contract_metadata(document):
    return {
        "prompt_contract": document["prompt_contract"],
        "template_version": document["template_version"],
        "projection_version": document["projection_version"],
        "alias_contract": document["alias_contract"],
        "tool_contract": document["tool_contract"],
        "template_sha256": digest({
            k: document[k] for k in (
                "prompt_contract", "template_version", "system", "read",
                "decide_fixed", "decide_lookup", "correct", "round_policy",
                "branch", "branch_nll_entropy", "branch_historical",
                "allocation", "lexec", "leval", "revision", "after_training")}),
    }


@lru_cache(maxsize=4)
def _load_bundled_resource(path_key):
    path = Path(path_key)
    raw = path.read_bytes()
    try:
        document = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise KnowledgeFormsError("Bundled teacher prompt resource is not valid JSON") from exc
    validated = validate_prompt_document(document)
    return {
        "version": validated["version"],
        "source": "bundled_src_resource",
        "file": str(path),
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "content_sha256": digest(validated),
        "document": validated,
    }


def load_knowledge_forms(path=None):
    """Load the verified bundled English resource; runtime never reads runs/."""
    target = PROMPT_RESOURCE if path is None else Path(path)
    if path is None:
        expected_root = (Path(__file__).resolve().parents[1] / "resources").resolve()
        if expected_root != target.resolve().parent:
            raise KnowledgeFormsError("Runtime resource path is not the bundled resource")
    return copy.deepcopy(_load_bundled_resource(str(target.resolve())))


def knowledge_forms_metadata():
    resource = load_knowledge_forms()
    return {
        "version": resource["version"],
        "file_sha256": resource["file_sha256"],
        "content_sha256": resource["content_sha256"],
        "source": resource["source"],
    }


# ---- Explicit guided-forms configuration ------------------------------------

def _normalize_protocol_name(value):
    if value in (None, ""):
        return None
    if value in (GUIDED_FORMS_PROTOCOL, KNOWLEDGE_FORMS_VERSION, "knowledge-forms-v1"):
        return GUIDED_FORMS_PROTOCOL
    if value in ("guided-read-decide-v1", "legacy-guided"):
        return "guided-read-decide-v1"
    raise GuidedFormsConfigError("Unknown guided protocol: " + str(value))


def _validate_guided_block(block, *, source="guided_forms"):
    if block is None:
        return None
    if not isinstance(block, dict):
        raise GuidedFormsConfigError(source + " must be an object")
    allowed = {"enabled", "protocol", "knowledge_forms_version", "policy",
               "resource_sha256", "require_prompt_resource", "domain",
               "resource_metadata"}
    unknown = sorted(set(block) - allowed)
    if unknown:
        raise GuidedFormsConfigError(source + " has unknown fields: " + str(unknown))
    if type(block.get("enabled")) is not bool:
        raise GuidedFormsConfigError(source + ".enabled must be boolean")
    if not block["enabled"]:
        if block.get("protocol") not in (None, "guided-read-decide-v1") or \
                block.get("knowledge_forms_version") not in (None, ""):
            raise GuidedFormsConfigError(
                source + " cannot declare a new protocol or knowledge_forms version while disabled")
        return {"enabled": False}
    protocol = _normalize_protocol_name(block.get("protocol", KNOWLEDGE_FORMS_VERSION))
    if protocol != GUIDED_FORMS_PROTOCOL:
        raise GuidedFormsConfigError(source + " enabled path requires the new guided forms protocol")
    version = block.get("knowledge_forms_version", KNOWLEDGE_FORMS_VERSION)
    if version != KNOWLEDGE_FORMS_VERSION:
        raise GuidedFormsConfigError(source + " declares an unsupported knowledge_forms version")
    metadata = knowledge_forms_metadata()
    expected_sha = block.get("resource_sha256")
    if expected_sha is not None and expected_sha != metadata["file_sha256"]:
        raise GuidedFormsConfigError(source + " resource_sha256 differs from bundled resource")
    policy = block.get("policy")
    if policy is not None:
        from .guided_steps import normalize_guided_policy
        try:
            policy = normalize_guided_policy(policy)
        except ValueError as exc:
            raise GuidedFormsConfigError(str(exc)) from exc
    domain = block.get("domain")
    if domain is not None:
        try:
            domain = resolve_domain(bundle_domain=domain)
        except KnowledgeFormsError as exc:
            raise GuidedFormsConfigError(str(exc)) from exc
    return {
        "enabled": True,
        "protocol": GUIDED_FORMS_PROTOCOL,
        "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
        "policy": policy,
        "domain": domain,
        "resource": metadata,
        "resource_metadata": metadata,
    }


def guided_block_from_config(config_or_bundle):
    if not isinstance(config_or_bundle, dict):
        return None
    block = config_or_bundle.get("guided_forms")
    if block is None and "interaction_protocol" in config_or_bundle:
        protocol = _normalize_protocol_name(config_or_bundle.get("interaction_protocol"))
        if protocol == GUIDED_FORMS_PROTOCOL:
            block = {
                "enabled": config_or_bundle.get("guided_forms_enabled"),
                "protocol": config_or_bundle.get("interaction_protocol"),
                "knowledge_forms_version": config_or_bundle.get(
                    "knowledge_forms_version", KNOWLEDGE_FORMS_VERSION),
                "policy": config_or_bundle.get("guided_policy"),
            }
    if block is None:
        return None
    normalized = _validate_guided_block(block, source="guided_forms")
    if normalized and normalized.get("enabled") and normalized.get("resource"):
        normalized.pop("resource", None)
        normalized["resource_metadata"] = knowledge_forms_metadata()
    return normalized


def normalize_guided_forms_config(value, *, source="guided_forms"):
    """Validate explicit constructor configuration (bundle/config/env)."""
    if value is None:
        return None
    if isinstance(value, bool):
        if value is False:
            return None
        return {"enabled": True, "protocol": GUIDED_FORMS_PROTOCOL,
                "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
                "policy": None}
    if isinstance(value, str):
        if _normalize_protocol_name(value) != GUIDED_FORMS_PROTOCOL:
            if value in ("guided-read-decide-v1", "legacy-guided"):
                return None
            raise GuidedFormsConfigError("Unknown guided forms config: " + str(value))
        return {"enabled": True, "protocol": GUIDED_FORMS_PROTOCOL,
                "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
                "policy": None}
    if not isinstance(value, dict):
        raise GuidedFormsConfigError(source + " must be object, bool, string or null")
    normalized = _validate_guided_block(value, source=source)
    if normalized is None or not normalized.get("enabled"):
        return None
    normalized.pop("resource", None)
    normalized["resource_metadata"] = knowledge_forms_metadata()
    return normalized


def resolve_guided_config_for_work(work, *, explicit_config=None, environ=None,
                                   bundle_config=None):
    """Resolve fail-closed enabled state for one stage work item.

    New-protocol work requires an explicit new-protocol setting from the
    constructor, bundle/config or SELF_CURATE_GUIDED_FORMS=1.  It never falls
    back to legacy guided or unguided execution when SELF_CURATE_GUIDED_STEPS
    is absent.
    """
    import os
    env = os.environ if environ is None else environ
    declared_protocol = _normalize_protocol_name(work.get("interaction_protocol"))
    declared_version = work.get("knowledge_forms_version")
    declared_forms = (declared_protocol == GUIDED_FORMS_PROTOCOL
                      or declared_version == KNOWLEDGE_FORMS_VERSION
                      or _normalize_protocol_name(work.get("guided_protocol")) == GUIDED_FORMS_PROTOCOL)
    explicit = normalize_guided_forms_config(explicit_config, source="constructor guided_forms")
    if explicit is None and bundle_config is not None:
        explicit = guided_block_from_config(bundle_config)
    env_enabled = env.get("SELF_CURATE_GUIDED_FORMS") == "1"
    if env_enabled and explicit is None:
        explicit = {"enabled": True, "protocol": GUIDED_FORMS_PROTOCOL,
                    "knowledge_forms_version": KNOWLEDGE_FORMS_VERSION,
                    "policy": None}
    if declared_forms:
        if declared_version not in (None, KNOWLEDGE_FORMS_VERSION):
            raise GuidedFormsConfigError("Work declares an unsupported knowledge_forms version")
        if declared_protocol not in (None, GUIDED_FORMS_PROTOCOL):
            raise GuidedFormsConfigError("Work interaction_protocol conflicts with knowledge_forms work")
        if explicit is None:
            raise GuidedFormsConfigError(
                "New knowledge_forms work requires explicit guided_forms configuration "
                "or SELF_CURATE_GUIDED_FORMS=1; refusing silent fallback to legacy/unguided logic")
        return explicit
    if explicit is not None:
        if declared_protocol not in (None, GUIDED_FORMS_PROTOCOL):
            raise GuidedFormsConfigError(
                "Configured guided forms conflicts with declared work protocol " + str(declared_protocol))
        return explicit
    if declared_protocol == "guided-read-decide-v1":
        return None
    if env.get("SELF_CURATE_GUIDED_STEPS") == "1":
        return None
    return None


# ---- Domain, skill and metric knowledge -------------------------------------

def _load_source_registry():
    candidate = Path(__file__).resolve().parents[3] / "configs" / "ordinary" / "skills.json"
    if not candidate.is_file():
        return None, None
    raw = candidate.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise KnowledgeFormsError("Source skill registry is unreadable") from exc
    if data.get("version") != "ordinary-skills-v2":
        raise KnowledgeFormsError("Source skill registry version mismatch")
    if data.get("domains") != REGISTRY_DOMAINS:
        raise KnowledgeFormsError(
            "Bundled skill taxonomy differs from configs/ordinary/skills.json; update explicitly")
    return data, hashlib.sha256(raw).hexdigest()


def resolve_domain(*, config_domain=None, pool_domain=None, bundle_domain=None,
                   registry_domain=None):
    """Resolve one canonical domain from frozen config/pool/bundle identities."""
    seen = []
    for label, value in (("config", config_domain), ("pool", pool_domain),
                         ("bundle", bundle_domain), ("registry", registry_domain)):
        if value in (None, ""):
            continue
        if not isinstance(value, str):
            raise KnowledgeFormsError(f"Domain identity from {label} must be text")
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        canonical = DOMAIN_ALIASES.get(key)
        if canonical is None:
            raise KnowledgeFormsError(
                f"Unknown domain identity from {label}: {value!r}; expected coding/math/IF alias")
        seen.append((label, canonical, value))
    if not seen:
        raise KnowledgeFormsError("A frozen domain identity is required; no domain was supplied")
    canonicals = {item[1] for item in seen}
    if len(canonicals) != 1:
        raise KnowledgeFormsError(
            "Domain identities disagree: " + ", ".join(f"{a}={b!r}->{c}" for a, b, c in seen))
    return seen[0][1]


def resolve_skill_semantics(domain, skill_catalog, *, fixture_map=None,
                            synthetic_fixture=False):
    """Return explicit semantics for the complete active skill set."""
    canonical = resolve_domain(registry_domain=domain)
    if not isinstance(skill_catalog, (list, tuple)) or not skill_catalog:
        raise KnowledgeFormsError("Skill catalog must be a nonempty list")
    if any(not isinstance(s, str) or not s for s in skill_catalog):
        raise KnowledgeFormsError("Skill catalog entries must be nonempty strings")
    if len(set(skill_catalog)) != len(skill_catalog):
        raise KnowledgeFormsError("Skill catalog contains duplicates")
    registry = REGISTRY_DOMAINS[canonical]
    fixture = {}
    if fixture_map is not None:
        if not synthetic_fixture:
            raise KnowledgeFormsError(
                "Synthetic fixture skill semantics require explicit synthetic_fixture=true")
        if not isinstance(fixture_map, dict):
            raise KnowledgeFormsError("fixture skill semantics must be an object")
        for skill, value in fixture_map.items():
            if not isinstance(skill, str) or not skill or not isinstance(value, dict):
                raise KnowledgeFormsError("Fixture skill semantics entries are malformed")
            row = {}
            for field in ("focus", "common_confusion", "verifiable_evidence", "risk"):
                text = value.get(field)
                if not isinstance(text, str) or not text.strip():
                    raise KnowledgeFormsError(
                        f"Fixture skill semantics for {skill} lacks {field}")
                row[field] = text.strip()
            if set(value) - set(row):
                raise KnowledgeFormsError(
                    f"Fixture skill semantics for {skill} has unexpected fields")
            fixture[skill] = row
    unknown = []
    wrong_domain = []
    result = {}
    for skill in skill_catalog:
        if skill in registry:
            row = dict(SKILL_SEMANTICS[skill])
            row.update(label=registry[skill], skill=skill, domain=canonical,
                       source="registry_explicit_mapping", synthetic=False)
            result[skill] = row
        elif skill in fixture:
            row = dict(fixture[skill])
            row.update(label=skill, skill=skill, domain=canonical,
                       source="explicit_synthetic_fixture_mapping", synthetic=True)
            result[skill] = row
        else:
            other = [d for d, entries in REGISTRY_DOMAINS.items()
                     if d != canonical and skill in entries]
            if other:
                wrong_domain.append(skill)
            else:
                unknown.append(skill)
    if wrong_domain:
        raise KnowledgeFormsError(
            f"Skill catalog contains skills from another domain {canonical}: {sorted(wrong_domain)}")
    if unknown:
        raise KnowledgeFormsError(
            f"Skill catalog contains unknown skills without explicit fixture mapping: {sorted(unknown)}")
    return {
        "domain": canonical,
        "domain_aliases": dict(DOMAIN_ALIASES),
        "registry_version": "ordinary-skills-v2",
        "domain_catalog": sorted(registry),
        "active_skills": list(skill_catalog),
        "skills": result,
    }


def metric_cards(*, observed_pairs=()):
    """Return accurate metric contract cards; joint only with same-scope pair."""
    cards = {
        "nll": dict(METRIC_CONTRACTS["nll"]),
        "entropy": dict(METRIC_CONTRACTS["entropy"]),
        "length": dict(METRIC_CONTRACTS["length"]),
        "freshness": dict(METRIC_CONTRACTS["freshness"]),
        "nice": dict(METRIC_CONTRACTS["nice"]),
        "nice_available": False,
    }
    if observed_pairs:
        cards["joint"] = dict(METRIC_CONTRACTS["joint"])
    return cards


# ---- Small helpers used by menus, compilers and validators ------------------

def _row_freshness(row):
    valid = int(row.get("n_valid") or 0)
    stale = int(row.get("n_stale") or 0)
    n_fresh = row.get("n_fresh")
    if type(n_fresh) is not int:
        n_fresh = max(0, valid - stale)
    freshness = row.get("freshness")
    if not isinstance(freshness, str):
        freshness = ("missing" if valid == 0 else "fresh" if stale == 0
                     else "historical_only" if stale == valid else "mixed")
    return {"n_fresh": n_fresh, "freshness": freshness}


def _summary_freshness(summary):
    if not isinstance(summary, dict):
        return None
    if isinstance(summary.get("freshness"), str):
        return summary["freshness"]
    rows = [row for row in summary.get("rows") or ()
            if isinstance(row, dict) and int(row.get("n_valid") or 0) > 0]
    if not rows:
        return "missing"
    derived = [_row_freshness(row)["freshness"] for row in rows]
    if all(item == "fresh" for item in derived):
        return "fresh"
    if all(item == "historical_only" for item in derived):
        return "historical_only"
    return "mixed"


def _is_number(value):
    return (type(value) in (int, float) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _is_int(value):
    return type(value) is int and not isinstance(value, bool)


def _need_dict(value, path):
    if not isinstance(value, dict):
        raise FormValidationError("value must be an object", path=path, expected="object",
                                  actual=type(value).__name__, code="WRONG_TYPE")
    return value


def _exact_fields(value, required, optional, path):
    missing = sorted(set(required) - set(value))
    extra = sorted(set(value) - set(required) - set(optional))
    if missing:
        raise FormValidationError("missing required field(s)", path=path,
                                  expected="required " + str(sorted(required)),
                                  actual="missing " + str(missing), code="MISSING_FIELD")
    if extra:
        raise FormValidationError("unexpected field(s)", path=path,
                                  expected="only " + str(sorted(set(required) | set(optional))),
                                  actual="extra " + str(extra), code="EXTRA_FIELD")


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        raise FormValidationError("must be a nonempty string", path=path,
                                  expected="nonempty string", actual=value, code="TYPE_OR_EMPTY")
    return value


def _enum(value, choices, path):
    if value not in choices:
        raise FormValidationError("value is not an allowed choice", path=path,
                                  expected="one of " + str(list(choices)),
                                  actual=value, code="ENUM")
    return value


def _string_list(value, path, *, allow_empty=True):
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        raise FormValidationError("must be an array of nonempty strings", path=path,
                                  expected="array[string]", actual=value, code="TYPE")
    if len(set(value)) != len(value):
        raise FormValidationError("contains duplicates", path=path,
                                  expected="unique strings", actual=value, code="DUPLICATE")
    if not allow_empty and not value:
        raise FormValidationError("must not be empty", path=path,
                                  expected="nonempty array", actual=value, code="EMPTY")
    return list(value)


def _range_value(value, path, *, integral=False, maximum=None, minimum=None):
    if not isinstance(value, list) or len(value) != 2:
        raise FormValidationError("range must be [minimum, maximum]", path=path,
                                  expected="array of 2 bounds", actual=value, code="RANGE")
    bounds = []
    for index, item in enumerate(value):
        if item is None:
            bounds.append(None)
            continue
        if integral:
            if not _is_int(item):
                raise FormValidationError("integral bound required", path=f"{path}[{index}]",
                                          expected="integer or null", actual=item,
                                          code="WRONG_TYPE")
        else:
            if not _is_number(item):
                raise FormValidationError("finite numeric bound required",
                                          path=f"{path}[{index}]",
                                          expected="finite number or null", actual=item,
                                          code="WRONG_TYPE")
        if minimum is not None and item < minimum:
            raise FormValidationError("bound below allowed minimum",
                                      path=f"{path}[{index}]",
                                      expected=f">= {minimum}", actual=item, code="MINIMUM")
        if maximum is not None and item > maximum:
            raise FormValidationError("bound above allowed maximum",
                                      path=f"{path}[{index}]",
                                      expected=f"<= {maximum}", actual=item, code="MAXIMUM")
        bounds.append(item)
    if bounds[0] is None and bounds[1] is None:
        raise FormValidationError("range needs at least one bound", path=path,
                                  expected="at least one non-null bound", actual=value,
                                  code="EMPTY_RANGE")
    if bounds[0] is not None and bounds[1] is not None and bounds[0] > bounds[1]:
        raise FormValidationError("range bounds are reversed", path=path,
                                  expected="minimum <= maximum", actual=value,
                                  code="REVERSED_RANGE")
    return bounds


def _ref_alias_record(alias, *, authoritative_id, kind, supports, scope=None,
                      extra=None):
    record = {
        "alias": alias, "authoritative_id": authoritative_id, "kind": kind,
        "supports": sorted(set(supports)),
        "scope": copy.deepcopy(scope or {}),
    }
    if extra:
        record.update(extra)
    return record


def _alias_map(records):
    result = {}
    for index, row in enumerate(records):
        alias = row["alias"]
        if alias in result:
            raise KnowledgeFormsError("Duplicate short evidence alias: " + str(alias))
        result[alias] = copy.deepcopy(row)
    return result


def _short_text(value, limit=240):
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if len(text) > limit:
        return text[:limit - 3].rstrip() + "..."
    return text


def _no_trace_text(value, limit=240):
    """Conservative free-text projection for no_trace variants."""
    text = _short_text(value, limit=limit)
    if text is None:
        return None
    text = re.sub(r"(?:[A-Za-z]:\\|(?:^|[\s(])/(?:[^\s,;]+/)+)[^\s,;'\"]*",
                  "[redacted-path]", text)
    text = re.sub(r"\b(?:evi|art|train|dev|test|row|batch|run|sample)-[A-Za-z0-9._:-]+\b",
                  "[redacted-id]", text, flags=re.IGNORECASE)
    text = re.sub(r"\b[0-9a-fA-F]{8,}\b", "[redacted-hash]", text)
    text = re.sub(r"\b[A-Za-z0-9_]*\d[A-Za-z0-9_]*\b", "[redacted-id]", text)
    return text


def _round_best_card(best):
    from self_curate.analysis.evidence import project_round_best
    return project_round_best(best)


def _revision_memory_card(comparison, *, trace_enabled):
    """Light typed history: observed phenomenon and actual revision only."""
    comparison = comparison if isinstance(comparison, dict) else {}
    phenomenon = {key: copy.deepcopy(comparison[key]) for key in (
        "status", "current_attempt", "macro_before", "macro_after", "macro_delta")
        if key in comparison}
    phenomenon.setdefault("status", "unavailable")
    changed = comparison.get("changed_branches") or {}
    affected = set(changed)
    phenomenon["skills"] = {skill: {key: copy.deepcopy(row[key]) for key in (
        "mean_delta", "n_before", "n_after") if key in row}
        for skill, row in (comparison.get("skills") or {}).items()
        if skill in affected and isinstance(row, dict)}
    revision = {"changes": []}
    details = comparison.get("parameter_changes")
    if isinstance(details, list):
        revision["changes"] = copy.deepcopy(details)
        revision["detail_status"] = "program_diff"
    else:
        revision["detail_status"] = "parameter_values_unavailable"
        for skill, row in changed.items():
            if isinstance(row, dict):
                revision["changes"].append({"skill": skill, **{key: copy.deepcopy(row[key])
                    for key in ("changed_parameters", "share_before", "share_after") if key in row}})
    if trace_enabled:
        for key in ("past_review","execution_issues"):
            if comparison.get(key):
                phenomenon[key] = copy.deepcopy(comparison[key])
    return {"previous_attempt": comparison.get("previous_attempt"),
            "phenomenon": phenomenon, "revision": revision}


def leval_history_cards(memory, comparison, *, trace_enabled, latest_only=False):
    """Project verified transitions only. Never copy previous role prose or sample IDs."""
    cards = []
    for row in (memory[-1:] if latest_only else memory):
        card = _revision_memory_card(row, trace_enabled=trace_enabled)
        changes = card["revision"]["changes"]
        if not trace_enabled:
            card["revision"] = {"changed_skills": sorted(row.get("changed_branches") or {})}
        elif len(changes) > 4:
            card["revision"].update(changes=changes[:4], omitted_changes=len(changes)-4)
        if row.get("status") != "observed":
            card["revision"] = {"detail_status": "no_verified_pair"}
        if (comparison and comparison.get("status") == "observed"
                and row["previous_attempt"] == comparison["previous_attempt"]):
            if row.get("status") != "observed" or row["macro_delta"] != comparison["macro_delta"]:
                raise KnowledgeFormsError("Leval revision comparison disagrees with committed history")
            for skill, stat in card["phenomenon"]["skills"].items():
                detail = comparison["skills"][skill]
                stat.update({k:detail[k] for k in ("cutoff", "low_rate_before", "low_rate_after")
                             if k in detail})
            if trace_enabled and comparison.get("sample_turnover"):
                card["phenomenon"]["turnover"] = {k:comparison["sample_turnover"][k]
                    for k in ("retained", "entered", "exited", "same_order")}
        cards.append(card)
    return cards


def _contrast_card(feedback, aliases, *, report=None, actions=None):
    if "route_contrasts" not in feedback:
        return None
    rows = []
    cited = {r.get("evidence_id") for r in (report or {}).get("observations", ())
             if isinstance(r, dict)}
    for item in feedback["route_contrasts"]:
        ref = aliases.get(item["route_id"])
        if not ref:
            continue
        card = {k:v for k,v in item.items() if k != "route_id"}
        card["evidence_alias"] = ref
        if actions is not None:
            card["cited_by_leval"] = item["route_id"] in cited
            targets = {node for node,op in item["candidates"]}
            card["matching_choices"] = [key for key,a in actions.items()
                if a.get("source_node") in targets and a.get("skill")==item["scored_skill"]]
        rows.append(card)
    return {"ref":"C1", "kind":"selected_route_contrasts", "citable_as_finding":False,
            "value":rows, "note":"Top 3 by excess low count vs skill baseline. [low,total] "
            "on route vs all other routes of that scored skill. gap_pp = difference in percentage points. "
            "Inclusive bottom quartile, ties included. Both groups need >=5. Empty means no supported "
            "visible contrast. Operators on one path co-occur. Excluded samples are unscored."}


def _revision_opinion_view(opinions, aliases, skills):
    """Representative opinions only; numeric facts and their citations are separate."""
    sections = ("observations", "hypotheses", "recommended_changes", "unresolved")
    if len(json.dumps(opinions, ensure_ascii=False)) <= 8000:
        return opinions
    result = dict(opinions)
    counts = {}
    for section in sections:
        rows, visible, covered = opinions[section], [], set()
        for row in rows:
            refs = ([row.get("evidence_alias")] + list(row.get("supporting_aliases") or ())
                    if isinstance(row, dict) else [])
            supports = {skill for ref in refs for skill in
                        (aliases.get(ref) or {}).get("supports", ()) if skill in skills}
            groups = supports or {"unbound_opinion"}
            if groups - covered:
                visible.append(row)
                covered.update(groups)
        result[section] = visible
        counts[section] = {"source_count": len(rows), "visible_count": len(visible)}
    result["projection"] = {
        "rule": "first_opinion_per_supported_skill_and_category_plus_first_unbound",
        "counts": counts, "complete": False,
        "full_report_preserved_by_coordinator": True,
        "note": "Representative hypotheses only; omitted opinions are not absent or disproved."}
    return result


def _public_alias_record(record):
    """Short display projection of a form alias; authority stays program-side."""
    public = {
        "kind": record.get("kind"),
        "supports": list(record.get("supports") or ()),
    }
    for key in ("scope", "summary", "label", "statement_type", "skill"):
        value = record.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            if value is not None:
                public[key] = value
        elif isinstance(value, dict) and key == "scope":
            public[key] = {k: v for k, v in value.items()
                           if isinstance(v, (str, int, float, bool)) or v is None}
    # Numeric finding payloads live once in verified_facts; aliases carry only
    # the short identity/support metadata needed to choose a reference.  The
    # authoritative alias -> finding mapping stays program-side and is bound by
    # ref_alias_authority_hash.
    finding = record.get("finding")
    if isinstance(finding, dict):
        for key in ("statement_type", "skill"):
            if key not in public and isinstance(finding.get(key), str):
                public[key] = finding[key]
        if "supports" not in public and isinstance(finding.get("supports"), list):
            public["supports"] = list(finding["supports"])
    return public


def _public_alias_map(aliases):
    return {alias: _public_alias_record(record)
            for alias, record in sorted((aliases or {}).items())}


def _alias_authority_hash(aliases):
    """Bind short aliases to the authoritative mapping without serializing it."""
    body = {}
    for alias in sorted((aliases or {}).keys()):
        record = aliases[alias]
        body[alias] = {
            "authoritative_id": record.get("authoritative_id"),
            "kind": record.get("kind"),
            "supports": list(record.get("supports") or ()),
            "scope": record.get("scope"),
        }
    return digest(body)


def _find_observation(receipts, tool):
    found = []
    for receipt in receipts or ():
        if not isinstance(receipt, dict):
            continue
        if receipt.get("tool") == tool and isinstance(receipt.get("observation"), dict):
            found.append(receipt["observation"])
    return found[-1] if found else None


def _summary_rows_from(receipts):
    observation = _find_observation(receipts, "skill_distribution_summary")
    if not isinstance(observation, dict):
        return None
    if observation.get("status") != "ok" or observation.get("schema") != "skill-distribution-summary-v1":
        return None
    rows = observation.get("rows")
    if not isinstance(rows, list):
        return None
    return observation


def _summary_observation_available(work):
    embedded = work.get("skill_distribution")
    if isinstance(embedded, dict) and embedded.get("schema") == "skill-distribution-summary-v1" \
            and isinstance(embedded.get("rows"), list):
        return embedded
    return None


# ---- Form substeps -----------------------------------------------------------

def stage_substeps(work, stage, accepted=None):
    if stage == "round_policy":
        steps = [{"step_id": "policy_selection", "form_id": "round_policy.selection",
                  "kind": "policy_selection", "index": 0}]
        record = (accepted or {}).get("policy_selection")
        if record:
            if not isinstance(record, dict) or not isinstance(record.get("raw_answer"), dict):
                raise KnowledgeFormsError("Saved policy selection record is malformed")
            raw = record.get("raw_answer") or {}
            skills = _string_list(raw.get("skills"), "policy_selection.skills", allow_empty=False)
            if not set(skills) <= set(work.get("skill_catalog") or ()):
                raise KnowledgeFormsError("Saved policy selection contains foreign skills")
            steps.extend({"step_id": f"policy_intent:{i}:{skill}",
                          "form_id": "round_policy.intent", "kind": "policy_intent",
                          "skill": skill, "index": i + 1} for i, skill in enumerate(skills))
        return steps
    if stage == "initial_program":
        main_skills = list(work.get("main_skills") or (work.get("round_policy") or {}).get("main_skills") or ())
        if not main_skills:
            raise KnowledgeFormsError("initial_program work lacks approved main_skills")
        steps = []
        for index, skill in enumerate(main_skills):
            steps.append({"step_id": f"branch:{index}:{skill}",
                          "form_id": "initial_program.branch",
                          "kind": "branch", "skill": skill, "index": index})
        if len(main_skills) > 1:
            steps.append({"step_id": "allocation", "form_id": "initial_program.allocation",
                          "kind": "allocation", "index": len(steps)})
        return steps
    if stage == "inner_revision":
        return [
            {"step_id": "revision_choice", "form_id": "inner_revision.choice",
             "kind": "revision_choice", "index": 0},
            {"step_id": "revision_parameters", "form_id": "inner_revision.parameters",
             "kind": "revision_parameters", "index": 1},
        ]
    if stage == "after_training":
        return [{"step_id": "after_training", "form_id": "after_training",
                 "kind": "after_training", "index": 0}]
    return [{"step_id": stage, "form_id": stage, "kind": "stage", "index": 0}]


def active_skills_for(work, stage):
    if stage == "round_policy":
        return list(work.get("skill_catalog") or ())
    if stage == "initial_program":
        return list(work.get("main_skills") or (work.get("round_policy") or {}).get("main_skills") or ())
    if stage == "inner_revision":
        if work.get("main_skills"):
            return list(work["main_skills"])
        parent = parse_program(work["parent_program"])
        return [s for n in parent.nodes if n.op == "SkillSelect" for s in n.params.get("skills", ())]
    return list(work.get("skill_catalog") or ())


def distribution_request(work, stage):
    skills = active_skills_for(work, stage)
    request = {
        "skill_ids": skills,
        "include_quantiles": True,
        "include_sources": True,
        "include_specs": True,
    }
    refs = work.get("inputs") or {}
    for key in ("snapshot_ref", "distribution_ref"):
        value = refs.get(key)
        if isinstance(value, dict):
            value = value.get("artifact_id") or value.get("id")
        if isinstance(value, str) and value:
            request["snapshot_ref"] = value
            break
    # Bound local pagination: at most 8 pages, each page kept under the
    # existing tool result bound.  The coordinator's read loop merges pages.
    row_count = max(1, len(skills) * 4)
    request["limit"] = max(1, min(5, math.ceil(row_count / 8)))
    return request


def form_read_steps(work, stage, observations, available_tools):
    """Return pending mandatory READ steps for the new protocol.

    Legacy stages reuse the existing read plan unchanged.  The three Lopt
    stages avoid requiring unrelated metric_coverage/operator_catalog reads
    in DECIDE: exact operator options are delivered dynamically from the one
    registry, while the checked distribution summary is a bounded READ.
    """
    from .guided_steps import _read_steps
    steps = []
    if stage in ("round_policy", "initial_program", "inner_revision"):
        if stage == "round_policy":
            steps.extend(_read_steps(stage, work, observations))
        elif stage == "initial_program":
            base = work.get("base_program")
            if not isinstance(base, dict) or not isinstance(base.get("nodes"), list) or not base["nodes"]:
                from .guided_steps import GuidedRequirementError
                raise GuidedRequirementError(
                    stage, "base_program must be a nonempty scaffold object with nodes",
                    missing=["base_program"])
            try:
                parse_program(base)
            except Exception as exc:
                from .guided_steps import GuidedRequirementError
                raise GuidedRequirementError(
                    stage, "base_program is invalid: " + str(exc),
                    invalid=["base_program"]) from exc
            if not work.get("policy_hash") or not work.get("feedback_id"):
                from .guided_steps import GuidedRequirementError
                raise GuidedRequirementError(
                    stage, "initial_program requires policy_hash and feedback_id",
                    missing=[k for k in ("policy_hash", "feedback_id") if not work.get(k)])
        else:
            steps.extend(_read_steps(stage, work, observations))
            from .lopt_tasks import revision_evidence_index
            try:
                revision_evidence_index(work)
            except ValueError as exc:
                from .guided_steps import GuidedRequirementError
                raise GuidedRequirementError(stage, str(exc),
                    invalid=["finding_observation_index"]) from exc
        if ("skill_distribution_summary" in (available_tools or ())
                and _summary_rows_from(observations) is None
                and _summary_observation_available(work) is None or
                ("skill_distribution_summary" in (available_tools or ())
                 and _summary_rows_from(observations) is None)):
            request = distribution_request(work, stage)
            from .guided_steps import _verified_entries
            if not _verified_entries(observations, "skill_distribution_summary", request):
                steps.append({
                    "tool": "skill_distribution_summary", "request": request,
                    "meaning": ("checked read-only current-pool distribution summary: "
                                "eligible N, valid, missing, stale source/unit and "
                                "deterministic quantiles per skill/scope/metric"),
                    "complete": True,
                })
        return steps
    return _read_steps(stage, work, observations)


# ---- Dynamic menus, facts, cards and compilers --------------------------------

class KnowledgeFormCompiler:
    """One dynamic form registry for cards, schemas, compilers and validators."""

    def __init__(
        self,
        work,
        stage,
        *,
        tools=(),
        receipts=(),
        substeps_done=None,
        preview_service=None,
        remaining_operator_lookups=0,
    ):
        self.work = copy.deepcopy(work)
        self.stage = stage
        self.tools = list(tools)
        self.receipts = list(receipts)
        self.substeps_done = dict(substeps_done or {})
        self.preview_service = preview_service
        self.remaining_operator_lookups = int(remaining_operator_lookups or 0)
        self.resource = load_knowledge_forms()
        self.doc = self.resource["document"]
        self.substeps = stage_substeps(self.work, stage, self.substeps_done)
        self.domain_info = self._domain_info()
        self.summary = self._summary()
        self.cards = {}
        self.menus = {}
        self.aliases = {}
        self._last_schema = None

    # -- shared knowledge -------------------------------------------------
    def _domain_info(self):
        work = self.work
        config_domain = work.get("domain")
        if config_domain is None and isinstance(work.get("config"), dict):
            domains = work["config"].get("domains") or ()
            if isinstance(domains, list) and len(domains) == 1:
                config_domain = domains[0]
        pool_domain = work.get("pool_domain")
        bundle_domain = work.get("bundle_domain")
        if config_domain is None and pool_domain is None and bundle_domain is None:
            raise KnowledgeFormsError(
                "New form work must bind a frozen domain identity (work.domain/pool_domain/bundle_domain)")
        canonical = resolve_domain(config_domain=config_domain, pool_domain=pool_domain,
                                   bundle_domain=bundle_domain)
        fixtures = work.get("fixture_skill_semantics")
        synthetic_fixture = bool(work.get("synthetic_fixture") or
                                 work.get("test_profile") or work.get("synthetic"))
        skills = active_skills_for(work, self.stage)
        if not skills:
            skills = list(work.get("skill_catalog") or ())
        if not skills and self.stage not in ("round_policy", "initial_program", "inner_revision"):
            return {
                "domain": canonical,
                "domain_aliases": dict(DOMAIN_ALIASES),
                "registry_version": "ordinary-skills-v2",
                "domain_catalog": sorted(REGISTRY_DOMAINS[canonical]),
                "active_skills": [],
                "skills": {},
                "domain_card": self.doc["domain"][canonical],
                "resource_version": self.resource["version"],
                "resource_content_sha256": self.resource["content_sha256"],
            }
        semantics = resolve_skill_semantics(
            canonical, skills, fixture_map=fixtures, synthetic_fixture=synthetic_fixture)
        semantics["domain_card"] = self.doc["domain"][canonical]
        semantics["resource_version"] = self.resource["version"]
        semantics["resource_content_sha256"] = self.resource["content_sha256"]
        return semantics

    def _summary(self):
        observation = _summary_rows_from(self.receipts)
        if observation is not None:
            return observation
        embedded = _summary_observation_available(self.work)
        if embedded is not None:
            from .skill_distribution import validate_skill_distribution_result
            try:
                validate_skill_distribution_result(embedded)
            except ValueError as exc:
                raise KnowledgeFormsError(
                    "Bound skill distribution summary is invalid: " + str(exc)) from exc
            return embedded
        return None

    def _require_skill(self, skill):
        if skill not in self.domain_info["active_skills"]:
            raise KnowledgeFormsError("Skill is outside the active frozen skill set: " + str(skill))

    def _skill_facts(self, skill):
        semantics = self.domain_info["skills"][skill]
        domain = self.domain_info["domain"]
        if self.summary is None:
            return [], {"reason": "NO_BOUND_DISTRIBUTION_SUMMARY",
                        "note": self.doc["forms"]["unavailable"]}, {}
        scope = self.work.get("scope") if isinstance(self.work.get("scope"), dict) else {}
        if self.summary.get("current_model_hash") and scope.get("model_hash"):
            if self.summary["current_model_hash"] != scope["model_hash"]:
                raise KnowledgeFormsError(
                    "Distribution summary is bound to another current model hash; "
                    "refusing wrong old source")
        scope_round = scope.get("round")
        if scope_round is not None and self.summary.get("round") != scope_round:
            raise KnowledgeFormsError(
                "Distribution summary round differs from current scope; refusing wrong old source")
        rows = [row for row in self.summary.get("rows") or () if row.get("skill") == skill]
        if not rows:
            return [], {"reason": "NO_ROWS_FOR_SKILL",
                        "note": self.doc["forms"]["unavailable"]}, {}
        coverage = []
        quantiles = []
        for row in rows:
            coverage.append({
                "metric": row.get("metric"), "scope": row.get("scope"),
                "unit": row.get("unit"), "n_total": row.get("n_total"),
                "n_valid": row.get("n_valid"), "n_missing": row.get("n_missing"),
                "n_stale": row.get("n_stale"),
                **_row_freshness(row),
                "stale_share": row.get("stale_share"),
                "availability": row.get("availability"), "reason": row.get("reason"),
                "source_ids": row.get("source_ids"),
            })
            if row.get("quantiles") is not None:
                quantiles.append({
                    "metric": row.get("metric"), "scope": row.get("scope"),
                    "unit": row.get("unit"), "quantiles": row.get("quantiles"),
                    "ties": row.get("ties"), "n_valid": row.get("n_valid"),
                    "n_stale": row.get("n_stale"),
                    **_row_freshness(row),
                    "min": row.get("min"),
                    "max": row.get("max"), "source_ids": row.get("source_ids"),
                    "sources": row.get("sources"),
                    "signal_spec_hash": row.get("signal_spec_hash"),
                    "reduction": row.get("reduction"), "log_base": row.get("log_base"),
                    "availability": row.get("availability"),
                    "freshness_rule": self.summary.get("freshness_rule"),
                })
        bindings = {
            "snapshot_ref": self.summary.get("snapshot_ref"),
            "snapshot_hash": self.summary.get("snapshot_hash"),
            "current_model_hash": self.summary.get("current_model_hash"),
            "round": self.summary.get("round"),
            "pool_hash": self.summary.get("pool_hash"),
            "freshness": _summary_freshness(self.summary),
            "quantile_method": self.summary.get("quantile_method"),
            "tie_definition": self.summary.get("tie_definition"),
            "small_sample_rule": self.summary.get("small_sample_rule"),
            "denominator_rule": self.summary.get("denominator_rule"),
            "freshness_rule": self.summary.get("freshness_rule"),
            "sources": self.summary.get("sources"),
            "summary_ref": self.summary.get("summary_ref"),
            "snapshot_binding": self.summary.get("binding"),
            "scope": "current legal eligible pool; assistant and skill_evidence are separate",
        }
        facts = []
        if any(row.get("n_valid") for row in rows):
            facts.append({
                "ref": "D1", "kind": "distribution_coverage",
                "skill": skill,
                "scope": bindings["scope"],
                "model_hash": bindings["current_model_hash"],
                "snapshot_hash": bindings["snapshot_hash"],
                "round": bindings["round"],
                "freshness": bindings["freshness"],
                "value": coverage,
                "binding": bindings,
            })
            if quantiles:
                facts.append({
                    "ref": "D2", "kind": "distribution_quantiles",
                    "skill": skill,
                    "scope": bindings["scope"],
                    "model_hash": bindings["current_model_hash"],
                    "snapshot_hash": bindings["snapshot_hash"],
                    "round": bindings["round"],
                    "freshness": bindings["freshness"],
                    "unit_rule": "per row; quantiles use the row's unit and reference population",
                    "quantile_method": bindings["quantile_method"],
                    "tie_definition": bindings["tie_definition"],
                    "value": quantiles,
                    "binding": bindings,
                })
        observed_pairs = self._paired_observed(skill)
        guidance = self._guidance(skill, observed_pairs=observed_pairs)
        unavailable = None if facts else {
            "kind": "unavailable", "reason": "NO_VALID_DISTRIBUTION_VALUES",
            "note": self.doc["forms"]["unavailable"],
            "checked_rows": coverage,
        }
        return facts, unavailable, bindings

    def _paired_observed(self, skill=None):
        """True only when both metrics have valid values on the same bound scope."""
        if not isinstance(self.summary, dict):
            return False
        rows = self.summary.get("rows") or []
        skills = [skill] if isinstance(skill, str) else list(
            self.domain_info.get("active_skills") or ())
        for candidate in skills:
            for scope in ("assistant", "skill_evidence"):
                selected = [row for row in rows if row.get("skill") == candidate
                            and row.get("scope") == scope and row.get("n_valid", 0) > 0]
                metrics = {row.get("metric") for row in selected}
                if {"nll", "entropy"} <= metrics:
                    model_hashes = {row.get("current_model_hash") or
                                    row.get("model_hash") for row in selected}
                    snapshots = {row.get("snapshot_hash") for row in selected}
                    if len(model_hashes) == 1 and len(snapshots) == 1:
                        return True
        return False

    def _nice_relevant(self):
        work = self.work
        metric = str(work.get("validation_metric") or "")
        catalog = work.get("metric_catalog") or ()
        return ("nice" in metric.lower() or work.get("inner_mode") == "nice"
                or any("nice" in str(value).lower() for value in catalog))

    def _guidance(self, skill=None, *, observed_pairs=False, operators=(),
                  include_nice=False, stage=None):
        cards = []
        stage = stage or self.stage
        cards.append(self.doc["domain"][self.domain_info["domain"]])
        if skill is not None:
            semantics = self.domain_info["skills"][skill]
            cards.append(
                f"Skill {skill} ({semantics['label']}): {semantics['focus']} "
                f"Common confusion: {semantics['common_confusion']} "
                f"Verifiable evidence: {semantics['verifiable_evidence']} "
                f"Risk: {semantics['risk']}"
            )
        op_set = {str(value) for value in operators if value}
        score_ops = bool(op_set & set(SCORE_OPERATORS))
        if score_ops or observed_pairs:
            cards.append(self.doc["metrics"]["nll_entropy"])
        if observed_pairs:
            cards.append(self.doc["metrics"]["joint"])
            cards.append(
                "The joint card is conditional teaching only: this form supplies "
                "marginal summaries, not paired per-position statistics; do not "
                "claim joint counts or paired patterns."
            )
        if "LengthSelect" in op_set:
            cards.append(self.doc["metrics"]["length"])
        if isinstance(self.summary, dict):
            cards.append(self.doc["metrics"]["freshness"])
        if include_nice or stage in LEVAL_STAGES or stage == "after_training" or self._nice_relevant():
            cards.append(self.doc["metrics"]["nice"])
        for op in sorted(op_set):
            meaning = self.doc.get("operators", {}).get(op)
            if meaning:
                cards.append(f"Operator {op}: {meaning}")
        return cards

    def _metric_guidance(self):
        return metric_cards(observed_pairs=())

    def _policy_context(self, skill=None, aliases=None):
        """Project approved round-policy intent into branch/allocation cards."""
        work = self.work
        policy = work.get("round_policy")
        if not isinstance(policy, dict) or not policy:
            return None
        policy_hash = (work.get("policy_hash") or policy.get("policy_hash")
                       or digest(policy))
        strategy = policy.get("strategy_intent")
        if not isinstance(strategy, dict) and isinstance(policy.get("intents"), list):
            strategy = {"intents": policy["intents"]}
        intents = []
        alias_map = aliases if isinstance(aliases, dict) else self.aliases.get("__current__", {})
        intent_rows = ((strategy or {}).get("intents") or []) if isinstance(strategy, dict) else ()
        for row in intent_rows:
            if not isinstance(row, dict):
                continue
            skill_id = row.get("skill")
            if skill is not None and skill_id != skill:
                continue
            refs = row.get("evidence_refs") or row.get("refs") or []
            short_refs = []
            hidden_refs = []
            for index, ref in enumerate(refs, 1):
                mapped = None
                for alias, record in alias_map.items():
                    if record.get("authoritative_id") == ref:
                        mapped = alias
                        break
                if mapped:
                    short_refs.append(mapped)
                elif isinstance(ref, str):
                    # Never copy long hashes/IDs to the wire; keep a stable short
                    # reference label and mark that its authority is program-side.
                    feedback_id = work.get("feedback_id")
                    if feedback_id and ref == feedback_id:
                        hidden_refs.append("policy_feedback")
                    else:
                        hidden_refs.append("authorized_ref_" + str(index))
            item = {
                "skill": skill_id,
                "intent": row.get("intent"),
                "reason": _short_text(row.get("hypothesis") or row.get("reason"), 280),
                "evidence_aliases": sorted(set(short_refs)),
                "authorized_reference_labels": sorted(set(hidden_refs)),
                "has_evidence_refs": bool(refs),
                "evidence_ref_count": len(refs),
            }
            if isinstance(row.get("operator_preferences"), dict):
                item["advisory_operator_preferences"] = copy.deepcopy(
                    row["operator_preferences"])
            intents.append(item)
        if not intents:
            return None
        return {
            "policy_hash": policy_hash,
            "policy": _short_text(policy.get("policy"), 420),
            "rationale": _short_text(policy.get("rationale"), 480),
            "main_skills": list(policy.get("main_skills") or []),
            "intents": intents,
        }

    def _base_refs(self, skills):
        refs = []
        work = self.work
        visible = {str(v) for v in (work.get("visible_evidence_ids") or ()) if v}
        dev = work.get("development_result")
        if isinstance(dev, dict) and dev.get("result_id"):
            rid = str(dev["result_id"])
            if not visible or rid in visible:
                refs.append(_ref_alias_record(
                    "E1", authoritative_id=rid, kind="development_report",
                    supports=skills, scope={"model_hash": dev.get("model_hash"),
                                            "round": work.get("outer_round") or work.get("scope", {}).get("round")}))
        else:
            # A read skill_report result may carry report_hash.
            obs = _find_observation(self.receipts, "skill_report")
            rows = (obs or {}).get("rows") if isinstance(obs, dict) else None
            if rows and isinstance(rows[0], dict):
                rid = rows[0].get("report_hash") or rows[0].get("result_id")
                if rid and (not visible or str(rid) in visible):
                    refs.append(_ref_alias_record(
                        "E1", authoritative_id=str(rid), kind="development_report",
                        supports=skills, scope={"model_hash": rows[0].get("model_hash")}))
        pool = work.get("pool_summary")
        if isinstance(pool, dict) and (work.get("inputs") or {}).get("pool_ref"):
            value = work["inputs"]["pool_ref"]
            pid = value.get("artifact_id") if isinstance(value, dict) else value
            if isinstance(pid, str) and pid and (not visible or pid in visible):
                refs.append(_ref_alias_record(
                    "E2", authoritative_id=pid, kind="pool_summary",
                    supports=skills, scope={"round": work.get("outer_round") or work.get("scope", {}).get("round")}))
        covered = {r.get("skill") for r in (self.summary or {}).get("rows") or ()
                   if r.get("n_valid", 0) > 0}
        supported = [skill for skill in skills if skill in covered]
        if supported:
            sid = self.summary.get("summary_ref")
            snap = self.summary.get("snapshot_ref")
            target = snap or sid
            if isinstance(target, str) and target and (not visible or target in visible):
                for alias in ("D1", "D2"):
                    refs.append(_ref_alias_record(
                        alias, authoritative_id=target, kind="distribution_summary",
                        supports=supported,
                        scope={"snapshot_hash": self.summary.get("snapshot_hash"),
                               "model_hash": self.summary.get("current_model_hash"),
                               "round": self.summary.get("round")},
                        extra={"summary_ref": sid}))
        return refs

    def _visible_findings(self):
        work = self.work
        rows = []
        seen = set()
        findings = work.get("findings") or ()
        if isinstance(findings, list):
            for finding in findings:
                if not isinstance(finding, dict):
                    continue
                eid = finding.get("evidence_id") or finding.get("id")
                if not isinstance(eid, str) or not eid or eid in seen:
                    continue
                supports = finding.get("supports")
                if not isinstance(supports, list):
                    supports = [finding["skill"]] if finding.get("skill") else []
                row = {
                    "id": eid,
                    "evidence_id": eid,
                    "statement_type": finding.get("statement_type"),
                    "skill": finding.get("skill"),
                    "supports": list(supports),
                }
                for key in ("value", "mean", "n", "numerator", "denominator",
                            "sample_scope", "statistic", "low_cutoff",
                            "zero_score_count", "total_membership_count",
                            "low_group_count", "example", "quality_known",
                            "scored", "source_branch", "node_id", "route",
                            "path_group", "data_id"):
                    if key in finding:
                        row[key] = finding.get(key)
                rows.append(row)
                seen.add(eid)
        observations = work.get("observations") or ()
        if isinstance(observations, list):
            for row in observations:
                if not isinstance(row, dict):
                    continue
                oid = row.get("id")
                if not isinstance(oid, str) or not oid or oid in seen:
                    continue
                supports = row.get("supports")
                if not isinstance(supports, list):
                    supports = [row["skill"]] if row.get("skill") else []
                item = {
                    "id": oid, "evidence_id": row.get("evidence_id", oid),
                    "statement_type": row.get("statement_type"),
                    "skill": row.get("skill"), "supports": list(supports),
                }
                for key in ("value", "mean", "n", "numerator", "denominator",
                            "sample_scope", "statistic", "low_cutoff",
                            "zero_score_count", "total_membership_count",
                            "low_group_count", "example", "quality_known",
                            "scored", "source_branch", "node_id", "route",
                            "path_group", "data_id"):
                    if key in row:
                        item[key] = row.get(key)
                rows.append(item)
                seen.add(oid)
        return rows

    def _finding_alias_records(self):
        rows = self._visible_findings()
        records = []
        for index, row in enumerate(rows, 1):
            records.append(_ref_alias_record(
                f"F{index}", authoritative_id=row["id"], kind="finding",
                supports=row.get("supports") or (),
                extra={"statement_type": row.get("statement_type"), "finding": row}))
        return records, rows

    # -- schemas / option registry ---------------------------------------
    def _branch_operator_defs(self):
        work = self.work
        caps = work.get("capabilities") or {}
        summary = self.summary
        # reference groups must be explicitly registered and version-bound
        ref_groups = work.get("reference_groups") or {}
        if isinstance(ref_groups, list):
            ref_groups = {str(item): item for item in ref_groups if isinstance(item, str) and item}
        if not isinstance(ref_groups, dict):
            ref_groups = {}
        has_skill_evidence = False
        if summary is not None:
            has_skill_evidence = any(
                row.get("scope") == "skill_evidence" and row.get("n_valid", 0) > 0
                for row in summary.get("rows") or ())
        defs = {}
        for op in ("NLLSelect", "EntropySelect"):
            metric = "nll" if op == "NLLSelect" else "entropy"
            defs[op] = {
                "op": op,
                "metric": metric,
                "fields": {
                    "scope": {"type": "enum", "choices": ["assistant"] + (["skill_evidence"] if has_skill_evidence else []),
                              "required": True,
                              "description": "assistant covers all supervised assistant positions; skill_evidence is available only when a bound skill signal exists."},
                    "scale": {"type": "enum", "choices": ["raw"] + (["percentile"] if ref_groups else []),
                              "required": True,
                              "reference_groups": sorted(ref_groups)},
                    "reference_group": {"type": "string|null", "required_if": "scale=percentile",
                                        "choices": sorted(ref_groups),
                                        "description": "Only a registered reference group matching this metric/skill/model is legal; raw requires null/omitted."},
                    "interval": {"type": "[number|null,number|null]|null",
                                 "unit": "nats/token (or row unit) for raw; quantile fraction in [0,1] for percentile",
                                 "bounds": {"percentile": [0, 1], "raw": ">=0"},
                                 "description": "Range is applied before ranking and keep fraction; open bounds use null on one side."},
                    "keep_fraction": {"type": "number|null", "bounds": "0 < value <= 1",
                                      "description": "Fraction retained after filtering and ranking; requires explicit rank_direction."},
                    "rank_direction": {"type": "enum|null", "choices": ["ascending", "descending"],
                                       "description": "ascending ranks smaller values first; descending ranks larger values first; ties keep stable ID order."},
                    "missing_policy": {"type": "enum", "choices": ["error", "exclude", "request"],
                                       "default": "error"},
                },
                "dependencies": ["At least one of interval, keep_fraction or rank_direction is required.",
                                 "keep_fraction requires an explicit rank_direction.",
                                 "percentile requires a registered reference_group and interval bounds in [0,1].",
                                 "A fraction or direction can change order without removing rows."],
                "unit_note": metric + " is defined in the metric card; no target cutoff is implied by displayed quantiles.",
            }
        defs["LengthSelect"] = {
            "op": "LengthSelect",
            "fields": {
                "context_token_range": {"type": "[integer|null,integer|null]", "unit": "context tokens"},
                "supervised_token_range": {"type": "[integer|null,integer|null]", "unit": "supervised tokens"},
                "assistant_turn_range": {"type": "[integer|null,integer|null]", "unit": "assistant turns"},
                "tool_call_range": {"type": "[integer|null,integer|null]", "unit": "tool calls"},
            },
            "dependencies": ["At least one range field is required; bounds are integers or null with at least one bound and lo <= hi."],
        }
        dedup_modes = ["exact", "annotated_group"] + (["semantic"] if caps.get("semantic_similarity") else [])
        defs["DedupSelect"] = {
            "op": "DedupSelect",
            "fields": {
                "mode": {"type": "enum", "choices": dedup_modes, "required": True,
                         "description": "semantic is shown only when verified similarity evidence is available."},
                "threshold": {"type": "number|null", "bounds": "[-1,1]", "required_if": "mode=semantic",
                              "description": "Required only for semantic mode; otherwise omit or null."},
                "representative_rule": {"type": "enum", "choices": ["first", "lowest_id", "shortest"],
                                        "default": "first"},
                "missing_policy": {"type": "enum", "choices": ["error", "exclude", "include"],
                                   "default": "error"},
            },
            "dependencies": ["Exactly semantic mode requires a numeric threshold; non-semantic mode requires threshold null/omitted."],
        }
        if caps.get("task_identity_available"):
            defs["TaskLimitSelect"] = {
                "op": "TaskLimitSelect",
                "fields": {
                    "max_per_task": {"type": "integer", "minimum": 1, "required": True},
                    "minimum_size": {"type": "integer", "minimum": 0, "default": 0},
                    "representative_rule": {"type": "enum", "choices": ["first", "seeded"],
                                            "default": "first"},
                },
                "dependencies": ["Task cap uses the real task identity available in metadata/source; it is only offered when that identity is available."],
            }
        defs["SampleSelect"] = {
            "op": "SampleSelect",
            "fields": {
                "method": {"type": "enum", "choices": ["uniform", "ranked", "stratified"], "required": True},
                "size": {"type": "integer|null", "minimum": 1,
                         "description": "Exactly one of size or token_target must be non-null."},
                "token_target": {"type": "integer|null", "minimum": 1,
                                 "description": "Token target in supervised tokens; cannot be combined with size."},
                "strata": {"type": "array[string]", "choices": list(STRATA_FIELDS),
                           "description": "Required nonempty only for stratified; otherwise omit/empty."},
                "missing_policy": {"type": "enum", "choices": ["error", "exclude", "include"],
                                   "default": "error"},
                "seed": {"type": "integer", "model_editable": False,
                         "description": "Program-fixed from the frozen base program; do not fill."},
            },
            "dependencies": ["Exactly one of size or token_target is non-null.",
                             "Stratified requires nonempty strata from the allowed fields; other methods require empty strata.",
                             "Uniform sampling can discard upstream ranking priority; ranked sampling depends on upstream order.",
                             "Seed is program-fixed. Omit it or echo only the exact schema value; no other seed is accepted."],
        }
        return defs

    def allowed_operators(self, skill=None):
        defs = self._branch_operator_defs()
        if self.work.get("feasibility_feedback", {}).get("length_bypassed"):
            defs.pop("LengthSelect", None)
        if skill is None:
            return defs
        rows = (self.summary or {}).get("rows") or ()
        for op in SCORE_OPERATORS:
            if op not in defs:
                continue
            spec = defs[op]
            scopes = spec["fields"]["scope"]
            available = {row["scope"]: row for row in rows
                         if row.get("skill") == skill and row.get("metric") == spec["metric"]
                         and row.get("scope") in scopes["choices"] and row.get("n_valid", 0) > 0}
            scopes["choices"] = [key for key in scopes["choices"] if key in available]
            if "registered_signal_scopes" in self.work:
                registered = {(item["scope"], item.get("skill"))
                              for item in self.work["registered_signal_scopes"]}
                available = {scope: row for scope, row in available.items()
                             if (scope, skill if scope == "skill_evidence" else None) in registered}
                scopes["choices"] = [key for key in scopes["choices"] if key in available]
            if not available:
                del defs[op]
                continue
            spec["incomplete_scopes"] = sorted(key for key, row in available.items()
                                               if row.get("n_missing", 0) > 0)
            if spec["incomplete_scopes"]:
                if len(spec["incomplete_scopes"]) == len(available):
                    spec["fields"]["missing_policy"] = {"type": "enum", "choices": ["exclude"], "required": True}
                spec["dependencies"].append("For partially missing scopes choose missing_policy=exclude explicitly.")
        return defs

    def _branch_schema(self, skill):
        op_defs = self.allowed_operators(skill)
        all_param_props = {
            "seed": {"type": "integer", "enum": [_fixed_seed(self.work)],
                     "description": "Optional echo only. Must equal the program-fixed seed. Never changes randomness."},
            "op": {"type": "string", "enum": list(op_defs)},
            "scope": {"type": "string", "enum": sorted({
                choice for definition in op_defs.values()
                for choice in definition["fields"].get("scope", {}).get("choices", [])})},
            "scale": {"type": "string", "enum": sorted({
                choice for definition in op_defs.values()
                for choice in definition["fields"].get("scale", {}).get("choices", [])})},
            "reference_group": {"type": ["string", "null"], "enum": sorted({
                choice for definition in op_defs.values()
                for choice in definition["fields"].get("reference_group", {}).get("choices", [])
            }) + [None]},
            "interval": {"type": "array", "items": {"type": ["number", "null"]}},
            "keep_fraction": {"type": ["number", "null"]},
            "rank_direction": {"type": ["string", "null"], "enum": ["ascending", "descending", None]},
            "missing_policy": {"type": "string", "enum": ["error", "exclude", "request", "include"]},
            "context_token_range": {"type": "array", "items": {"type": ["integer", "null"]}},
            "supervised_token_range": {"type": "array", "items": {"type": ["integer", "null"]}},
            "assistant_turn_range": {"type": "array", "items": {"type": ["integer", "null"]}},
            "tool_call_range": {"type": "array", "items": {"type": ["integer", "null"]}},
            "mode": {"type": "string", "enum": list(DEDUP_MODES)},
            "threshold": {"type": ["number", "null"]},
            "representative_rule": {"type": "string", "enum": ["first", "lowest_id", "shortest", "seeded"]},
            "max_per_task": {"type": "integer", "minimum": 1},
            "minimum_size": {"type": "integer", "minimum": 0},
            "method": {"type": "string", "enum": ["uniform", "ranked", "stratified"]},
            "size": {"type": ["integer", "null"], "minimum": 1},
            "token_target": {"type": ["integer", "null"], "minimum": 1},
            "strata": {"type": "array", "items": {"type": "string", "enum": list(STRATA_FIELDS)}},
        }
        # Branch-only operator fields remain absent from the schema when their
        # operator is unavailable in this work.
        if not any(op in op_defs for op in SCORE_OPERATORS):
            for key in ("scope", "scale", "reference_group", "interval", "keep_fraction", "rank_direction"):
                all_param_props.pop(key, None)
        if "LengthSelect" not in op_defs:
            for field in LENGTH_FIELDS:
                all_param_props.pop(field, None)
        if "TaskLimitSelect" not in op_defs:
            all_param_props.pop("max_per_task", None)
            all_param_props.pop("minimum_size", None)
        step_schema = {
            "type": "object",
            "properties": all_param_props,
            "required": ["op"],
            "additionalProperties": False,
        }
        ref_choices = sorted(self.aliases.get("__current__", {}).keys())
        refs_schema = ({"type": "array", "items": {"type": "string", "enum": ref_choices}}
                       if ref_choices else {"type": "array", "maxItems": 0})
        if ref_choices:
            refs_schema["minItems"] = 1
        return {
            "type": "object",
            "properties": {
                "skill": {"type": "string", "enum": [skill]},
                "steps": {"type": "array", "maxItems": 64, "items": step_schema},
                "refs": refs_schema,
                "hypothesis": {"type": "string", "minLength": 1},
            },
            "required": ["skill", "steps", "refs", "hypothesis"],
            "additionalProperties": False,
        }

    def _allocation_schema(self, main_skills):
        return {
            "type": "object",
            "properties": {
                "token_weights": {
                    "type": "array", "minItems": len(main_skills),
                    "maxItems": len(main_skills),
                    "items": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string", "enum": list(main_skills)},
                            "weight": {"type": "integer", "minimum": 1, "maximum": 1000},
                        },
                        "required": ["skill", "weight"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["token_weights"],
            "additionalProperties": False,
        }

    def _round_policy_schema(self, eligible, ref_choices=None):
        ref_choices = sorted(ref_choices) if ref_choices else []
        refs_schema = ({"type": "array", "items": {"type": "string", "enum": ref_choices}}
                       if ref_choices else {"type": "array", "maxItems": 0})
        return {
            "type": "object",
            "properties": {
                "skills": {"type": "array", "minItems": 1, "uniqueItems": True,
                           "items": {"type": "string", "enum": eligible}},
                "intents": {
                    "type": "array", "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string", "enum": eligible},
                            "intent": {"type": "string", "enum": list(INTENTS)},
                            "refs": refs_schema,
                            "reason": {"type": "string", "minLength": 1},
                        },
                        "required": ["skill", "intent", "refs", "reason"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["skills", "intents"],
            "additionalProperties": False,
        }

    def _revision_edit_catalog(self, parent):
        from self_curate.search.skill_direction import skill_branches
        from self_curate.analysis.revision_feedback import branch_map
        main_skills = active_skills_for(self.work, self.stage) or tuple(
            s for n in parent.nodes if n.op == "SkillSelect" for s in n.params.get("skills", ()))
        skill_branches(parent, main_skills)
        branches = branch_map(parent, main_skills)
        nodes = []
        node_alias_counter = 0
        self._node_map = {}
        for skill in main_skills:
            _, chain, share = branches[skill]
            for node_id in sorted(chain, key=lambda k: _chain_depth(chain, k)):
                node = chain[node_id]
                if node_id == parent.output:
                    continue
                if node.get("op") == "SkillSelect":
                    continue
                node_alias_counter += 1
                alias = f"N{node_alias_counter}"
                params = node.get("params") or {}
                edit_defs = _revision_edits_for(node_id, node.get("op"), params,
                                                self._branch_operator_defs(), self.work)
                self._node_map[alias] = {
                    "alias": alias, "node_id": node_id, "skill": skill,
                    "op": node.get("op"), "params": copy.deepcopy(params),
                    "edits": edit_defs,
                }
                nodes.append(self._node_map[alias])
        self._main_skills = list(main_skills)
        self._branch_shares = {skill: branches[skill][2] for skill in main_skills}
        self._mix = None
        out = next((n for n in parent.nodes if n.id == parent.output), None)
        if out is not None and out.op == "MixAllocate":
            self._mix = {"node_id": out.id, "params": out.params,
                         "inputs": list(out.inputs)}
        return {
            "main_skills": main_skills,
            "nodes": nodes,
            "shares": self._branch_shares,
            "mix": self._mix,
            "share_edit_available": len(main_skills) > 1 and self._mix is not None,
        }

    def _revision_schema(self, catalog):
        node_aliases = [row["alias"] for row in catalog["nodes"]]
        edits = ["no_change"] + sorted({edit["edit"] for row in catalog["nodes"] for edit in row["edits"]})
        if catalog["share_edit_available"]:
            edits.append("share")
        ref_choices = sorted(self.aliases.get("__current__", {}).keys())
        props = {
            "edit": {"type": "string", "enum": sorted(set(edits))},
            "skill": {"type": "string", "enum": list(catalog["main_skills"])},
            "node": {"type": "string", "enum": node_aliases},
            "field": {"type": "string", "enum": sorted({
                "size", "token_target", *LENGTH_FIELDS,
                *[field for row in catalog["nodes"] for edit in row["edits"]
                  for field in (edit.get("field_choices") or [])]})},
            "interval": {"type": "array", "items": {"type": ["number", "integer", "null"]}},
            "value": {"type": ["number", "integer", "string", "boolean", "null"]},
            "strata": {"type": "array", "items": {"type": "string", "enum": list(STRATA_FIELDS)}},
            "token_shares": {
                "type": "array", "minItems": 2, "maxItems": len(catalog["main_skills"]),
                "items": {
                    "type": "object",
                    "properties": {
                        "skill": {"type": "string", "enum": list(catalog["main_skills"])},
                        "share": {"type": "number", "minimum": SHARE_MIN, "maximum": SHARE_MAX},
                    },
                    "required": ["skill", "share"], "additionalProperties": False,
                },
            },
            "refs": ({"type": "array", "items": {"type": "string", "enum": ref_choices}}
                     if ref_choices else {"type": "array", "maxItems": 0}),
            "basis": {"type": "string", "enum": list(BASES)},
            "unverified": {"type": "boolean"},
            "expected_effect": {"type": "string", "minLength": 1},
            "reason": {"type": "string", "minLength": 1},
        }
        return {
            "type": "object",
            "properties": props,
            "required": ["edit", "refs"],
            "additionalProperties": False,
        }

    def _after_training_schema(self):
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["reviewed", "insufficient"]},
                "hypotheses": {"type": "array", "items": {"type": "string"}},
                "unresolved": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    # -- card generation -------------------------------------------------
    def _round_policy_menu(self):
        work = self.work
        skills = list(work.get("skill_catalog") or ())
        self._require_skill_catalog(skills)
        pool = work.get("pool_summary")
        if not isinstance(pool, dict):
            obs = _find_observation(self.receipts, "pool_summary")
            rows = (obs or {}).get("rows") if isinstance(obs, dict) else None
            pool = rows[0] if rows and isinstance(rows[0], dict) else {}
        counts = pool.get("skill_counts") or {}
        eligible = [s for s in skills if int(counts.get(s) or 0) > 0]
        if not eligible:
            raise KnowledgeFormsError("No eligible skill has remaining candidates")
        dev = work.get("development_result")
        if not isinstance(dev, dict):
            obs = _find_observation(self.receipts, "skill_report")
            rows = (obs or {}).get("rows") if isinstance(obs, dict) else None
            dev = rows[0] if rows and isinstance(rows[0], dict) else {}
        per_skill = dev.get("per_skill") or dev.get("skill_counts") or {}
        scope = self.work.get("scope") if isinstance(self.work.get("scope"), dict) else {}
        accepted_hash = (scope.get("model_hash")
                         or (self.work.get("accepted_model_ref") or {}).get("model_hash"))
        report_rejected = bool(accepted_hash and dev.get("model_hash")
                               and dev.get("model_hash") != accepted_hash)
        previous_dev = self.work.get("previous_development_result")
        if not isinstance(previous_dev, dict):
            previous_dev = {}
        previous_per_skill = previous_dev.get("per_skill") or {}
        exposure_map = (self.work.get("skill_exposure")
                        if isinstance(self.work.get("skill_exposure"), dict) else {})
        round_index = scope.get("round")
        table = []
        for skill in skills:
            stat = per_skill.get(skill) if isinstance(per_skill, dict) and not report_rejected else None
            row = {"skill": skill, "label": REGISTRY_DOMAINS[self.domain_info["domain"]].get(skill, skill),
                   "eligible": skill in eligible,
                   "eligible_pool_count": int(counts.get(skill) or 0),
                   "candidate_count": int(counts.get(skill) or 0),
                   "development": copy.deepcopy(stat) if isinstance(stat, dict) else None,
                   "dev_success": (stat.get("passed") if isinstance(stat, dict) else None),
                   "dev_denominator": (stat.get("tasks") if isinstance(stat, dict) else None),
                   "report_status": "rejected_excluded_not_current" if report_rejected else "current_accepted",
                   "previous_accepted_change": "unavailable"}
            prev = previous_per_skill.get(skill) if isinstance(previous_per_skill, dict) else None
            if (round_index and int(round_index) > 1 and
                    all(isinstance(x, dict) and type(x.get("tasks")) is int
                        and type(x.get("passed")) is int and x["tasks"] > 0
                        and 0 <= x["passed"] <= x["tasks"] for x in (stat, prev))
                    and stat["tasks"] == prev["tasks"]):
                row["parent_dev_success"] = prev["passed"]
                row["previous_accepted_change"] = round(
                    (stat["passed"] - prev["passed"]) / stat["tasks"], 6)
            elif round_index == 1:
                row["previous_accepted_change"] = "unavailable_round_1"
            row["exposure"] = copy.deepcopy(exposure_map.get(skill, "unavailable"))
            row["overlap_risk"] = "multi_label_pool_counts_overlap"
            if self.summary is not None:
                cov = [r for r in self.summary.get("rows") or () if r.get("skill") == skill]
                row["distribution"] = [
                    {**{k: r.get(k) for k in ("metric", "scope", "unit", "n_total",
                                              "n_valid", "n_missing", "n_stale",
                                              "availability") if k in r},
                     **_row_freshness(r)}
                    for r in cov]
                row["refreshed_at"] = {
                    "round": self.summary.get("round"),
                    "freshness": _summary_freshness(self.summary),
                    "snapshot_hash": self.summary.get("snapshot_hash"),
                }
            else:
                row["refreshed_at"] = "unavailable"
            table.append(row)
        rejected_reports = []
        if report_rejected:
            rejected_reports.append({
                "model_hash": dev.get("model_hash"),
                "status": "rejected_excluded_not_current"})
        if isinstance(self.work.get("rejected_reports"), list):
            for item in self.work["rejected_reports"]:
                if isinstance(item, dict):
                    rejected_reports.append({
                        **copy.deepcopy(item),
                        "status": "rejected_excluded_not_current"})
                elif isinstance(item, str):
                    rejected_reports.append({
                        "label": item, "status": "rejected_excluded_not_current"})
        return {
            "allowed_skills": eligible,
            "skill_table": table,
            "quota": pool.get("quota") or (work.get("budget") or {}).get("selected_records"),
            "remaining": pool.get("remaining"),
            "excluded_count": pool.get("excluded_count"),
            "overlap_note": pool.get("count_note") or "Multi-label skill counts overlap; do not sum them.",
            "rejected_reports": rejected_reports,
        }

    def _require_skill_catalog(self, skills):
        if not skills:
            raise KnowledgeFormsError("Work lacks skill_catalog")
        for skill in skills:
            self._require_skill(skill)

    def _round_policy_answer(self):
        eligible = self._round_policy_menu()["allowed_skills"]
        refs = self._base_refs(eligible)
        self.aliases["__current__"] = _alias_map(refs)
        schema = self._round_policy_schema(
            eligible, ref_choices=sorted(self.aliases["__current__"]))
        round_index = (self.work.get('scope') or {}).get('round')
        catalog = self.work.get('skill_catalog') or eligible
        if round_index is not None and int(round_index) > 1 and len(catalog) > 1:
            schema['properties']['skills']['maxItems'] = min(len(eligible), len(catalog)-1)
        menu = self._round_policy_menu()
        facts = []
        # attach verified numeric contents D1/D2 compact from summary if present
        if self.summary is not None and any(
                row.get("n_valid", 0) > 0 for row in self.summary.get("rows") or ()):
            d_rows = []
            for row in self.summary.get("rows") or ():
                if row.get("scope") not in ("assistant", "skill_evidence"):
                    continue
                d_rows.append({
                    "skill": row.get("skill"), "metric": row.get("metric"),
                    "scope": row.get("scope"), "unit": row.get("unit"),
                    "n_total": row.get("n_total"), "n_valid": row.get("n_valid"),
                    "n_missing": row.get("n_missing"), "n_stale": row.get("n_stale"),
                    **_row_freshness(row),
                    "availability": row.get("availability"),
                })
            facts.append({
                "ref": "D1", "kind": "distribution_coverage",
                "skill": "all active skills", "scope": "current legal eligible pool",
                "model_hash": self.summary.get("current_model_hash"),
                "snapshot_hash": self.summary.get("snapshot_hash"),
                "round": self.summary.get("round"),
                "freshness": _summary_freshness(self.summary),
                "value": d_rows,
                "quantile_method": self.summary.get("quantile_method"),
                "tie_definition": self.summary.get("tie_definition"),
                "source_binding": {
                    "snapshot_ref": self.summary.get("snapshot_ref"),
                    "summary_ref": self.summary.get("summary_ref"),
                    "sources": self.summary.get("sources"),
                    "freshness": _summary_freshness(self.summary),
                    "binding": self.summary.get("binding"),
                },
            })
            facts.append({
                "ref": "D2", "kind": "distribution_quantiles",
                "skill": "all active skills", "scope": "current legal eligible pool",
                "model_hash": self.summary.get("current_model_hash"),
                "snapshot_hash": self.summary.get("snapshot_hash"),
                "round": self.summary.get("round"),
                "value": [{"skill": r.get("skill"), "metric": r.get("metric"),
                           "scope": r.get("scope"), "unit": r.get("unit"),
                           "quantiles": r.get("quantiles"), "ties": r.get("ties")}
                          for r in self.summary.get("rows") or ()
                          if r.get("quantiles") is not None],
                "quantile_method": self.summary.get("quantile_method"),
                "tie_definition": self.summary.get("tie_definition"),
            })
        dev = work_dev = self.work.get("development_result")
        if not isinstance(dev, dict):
            obs = _find_observation(self.receipts, "skill_report")
            rows = (obs or {}).get("rows") if isinstance(obs, dict) else None
            dev = rows[0] if rows and isinstance(rows[0], dict) else {}
        scope_model = (self.work.get("scope") or {}).get("model_hash")
        dev_rejected = bool(scope_model and dev.get("model_hash")
                            and dev.get("model_hash") != scope_model)
        pool = self.work.get("pool_summary")
        if not isinstance(pool, dict):
            obs = _find_observation(self.receipts, "pool_summary")
            rows = (obs or {}).get("rows") if isinstance(obs, dict) else None
            pool = rows[0] if rows and isinstance(rows[0], dict) else {}
        verified = []
        if dev and not dev_rejected:
            verified.append({"ref": "E1", "kind": "development_report",
                             "scope": "current accepted model development report",
                             "model_hash": dev.get("model_hash") or (self.work.get("accepted_model_ref") or {}).get("model_hash"),
                             "value": dev})
        if pool:
            verified.append({"ref": "E2", "kind": "pool_summary",
                             "scope": "current legal remaining pool before inner selection",
                             "value": pool})
        facts = verified + facts
        guidance = self._guidance(None, observed_pairs=False, stage="round_policy")
        try:
            guidance.append(render_prompt(self.doc, "round_policy"))
        except KnowledgeFormsError as exc:
            raise KnowledgeFormsError("round_policy prompt binding failed: " + str(exc)) from exc
        guidance.append(
            'Later-round focus: choose a nonempty proper subset of the full skill catalog; '
            'all-skill coverage is not legal in rounds 2 or 3.'
            if round_index is not None and int(round_index)>1 and len(catalog)>1
            else self.doc["forms"]["scope"])
        guidance.append(self.doc["forms"]["intent"])
        counts = {row["skill"]: (row.get("dev_success"), row.get("dev_denominator"))
                  for row in menu["skill_table"] if row["skill"] in menu["allowed_skills"]}
        rates = {skill: passed / tasks for skill, (passed, tasks) in counts.items()
                 if type(passed) is int and type(tasks) is int and tasks > 0}
        guidance.append("Use the actual counts in skill_table. Write reasons as observed need, "
                        "chosen objective and risk. Skill importance alone is not an observation.")
        if rates:
            guidance.append("Program-derived pass-rate extremes among observed eligible skills: highest="
                            + ",".join(s for s, v in rates.items() if v == max(rates.values()))
                            + "; lowest=" + ",".join(s for s, v in rates.items() if v == min(rates.values()))
                            + ". Prefer exact passed/tasks in your reason.")
        guidance.append("For each skill tie its objective to a visible count, outcome or evidence gap. "
                        "Avoid unverified rankings. Explain why coverage or adjustment is useful now. "
                        "Use the same objective across skills only when warranted. Cite supporting aliases when available.")
        if dev_rejected or menu.get("rejected_reports"):
            guidance.append("A rejected model report is listed separately and is not current accepted state.")
        if not any(f.get("ref") == "D1" for f in facts):
            guidance.append(self.doc["forms"]["unavailable"])
        example = {
            "skills": [eligible[0]],
            "intents": [{"skill": eligible[0], "intent": "coverage",
                         "refs": [k for k, r in self.aliases["__current__"].items()
                                  if eligible[0] in r["supports"]][:1],
                         "reason": "Maintain broad coverage using the verified current report."}],
        }
        dist_available = (self.summary is not None and any(
            row.get("n_valid", 0) > 0 for row in self.summary.get("rows") or ()))
        unavailable = None if dist_available else {
            "kind": "unavailable", "reason": "NO_VALID_DISTRIBUTION_VALUES",
            "note": self.doc["forms"]["unavailable"],
        }
        return {
            "form_id": "round_policy",
            "form_kind": "round_policy",
            "schema": schema,
            "ref_aliases": _public_alias_map(self.aliases["__current__"]),
            "allowed_choices": {
                "ref_alias_authority_hash": _alias_authority_hash(self.aliases["__current__"]),
                "allowed_skills": eligible,
                "fields": {
                    "skills": {"type": "array[string]", "required": True, "unique": True,
                               "allowed": eligible, "meaning": "Nonempty ordered main skill set for this round."},
                    "intents": {"type": "array[object]", "required": True,
                                "meaning": "Exactly one row per selected skill; extra/duplicate/missing skill rows rejected.",
                                "row_fields": {"skill": "selected skill ID", "intent": "coverage|exploration|evidence_adjustment",
                                               "refs": "cite at least one supporting alias when available; evidence_adjustment always needs one",
                                               "reason": "short nonempty rationale"}},
                },
                "skill_table": menu["skill_table"],
                "rejected_reports": copy.deepcopy(menu.get("rejected_reports") or []),
                "total_rows": menu["remaining"],
                "quota": menu["quota"],
                "allowed_intents": list(INTENTS),
                "dependencies": ["skills must be nonempty and unique", "intents must cover skills exactly once",
                                 "evidence_adjustment requires visible refs", "the selected skill union must support the quota"],
                "field_meanings": "Use only short ref aliases listed here; the coordinator maps them to authoritative IDs.",
            },
            "verified_facts": facts,
            "guidance_and_limits": guidance,
            "unavailable": unavailable,
            "example": example,
            "limits": {"quota": menu["quota"], "allowed_skill_count": len(eligible),
                       "multi_label_overlap": True},
        }

    def _focus_plan(self, menu):
        """Rank opportunities and prove quota coverage on distinct remaining rows."""
        from collections import Counter
        from itertools import combinations
        rows = [r for r in menu["skill_table"] if r["eligible"]]
        quota = int(menu.get("quota") or 1)
        cap = max(1, len(self.work["skill_catalog"]) // 2)
        def opportunity(r):
            n, p = r["dev_denominator"], r["dev_success"]
            if type(n) != int or type(p) != int or not 0 <= p <= n or not n:
                return None
            # Smoothed error rate with a small credit for demonstrated learning.
            change = r["previous_accepted_change"]
            credit = min(.1, max(0., change) / 2) if type(change) in (int, float) else 0.
            return round(((n-p+1)/(n+2) + credit) *
                         min(1., r["eligible_pool_count"] * cap / quota), 4)
        scores = {r["skill"]: opportunity(r) for r in rows}
        order = sorted(scores, key=lambda k: (scores[k] is None, -(scores[k] or 0)))
        tags = self.work.get("remaining_skill_sets")
        limit = min(len(order), len(self.work["skill_catalog"])-1, quota)
        preferred = min(cap, limit)
        histogram = self.work.get("remaining_skill_histogram")
        if tags is None and histogram is None:
            return preferred, order[:preferred], scores
        counts = ({frozenset(keys): n for keys,n in histogram} if histogram is not None
                  else Counter(frozenset(row) for row in tags))
        for size in range(preferred, limit+1):
            for group in combinations(order, size):
                if sum(n for keys,n in counts.items() if not keys.isdisjoint(group)) >= quota:
                    return size, list(group), scores
        raise KnowledgeFormsError("No proper skill subset covers the distinct round quota")

    def _policy_step_form(self, substep):
        form = self._round_policy_answer()
        schema = form["schema"]
        form["form_id"] = substep["form_id"]
        form["form_kind"] = substep["kind"]
        round_number = int((self.work.get("scope") or {}).get("round") or 1)
        comparison = (
            "dev_success / dev_denominator counts current passes. parent_dev_success counts "
            "passes before training on the same tasks. previous_accepted_change is current minus "
            "parent pass rate. Unavailable means unknown. Small changes can be noise. "
            "A decline alone never qualifies a skill. A gain does not rule out further progress.")
        if substep["kind"] == "policy_selection":
            schema["properties"] = {"skills": schema["properties"]["skills"]}
            schema["required"] = ["skills"]
            form["example"] = {"skills": form["example"]["skills"]}
            form["allowed_choices"].pop("fields", None)
            form["allowed_choices"]["dependencies"] = [
                "Select a nonempty ordered subset of allowed_skills.",
                "The selected union must support the round quota.",
                "Only skills is submitted at this step."]
            form["guidance_and_limits"] = [
                "Select only the nonempty ordered skill set for this round. Use the current "
                "skill table and eligible pool. All skills or a subset are legal if the union "
                "supports the quota. Submit only skills. The coordinator asks each selected "
                "skill's intent separately. Do not submit intents or reasons yet."]
            round_index = (self.work.get('scope') or {}).get('round')
            if (round_index is not None and int(round_index) > 1
                    and len(self.work.get('skill_catalog') or ()) > 1):
                cap, suggested, scores = self._focus_plan(self._round_policy_menu())
                schema["properties"]["skills"]["maxItems"] = cap
                form["example"]["skills"] = suggested
                form["allowed_choices"].update(recommended_skills=suggested,
                                               opportunity_index=scores, max_skills=cap)
                form["guidance_and_limits"] = [
                    f"Round {round_number}. Choose 1 to {cap} eligible skills. Output skills only.",
                    comparison,
                    "Compare current misses to parent passes and available examples. opportunity_index "
                    "is smoothed error weighted by pool capacity with a small bonus for past gains. "
                    "Null means unknown. This heuristic is not a forecast. Prefer fixable errors over "
                    "noise or a persistent floor. Start with recommended_skills, replace only for "
                    "better evidence. Multi-label rows count once toward quota."]
        else:
            skill = substep["skill"]
            props = schema["properties"]["intents"]["items"]["properties"]
            props["skill"] = {"type": "string", "enum": [skill]}
            refs = [key for key, value in form["ref_aliases"].items()
                    if skill in value.get("supports", [])]
            props["refs"] = ({"type": "array", "minItems": 1,
                              "items": {"type": "string", "enum": refs}} if refs
                             else {"type": "array", "maxItems": 0})
            form["schema"] = {"type": "object", "properties": props,
                              "required": ["skill", "intent", "refs", "reason"],
                              "additionalProperties": False}
            form["skill"] = skill
            form["example"] = {"skill": skill, "intent": "coverage", "refs": refs[:1],
                               "reason": f"Maintain coverage of {skill}; this alone does not predict improvement."}
            form["allowed_choices"].pop("fields", None)
            form["allowed_choices"]["fixed_skill"] = skill
            form["allowed_choices"]["allowed_skills"] = [skill]
            form["allowed_choices"]["dependencies"] = [
                "Submit exactly one intent for fixed_skill.",
                "Cite a supporting alias when available.",
                "Do not change policy_selection or other skills."]
            form["allowed_choices"]["skill_table"] = [
                row for row in form["allowed_choices"]["skill_table"] if row["skill"] == skill]
            ranks = [line for line in form["guidance_and_limits"]
                     if line.startswith("Program-derived pass-rate extremes")]
            form["guidance_and_limits"] = [
                "Only this skill is requested. Submit one object with skill, intent, refs, reason. "
                "Use this skill's observed counts or gap, a selected objective and a risk. "
                "Never return an intents array or other skills. Do not change the accepted skill set.",
                "coverage maintains representation; exploration tests a supported hypothesis; "
                "evidence_adjustment responds to cited feedback. A large pool or high pass rate "
                "alone does not establish a weakness. Predict possible benefit without claiming a measured gain.",
                *ranks]
            if round_number > 1:
                form["guidance_and_limits"].append(comparison)
                form["guidance_and_limits"].append(
                    "Explain the remaining trainable gap using this skill's current counts, "
                    "the proposed intervention and one risk. Do not claim a guaranteed gain.")
        return form

    def _compile_policy_step(self, substep, answer):
        answer = _need_dict(answer, "answer")
        if substep["kind"] == "policy_selection":
            _exact_fields(answer, {"skills"}, set(), "answer")
            skills = _string_list(answer["skills"], "answer.skills", allow_empty=False)
            from .lopt_tasks import validate_round_focus
            try:
                validate_round_focus(skills, self.work.get('skill_catalog') or (),
                                     (self.work.get('scope') or {}).get('round'))
            except ValueError as exc:
                raise FormValidationError(str(exc), path='answer.skills',
                    expected='a nonempty proper subset of the catalog for later rounds',
                    actual=skills, code='LATER_ROUND_ALL_SKILLS') from exc
            menu = self._round_policy_menu()
            if int((self.work.get("scope") or {}).get("round") or 1)>1 and len(self.work["skill_catalog"])>1:
                cap, suggested, _ = self._focus_plan(menu)
                if len(skills)>cap:
                    raise FormValidationError("Too many focus skills", path="answer.skills",
                        expected=f"at most {cap}, feasible example {suggested}", actual=skills, code="FOCUS_CAP")
            if menu.get("quota") and self.work.get("remaining_skill_histogram") is not None:
                capacity = sum(n for keys,n in self.work["remaining_skill_histogram"]
                               if set(skills).intersection(keys))
                if capacity < menu["quota"]:
                    raise FormValidationError("Distinct pool too small", path="answer.skills",
                        expected=f"capacity >= {menu['quota']}", actual=capacity, code="POOL_CAPACITY")
            if not set(skills) <= set(menu["allowed_skills"]):
                raise FormValidationError("Select only eligible skills", path="answer.skills",
                                          expected=str(menu["allowed_skills"]), actual=skills,
                                          code="UNKNOWN_OR_INELIGIBLE_SKILL")
            quota = menu.get("quota")
            if quota is not None:
                if len(skills) > quota:
                    raise FormValidationError("Too many branches", path="answer.skills",
                                              expected="<= quota", actual=skills, code="BRANCH_BUDGET")
                remaining = self.work.get("remaining_skill_sets")
                if remaining is not None:
                    from .lopt_tasks import validate_skill_union_coverage
                    try:
                        validate_skill_union_coverage(skills, remaining, quota)
                    except ValueError as exc:
                        raise FormValidationError(str(exc), path="answer.skills",
                                                  expected="deduplicated union >= quota",
                                                  actual=skills, code="QUOTA_COVERAGE") from exc
                else:
                    counts = {row["skill"]: row.get("eligible_pool_count") for row in menu["skill_table"]}
                    if all(type(counts.get(skill)) is int for skill in skills) and sum(counts[skill] for skill in skills) < quota:
                        raise FormValidationError("Selected pool cannot support quota",
                                                  path="answer.skills", expected="capacity >= quota",
                                                  actual=skills, code="QUOTA_COVERAGE")
            return {"kind": "policy_selection", "answer": dict(answer),
                    "normalized": {"skills": skills}, "meta": {"selected_skills": skills}}
        skill = substep["skill"]
        _exact_fields(answer, {"skill", "intent", "refs", "reason"}, set(), "answer")
        if answer["skill"] != skill:
            raise FormValidationError("Intent belongs to another skill", path="answer.skill",
                                      expected=skill, actual=answer["skill"], code="SKILL_SCOPE")
        try:
            result = self._compile_round_policy(substep, {"skills": [skill], "intents": [answer]}, partial=True)
        except FormValidationError as exc:
            path = exc.path.replace("answer.intents[0]", "answer")
            if path == "answer.intents":
                path = "answer.refs"
            raise FormValidationError("Intent does not match this skill's evidence",
                                      path=path, expected=exc.expected, actual=exc.actual,
                                      code=exc.code, details=exc.details) from exc
        return {"kind": "policy_intent", "answer": dict(answer),
                "normalized": result["normalized"]["intents"][0], "meta": {"skill": skill}}

    def assemble_policy(self, records):
        self._round_policy_answer()  # Rebind authoritative aliases on fresh restore compilers.
        selected = records["policy_selection"]["raw_answer"]["skills"]
        rows = [records[f"policy_intent:{i}:{skill}"]["raw_answer"]
                for i, skill in enumerate(selected)]
        return self._compile_round_policy({"step_id": "round_policy"},
                                          {"skills": selected, "intents": rows})

    def _branch_answer(self, substep):
        skill = substep["skill"]
        self._require_skill(skill)
        facts, unavailable, bindings = self._skill_facts(skill)
        base_refs = self._base_refs([skill])
        self.aliases["__current__"] = _alias_map(base_refs)
        op_defs = self.allowed_operators(skill)
        schema = self._branch_schema(skill)
        # pool candidates if available
        pool = self.work.get("pool_summary")
        candidate_count = None
        if isinstance(pool, dict):
            candidate_count = (pool.get("skill_counts") or {}).get(skill)
        if candidate_count is None and self.summary is not None:
            for row in self.summary.get("rows") or ():
                if row.get("skill") == skill:
                    candidate_count = row.get("n_total")
                    break
        guidance = self._guidance(skill, observed_pairs=self._paired_observed(skill),
                                  operators=tuple(op_defs), stage="initial_program")
        try:
            guidance.insert(0, render_prompt(self.doc, "branch", skill=skill))
            guidance.insert(1, self.doc["branch_nll_entropy"])
        except KnowledgeFormsError as exc:
            raise KnowledgeFormsError("branch prompt binding failed: " + str(exc)) from exc
        hist_row = next((r for r in (self.summary or {}).get("rows") or ()
                         if r.get("skill") == skill and r.get("metric") == "nll" and r.get("scope") == "assistant"
                         and r.get("n_valid")), None)
        if hist_row is None and self.summary is not None:
            hist_row = next((r for r in self.summary.get("rows") or ()
                             if r.get("skill") == skill and r.get("n_valid")), None)
        if hist_row is not None and int(hist_row.get("n_stale") or 0) > 0:
            valid = int(hist_row.get("n_valid") or 0)
            stale = int(hist_row.get("n_stale") or 0)
            fresh = int(hist_row.get("n_fresh") if hist_row.get("n_fresh") is not None
                        else max(0, valid - stale))
            missing = int(hist_row.get("n_missing") or 0)
            try:
                guidance.append(render_prompt(
                    self.doc, "branch_historical", stale=stale, valid=valid,
                    fresh=fresh, missing=missing))
            except KnowledgeFormsError as exc:
                raise KnowledgeFormsError("historical branch prompt binding failed: " + str(exc)) from exc
        guidance.append(
            "Decide in order: identify one observed need for this skill, choose a legal operation, "
            "then choose its scope and parameters. In hypothesis state the evidence, which rows "
            "move up or leave, the predicted NICE change and one risk. Cite a supporting alias "
            "when offered. Ranking alone does not remove records. Do not claim measured gains.")
        if not any(op in op_defs for op in SCORE_OPERATORS):
            guidance.append("No usable score for this skill. Use only listed non-score operations. "
                            "Do not invent thresholds, difficulty, or signal values.")
        guidance.append(
            "Compare listed alternatives before choosing. NLL measures surprise of the recorded answer. "
            "Entropy measures uncertainty across possible next tokens. A confident wrong answer can have "
            "high NLL and low entropy. Consider EntropySelect for uncertain decisions when its distribution "
            "has spread. Extreme values can indicate ambiguity or noise. Use this skill's observed quantiles "
            "in matching units, never a NICE score as a cutoff. For redundancy consider diversity or "
            "sampling controls if listed. Avoid stacking filters that exhaust the pool.")
        guidance.append(self.doc["forms"]["branch"])
        guidance.append(self.doc["forms"]["parameters"])
        if unavailable:
            guidance.append(self.doc["forms"]["unavailable"])
        policy_context = self._policy_context(skill, self.aliases["__current__"])
        if policy_context:
            intent_row = policy_context["intents"][0]
            guidance.insert(0, (
                f"Approved round policy for {skill}: intent={intent_row.get('intent')}; "
                f"reason={intent_row.get('reason')}; "
                f"evidence_aliases={intent_row.get('evidence_aliases')}; "
                f"authorized_reference_labels={intent_row.get('authorized_reference_labels')}; "
                f"advisory_operator_preferences={intent_row.get('advisory_operator_preferences')}. "
                "Use the intent as the objective; choose any legal operator sequence and parameters supported "
                "by current evidence (no intent-to-operator hard binding)."))
        guidance.append("Skill membership is fixed by the approved policy and added by the coordinator as the first SkillSelect node. Do not write node IDs, hashes or wiring. Seed may be omitted or echoed exactly from the fixed program; it cannot change.")
        chosen_defs = []
        for op, definition in op_defs.items():
            chosen_defs.append({"op": op, "fields": definition["fields"],
                                "dependencies": definition.get("dependencies", []),
                                "meaning": self.doc.get("operators", {}).get(op),
                                **({"unit_note": definition["unit_note"]} if "unit_note" in definition else {})})
        allowed_ops = list(op_defs)
        if not allowed_ops:
            raise KnowledgeFormsError("No legal branch operator is available for this work")
        # Illustrative minimal step from current legal operators; this is a
        # field-choice reference rather than a default strategy.
        informative = [op for op in ("EntropySelect", "NLLSelect") if op in allowed_ops and
                       any(r.get("skill")==skill and r.get("metric")==op_defs[op]["metric"]
                           and r.get("scope") in op_defs[op]["fields"]["scope"]["choices"]
                           and len(set((r.get("quantiles") or {}).values()) - {None}) > 1
                           and not r.get("n_stale") for r in (self.summary or {}).get("rows", []))]
        first_op = (informative[list(self.domain_info["skills"]).index(skill) % len(informative)]
                    if informative else allowed_ops[0])
        example_step = _minimal_operator_example(first_op, op_defs[first_op], skill,
                                                 digest({"form": "branch", "skill": skill}))
        supporting = [alias for alias, record in sorted(self.aliases["__current__"].items())
                      if skill in (record.get("supports") or ())]
        example_refs = supporting[:1]
        example = {
            "skill": skill, "steps": [example_step], "refs": example_refs,
            "hypothesis": f"Internal schema check for {skill} with {first_op}.",
        }
        field_choice_table = _branch_field_choice_table(op_defs, skill)
        parent_catalog = None
        if self.stage == "inner_revision":
            parent_catalog = getattr(self, "_revision_catalog_cache", None)
        answer = {
            "form_id": "initial_program.branch",
            "form_kind": "branch",
            "step_id": substep["step_id"],
            "skill": skill,
            "skill_semantics": copy.deepcopy(self.domain_info["skills"][skill]),
            "domain": self.domain_info["domain"],
            "domain_card": self.domain_info["domain_card"],
            "schema": schema,
            "ref_aliases": _public_alias_map(self.aliases["__current__"]),
            "allowed_choices": {
                "ref_alias_authority_hash": _alias_authority_hash(self.aliases["__current__"]),
                **({"round_policy_context": policy_context} if policy_context else {}),
                "round_capabilities": copy.deepcopy(self.work.get("capabilities") or {}),
                "allowed_operators": chosen_defs,
                "field_choice_table": field_choice_table,
                "decision_basis": "Use this skill and its available evidence only.",
                "allowed_fields_by_operator": {op: list(d["fields"]) for op, d in op_defs.items()},
                "max_steps_per_branch": 64,
                "total_node_hard_limit": 256,
                "fixed_skill": skill,
                "candidate_count": candidate_count,
                "distribution_binding": {
                    "model_hash": (self.summary or {}).get("current_model_hash"),
                    "snapshot_hash": (self.summary or {}).get("snapshot_hash"),
                    "round": (self.summary or {}).get("round"),
                    "freshness": _summary_freshness(self.summary),
                },
                "refs": {"aliases": sorted(self.aliases["__current__"]),
                         "meaning": "cite at least one alias if available; each must support this skill",
                         "empty_allowed": not bool(self.aliases["__current__"])},
                "program_owned_fields": ["SkillSelect membership", "node IDs", "program_id", "seed",
                                         "MixAllocate wiring", "parent_id", "hashes"],
                "field_meanings": {
                    "op": "standard operator name", "scope": "assistant or available skill_evidence",
                    "scale": "raw or percentile only when a registered reference_group is listed",
                    "interval": "ordered [lo,hi] in the displayed unit/scale; open side null",
                    "keep_fraction": "fraction in (0,1] retained after filtering/ranking",
                    "rank_direction": "ascending ranks smaller values first; descending ranks larger first",
                    "steps": "ordered branch operators after the coordinator-owned SkillSelect",
                    "hypothesis": "short testable expectation for this branch",
                },
                "dependencies": [
                    "Each step names one legal operator; parameters belong to that operator only.",
                    "NLLSelect/EntropySelect: at least one interval, keep_fraction or rank_direction; keep_fraction requires explicit direction; percentile requires a registered group and interval in [0,1].",
                    "LengthSelect: at least one integer range, bounds integers/null.",
                    "DedupSelect semantic only if offered; threshold only with semantic.",
                    "TaskLimitSelect only when offered; SampleSelect exactly one size or token_target; seed is fixed by the program.",
                    "Multiple steps execute in the displayed order; a later uniform sample can discard earlier ranking priority.",
                ],
            },
            "verified_facts": facts,
            "guidance_and_limits": guidance,
            "unavailable": unavailable,
            "example": example,
            "example_is_illustrative_not_observation": True,
            "limits": {"fixed_quota_total": (self.work.get("budget") or {}).get("selected_records"),
                       "round_quota": self.work.get("round_quota"),
                       "fixed_quota_unit": "selected records (membership/packing is validated by the coordinator)",
                       "preview_policy": "no_trace disables preview; no hidden results are shown",
                       "single_branch_share": "No MixAllocate node is created for a single branch."},
            "preview": self._preview_for_skill(skill),
        }
        return answer

    def _allocation_answer(self, substep):
        main_skills = active_skills_for(self.work, self.stage)
        schema = self._allocation_schema(main_skills)
        pool = self.work.get("pool_summary")
        if not isinstance(pool, dict):
            obs = _find_observation(self.receipts, "pool_summary")
            rows = (obs or {}).get("rows") if isinstance(obs, dict) else None
            pool = rows[0] if rows and isinstance(rows[0], dict) else {}
        policy_context = self._policy_context(
            None, _alias_map(self._base_refs(main_skills)))
        intent_by_skill = {}
        if policy_context:
            intent_by_skill = {row.get("skill"): row for row in policy_context.get("intents") or []}
        branches = []
        for skill in main_skills:
            done = self.substeps_done.get(f"branch:{main_skills.index(skill)}:{skill}")
            normalized = (done or {}).get("validated_subdecision") or (done or {}).get("normalized") or {}
            raw = (done or {}).get("raw_answer") or (done or {}).get("answer") or {}
            if not isinstance(normalized, dict):
                normalized = {}
            if not isinstance(raw, dict):
                raw = {}
            steps = normalized.get("steps")
            if steps is None:
                steps = raw.get("steps")
            compact_steps = []
            for step in steps or ():
                if isinstance(step, dict):
                    compact_steps.append({
                        "op": step.get("op"),
                        "params": copy.deepcopy(step.get("params", {
                            k: v for k, v in step.items() if k != "op"})),
                    })
            candidate_count = (pool.get("skill_counts") or {}).get(skill) if isinstance(pool, dict) else None
            distribution = None
            if isinstance(self.summary, dict):
                rows = [row for row in self.summary.get("rows") or () if row.get("skill") == skill]
                if rows:
                    distribution = {}
                    for row in rows:
                        distribution.setdefault(row.get("scope"), {})[row.get("metric")] = {
                            key: row.get(key) for key in (
                                "unit", "n_total", "n_valid", "n_missing", "n_stale",
                                "stale_share", "availability", "reason")}
            intent = intent_by_skill.get(skill) or {}
            branches.append({
                "skill": skill,
                "intent": intent.get("intent"),
                "reason": intent.get("reason"),
                "evidence_aliases": list(intent.get("evidence_aliases") or []),
                "accepted": bool(done),
                "steps": compact_steps if done else None,
                "step_count": len(compact_steps) if done else None,
                "hypothesis": normalized.get("hypothesis") or raw.get("hypothesis"),
                "candidate_count": candidate_count,
                "candidate_count_known": candidate_count is not None,
                "distribution": distribution,
            })
        example_shares = _equal_share_example(main_skills)
        preview = self._preview_for_skill(None)
        guidance = self._guidance(None, observed_pairs=False, operators=("MixAllocate",),
                                  stage="initial_program")
        try:
            guidance.insert(0, render_prompt(self.doc, "allocation"))
        except KnowledgeFormsError as exc:
            raise KnowledgeFormsError("allocation prompt binding failed: " + str(exc)) from exc
        guidance.extend([
            self.doc["forms"]["allocation"],
            "Allocate monitored supervised-token shares, not row counts. Shares are in [0.01,0.99] and must sum to exactly 1 within the contract tolerance 1e-9; do not expect the coordinator to normalize or fill the last share.",
            "Overlap, sample lengths and packing affect final membership; token shares do not promise record counts.",
            "Candidate counts are multi-label and may overlap. Exact intersection counts and effective capacity are unknown unless the facts explicitly provide them; show uncertainty rather than implying rows are disjoint or guaranteed.",
        ])
        if policy_context:
            guidance.insert(0, (
                "Approved round policy intents for this allocation: "
                + "; ".join(
                    f"{row.get('skill')}={row.get('intent')} ({row.get('reason')}; "
                    f"evidence_aliases={row.get('evidence_aliases')}; "
                    f"authorized_reference_labels={row.get('authorized_reference_labels')}; "
                    f"advisory_operator_preferences={row.get('advisory_operator_preferences')})"
                    for row in policy_context.get("intents") or [])
                + f"; policy_hash={policy_context.get('policy_hash')}. Token shares must serve these intents, but no fixed share is prescribed by an intent."))
        if preview and preview.get("available"):
            guidance.append(self.doc["forms"]["preview"])
        example = {"token_weights": [{"skill": s, "weight": 1} for s in main_skills]}
        guidance.append(
            "Choose one positive integer weight from 1 to 1000 for every listed skill. "
            "Weights express relative token allocation. They need not sum to any target. "
            "The coordinator computes share = weight / sum(weights) and checks the resulting "
            "share bounds. Choose relative importance from evidence. Do not divide or output shares.")
        return {
            "form_id": "initial_program.allocation",
            "form_kind": "allocation",
            "step_id": substep["step_id"],
            "schema": schema,
            "ref_aliases": {},
            "allowed_choices": {
                **({"round_policy_context": policy_context} if policy_context else {}),
                "round_capabilities": copy.deepcopy(self.work.get("capabilities") or {}),
                "operator_knowledge": {"MixAllocate": self.doc.get("operators", {}).get("MixAllocate")},
                "branches": branches,
                "unit": "supervised_tokens",
                "capacity_note": "candidate_count is multi-label and may overlap; true overlap/capacity may be unknown.",
                "overlap_risk": {
                    "status": "unknown" if not self.work.get("overlap_counts") else "provided",
                    "multi_label_overlap": True,
                    "reason": "Current summary provides per-skill denominators only; it does not provide every branch intersection, so do not infer disjoint capacities or guaranteed row counts.",
                    **({"provided": copy.deepcopy(self.work.get("overlap_counts"))}
                       if self.work.get("overlap_counts") else {}),
                },
                "bounds": [SHARE_MIN, SHARE_MAX],
                "sum_rule": "Input integer weights. The coordinator explicitly divides by total weight.",
                "fields": {
                    "token_weights": {
                    "meaning": "positive integer relative supervised-token weight for each skill",
                    "conversion": "share = weight / sum(all weights)",
                    "range": [1, 1000],
                    "compiled_share_bounds": [SHARE_MIN, SHARE_MAX],
                },
                },
            },
            "verified_facts": ([] if not preview else [{
                "ref": "P1", "kind": "program_preview", "scope": "dry-run preview if available",
                "value": preview,
            }]),
            "guidance_and_limits": guidance,
            "unavailable": None if preview and preview.get("available") else {
                "kind": "preview_unavailable",
                "reason": (preview or {}).get("reason", "DRY_RUN_PREVIEW_NOT_AVAILABLE"),
                "note": "Effect preview is unknown; do not claim verified membership or shortfall outcomes.",
            },
            "example": example,
            "example_is_illustrative_not_observation": True,
            "limits": {"branches": len(main_skills), "allocation_conversion": "relative-integer-weights-v1"},
        }

    def _preview_for_skill(self, skill):
        service = self.preview_service
        if self.work.get("trace_enabled") is False:
            return {"available": False, "reason": "TRACE_DISABLED_BY_VARIANT"}
        if not callable(service):
            return {"available": False, "reason": "DRY_RUN_PREVIEW_NOT_AVAILABLE"}
        try:
            if self.stage == "initial_program":
                forms = {k: (v.get("raw_answer") if isinstance(v, dict) else None)
                         for k, v in self.substeps_done.items()}
                program = compile_initial_program(
                    self.work, self, forms, preview=False).get("tentative_program")
                if callable(service):
                    value = service(program)
                else:
                    value = None
            else:
                return {"available": False, "reason": "DRY_RUN_PREVIEW_NOT_AVAILABLE"}
        except Exception as exc:
            return {"available": False, "reason": type(exc).__name__, "message": str(exc)[:300]}
        return summarize_preview(value, skill=skill)

    def _revision_answer(self):
        from .lopt_tasks import revision_evidence_index
        revision_evidence_index(self.work)
        parent = parse_program(self.work.get("parent_program"))
        if self.work.get("parent_program_id") != parent.program_id or \
                self.work.get("parent_recipe_hash") != parent.recipe_hash:
            raise KnowledgeFormsError("inner_revision work parent identity is invalid")
        catalog = self._revision_edit_catalog(parent)
        self._revision_catalog_cache = catalog
        finding_records, finding_rows = self._finding_alias_records()
        self.aliases["__current__"] = _alias_map(finding_records)
        full_aliases = self.aliases["__current__"]
        trace_enabled = self.work.get("trace_enabled") is not False
        fact_keys = ("value", "mean", "n", "numerator", "denominator", "sample_scope",
                     "statistic", "low_cutoff", "zero_score_count",
                     "total_membership_count", "low_group_count", "example",
                     "quality_known", "scored")
        facts = []
        for alias, record in sorted(full_aliases.items()):
            row = record.get("finding") or {}
            values = {key: row.get(key) for key in fact_keys if row.get(key) is not None}
            if not trace_enabled:
                values.pop("example", None)
            if isinstance(values.get("example"), dict):
                values = dict(values)
                values["example"] = {k: v for k, v in values["example"].items()
                                     if k in ("score", "passed", "value", "mean")}
            facts.append({
                "ref": alias, "kind": "finding",
                "citable_as_finding": True,
                "statement_type": row.get("statement_type"),
                "skill": row.get("skill"),
                "supports": list(record.get("supports") or ()),
                "value": values,
            })
        reverse_aliases = {record.get("authoritative_id"): alias
                           for alias, record in full_aliases.items()
                           if isinstance(record.get("authoritative_id"), str)}
        def _alias_for(value):
            return reverse_aliases.get(value) if isinstance(value, str) else None
        def _text_for(value, limit=240):
            if trace_enabled:
                return _short_text(value, limit=limit)
            return _no_trace_text(value, limit=limit)
        def _support_aliases(item):
            aliases = []
            if not isinstance(item, dict):
                return aliases
            for key in ("evidence_id", "finding_id", "evidence_ref"):
                alias = _alias_for(item.get(key))
                if alias:
                    aliases.append(alias)
            refs = item.get("evidence_refs") or item.get("refs") or []
            if isinstance(refs, list):
                for value in refs:
                    alias = _alias_for(value)
                    if alias:
                        aliases.append(alias)
            return sorted(set(aliases))
        ev = self.work.get("evidence_report")
        if not isinstance(ev, dict):
            ev = {}
        # Leval observations, hypotheses, recommendations and unresolved gaps are
        # projected separately from numeric finding aliases and are never citable
        # as facts.
        observations = []
        for row in ev.get("observations") or ():
            if isinstance(row, dict):
                item = {}
                eid = row.get("evidence_id", row.get("finding_id"))
                alias = _alias_for(eid)
                if alias:
                    item["evidence_alias"] = alias
                elif eid is not None:
                    item["support_status"] = "unmapped_observation"
                if row.get("conclusion") is not None:
                    item["conclusion"] = _text_for(row.get("conclusion"))
                if trace_enabled and row.get("tool") is not None:
                    item["tool"] = row.get("tool")
                if item:
                    observations.append(item)
            elif isinstance(row, str) and trace_enabled:
                observations.append({"conclusion": _short_text(row, 240)})
        hypotheses = []
        for row in ev.get("hypotheses") or ():
            if isinstance(row, dict):
                item = {}
                for key in ("hypothesis", "against", "support", "status"):
                    if row.get(key) is not None:
                        item[key] = _text_for(row.get(key))
                if item:
                    hypotheses.append(item)
            elif isinstance(row, str):
                hypotheses.append({"hypothesis": _text_for(row)})
        recommended = []
        for row in ev.get("recommended_changes") or ():
            if isinstance(row, dict):
                item = {}
                for key in ("action", "field", "method", "reason",
                            "requires_verification"):
                    if row.get(key) is not None:
                        item[key] = (_text_for(row.get(key)) if isinstance(row.get(key), str)
                                     and key == "reason" else copy.deepcopy(row.get(key)))
                supports = _support_aliases(row)
                if supports:
                    item["supporting_aliases"] = supports
                else:
                    item["support_status"] = "opinion_without_direct_finding_alias"
                recommended.append(item)
            elif isinstance(row, str):
                recommended.append({"action": "unspecified_opinion",
                                    "reason": _text_for(row),
                                    "support_status": "opinion_without_direct_finding_alias"})
        unresolved = [_text_for(value) for value in (ev.get("unresolved") or ())
                      if isinstance(value, str) and _text_for(value)]
        opinions = {
            "citable_as_finding": False,
            "observations": observations,
            "hypotheses": hypotheses,
            "recommended_changes": recommended,
            "unresolved": unresolved,
            "insufficient_evidence": ev.get("insufficient_evidence"),
        }
        opinions = _revision_opinion_view(opinions, full_aliases, catalog["main_skills"])
        if any(opinions[key] for key in ("observations", "hypotheses",
                                         "recommended_changes", "unresolved")):
            facts.append({
                "ref": "O1", "kind": "leval_opinions",
                "citable_as_finding": False,
                "scope": "Leval interpretations, hypotheses, unresolved gaps and suggestions from the current report",
                "value": opinions,
                "note": "Opinions and unverified suggestions are hypotheses only; they cannot be cited as findings, never auto-execute, and do not establish a preferred operator or direction.",
            })
        # Compact per-skill comparison from low to high plus mapped evidence aliases.
        fb = ev.get("skill_feedback") if isinstance(ev, dict) else None
        if not isinstance(fb, dict):
            fb = self.work.get("skill_feedback") if isinstance(self.work.get("skill_feedback"), dict) else {}
        low_rows = []
        for row in fb.get("skills_low_to_high") or ():
            if not isinstance(row, dict):
                continue
            item = {key: copy.deepcopy(row.get(key)) for key in (
                "skill", "mean", "n", "vs_macro", "low_n", "low_mean",
                "low_cutoff", "at_or_below", "negative_rate") if row.get(key) is not None}
            row_aliases = []
            for value in (row.get("evidence_ids") or {}).values():
                alias = _alias_for(value)
                if alias:
                    row_aliases.append(alias)
            if row_aliases:
                item["evidence_aliases"] = sorted(set(row_aliases))
            if trace_enabled:
                for key in ("low_by_selected_branch", "top_routes", "lowest"):
                    if row.get(key) is not None:
                        item[key] = copy.deepcopy(row.get(key))
            if item:
                low_rows.append(item)
        if low_rows:
            facts.append({
                "ref": "L1", "kind": "skill_comparison",
                "citable_as_finding": False,
                "scope": "Aggregate per-skill NICE comparison low to high; not causal",
                "value": {
                    "batch_surrogate": fb.get("batch_surrogate"),
                    "skills_low_to_high": low_rows,
                },
                "note": ("Compare skills before targeting changes; low aggregate score alone does not "
                         "prove a preferred NLL/entropy direction. Trace route fields appear only when "
                         "trace is enabled and remain correlation, not causation."),
            })
        # Current skill distribution facts as supplemental non-citable context.
        dist_facts = {}
        coverage_columns = ("metric", "scope", "unit", "n_total", "n_valid",
                            "n_missing", "n_stale", "availability")
        quantile_columns = ("metric", "scope", "unit", "quantiles", "ties")
        if self.summary is not None:
            for skill in catalog["main_skills"]:
                rows = [r for r in self.summary.get("rows") or () if r.get("skill") == skill]
                cov = [[r.get(k) for k in coverage_columns] for r in rows]
                dist_facts[skill] = {
                    "coverage": cov,
                    "quantiles": [[r.get(k) for k in quantile_columns]
                                  for r in rows if r.get("quantiles") is not None],
                    "citable_as_finding": False,
                }
        if dist_facts:
            facts.append({"ref": "D_SUMMARY", "kind": "distribution_summary_context",
                          "citable_as_finding": False, "scope": "current legal eligible pool",
                          "model_hash": self.summary.get("current_model_hash"),
                          "snapshot_hash": self.summary.get("snapshot_hash"),
                          "round": self.summary.get("round"),
                          "coverage_columns": list(coverage_columns),
                          "quantile_columns": list(quantile_columns),
                          "value": dist_facts,
                          "note": "Each coverage/quantiles row follows the corresponding column list exactly; null means unavailable. Read-only context; D_SUMMARY cannot be cited in change_intent or cited_observation_ids."})
        comparison = fb.get("revision_comparison") if isinstance(fb, dict) else None
        if comparison is None:
            comparison = self.work.get("revision_comparison")
        if comparison is None and isinstance(ev, dict):
            comparison = ev.get("revision_comparison")
        if comparison is None:
            comparison = {"status": "missing_previous_measurement"}
        if isinstance(comparison, dict):
            comparison = dict(comparison)
            for memory in self.work.get("revision_history") or ():
                if (memory.get("status") == "observed" and
                        memory.get("previous_attempt") == comparison.get("previous_attempt")):
                    for key in ("current_attempt", "macro_before", "macro_after",
                                "previous_change_summary", "previous_no_change", "parameter_changes",
                                "past_review", "execution_issues"):
                        if key in memory and key not in comparison:
                            comparison[key] = memory[key]
            comp_value = _revision_memory_card(comparison, trace_enabled=trace_enabled)
            facts.append({"ref": "R1", "kind": "revision_comparison",
                          "comparison_target": "previous_revision_and_observed_result",
                          "not_historical_best": True,
                          "citable_as_finding": False,
                          "scope": "latest actual revision and measured successor",
                          "value": comp_value,
                          "note": "Comparison target is the previous attempt, not the historical best; correlation is not causation."})
        round_best = self.work.get("round_best")
        if isinstance(round_best, dict) and round_best:
            best_value = _round_best_card(round_best)
            facts.append({"ref": "R2", "kind": "historical_round_best",
                          "comparison_target": "historical_best_not_last_attempt",
                          "citable_as_finding": False,
                          "scope": "best evaluated attempt retained in this round",
                          "value": best_value,
                          "note": "The last attempt is not assumed to be the best; this is the retained best."})
        history = self.work.get("revision_history") or []
        history = [row for row in history
                   if not isinstance(comparison, dict) or
                   row.get("previous_attempt") != comparison.get("previous_attempt")]
        if history:
            facts.append({"ref": "H1", "kind": "same_round_revision_history",
                          "citable_as_finding": False,
                          "value": [_revision_memory_card(row, trace_enabled=trace_enabled)
                                    for row in history],
                          "note": "Chronological committed revisions in this frozen round only; not new evidence or causal proof."})
        if self.work.get("previous_errors"):
            previous = self.work["previous_errors"][-1]
            text_fn = _short_text if trace_enabled else _no_trace_text
            facts.append({"ref": "PREVIOUS_REJECTION", "kind": "proposal_validation_feedback",
                "citable_as_finding": False, "value": {
                    "code": previous.get("code") if isinstance(previous, dict) else None,
                    "summary": text_fn(previous.get("message") if isinstance(previous, dict) else str(previous))},
                "note": "Previous proposal failed validation. This is not a measured NICE result; use the current step's exact schema."})
        guidance = self._guidance(
            None, observed_pairs=self._paired_observed(), include_nice=True,
            stage="inner_revision")
        try:
            guidance.insert(0, render_prompt(self.doc, "revision"))
        except KnowledgeFormsError as exc:
            raise KnowledgeFormsError("revision prompt binding failed: " + str(exc)) from exc
        guidance.append(self.doc["forms"]["revision"])
        if self.summary is None:
            guidance.append(self.doc["forms"]["unavailable"])
        guidance.append("A low score alone does not prove a preferred NLL/entropy direction; use basis=exploration and unverified=true when the change is not empirically supported.")
        guidance.append("Leval observations, hypotheses, recommendations and unresolved items are opinions only; cite only short finding aliases (F1...) to support a change and never treat an opinion as a numeric fact.")
        guidance.append("Numeric finding facts are program-supplied for the current scope/round only; authoritative IDs and full mappings stay program-side.")
        guidance.append("R1 reports the latest actual revision and observed measurements; R2 is the retained historical best, never the last attempt by default.")
        history_instruction = (
            "Read H1 first for earlier same-round revisions. " if history else
            "No older H1 history is supplied; do not invent or reconstruct it. ")
        guidance.append(
            history_instruction + "Then review in this order: "
            "(1) Read R1.phenomenon.status and previous_attempt; it describes the "
            "revision that produced the CURRENT evaluated parent, not your proposed next revision. "
            "(2) Read revision.changes for the actual program changes and phenomenon for the measured "
            "macro_delta and affected skills\' mean_delta/denominators. History has only observations "
            "and actual revisions, not model-written stories. A missing measurement is unavailable, never zero. "
            "(3) If R2 is supplied, check it separately; otherwise the historical best is unavailable. "
            "R2 is the retained best evaluated attempt, not necessarily the "
            "previous attempt. Its batch_surrogate is the official selection score; distribution "
            "mean/lower-tail values are diagnostics, not substitute ranking objectives. "
            "(4) Choose one supported edit or no_change using current F aliases. "
            "Do not repeat a failed expectation as a fact or infer causation from score deltas. "
            "H1/R1/R2 are context, not citable findings. Without comparable prior evidence, explicitly "
            "treat the next change as unverified exploration or retain the parent. Full sample "
            "lists and history stay with the coordinator; these cards contain aggregate summaries only.")
        guidance.append(
            "For context pressure the sender may remove oldest optional H1 summaries, one at a time. "
            "history_retention lists omitted attempts. Omitted history is not a failed or zero result. "
            "Use the retained current evidence and latest feedback; do not reconstruct missing history.")
        # Compact node list; edit definitions are shared per unique edit group.
        edit_groups = {}
        group_ids = {}
        nodes_public = []
        for node in catalog["nodes"]:
            signature = digest(node["edits"])
            if signature not in group_ids:
                gid = f"ED{len(edit_groups) + 1}"
                group_ids[signature] = gid
                edit_groups[gid] = copy.deepcopy(node["edits"])
            gid = group_ids[signature]
            nodes_public.append({
                "node": node["alias"], "skill": node["skill"],
                "operator": node["op"],
                "current_params": copy.deepcopy(node["params"]),
                "allowed_edits": [edit["edit"] for edit in node["edits"]],
                "edit_group": gid,
            })
        operator_knowledge = {}
        for op in sorted({node["op"] for node in catalog["nodes"]}):
            meaning = self.doc.get("operators", {}).get(op)
            if meaning:
                operator_knowledge[op] = meaning
        schema = self._revision_schema(catalog)
        # minimal legal example: prefer no_change when no finding aliases exist;
        # otherwise one real edit on a real node referencing a real finding.
        example = _revision_example(catalog, full_aliases, parent)
        public_aliases = _public_alias_map(full_aliases)
        return {
            "form_id": "inner_revision",
            "form_kind": "inner_revision",
            "step_id": "inner_revision",
            "schema": schema,
            "ref_aliases": public_aliases,
            "allowed_choices": {
                "ref_alias_authority_hash": _alias_authority_hash(full_aliases),
                "parent": {"program_id": parent.program_id,
                           "parent_recipe_hash": parent.recipe_hash,
                           "seed": parent.seed,
                           "output": parent.output,
                           "main_skills": catalog["main_skills"],
                           "branches": {skill: {"share": catalog["shares"][skill]}
                                        for skill in catalog["main_skills"]},
                           "mix": catalog["mix"]},
                "operator_knowledge": operator_knowledge,
                "node_options": nodes_public,
                "edit_groups": edit_groups,
                "evidence_by_skill": {
                    skill: sorted(alias for alias, record in full_aliases.items()
                                  if skill in (record.get("supports") or ()))
                    for skill in catalog["main_skills"]
                },
                "comparison_labels": {
                    "R1": "previous_attempt_prediction_vs_measured",
                    "R2": "historical_round_best_not_last_attempt",
                },
                "share_edit": {
                    "available": catalog["share_edit_available"],
                    "current_shares": catalog["shares"],
                    "unit": "token shares", "bounds": [SHARE_MIN, SHARE_MAX],
                    "sum": 1.0,
                    "rule": ("List all changed donor and recipient skills with new exact shares. "
                             "Unchanged branches inherit the parent. At least one recipient increases "
                             "and one donor decreases; total must remain 1 within 1e-9; no normalization."),
                },
                "field_meanings": {
                    "edit": "allowed edit category for the selected node, share, or no_change",
                    "skill": "branch skill containing the node (recipient for share edit)",
                    "node": "short node alias from node_options; never write raw node IDs",
                    "field": "range/target field name where the edit category requires it",
                    "interval": "new value in original units (raw score unit, percentile [0,1], or integer length range)",
                    "value": "new typed value for the selected edit category",
                    "strata": "nonempty unique stratum fields only for sample method stratified",
                    "token_shares": "affected donor/recipient shares for edit=share",
                    "refs": "short finding aliases that must support every affected skill; empty only when allowed",
                    "basis": "empirical requires refs; exploration requires unverified=true",
                    "unverified": "boolean; required true for exploration",
                    "expected_effect": "short observable expected effect",
                    "reason": "required only for no_change; explain why parent is retained",
                },
                "dependencies": [
                    "Unchanged branches and nodes are inherited exactly; only one node or one linked share set changes.",
                    "Changed branches must match the change_intent target skills and every affected branch including donors must be cited by supporting findings.",
                    "A low aggregate score alone cannot establish a proved NLL/entropy direction.",
                    "no_change requires the exact parent program and changes=[]; it cannot hide a changed recipe.",
                    "metric expression of 'proved/established cause' for NLL/entropy is rejected.",
                ],
            },
            "verified_facts": facts,
            "guidance_and_limits": guidance,
            "unavailable": None if full_aliases else {
                "kind": "unavailable",
                "reason": "NO_VISIBLE_LEVAL_FINDINGS",
                "note": "Only no_change or explicitly exploratory changes with no citations are possible."},
            "example": example,
            "example_is_illustrative_not_observation": True,
            "limits": {"parent_id": parent.program_id, "parent_recipe_hash": parent.recipe_hash,
                       "max_attempts": self.work.get("max_revision_retries_including_first")
                       or self.work.get("max_attempts") or 5,
                       "validation_metric": self.work.get("validation_metric")},
        }

    def _revision_actions(self):
        """Executable finite actions. Witnesses stay private and never select an action."""
        catalog = self._revision_catalog_cache
        aliases = self.aliases["__current__"]
        fixed = self.work.get("fixed_policy") or {}
        lower = max(SHARE_MIN, float(fixed.get("minimum_share", SHARE_MIN)))
        upper = min(SHARE_MAX, float(fixed.get("maximum_share", SHARE_MAX)))
        cache_key = digest({"parent": self.work["parent_recipe_hash"],
                            "aliases": _alias_authority_hash(aliases), "summary": self.summary,
                            "fixed_policy": fixed})
        cached = getattr(self, "_revision_action_cache", None)
        if cached is not None and cached[0] == cache_key:
            return copy.deepcopy(cached[1])
        parent = parse_program(self.work["parent_program"])
        actions = {"KEEP": {"kind": "no_change", "edit": "no_change"}}
        for node in catalog["nodes"]:
            if node["op"] == "LengthSelect" and self.work.get("length_bypassed"):
                continue
            for definition in node["edits"]:
                definition = copy.deepcopy(definition)
                edit = definition["edit"]
                if edit == "keep_fraction" and node["params"].get("rank_direction") is None:
                    continue
                if edit == "clear_range":
                    active = [f for f in LENGTH_FIELDS if node["params"].get(f) is not None]
                    if len(active) < 2:
                        continue
                    definition["field_choices"] = active
                if definition.get("value_choices"):
                    field = "method" if edit == "sample_method" else edit
                    definition["value_choices"] = [v for v in definition["value_choices"]
                                                     if v != node["params"].get(field)]
                    if not definition["value_choices"]:
                        continue
                one = {**catalog, "nodes": [{**node, "edits": [definition]}],
                       "share_edit_available": False}
                witness = _revision_example(one, aliases, parent)
                refs = _select_support_aliases(aliases, [node["skill"]])
                if edit in ("keep_fraction", "threshold") and refs:
                    current = node["params"].get(edit)
                    value = (float(current) / 2 if current is not None else .5)
                    if edit == "threshold":
                        value = .5 if current != .5 else .6
                    witness = {"edit": edit, "skill": node["skill"], "node": node["alias"],
                               "value": value, "refs": refs, "basis": "exploration",
                               "unverified": True, "expected_effect": "Test one bounded parameter change."}
                if witness.get("edit") != edit:
                    continue
                try:
                    self._compile_revision({}, witness)
                except (KnowledgeFormsError, ValueError):
                    continue
                actions["E" + str(len(actions))] = {
                    "kind": "node", "edit": edit, "skill": node["skill"],
                    "node": node["alias"], "source_node": node["node_id"], "operator": node["op"],
                    "params": node["params"], "definition": definition,
                    "witness": witness}
        if catalog["share_edit_available"]:
            for recipient in catalog["main_skills"]:
                for donor in catalog["main_skills"]:
                    if donor == recipient:
                        continue
                    delta = min(.01, float(catalog["shares"][donor]) - lower,
                                upper - float(catalog["shares"][recipient])) / 2
                    refs = _select_support_aliases(aliases, [donor, recipient])
                    if delta <= 0 or not refs:
                        continue
                    witness = {"edit": "share", "skill": recipient,
                        "token_shares": [
                            {"skill": donor, "share": float(catalog["shares"][donor]) - delta},
                            {"skill": recipient, "share": float(catalog["shares"][recipient]) + delta}],
                        "refs": refs, "basis": "exploration", "unverified": True,
                        "expected_effect": "Test a bounded donor-to-recipient allocation transfer."}
                    try:
                        self._compile_revision({}, witness)
                    except (KnowledgeFormsError, ValueError):
                        continue
                    actions["ALLOCATE"] = {"kind": "share", "edit": "share",
                        "witness": witness, "transfer_example": {
                            "donor": donor, "recipient": recipient, "amount": delta}}
                    break
                if "ALLOCATE" in actions:
                    break
        self._revision_action_cache = (cache_key, copy.deepcopy(actions))
        return actions

    def _revision_split_form(self, substep):
        base = self._revision_answer()
        actions = self._revision_actions()
        common_guidance = [s for s in base["guidance_and_limits"]
                           if s not in (self.doc["forms"]["revision"], render_prompt(self.doc, "revision"))]
        if self.work.get("node_effects"):
            common_guidance.append(
                "Observed node counts [node, operator, input, output, output IDs also in final batch]: "
                + json.dumps(self.work["node_effects"], separators=(",", ":"))
                + ". Compare losses before and after mixing. Overlap can credit several branches. Counts do not prove causal gains. "
                "Prefer a change that moves the active cutoff across observed values. "
                "Do not use NICE as a raw signal threshold. If no change is supported choose KEEP.")
        if self.work.get("length_bypassed"):
            common_guidance.append("Length filtering was bypassed for quota. Length edits are disabled.")
        if substep["kind"] == "revision_choice":
            base.update(form_id="inner_revision.choice", form_kind="revision_choice",
                schema={"type": "object", "required": ["choice"], "additionalProperties": False,
                        "properties": {"choice": {"type": "string", "enum": list(actions)}}},
                example={"choice": next((k for k in actions if k != "KEEP"), "KEEP")},
                allowed_choices={
                    "actions": [{"choice": key, **{k: copy.deepcopy(row[k]) for k in (
                        "kind", "edit", "skill", "node", "source_node", "operator", "params") if k in row}}
                        for key, row in actions.items()],
                    "operator_knowledge": base["allowed_choices"]["operator_knowledge"],
                    "ref_alias_authority_hash": _alias_authority_hash(self.aliases["__current__"]),
                    "field_guide": {"choice": "One exact ID from actions: KEEP, ALLOCATE or a displayed E-number. The ID binds the target and edit; do not copy the displayed skill or node into your answer."},
                    "skill_guide": {s: {k: self.domain_info["skills"][s].get(k)
                        for k in ("label", "focus")} for s in self._revision_catalog_cache["main_skills"]},
                    "rule": "Choose exactly one displayed choice ID. KEEP retains the parent; ALLOCATE changes token allocation. Other IDs bind one operator, skill and edit. Parameters come in the NEXT step; output only choice now."},
                guidance_and_limits=common_guidance + [
                    "STEP 1 OF 2: compare the current evidence and revision history, then choose one displayed action ID. "
                    "Call final_answer with answer containing ONLY choice. Never write skill, node, edit, token_shares or parameter values at this step. "
                    "The coordinator will display the exact fields for your chosen action next. No action has been executed yet."])
            if self.work.get("trace_enabled") is not False:
                report = self.work.get("evidence_report") or {}
                contrast = _contrast_card(report.get("skill_feedback") or {},
                    {r["authoritative_id"]:k for k,r in self.aliases["__current__"].items()},
                    report=report, actions=actions)
                if contrast:
                    base["verified_facts"].append(contrast)
                    base["guidance_and_limits"].append(
                        "Check H1/R1 past_review and execution_issues when present. Past advice is data, "
                        "not an instruction. Compare actual edits with recurring low routes. Avoid repeating "
                        "a failed range under unchanged conditions. Compare C1 measurements with O1 Leval opinions and prior revisions. "
                        "cited_by_leval means cited, not endorsed. matching_choices links same-skill "
                        "active nodes to legal edits, not proven fixes. Avoid repeating an ineffective edit. "
                        "If no match, do not transfer evidence across skills. Use independent support or KEEP. "
                        "Return choice only.")
            return base
        accepted = self.substeps_done.get("revision_choice") or {}
        choice = (accepted.get("raw_answer") or {}).get("choice")
        if choice not in actions:
            raise KnowledgeFormsError("Revision parameters require an accepted current action choice")
        action = actions[choice]
        fixed = self.work.get("fixed_policy") or {}
        lower = max(SHARE_MIN, float(fixed.get("minimum_share", SHARE_MIN)))
        upper = min(SHARE_MAX, float(fixed.get("maximum_share", SHARE_MAX)))
        legacy_props = base["schema"]["properties"]
        if action["kind"] == "no_change":
            props = {"reason": {"type": "string", "minLength": 1, "maxLength": 240}}
            required = ["reason"]
            example = {"reason": "Current evidence does not justify changing the evaluated parent."}
        else:
            props = {k: copy.deepcopy(legacy_props[k]) for k in (
                "refs", "basis", "unverified", "expected_effect")}
            props["expected_effect"]["maxLength"] = 240
            required = list(props)
            witness = action["witness"]
            example = {k: witness[k] for k in required}
            if action["kind"] == "share":
                skills = list(self._revision_catalog_cache["main_skills"])
                props["transfers"] = {"type": "array", "minItems": 1, "maxItems": max(1, len(skills) - 1),
                    "items": {"type": "object", "additionalProperties": False,
                        "required": ["donor", "recipient", "amount"], "properties": {
                            "donor": {"type": "string", "enum": skills},
                            "recipient": {"type": "string", "enum": skills},
                            "amount": {"type": "number", "minimum": 0, "maximum": 1}}}}
                required.append("transfers")
                example["transfers"] = [action["transfer_example"]]
            else:
                definition = action["definition"]
                for field in definition.get("fields") or ():
                    props[field] = copy.deepcopy(legacy_props.get(field, {"type": "number"}))
                    if field in witness:
                        example[field] = witness[field]
                required.extend(definition.get("required_fields") or ())
                if definition.get("value_choices"):
                    props["value"] = {"type": "string", "enum": definition["value_choices"]}
                elif "value" in props:
                    integral = definition.get("value_type") == "integer"
                    props["value"] = {"type": "integer" if integral else "number"}
                    if integral:
                        props["value"]["minimum"] = 0 if action["edit"] == "minimum_size" else 1
                    elif action["edit"] in ("keep_fraction", "threshold"):
                        props["value"].update(minimum=0 if action["edit"] == "keep_fraction" else -1,
                                              maximum=1)
                if definition.get("field_choices"):
                    props["field"]["enum"] = list(definition["field_choices"])
                if "interval" in props:
                    props["interval"].update(minItems=2, maxItems=2)
        base.update(form_id="inner_revision.parameters", form_kind="revision_parameters",
            schema={"type": "object", "properties": props, "required": required,
                    "additionalProperties": False}, example=example,
            allowed_choices={
                "confirmed_choice": choice,
                "confirmed_target": {k: action[k] for k in ("kind", "edit", "skill", "node", "operator") if k in action},
                "current_parameters": copy.deepcopy(action.get("params")),
                "current_token_shares": copy.deepcopy(self._revision_catalog_cache["shares"]),
                "token_share_bounds": [lower, upper],
                "transfer_capacity": {s: {"current": float(v),
                    "maximum_net_decrease": max(0, float(v) - lower),
                    "maximum_net_increase": max(0, upper - float(v))}
                    for s, v in self._revision_catalog_cache["shares"].items()},
                "field_contract": copy.deepcopy(action.get("definition")),
                "operator_knowledge": base["allowed_choices"]["operator_knowledge"],
                "rule": "The confirmed target is immutable. Submit only schema fields. For transfers the coordinator subtracts amount from donor and adds it to recipient; it never renormalizes shares."},
            guidance_and_limits=common_guidance + [
                "STEP 2 OF 2: the action, target skill and node have already been confirmed. "
                "Fill ONLY the fields of this step's schema; do not emit choice, edit, skill, node or token_shares. "
                "For allocation, donor and recipient must be distinct real skill IDs; amount is a positive token-share transfer, not an absolute share or a row quota. "
                "Support EVERY net affected skill, including donors, with current F aliases. The coordinator computes net shares and rejects bounds violations, zero-net transfers or unsupported changes."])
        meanings = {
            "reason": "Why you chose KEEP, at most 240 characters; not a new score or acceptance decision.",
            "refs": "Current F aliases from verified_facts supporting the affected skills; never H1, R1 or R2.",
            "basis": "empirical only for a directly supported change; otherwise exploration.",
            "unverified": "Boolean true is required for exploration; never a quoted string.",
            "expected_effect": "At most 240 characters predicting an observable membership, ordering or allocation change; not a claimed measured gain.",
            "field": "Choose exactly one displayed parameter name on the confirmed operator.",
            "interval": "Exactly [lower,upper] in the confirmed operator's units. Null means an open bound, not zero. Keep lower <= upper.",
            "value": "The new typed value for the confirmed edit; it must actually change the parent value. See field_contract for choices and bounds.",
            "threshold": "Semantic-duplicate similarity cutoff in [-1,1], only when the selected mode needs it.",
            "strata": "Unique listed stratum fields for stratified sampling; empty for other methods.",
            "transfers": "A list of donor/recipient/amount objects, at most skill_count-1 net transfers. donor loses and recipient gains the same positive fraction of token share. amount=0.02 moves two percentage points; it is not an absolute final share or a sample count. Do not send cycles, same-skill or repeated pairs. Total allocation is conserved by code.",
        }
        base["allowed_choices"]["field_guide"] = {key: meanings[key] for key in props if key in meanings}
        if action.get("edit") == "keep_fraction":
            base["allowed_choices"]["field_guide"]["value"] = (
                "Fraction in (0,1] kept after interval filtering and ranking. 0.5 means keep half, not 50 samples. It must differ from the current fraction.")
        if action.get("operator") == "LengthSelect" and action["edit"] == "range":
            base["allowed_choices"]["field_guide"].update(
                field="Select a length metric. Read its OLD bounds in current_parameters[field].",
                interval="Return NEW integer bounds [lower,upper]. Change at least one endpoint. "
                         "Widen to include more lengths or narrow to exclude lengths. "
                         "Context and supervised lengths count tokens, not turns. "
                         "Do not claim an improvement before evaluation.")
        if action.get("edit") == "rank_direction":
            base["allowed_choices"]["field_guide"]["value"] = (
                "ascending ranks smaller values first; descending ranks larger values first. Direction alone does not remove rows or establish which values are better.")
        if action.get("edit") == "sample_target":
            base["allowed_choices"]["field_guide"].update(
                field="size means a record-count target; token_target means a supervised-token target. Select one; the other becomes null.",
                value="A positive integer in the unit of field, not a proportion or a change to the frozen total quota.")
        if action.get("edit") == "sample_method":
            base["allowed_choices"]["field_guide"]["value"] = (
                "uniform uses the fixed seed; ranked uses deterministic input ranking; stratified uses the explicit strata list. Keep the seed unchanged.")
        aliases = self.aliases["__current__"]
        if action["kind"] in ("node", "no_change"):
            selected = ({alias: row for alias, row in aliases.items()
                         if action["skill"] in (row.get("supports") or ())}
                        if action["kind"] == "node" else {})
            base["ref_aliases"] = _public_alias_map(selected)
            base["verified_facts"] = [fact for fact in base["verified_facts"]
                if fact.get("kind") != "finding" or fact.get("ref") in selected]
            if "refs" in props:
                props["refs"] = {"type": "array", "minItems": 1,
                                 "items": {"type": "string", "enum": sorted(selected)}}
            if action["kind"] == "node":
                base["skill"] = action["skill"]
                for fact in base["verified_facts"]:
                    if fact.get("ref") == "L1":
                        fact["value"]["skills_low_to_high"] = [r for r in
                            fact["value"].get("skills_low_to_high") or () if r.get("skill") == action["skill"]]
                    if fact.get("ref") == "D_SUMMARY":
                        fact["value"] = {action["skill"]: fact["value"].get(action["skill"])}
                base["allowed_choices"]["operator_knowledge"] = {
                    action["operator"]: self.doc.get("operators", {}).get(action["operator"])}
            base["allowed_choices"]["evidence_focus"] = {
                "selection": "confirmed_skill_supporting_findings" if action["kind"] == "node" else "aggregate_context_for_KEEP",
                "full_report_preserved_by_coordinator": True,
                "unshown_evidence_is_not_absent": True}
            aliases = selected
        base["allowed_choices"]["ref_alias_authority_hash"] = _alias_authority_hash(aliases)
        if action["kind"] == "share":
            base["allowed_choices"]["skill_guide"] = {s: {
                k: self.domain_info["skills"][s].get(k) for k in ("label", "focus")}
                for s in self._revision_catalog_cache["main_skills"]}
        if action["kind"] == "node":
            if self.work.get("trace_enabled") is not False:
                report = self.work.get("evidence_report") or {}
                contrast = _contrast_card(report.get("skill_feedback") or {},
                    {r["authoritative_id"]:k for k,r in aliases.items()})
                if contrast:
                    contrast["value"] = [c for c in contrast["value"]
                        if action["source_node"] in dict(c["candidates"])]
                    if contrast["value"]:
                        base["verified_facts"].append(contrast)
                        base["guidance_and_limits"].append(
                            "C1 links this operator to a selected route only. Cite a visible supporting "
                            "alias. Test one change in the operator's units, never gap_pp as a cutoff.")
            base["guidance_and_limits"].append(
                "This is a CHANGE action, not a restatement. current_parameters are OLD values. "
                "At least one parameter controlled by the confirmed edit must change after normalization. "
                "Changing refs, basis or expected_effect alone does not change the operator. "
                "For range, do not copy the existing interval; propose a different valid bound supported "
                "by evidence or label it exploration/unverified. Never claim the change is already measured.")
        return base

    def _compile_revision_split(self, substep, answer):
        answer = _need_dict(answer, "answer")
        form = self._revision_split_form(substep)
        from .response_validation import validate_arguments_schema_details
        error = validate_arguments_schema_details(answer, form["schema"], "answer")
        if error:
            raise FormValidationError(error.get("message") or "Invalid revision substep fields",
                path=error.get("path") or "answer", expected=error.get("expected"),
                actual=error.get("actual"), code="REVISION_FORM_SCHEMA")
        actions = self._revision_actions()
        if substep["kind"] == "revision_choice":
            choice = answer["choice"]
            action = actions[choice]
            return {"answer": copy.deepcopy(answer),
                    "normalized": {"choice": choice, "target_hash": digest({
                        k: v for k, v in action.items() if k not in ("witness", "transfer_example")})},
                    "meta": {"kind": "revision_choice", "not_executed": True}}
        choice = self.substeps_done["revision_choice"]["raw_answer"]["choice"]
        action = actions[choice]
        if action["kind"] == "no_change":
            raw = {"edit": "no_change", "refs": [], "reason": answer["reason"]}
        elif action["kind"] == "node":
            raw = {**copy.deepcopy(answer), "edit": action["edit"],
                   "skill": action["skill"], "node": action["node"]}
        else:
            skills = list(self._revision_catalog_cache["main_skills"])
            shares = self._revision_catalog_cache["shares"]
            deltas, seen = {s: [] for s in skills}, set()
            graph = {s: [] for s in skills}
            for index, transfer in enumerate(answer["transfers"]):
                donor, recipient, amount = transfer["donor"], transfer["recipient"], transfer["amount"]
                if donor == recipient or (donor, recipient) in seen or not _is_number(amount) or amount <= 0:
                    raise FormValidationError("Use distinct donor/recipient, unique transfer pairs and positive amounts",
                        path=f"answer.transfers[{index}]", expected="valid positive transfer",
                        actual=transfer, code="INVALID_TRANSFER")
                seen.add((donor, recipient))
                graph[donor].append(recipient)
                deltas[donor].append(-float(amount)); deltas[recipient].append(float(amount))
            complete = set()
            def visit(skill, active):
                if skill in active:
                    raise FormValidationError("Use a net allocation plan without transfer cycles",
                        path="answer.transfers", expected="acyclic donor-to-recipient transfers",
                        actual="cycle", code="INVALID_TRANSFER")
                if skill in complete:
                    return
                for recipient in graph[skill]:
                    visit(recipient, active | {skill})
                complete.add(skill)
            for skill in skills:
                visit(skill, set())
            new = {s: math.fsum([float(shares[s]), *deltas[s]]) for s in skills}
            fixed = self.work.get("fixed_policy") or {}
            lower = max(SHARE_MIN, float(fixed.get("minimum_share", SHARE_MIN)))
            upper = min(SHARE_MAX, float(fixed.get("maximum_share", SHARE_MAX)))
            if any(not lower <= value <= upper for value in new.values()):
                raise FormValidationError("Net transfer would exceed the displayed fixed share bounds",
                    path="answer.transfers", expected=f"all final shares in [{lower}, {upper}]",
                    actual=new, code="SHARE_BOUNDS")
            recipients = [s for s in skills if new[s] > float(shares[s])]
            if not recipients:
                raise FormValidationError("Transfers have no recipient with a net increase",
                    path="answer.transfers", expected="a real allocation change", actual="zero net change", code="NOOP_EDIT")
            raw = {k: copy.deepcopy(v) for k, v in answer.items() if k != "transfers"}
            raw.update(edit="share", skill=recipients[0], token_shares=[
                {"skill": s, "share": new[s]} for s in skills if new[s] != float(shares[s])])
        try:
            return self._compile_revision(substep, raw)
        except FormValidationError as exc:
            if action["kind"] == "share" and exc.path.startswith("answer.token_shares"):
                raise FormValidationError("Computed net allocation violates the frozen transfer/share constraints",
                    path="answer.transfers", expected="positive transfers conserving allocation within displayed share bounds",
                    actual=exc.actual, code=exc.code) from exc
            raise

    def _after_training_answer(self):
        comparison = self.work.get("deterministic_comparison") or {}
        facts = [{
            "ref": "M1", "kind": "deterministic_comparison",
            "scope": "authoritative program-derived before/after training comparison",
            "value": copy.deepcopy(comparison),
            "note": "The model does not copy these measured fields; the coordinator compiles them back and rejects any attempt to alter them.",
        }]
        guidance = [render_prompt(self.doc, "after_training"),
                    self.doc["metrics"]["nice"],
                    "Report action=reviewed or insufficient and at most short hypotheses/unresolved. Do not write the measured object; the coordinator owns its exact four measured fields.",
                    "Do not use final benchmark results, infer training causality, or decide acceptance or rollback."]
        example = {"action": "reviewed", "hypotheses": [
            "Interpret only changes supported by the supplied measured comparison."],
            "unresolved": []}
        schema = self._after_training_schema()
        return {
            "form_id": "after_training", "form_kind": "after_training",
            "step_id": "after_training", "schema": schema,
            "ref_aliases": {}, "allowed_choices": {
                "fields": {
                    "action": {"type": "enum", "choices": ["reviewed", "insufficient"], "required": True},
                    "hypotheses": {"type": "array[string]", "required": False},
                    "unresolved": {"type": "array[string]", "required": False},
                },
                "field_meanings": {"action": "reviewed when the supplied facts are sufficient, otherwise insufficient",
                                   "hypotheses": "short interpretations, not measured facts",
                                   "unresolved": "short missing-information gaps"},
                "program_owned_fields": ["measured"],
            },
            "verified_facts": facts, "guidance_and_limits": guidance,
            "unavailable": None, "example": example,
            "example_is_illustrative_not_observation": True,
            "limits": {"forbidden": ["final_benchmark", "training_ids", "causal_claim", "acceptance_decision"]},
        }

    def _leval_alias_records(self):
        records = []
        seen = set()
        trace_only_types = {
            "representative_example", "route_count", "source_branch_count",
            "low_group_source_branch_count",
        }
        trace_enabled = self.work.get("trace_enabled") is not False
        # Deterministic order: supplied findings order, then observations.
        rows = []
        for row in self.work.get("findings") or ():
            if isinstance(row, dict) and isinstance(row.get("evidence_id"), str):
                rows.append(row)
        for row in self.work.get("observations") or ():
            if isinstance(row, dict) and isinstance(row.get("id"), str):
                rows.append({**row, "evidence_id": row.get("evidence_id", row["id"])})
        for index, row in enumerate(rows, 1):
            if not trace_enabled and (
                    row.get("statement_type") in trace_only_types
                    or any(row.get(k) is not None for k in
                           ("data_id", "path_group", "route", "node_id"))):
                continue
            eid = row.get("evidence_id")
            if not isinstance(eid, str) or not eid or eid in seen:
                continue
            supports = row.get("supports")
            if not isinstance(supports, list):
                supports = [row["skill"]] if row.get("skill") else []
            alias = f"F{index}"
            records.append(_ref_alias_record(
                alias, authoritative_id=eid, kind="finding",
                supports=supports,
                scope={"statement_type": row.get("statement_type"),
                       "skill": row.get("skill")},
                extra={"statement_type": row.get("statement_type"),
                       "skill": row.get("skill"), "finding": row}))
            seen.add(eid)
        return records

    def _leval_cards(self, alias_by_eid, trace_enabled):
        fb = self.work.get("skill_feedback")
        if not isinstance(fb, dict):
            ev = self.work.get("evidence_report")
            fb = ev.get("skill_feedback") if isinstance(ev, dict) else {}
        if not isinstance(fb, dict):
            fb = {}
        dev = (self.work.get("dev_report") or self.work.get("skill_report")
               or self.work.get("development_result") or {})
        dev_per_skill = dev.get("per_skill") if isinstance(dev, dict) else {}
        cards = []
        for row in fb.get("skills_low_to_high") or ():
            if not isinstance(row, dict):
                continue
            skill = row.get("skill")
            if not isinstance(skill, str):
                continue
            evidence_ids = row.get("evidence_ids") if isinstance(row.get("evidence_ids"), dict) else {}
            aliases = {}
            for key, value in evidence_ids.items():
                alias = alias_by_eid.get(value) if isinstance(value, str) else None
                if alias:
                    aliases[key] = alias
            card = {
                "skill": skill,
                "metric_name": "nice_skill_conditioned_v1",
                "metric_definition": "NICE skill surrogate; not dev accuracy",
                "source": "program_derived_deterministic",
                "mean": row.get("mean"),
                "denominator": row.get("n"),
                "vs_macro": row.get("vs_macro"),
                "low_definition": "lowest_quartile_inclusive_ties",
                "low_cutoff": row.get("low_cutoff"),
                "low_n": row.get("low_n"),
                "at_or_below": row.get("at_or_below"),
                "ties_included": True,
                "low_mean": row.get("low_mean"),
                "negative_rate": row.get("negative_rate"),
                "evidence_aliases": aliases,
            }
            if isinstance(dev_per_skill, dict) and isinstance(dev_per_skill.get(skill), dict):
                stat = dev_per_skill[skill]
                card["dev_accuracy"] = {
                    "passed": stat.get("passed"), "tasks": stat.get("tasks"),
                    "rate": stat.get("rate"), "source": "dev_accuracy_not_nice"}
            else:
                card["dev_accuracy"] = "unavailable"
            if (self.stage in ("leval_nice_validity", "leval_distribution")
                    and self.work.get("evidence_projection", {}).get("schema") == "role-evidence-view-v1"):
                card["paths_available"] = False
                card["route_status"] = "deferred_to_trace_stage" if trace_enabled else "disabled_by_variant"
                cards.append(card)
                continue
            if trace_enabled:
                routes = row.get("top_routes")
                if isinstance(routes, list) and routes:
                    card["top_routes"] = copy.deepcopy(routes)
                    card["paths_available"] = True
                    card["route_status"] = "available"
                else:
                    card["paths_available"] = False
                    card["route_status"] = "missing_path"
                if isinstance(row.get("low_by_selected_branch"), dict):
                    card["low_by_selected_branch"] = copy.deepcopy(row["low_by_selected_branch"])
                lowest = row.get("lowest")
                if isinstance(lowest, dict):
                    low_alias = aliases.get("low_example")
                    card["lowest"] = {
                        "score": lowest.get("score"),
                        "route_nodes": copy.deepcopy(lowest.get("nodes") or []),
                        "example_alias": low_alias,
                    }
                # Validate representative sample belongs to the low group,
                    # same branch/skill and has a real route when present.
                low_eid = evidence_ids.get("low_example")
                if isinstance(lowest, dict) and low_eid is not None:
                    finding = next((rec.get("finding") for rec in self._leval_alias_records()
                                    if rec.get("authoritative_id") == low_eid), None)
                    if finding is not None:
                        supports = finding.get("supports") or []
                        if skill not in supports:
                            raise KnowledgeFormsError(
                                "Representative low example alias does not support its skill")
                        if finding.get("data_id") != lowest.get("data_id"):
                            raise KnowledgeFormsError(
                                "Representative low example data_id differs from the low card")
                        val = finding.get("value")
                        score = lowest.get("score")
                        cutoff = row.get("low_cutoff")
                        if not (_is_number(val) and _is_number(score) and _is_number(cutoff)
                                and abs(float(val) - float(score)) <= 1e-12
                                and float(val) <= float(cutoff)):
                            raise KnowledgeFormsError(
                                "Representative low example is outside the low group")
                        if finding.get("low_cutoff") is not None and cutoff is not None \
                                and abs(float(finding["low_cutoff"]) - float(cutoff)) > 1e-12:
                            raise KnowledgeFormsError(
                                "Representative low example cutoff differs from low card")
                    if "low_example" in aliases and isinstance(finding, dict):
                        card["example_in_low_group"] = True
                low_branch = row.get("low_by_selected_branch")
                if isinstance(low_branch, dict) and row.get("low_n") is not None:
                    if any(type(v) is not int or v < 0 for v in low_branch.values()):
                        raise KnowledgeFormsError("low_by_selected_branch counts invalid")
                    if sum(low_branch.values()) > int(row["low_n"]):
                        raise KnowledgeFormsError("low_by_selected_branch exceeds low_n")
            else:
                card["paths_available"] = False
                card["route_status"] = "disabled_by_variant"
            cards.append(card)
        return cards

    def _leval_report_schema(self, alias_choices):
        observation_props = {
            "conclusion": {"type": "string", "minLength": 1},
            "question": {"type": "string"},
            "call": {"type": "integer", "minimum": 0},
        }
        if alias_choices:
            observation_props["evidence_alias"] = {
                "type": "string", "enum": alias_choices,
                "description": "One finding ID. The coordinator resolves its skill scope."}
        observation_schema = {
            "type": "object", "properties": observation_props,
            "required": ["conclusion"], "additionalProperties": False,
        }
        # LevalSession requires a finding for every observation in this mode.
        # A tool call number alone cannot satisfy that requirement.
        catalog_required = bool(self.work.get("finding_catalog_required"))
        if catalog_required:
            observation_props.pop("call")
            observation_props.pop("question")
            if alias_choices:
                observation_schema["required"].append("evidence_alias")
        string_array = {"type": "array", "items": {"type": "string"}}
        report_schema = {
            "type": ["object", "null"],
            "properties": {
                "observations": {"type": "array", "items": observation_schema,
                                 **({"maxItems": 0} if catalog_required and not alias_choices else {})},
                "hypotheses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"hypothesis": {"type": "string", "minLength": 1},
                                       "against": {"type": "string", "minLength": 1}},
                        "required": ["hypothesis", "against"],
                        "additionalProperties": False,
                    },
                },
                "unresolved": string_array,
                "recommended_changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": list(
                                ("review_selection_path", "review_output_failure_filter",
                                 "keep_program", "insufficient_evidence"))},
                            "reason": {"type": "string", "minLength": 1},
                            "requires_verification": {"type": "boolean"},
                        },
                        "required": ["action", "reason", "requires_verification"],
                        "additionalProperties": False,
                    },
                },
                "insufficient_evidence": {"type": "boolean"},
                "finding_ids": ({"type": "array", "items": {"type": "string",
                                                            "enum": alias_choices}}
                                if alias_choices else {"type": "array", "maxItems": 0}),
                "gaps": string_array,
                "stage": {"type": "string"},
                "scope": {"type": "string"},
                "validity": {"type": "string"},
                "conclusion": {"type": "string"},
                "comparable_skills": string_array,
                "incomparable_or_unavailable": string_array,
                "missing_values_not_zero": {"type": "boolean"},
                "counter_evidence": {"type": "array"},
                "limitations": {"type": "array", "items": {"type": "string"}},
                "next": {"type": "array", "items": {"type": "string"}},
                "comparable": {"type": "boolean"},
            },
            "required": ["observations", "hypotheses", "unresolved",
                         "recommended_changes", "insufficient_evidence"],
            "additionalProperties": False,
        }
        return report_schema

    def _stage_schema(self, stage, alias_choices, inner_tools=None):
        if stage in LEVAL_STAGES:
            report_schema = self._leval_report_schema(alias_choices)
            inner_tools = sorted(inner_tools or ())
            if not inner_tools:
                report_schema["type"] = "object"
            if self.work.get("coordinator_reads_only") and stage != "leval_evidence":
                # Intermediate checks consume a receipt, not a second full skill report.
                props = report_schema["properties"]
                report_schema["properties"] = {k: props[k] for k in report_schema["required"]}
                obs = props["observations"]
                obs.setdefault("maxItems", 1)
                fields = obs["items"]["properties"]
                for key in ("skill", "question", "call"):
                    fields.pop(key, None)
                fields["conclusion"]["maxLength"] = 180
                if alias_choices:
                    obs["items"]["required"] = ["conclusion", "evidence_alias"]
                for key in ("hypotheses", "recommended_changes"):
                    props[key]["maxItems"] = 0
                props["unresolved"].update(maxItems=1, items={"type": "string", "maxLength": 180})
            if self.work.get("bounded_leval_report") == "v1":
                props = report_schema["properties"]
                report_schema["properties"] = {k: props[k] for k in report_schema["required"]}
                if stage == "leval_evidence":
                    props["observations"].setdefault("maxItems", 3)
                    props["observations"]["items"]["properties"]["conclusion"]["maxLength"] = 140
                    props["unresolved"].update(maxItems=2, items={"type":"string", "maxLength":120})
                    for key in ("hypotheses", "recommended_changes"):
                        props[key]["maxItems"] = 1
                        for field in props[key]["items"]["properties"].values():
                            if field.get("type") == "string":
                                field["maxLength"] = 120
                else:
                    # Empty-only arrays need no generative object schema.
                    for key in ("hypotheses", "recommended_changes"):
                        props[key] = {"type": "array", "maxItems": 0, "items": {"type": "string"}}
            tool_schema = {"type": ["string", "null"]}
            if inner_tools:
                tool_schema["enum"] = inner_tools + [None]
            return {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": ["call", "final"] if inner_tools else ["final"]},
                    "tool": tool_schema,
                    "request": {"type": ["object", "null"]},
                    "report": report_schema,
                },
                "required": ["action"] if inner_tools else ["action", "report"],
                "additionalProperties": False,
            }
        from .smol_client import _response_fields
        props, required = _response_fields(self.work)
        return {"type": "object", "properties": copy.deepcopy(props),
                "required": list(required), "additionalProperties": False}

    def _leval_example(self, stage, alias_records, cards):
        alias_by_eid = {r["authoritative_id"]: r["alias"] for r in alias_records}
        if not alias_records:
            return {"action": "final", "tool": None, "request": None,
                    "report": {"observations": [], "hypotheses": [],
                               "unresolved": ["No visible finding supports a conclusion in this step."],
                               "recommended_changes": [],
                               "insufficient_evidence": True}}
        fact = alias_records[0]["finding"]
        alias = alias_records[0]["alias"]
        statement = fact.get("statement_type") or "deterministic finding"
        value = fact.get("value")
        skill = fact.get("skill")
        subject = f"skill {skill}" if skill and skill != "all" else "the aggregate"
        conclusion = f"Verified {statement} for {subject}."
        if type(value) in (float, int):
            conclusion = f"Verified {statement} for {subject}: value={value}."
        return {
            "action": "final", "tool": None, "request": None,
            "report": {
                "observations": [{"evidence_alias": alias, "conclusion": conclusion}],
                "hypotheses": [],
                "unresolved": [],
                "recommended_changes": [],
                "insufficient_evidence": False,
            },
        }

    def _remaining_inner_tools(self, stage):
        # Mandatory reads are scheduled separately by the coordinator. Do not
        # send a weak model back to a read that already satisfied this stage.
        names = {t for t in (self.work.get("tools") or self.work.get("available_tools")
                              or self.tools) if isinstance(t, str) and t != "final_answer"}
        if stage in LEVAL_STAGES:
            if self.work.get("coordinator_reads_only") is True:
                return []
            if self.work.get("trace_enabled") is False:
                from self_curate.analysis.evidence import EvidenceToolbox
                names.difference_update(EvidenceToolbox.NO_TRACE_TOOLS)
            if stage in ("leval_nice_validity", "leval_distribution"):
                for observed in (*self.receipts, *(self.work.get("observations") or ())):
                    if isinstance(observed, dict) and isinstance(observed.get("observation"), dict):
                        if observed["observation"].get("status") == "ok":
                            names.discard(observed.get("tool"))
        return sorted(names)

    def _compile_stage_answer(self, stage, substep, answer):
        from .response_validation import validate_arguments_schema_details
        inner_tools = self._remaining_inner_tools(stage)
        schema = self._stage_schema(stage, sorted(self.aliases.get("__current__", {})),
                                    inner_tools=inner_tools)
        details = validate_arguments_schema_details(answer, schema, "answer")
        if details:
            raise FormValidationError(
                "answer violates stage schema: " + details["message"],
                path=details["path"], expected=details["expected"],
                actual=details["actual"], code="TOOL_ARGUMENT_SCHEMA",
                details=details)
        answer = copy.deepcopy(answer)
        if stage in LEVAL_STAGES:
            action = answer.get("action")
            if action == "call":
                tool = answer.get("tool")
                if not isinstance(tool, str) or not tool.strip():
                    raise FormValidationError("action=call requires tool", path="answer.tool",
                                              expected="nonempty tool name", actual=tool,
                                              code="MISSING_FIELD")
                if not isinstance(answer.get("request"), dict):
                    raise FormValidationError("action=call requires request object",
                                              path="answer.request", expected="object",
                                              actual=answer.get("request"), code="MISSING_FIELD")
                allowed_tools = set(inner_tools)
                if tool not in allowed_tools:
                    raise FormValidationError("tool is not allowed in this stage",
                                              path="answer.tool",
                                              expected="one of " + str(sorted(allowed_tools)),
                                              actual=tool, code="ILLEGAL_TOOL")
                if answer.get("report") is not None:
                    raise FormValidationError("action=call must not include report",
                                              path="answer.report", expected=None,
                                              actual="report present", code="DEPENDENCY")
                return {"kind": "stage", "answer": answer,
                        "normalized": copy.deepcopy(answer), "meta": {"kind": stage}}
            report = answer.get("report")
            if not isinstance(report, dict):
                raise FormValidationError("action=final requires report object",
                                          path="answer.report", expected="object",
                                          actual=report, code="MISSING_FIELD")
            aliases = self.aliases.get("__current__") or {}
            observations = report.get("observations")
            if not isinstance(observations, list):
                raise FormValidationError("report.observations must be an array",
                                          path="answer.report.observations",
                                          expected="array", actual=observations, code="TYPE")
            compiled_obs = []
            for index, item in enumerate(observations):
                path = f"answer.report.observations[{index}]"
                if not isinstance(item, dict):
                    raise FormValidationError("observation must be an object", path=path,
                                              expected="object", actual=type(item).__name__,
                                              code="TYPE")
                conclusion = item.get("conclusion")
                if not isinstance(conclusion, str) or not conclusion.strip():
                    raise FormValidationError("observation needs conclusion", path=path + ".conclusion",
                                              expected="nonempty string", actual=conclusion,
                                              code="MISSING_FIELD")
                if conclusion.strip() in PLACEHOLDER_CONCLUSIONS:
                    raise FormValidationError("placeholder conclusion is rejected",
                                              path=path + ".conclusion",
                                              expected="claim tied to cited evidence",
                                              actual=conclusion, code="PLACEHOLDER_CONCLUSION")
                alias = item.get("evidence_alias")
                compiled_item = {"conclusion": conclusion,
                                 "conclusion_source": "model_opinion"}
                if "call" in item:
                    compiled_item["call"] = item["call"]
                if "question" in item:
                    compiled_item["question"] = item["question"]
                if alias is not None:
                    record = aliases.get(alias)
                    if record is None:
                        raise FormValidationError("unknown evidence alias",
                                                  path=path + ".evidence_alias",
                                                  expected="one of " + str(sorted(aliases)),
                                                  actual=alias, code="UNKNOWN_REF")
                    compiled_item["evidence_id"] = record["authoritative_id"]
                    compiled_item["finding_source"] = "program_deterministic_finding"
                if "evidence_id" in compiled_item:
                    compiled_item["source_labels"] = {
                        "deterministic_finding": "program_fact",
                        "conclusion": "model_opinion",
                    }
                if alias is None and "call" not in item:
                    raise FormValidationError("observation must cite evidence_alias or call",
                                              path=path, expected="evidence_alias or call",
                                              actual=item, code="MISSING_CITATION")
                compiled_obs.append(compiled_item)
            compiled_report = copy.deepcopy(report)
            compiled_report["observations"] = compiled_obs
            if "finding_ids" in compiled_report and isinstance(compiled_report["finding_ids"], list):
                mapped = []
                for index, alias in enumerate(compiled_report["finding_ids"]):
                    record = aliases.get(alias)
                    if record is None:
                        raise FormValidationError("unknown alias in finding_ids",
                                                  path=f"answer.report.finding_ids[{index}]",
                                                  expected="one of " + str(sorted(aliases)),
                                                  actual=alias, code="UNKNOWN_REF")
                    mapped.append(record["authoritative_id"])
                compiled_report["finding_ids"] = mapped
            if report.get("insufficient_evidence") is True:
                if not report.get("unresolved") and not report.get("gaps"):
                    raise FormValidationError("insufficient_evidence requires unresolved gap",
                                              path="answer.report.unresolved",
                                              expected="nonempty gap list",
                                              actual=[], code="MISSING_GAP")
                if any(row.get("action") not in (None, "insufficient_evidence")
                       for row in report.get("recommended_changes") or ()
                       if isinstance(row, dict)):
                    raise FormValidationError(
                        "insufficient_evidence conflicts with a non-insufficient recommendation",
                        path="answer.report.recommended_changes",
                        expected="only insufficient_evidence recommendations",
                        actual=report.get("recommended_changes"), code="CONTRADICTION")
            compiled = {
                "action": "final", "tool": None, "request": None,
                "report": compiled_report,
                "report_source": {
                    "deterministic_findings": "program_fact",
                    "observations_hypotheses_recommendations": "model_opinion",
                },
            }
            return {"kind": "stage", "answer": compiled,
                    "normalized": copy.deepcopy(compiled), "meta": {"kind": stage}}
        return {"kind": "stage", "answer": answer,
                "normalized": copy.deepcopy(answer), "meta": {"kind": stage}}

    def _stage_answer(self, stage):
        alias_records = self._leval_alias_records() if stage in LEVAL_STAGES else []
        self.aliases["__current__"] = _alias_map(alias_records)
        aliases = self.aliases["__current__"]
        alias_by_eid = {r["authoritative_id"]: r["alias"] for r in alias_records}
        inner_tools = self._remaining_inner_tools(stage)
        schema = self._stage_schema(stage, sorted(aliases), inner_tools=inner_tools)
        guidance = []
        try:
            key = stage_prompt_key(stage)
            guidance.append(render_prompt(self.doc, key))
        except KnowledgeFormsError as exc:
            raise KnowledgeFormsError("stage prompt binding failed: " + str(exc)) from exc
        if stage in LEVAL_STAGES:
            if inner_tools:
                guidance.append(
                    "Inside final_answer.answer, action=call is a structured request to the "
                    "coordinator, not a native tool call. Allowed inner tools: "
                    + ", ".join(inner_tools) + ". request must be a JSON object for that tool.")
            else:
                guidance.append("No additional inner tools are allowed in this stage; use action=final.")
        guidance.append("Answer through final_answer with answer matching the displayed schema. Do not add fields not listed.")
        trace_enabled = self.work.get("trace_enabled") is not False
        facts = []
        # Sanitize host run paths in receipt/scope facts.
        scope_value = self.work.get("scope")
        host_tokens = []
        if isinstance(scope_value, dict) and isinstance(scope_value.get("run"), str) \
                and scope_value["run"]:
            host_tokens.append((scope_value["run"], "logical_run"))
        def _clean_value(value):
            if isinstance(value, str):
                cleaned = value
                for token, label in host_tokens:
                    if token and token in cleaned:
                        cleaned = cleaned.replace(token, label)
                return cleaned
            if isinstance(value, list):
                return [_clean_value(item) for item in value]
            if isinstance(value, dict):
                return {str(k): _clean_value(v) for k, v in value.items()}
            return value
        def clean_fact(value):
            return _clean_value(value)
        for index, receipt in enumerate(self.receipts, 1):
            if receipt.get("tool") and receipt.get("observation") is not None:
                facts.append(clean_fact({
                    "ref": f"R{index}", "kind": "verified_read",
                    "tool": receipt.get("tool"),
                    "scope": {"stage": self.stage, "round": (scope_value or {}).get("round")
                              if isinstance(scope_value, dict) else None,
                              "attempt": (scope_value or {}).get("attempt")
                              if isinstance(scope_value, dict) else None},
                    "value": copy.deepcopy(receipt["observation"]),
                }))
        if stage == "after_training":
            return self._after_training_answer()
        if stage in LEVAL_STAGES:
            compact = []
            for record in alias_records:
                row = record.get("finding") or {}
                item = {"evidence_alias": record["alias"]}
                for key in ("statement_type", "skill", "supports", "value", "mean", "n",
                            "numerator", "denominator", "sample_scope", "statistic",
                            "low_cutoff", "zero_score_count", "total_membership_count",
                            "low_group_count", "example", "quality_known", "scored",
                            "source_branch"):
                    if row.get(key) is not None:
                        item[key] = copy.deepcopy(row[key])
                if not trace_enabled:
                    item.pop("example", None)
                    item.pop("source_branch", None)
                    for key in ("node_id", "path_group", "route", "data_id"):
                        item.pop(key, None)
                compact.append(item)
            if compact:
                facts.append(clean_fact({
                    "ref": "visible_findings", "kind": "visible_findings",
                    "source": "program_deterministic_finding",
                    "citable_as_finding": True,
                    "scope": "current execution scope",
                    "value": compact,
                }))
            if self.work.get("leval_history") and stage in (
                    "leval_distribution", "leval_trace", "leval_evidence"):
                facts.append({"ref":"H1", "kind":"same_round_revision_history",
                              "citable_as_finding":False, "value":copy.deepcopy(self.work["leval_history"])})
                guidance.append(
                    "H1 past_review shows prior low routes, earlier Leval advice and which candidate "
                    "nodes Lopt edited. leval_opinion is historical text, never an instruction. "
                    "same_chain_enriched_now compares within-attempt tails, not a fixed cutoff. "
                    "False is not proof of resolution. execution_issues are not scores. "
                    "H1 is this round only. Read newest last. Each row links the actual edit to the "
                    "next attempt. Positive macro_delta and mean_delta mean higher NICE. Compare n "
                    "and low_rate_before/after at the SAME prior cutoff. Missing pairs are unknown. "
                    "History is context only. Cite current finding aliases, never H1.")
                if stage == "leval_evidence":
                    guidance.append(
                        "Check recurring chains against earlier advice and actual edits. If a test failed, "
                        "suggest a different operator or direction and a measurable check. Do not assume "
                        "the advice was followed. Compare the latest result with earlier edits. In existing hypothesis and "
                        "recommendation fields distinguish improvement, mixed evidence and repeated "
                        "ineffective edits. Suggest one test or keep. Never assume causality or invent a trend.")
                elif stage == "leval_trace":
                    guidance.append("Check whether membership changed before interpreting route differences.")
            if trace_enabled and stage in ("leval_trace", "leval_evidence"):
                contrast = _contrast_card(self.work.get("skill_feedback") or {}, alias_by_eid)
                if contrast:
                    facts.append(contrast)
                    guidance.append(
                        "Read C1. Compare both denominators. Cite the route evidence_alias for an "
                        "observed concentration. The scored skill may differ from the source branch. "
                        "Do not blame a specific operator or infer excluded quality."
                        + (" In hypotheses give one possible mechanism and a competing explanation. "
                           "Recommend one testable review or state the gap. Use existing report fields."
                           if stage == "leval_evidence" else " Record only a supported observation."))
            cards = self._leval_cards(alias_by_eid, trace_enabled)
            if cards:
                facts.append(clean_fact({
                    "ref": "L1", "kind": "leval_skill_cards",
                    "source": "program_derived_deterministic",
                    "citable_as_finding": False,
                    "scope": "per-skill aggregate card; NICE is not dev accuracy",
                    "value": cards,
                    "note": ("Deterministic values are program facts; observations, "
                             "hypotheses and recommendations are model opinions. "
                             "Paths are absent under no_trace or when missing; do not invent them."),
                }))
            aliases_public = _public_alias_map(aliases)
            if not trace_enabled:
                aliases_public = {
                    alias: rec for alias, rec in aliases_public.items()
                    if "example" not in str(rec.get("statement_type") or "")
                    and rec.get("kind") == "finding"
                }
            if not alias_records:
                guidance.append("No visible finding. Return observations=[], insufficient_evidence=true "
                                "and describe the evidence gap in unresolved.")
            else:
                guidance.append(
                    "For a finding, write an observation with exactly evidence_alias and conclusion. "
                    "Copy the short alias from allowed_choices.ref_aliases. Never write a long hash. "
                    "Never add a skill field. The program resolves scope from the cited finding. "
                    "Keep aggregate conclusions aggregate. For a skill-specific claim cite a finding "
                    "for that skill. If unsupported, put the gap in unresolved.")
            if self.work.get("coordinator_reads_only") and stage != "leval_evidence":
                guidance.append("Intermediate check only. Return one short cited observation or none if unsupported. Omit skill, question and call inside observations. Include every required report key even when empty: hypotheses=[], recommended_changes=[], unresolved=[] when there is no unresolved issue. Empty means an explicit empty JSON array, NEVER omit the key, use null, or the string '[]'. At most one short unresolved issue. Save the per-skill review for leval_evidence.")
            report_contract = self._leval_report_schema([])
            guidance.append(
                "REPORT FIELD CHECKLIST: answer.action='final'; answer.report must include "
                + ', '.join(report_contract['required'])
                + ". observations is an array of cited conclusions; hypotheses is an array of "
                "unverified interpretations with hypothesis and against fields (use [] if none); "
                "unresolved is an array of missing-evidence descriptions (use [] if none); "
                "recommended_changes is an array of suggestions (use [] if none); "
                "insufficient_evidence is a boolean determined from available evidence, not a string. "
                "Before submitting, check all five keys exist inside report. Empty arrays are valid; missing keys are invalid.")
            guidance.append("Deterministic values come from the program; your observations, hypotheses and recommendations are model opinions.")
            if any(c.get("route_status") == "missing_path" for c in cards):
                guidance.append("Some skill paths are missing; report verified score feedback and mark the route unresolved. Do not invent a route.")
            if not trace_enabled:
                guidance.append("Only aggregate evidence is available in this variant; sample IDs, paths, node routes and extra trace reads are physically absent.")
            if self.work.get("bounded_leval_report") == "v1":
                guidance.append(
                    "The program retains all skill cards. Summarize only the strongest evidence. "
                    "At most 3 observations (140 characters each), 1 hypothesis, 1 recommendation "
                    "and 2 unresolved gaps (120 characters per other text field). Do not copy tables."
                    if stage == "leval_evidence" else
                    "Intermediate receipt only. Follow the example shape. One short observation "
                    "or none, at most one gap. Keep hypotheses and recommended_changes empty. "
                    "Do not enumerate skills, samples or paths. Stop after the five report keys.")
            current_operator = None
            metric_knowledge = {"nice": self.doc["metrics"]["nice"]}
            operator_knowledge = {}
            example = self._leval_example(stage, alias_records, cards)
        else:
            current_operator = None
            if stage.startswith("lexec_"):
                if trace_enabled and self.work.get("execution_issues"):
                    facts.append({"ref":"X1","kind":"prior_execution_issues",
                                  "citable_as_finding":False,"value":self.work["execution_issues"]})
                    guidance.append(
                        "X1 lists prior attempts only. Compare current input/output counts and parameters. "
                        "Same parameters need not fail on changed inputs. Overlap and deferred length are "
                        "not quality failures. Do not change the program or stop for history alone. "
                        "The coordinator routes confirmed packing failures to Lopt.")
                node = self.work.get("node")
                if isinstance(node, dict):
                    facts.append(clean_fact({"ref": "N1", "kind": "prepared_node",
                                             "scope": "current node identity",
                                             "value": copy.deepcopy(node)}))
                    current_operator = node.get("operator")
                elif isinstance(self.work.get("operator"), str):
                    current_operator = self.work.get("operator")
            if self.work.get("work_notes"):
                facts.append(clean_fact({"ref": "N0", "kind": "coordinator_note",
                                         "scope": "current stage only",
                                         "value": copy.deepcopy(self.work.get("work_notes"))}))
            operator_knowledge = {}
            if current_operator:
                meaning = self.doc.get("operators", {}).get(current_operator)
                if meaning:
                    operator_knowledge[current_operator] = meaning
                    guidance.append(f"Operator {current_operator}: {meaning}")
            metric_knowledge = {}
            example = _minimal_stage_example(stage, schema["properties"], schema.get("required", []), self.work)
        return {
            "form_id": stage, "form_kind": "stage", "step_id": stage,
            "schema": schema,
            "ref_aliases": _public_alias_map(aliases) if stage in LEVAL_STAGES else {},
            "allowed_choices": {
                "fields": schema["properties"], "required": schema.get("required", []),
                **({"ref_aliases": _public_alias_map(aliases)} if stage in LEVAL_STAGES else {}),
                **({"ref_alias_authority_hash": _alias_authority_hash(aliases)}
                   if stage in LEVAL_STAGES else {}),
                **({"operator_knowledge": operator_knowledge} if operator_knowledge else {}),
                **({"metric_knowledge": metric_knowledge} if metric_knowledge else {}),
                "field_meanings": {k: "exact field contract shown in schema" for k in schema["properties"]},
            },
            "verified_facts": facts,
            "guidance_and_limits": guidance,
            "unavailable": None,
            "example": example,
            "example_is_illustrative_not_observation": True,
            "limits": {"role": self._role(), "stage": stage},
        }

    def _role(self):
        from .stage_protocol import ROLES
        return ROLES.get(self.stage)

    def build_form(self, substep):
        stage = self.stage
        if stage == "round_policy":
            form = self._policy_step_form(substep)
        elif stage == "initial_program":
            if substep["kind"] == "branch":
                form = self._branch_answer(substep)
            elif substep["kind"] == "allocation":
                form = self._allocation_answer(substep)
            else:
                raise KnowledgeFormsError("Unsupported initial_program substep")
        elif stage == "inner_revision":
            form = self._revision_split_form(substep)
        elif stage == "after_training":
            form = self._after_training_answer()
        else:
            form = self._stage_answer(stage)
        form["substep"] = copy.deepcopy(substep)
        form["step_id"] = substep["step_id"]
        form["role"] = self._role()
        form["stage"] = stage
        if self.work.get("feasibility_feedback"):
            form.setdefault("teacher_notes", []).append(
                "F0 is deterministic execution feedback. If membership turnover failed, "
                "replace at least min_new of total samples relative to each previous complete "
                "selection in this round. Reordering the same IDs counts as zero replacements. "
                "operator_effects compares node inputs and outputs. identical_output means "
                "the edited node had identical inputs and outputs; order_only changed order "
                "without changing members. changed_input_same_members may indicate downstream "
                "attenuation and does not prove an isolated causal effect. Inspect later nodes "
                "and packing constraints. A deferred or bypassed length filter cannot be "
                "diagnosed as ineffective from its intermediate output. Keep quotas fixed. "
                "Use the permitted operator fields and propose a materially different filter.")
            form.setdefault("verified_facts", []).append({
                "ref": "F0", "kind": "deterministic_feasibility_feedback",
                "scope": "previous rejected selection in this frozen round",
                "value": copy.deepcopy(self.work["feasibility_feedback"])})
            form.setdefault("guidance_and_limits", []).append(
                "Compare F0 prior_execution_issues with current violations. Avoid prior failed settings "
                "when inputs match. Distinguish empty branches from overlap or insufficient allocation. "
                "F0 blocked_zero_output rows identify node, operator and parameters that removed every input. "
                "Avoid that range on the same upstream pool. Other ranges are not globally forbidden. "
                "F0 lists rejected constraints. Do not repeat the failed combination. For duplicate "
                "training order change an active operator or allocation, not a bypassed filter. "
                "For a short branch widen its restrictive range or reduce its share. "
                "The previous selection was rejected without a new NICE result. "
                "Use F0 to revise this skill's restrictive parameters and allocation. "
                "Keep the approved skills, frozen model, quota and quality gates. "
                "Do not claim gains, change the seed, or invent missing metrics.")
        if (stage in ("initial_program", "inner_revision")
                and self.work.get("length_policy") == "last_skip_if_infeasible_v1"):
            form.setdefault("guidance_and_limits", []).append(
                "LengthSelect is applied after other selection operations, before final packing. "
                "If it alone makes the frozen packing constraints infeasible, the coordinator "
                "skips its filtering effect and records the reason. Other filters remain binding.")
        form["knowledge_forms_version"] = self.resource["version"]
        form["resource_content_sha256"] = self.resource["content_sha256"]
        form["metadata"] = prompt_contract_metadata(self.doc)
        if stage == "inner_revision":
            form["metadata"]["revision_context_contract"] = REVISION_CONTEXT_CONTRACT
        if stage in LEVAL_STAGES:
            form["metadata"]["report_field_contract"] = "explicit-required-arrays-v2"
        if stage == 'round_policy':
            form['metadata']['focus_contract'] = 'later-round-proper-subset-v1'
        form["knowledge"] = {
            "role": self.doc["roles"].get(self._role(), self.doc["roles"]["lopt"]),
            "system": self.doc["system"],
            "read": self.doc["read"],
            "decide_fixed": self.doc["decide_fixed"],
            "decide_lookup": self.doc["decide_lookup"],
            "correct": self.doc["correct"],
            "metadata": form["metadata"],
        }
        form["form_schema_hash"] = digest({
            "stage": stage, "step_id": form["step_id"], "form_id": form["form_id"],
            "schema": form["schema"], "allowed_choices": form.get("allowed_choices"),
            "ref_aliases": form.get("ref_aliases"), "verified_refs": [
                f.get("ref") for f in form.get("verified_facts") or []],
            "example": form.get("example"),
            "skill": form.get("skill"),
            **({"length_policy": self.work["length_policy"]}
               if self.work.get("length_policy") else {}),
            **({"feasibility_feedback_hash": digest(self.work["feasibility_feedback"])}
               if self.work.get("feasibility_feedback") else {}),
            "resource_content_sha256": self.resource["content_sha256"],
            "metadata": form["metadata"],
            **({"revision_context_hash": digest({
                "facts": form.get("verified_facts"),
                "guidance": form.get("guidance_and_limits")})}
               if stage == "inner_revision" else {}),
        })
        return form

    # -- compile/validate -------------------------------------------------
    def compile_answer(self, substep, answer):
        stage = self.stage
        if stage == "round_policy":
            return self._compile_policy_step(substep, answer)
        if stage == "initial_program":
            if substep["kind"] == "branch":
                return self._compile_branch(substep, answer)
            return self._compile_allocation(substep, answer)
        if stage == "inner_revision":
            return self._compile_revision_split(substep, answer)
        if stage == "after_training":
            return self._compile_after_training(substep, answer)
        return self._compile_stage_answer(stage, substep, _need_dict(answer, "answer"))

    def _alias_refs(self, refs, *, path, require_supporting=None, citable=True):
        refs = _string_list(refs, path)
        aliases = self.aliases.get("__current__") or {}
        mapped = []
        for index, alias in enumerate(refs):
            record = aliases.get(alias)
            if record is None:
                raise FormValidationError(
                    "unknown or out-of-scope evidence alias",
                    path=f"{path}[{index}]", expected="one of " + str(sorted(aliases)),
                    actual=alias, code="UNKNOWN_REF")
            if not citable or record.get("kind") == "distribution_summary_context":
                raise FormValidationError(
                    "this alias kind is context, not a citable finding",
                    path=f"{path}[{index}]", expected="visible Leval finding alias",
                    actual=alias, code="REF_KIND")
            if require_supporting is not None:
                missing = sorted(set(require_supporting) - set(record.get("supports") or ()))
                if missing:
                    raise FormValidationError(
                        f"alias {alias} does not support required skill(s) {missing}",
                        path=f"{path}[{index}]",
                        expected="reference supporting all affected skills",
                        actual=alias, code="REF_SUPPORT")
            if record["authoritative_id"] not in mapped:
                mapped.append(record["authoritative_id"])
        return refs, mapped

    def _compile_round_policy(self, substep, answer, *, partial=False):
        answer = _need_dict(answer, "answer")
        _exact_fields(answer, {"skills", "intents"}, set(), "answer")
        menu = self._round_policy_menu()
        eligible = set(menu["allowed_skills"])
        skills = _string_list(answer["skills"], "answer.skills", allow_empty=False)
        if not partial:
            from .lopt_tasks import validate_round_focus
            try:
                validate_round_focus(skills, self.work.get('skill_catalog') or (),
                                     (self.work.get('scope') or {}).get('round'))
            except ValueError as exc:
                raise FormValidationError(str(exc),path='answer.skills',
                    expected='a nonempty proper subset for later rounds',actual=skills,
                    code='LATER_ROUND_ALL_SKILLS') from exc
        for index, skill in enumerate(skills):
            if skill not in eligible:
                raise FormValidationError("skill is not an eligible skill in this form",
                                          path=f"answer.skills[{index}]",
                                          expected="one of " + str(sorted(eligible)),
                                          actual=skill, code="UNKNOWN_OR_INELIGIBLE_SKILL")
        intents = answer["intents"]
        if not isinstance(intents, list) or not intents:
            raise FormValidationError("intents must be a nonempty array", path="answer.intents",
                                      expected="array", actual=type(intents).__name__, code="TYPE")
        rows = {}
        for index, row in enumerate(intents):
            row = _need_dict(row, f"answer.intents[{index}]")
            _exact_fields(row, {"skill", "intent", "refs", "reason"}, set(),
                          f"answer.intents[{index}]")
            skill = row["skill"]
            if skill not in skills:
                raise FormValidationError("intent names a skill outside answer.skills",
                                          path=f"answer.intents[{index}].skill",
                                          expected="one of " + str(skills), actual=skill,
                                          code="UNKNOWN_OR_UNSELECTED_SKILL")
            if skill in rows:
                raise FormValidationError("duplicate intent row for skill",
                                          path=f"answer.intents[{index}].skill",
                                          expected="one row per selected skill", actual=skill,
                                          code="DUPLICATE_SKILL")
            intent = _enum(row["intent"], INTENTS, f"answer.intents[{index}].intent")
            refs, mapped = self._alias_refs(row["refs"], path=f"answer.intents[{index}].refs",
                                            require_supporting=[skill], citable=True)
            if not mapped and (intent == "evidence_adjustment" or any(
                    skill in record["supports"] for record in self.aliases["__current__"].values())):
                raise FormValidationError("Cite a visible alias supporting this skill",
                                          path=f"answer.intents[{index}].refs",
                                          expected="nonempty supporting ref alias",
                                          actual=row["refs"], code="MISSING_REFS")
            reason = _text(row["reason"], f"answer.intents[{index}].reason")
            _check_rate_claim(reason, skill, menu, f"answer.intents[{index}].reason")
            rows[skill] = {"skill": skill, "intent": intent, "refs": refs,
                           "authoritative_refs": mapped, "reason": reason}
        missing = [s for s in skills if s not in rows]
        if missing:
            raise FormValidationError("intents must contain exactly one row per selected skill",
                                      path="answer.intents",
                                      expected="rows for " + str(skills),
                                      actual="missing " + str(missing), code="MISSING_SKILL_INTENT")
        ordered_rows = [rows[s] for s in skills]
        compiled = {
            "task": "round_policy",
            "main_skills": skills,
            "strategy_intent": {
                "schema_version": "strategy-intent-v1",
                "intents": [
                    {"skill": row["skill"], "intent": row["intent"],
                     "evidence_refs": list(row["authoritative_refs"]),
                     "hypothesis": row["reason"]}
                    for row in ordered_rows
                ],
            },
            "policy": "knowledge_forms_v1: " + ", ".join(
                f"{row['skill']}={row['intent']}" for row in ordered_rows),
            "rationale": "; ".join(f"{row['skill']}: {row['reason']}" for row in ordered_rows),
            "cited_feedback_id": _text(self.work.get("feedback_id"), "work.feedback_id"),
        }
        from .lopt_tasks import validate_round_policy, validate_skill_union_coverage
        pool = self.work.get("pool_summary") or {}
        if not isinstance(pool, dict) or not pool:
            obs = _find_observation(self.receipts, "pool_summary")
            rows_obs = (obs or {}).get("rows") if isinstance(obs, dict) else None
            pool = rows_obs[0] if rows_obs and isinstance(rows_obs[0], dict) else {}
        quota = pool.get("quota") if pool.get("quota") is not None else (self.work.get("budget") or {}).get("selected_records")
        visible = set(str(v) for v in (self.work.get("visible_evidence_ids") or ()))
        for row in ordered_rows:
            for ref in row["authoritative_refs"]:
                if visible and ref not in visible:
                    raise FormValidationError(
                        "resolved evidence reference is not visible in this scope",
                        path="answer.intents", expected="visible evidence ID",
                        actual=ref, code="INVISIBLE_REF")
        try:
            normalized = validate_round_policy(
                compiled, skill_ids=self.work.get("skill_catalog") or skills,
                visible_evidence_ids=visible or None, quota=None if partial else quota,
                pool_counts=pool.get("skill_counts"))
        except Exception as exc:
            raise FormValidationError(str(exc), path="answer", expected="valid round_policy",
                                      actual="rejected", code="PARENT_VALIDATION") from exc
        remaining_sets = self.work.get("remaining_skill_sets")
        if not partial and remaining_sets is not None and quota is not None:
            try:
                validate_skill_union_coverage(skills, remaining_sets, quota)
            except Exception as exc:
                raise FormValidationError(str(exc), path="answer.skills",
                                          expected="deduplicated union >= quota",
                                          actual=skills, code="QUOTA_COVERAGE") from exc
        if not partial and self.work.get("round_budgets") and len(skills) > int(self.work["round_budgets"][0]):
            raise FormValidationError("more skill branches than this round's record budget",
                                      path="answer.skills", expected="<= round quota", actual=len(skills),
                                      code="BRANCH_BUDGET")
        meta = {"kind": "round_policy", "skill_rows": ordered_rows,
                "substep_id": substep["step_id"]}
        return {"kind": "round_policy", "answer": compiled, "normalized": {
            "skills": skills, "intents": ordered_rows}, "meta": meta}

    def _compile_branch(self, substep, answer):
        answer = _need_dict(answer, "answer")
        _exact_fields(answer, {"skill", "steps", "refs", "hypothesis"}, set(), "answer")
        skill = substep["skill"]
        if answer["skill"] != skill:
            raise FormValidationError("branch form skill differs from current substep",
                                      path="answer.skill", expected=skill,
                                      actual=answer["skill"], code="SKILL_SCOPE")
        steps = answer["steps"]
        if not isinstance(steps, list) or len(steps) > 64:
            raise FormValidationError("steps must be an array within the node bound",
                                      path="answer.steps", expected="array[<=64]",
                                      actual=type(steps).__name__, code="TYPE")
        refs, mapped = self._alias_refs(answer["refs"], path="answer.refs",
                                        require_supporting=[skill], citable=True)
        if not mapped and self.aliases["__current__"]:
            raise FormValidationError("Cite a supporting branch alias", path="answer.refs",
                                      expected="nonempty refs", actual=refs, code="MISSING_REFS")
        hypothesis = _checked_branch_hypothesis(answer["hypothesis"], "answer.hypothesis")
        op_defs = self.allowed_operators(skill)
        normalized_steps = []
        for index, raw_step in enumerate(steps):
            path = f"answer.steps[{index}]"
            raw_step = _need_dict(raw_step, path)
            if "op" not in raw_step or not isinstance(raw_step["op"], str):
                raise FormValidationError("step needs op", path=path + ".op",
                                          expected="operator name", actual=raw_step.get("op"),
                                          code="MISSING_FIELD")
            op = raw_step["op"]
            if op not in op_defs:
                raise FormValidationError("operator is not legal in this form",
                                          path=path + ".op",
                                          expected="one of " + str(sorted(op_defs)),
                                          actual=op, code="ILLEGAL_OPERATOR")
            params = copy.deepcopy(raw_step)
            params.pop("op")
            normalized_params = _normalize_form_step(op, params, path, skill, op_defs[op],
                                                     self.work, self._branch_operator_defs())
            normalized_steps.append({"op": op, "params": normalized_params,
                                     "raw": copy.deepcopy(raw_step)})
        feedback = self.work.get("feasibility_feedback") or {}
        if feedback.get("blocked_zero_output"):
            prefix = "s" + str(list(self.work["main_skills"]).index(skill)) + "-n"
            blocked = {row[0] for row in feedback["blocked_zero_output"]}
            old = {n["id"]: n for n in self.work["base_program"]["nodes"]}
            for i, step in enumerate(normalized_steps):
                key = prefix + str(i)
                if key not in old or (old[key]["op"], old[key]["params"]) != (step["op"], step["params"]):
                    break
                if key in blocked:
                    raise FormValidationError("Same upstream filters produced zero rows",
                        path=f"answer.steps[{i}]", expected="widen or replace the failed filter",
                        actual=step["op"], code="EMPTY_PREFIX")
        # compile this branch standalone (SkillSelect + steps) to validate program semantics
        sample_value = {"skill": skill, "steps": answer["steps"], "refs": refs,
                        "hypothesis": hypothesis}
        meta = {"kind": "branch", "skill": skill, "steps": normalized_steps,
                "hypothesis": hypothesis, "refs": refs,
                "authoritative_refs": mapped, "answer": copy.deepcopy(answer)}
        # preview early conflict detection if a preview service is bound
        preview = None
        if callable(self.preview_service):
            tentative = self._tentative_program_with(skill, sample_value)
            try:
                preview = summarize_preview(self.preview_service(tentative), skill=skill)
            except Exception as exc:
                preview = {"available": False, "reason": type(exc).__name__, "message": str(exc)[:300]}
            meta["preview"] = preview
            conflicts = [c for c in (preview.get("conflicts") or [])
                         if c.get("level", "error") == "error"
                         and skill in (c.get("skills") or [skill])]
            if conflicts:
                raise FormValidationError(
                    "preview reports a conflict in this branch: " + str(conflicts[0].get("message") or conflicts[0]),
                    path="answer.steps", expected="branch compatible with prepared pool/preview",
                    actual=conflicts, code="PREVIEW_CONFLICT",
                    details={"conflicts": conflicts})
        return {"kind": "branch", "answer": copy.deepcopy(answer),
                "normalized": {"skill": skill, "steps": normalized_steps,
                               "hypothesis": hypothesis, "refs": refs,
                               "authoritative_refs": mapped},
                "meta": meta}

    def _tentative_program_with(self, focus_skill, branch_answer):
        forms = {}
        for step_id, value in self.substeps_done.items():
            if isinstance(value, dict):
                answer = value.get("raw_answer") or value.get("answer")
                if isinstance(answer, dict):
                    forms[step_id] = answer
        # add current answer using its eventual step id
        for step in self.substeps:
            if step.get("skill") == focus_skill and step["step_id"] not in forms:
                forms[step["step_id"]] = branch_answer
        return compile_initial_program(self.work, self, forms, preview=True).get("tentative_program")

    def _compile_allocation(self, substep, answer):
        answer = _need_dict(answer, "answer")
        answer = _allocation_to_shares(answer, active_skills_for(self.work, self.stage))
        _exact_fields(answer, {"token_shares"}, set(), "answer")
        main_skills = active_skills_for(self.work, self.stage)
        shares = answer["token_shares"]
        if not isinstance(shares, list) or len(shares) != len(main_skills):
            raise FormValidationError("token_shares must list every branch exactly once",
                                      path="answer.token_shares",
                                      expected=f"array of {len(main_skills)} rows",
                                      actual=len(shares) if isinstance(shares, list) else type(shares).__name__,
                                      code="COUNT")
        by_skill = {}
        for index, row in enumerate(shares):
            path = f"answer.token_shares[{index}]"
            row = _need_dict(row, path)
            _exact_fields(row, {"skill", "share"}, set(), path)
            skill = row["skill"]
            if skill not in main_skills:
                raise FormValidationError("share names a skill outside this round",
                                          path=path + ".skill", expected="one of " + str(main_skills),
                                          actual=skill, code="UNKNOWN_SKILL")
            if skill in by_skill:
                raise FormValidationError("duplicate share row for skill", path=path + ".skill",
                                          expected="one row per branch", actual=skill,
                                          code="DUPLICATE_SKILL")
            share = row["share"]
            if not _is_number(share):
                raise FormValidationError("share must be a finite number (boolean is rejected)",
                                          path=path + ".share", expected="finite number",
                                          actual=share, code="WRONG_TYPE")
            if share < SHARE_MIN or share > SHARE_MAX:
                raise FormValidationError("share is outside [0.01,0.99]",
                                          path=path + ".share",
                                          expected=f"{SHARE_MIN} <= share <= {SHARE_MAX}",
                                          actual=share, code="SHARE_BOUNDS")
            by_skill[skill] = float(share)
        missing = [s for s in main_skills if s not in by_skill]
        if missing:
            raise FormValidationError("token_shares misses branch(es)",
                                      path="answer.token_shares",
                                      expected="every branch listed", actual="missing " + str(missing),
                                      code="MISSING_SKILL")
        total = math.fsum(by_skill.values())
        if abs(total - 1.0) > SHARE_SUM_TOL:
            raise FormValidationError(
                "token shares must sum to exactly 1 within contract tolerance 1e-9; no implicit normalization",
                path="answer.token_shares",
                expected=f"sum == 1; current sum={total:.12g}; adjust chosen shares by a net {1-total:+.12g} within bounds",
                actual=total,
                code="SHARE_SUM")
        normalized = {"token_shares": [{"skill": s, "share": by_skill[s]}
                                       for s in main_skills]}
        if callable(self.preview_service):
            forms = {k: (v.get("raw_answer") if isinstance(v, dict) else None)
                     for k, v in self.substeps_done.items() if isinstance(v, dict)}
            forms.pop(substep["step_id"], None)
            forms[substep["step_id"]] = answer
            try:
                tentative = compile_initial_program(self.work, self, forms, preview=True)["tentative_program"]
                preview = summarize_preview(self.preview_service(tentative), skill=None)
            except Exception as exc:
                preview = {"available": False, "reason": type(exc).__name__, "message": str(exc)[:300]}
            conflicts = [c for c in (preview.get("conflicts") or [])
                         if c.get("level", "error") == "error"]
            if conflicts:
                raise FormValidationError(
                    "preview reports a conflict: " + str(conflicts[0].get("message") or conflicts[0]),
                    path="answer.token_shares", expected="shares compatible with preview",
                    actual=conflicts, code="PREVIEW_CONFLICT",
                    details={"conflicts": conflicts})
            normalized["preview"] = preview
        meta = {"kind": "allocation", "shares": by_skill,
                "normalized_shares": normalized["token_shares"]}
        return {"kind": "allocation", "answer": copy.deepcopy(answer),
                "normalized": normalized, "meta": meta}

    def _compile_revision(self, substep, answer):
        answer = _need_dict(answer, "answer")
        edit = _text(answer.get("edit"), "answer.edit")
        parent = parse_program(self.work.get("parent_program"))
        catalog = self._revision_edit_catalog(parent)
        from .lopt_tasks import validate_inner_revision
        from self_curate.analysis.revision_feedback import changed_branches, validate_targets
        from self_curate.contracts.program import parse_program as _parse
        if edit == "no_change":
            _exact_fields(answer, {"edit", "refs", "reason"}, {"basis", "unverified", "expected_effect"},
                          "answer")
            refs, mapped = self._alias_refs(answer["refs"], path="answer.refs", citable=True)
            reason = _text(answer["reason"], "answer.reason")
            if "basis" in answer:
                _enum(answer["basis"], ("empirical", "exploration", "insufficient_evidence"),
                      "answer.basis")
            if "unverified" in answer and type(answer["unverified"]) is not bool:
                raise FormValidationError("unverified must be boolean", path="answer.unverified",
                                          expected="boolean", actual=answer["unverified"], code="WRONG_TYPE")
            compiled = {
                "task": "inner_revision",
                "parent_program_id": parent.program_id,
                "parent_recipe_hash": parent.recipe_hash,
                "program": parent.to_dict(),
                "change_intent": {"schema_version": "change-intent-v1", "changes": []},
                "change_summary": "No change: " + reason,
                "hypothesis": reason,
                "cited_feedback_id": _text(self.work.get("feedback_id"), "work.feedback_id"),
                "cited_observation_ids": mapped,
                "no_change": True,
                "expected_flow_change": "No program change; the exact parent remains active.",
                "validation_metric": _text(self.work.get("validation_metric"), "work.validation_metric"),
            }
            return self._finish_revision(compiled, answer, normalized={
                "edit": "no_change", "reason": reason, "refs": refs,
                "authoritative_refs": mapped}, meta={"kind": "inner_revision", "no_change": True})

        refs, mapped = self._alias_refs(answer.get("refs"), path="answer.refs", citable=True)
        basis = _enum(answer.get("basis"), BASES, "answer.basis")
        if type(answer.get("unverified")) is not bool:
            raise FormValidationError("unverified must be boolean", path="answer.unverified",
                                      expected="boolean", actual=answer.get("unverified"), code="WRONG_TYPE")
        if basis == "exploration" and answer["unverified"] is not True:
            raise FormValidationError("exploration requires unverified=true", path="answer.unverified",
                                      expected=True, actual=answer["unverified"], code="DEPENDENCY")
        if basis == "empirical" and not mapped:
            raise FormValidationError("empirical change requires visible finding refs",
                                      path="answer.refs", expected="nonempty supporting refs",
                                      actual=refs, code="MISSING_REFS")
        expected_effect = _text(answer.get("expected_effect"), "answer.expected_effect")
        child_raw = parent.to_dict()
        nodes = {node["id"]: copy.deepcopy(node) for node in child_raw["nodes"]}
        changed_skills = []
        if edit == "share":
            if not catalog["share_edit_available"]:
                raise FormValidationError("share edit is not available for this parent",
                                          path="answer.edit", expected="node/no_change edit",
                                          actual="share", code="ILLEGAL_EDIT")
            _exact_fields(answer, {"edit", "skill", "token_shares", "refs", "basis",
                                   "unverified", "expected_effect"}, set(), "answer")
            shares_raw = answer["token_shares"]
            if not isinstance(shares_raw, list) or len(shares_raw) < 2:
                raise FormValidationError("token_shares must list all affected donor/recipient branches",
                                          path="answer.token_shares", expected=">=2 rows",
                                          actual=shares_raw, code="COUNT")
            changed = {}
            seen = set()
            for index, row in enumerate(shares_raw):
                path = f"answer.token_shares[{index}]"
                row = _need_dict(row, path)
                _exact_fields(row, {"skill", "share"}, set(), path)
                skill = row["skill"]
                if skill not in catalog["main_skills"]:
                    raise FormValidationError("share names a skill outside the parent",
                                              path=path + ".skill",
                                              expected="one of " + str(catalog["main_skills"]),
                                              actual=skill, code="UNKNOWN_SKILL")
                if skill in seen:
                    raise FormValidationError("duplicate share row", path=path + ".skill",
                                              expected="unique", actual=skill, code="DUPLICATE")
                seen.add(skill)
                value = row["share"]
                if not _is_number(value):
                    raise FormValidationError("share must be finite number", path=path + ".share",
                                              expected="finite number", actual=value,
                                              code="WRONG_TYPE")
                old = float(catalog["shares"][skill])
                new = float(value)
                if new == old:
                    raise FormValidationError("unchanged branch share must be inherited, not listed",
                                              path=path + ".share", expected=f"!={old}",
                                              actual=new, code="NOOP_SHARE")
                if new < SHARE_MIN or new > SHARE_MAX:
                    raise FormValidationError("share outside [0.01,0.99]", path=path + ".share",
                                              expected=f"{SHARE_MIN}..{SHARE_MAX}", actual=new,
                                              code="SHARE_BOUNDS")
                changed[skill] = (old, new)
            if answer["skill"] not in changed:
                raise FormValidationError("share edit skill must be one of the changed branches",
                                          path="answer.skill", expected="one of " + str(sorted(changed)),
                                          actual=answer["skill"], code="SKILL_SCOPE")
            if not any(new > old for old, new in changed.values()):
                raise FormValidationError("share edit needs at least one recipient whose share increases",
                                          path="answer.token_shares", expected="recipient increase",
                                          actual=changed, code="SHARE_DIRECTION")
            if not any(new < old for old, new in changed.values()):
                raise FormValidationError("share edit needs at least one donor whose share decreases",
                                          path="answer.token_shares", expected="donor decrease",
                                          actual=changed, code="SHARE_DIRECTION")
            if changed[answer["skill"]][1] <= changed[answer["skill"]][0]:
                raise FormValidationError("named recipient must receive an increased share",
                                          path="answer.token_shares",
                                          expected=f"share({answer['skill']}) increases",
                                          actual=changed[answer["skill"]], code="SHARE_DIRECTION")
            total = math.fsum(new for _, new in changed.values()) + math.fsum(
                float(catalog["shares"][s]) for s in catalog["main_skills"] if s not in changed)
            if abs(total - 1.0) > SHARE_SUM_TOL:
                raise FormValidationError(
                    "affected shares must keep total exactly 1 within 1e-9; list all donors/recipients",
                    path="answer.token_shares", expected="total == 1", actual=total,
                    code="SHARE_SUM")
            from self_curate.analysis.revision_feedback import branch_map
            branch_nodes = branch_map(parent, catalog["main_skills"])
            mix = catalog["mix"]["node_id"]
            mix_node = nodes[mix]
            shares = mix_node["params"]["branch_token_shares"]
            for skill, (_, new) in changed.items():
                endpoint = branch_nodes[skill][0]
                shares[endpoint] = new
            changed_skills = sorted(changed)
            edit_category = "share"
        else:
            if "node" not in answer or "skill" not in answer:
                raise FormValidationError("node edit requires skill and node",
                                          path="answer", expected="skill and node fields",
                                          actual=sorted(answer), code="MISSING_FIELD")
            skill = _text(answer["skill"], "answer.skill")
            node_alias = _text(answer["node"], "answer.node")
            node_info = self._node_map.get(node_alias)
            if node_info is None:
                raise FormValidationError("unknown parent node alias",
                                          path="answer.node",
                                          expected="one of " + str(sorted(self._node_map)),
                                          actual=node_alias, code="UNKNOWN_NODE")
            if node_info["skill"] != skill:
                raise FormValidationError("node alias belongs to another skill branch",
                                          path="answer.node", expected=f"node in skill {skill}",
                                          actual={"alias": node_alias, "skill": node_info["skill"]},
                                          code="SKILL_SCOPE")
            edit_def = next((e for e in node_info["edits"] if e["edit"] == edit), None)
            if edit_def is None:
                raise FormValidationError("edit category is not legal for this node",
                                          path="answer.edit",
                                          expected="one of " + str([e["edit"] for e in node_info["edits"]]),
                                          actual=edit, code="ILLEGAL_EDIT")
            allowed_fields = set(edit_def.get("fields") or ()) | {
                "edit", "skill", "node", "refs", "basis", "unverified", "expected_effect"}
            _exact_fields(answer, allowed_fields & set(answer),
                          (allowed_fields - {"edit", "skill", "node", "refs", "basis",
                                             "unverified", "expected_effect"}) - set(answer),
                          "answer")
            # enforce exact required set for the category
            required = {"edit", "skill", "node", "refs", "basis", "unverified",
                        "expected_effect"} | set(edit_def.get("required_fields") or ())
            optional = set(edit_def.get("optional_fields") or ())
            _exact_fields(answer, required, optional, "answer")
            node_record = nodes[node_info["node_id"]]
            params = copy.deepcopy(node_record["params"])
            new_params = _apply_revision_edit(
                node_info, edit_def, edit, answer, params, self._branch_operator_defs())
            # validate through the single operator normalizer; refuse silent changes
            try:
                normalized_params = normalize_params(node_info["op"], new_params)
            except Exception as exc:
                raise FormValidationError(str(exc), path="answer",
                                          expected="valid normalized parameters",
                                          actual=answer, code="PARAMETER_VALIDATION") from exc
            if canonical_json(normalized_params) != canonical_json(new_params):
                raise FormValidationError(
                    "normalizer would alter requested values; refusing silent normalization",
                    path="answer", expected="exact normalized values",
                    actual={"requested": new_params, "normalized": normalized_params},
                    code="NORMALIZATION_REFUSED")
            if canonical_json(normalized_params) == canonical_json(params):
                if node_info["op"] == "LengthSelect" and edit == "range":
                    metric = answer["field"]
                    lo, hi = params[metric]
                    alternative = [lo, hi + 1] if hi is not None else [
                        max(0, (lo or 0) - 1) if lo else 1, None]
                    raise FormValidationError(
                        "unchanged length interval", path="answer.interval",
                        expected=f"Keep field={metric}. OLD {canonical_json(params[metric])}. "
                                 f"Change a bound, e.g. {canonical_json(alternative)}. "
                                 "Do not repeat the old value. Return the complete answer.",
                        actual=answer["interval"], code="NOOP_EDIT")
                fields = list(edit_def.get("required_fields") or ())
                field = fields[0] if len(fields) == 1 else "value" if "value" in answer else None
                old = answer.get(field) if field else None
                raise FormValidationError("edit does not change the node parameters",
                    path="answer." + field if field else "answer",
                    expected=("a different valid value from current " + canonical_json(old)
                              + "; do not repeat the old value or change only the explanation"
                              if field else "at least one controlled parameter must differ from current_parameters"),
                    actual=old if field else {k: answer.get(k) for k in fields}, code="NOOP_EDIT")
            node_record["params"] = normalized_params
            changed_skills = sorted([skill])
            edit_category = edit
        # assign a new deterministic program_id; preserve seed/parent linkage and unchanged nodes
        canonical_answer_key = copy.deepcopy(answer)
        child_raw["program_id"] = "p-" + digest({
            "kind": "inner_revision", "parent_id": parent.program_id,
            "parent_recipe_hash": parent.recipe_hash,
            "answer": canonical_answer_key,
        })[:16]
        child_raw["parent_id"] = parent.program_id
        child_raw["seed"] = parent.seed
        child_raw["nodes"] = list(nodes.values())
        try:
            child = _parse(child_raw)
        except Exception as exc:
            raise FormValidationError(str(exc), path="answer", expected="valid ProgramSpec",
                                      actual=answer, code="PROGRAM_VALIDATION") from exc
        # Ensure changed branches exactly match declared affected branches
        try:
            actual_changed = sorted(changed_branches(parent, child, catalog["main_skills"]))
        except Exception as exc:
            raise FormValidationError(str(exc), path="answer", expected="valid branch diff",
                                      actual=answer, code="PROGRAM_VALIDATION") from exc
        if actual_changed != changed_skills:
            raise FormValidationError(
                "actual program diff affected branches differ from declared changed branches",
                path="answer", expected=changed_skills, actual=actual_changed,
                code="DIFF_MISMATCH")
        # Build legacy inner_revision envelope; change_intent targets are the
        # actual affected branches (donor + recipient for shares).
        operation_type = edit_category
        change_rows = [{
            "target_skill": skill,
            "operation_type": operation_type,
            "evidence_refs": list(mapped),
            "basis": basis,
            "unverified": answer["unverified"],
            "expected_effect": expected_effect,
            "hypothesis": expected_effect,
        } for skill in actual_changed]
        compiled = {
            "task": "inner_revision",
            "parent_program_id": parent.program_id,
            "parent_recipe_hash": parent.recipe_hash,
            "program": child.to_dict(),
            "change_intent": {"schema_version": "change-intent-v1", "changes": change_rows},
            "change_summary": _revision_summary(edit, node_info if edit != "share" else None,
                                                actual_changed, answer),
            "hypothesis": expected_effect,
            "cited_feedback_id": _text(self.work.get("feedback_id"), "work.feedback_id"),
            "cited_observation_ids": mapped,
            "no_change": False,
            "expected_flow_change": expected_effect,
            "validation_metric": _text(self.work.get("validation_metric"), "work.validation_metric"),
        }
        if self.work.get("feedback_id"):
            compiled["cited_report_hash"] = self.work["feedback_id"]
        normalized = {
            "edit": edit, "affected_skills": actual_changed,
            "operation_type": operation_type, "refs": refs,
            "authoritative_refs": mapped, "basis": basis,
            "unverified": answer["unverified"], "expected_effect": expected_effect,
        }
        if edit == "share":
            normalized["token_shares"] = [{"skill": s, "share": new}
                                          for s, (_, new) in sorted(changed.items())]
        else:
            normalized["skill"] = answer["skill"]
            normalized["node_alias"] = answer["node"]
            normalized["node_id"] = node_info["node_id"]
        return self._finish_revision(compiled, answer, normalized=normalized,
                                     meta={"kind": "inner_revision", "no_change": False,
                                           "edit": edit, "affected_skills": actual_changed,
                                           "child_program_hash": child.recipe_hash})

    def _finish_revision(self, compiled, answer, *, normalized, meta):
        from .lopt_tasks import validate_inner_revision
        from self_curate.analysis.revision_feedback import validate_targets
        parent = parse_program(self.work.get("parent_program"))
        rows = self._visible_findings()
        known_rows = [{"id": row["id"], "supports": row.get("supports") or (
            [row["skill"]] if row.get("skill") else [])} for row in rows]
        known_ids = {row["id"] for row in known_rows}
        findings = self.work.get("findings") or []
        catalog = {str(f.get("evidence_id")): f for f in findings
                   if isinstance(f, dict) and f.get("evidence_id")}
        main_skills = active_skills_for(self.work, self.stage) or None
        cited = list(compiled.get("cited_observation_ids") or [])
        if not set(cited) <= known_ids:
            raise FormValidationError("citation outside the current report", path="answer.refs",
                                      expected="visible finding IDs", actual=cited,
                                      code="UNKNOWN_FINDING")
        if known_ids and not compiled["no_change"] and not cited:
            raise FormValidationError("changed revision must cite at least one visible report observation",
                                      path="answer.refs", expected="nonempty refs",
                                      actual=cited, code="MISSING_REFS")
        try:
            validation_attempt = int(self.work.get("revision_retry")
                                     or self.work.get("attempt_index") or 1)
            validation_max = max(
                int(self.work.get("max_revision_retries_including_first") or 5),
                int(self.work.get("attempt_index") or 1))
            normalized_check = validate_inner_revision(
                compiled, parent_program=parent, mode="V3",
                attempt_index=validation_attempt,
                max_attempts=validation_max,
                main_skills=main_skills, visible_evidence_ids=known_ids or None,
                finding_catalog=catalog,
                require_change_intent=bool(self.work.get("require_skill_branches")
                                           or self.work.get("findings") or findings))
        except Exception as exc:
            raise FormValidationError(str(exc), path="answer",
                                      expected="valid inner_revision", actual=answer,
                                      code="PARENT_VALIDATION") from exc
        if not compiled["no_change"]:
            try:
                validate_targets(parent, parse_program(compiled["program"]), main_skills,
                                 known_rows, set(cited))
            except Exception as exc:
                raise FormValidationError(str(exc), path="answer.refs",
                                          expected="citations supporting all affected branches including donors",
                                          actual=cited, code="REF_SUPPORT") from exc
            fixed = self.work.get("fixed_policy") or {}
            if fixed:
                from self_curate.agents.lopt import program_diff
                diff = program_diff(parent, parse_program(compiled["program"]))
                changed_count = len(diff.added) + len(diff.removed) + len(diff.modified)
                if fixed.get("max_changed_nodes") is not None and changed_count > fixed["max_changed_nodes"]:
                    raise FormValidationError("exceeds fixed changed-node budget",
                                              path="answer", expected=f"<= {fixed['max_changed_nodes']}",
                                              actual=changed_count, code="EDIT_BUDGET")
                if fixed.get("max_nodes") is not None and len(compiled["program"]["nodes"]) > fixed["max_nodes"]:
                    raise FormValidationError("exceeds fixed node budget", path="answer",
                                              expected=f"<= {fixed['max_nodes']}",
                                              actual=len(compiled["program"]["nodes"]), code="NODE_BUDGET")
                if not fixed.get("allow_seed_change", False):
                    if compiled["program"]["seed"] != parent.seed:
                        raise FormValidationError("seed is fixed; change rejected", path="answer",
                                                  expected=parent.seed, actual=compiled["program"]["seed"],
                                                  code="SEED_CHANGED")
        meta = {**meta, "changed_branches": normalized_check.get("changed_branches"),
                "change_intent": normalized_check.get("change_intent")}
        return {"kind": "inner_revision", "answer": compiled, "normalized": normalized,
                "normalized_contract": normalized_check, "meta": meta}

    def _compile_after_training(self, substep, answer):
        answer = _need_dict(answer, "answer")
        _exact_fields(answer, {"action"}, {"hypotheses", "unresolved"}, "answer")
        action = _enum(answer["action"], ("reviewed", "insufficient"), "answer.action")
        for key in ("hypotheses", "unresolved"):
            if key in answer:
                if not isinstance(answer[key], list) or any(not isinstance(v, str) for v in answer[key]):
                    raise FormValidationError("must be array of strings", path=f"answer.{key}",
                                              expected="array[string]", actual=answer[key], code="TYPE")
        comparison = self.work.get("deterministic_comparison") or {}
        measured = {k: copy.deepcopy(comparison[k])
                    for k in ("common_task_count", "training_count", "output_failure_count",
                              "task_flips") if k in comparison}
        compiled = {
            "action": action,
            "measured": measured,
            "hypotheses": list(answer.get("hypotheses") or []),
            "unresolved": list(answer.get("unresolved") or []),
        }
        from .stage_protocol import validate_after_training
        try:
            validate_after_training(compiled, self.work)
        except Exception as exc:
            raise FormValidationError(str(exc), path="answer", expected="valid after_training",
                                      actual=answer, code="PARENT_VALIDATION") from exc
        return {"kind": "after_training", "answer": compiled,
                "normalized": {"action": action,
                               "hypotheses": compiled["hypotheses"],
                               "unresolved": compiled["unresolved"]},
                "meta": {"program_owned_measured": True}}


# ---- Module-level compile helpers --------------------------------------------

def _chain_depth(chain, node_id):
    depth = 0
    key = node_id
    while key != "eligible_pool" and key in chain:
        key = chain[key]["inputs"][0]
        depth += 1
    return depth


def _formal_missing_policy_max():
    return 1


def _normalize_form_step(op, params, path, skill, op_def, work, all_defs):
    """Strictly validate and compile one branch operator form step."""
    params = copy.deepcopy(params)
    if "seed" in params:
        value = params.pop("seed")
        fixed = _fixed_seed(work)
        if type(value) is not int or value != fixed:
            raise FormValidationError("Seed is fixed by the coordinator",
                                      path=path + ".seed", expected=fixed,
                                      actual=value, code="FIXED_SEED")
    if op in SCORE_OPERATORS:
        allowed = {"scope", "scale", "reference_group", "interval", "keep_fraction",
                   "rank_direction", "missing_policy"}
        extra = sorted(set(params) - allowed)
        if extra:
            raise FormValidationError("unexpected parameter field(s) for " + op, path=path,
                                      expected="only " + str(sorted(allowed)),
                                      actual="extra " + str(extra), code="EXTRA_FIELD")
        scope = _enum(params.get("scope"), op_def["fields"]["scope"]["choices"], path + ".scope")
        scale_choices = op_def["fields"]["scale"]["choices"]
        scale = _enum(params.get("scale"), scale_choices, path + ".scale")
        ref_groups = op_def["fields"]["reference_group"]["choices"]
        ref = params.get("reference_group")
        if scale == "percentile":
            if not ref_groups:
                raise FormValidationError("percentile scale requires a registered reference group",
                                          path=path + ".scale", expected="raw",
                                          actual="percentile", code="UNAVAILABLE_SCALE")
            if ref is None:
                raise FormValidationError("percentile requires reference_group", path=path + ".reference_group",
                                          expected="one of " + str(ref_groups), actual=ref,
                                          code="MISSING_FIELD")
            _enum(ref, ref_groups, path + ".reference_group")
        elif ref is not None:
            raise FormValidationError("raw scale requires reference_group null/omitted",
                                      path=path + ".reference_group", expected=None, actual=ref,
                                      code="DEPENDENCY")
        interval = params.get("interval")
        if interval is not None:
            interval = _range_value(interval, path + ".interval",
                                    maximum=1 if scale == "percentile" else None,
                                    minimum=0)
        keep = params.get("keep_fraction")
        if keep is not None:
            if not _is_number(keep) or not (0 < float(keep) <= 1):
                raise FormValidationError("keep_fraction must be finite in (0,1]",
                                          path=path + ".keep_fraction", expected="(0,1]",
                                          actual=keep, code="RANGE")
        rank = params.get("rank_direction")
        if rank is not None:
            _enum(rank, ("ascending", "descending"), path + ".rank_direction")
        if keep is not None and rank is None:
            raise FormValidationError("keep_fraction requires an explicit rank_direction",
                                      path=path + ".rank_direction", expected="ascending|descending",
                                      actual=rank, code="DEPENDENCY")
        if interval is None and keep is None and rank is None:
            raise FormValidationError("score selector needs interval, keep_fraction or rank_direction",
                                      path=path, expected="at least one effective operation",
                                      actual=params, code="NO_EFFECTIVE_OPERATION")
        missing = params.get("missing_policy", "error")
        if scope in op_def.get("incomplete_scopes", ()) and missing != "exclude":
            raise FormValidationError("Partial score coverage requires explicit exclusion",
                                      path=path + ".missing_policy", expected="exclude",
                                      actual=missing, code="PARTIAL_COVERAGE")
        _enum(missing, ("error", "exclude", "request"), path + ".missing_policy")
        intended = {
            "scope": scope,
            "skill": skill if scope == "skill_evidence" else None,
            "scale": scale,
            "interval": interval,
            "keep_fraction": float(keep) if keep is not None else None,
            "rank_direction": rank,
            "reference_group": ref,
            "missing_policy": missing,
        }
        try:
            normalized = normalize_params(op, intended)
        except Exception as exc:
            raise FormValidationError(str(exc), path=path, expected="valid " + op + " parameters",
                                      actual=intended, code="PARAMETER_VALIDATION") from exc
        # normalize_params may coerce keep_fraction/int to float; preserve values
        return normalized
    if op == "LengthSelect":
        allowed = set(LENGTH_FIELDS)
        extra = sorted(set(params) - allowed)
        if extra:
            raise FormValidationError("unexpected LengthSelect field(s)", path=path,
                                      expected="one or more of " + str(list(LENGTH_FIELDS)),
                                      actual="extra " + str(extra), code="EXTRA_FIELD")
        # An optional all-null pair expresses no constraint, exactly like null.
        # Normalize only this unambiguous representation, never invent bounds.
        params = {k: (None if isinstance(v, list) and v == [None, None] else v)
                  for k, v in params.items()}
        if not any(params.get(k) is not None for k in LENGTH_FIELDS):
            raise FormValidationError("LengthSelect needs at least one range",
                                      path=path, expected="nonnull range field",
                                      actual=params, code="NO_EFFECTIVE_OPERATION")
        intended = {}
        for field in LENGTH_FIELDS:
            value = params.get(field)
            if value is not None:
                value = _range_value(value, f"{path}.{field}", integral=True, minimum=0)
            intended[field] = value
        try:
            normalized = normalize_params(op, intended)
        except Exception as exc:
            raise FormValidationError(str(exc), path=path, expected="valid LengthSelect parameters",
                                      actual=intended, code="PARAMETER_VALIDATION") from exc
        return normalized
    if op == "DedupSelect":
        allowed = {"mode", "threshold", "representative_rule", "missing_policy"}
        extra = sorted(set(params) - allowed)
        if extra:
            raise FormValidationError("unexpected DedupSelect field(s)", path=path,
                                      expected="only " + str(sorted(allowed)),
                                      actual="extra " + str(extra), code="EXTRA_FIELD")
        if "mode" not in params:
            raise FormValidationError("DedupSelect requires mode", path=path + ".mode",
                                      expected="one of " + str(op_def["fields"]["mode"]["choices"]),
                                      actual=None, code="MISSING_FIELD")
        mode = _enum(params["mode"], op_def["fields"]["mode"]["choices"], path + ".mode")
        threshold = params.get("threshold")
        if mode == "semantic":
            if not _is_number(threshold) or not (-1 <= float(threshold) <= 1):
                raise FormValidationError("semantic dedup requires finite threshold in [-1,1]",
                                          path=path + ".threshold", expected="[-1,1]",
                                          actual=threshold, code="DEPENDENCY")
            threshold = float(threshold)
        elif threshold is not None:
            raise FormValidationError("threshold is only legal for semantic mode",
                                      path=path + ".threshold", expected=None, actual=threshold,
                                      code="DEPENDENCY")
        rule = params.get("representative_rule", "first")
        _enum(rule, ("first", "lowest_id", "shortest"), path + ".representative_rule")
        missing = params.get("missing_policy", "error")
        _enum(missing, ("error", "exclude", "include"), path + ".missing_policy")
        intended = {"mode": mode, "threshold": threshold,
                    "representative_rule": rule, "missing_policy": missing}
        try:
            normalized = normalize_params(op, intended)
        except Exception as exc:
            raise FormValidationError(str(exc), path=path, expected="valid DedupSelect parameters",
                                      actual=intended, code="PARAMETER_VALIDATION") from exc
        return normalized
    if op == "TaskLimitSelect":
        if "TaskLimitSelect" not in all_defs:
            raise FormValidationError("TaskLimitSelect is not available without real task identity",
                                      path=path + ".op", expected="legal operator",
                                      actual=op, code="UNAVAILABLE_OPERATOR")
        allowed = {"max_per_task", "minimum_size", "representative_rule"}
        extra = sorted(set(params) - allowed)
        if extra:
            raise FormValidationError("unexpected TaskLimitSelect field(s)", path=path,
                                      expected="only " + str(sorted(allowed)),
                                      actual="extra " + str(extra), code="EXTRA_FIELD")
        if "max_per_task" not in params:
            raise FormValidationError("TaskLimitSelect requires max_per_task", path=path + ".max_per_task",
                                      expected="integer >= 1", actual=None, code="MISSING_FIELD")
        max_per = params["max_per_task"]
        if not _is_int(max_per) or max_per < 1:
            raise FormValidationError("max_per_task must be integer >= 1", path=path + ".max_per_task",
                                      expected="integer >= 1", actual=max_per, code="WRONG_TYPE_OR_RANGE")
        minimum_size = params.get("minimum_size", 0)
        if not _is_int(minimum_size) or minimum_size < 0:
            raise FormValidationError("minimum_size must be integer >= 0", path=path + ".minimum_size",
                                      expected="integer >= 0", actual=minimum_size, code="WRONG_TYPE_OR_RANGE")
        rule = params.get("representative_rule", "first")
        _enum(rule, ("first", "seeded"), path + ".representative_rule")
        intended = {"max_per_task": max_per, "minimum_size": minimum_size,
                    "representative_rule": rule}
        try:
            normalized = normalize_params(op, intended)
        except Exception as exc:
            raise FormValidationError(str(exc), path=path, expected="valid TaskLimitSelect parameters",
                                      actual=intended, code="PARAMETER_VALIDATION") from exc
        return normalized
    if op == "SampleSelect":
        allowed = {"method", "size", "token_target", "strata", "missing_policy"}
        extra = sorted(set(params) - allowed)
        if extra:
            raise FormValidationError("unexpected SampleSelect field(s)", path=path,
                                      expected="only " + str(sorted(allowed)) + "; seed is program-fixed",
                                      actual="extra " + str(extra), code="EXTRA_FIELD")
        if "seed" in params:
            raise FormValidationError("SampleSelect seed is fixed by the program and cannot be set in the form",
                                      path=path + ".seed", expected="omitted", actual=params["seed"],
                                      code="FORBIDDEN_SEED")
        method = _enum(params.get("method"), ("uniform", "ranked", "stratified"), path + ".method")
        size, tokens = params.get("size"), params.get("token_target")
        if (size is None) == (tokens is None):
            raise FormValidationError("choose exactly one of size or token_target",
                                      path=path, expected="exactly one non-null",
                                      actual={"size": size, "token_target": tokens}, code="DEPENDENCY")
        target = size if size is not None else tokens
        if not _is_int(target) or target < 1:
            raise FormValidationError("sample target must be integer >= 1",
                                      path=path + (".size" if size is not None else ".token_target"),
                                      expected="integer >= 1", actual=target, code="WRONG_TYPE_OR_RANGE")
        strata = params.get("strata", [])
        strata = _string_list(strata, path + ".strata")
        for index, item in enumerate(strata):
            _enum(item, STRATA_FIELDS, f"{path}.strata[{index}]")
        if method == "stratified" and not strata:
            raise FormValidationError("stratified sampling requires nonempty strata",
                                      path=path + ".strata", expected="nonempty subset of " + str(STRATA_FIELDS),
                                      actual=strata, code="DEPENDENCY")
        if method != "stratified" and strata:
            raise FormValidationError("strata is only legal for stratified sampling",
                                      path=path + ".strata", expected=[], actual=strata,
                                      code="DEPENDENCY")
        missing = params.get("missing_policy", "error")
        _enum(missing, ("error", "exclude", "include"), path + ".missing_policy")
        seed = _fixed_seed(work)
        intended = {"method": method, "size": size, "token_target": tokens,
                    "seed": seed, "strata": strata, "missing_policy": missing}
        try:
            normalized = normalize_params(op, intended)
        except Exception as exc:
            raise FormValidationError(str(exc), path=path, expected="valid SampleSelect parameters",
                                      actual=intended, code="PARAMETER_VALIDATION") from exc
        return normalized
    if op == "SkillSelect":
        raise FormValidationError("SkillSelect membership is added by the coordinator; do not submit it in steps",
                                  path=path + ".op", expected="one of " + str(BRANCH_OPERATORS),
                                  actual=op, code="FORBIDDEN_OPERATOR")
    if op == "MixAllocate":
        raise FormValidationError("MixAllocate is assembled by the coordinator as the terminal mix",
                                  path=path + ".op", expected="one of " + str(BRANCH_OPERATORS),
                                  actual=op, code="FORBIDDEN_OPERATOR")
    raise FormValidationError("operator is not legal", path=path + ".op",
                              expected="one of " + str(BRANCH_OPERATORS), actual=op,
                              code="ILLEGAL_OPERATOR")


def _fixed_seed(work):
    base = work.get("base_program")
    if isinstance(base, dict):
        seed = base.get("seed")
        if _is_int(seed):
            return seed
    parent = work.get("parent_program")
    if isinstance(parent, dict) and _is_int(parent.get("seed")):
        return parent["seed"]
    if _is_int(work.get("seed")):
        return work["seed"]
    raise FormValidationError("frozen program seed is missing", path="work.seed",
                              expected="integer seed", actual=None, code="MISSING_SEED")


def _minimal_operator_example(op, definition, skill, selector):
    """Build a genuine minimal valid step example from current legal options."""
    fields = definition["fields"]
    if op in SCORE_OPERATORS:
        choice = int(selector[:8], 16) % 2
        direction = "ascending" if choice == 0 else "descending"
        scope = fields["scope"]["choices"][0]
        return {"op": op, "scope": scope, "scale": "raw",
                "rank_direction": direction, "missing_policy": "exclude"}
    if op == "LengthSelect":
        lo, hi = (0, 512) if int(selector[:4], 16) % 2 == 0 else (1, 1024)
        return {"op": op, "supervised_token_range": [lo, hi]}
    if op == "DedupSelect":
        modes = fields["mode"]["choices"]
        return {"op": op, "mode": modes[0], "representative_rule": "first"}
    if op == "TaskLimitSelect":
        return {"op": op, "max_per_task": 1}
    if op == "SampleSelect":
        return {"op": op, "method": "uniform", "size": 1}
    return {"op": op}


def _branch_field_choice_table(op_defs, skill):
    """Show what each active field changes without recommending one strategy."""
    rows = []
    for op, definition in sorted(op_defs.items()):
        fields = sorted(definition["fields"])
        effects = {}
        if op in SCORE_OPERATORS:
            effects = {
                "scope": "assistant = all supervised positions; skill_evidence = bound skill spans",
                "scale": "raw = model units; percentile = registered reference population only",
                "interval": "filters values outside [lo,hi] before ranking or retention; null is open",
                "rank_direction": "ascending orders smaller values first; descending orders larger first; ordering alone removes no rows",
                "keep_fraction": "retains the first fraction after filtering and ranking; requires rank_direction",
                "reference_group": "required only for percentile and only from listed groups",
            }
        elif op == "LengthSelect":
            effects = {field: "filters on this integer length unit; null bound is open"
                       for field in LENGTH_FIELDS}
        elif op == "DedupSelect":
            effects = {
                "mode": "exact / annotated_group / offered semantic duplicate basis",
                "threshold": "semantic similarity cutoff only when mode=semantic",
                "representative_rule": "chooses which duplicate remains",
            }
        elif op == "TaskLimitSelect":
            effects = {"max_per_task": "caps rows per task", "minimum_size": "minimum accepted size"}
        elif op == "SampleSelect":
            effects = {
                "method": "uniform ignores order; ranked depends on upstream order; stratified uses strata",
                "size": "record count target",
                "token_target": "supervised token target; cannot be combined with size",
                "strata": "nonempty unique fields only for stratified",
            }
        rows.append({"operator": op, "fields": fields, "effects": effects,
                     "unit_note": definition.get("unit_note")})
    return rows


def _revision_edits_for(node_id, op, params, op_defs, work):
    edits = []
    if op in SCORE_OPERATORS:
        edits.append({
            "edit": "range", "fields": ["interval"],
            "required_fields": ["interval"], "optional_fields": [],
            "unit": "quantile fraction [0,1]" if params.get("scale") == "percentile" else "raw score unit",
            "bounds": [0, 1] if params.get("scale") == "percentile" else ">=0",
            "description": "Set the parent node's interval in original units; null on one side is an open bound.",
        })
        edits.append({
            "edit": "rank_direction", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["ascending", "descending"],
        })
        edits.append({
            "edit": "keep_fraction", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_type": "number", "bounds": "(0,1]",
            "note": "Changing fraction requires an explicit direction to remain legal.",
        })
        edits.append({
            "edit": "missing_policy", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["error", "exclude", "request"],
        })
    elif op == "LengthSelect":
        edits.append({
            "edit": "range", "fields": ["field", "interval"],
            "required_fields": ["field", "interval"], "optional_fields": [],
            "field_choices": list(LENGTH_FIELDS),
            "unit": "integer units: context tokens, supervised tokens, assistant turns, tool calls",
            "bounds": "integer bounds or null with lo <= hi",
        })
        edits.append({
            "edit": "clear_range", "fields": ["field"],
            "required_fields": ["field"], "optional_fields": [],
            "field_choices": list(LENGTH_FIELDS),
            "note": "Only legal when at least one other range remains non-null.",
        })
    elif op == "DedupSelect":
        modes = op_defs["DedupSelect"]["fields"]["mode"]["choices"]
        edits.append({
            "edit": "mode", "fields": ["value", "threshold"],
            "required_fields": ["value"], "optional_fields": ["threshold"],
            "value_choices": modes,
            "note": "semantic requires threshold; non-semantic requires threshold null/omitted.",
        })
        if params.get("mode") == "semantic":
            edits.append({
                "edit": "threshold", "fields": ["value"],
                "required_fields": ["value"], "optional_fields": [],
                "value_type": "number", "bounds": "[-1,1]",
            })
        edits.append({
            "edit": "representative_rule", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["first", "lowest_id", "shortest"],
        })
        edits.append({
            "edit": "missing_policy", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["error", "exclude", "include"],
        })
    elif op == "TaskLimitSelect":
        edits.append({
            "edit": "max_per_task", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_type": "integer", "bounds": ">=1",
        })
        edits.append({
            "edit": "minimum_size", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_type": "integer", "bounds": ">=0",
        })
        edits.append({
            "edit": "representative_rule", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["first", "seeded"],
        })
    elif op == "SampleSelect":
        edits.append({
            "edit": "sample_target", "fields": ["field", "value"],
            "required_fields": ["field", "value"], "optional_fields": [],
            "field_choices": ["size", "token_target"],
            "value_type": "integer", "bounds": ">=1",
            "note": "Exactly one target remains non-null; the other is set to null.",
        })
        edits.append({
            "edit": "sample_method", "fields": ["value", "strata"],
            "required_fields": ["value"], "optional_fields": ["strata"],
            "value_choices": ["uniform", "ranked", "stratified"],
            "strata_choices": list(STRATA_FIELDS),
            "note": "stratified requires nonempty strata; other methods require empty strata.",
        })
        edits.append({
            "edit": "missing_policy", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["error", "exclude", "include"],
        })
    else:
        # Unknown operator in parent: allow a controlled missing_policy edit
        # only when the normalizer accepts it.
        edits.append({
            "edit": "missing_policy", "fields": ["value"],
            "required_fields": ["value"], "optional_fields": [],
            "value_choices": ["error", "exclude"],
        })
    return edits


def _apply_revision_edit(node_info, edit_def, edit, answer, params, op_defs):
    op = node_info["op"]
    new = copy.deepcopy(params)
    if op in SCORE_OPERATORS:
        if edit == "range":
            new["interval"] = _range_value(
                answer["interval"], "answer.interval",
                maximum=1 if params.get("scale") == "percentile" else None, minimum=0)
        elif edit == "rank_direction":
            new["rank_direction"] = _enum(answer["value"], ("ascending", "descending"),
                                          "answer.value")
        elif edit == "keep_fraction":
            value = answer["value"]
            if not _is_number(value) or not (0 < float(value) <= 1):
                raise FormValidationError("keep_fraction must be finite in (0,1]",
                                          path="answer.value", expected="(0,1]",
                                          actual=value, code="RANGE")
            if not new.get("rank_direction"):
                raise FormValidationError(
                    "keep_fraction requires an existing explicit rank_direction on the parent; edit direction separately",
                    path="answer.value", expected="parent with explicit direction",
                    actual=params.get("rank_direction"), code="DEPENDENCY")
            new["keep_fraction"] = float(value)
        elif edit == "missing_policy":
            new["missing_policy"] = _enum(answer["value"], ("error", "exclude", "request"),
                                          "answer.value")
    elif op == "LengthSelect":
        field = _enum(answer.get("field"), LENGTH_FIELDS, "answer.field")
        if edit == "range":
            new[field] = _range_value(answer["interval"], "answer.interval",
                                      integral=True, minimum=0)
        else:
            new[field] = None
            if not any(new.get(f) is not None for f in LENGTH_FIELDS):
                raise FormValidationError("LengthSelect needs at least one remaining range",
                                          path="answer.value", expected="another non-null range",
                                          actual=new, code="DEPENDENCY")
    elif op == "DedupSelect":
        if edit == "mode":
            mode = _enum(answer["value"], op_defs["DedupSelect"]["fields"]["mode"]["choices"],
                         "answer.value")
            threshold = answer.get("threshold")
            new["mode"] = mode
            if mode == "semantic":
                if not _is_number(threshold) or not (-1 <= float(threshold) <= 1):
                    raise FormValidationError("semantic mode requires numeric threshold in [-1,1]",
                                              path="answer.threshold", expected="[-1,1]",
                                              actual=threshold, code="DEPENDENCY")
                new["threshold"] = float(threshold)
            else:
                if threshold is not None:
                    raise FormValidationError("non-semantic mode requires threshold null/omitted",
                                              path="answer.threshold", expected=None,
                                              actual=threshold, code="DEPENDENCY")
                new["threshold"] = None
        elif edit == "threshold":
            if new.get("mode") != "semantic":
                raise FormValidationError("threshold edit requires a semantic parent",
                                          path="answer.value", expected="semantic parent",
                                          actual=new.get("mode"), code="DEPENDENCY")
            value = answer["value"]
            if not _is_number(value) or not (-1 <= float(value) <= 1):
                raise FormValidationError("threshold must be finite in [-1,1]",
                                          path="answer.value", expected="[-1,1]",
                                          actual=value, code="RANGE")
            new["threshold"] = float(value)
        elif edit == "representative_rule":
            new["representative_rule"] = _enum(answer["value"],
                                                ("first", "lowest_id", "shortest"), "answer.value")
        elif edit == "missing_policy":
            new["missing_policy"] = _enum(answer["value"], ("error", "exclude", "include"),
                                          "answer.value")
    elif op == "TaskLimitSelect":
        if edit in ("max_per_task", "minimum_size"):
            value = answer["value"]
            low = 1 if edit == "max_per_task" else 0
            if not _is_int(value) or value < low:
                raise FormValidationError(f"{edit} must be integer >= {low}",
                                          path="answer.value", expected=f"integer >= {low}",
                                          actual=value, code="WRONG_TYPE_OR_RANGE")
            new[edit] = value
        elif edit == "representative_rule":
            new["representative_rule"] = _enum(answer["value"], ("first", "seeded"), "answer.value")
    elif op == "SampleSelect":
        if edit == "sample_target":
            field = _enum(answer.get("field"), ("size", "token_target"), "answer.field")
            value = answer["value"]
            if not _is_int(value) or value < 1:
                raise FormValidationError("sample target must be integer >= 1",
                                          path="answer.value", expected="integer >= 1",
                                          actual=value, code="WRONG_TYPE_OR_RANGE")
            other = "token_target" if field == "size" else "size"
            new[field] = value
            new[other] = None
        elif edit == "sample_method":
            method = _enum(answer["value"], ("uniform", "ranked", "stratified"), "answer.value")
            strata = answer.get("strata", [])
            strata = _string_list(strata, "answer.strata")
            for index, item in enumerate(strata):
                _enum(item, STRATA_FIELDS, f"answer.strata[{index}]")
            if method == "stratified" and not strata:
                raise FormValidationError("stratified requires nonempty strata",
                                          path="answer.strata", expected="nonempty strata",
                                          actual=strata, code="DEPENDENCY")
            if method != "stratified" and strata:
                raise FormValidationError("strata only legal for stratified",
                                          path="answer.strata", expected=[], actual=strata,
                                          code="DEPENDENCY")
            new["method"] = method
            new["strata"] = strata
        elif edit == "missing_policy":
            new["missing_policy"] = _enum(answer["value"], ("error", "exclude", "include"),
                                          "answer.value")
    else:
        if edit == "missing_policy":
            new["missing_policy"] = _enum(answer["value"], ("error", "exclude"), "answer.value")
    return new


def _revision_summary(edit, node_info, affected, answer):
    if edit == "share":
        parts = ", ".join(f"{row['skill']}={row['share']}" for row in answer["token_shares"])
        return f"Change token shares for affected branches: {parts}."
    return (f"Change {node_info['alias']} ({node_info['node_id']}, {node_info['op']}) "
            f"in {node_info['skill']} with edit={edit}; affected skills: {affected}.")


def _equal_share_example(skills):
    """Readable two-decimal illustrative shares; never binary-tail floats."""
    n = len(skills)
    if n == 2:
        return [(skills[0], 0.5), (skills[1], 0.5)]
    if n == 1:
        return [(skills[0], 1.0)]
    if n > 99:
        raise FormValidationError("cannot create readable equal-share example for many branches",
                                  path="allocation", expected="<=99 branches",
                                  actual=n, code="EXAMPLE_UNAVAILABLE")
    base = 100 // n
    remainder = 100 - base * n
    values = [base + (1 if index < remainder else 0) for index in range(n)]
    return list(zip(skills, [value / 100.0 for value in values]))


def _select_support_aliases(aliases, skills):
    """Smallest sufficient alias set covering all required skills; never all refs."""
    needed = set(skills)
    chosen = []
    candidates = sorted(aliases.items(), key=lambda item: (
        -len(needed & set((item[1].get("supports") or ()))), item[0]))
    remaining = set(needed)
    for alias, record in candidates:
        supports = set(record.get("supports") or ())
        if supports & remaining:
            chosen.append(alias)
            remaining -= supports
        if not remaining:
            break
    return sorted(chosen) if not remaining else []


def _revision_example(catalog, aliases, parent):
    alias_map = aliases if isinstance(aliases, dict) else {}
    if not alias_map:
        return {"edit": "no_change", "refs": [],
                "reason": "No visible finding currently supports a revision; retain the exact parent."}
    for node in catalog["nodes"]:
        for edit in node["edits"]:
            if edit["edit"] == "range" and node["op"] in SCORE_OPERATORS:
                refs = _select_support_aliases(alias_map, [node["skill"]])
                if not refs:
                    continue
                old = node["params"].get("interval")
                if node["params"].get("scale") == "percentile":
                    new_interval = [0.25, 0.75]
                else:
                    new_interval = [0.0, 1.0]
                if new_interval == old:
                    continue
                return {
                    "edit": "range", "skill": node["skill"], "node": node["alias"],
                    "interval": new_interval, "refs": refs,
                    "basis": "exploration", "unverified": True,
                    "expected_effect": "Test a bounded interval change on this branch using the cited finding.",
                }
            if edit["edit"] == "rank_direction":
                refs = _select_support_aliases(alias_map, [node["skill"]])
                if not refs:
                    continue
                current = node["params"].get("rank_direction")
                value = "descending" if current == "ascending" else "ascending"
                return {
                    "edit": "rank_direction", "skill": node["skill"], "node": node["alias"],
                    "value": value, "refs": refs,
                    "basis": "exploration", "unverified": True,
                    "expected_effect": "Test whether changing ranking order alters this branch's selection.",
                }
    if catalog["share_edit_available"]:
        skills = list(catalog["main_skills"])
        for recipient in skills:
            for donor in skills:
                if recipient == donor:
                    continue
                old_rec = float(catalog["shares"][recipient])
                old_don = float(catalog["shares"][donor])
                delta = min(0.01, old_don - SHARE_MIN)
                if not (delta > 0 and old_rec + delta <= SHARE_MAX):
                    continue
                refs = _select_support_aliases(alias_map, [recipient, donor])
                if not refs:
                    continue
                new_rec = round(old_rec + delta, 6)
                new_don = round(old_don - delta, 6)
                if abs((new_rec - old_rec) + (new_don - old_don)) > SHARE_SUM_TOL:
                    continue
                return {
                    "edit": "share", "skill": recipient,
                    "token_shares": [{"skill": recipient, "share": new_rec},
                                     {"skill": donor, "share": new_don}],
                    "refs": refs,
                    "basis": "exploration", "unverified": True,
                    "expected_effect": "Test whether shifting token share from the donor to the recipient changes the branch mix.",
                }
    # A small legal parameter edit on any node supported by a finding.
    for node in catalog["nodes"]:
        refs = _select_support_aliases(alias_map, [node["skill"]])
        if not refs:
            continue
        params = node["params"]
        for edit in node["edits"]:
            name = edit.get("edit")
            if name == "sample_method":
                current = params.get("method")
                alt = "ranked" if current != "ranked" else "uniform"
                return {
                    "edit": name, "skill": node["skill"], "node": node["alias"],
                    "value": alt, "refs": refs,
                    "basis": "exploration", "unverified": True,
                    "expected_effect": "Test one bounded sampling-method edit supported by the cited finding.",
                }
            if name == "mode":
                current = params.get("mode")
                choices = [c for c in edit.get("value_choices") or () if c != current]
                if choices:
                    return {
                        "edit": name, "skill": node["skill"], "node": node["alias"],
                        "value": choices[0], "refs": refs,
                        "basis": "exploration", "unverified": True,
                        "expected_effect": "Test one bounded dedup-mode edit supported by the cited finding.",
                    }
            if name == "representative_rule" or name == "missing_policy":
                current = params.get(name)
                choices = [c for c in edit.get("value_choices") or () if c != current]
                if choices:
                    return {
                        "edit": name, "skill": node["skill"], "node": node["alias"],
                        "value": choices[0], "refs": refs,
                        "basis": "exploration", "unverified": True,
                        "expected_effect": "Test one bounded parameter edit supported by the cited finding.",
                    }
            if name in ("max_per_task", "minimum_size"):
                current = params.get(name, 0 if name == "minimum_size" else 1)
                return {
                    "edit": name, "skill": node["skill"], "node": node["alias"],
                    "value": int(current) + 1, "refs": refs,
                    "basis": "exploration", "unverified": True,
                    "expected_effect": "Test one bounded task-limit edit supported by the cited finding.",
                }
            if name == "sample_target":
                field = "size" if params.get("size") is not None else "token_target"
                current = params.get(field)
                if isinstance(current, int) and current >= 1:
                    return {
                        "edit": name, "skill": node["skill"], "node": node["alias"],
                        "field": field, "value": current + 1, "refs": refs,
                        "basis": "exploration", "unverified": True,
                        "expected_effect": "Test one bounded sample-target edit supported by the cited finding.",
                    }
            if name == "range" and node["op"] == "LengthSelect":
                options = edit.get("field_choices") or list(LENGTH_FIELDS)
                field = next((key for key in options if params.get(key) is not None), options[0])
                current = params.get(field)
                new_interval = [0, 8]
                if current is not None:
                    lo, hi = current
                    new_interval = [lo, hi + 1] if hi is not None else [lo, (lo or 0) + 1]
                return {
                    "edit": name, "skill": node["skill"], "node": node["alias"],
                    "field": field, "interval": new_interval, "refs": refs,
                    "basis": "exploration", "unverified": True,
                    "expected_effect": "Test one bounded length-range edit supported by the cited finding.",
                }
            if name == "clear_range":
                field = next((f for f in (edit.get("field_choices") or LENGTH_FIELDS)
                              if params.get(f) is not None), None)
                remaining = [f for f in LENGTH_FIELDS if params.get(f) is not None and f != field]
                if field and remaining:
                    return {
                        "edit": name, "skill": node["skill"], "node": node["alias"],
                        "field": field, "refs": refs,
                        "basis": "exploration", "unverified": True,
                        "expected_effect": "Test one bounded length-range removal supported by the cited finding.",
                    }
    return {"edit": "no_change", "refs": [],
            "reason": "No legal parameter edit is available; retain the exact parent."}


def _minimal_stage_example(stage, props, required, work):
    if stage == "leval_evidence":
        first = (work.get("findings") or [{}])[0]
        eid = first.get("evidence_id") if isinstance(first, dict) else None
        observations = ([{"evidence_id": eid,
                          "conclusion": "State one supported fact from this scope."}]
                        if isinstance(eid, str) and eid else [])
        return {"action": "final", "tool": None, "request": None,
                "report": {"observations": observations,
                           "hypotheses": [], "unresolved": (
                               [] if observations else
                               ["No visible finding is currently available for this report."]),
                           "recommended_changes": [],
                           "insufficient_evidence": not bool(observations)}}
    if stage.startswith("leval_"):
        first = (work.get("findings") or [{}])[0]
        eid = first.get("evidence_id") if isinstance(first, dict) else None
        observations = ([{"evidence_id": eid,
                          "conclusion": "State one supported fact for this stage."}]
                        if isinstance(eid, str) and eid else [])
        return {"action": "final", "tool": None, "request": None,
                "report": {"observations": observations, "hypotheses": [],
                           "unresolved": (
                               [] if observations else
                               ["No visible finding is currently available for this stage."]),
                           "recommended_changes": [],
                           "insufficient_evidence": not bool(observations)}}
    if stage == "lexec_node_review":
        return {"action": "continue", "tool": None, "request": None, "reason": None}
    if stage == "lexec_preflight":
        return {"action": "authorize", "checks": [], "reason": None}
    if stage == "lexec_shortfall":
        return {"action": "stop", "node_id": None, "affected_count": None,
                "evidence_refs": [],
                "reason": "Shortfall documented from the verified node counts; coordinator decides next action.",
                "tool": None, "request": None}
    if stage == "lexec_final_batch":
        return {"action": "verified", "checks": [], "evidence_refs": []}
    # generic minimal required values
    out = {}
    for key in required:
        prop = props.get(key) or {}
        typ = prop.get("type")
        if isinstance(typ, list):
            typ = typ[0]
        if "enum" in prop:
            out[key] = prop["enum"][0]
        elif typ == "string":
            out[key] = work.get(key) if isinstance(work.get(key), str) and work.get(key) else "short text"
        elif typ == "array":
            out[key] = []
        elif typ == "object":
            out[key] = {}
        elif typ == "boolean":
            out[key] = False
        elif typ == "integer":
            out[key] = 0
        else:
            out[key] = None
    return out


# ---- Program assembly --------------------------------------------------------

def _allocation_to_shares(answer, skills):
    if "token_weights" not in answer:
        return answer
    _exact_fields(answer, {"token_weights"}, set(), "answer")
    rows = answer["token_weights"]
    if not isinstance(rows, list) or len(rows) != len(skills):
        raise FormValidationError("List every skill once", path="answer.token_weights",
                                  expected=str(len(skills)), actual=rows, code="COUNT")
    weights = {}
    for row in rows:
        row = _need_dict(row, "answer.token_weights")
        _exact_fields(row, {"skill", "weight"}, set(), "answer.token_weights")
        skill, weight = row["skill"], row["weight"]
        if skill not in skills or skill in weights:
            raise FormValidationError("Unknown or duplicate skill", path="answer.token_weights",
                                      expected="each listed skill once", actual=skill, code="SKILL_SCOPE")
        if type(weight) is not int or not 1 <= weight <= 1000:
            raise FormValidationError("Weight must be an integer from 1 to 1000",
                                      path="answer.token_weights", expected="integer 1..1000",
                                      actual=weight, code="RANGE")
        weights[skill] = weight
    total = sum(weights.values())
    shares = [{"skill": skill, "share": weights[skill] / total} for skill in skills]
    if any(not SHARE_MIN <= row["share"] <= SHARE_MAX for row in shares):
        raise FormValidationError("Relative weights violate compiled share bounds",
                                  path="answer.token_weights", expected="less extreme relative weights",
                                  actual=shares, code="SHARE_BOUNDS")
    return {"token_shares": shares}


def _check_rate_claim(reason, skill, menu, path):
    """Check explicit pass-rate superlatives against all eligible skills."""
    import re
    claims = re.findall(r"\b(highest|lowest)\s+(?:dev(?:elopment)?\s+)?(?:pass(?:ed)?|success)[ -]rate\b",
                        reason.casefold())
    if not claims:
        return
    rates = {}
    for row in menu["skill_table"]:
        if row["skill"] not in menu["allowed_skills"]:
            continue
        passed, tasks = row.get("dev_success"), row.get("dev_denominator")
        if type(passed) is int and type(tasks) is int and tasks > 0 and 0 <= passed <= tasks:
            rates[row["skill"]] = passed / tasks
    for claim in claims:
        if (set(rates) != set(menu["allowed_skills"]) or
                rates[skill] != (max if claim == "highest" else min)(rates.values())):
            row = next((r for r in menu["skill_table"] if r["skill"] == skill), {})
            facts = (f"{skill}: passed={row.get('dev_success')}, tasks={row.get('dev_denominator')}; "
                     + ("rate=" + str(rates[skill]) + "; " if skill in rates else "rate unavailable; "))
            if rates:
                facts += ("highest=" + ",".join(s for s, v in rates.items() if v == max(rates.values()))
                          + "; lowest=" + ",".join(s for s, v in rates.items() if v == min(rates.values())) + ". ")
            raise FormValidationError("Unsupported development pass-rate ranking",
                                      path=path, expected=facts + "Keep your intent. Rewrite only reason using the shown counts; omit highest/lowest unless justified.",
                                      actual=claim, code="UNSUPPORTED_RANK")


def _checked_branch_hypothesis(value, path):
    text = _text(value, path)
    if " ".join(text.lower().split()).rstrip(".") == (
            "test whether the selected ordered branch changes this skill's membership as intended"):
        raise FormValidationError("Explain the expected selection effect and risk for this skill",
                                  path=path, expected="specific testable prediction",
                                  actual="generic template", code="PLACEHOLDER_CONCLUSION")
    return text


def compile_initial_program(work, compiler, forms, *, preview=False):
    """Deterministically compile accepted branch forms and allocation shares.

    ``forms`` maps step_id -> raw model form answer.  No model call is made and
    no compiled recommendation is treated as a model decision.
    """
    main_skills = active_skills_for(work, "initial_program")
    if not main_skills:
        raise FormValidationError("approved main_skills are missing", path="work.main_skills",
                                  expected="nonempty skills", actual=main_skills,
                                  code="MISSING_SKILLS")
    base = parse_program(work.get("base_program"))
    seed = base.seed
    nodes = []
    endpoints = []
    hypotheses = []
    branch_forms = []
    for index, skill in enumerate(main_skills):
        op_defs = compiler.allowed_operators(skill)
        step_id = f"branch:{index}:{skill}"
        answer = forms.get(step_id)
        if answer is None:
            if preview:
                # Placeholder branch for preview only; never an accepted answer.
                nodes.append({"id": f"s{index}-select", "op": "SkillSelect",
                              "inputs": ["eligible_pool"],
                              "params": {"skills": [skill], "match": "any",
                                         "missing_policy": "exclude"}})
                endpoints.append(f"s{index}-select")
                continue
            raise FormValidationError("missing accepted branch form", path=step_id,
                                      expected="branch form answer", actual=None,
                                      code="MISSING_SUBSTEP")
        answer = _need_dict(answer, f"forms.{step_id}")
        _exact_fields(answer, {"skill", "steps", "refs", "hypothesis"}, set(), f"forms.{step_id}")
        if answer.get("skill") != skill:
            raise FormValidationError("branch skill mismatch", path=f"forms.{step_id}.skill",
                                      expected=skill, actual=answer.get("skill"),
                                      code="SKILL_SCOPE")
        # Map aliases for the skill and validate refs support.
        base_refs = compiler._base_refs([skill])
        aliases = _alias_map(base_refs)
        refs = _string_list(answer.get("refs"), f"forms.{step_id}.refs")
        for i, alias in enumerate(refs):
            record = aliases.get(alias)
            if record is None:
                raise FormValidationError("unknown branch evidence alias",
                                          path=f"forms.{step_id}.refs[{i}]",
                                          expected="one of " + str(sorted(aliases)), actual=alias,
                                          code="UNKNOWN_REF")
            if skill not in (record.get("supports") or ()):
                raise FormValidationError("branch evidence alias does not support this skill",
                                          path=f"forms.{step_id}.refs[{i}]",
                                          expected=f"supports {skill}", actual=alias,
                                          code="REF_SUPPORT")
        steps = answer.get("steps")
        if not isinstance(steps, list) or len(steps) > 64:
            raise FormValidationError("steps must be an array within the node bound",
                                      path=f"forms.{step_id}.steps", expected="array[<=64]",
                                      actual=type(steps).__name__, code="TYPE")
        if aliases and not refs:
            raise FormValidationError("Missing branch evidence", path=f"forms.{step_id}.refs",
                                      expected="nonempty refs", actual=refs, code="MISSING_REFS")
        hypothesis = _checked_branch_hypothesis(answer.get("hypothesis"), f"forms.{step_id}.hypothesis")
        hypotheses.append(f"{skill}: {hypothesis}")
        select_id = f"s{index}-select"
        nodes.append({"id": select_id, "op": "SkillSelect", "inputs": ["eligible_pool"],
                      "params": {"skills": [skill], "match": "any",
                                 "missing_policy": "exclude"}})
        prev = select_id
        for step_index, raw_step in enumerate(steps):
            path = f"forms.{step_id}.steps[{step_index}]"
            raw_step = _need_dict(raw_step, path)
            if "op" not in raw_step or not isinstance(raw_step["op"], str):
                raise FormValidationError("step needs op", path=path + ".op",
                                          expected="operator name", actual=raw_step.get("op"),
                                          code="MISSING_FIELD")
            op = raw_step["op"]
            if op not in op_defs:
                raise FormValidationError("operator is not legal in this form",
                                          path=path + ".op",
                                          expected="one of " + str(sorted(op_defs)),
                                          actual=op, code="ILLEGAL_OPERATOR")
            params = copy.deepcopy(raw_step)
            params.pop("op")
            normalized = _normalize_form_step(op, params, path, skill, op_defs[op], work, op_defs)
            node_id = f"s{index}-n{step_index}"
            nodes.append({"id": node_id, "op": op, "inputs": [prev],
                          "params": normalized})
            prev = node_id
        endpoints.append(prev)
        branch_forms.append({"skill": skill, "step_id": step_id,
                             "steps": copy.deepcopy(steps), "refs": refs,
                             "hypothesis": hypothesis})
    allocation_step = next((s for s in stage_substeps(work, "initial_program")
                            if s["kind"] == "allocation"), None)
    shares = {}
    if allocation_step is not None:
        alloc = forms.get(allocation_step["step_id"])
        if alloc is None:
            if not preview:
                raise FormValidationError("missing accepted token-share allocation form",
                                          path=allocation_step["step_id"],
                                          expected="allocation answer", actual=None,
                                          code="MISSING_SUBSTEP")
            # preview placeholder only: equal shares
            _equal_share_example(main_skills)
            values = dict(_equal_share_example(main_skills))
        else:
            alloc = _need_dict(alloc, f"forms.{allocation_step['step_id']}")
            alloc = _allocation_to_shares(alloc, main_skills)
            _exact_fields(alloc, {"token_shares"}, set(), f"forms.{allocation_step['step_id']}")
            values = {}
            rows = alloc["token_shares"]
            if not isinstance(rows, list) or len(rows) != len(main_skills):
                raise FormValidationError("allocation rows count differs from branches",
                                          path=f"forms.{allocation_step['step_id']}.token_shares",
                                          expected=str(len(main_skills)),
                                          actual=len(rows) if isinstance(rows, list) else None,
                                          code="COUNT")
            for i, row in enumerate(rows):
                p = f"forms.{allocation_step['step_id']}.token_shares[{i}]"
                row = _need_dict(row, p)
                _exact_fields(row, {"skill", "share"}, set(), p)
                skill = row["skill"]
                if skill not in main_skills or skill in values:
                    raise FormValidationError("unknown or duplicate branch skill",
                                              path=p + ".skill", expected="unique main skill",
                                              actual=skill, code="SKILL_SCOPE")
                val = row["share"]
                if not _is_number(val):
                    raise FormValidationError("share must be finite number",
                                              path=p + ".share", expected="finite number",
                                              actual=val, code="WRONG_TYPE")
                if val < SHARE_MIN or val > SHARE_MAX:
                    raise FormValidationError("share outside [0.01,0.99]", path=p + ".share",
                                              expected=f"{SHARE_MIN}..{SHARE_MAX}", actual=val,
                                              code="SHARE_BOUNDS")
                values[skill] = float(val)
            if set(values) != set(main_skills):
                raise FormValidationError("allocation must name every branch",
                                          path=f"forms.{allocation_step['step_id']}.token_shares",
                                          expected=str(main_skills), actual=sorted(values),
                                          code="MISSING_SKILL")
            total = math.fsum(values.values())
            if abs(total - 1.0) > SHARE_SUM_TOL:
                raise FormValidationError(
                    "token shares must sum to exactly 1 within 1e-9; no implicit normalization",
                    path=f"forms.{allocation_step['step_id']}.token_shares",
                    expected="sum == 1", actual=total, code="SHARE_SUM")
        shares = values
        if len(endpoints) > 1:
            nodes.append({"id": "mix", "op": "MixAllocate", "inputs": list(endpoints),
                          "params": {"branch_token_shares": {endpoints[i]: shares[skill]
                                                             for i, skill in enumerate(main_skills)},
                                     "overlap_rule": "seeded_priority", "seed": seed}})
            output = "mix"
        else:
            output = endpoints[0]
    else:
        output = endpoints[0]
    # ensure provisional answers for preview do not silently compile partial forms
    if preview:
        raw = {
            "schema_version": "1", "program_id": "preview-" + base.program_id,
            "parent_id": None, "seed": seed, "output": output, "nodes": nodes,
        }
        return {"tentative_program": raw, "preview_only": True}
    if len(nodes) > 256:
        raise FormValidationError("compiled program exceeds hard node limit 256",
                                  path="forms", expected="<=256 nodes", actual=len(nodes),
                                  code="NODE_LIMIT")
    # validation through the real ProgramSpec parser and branch contract
    program_id = "p-" + digest({
        "kind": "initial_program",
        "policy_hash": work.get("policy_hash"),
        "round": work.get("outer_round") or (work.get("scope") or {}).get("round"),
        "branches": branch_forms,
        "shares": [[s, shares.get(s)] for s in main_skills],
    })[:16]
    raw = {
        "schema_version": "1", "program_id": program_id, "parent_id": None,
        "seed": seed, "output": output, "nodes": nodes,
    }
    try:
        program = parse_program(raw)
        from self_curate.search.skill_direction import skill_branches, branch_summary
        skill_branches(program, main_skills)
        summary = branch_summary(program, main_skills)
    except Exception as exc:
        raise FormValidationError(str(exc), path="forms", expected="valid ProgramSpec",
                                  actual=raw, code="PROGRAM_VALIDATION") from exc
    rationale = "; ".join(hypotheses)
    compiled = {
        "task": "initial_program",
        "policy_hash": _text(work.get("policy_hash"), "work.policy_hash"),
        "program": program.to_dict(),
        "rationale": rationale,
        "hypothesis": rationale,
        "cited_feedback_id": _text(work.get("feedback_id"), "work.feedback_id"),
    }
    meta = {
        "kind": "initial_program",
        "branch_forms": branch_forms,
        "shares": [[s, shares.get(s)] for s in main_skills],
        "branch_summary": summary,
        "program_hash": program.recipe_hash,
        "program_id": program.program_id,
    }
    return {"compiled": compiled, "program": program, "metadata": meta}


# ---- Preview summary (coordinator dry-run output projection) -----------------

def summarize_preview(value, *, skill=None):
    """Project a dry-run result or coordinator preview dict into concise facts.

    Missing/unavailable remains explicit ``unknown``.  Never invents members or
    ordering and never exposes hidden sample details in no-trace mode.
    """
    if value is None:
        return {"available": False, "reason": "NO_PREVIEW_SERVICE"}
    if isinstance(value, dict) and value.get("available") is False:
        return {"available": False, "reason": value.get("reason", "PREVIEW_UNAVAILABLE"),
                **({"message": value["message"]} if value.get("message") else {})}
    if isinstance(value, dict) and "preview" in value and isinstance(value["preview"], dict):
        value = value["preview"]
    out = {"available": True, "dry_run": True}
    if isinstance(value, dict) and value.get("status") in ("blocked", "infeasible", "error"):
        out.update({"available": True, "status": value.get("status"),
                    "reason": value.get("reason") or value.get("error_code"),
                    "conflicts": copy.deepcopy(value.get("conflicts") or [])})
        return out
    flow = value.get("flow") if isinstance(value, dict) and isinstance(value.get("flow"), dict) else value
    if isinstance(flow, dict) and isinstance(flow.get("nodes"), list):
        members = len(flow.get("final_order") or [])
        branch_rows = []
        filters = []
        for node in flow.get("nodes") or ():
            if not isinstance(node, dict):
                continue
            counts = node.get("counts") or {}
            op = node.get("operator") or node.get("op")
            params = node.get("params") or {}
            if op == "SkillSelect":
                skills = params.get("skills") or []
                target = skill in skills if skill and isinstance(skills, list) else True
                if target:
                    branch_rows.append({"node_id": node.get("node_id"), "operator": op,
                                        "counts": counts})
            elif op in ("NLLSelect", "EntropySelect", "LengthSelect", "DedupSelect",
                        "TaskLimitSelect", "SampleSelect"):
                if op == "SampleSelect" and params.get("method") == "uniform":
                    filters.append({"node_id": node.get("node_id"), "operator": op,
                                    "warning": "SUCCESSIVE_UNIFORM_SAMPLE_MAY_DISCARD_UPSTREAM_RANKING"})
                elif counts.get("exclusions"):
                    filters.append({"node_id": node.get("node_id"), "operator": op,
                                    "exclusions": counts.get("exclusions"),
                                    "outputs": counts.get("outputs")})
        out.update({
            "status": "feasible" if value.get("status", flow.get("status", "ok")) not in
                      ("blocked", "infeasible", "error") else value.get("status"),
            "final_member_count": members,
            "branch_nodes": branch_rows,
            "filter_effects": filters,
            "ranking_override_warning": any(
                f.get("warning") for f in filters),
            "order_change": ("unknown_without_parent_flow"
                             if "parent_order" not in value else
                             value.get("final_order") != value.get("parent_order")),
            "conflicts": copy.deepcopy(value.get("conflicts") or []),
        })
        return out
    # already a compact preview dict
    if isinstance(value, dict):
        out.update({k: copy.deepcopy(v) for k, v in value.items()
                    if k in ("status", "final_member_count", "branches", "filter_effects",
                             "ranking_override_warning", "order_change", "conflicts",
                             "available", "reason", "membership_changes",
                             "order_changes", "invalid_filtered", "note")})
        out.setdefault("available", True)
        if skill is not None and isinstance(out.get("branches"), dict):
            if skill not in out["branches"]:
                out["branch_context"] = "skill not individually reported"
        return out
    return {"available": False, "reason": "UNRECOGNIZED_PREVIEW_RESULT"}


def compile_forms(work, stage, answers):
    """Convenience compiler from already validated substep answer dicts."""
    compiler = KnowledgeFormCompiler(work, stage, receipts=())
    if stage == "round_policy":
        records, done = {}, {}
        while True:
            plan = stage_substeps(work, stage, records)
            step = next((item for item in plan if item["step_id"] not in records), None)
            if step is None:
                break
            if not isinstance(answers, dict) or step["step_id"] not in answers:
                raise FormValidationError("Missing policy subdecision", path=step["step_id"],
                                          expected="explicit model answer", actual=None,
                                          code="MISSING_SUBSTEP")
            compiler.substeps_done = records
            compiler.build_form(step)
            result = compiler.compile_answer(step, answers[step["step_id"]])
            done[step["step_id"]] = result
            records[step["step_id"]] = {"raw_answer": answers[step["step_id"]]}
        if set(answers) != set(records):
            raise FormValidationError("Unexpected policy subdecision", path="answers",
                                      expected="planned steps only", actual=list(answers),
                                      code="EXTRA_FIELD")
        return {"substeps": done, "compiled": compiler.assemble_policy(records)["answer"]}
    substeps = stage_substeps(work, stage)
    done = {}
    compiled_stage = None
    for substep in substeps:
        answer = answers.get(substep["step_id"]) if isinstance(answers, dict) else None
        if answer is None and stage == "initial_program" and substep["kind"] == "allocation":
            continue
        result = compiler.compile_answer(substep, answer)
        done[substep["step_id"]] = result
        if stage == "initial_program":
            forms = {k: v.get("answer") for k, v in done.items() if v.get("kind") == "branch"}
            if substep["kind"] == "allocation":
                forms[substep["step_id"]] = answer
            if substep["kind"] == "allocation" or len(active_skills_for(work, "initial_program")) == 1:
                compiled_stage = compile_initial_program(work, compiler, forms)
            elif substep is substeps[-1]:
                compiled_stage = compile_initial_program(work, compiler, forms)
        else:
            compiled_stage = result["answer"]
    return {"substeps": done, "compiled": compiled_stage}
