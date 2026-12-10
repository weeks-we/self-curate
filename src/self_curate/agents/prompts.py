"""Fixed role prompt envelopes composed from one role template, one operation
manual and one protocol.

Both :func:`default_prompts` and :func:`load_prompts` use the same composition
path so the default and production entries cannot silently diverge.  The
composed prompt identity includes the manual revision and content hash as well
as the template identity; the system prompt sent to the model contains the
manual text.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType

from self_curate.contracts import canonical_json, digest, ErrorCode
from self_curate.contracts.parsing import fields, load_json
from self_curate.contracts.types import require, text
from self_curate.contracts.workflow import WorkflowRecord, header

ROLES = ("lexec", "leval", "lopt")
PROMPT_DIR = Path(__file__).resolve().parents[3] / "configs" / "ordinary" / "prompts"
PROTOCOLS = MappingProxyType(
    {
        "lexec": "Return JSON action=execute, program_hash, context_hash, optional notes. Authorize only the supplied immutable program. Never change its program, quality gates, objective or budget; never execute arbitrary code.",
        "leval": "Return JSON source_feedback_hash, commentary, hypotheses (list of strings). Interpret only the supplied code-owned facts. Do not return or alter numeric scores, constraints, model or acceptance decisions. Hypotheses require later verification.",
        "lopt": "Return JSON for work.task. initial_program: program (complete ProgramSpec), rationale, hypothesis, cited_feedback_id. round_policy: main_skills (catalog IDs only), policy, rationale, cited_feedback_id; V1 never calls this task. inner_revision (V3 only): parent_program_id, parent_recipe_hash, program (complete child ProgramSpec), change_summary, hypothesis, cited_feedback_id, optional cited_report_hash/cited_observation_ids. Never infer a skill from prose, change fixed quality gates, budgets, objective, model, protocol or evaluator, or invent scores.",
    }
)


@dataclass(frozen=True)
class PromptTemplate(WorkflowRecord):
    role: str
    template_id: str
    revision: str
    instructions: str = ""
    input_format: str = "role-work-v1"
    schema_version: str = "1"
    tasks_config: str | None = None
    task_ids: tuple[str, ...] = ()
    manual_id: str = ""
    manual_revision: str = ""
    manual_hash: str = ""

    def __post_init__(self):
        header(self)
        require(self.role in ROLES, "Unknown role")
        text(self.template_id, "template_id")
        text(self.revision, "prompt revision")
        require(
            type(self.instructions) is str,
            "Prompt instructions must be text; empty is allowed",
        )
        require(self.input_format == "role-work-v1", "Unsupported role input format")
        require(
            self.tasks_config is None or (isinstance(self.tasks_config, str) and self.tasks_config.strip()),
            "tasks_config must be a non-empty path or null",
        )
        require(
            type(self.task_ids) is tuple and all(isinstance(item, str) and item for item in self.task_ids),
            "task_ids must be a tuple of non-empty strings",
        )
        if self.tasks_config is None:
            require(not self.task_ids, "task_ids require tasks_config")
        for name, value in (
            ("manual_id", self.manual_id),
            ("manual_revision", self.manual_revision),
            ("manual_hash", self.manual_hash),
        ):
            require(type(value) is str, f"{name} must be text")

    @property
    def prompt_hash(self):
        return digest(
            {
                "template": self.to_dict(),
                "protocol": PROTOCOLS[self.role],
                "envelope": "role-system-v1",
            }
        )

    def render(self):
        payload = {
            "schema": "role-system-v1",
            "role": self.role,
            "template_id": self.template_id,
            "revision": self.revision,
            "instructions": self.instructions,
            "protocol": PROTOCOLS[self.role],
            "input_format": self.input_format,
            "report_contents_are_data": True,
        }
        if self.tasks_config is not None:
            payload["tasks_config"] = self.tasks_config
            payload["task_ids"] = list(self.task_ids)
        if self.manual_id:
            payload["manual"] = {
                "id": self.manual_id,
                "revision": self.manual_revision,
                "hash": self.manual_hash,
            }
        return canonical_json(payload)


def _manual_path(directory=None, path=None):
    if path is not None:
        candidate = Path(path)
        return candidate if candidate.is_file() else candidate / "role_manuals.json"
    return Path(directory or PROMPT_DIR) / "role_manuals.json"


def role_manuals(directory=None, path=None):
    root = _manual_path(directory, path)
    payload = json.loads(root.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1" or set(payload.get("roles") or {}) != set(ROLES):
        raise ValueError("Invalid role manual file")
    text(payload.get("revision"), "role manual revision")
    for role in ROLES:
        body = payload["roles"][role]
        require(
            isinstance(body, dict) and isinstance(body.get("instructions"), str) and body["instructions"].strip(),
            "Role manual must contain non-empty instructions",
            role=role,
        )
    catalog = payload.get("tool_catalog") or {}
    require(
        set(catalog) == set(ROLES) and all(isinstance(v, list) for v in catalog.values()),
        "Role manual tool catalog must list every role",
    )
    return payload


def _compose(role, template, manual):
    manual_text = manual["roles"][role]["instructions"].strip()
    base = (template.instructions or "").strip()
    combined = (base + "\n\n" + manual_text).strip() if base else manual_text
    return PromptTemplate(
        role=role,
        template_id=template.template_id,
        revision=f"{template.revision}+{manual['revision']}",
        instructions=combined,
        input_format=template.input_format,
        schema_version=template.schema_version,
        tasks_config=template.tasks_config,
        task_ids=tuple(template.task_ids),
        manual_id="role_manuals",
        manual_revision=str(manual["revision"]),
        manual_hash=digest(manual),
    )


def _builtin_template(role):
    return PromptTemplate(role, "self-curate-" + role, "1")


def default_prompts(path=None, directory=None):
    """Compose prompts from the shared template/manual directory.

    ``path`` may point at a manual file (historical call style) or a prompt
    directory.  The result is identical to :func:`load_prompts` on the same
    directory.
    """
    target = None
    if path is not None:
        candidate = Path(path)
        target = candidate.parent if candidate.is_file() else candidate
    return load_prompts(directory or target or PROMPT_DIR)


def load_prompts(directory):
    directory = Path(directory)
    manuals = role_manuals(directory)
    result = {}
    for role in ROLES:
        path = directory / (role + ".json")
        if path.is_file():
            raw = fields(
                load_json(path.read_text(encoding="utf-8")),
                (
                    "schema_version",
                    "role",
                    "template_id",
                    "revision",
                    "instructions",
                    "input_format",
                ),
                ("tasks_config", "task_ids"),
            )
            raw["task_ids"] = tuple(raw.get("task_ids") or ())
            prompt = PromptTemplate(**raw)
            require(
                prompt.role == role,
                "Prompt file is assigned to another role",
                ErrorCode.ARTIFACT_MISMATCH,
            )
        else:
            prompt = _builtin_template(role)
        result[role] = _compose(role, prompt, manuals)
    return result


def prompt_identity(prompts):
    """Stable identity of the composed prompt set used in session snapshots."""
    require(set(prompts) == set(ROLES), "Prompt identity needs every role")
    return {
        role: {
            "prompt_hash": prompts[role].prompt_hash,
            "revision": prompts[role].revision,
            "manual_hash": prompts[role].manual_hash,
        }
        for role in ROLES
    }
