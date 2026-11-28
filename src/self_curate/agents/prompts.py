"""Fixed role prompt envelopes; task-specific instruction bodies may be empty."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from self_curate.contracts import canonical_json, digest, ErrorCode
from self_curate.contracts.parsing import fields, load_json
from self_curate.contracts.types import require, text
from self_curate.contracts.workflow import WorkflowRecord, header

ROLES = ("lexec", "leval", "lopt")
PROTOCOLS = MappingProxyType(
    {
        "lexec": "Return JSON action=execute, program_hash, context_hash, optional notes. Authorize only the supplied immutable program. Never change its program, quality gates, objective or budget; never execute arbitrary code.",
        "leval": "Return JSON source_feedback_hash, commentary, hypotheses (list of strings). Interpret only the supplied code-owned facts. Do not return or alter numeric scores, constraints, model or acceptance decisions. Hypotheses require later verification.",
        "lopt": "Return JSON for work.task. initial_program: program (complete ProgramSpec), rationale, hypothesis, cited_feedback_id. round_policy: main_skills (catalog IDs only), policy, rationale, cited_feedback_id; V1 never calls this task. inner_revision (V3 only): parent_program_id, parent_recipe_hash, program (complete child ProgramSpec), change_summary, hypothesis, cited_feedback_id. Never infer a skill from prose, change fixed quality gates, budgets, objective, model, protocol or evaluator, or invent scores.",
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
        return canonical_json(payload)


def default_prompts():
    return {role: PromptTemplate(role, "self-curate-" + role, "1") for role in ROLES}


def load_prompts(directory):
    result = {}
    for role in ROLES:
        path = Path(directory) / (role + ".json")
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
        result[role] = prompt
    return result
