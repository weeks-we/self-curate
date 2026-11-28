"""V1 skill direction taken only from a validated ProgramSpec.

V1 does not call ``round_policy``.  Its refresh direction is the explicit skill
set named by the shared initial program, frozen once per (model, domain) pair.

Rules:

* ``SkillSelect`` contributes ``params.skills``.
* ``NLLSelect`` / ``EntropySelect`` with ``scope=skill_evidence`` contribute
  ``params.skill``.
* No prose, rationale or free-text field is parsed.
* A program with no explicit skill restriction is reported.  The deterministic
  fallback is the full supplied skill catalog, labelled
  ``full_catalog_no_explicit_restriction``; the model never fills the gap per
  round.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import digest
from ..contracts.program import ProgramSpec

SCORE_OPS_WITH_SKILL = ("NLLSelect", "EntropySelect")


def explicit_skill_ids(program):
    if not isinstance(program, ProgramSpec):
        raise TypeError("explicit_skill_ids expects a validated ProgramSpec")
    found = set()
    for node in program.nodes:
        params = node.params
        if node.op == "SkillSelect":
            found.update(params.get("skills") or ())
        elif node.op in SCORE_OPS_WITH_SKILL and params.get("scope") == "skill_evidence":
            skill = params.get("skill")
            if skill:
                found.add(skill)
    return tuple(sorted(found))


@dataclass(frozen=True)
class SkillDirection:
    skills: tuple[str, ...]
    program_hash: str
    source: str

    @property
    def direction_hash(self):
        return digest(
            {
                "schema": "v1-skill-direction-v1",
                "skills": list(self.skills),
                "program_hash": self.program_hash,
                "source": self.source,
            }
        )

    def to_dict(self):
        return {
            "skills": list(self.skills),
            "program_hash": self.program_hash,
            "source": self.source,
            "direction_hash": self.direction_hash,
        }


def freeze_skill_direction(program, *, skill_catalog):
    """Freeze the V1 direction; never consult a round policy or rationale."""
    if not isinstance(program, ProgramSpec):
        raise TypeError("freeze_skill_direction expects a validated ProgramSpec")
    catalog = tuple(sorted(set(skill_catalog)))
    if not catalog:
        raise ValueError("skill_catalog must be non-empty")
    explicit = explicit_skill_ids(program)
    unknown = sorted(set(explicit) - set(catalog))
    if unknown:
        raise ValueError(f"Program names skills outside the supplied catalog: {unknown}")
    if explicit:
        return SkillDirection(explicit, program.recipe_hash, "program_explicit_skills")
    return SkillDirection(catalog, program.recipe_hash, "full_catalog_no_explicit_restriction")
