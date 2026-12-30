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


def _branch_chains(program, skills):
    """Return endpoint -> (skill, root-to-endpoint chain) and validate independence."""
    if not isinstance(program, ProgramSpec):
        raise TypeError("skill branch validation expects a ProgramSpec")
    skills = tuple(skills)
    if not skills or len(set(skills)) != len(skills):
        raise ValueError("Main skills must be non-empty and unique")
    nodes = {n.id: n for n in program.nodes}
    out = nodes[program.output]
    ends = tuple(out.inputs) if out.op == "MixAllocate" else (out.id,)
    shares = {}
    if out.op == "MixAllocate":
        shares = out.params["branch_token_shares"]
        if set(shares) != set(ends) or len(ends) != len(set(ends)):
            raise ValueError("MixAllocate inputs and share keys must be the actual branch endpoints")
        if any(not 0.01 <= float(v) <= 0.99 for v in shares.values()):
            raise ValueError("Skill token shares must be within the framework bounds [0.01,0.99]")
        if abs(sum(float(v) for v in shares.values()) - 1.0) > 1e-6:
            raise ValueError("Skill token shares must sum to 1")
    elif len(ends) != 1:
        raise ValueError("Non-mix output must expose exactly one branch")
    result, chains, used = {}, {}, {}
    for end in ends:
        chain = []
        key = end
        seen = set()
        while key != "eligible_pool":
            if key not in nodes:
                raise ValueError(f"{end}: branch reaches an unknown node or the pool directly")
            if key in seen:
                raise ValueError(f"{end}: cyclic branch chain")
            seen.add(key)
            node = nodes[key]
            if node.op == "MixAllocate":
                raise ValueError("MixAllocate must be the terminal coordinator node")
            if node.id in used:
                raise ValueError(
                    f"{end}: shares filtering node {node.id} with branch {used[node.id]}; "
                    "each skill needs an independent chain")
            used[node.id] = end
            chain.append(node)
            if len(node.inputs) != 1:
                raise ValueError(f"{node.id}: branch operator must have one input")
            key = node.inputs[0]
        if not chain:
            raise ValueError("A branch cannot be eligible_pool itself")
        first = chain[-1]
        if (first.op != "SkillSelect" or len(first.params["skills"]) != 1
                or first.params["missing_policy"] == "include"):
            raise ValueError(f"{end}: start each branch with one SkillSelect from eligible_pool, exclude missing labels")
        skill = first.params["skills"][0]
        for node in chain[:-1]:
            if node.op == "SkillSelect" or (node.params.get("scope") == "skill_evidence"
                    and node.params.get("skill") != skill):
                raise ValueError(f"{end}: inconsistent skill filter or metric scope for {skill}")
        result[end] = skill
        chains[end] = tuple(reversed(chain))
    if len(result) != len(skills) or set(result.values()) != set(skills):
        raise ValueError(f"Expected one output branch per main skill {list(skills)}, got {result}")
    return result, chains, ends, shares


def skill_branches(program, skills):
    """Bind each output branch to exactly one frozen policy skill."""
    result, _, _, _ = _branch_chains(program, skills)
    return result


def branch_summary(program, skills=None):
    """Code-owned branch structure derived only from the parsed ProgramSpec."""
    skills = tuple(skills) if skills else tuple(
        n.params.get("skills", [None])[0] for n in program.nodes if n.op == "SkillSelect")
    if not skills or None in skills:
        raise ValueError("branch_summary needs the main skill set")
    mapping, chains, ends, shares = _branch_chains(program, skills)
    branches = []
    for end in ends:
        chain = chains[end]
        branches.append({
            "skill": mapping[end],
            "endpoint": end,
            "token_share": float(shares.get(end, 1.0)),
            "nodes": [
                {"id": node.id, "op": node.op, "inputs": list(node.inputs),
                 "params": node.params}
                for node in chain
            ],
        })
    return {
        "schema": "framework-branch-summary-v1",
        "program_id": program.program_id,
        "program_hash": program.recipe_hash,
        "output": program.output,
        "mix_operator": next((n.op for n in program.nodes if n.id == program.output), None),
        "mix_inputs": list(ends) if shares else [],
        "share_keys": sorted(shares),
        "branches": branches,
        "coordinator_applied": ["BudgetPack"],
        "independent_chains": True,
    }


def branch_template(base, skills):
    """Prompt scaffold only. Execution always requires a validated model response."""
    from self_curate.contracts.program import parse_program
    raw = base.to_dict()
    raw.update(nodes=[], parent_id=None)
    ends = []
    for index, skill in enumerate(skills):
        name = f"s{index}"
        raw["nodes"].append(dict(id=name, op="SkillSelect", inputs=["eligible_pool"],
                                 params=dict(skills=[skill], missing_policy="exclude")))
        ends.append(name)
    raw["output"] = ends[0]
    if len(ends) > 1:
        raw["output"] = "mix"
        raw["nodes"].append(dict(id="mix", op="MixAllocate", inputs=ends,
            params=dict(branch_token_shares={name: 1 / len(ends) for name in ends},
                        overlap_rule="seeded_priority", seed=base.seed)))
    return parse_program(raw).to_dict()
