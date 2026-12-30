"""Measured comparisons within one frozen NICE round. No model calls."""
from self_curate.contracts import digest
from self_curate.search.skill_direction import skill_branches
from .evidence import skill_rows


def branch_map(program, skills):
    ends = skill_branches(program, skills)
    nodes = {n.id: n for n in program.nodes}
    mix = nodes[program.output]
    shares = mix.params.get("branch_token_shares", {})
    result = {}
    for end, skill in ends.items():
        chain = {}
        key = end
        while key != "eligible_pool":
            chain[key] = nodes[key].to_dict()
            key = nodes[key].inputs[0]
        result[skill] = (end, chain, shares.get(end, 1))
    return result


def changed_branches(parent, child, skills):
    before, after = (branch_map(p, skills) for p in (parent, child))
    def mix_control(program):
        mix = next((n for n in program.nodes if n.id == program.output), None)
        if mix is None or mix.op != "MixAllocate":
            return None
        return (mix.params.get("seed"), mix.params.get("overlap_rule"),
                list(mix.inputs), list(mix.params.get("branch_token_shares", {}).items()))
    def mix_control_signature(program):
        value = mix_control(program)
        if value is None:
            return None
        # Share-table changes are branch-local donor/recipient edits, not a
        # global wiring change; seed, overlap rule and input list are global.
        return value[:3]
    global_change = (parent.seed != child.seed
                     or mix_control_signature(parent) != mix_control_signature(child))
    changes = {}
    for skill in skills:
        _, old, share = before[skill]
        _, new, new_share = after[skill]
        nodes = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        if nodes or share != new_share or global_change:
            changed_params = []
            for key in sorted(set(old) | set(new)):
                if old.get(key) == new.get(key):
                    continue
                left = (old.get(key) or {}).get("params", {})
                right = (new.get(key) or {}).get("params", {})
                changed_params.extend(sorted(
                    k for k in set(left) | set(right) if left.get(k) != right.get(k)))
                if (old.get(key) or {}).get("op") != (new.get(key) or {}).get("op"):
                    changed_params.append("operator")
            if share != new_share:
                changed_params.append("branch_token_shares")
            if global_change:
                changed_params.extend(["global_seed_or_priority"])
            changes[skill] = dict(nodes=nodes, share_before=share, share_after=new_share,
                                  global_change=global_change,
                                  changed_parameters=sorted(set(changed_params)))
    return changes


def measurement(nice, feedback, model_hash, round_index, attempt, program, trace):
    rows = feedback["skills_low_to_high"]
    scope = digest(dict(model=model_hash, outer=round_index, trace=trace,
                        tasks=nice["skill_to_task"], rollouts=nice.get("rollouts_per_task")))
    return dict(scope=scope, attempt=attempt, program=program.recipe_hash,
                batch=nice["batch_id"], macro=feedback["batch_surrogate"],
                skills={r["skill"]: {k:r[k] for k in ("mean","n","low_cutoff","at_or_below","negative_rate")}
                        for r in rows})


def validate_targets(parent, child, skills, observations, citations):
    changed = changed_branches(parent, child, skills)
    supported = {skill for row in observations if row["id"] in citations
                 for skill in row.get("supports", ())}
    if not changed or not set(changed) <= supported:
        raise ValueError("Cite skill:* evidence for affected branches including share donors: "
                         + str(sorted(set(changed) - supported)))


def compare(previous, current, nice, program, trace):
    if not previous:
        return {"status": "missing_previous_measurement"}
    if previous.get("hash") != digest({k:v for k,v in previous.items() if k != "hash"}):
        raise ValueError("Revision evidence changed")
    before = previous["measurement"]
    if (before["scope"] != current["scope"] or before["attempt"] + 1 != current["attempt"]
            or previous["next"] != current["program"] or previous["next_id"] != program.program_id
            or before["skills"].keys() != current["skills"].keys()):
        raise ValueError("Revision evidence does not match this attempt")
    changed = previous["changes"]
    if not trace and isinstance(changed, dict):
        changed = {skill: {
            "share_before": value.get("share_before"),
            "share_after": value.get("share_after"),
            "global_change": bool(value.get("global_change")),
            "changed_node_count": len(value.get("nodes") or ()),
            "changed_parameters": list(value.get("changed_parameters") or ()),
        } for skill, value in changed.items()}
    result = {"status":"observed", "previous_attempt":before["attempt"],
              "same_manifest":before["batch"] == current["batch"],
              "macro_delta":current["macro"] - before["macro"],
              "changed_branches":changed, "skills":{}}
    for skill, old in before["skills"].items():
        new = current["skills"][skill]
        values = skill_rows(nice, skill)
        rate = sum(v <= old["low_cutoff"] for v, _ in values) / len(values)
        result["skills"][skill] = dict(mean_delta=new["mean"] - old["mean"],
            n_before=old["n"], n_after=new["n"], cutoff=old["low_cutoff"],
            low_rate_before=old["at_or_below"] / old["n"], low_rate_after=rate,
            negative_rate_delta=new["negative_rate"] - old["negative_rate"])
    if trace:
        if "order" in before and "order" in current:
            old_ids, new_ids = set(before["order"]), set(current["order"])
            result["sample_turnover"] = dict(retained=len(old_ids & new_ids),
                entered=len(new_ids - old_ids), exited=len(old_ids - new_ids),
                same_order=before["order"] == current["order"])
        result["selected_delta"] = {s: current["selected"][s] - before["selected"][s]
                                    for s in current["skills"]}
        result["previous_hypothesis"] = previous["hypothesis"]
        result["expected_flow_change"] = previous["expected_flow_change"]
    return result


def revision_history(records, *, round_index, current, trace, current_program=None):
    """Same-round committed revision summaries; never carry sample lists to roles."""
    rows = sorted((r for r in records if r.get("round") == round_index
                   and r.get("attempt", 0) < current["attempt"]),
                  key=lambda r: r["attempt"])
    if len({r["attempt"] for r in rows}) != len(rows):
        raise ValueError("Duplicate committed revision history attempt")
    history = []
    for record in rows:
        attempt = record["attempt"]
        link = record.get("revision_link")
        if not link:
            history.append({"status": "missing_previous_measurement", "previous_attempt": attempt})
            continue
        if link.get("hash") != digest({k: v for k, v in link.items() if k != "hash"}):
            raise ValueError("Revision history link changed")
        before = link["measurement"]
        if (before["attempt"] != attempt or before["scope"] != current["scope"]
                or before["program"] != record.get("program_hash")
                or before["batch"] != (record.get("candidate") or {}).get("batch_id")):
            raise ValueError("Revision history scope or parent binding changed")
        following = next((r for r in rows if r["attempt"] == attempt + 1), None)
        after = current if current["attempt"] == attempt + 1 else None
        if following is not None:
            following_link = following.get("revision_link") or {}
            if following_link:
                if following_link.get("hash") != digest({
                        k: v for k, v in following_link.items() if k != "hash"}):
                    raise ValueError("Following revision history link changed")
                after = following_link.get("measurement")
                if after is not None and (after["program"] != following.get("program_hash")
                        or after["batch"] != (following.get("candidate") or {}).get("batch_id")):
                    raise ValueError("Following revision measurement binding changed")
        changes = link.get("changes") or {}
        if not trace:
            changes = {skill: {key: value[key] for key in (
                "share_before", "share_after", "global_change", "changed_parameters")
                if key in value} for skill, value in changes.items()}
        row = {"status": "missing_next_measurement", "previous_attempt": attempt,
               "previous_no_change": link.get("no_change"),
               "changed_branches": changes}
        if trace:
            for target, source in (("previous_change_summary", "change_summary"),
                                   ("previous_hypothesis", "hypothesis"),
                                   ("expected_flow_change", "expected_flow_change")):
                if source in link:
                    row[target] = link[source]
        if after is not None:
            if (after["scope"] != before["scope"] or after["attempt"] != attempt + 1
                    or after["program"] != link["next"]
                    or set(after["skills"]) != set(before["skills"])):
                raise ValueError("Revision history successor binding changed")
            row.update(status="observed", current_attempt=after["attempt"],
                       macro_before=before["macro"], macro_after=after["macro"],
                       macro_delta=after["macro"] - before["macro"],
                       skills={skill: {
                           "mean_delta": after["skills"][skill]["mean"] - stat["mean"],
                           "n_before": stat["n"], "n_after": after["skills"][skill]["n"]}
                           for skill, stat in before["skills"].items()})
            from self_curate.contracts.program import parse_program
            next_program = (parse_program(following["program"]) if following is not None
                            and following.get("program") else current_program)
            old_program = parse_program(record["program"]) if record.get("program") else None
            if old_program is not None and next_program is not None:
                if (old_program.recipe_hash != before["program"]
                        or next_program.recipe_hash != after["program"]
                        or next_program.program_id != link["next_id"]):
                    raise ValueError("Revision history program diff binding changed")
                old_nodes = {n.id: n for n in old_program.nodes}
                new_nodes = {n.id: n for n in next_program.nodes}
                actual_changes = changed_branches(old_program, next_program, before["skills"])
                if digest(actual_changes) != digest(link.get("changes") or {}):
                    raise ValueError("Revision history claimed changes differ from the actual program diff")
                changes = []
                for skill, change in actual_changes.items():
                    for node_id in change.get("nodes") or ():
                        left, right = old_nodes.get(node_id), new_nodes.get(node_id)
                        if left is None or right is None:
                            changes.append({"skill": skill, "operator": (right or left).op,
                                "parameter": "operator_presence", "before": left is not None,
                                "after": right is not None})
                            continue
                        if left.op != right.op:
                            changes.append({"skill": skill, "parameter": "operator",
                                            "before": left.op, "after": right.op})
                        for field in sorted(set(left.params) | set(right.params)):
                            if left.params.get(field) != right.params.get(field):
                                changes.append({"skill": skill, "operator": right.op,
                                    "parameter": field, "before": left.params.get(field),
                                    "after": right.params.get(field)})
                    if change.get("share_before") != change.get("share_after"):
                        changes.append({"skill": skill, "operator": "MixAllocate",
                            "parameter": "branch_token_share", "before": change.get("share_before"),
                            "after": change.get("share_after")})
                row["parameter_changes"] = changes
        history.append(row)
    return history



def diagnostic_snapshot(report, flow):
    """Keep only scoped selected-route contrasts and short, explicitly untrusted opinions."""
    import re
    from .evidence import route_concentrations, _report_hash
    if report["flow_id"] != flow["flow_id"] or report["report_hash"] != _report_hash(report):
        raise ValueError("Diagnosis report differs from committed flow or content")
    feedback = report.get("skill_feedback") or {}
    cited = {x.get("evidence_id") for x in report.get("observations", []) if isinstance(x, dict)}
    contrasts = route_concentrations(feedback, flow)
    for c in contrasts:
        c["cited"] = c["route_id"] in cited
    def quote(text):
        text = " ".join(str(text or "").split())
        return re.sub(r"(?i)\b(?:[FENRHT]\d+|(?:art|evi|if)-[a-f0-9]{8,})\b", "[past-ref]", text)[:160]
    advice = [{"action":x["action"], "reason":quote(x.get("reason"))}
              for x in (report.get("recommended_changes") or [])[:2]]
    bypass = ((flow["nodes"][-1].get("details") or {}).get("length_policy") or {})
    return dict(report_hash=report["report_hash"], contrasts=contrasts, advice=advice,
                bypassed=list(bypass.get("nodes") or []) if bypass.get("skipped") else [])


def attach_diagnoses(memory, records, snapshots, current_contrasts, round_index):
    """Join by committed attempt and report, never by role-local aliases."""
    rows = {r["attempt"]:r for r in records if r["round"] == round_index}
    def signature(c):
        return (c["scored_skill"], tuple(c["source_skills"]), tuple(map(tuple,c["candidates"])))
    current = {signature(c) for c in current_contrasts if not c["omitted_nodes"]}
    for transition in memory:
        i = transition["previous_attempt"]
        link = rows[i].get("revision_link")
        if not link:
            continue
        data = snapshots[(round_index,i)]
        if data["report_hash"] != link["report_hash"]:
            raise ValueError("Historical diagnosis report hash changed")
        def repeated(c):
            return not c["omitted_nodes"] and signature(c) in current
        ordered = sorted(data["contrasts"],key=lambda c:(not c["cited"],not repeated(c)))
        risks = []
        for c in ordered[:2]:
            targets = {node for node,op in c["candidates"]}
            touched = sorted(targets.intersection(
                n for change in link["changes"].values() for n in change.get("nodes", [])))
            risks.append({**{k:c[k] for k in ("scored_skill","source_skills","low_of_n",
                            "other_low_of_n","candidates","cited","omitted_nodes")},
                          "same_chain_enriched_now":repeated(c) if not c["omitted_nodes"] else None,
                          "edited_candidate_nodes":touched})
        transition["past_review"] = dict(low_routes=risks, leval_opinion=data["advice"],
            remaining_routes=len(ordered)-len(risks), length_bypassed=data["bypassed"],
            lopt_no_change=link.get("no_change"))


def execution_issue(record, attempt):
    """Only deterministic selection failures; infrastructure exceptions never enter this table."""
    selection = record.get("selection") or {}
    diagnostics = selection.get("diagnostics") or record.get("diagnostics") or {}
    violations = diagnostics.get("violations") or []
    nodes = {n["id"]:n for n in record["program"]["nodes"]}
    failed = {v.partition(":")[2] for v in violations if isinstance(v,str)}
    length = diagnostics.get("length_policy") or {}
    if length.get("skipped"):
        failed.update(length.get("nodes") or [])
    for trace in selection.get("traces") or []:
        if not trace["output_ids"] and any(ids for _,ids in trace["inputs"]):
            failed.add(trace["node_id"])
    for item in diagnostics.get("operator_effects", []):
        if item["edits"]:
            failed.add(item["node"])
    return {"attempt":attempt, "reason":record["selection_reason"],
            "turnover":diagnostics.get("turnover"),
            "violations":violations[:9], "same_as":diagnostics.get("same_as_attempt"),
            "affected":[[key,nodes[key]["op"],nodes[key]["params"]] for key in sorted(failed)
                        if key in nodes and nodes[key]["op"] not in ("MixAllocate","QualityGate")][:9]}



def selection_signatures(nodes):
    """Order and membership have different effects. Never expose row IDs to roles."""
    result = {}
    for node in nodes:
        if isinstance(node, dict):
            key, op = node["node_id"], node["operator"]
            inputs, outputs = node["input_ids"], node["output_ids"]
        else:
            key, op = node.node_id, node.operator
            inputs = [x for _,ids in node.inputs for x in ids]
            outputs = node.output_ids
        result[key] = {"op":op, "input":digest(list(inputs)),
                       "members":digest(sorted(set(outputs))), "order":digest(list(outputs)),
                       "count":len(outputs)}
    return result


def nearest_batch(order, batches):
    ids = set(order)
    if not ids or len(ids) != len(order):
        raise ValueError("Turnover requires unique nonempty selection")
    candidates = []
    for attempt, prior in batches:
        if len(prior) != len(ids) or len(set(prior)) != len(ids):
            raise ValueError("Round batch size or uniqueness changed")
        candidates.append((len(ids.difference(prior)), -attempt))
    if not candidates:
        return None
    changed, neg = min(candidates)
    return dict(reference_attempt=-neg, new_members=changed, total=len(ids),
                min_new=(len(ids)+9)//10, passed=10*changed >= len(ids))


def selection_effects(before, after, old_program, new_program):
    old = {x["id"]:x for x in old_program["nodes"]}
    new = {x["id"]:x for x in new_program["nodes"]}
    changes = []
    for key in dict.fromkeys([*old,*new,*after]):
        left, right = before.get(key), after.get(key)
        fields = {}
        a,b = old.get(key,{}).get("params",{}),new.get(key,{}).get("params",{})
        for name in sorted(set(a)|set(b)):
            if a.get(name) != b.get(name):
                fields[name] = [a.get(name), b.get(name)]
        if not left or not right or left["op"] != right["op"]:
            effect = "structure_changed"
        elif left["input"] != right["input"]:
            effect = ("changed_input_same_members" if left["members"] == right["members"]
                      else "changed_input_and_members")
        elif not fields:
            continue
        elif left["members"] != right["members"]:
            effect = "changed_members"
        elif left["order"] != right["order"]:
            effect = "order_only"
        else:
            effect = "identical_output"
        changes.append(dict(node=key, operator=(right or left)["op"] if right or left else None,
                            edits=fields, effect=effect))
    return changes
