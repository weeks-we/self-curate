# EXP002 Lopt prompt 协议与示例

2026-11-25。协议文件：

- `configs/ordinary/prompts/lopt.json`（角色说明、任务列表）
- `configs/ordinary/prompts/lopt_tasks.json`（三任务 schema、拒绝规则）
- `configs/ordinary/prompts/lopt_tasks.lock.json`（2026-11-25 冻结 hash）

角色模型只通过结构化字段执行；自由文本只作 rationale，不参与技能/算子解析。

## 1. 任务一览

| 任务 | 触发 | 输出 | 约束 |
|---|---|---|---|
| `initial_program` | 每个 (model, domain) 配对一次 | 完整 `ProgramSpec` | `parent_id=null`；V0/V1/V3 共用 |
| `round_policy` | 每轮外层（V0 审计 / V3）；V1 不调用 | `main_skills` + `policy` + `rationale` | 技能必须来自目录；不执行刷新 |
| `inner_revision` | 仅 V3，每轮 ≤5 次 | 完整 `ProgramSpec` | parent/hash 必须匹配；不改固定策略 |

## 2. `initial_program`

输入示例（系统提供，不含最终测试）：

```json
{
  "task": "initial_program",
  "model_ref": {"model_hash": "sha256:...", "tokenizer_hash": "sha256:..."},
  "development_result": {
    "result_id": "dev-9b-coding-initial",
    "overall": {"metric": "pending", "value": null},
    "per_skill": {"coding.dp": null, "coding.graph": null}
  },
  "skill_catalog": ["coding.dp", "coding.graph"],
  "operator_catalog": ["SkillSelect", "NLLSelect", "EntropySelect", "LengthSelect", "DedupSelect", "SampleSelect", "TaskLimitSelect", "MixAllocate"],
  "metric_catalog": ["pending"],
  "budget": {"selected_records": null, "epochs": null},
  "prompt_version": "2026-11-25"
}
```

输出示例（合法最小程序；实际参数须来自算子目录）：

```json
{
  "task": "initial_program",
  "program": {
    "schema_version": "1",
    "program_id": "init-coding-v1",
    "parent_id": null,
    "seed": 42,
    "output": "sample",
    "nodes": [
      {
        "id": "sample",
        "op": "SampleSelect",
        "inputs": ["eligible_pool"],
        "params": {"method": "uniform", "size": 1000, "seed": 42, "missing_policy": "error"}
      }
    ]
  },
  "rationale": "Start from broad uniform coverage before any targeted filtering.",
  "hypothesis": "A broad start reduces early overfitting to one skill.",
  "cited_feedback_id": "dev-9b-coding-initial"
}
```

拒绝：`parent_id` 非 null、未知算子/节点/输入、参数 schema 失败、每个版本各自生成起点。

## 3. `round_policy`

**V1 不调用本任务。** V1 的方向集合在初始程序冻结时由系统从 `SkillSelect.skills` /
`NLLSelect|EntropySelect(scope=skill_evidence).skill` 解析，写入
`SkillDirection {skills, program_hash, source, direction_hash}`；各轮复用，不重新询问 Lopt。
程序无显式技能时，确定性回退到完整技能目录并标记
`full_catalog_no_explicit_restriction`。

输入示例：

```json
{
  "task": "round_policy",
  "outer_round": 1,
  "mode": "V1",
  "accepted_model_ref": {"model_hash": "sha256:..."},
  "development_result": {
    "result_id": "dev-round1-accepted",
    "overall": {"metric": "pending", "value": null},
    "per_skill": {"coding.dp": null, "coding.graph": null}
  },
  "history": [{"round": 0, "accepted": true, "main_skills": [], "result_id": "dev-initial"}],
  "skill_catalog": ["coding.dp", "coding.graph"],
  "metric_catalog": ["pending"],
  "budget": {"per_round_selected_records": null, "epochs": null},
  "prompt_version": "2026-11-25"
}
```

输出示例：

```json
{
  "task": "round_policy",
  "main_skills": ["coding.dp"],
  "policy": "Spend this round on dynamic-programming items; keep graph coverage unchanged.",
  "rationale": "coding.dp is the lowest per-skill result and did not improve last round.",
  "cited_feedback_id": "dev-round1-accepted"
}
```

拒绝：空列表、目录外技能 ID、用算子/数据 ID 冒充技能、声称已经刷新或执行计划。

## 4. `inner_revision`（仅 V3）

输入示例：

```json
{
  "task": "inner_revision",
  "mode": "V3",
  "parent_program": {
    "program_id": "init-coding-v1",
    "recipe_hash": "4b99a9e4a4ec...",
    "program": {"schema_version": "1", "program_id": "init-coding-v1", "parent_id": null, "seed": 42, "output": "sample", "nodes": ["..."]}
  },
  "evaluation_feedback": {
    "feedback_id": "v3-r1-a1",
    "metrics": {"overall": null, "main_skill": null},
    "constraints": {"feasible": true}
  },
  "skill_catalog": ["coding.dp", "coding.graph"],
  "operator_catalog": ["SampleSelect", "LengthSelect", "MixAllocate"],
  "fixed_policy": {"max_attempts": 5, "no_metric_drift": true},
  "attempt_index": 1,
  "max_attempts": 5,
  "prompt_version": "2026-11-25"
}
```

输出示例：

```json
{
  "task": "inner_revision",
  "parent_program_id": "init-coding-v1",
  "parent_recipe_hash": "4b99a9e4a4ec...",
  "program": {
    "schema_version": "1",
    "program_id": "init-coding-v2",
    "parent_id": "init-coding-v1",
    "seed": 42,
    "output": "sample",
    "nodes": [
      {
        "id": "sample",
        "op": "SampleSelect",
        "inputs": ["eligible_pool"],
        "params": {"method": "uniform", "size": 800, "seed": 42, "missing_policy": "error"}
      }
    ]
  },
  "change_summary": "Reduce the subset from 1000 to 800 records.",
  "hypothesis": "The first attempt was dominated by redundant easy items.",
  "cited_feedback_id": "v3-r1-a1"
}
```

拒绝：`mode != V3`、attempt 越界、parent ID/hash 不匹配、`program.parent_id` 与 parent 不一致、
ProgramSpec 校验失败、改动固定策略/目标/reference。

## 5. 冻结与校验

- `lopt_tasks.lock.json` 记录 `lopt.json` 与 `lopt_tasks.json` 的 SHA256；改动 prompt 必须重算。
- 每次生成记录 `model_hash + development_result_id + prompt_version/hash + program_hash`。
- 协议校验由 `agents/lopt_tasks.py` 执行；模型调用、结果存储、refresh 绑定和接受判定尚未接线。
