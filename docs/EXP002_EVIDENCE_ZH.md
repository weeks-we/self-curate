# EXP002 三角色生产闭环：样本流、受控调查、证据修订与服务器入口

本文件说明本轮实际接入的生产入口、本地 CPU/脚本化 HTTP 验收边界，以及仍只能由真实模型／服务器验收的部分。它不把脚本化模型回复、tiny model 或 mock 结果当作真实研究结论。

## 1. 本轮修复的五个入口

| 缺口 | 生产入口 | 关键实现 |
|---|---|---|
| server 只做 preflight | `experiments/ordinary/v3_production.py` `preflight_server_v3_bundle`、`run_server_v3_bundle`；`exp002_entry.py --preflight` | preflight 只校验配置/资产；run 校验通过后导入 site 工厂并真正执行 V3 全流程。无 tiny 回退。 |
| 手册只进 default_prompts | `agents/prompts.py` `load_prompts`/`default_prompts` 共用 `_compose`；`agents/ordinary.py build_runtime` | 模板 + `role_manuals.json` + 协议合成同一 prompt；prompt hash 含手册 revision/hash；`prompts.lock.json` 固定文件。 |
| 固定 `investigate()` 冒充自主调查 | `analysis/sessions.py` `LexecSession`、`LevalSession` | 真实 `execute_program` 节点后暂停，模型选择继续/诊断/停止；Leval 由模型多次调用受限工具，代码校验事实和引用。 |
| Lopt 固定规则改程序 | `analysis/lopt_evidence.py` `LoptEvidenceRunner` | 通过 Lopt `inner_revision` 任务返回完整子 ProgramSpec、父身份、报告/观察引用、假设、预期流变化和验证指标；代码校验。 |
| 上下文只删 history | `agents/context.py` `ContextPolicy`/`pack_role_context`；`RoleRuntime` | 预算覆盖 system/manual/protocol、工具定义、任务状态、历史、输出预留；按固定顺序裁剪并记录；恢复重新绑定 counter/policy。 |

## 2. 实际加载的角色操作手册与 prompt 身份

手册文件：`configs/ordinary/prompts/role_manuals.json`，revision=`exp002-role-manual-v1`。角色模板文件：`lexec.json`、`leval.json`、`lopt.json`。锁文件：`prompts.lock.json`。

`default_prompts()` 与 `load_prompts(directory)` 现在走同一条 `_compose` 路径：模板 instructions + 手册 instructions + `PROTOCOLS[role]`。`PromptTemplate.render()` 实际发送给模型的 system prompt 同时包含：

- `instructions`（模板 + 手册正文）
- `protocol`
- `manual = {id, revision, hash}`
- Lopt 的 `tasks_config`/`task_ids`（仍为 initial_program、round_policy、inner_revision）

`RoleRuntime` 保存 prompt hash、tool names、task states、context policy；恢复时校验并重新绑定 tokenizer/counter 和预算配置。脚本化 HTTP 验收检查了实际请求 system message 中含 `Lexec workflow: preflight` 和 `exp002-role-manual-v1`。

## 3. 样本流

生产模块：`src/self_curate/analysis/sample_flow.py`。轨迹由真实 `execute_program`/`NodeTrace` 生成，包含：

- header：run/branch/round/attempt、execution id、program/context/snapshot、base/reference model、tokenizer/template、budget/quality；
- 每节点：node/operator/parents、params/hash、有序输入/输出 ID、逐条 content/record/tokenization checksum、排除原因、决策详情、节点计数；
- 每个样本的 static 字段和每个 NLL/entropy cell 的 model/spec/computation/provenance；允许不同样本/字段来自不同模型版本；
- final BatchManifest、selection/training order、training data hash。

发布目录使用 `_staging_directory` + `_publish`，`complete.json` 绑定 `flow_id` 和文件 checksum；恢复只读已发布产物，校验失败拒绝。查询接口：`flow_summary`、`node_summary`、`exclusion_reasons`、`sample_path`、`node_samples`、`group_stats`、`metric_coverage`、`verify_flow`。

示例：`runs/exp002-v3-bundle-cpu/run/evidence/round-01/attempt-01/flow/flow.json`。该流来自 V3 local tiny 组合，`final_order` 为 `["v3-11","v3-3"]`，节点包含 `eligible_pool → skills → sample → final_batch`；`sample_path("v3-11")` 可看到每节点输入/输出和最终入选。多分支程序由 `parents`、`input_ids`、`output_ids` 分别保留。

执行过程中，`build_partial_flow` 让 Lexec 在节点完成后查询已经产生的部分流；最终 BatchManifest 只在成功打包后发布。

## 4. Lexec 交互执行

`LexecSession` 作为 `execute_program(step_callback=...)` 的真实回调：

1. 节点算子执行完成，代码生成有界节点摘要（输入/输出、唯一性、排除原因、参数、重复 ID）。
2. 模型在真实 harness 中返回 `continue`、`diagnose`、`request_recompute` 或 `stop`。
3. 允许的工具仅限 Lexec 白名单；请求中带 `program`/`budget`/`quality`/`objective`/`seed` 等字段会被拒绝。
4. 工具观察写入 role history/task state，并由 `LiveToolbox` 持久化到 `lexec-tool-calls.json`；中断恢复时按请求 replay。
5. 只有全部节点完成且打包成功，才发布精确 BatchManifest；节点异常或模型停止返回结构化诊断。

本地示例：`runs/exp002-v3-bundle-cpu/run/evidence/round-01/attempt-01/lexec-diagnostic.json`、`lexec-tool-calls.json`。服务器 harness 示例：`runs/server-v3-harness/run/evidence/round-01/attempt-01/`。

## 5. Leval 调查

`LevalSession` 通过现有 `ToolCallingAgent` 多轮调用受限工具；模型只返回 `call` 或 `final`。最终报告只允许：

- `observations`：引用已记录工具调用编号；
- `hypotheses`：文本 + support + counter-evidence；
- `unresolved`；
- `recommended_changes`：固定枚举，且 `requires_verification=true`；
- `insufficient_evidence`。

代码用实际工具观察重建 `questions`/`observations`，并用 `validate_report` 校验 flow、dev report、exposure 引用。工具结果有大小和调用数上限；`evaluation_summary` 的分母、`skill_changes` 的逐题翻转、`output_failures` 的截断/格式故障、`training_exposure` 和筛选路径都来自确定性计算，不是模型编造。

`LevalInvestigator.investigate()` 保留为确定性分析工具/测试基线；正式 V3 路径使用 `LevalSession`。

## 6. NICE / 候选 SFT 分析

- NICE：`analyze_nice` 只报告已计算 influence；`excluded_influence_computed=false`，明确 `NOT_EVALUATED`，不声称被排除样本更优。
- 候选 SFT：本地 `LocalValidator` 在 `inner_mode=candidate_sft` 时经 `BackendTrainer` 训练隔离候选分支，并把 cost receipt、候选模型前后身份写入 exposure；服务器由 site `dev_evaluator`/trainer 执行。`analyze_sft` 连接逐题变化、输出故障、实际曝光、flow 筛选节点；相关关系只作为假设。

## 7. Lopt 证据修订

`LoptEvidenceRunner` 使用现有 Lopt 任务接口（`inner_revision`），要求模型返回：

- 完整子 ProgramSpec；
- `parent_program_id` / `parent_recipe_hash`；
- `cited_feedback_id` = 当前报告 hash；
- `cited_observation_ids`（报告内具体观察 ID）；
- `change_summary`、`hypothesis`、`expected_flow_change`、`validation_metric`。

代码校验报告确实存在、引用属于当前 flow/report、程序通过 `parse_program`、父身份一致、变更节点数/节点数/份额/seed 符合固定 `EditPolicy`；允许 `no_change=true` 返回精确父程序，不强制改 hash。`V3` 服务器策略是 strict：模型无法给出合法修订时停止，不合成规则修订。`evolve_program_from_report` 仅保留为显式测试替身。

本地 V3 状态：round 1 `14f4b29e...`，round 2/3 `4b5f1c09...`；round 2 flow 的 `SampleSelect.params.method` 为 `ranked`，证明下一次执行消费了证据修订。

## 8. 完整上下文预算

`ContextPolicy(limit, output_reserve, tool_tokens, estimator, margin_tokens, counter_kind)`。请求预算包括：

- system prompt（模板 + 手册 + 协议）；
- 工具定义（由 `tools_by_role` 序列化估算）；
- 当前 work、task state；
- 选入历史/摘要；
- 输出预留和 margin。

裁剪顺序：工具结果大小/分页 → 移除最旧可选历史 → 带原始 call_id 引用的任务摘要 → 仍超预算则 `ContractError` 阻断，不发送超长请求。历史 before 记录 `context_budget` 决策（limit、estimated、estimator、history_omitted、tool_tokens、policy_hash）。恢复时 `RoleRuntime.restore(..., token_counter=...)` 重新绑定计数器；预算会话缺少计数器会拒绝恢复。

验收：`runs/check_tri_role_evidence.py` 覆盖无历史、历史裁剪、大工具定义阻断、恢复重绑；`runs/check_server_v3_harness.py` 覆盖当前 `skill_conditioned_v1` 正常 32K 角色上下文（输出预留 2048）的完整 HTTP 请求预算，并保留 8K/1024 负例验证超限在 HTTP 发送前阻断且无修复调用或训练（8K 拒绝只记作预期负例，不记作兼容通过）。

## 9. 服务器 V3：preflight 与 run

`preflight_server_v3_bundle` 只校验，不加载权重、不执行：

- schema/execution=server；
- `bindings` 文件、`models`、asset seal、server smoke receipt（`test_profile=true` 时显式允许 synthetic 测试）；
- `pool/pool.jsonl`、`program`、`config`、`site_module`；
- `skill_catalog`、`round_budgets`、`inner_mode`、`epoch_policy`、`dev_count`、`improvement_threshold`、`budget`。

`run_server_v3_bundle` 在 preflight 通过后导入 `site_module`，调用 `build_site(bundle=..., output=...)`，得到：

- `backend`（现有 `OrdinaryBackend` 契约）
- `records`（冻结 `MetricView` 记录）与 `rows`
- `initial`、`store`、`model_ref`
- `trainer`（`BackendTrainer` 契约）
- `dev_evaluator`（返回 task-level rows、value、exposure、cost）
- `role_client_factory(model_ref, tools_by_role)`
- `refresh`、`acceptance`
- 可选 `endpoint`、`model_id`、`proxy_test`、`identity_check`、`context_policy`、`token_counter`、`prompts`

核心流程在 `ServerV3BundleRuntime` 中实现，site 不重写 Lopt→Lexec→BatchManifest→候选评价→Leval→Lopt 修订→历史最佳→外层训练/接受→下一轮。正常服务器使用真实 `SmolSharedRoleClient`/`build_team`；测试 site 使用脚本化 HTTP 和 CPU tiny。

命令：

```powershell
# 只 preflight
python -m self_curate.experiments.ordinary.exp002_entry --bundle <server-bundle.json> --output <out> --preflight

# 正式运行（server bundle）
python -m self_curate.experiments.ordinary.exp002_entry --bundle <server-bundle.json> --output <out>

# 恢复
python -m self_curate.experiments.ordinary.exp002_entry --bundle <server-bundle.json> --output <out> --resume
```

本地脚本化 HTTP 验收（需要 `runs/qwen3-rerun-review/cpu-deps` 的 smolagents/openai 依赖）：

```powershell
$env:PYTHONPATH="src;runs;runs/qwen3-rerun-review/cpu-deps;runs/role-harness-deps"
$env:NO_PROXY="127.0.0.1,localhost"
python runs/check_server_v3_harness.py
```

该检查实际经过 `build_bundle -> run_server_v3_bundle -> build_team -> SmolSharedRoleClient -> ToolCallingAgent`，由本地假 HTTP 服务返回脚本化 tool call/final answer；证明协议与调度，不证明真实模型调查质量。检查包含：

- 正常组合：`protocol=skill_conditioned_v1`、`history_protocol=structured_round_v1`、`run_initial_dev=true`、`inner_mode=nice`、`nice_rollouts=1`、`context_tokens=32768`、`context_output_reserve=2048`；完整保留 Initial dev、round policy/initial program、Lexec/Leval、NICE、Lopt 修订、after-training review、acceptance、resume/interruption recovery。
- 8K 负例：同样保留阶段与必要输入，但 `context_tokens=8192`、`context_output_reserve=1024`；预期在 HTTP 发送前以 `ContextBudgetExceeded` 阻断，且无重复修复调用或训练。该结果记录为 `compatible_pass=false`，不得当作兼容通过。

结果摘要写入 `runs/server-v3-harness/check-summary.json`（最新运行日志 `runs/check_server_v3_harness_v2.log`）。

## 10. 本地验收日志

- `runs/check_server_v3_harness.py` → 0（最新日志 `runs/check_server_v3_harness_v2.log`，摘要 `runs/server-v3-harness/check-summary.json`）：当前 `skill_conditioned_v1` 正常 32K 组合通过（Initial dev、15 attempts、3 rounds、`initial_program` 与每轮 policy、完整 Leval NICE validity/distribution/trace/evidence、after-training review、acceptance、resume 不重复调用、脚本化中断恢复、缺资产拒绝；所有 context 回执 `limit=32768/output_max=2048` 且 `passed=true`）；8K/1024 负例按预期在 HTTP 发送前阻断（`ContextBudgetExceeded`，2 个 blocked 事件、7 个实际 dispatch、无修复调用、无训练；`compatible_pass=false`，不是兼容通过）。
- `runs/check_tri_role_evidence.py` → 0，日志 `runs/tri-role-evidence27.log`：flow/query/tamper、Lexec 短缺口、Leval 分母/翻转/截断/覆盖、NICE disclaimer、Lopt 引用/非法响应拒绝、工具隔离/预算、prompt/上下文预算、模型/工具 replay、恢复、server 缺资产。
- `runs/check_prompts.py` → 0：prompt lock、单一合成、手册身份、Lopt 三任务。
- `runs/check_exp002_v3_bundle_cpu.py` → 0，日志 `runs/v3-evidence19.log`：本地 V3 3×5、证据路径、程序修订、resume。
- `runs/run_final_checks.py` → 0，33/33，日志 `runs/server-final-checks4.log`。
- `runs/verify_baseline_short.py` → 0，12/12，日志 `runs/server-verify-short4.log`、`runs/baseline-short-verification-20261206-224708`。
- ordinary smoke：base 解释器 `runs/server-smoke-base.log` 退出 1（缺 `smolagents`）；CPU-deps 环境 `runs/server-smoke-cpudeps.log` 退出 0，50/50。3.10 隔离环境因 `jiter` 为 cp312 退出 1，未冒充通过。

所有本地测试位于忽略的 `runs/`。没有提交、推送、合并 Git；没有启动真实 GPU/容器/付费 API。

## 11. 仍需用户确定的研究参数

1. 最终 EXP002 模型、资产 revision、tokenizer/template、初始 checkpoint。
2. 正式训练 LR、seed、epochs、global batch、最大长度、mask/loss 策略。
3. 每轮/总选择配额、V3 `round_budgets`、`dev_count`、`improvement_threshold`、`epoch_policy`。
4. V3 `inner_mode` 选 NICE 还是候选 SFT；NICE influence/rollout/梯度资产。
5. NICE 诊断补算授权范围、预算和现有计算服务绑定。
6. 真实 Leval dev 判分任务集、逐题输出/截断记录和实际训练 exposure 来源。
7. 真实 Lopt model client、证据报告筛选和程序编辑策略。
8. Server V3 的 bindings、asset seal、role client、dev evaluator、trainer 与真实 smoke 配置。

## 12. 只能真实模型／服务器验收

- 真实 tokenizer/权重、真实 ToolCallingAgent 与 `SmolSharedRoleClient` 三角色调用质量。
- 真实 Leval 判分、逐题输出、截断/格式故障、实际训练 exposure。
- 真实 NICE influence/rollout/梯度计算和候选集合代理评价。
- 真实候选 SFT/FSDP2 多 rank 训练、cost receipt、恢复与曝光去重。
- Server V3 真实 asset seal/bindings、role client、dev evaluator、trainer、preflight/smoke。
- 真实 vLLM/官方 grader/容器 digest、真实 API、CUDA 确定性和吞吐。


## 13. 2026-12-06 ???????????????????/????

### ??????

`agents/context.py` ? `TokenAccount.check()` ? `SmolSharedRoleClient` ?
`BoundedModel.generate()` ?????????????????? messages
?? smolagents ?? system????? prompt???????assistant tool calls?
tool observations???? tool schema??? `max_tokens` ? margin ?????
tokenizer/chat template ????? `exact=true`???????
`estimator=chars_div_3`????? tokenizer ???`max_tokens` ????
`ContextPolicy.output_reserve`??????`RoleRuntime` ???? history ???
????????????????

?????? `context-<scope>.jsonl` ???role?call_id?sequence?model/tokenizer
???estimator?message/tool/output/margin/total tokens?limit?passed?
????? `LiveToolbox` ???????????? `tool-results/<hash>.json`?
???????? `result_ref`?

### ??????

`agents/tool_budget.py` ? `ToolBudget` ????????
`ToolCallingAgent` ???`bind_role_tool` ? `LiveToolbox.call`?? session
?????? `reserve()`????Leval session?runtime total ????????
???????????????????????????`final_answer` ?????
?????????????? `tool-budget.json`????????????????
request hash replay?????????????`request_recompute` ?? side effect
???????????/???????

### ??/????

`ServerV3BundleRuntime` ???? `test_profile` ?????????????
?? bundle ?? `proxy_test`?fixture tokenizer?fixture records?local/mock/tiny
backend?synthetic site/role client/trainer/dev evaluator/refresh??? dev evaluator
?????? `synthetic=false`??? profile ?????? `synthetic=true`?
preflight ??? bundle ?? test flag ? `test_profile_required:*`??? profile
??? `test_profile_ready` ??? `synthetic=true`?`run-profile.json` ??
profile?model/tokenizer?prompt hashes?site module?bundle hash??????????

### ??????

- `runs/check_budget_tools_modes.py` ? 0?`runs/budget-tools-modes7.log`?
  ? system?? tools????????????????? history ????????
  ??+???????????????????replay?final_answer?????????
  ??/?? mode?synthetic ?????run-profile ???
- `runs/check_native_tool_budget.py` ? 0?`runs/native-tool-budget6.log`?
  ?? ToolCallingAgent ??????????????????????????
- `runs/check_context_harness.py` ? 0?`runs/context-harness4.log`?
  ????? HTTP ????????????????????
- `runs/check_server_v3_harness.py` ? 0?`runs/server-budget8.log`?
  ?? server ????? `context-*.jsonl`?`tool-budget.json`?`tool-results/`?
  test profile ?? synthetic?15 attempts??????resume??????
- `runs/run_final_checks.py` ? 0?34/34?`runs/final-budget4.log`?
- `runs/verify_baseline_short.py` ? 0?13/13?`runs/verify-budget4.log`?
  `runs/baseline-short-verification-20261206-233658`?
- ordinary smoke?base ????? 1?? `smolagents`??CPU-deps ???? 0?
  50/50?`runs/smoke-cpudeps-budget.log`??


## 14. 2026-12-07 ?????? operation ID ??????

### ?????

`agents/tool_budget.py` ? side-effect token ?????? `operation_id`????
request?request hash?scope???? `operation_state`??? reserve ?? ID?
?????? ID????? `new_operation=True` ???????`LiveToolbox`
? `request_recompute` ????????

1. `ToolBudget.reserve(side_effect=True)` ???? operation ID ??????
2. ????????? `query(operation_id)`?
3. `completed`??? request hash/?????? `complete()` ????
4. `running`??? running ??? `SideEffectInFlight`????????????
5. `not_executed`??????? operation ID ?????
6. `failed_confirmed`/`unknown`/????/????? operation ID??? unknown
   ? legacy_uncertain?????????????
7. ???/?????? callable????????????????????????

`failed_before_execution`?`failed_confirmed` ? `unknown` ??????????
??????????????`agents/side_effects.py` ??
`SideEffectReceipt`/`LegacyCallableService`???????????

### ?????

`TokenAccount.check` ?????? `message_count_method/message_tokens/
message_exact`?`tool_count_method/tool_tokens/tool_exact`?
`protocol_overhead_method/protocol_overhead_tokens`?`fallback_used/
fallback_reason`????????? chat template?????????
`fallback=error|estimate` ???????? schema ??????????
`tool_exact=false`????? `exact` ????????????????????
true??????? margin????????????`run-profile.json` ??
context policy ? fallback????????

### ????

- `runs/check_side_effect_recovery.py` ? 0?`runs/side-effect-recovery9.log`?
  ????????? operation??????????????? execute_count=1?
  running ????? operation ID/? request hash/? request hash/?? result
  ?????? unknown????????????????? operation?tokenizer
  ??/????/?????????????
  `runs/side-effect-recovery/receipt-integrity.json`?
- `runs/check_budget_tools_modes.py` ? 0?`runs/budget-tools-modes10.log`?
- `runs/check_native_tool_budget.py` ? 0?`runs/native-side-effect-final.log`?
- `runs/check_context_harness.py` ? 0?`runs/context-side-effect-final.log`?
- `runs/check_server_v3_harness.py` ? 0?`runs/server-side-effect-final.log`?
- `runs/run_final_checks.py` ? 0?35/35?`runs/final-side-effect3.log`?
- `runs/verify_baseline_short.py` ? 0?14/14?`runs/verify-side-effect2.log`?
  `runs/baseline-short-verification-20261207-143147`?

- ordinary smoke latest: base `runs/smoke-base-sideeffect.log` exit 1; CPU-deps `runs/smoke-cpudeps-sideeffect.log` exit 0 (50/50).


### 2026-12-07 ????????

`LiveToolbox._validate_receipt_identity` ??? completed/replay/retry ?????
receipt.operation_id ??????? operation ID?request_hash ???????
submit ?? request hash?completed receipt ??? result ? result_hash??
`digest(result) == result_hash`?????????????? unknown ??
`SideEffectUnknown`???? completed???????????`_receipt()` ???
expected operation ID ???????????????
`runs/side-effect-recovery9.log` ? `runs/side-effect-recovery/receipt-integrity.json`?
?????? `runs/side-effect-recovery/evidence.json` ? execute_count=1?
??????????? 35/35?14/14????????????????????
