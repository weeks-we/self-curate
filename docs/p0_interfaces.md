# P0 核心契约与跨模块交接

本页契约在 0.4.1 补齐；当前包 0.16.0，schema_version=1，校验语义 p0-v3；M1/P0 schema保持不变；M2当前为m2-v3任务关联扩展。

0.10.1 的 [NLL/entropy producer](SIGNAL_COMPUTATION_ZH.md) 复用 ModelRef/ResourceUsage/CostLedger 和 M1 SignalRecord；不把前向统计当任务能力报告，也不改变 P0 工作流格式。
此前审计中的五个缺失核心契约均已补齐。

## 能力与边界

P0 冻结可序列化的数据结构、严格 JSON 边界和跨记录身份关系。
P0 契约层不执行模型、训练、梯度计算、代理 dot product、接受阈值或原子提交；样例中的奖励、向量、估值和 accept/reject 均是**声明的 mock 记录**。
内层调度和历史最佳由 search 实现；0.8.0 新增训练／任务验证及逐阶段接收／退回，见 [外层接口](OUTER_TRAINING_ZH.md)。两阶段分别复用 TrainingRecord，不改变旧单训练 RoundRecord。全局提交、完整恢复及外部任务完成对账仍待后续。搜索退出条件未配置，成本记录不等于资源预留／扣减。

## 公共入口



`parse_contract(kind, dict)` 只接受固定注册的类名，不解析代码或外部 Python 模块。
另提供 parse_task_record、parse_rollout_record、parse_evaluation_report、parse_capability_report、parse_round_record、parse_workflow_bundle。
所有新类型均可通过 `.to_dict()` 序列化；`.record_hash` 绑定规范化内容。JSON 严格拒绝未知字段、错误类型、缺必填项和不支持的 schema_version。
显式 JSON 中每个新契约的 schema_version 必填；构造 Python 对象时默认值为 1。数值缺失用 None/null，不填零。

## 任务与执行记录

| 类型 | 主要字段 |
|---|---|
| TaskBudget | max_steps、max_output_tokens、max_context_tokens、max_wall_seconds，均为显式正预算 |
| TaskRecord | task_id/version、skills、payload/environment/scorer 的 ArtifactRef、split、budget、backend、family_ids |
| RolloutRecord | rollout_id、ModelRef、task_id/task_hash、seed/sampling、actions/observations、tokenization_hash/action_mask_hash、generated_tokens、reward、status/stop_reason、scorer、cost、backend |

TaskRecord.task_hash 包含任务、环境、评分器、split 和预算。RolloutRecord 必须匹配这份任务版本和评分器。
actions/observations 引用应分别保存真实动作 token/生成位置及完整工具上下文；P0 只核对引用与 hash 声明，不读取这些大文件。
status 支持 completed/task_failed/budget_exhausted/environment_failed/cancelled。
completed/task_failed 必须有有限 reward；环境失败/取消必须 reward=null；预算耗尽允许保留已评分或尚未评分的真实状态，并保存 stop_reason。

TaskRecord 可独立描述 train/development/test。优化用 WorkflowBundle 禁止任何 test 任务；目标梯度仅绑定 development 技能任务组。
这项契约检查不代替真实来源家族、近似题面和原始训练数据的隔离审计。
0.7.1 起，real 工作流在传入视图时还会拒绝选中轨迹中的已知 fixture/mock 来源或证据引用；没有传入视图时不声称已核对实际训练输入。

## 成本与缺失计量

| 类型 | 用途 |
|---|---|
| ResourceUsage | 复用 ComputeCost 的墙钟/GPU 秒/处理 token；另分 Agent 输入输出、评分 token、新增梯度样本/token、缓存命中、工具调用和训练监督 token |
| CostEvent | 唯一 event_id、attempt_id、operation、subject_id、可选 model_hash、执行状态、usage、receipt、backend |
| CostLedger | 某个记录范围的事件集合；禁止重复 event_id，失败/取消事件不会因结果被拒绝而消失 |
| CostRef | event_ids 加选中事件内容的 events_hash，避免事件 ID 相同而计量被替换 |

`ledger.reference(tuple_or_list_of_ids)` 生成 CostRef；`ledger.summary()` 按维度给出 known_subtotal、missing_events、total。
任一事件该维度未知时，total 为 null；显式已知零可保留为 0。空账本表示尚无事件，累计为 0，不代表执行过某项计算。
多份报告可引用同一事件，账本按事件唯一累计，不对报告引用重复相加。
P0 不执行预算预留、扣减或重试调度。P2 应复用事件 ID 做幂等记录；新的物理尝试用新的事件 ID。

## 样本侧与目标侧梯度

现有 GradientSpec/GradientFeature 继续保存样本级向量引用，缓存身份不变。
TargetGradientSpec 另声明：skill、生成动作的 GradientSpec、reward_config、advantage_config、aggregation_config，以及明确的 reward_ascent 方向。
TargetGradientFeature 保存 ModelRef、task_ids/task_set_hash、rollout_ids/rollouts_hash、vector、dimension/dtype/norm、validity、reason、cost、backend。

- `task_set_hash(tasks)`、`rollout_set_hash(rollouts)` 对唯一 ID 和完整版本作稳定绑定。
- target_version 绑定目标配置、模型、任务/rollout、向量与有效性；不能跨 checkpoint 或奖励/聚合版本复用。
- valid 目标必须有非零有限 norm、向量和计算记录；zero 必须明确 norm=0 且带理由；invalid/pending 的 norm 保持 null。
- pending 可以没有 rollout/vector，须显式 reason 和空/已有成本引用；无效或零目标不能形成有效的可排名估值。
- 样本与目标两侧核对参数坐标、投影、计算精度、变换和可选优化器状态；样本之间还必须采用相同 loss/reduction/normalization 配置。目标与 SFT loss 定义分别记录，不强行等同。

本轮不加载向量，不验证投影误差或梯度正负号的真实计算；这些属于 P3/P4。

## 固定目标与两类报告

ObjectiveSpec 保存唯一目标、显式 SkillWeight、SkillConstraint、estimator 与 acceptance_policy 的 ArtifactRef，派生 objective_hash。
当前聚合结构为显式 weighted_sum；实际技能权重、保持边界、估值器和接受阈值由配置提供，fixture 数值不作为真实实验默认。

EvaluationReport 引用 batch_id、objective_hash、每技能 TargetRef.target_version、sample_cache_keys、GradientCoverage、SkillValue、ConstraintResult、diagnostics、状态及成本。
GradientCoverage 按 ID 严格划分 required/computed/missing；有效估值必须全覆盖，目标有效，技能与约束完整。
校验器核对声明的总分是否等于固定加权和、约束结果是否满足配置的边界；不从向量计算估值。
单独解析时也要求每个 computed ID 有一个 cache 引用；valid 的目标引用与估值技能必须完整对应。
invalid/pending 可以保留部分字段，但 total_value 必须 null，不能参与 best-feasible 比较。valid 数值报告仍可能因保持约束失败而 feasible=false。
feasible 是声明状态的派生属性，不能替代完整工作流与依赖产物验证。
diagnostics 引用应包含 norm/异常、配比、来源覆盖、重复和与 best 的差异等详细报告；实际诊断的产生由后续模块负责。

CapabilityReport 引用模型、任务集合、逐任务 rollout、split 和按技能的 CapabilityMetric。
每个 metric 显式选择 task_mean 或 rollout_mean；sample_count 始终是 rollout 数，task_ids 单独保留。
校验器核对成员集合与已声明的聚合均值；有效报告要求完整的已评分结果。环境失败不能暗计为 0 后混入均值。
独立报告的指标任务/rollout 并集也必须等于报告级成员，跨技能重复出现仍允许。
uncertainty 未估计时保持 null；提供数值时必须同时提供 uncertainty_method。P0 不计算不确定性。

## 训练与轮次记录

TrainingRecord 保存 starting_model、精确 batch_id/training_data_hash、固定 recipe、status、候选 ModelRef/checkpoint、实际 processed_supervised_tokens、receipt 与 cost。
选择了多少独特 token 与实际训练处理多少 token 分开记，后者可能包含重复曝光；真实 recipe 与执行日志核验由 trainer 后端完成。
pending 不得携带伪造训练产物；completed 必须有候选/checkpoint、正训练 token 与成本；failed 保留成本和 receipt。

RoundRecord 保存 attempt_id、accepted_version 前后值、起始/最终已接受模型、目标/决策 policy hash、选中批次/估值、TrainingRecord、前后能力报告、decision/reason/evidence 与完整 attempt 成本引用。

- accept：必须引用已训练候选和有效的配对开发报告，最终模型恰为该候选，accepted_version 加 1。
- reject / needs_more_evidence / pending：已接受模型与 accepted_version 保持原值，候选训练和成本仍可保留。
- needs_more_evidence 需要已有候选及配对记录，但不会提交；证据不足的报告可显式 invalid。
- 前后能力报告须使用相同任务版本、评分器、按任务采样配置/次数及技能聚合口径；seed 原样保存，不以 rollout 数替代独立任务数。

这是记录关系校验，不执行 policy 阈值、不写 accepted_model 指针、不恢复进程状态。P2 实现这些动作后仍须产出符合契约的记录。
`round.training_use_decision` 提供 M1 状态名映射：accept→accepted、reject→rejected、pending/needs_more_evidence→pending。
该属性不写历史，不证明训练已发生；控制器必须在实际执行事件发生时，用稳定的训练 receipt 和起始模型 hash 调用 M1 使用状态接口。

## WorkflowBundle 的检查范围

Bundle 保存一个候选程序/批次、活动模型、selection_context_hash、固定目标、相关任务/rollout/梯度/报告、账本及可选 round。
按当前 m2-v3 的 hash 关系验证程序、系统上下文和 BatchManifest；所有联接使用 ID、cache_key 或内容版本，不按数组位置匹配。
同时检查成本内容引用、mock/real 域、目标任务隔离、精确训练数据/顺序和轮次模型关系。
它用于已有候选清单的跨模块交接；尚未选样或无可行清单的轮次可单独保存 RoundRecord，不需要伪造 BatchManifest。

`validate_workflow(bundle, view=None, *, expected_model=None, expected_objective=None, expected_selection_context_hash=None, expected_batch_id=None)` 返回：

- validation_scope=record_identities；只验证声明的结构和身份。
- training_inputs_verified：是否实际传入 M1 MetricView 并核对训练 token/mask 和样本梯度位置。
- artifact_contents_verified=false：不会因为 schema 合法就宣称外部向量、环境或 checkpoint 文件真实可用。
- expected_model_verified / expected_objective_verified / selection_context_verified：只有传入系统预期值并匹配时才为 true；不能仅凭包内自洽宣称符合外部固定政策。
- expected_batch_verified：只有传入并匹配系统保存的精确最佳 batch_id 时才为 true，避免完整重封装的另一份清单/训练顺序被误作历史选择。

P2 的执行交接应传入系统活动 ModelRef、固定 ObjectiveSpec、原选择 context_hash、系统保存的精确 batch_id 及 M1 MetricView，再交给对应后端核验 artifact 文件。
load_workflow 接受同名 expected 参数。P1 直接生成此包的入口见 [p1_handoff_interfaces.md](p1_handoff_interfaces.md)。
CostLedger 的内存 ID 索引不进入 JSON/hash；模型操作成本必须带 model_hash，纯选择事件允许不绑定模型。

## 本地验收命令

安装本包后，在项目根目录运行：



fixture 明确 backend=mock，包含声明的 3 任务/8 rollout、8 个样本梯度引用、2 个目标引用和完整记录链。
CLI 退出码 0 表示契约验证通过，2 表示契约或 IO 错误。它不启动 GPU，也不表示已跑通 P2 的接受/拒绝状态机。


## 2026-12-12 Framework protocol note

Framework V3 server bundles are execution contracts, not mock P0 records.
`skill_conditioned_v1`, `structured_round_v1`, per-skill 20-task development
sets, M=1/M=4 NICE and the frozen 10% quota are validated by deterministic
code; declared fixture bundle fields still do not constitute an executed
search/training event. Final benchmarks remain outside optimization context.

## 2026-12-13 IF 框架标签和外层 batch

framework_if_pool 按旧 IF 发布的 ID、内容 SHA 和原生技能重建 29,960 条记录，压缩映射不包含问答或历史长度。具体长度按模型重算。框架 LoRA 1 卡与 Full 4/8 卡均为 global 32，micro 1，累积分别 32/8/4，筛选配额独立。普通实验一配置保持原值。CPU 核验标签索引及 training_spec，真实数据重建和多卡执行待现场验收。

## 2026-12-13 独立框架手册和全参卡数

exp003_six_run plan --full-gpus 4 或 8 固定单个全参作业的 world size 和 global 32。双四卡用各自独立的计划、目录、GPU 和服务。已有计划不得覆盖。CPU 测试覆盖 9 个模型与拓扑组合及错配拒绝，新实验一当前源码的 102 分支 mock 矩阵验证通过。并行吞吐及现场服务仍待 GPU 验证。

2026-12-20 单卡首轮已发布 NICE 恢复。保留 DUAL4090_RETRY_SHORT_OPERATION，设置 DUAL4090_RESUME_LEVAL_BATCH 为已发布的首轮 quota-retry 批次 ID 后执行 resume。保留原报告、工具消耗，验证原预算前缀和发布哈希，缺失时阻断。CPU 校验刷新缓存后从 Leval 重新读证据。leval-report.json 的 skill_feedback 按技能内非零最大值均值升序，以批次等权均值比较。每技能取最低四分之一向上取整，分数并列按 ID。完整追踪写 leval-skill-paths.json，记录节点参数、输出位置与 Lexec 决策，位置不代表指标排名。证据不全只报告已核实聚合结果，no_trace 不输出路径。CPU 结构、旧回执、模拟设备检查通过，真实服务器恢复待验证。


## 2026-12-20 框架短测与正式消融共用规则

skill_conditioned_v1 的 max_refresh_records 与 max_refresh_context_tokens 未设置时按记录总量与上下文总和计算，显式上限继续执行。生成的 token_target 等于单条长度且 token_tolerance 为 0.9 时按轮配额换算整批预算。选择与恢复须验证样本数、唯一性和曝光，真实 NICE 还要求当轮主技能均有样本。共享包 dev.file_hash 与 pool.train_hash 分别绑定开发集和实际训练池。


## 2026-12-20 框架决策与恢复复核

技能条件运行中，训练回执外层 identity 绑定 checkpoint 与父链，嵌套 model_ref 表示当轮实际模型。Full 的 weights_hash 对应本轮 checkpoint，LoRA 保留基座 weights_hash 并更新 adapter_hash。内置 IF 新报告的 dev_inputs_hash 绑定有序开发任务内容。训练后开发集结果保存在 round-N/post-training-dev/evaluation.json，复用前核对轮次、模型、输入、训练顺序和报告。旧报告缺内容哈希时不能直接作为新尝试的开发集缓存。


## 2026-12-20 分技能执行与程序溯源

flow.json 按节点存储 input_segments、输入输出顺序、去除原因、参数及指标。sample-paths.jsonl 每条数据一行，flow_id 绑定轮次和尝试，step 为算子序号，source 和 input_position 为父分支及其输入位置。outcome 为该分支通过或排除，OVERLAP_OTHER_BRANCH 的 detail 为归属分支。training_position 表示候选批次顺序，不证明实际训练。complete.json 新增 paths_sha256。leval-skill-paths.json 保留低四分位样本的完整 events 和实际入选 path。无溯源角色不接收该明细。


## 2026-12-20 相邻修订反馈

正式 skill_conditioned_v1 的 NICE 修订将 revision-link.json 与 attempt.revision_link 一并记录，绑定前一报告、模型与任务范围、父子配方、技能分支改动和假设。下一次 leval-report.json 的 skill_feedback.revision_comparison 汇报实测差值。旧记录缺少链接时标记 missing_previous_measurement。完整组提供样本进出计数和分支条数变化，no_trace 不提供路径或样本进出明细。

## 2026-12-21 角色交互与分技能策略

策略请求在本轮证据注册后生成。候选量按未曝光记录的技能并集检查，仍需执行后核验配额。Leval 保留关键成功观察的原始调用号，长路径可精简重复字段但保留每步结果。Lopt 区分尝试号和修订重试号。若同次调用的初稿只缺 change_summary 和 hypothesis，允许模型在原纠错预算中补交这两个字符串。保留初稿及补交记录，合并后重验完整答案。禁止代填、跨调用拼接和自动 no_change。旧单链程序无法据此转换为分技能实验。CPU 用例 runs/check_review_wire.py 覆盖九技能示例，真实模型仍待验证。

## 2026-12-21 Prompt and evidence alignment review
Lopt must read operator parameter schemas before unfamiliar edits. metric_score_profile is explicitly a per-skill NICE summary and cannot establish NLL/entropy correlations. Leval uses available aggregates and reports missing optional fields without unnecessary tool reads. The coordinator owns final BudgetPack. CPU checks check_review_wire.py, check_review20.py and check_lopt_protocol.py passed. No real Qwen3-4B prompt reliability acceptance was performed.


## 2026-12-21 ????????????

skill_conditioned_v1 ?? framework-stage-prompt-v2 / strategy-intent-v1 / change-intent-v1 / framework-skill-feedback-v1 / framework-bidirectional-trace-v2?round_policy ?? task?main_skills?strategy_intent?policy?rationale?cited_feedback_id?initial_program ?? task?policy_hash?program?rationale?hypothesis?cited_feedback_id?inner_revision ?? task?parent IDs/hash?program?change_intent?change_summary?hypothesis?cited_feedback_id?cited_observation_ids?no_change?expected_flow_change?validation_metric?smol_client ?? interactive schema ? action=call|final?tool/request/report?lexec_* ? action/field schema ????? Python validator ????????? plain-text observations???/? scope finding????????????????????????legacy_text_observations_v1 ????????????????

finding ? schema?evidence_id?scope_hash ? statement_type/skill/node/source_branch/numerator/denominator/statistic/value/low_cutoff/sample_scope/route/data_id/raw provenance??????? finding ID ???????? audit (leval-skill-paths.json) ??????/???sample_flow v2 ? flow.json/header/sample-paths.jsonl ?? run/round/attempt/execution/program/model/snapshot ? step ???????????????????? NICE publication/operation?refresh checksum/records ?????Leval session/audit ???pending attempt?best manifest ???????????????????

## 2026-12-21 有界分步角色交互
新增 agents/guided_steps.py，以 SELF_CURATE_GUIDED_STEPS=1 显式启用，协议绑定 guided-read-decide-v1。Smol 每步收敛工具权限、原生参数和上下文；证据验真后推进，决策仍走原校验器。只读步骤原子持久化并在恢复时重新核验证据。设计及限制见 docs/GUIDED_ROLE_STEPS_ZH.md。真实服务 named tool_choice、目标 tokenizer、正式 rollout/checker 与模型能力仍待服务器验收。

## 2026-12-21 Guided READ/DECIDE wire and NICE dev-source constraints

- Guided role work uses `interaction_protocol=guided-read-decide-v1`, `guided_step` schema `guided-step-v2`, modes READ/DECIDE, states NEED_READ/READY_TO_DECIDE/BLOCKED/COMMITTED and `guided_policy` bounds (`operator_read_rounds=2`, `operators_per_read=3`, `max_stage_reads=8`, `max_pagination_pages=8`, configurable within explicit bounds). Saved guided state binds schema/protocol/role/stage/original scope/work hash/canonical model_ref/prompt contract/policy/tool names; restore replays real read-only checks and refuses changed evidence/identity without overwriting state.
- `TokenAccount` receipts now include explicit `estimator`, `estimate` and existing `exact=false` on char/3 estimates; `messages`/`tools`/output reserve/margin all counted before HTTP. `operator_catalog` request schema adds optional `limit`; complete catalog/coverage reads paginate with bound cursor/query/total/artifact_ref/scope and merge rows.
- `NICEProductionProvider` skill-conditioned reports carry `task_sources` (task_id -> frozen dev source_data_id); formal evaluator binds `row["id"]`; V3 `_validate_nice_report` requires complete mapping and matches frozen `if_dev_rows` (or test-profile dev-selection) order. Missing/tampered source mapping is rejected.

## 2026-12-21 Guided followup: pending plan, verified reuse and v3 commit

- `guided-step-v3` (protocol remains `guided-read-decide-v1`) uses pending-plan + completed-receipt semantics: each refresh recomputes pending steps from current work/scope/receipts, so dynamic Leval reads add `sample_path` after representative samples without skipping it; fixed two-step plans still advance once per item and fresh-process restore continues the next READ with no model call.
- Reused work observations are re-verified through current registered input IDs/scopes, request refs, response scopes and tool schema; caller-supplied proof is ignored, stale/missing/wrong refs or sample IDs fail, same-tool different-query observations cannot satisfy a different step, and `same_result_as_call` only resolves verified same-tool same-request sources.
- Strict producer-schema validators check every field (bool/negative/nonfinite counts, denominators/rates, structured `metric_coverage.cells`/missing semantics, finite cosine NICE scores in [-1, 1], NICE distribution/per-skill/bins, complete `operator_catalog` definitions/constraints/examples with legal empty params). Missing/invalid required stage facts fail before HTTP with `INVALID_EVIDENCE` details `{stage, missing, invalid}`; invalid refs never fall back to stale embedded summaries.
- Wire prompt, `guided_step.allowed_actions`, `remaining_operator_lookups`, filtered tool schemas and named/auto `tool_choice` share one coordinator decision. `guided-step-v3` checkpoints persist the full validated decision plus decision hash; recovery revalidates stage schema, returns it with zero model/tool calls and preserves real failed-call usage once. Legacy v2 checkpoints are rejected, not migrated. Existing v3/v3_no_trace outputs and strict-chain roots remain byte-identical.

## 2026-12-21 Guided real-server minimal acceptance entry (Qwen3-4B first)

- Added explicit model-profile contract (`model_profiles.py` + `configs/ordinary/model_profiles.json`): Qwen3-4B family `qwen3`/parser `hermes`/`enable_thinking=false`, Llama-3.1-8B `llama3`/`llama3_json` native non-thinking, Mistral-7B-v0.3 `mistral`/`mistral` native non-thinking with assistant trim; required tokenizer/template markers, non-thinking render check, model dir model_type/non-quantized check, final vLLM args and child env validation. Missing/mismatched values are rejected; `qwen3_xml` leftovers in active configs/module defaults/probe defaults were corrected to `hermes`; `SmolSharedRoleClient` real calls require explicit profile or family and no longer default to `qwen3_5`; `backend.py` no longer guesses a parser and `evaluation.py`/`site_builder.py`/`v3_production.py` no longer fill missing family with `qwen3_5`.
- Added real-server acceptance entry `scripts/ordinary/guided_role_acceptance.py` with explicit `configs/ordinary/guided_acceptance.json`: owns one single-GPU vLLM service on the user-supplied GPU UUID (only that UUID is queried; only its own process group is terminated), uses a transparent forward-only recording proxy for actual requests/responses/tokens/timing, reuses existing model/tokenizer/frozen server evidence and existing GuidedSteps/SmolSharedRoleClient/RoleRuntime/EvidenceToolbox/LiveToolbox/LevalSession/validators. It runs six minimal real-model cases: READ exact evidence -> DECIDE; permitted DECIDE `operator_catalog` supplement; Leval `representative_samples -> sample_path -> per-skill feedback`; one correction exercise; `no_trace` permissions/non-leakage; completed-step recovery with zero new chat/tokens; failures are bounded and classified as service protocol vs output format vs policy content (plus coordinator precondition/timeout), with evidence preserved. Old server runs and guided-step-v2 checkpoints are inspected read-only and rejected on copied checkpoints; output must be fresh and independent, never overwriting/migrating old state. Local CPU checks verify contracts with fake tokenizers/synthetic retained evidence only; real model/tokenizer/vLLM/GPU/grader remain server-only.

## 2026-12-22 Guided-role exhaustive contract checks and P0 A–F closure

- P0 A–F closed locally: `RequestTemplateTokenizer` separates native tokenizer from the supervision renderer and counts the complete template including tools (explicitly non-exact/server-unverified); behavioral template probes cover three profile protocols; error correction no longer contradicts schema and distinguishes `not_exercised` (exit 3) from failed/passed; `DispatchBudget` gates every chat dispatch atomically before HTTP with min(global, case, request) timeout, unknown usage tracking and SDK retries disabled; `RecordingProxy` bypasses env proxy only for loopback, bounds deadlines, uses atomic start `seq`, preserves real responses on record-write failure, and marks in-flight stop cost unknown; `classify_response_payload` layers transport/service/schema/tool_call/truncated/content and rejects `finish_reason=length`/content_filter by explicit rules. `site_builder` requires `model_profile` and profile-consistent config/tokenizer; `v3_production`/`evaluation`/`backend` profile/family/parser routing corrected; lexec preflight/shortfall/final-batch now use structured schema/validators and pseudo-enum prompt strings removed.
- Verification evidence in `runs/guided-exhaustive-contract-20261221-235123-e2fbea/`: `run_checks.py` 24/24 local cases pass; retained `check_guided_steps_protocol.py` 23/23 protocol cases pass (`runs/guided-protocol-9d54c411/results.json`); 12-stage real guided wires captured (`wire-examples.json`); read-only prior synthetic run v3/v3_no_trace checks pass and old v2 rejected; old prior run tree hash `bcf1024cfcfe5d1b13345e5a7e814e488e024fe9fc818ae8b62b9e2917c24c90` unchanged. Qwen-family local tokenizer asset used; Llama/Mistral local tokenizers are synthetic HF fixtures; no real weights/GPU/vLLM/grader/scoring assets were run.

## 2026-12-23 Scoring calibration config/binding/recovery contracts

- Formal config block `scoring_calibration` schema `framework-scoring-calibration-config-v1`: boolean `enabled` (default absent/disabled), mode `unattended|manual`, `protocol`, `version`, positive `records`, integer `seed`, positive `epochs`, exact `cost_policy`.
- Resolved bundle binding schema `framework-scoring-adam-calibration-plan-binding-v1`: `config_path/config_sha256`, `pool/pool_sha256`, `lengths/lengths_identity`, `benchmark_ids/benchmark_excluded_ids_sha256/benchmark_excluded_count`, `preview/preview_sha256/dev_identity`, `tokenizer/tokenizer_files/tokenizer_identity/template_hash`, `plan_identity`, `selected_ids_sha256`, `selection_config`, `quota_identity`, `cost_policy`, `calibration_schedule_default`. Validation rechecks live files/hashes and recomputes plan selection; bundle without resolved binding fails preflight.
- Runtime pre-round artifact `scoring-assets/supply-precheck.json` schema `framework-scoring-asset-supply-precheck-v1` reports mode/calibration_enabled/future asset policy/last-round skip/runner kind and binding identities; unattended requires a managed site runner, manual reports `manual_import_only`.
- Manual breakpoint `scoring-assets/breakpoint-<model_hash>.json` schema `framework-scoring-asset-manual-breakpoint-v1` records round/model/adapter, expected-ref path, adapter path, publication root, supply mode, exact `import_command`, `resume_command`, `profile_launcher_resume` and gate details.
- Managed calibration child reuses `framework_scoring_adam.worker_main` inside `Lab24StageManager.run_scoring_calibration` / `Dual4090StageManager.run_scoring_calibration`; request schema `framework-scoring-adam-calibration-run-request-v1`, worker evidence `framework-scoring-adam-calibration-worker-result-v1` with gateway/expected+authorized+actual single UUID/PID/environment keys/cleanup/stage receipt/log. Restricted child env excludes credential/proxy/shared-Ray variables.
- Per-model calibration directory journal (`attempt.json` attempt schema, statuses started/cost_recorded/published/failed_unknown_cost), cost receipt (`cost.json` cost schema, statuses recorded/incurred_unknown with `monetary_cost=None` + `monetary_cost_status=unknown`, explicit zero-cost receipt required), plan/result/asset/state/data/worker evidence. Fault hooks: `SELF_CURATE_FAULT_SCORING_CALIBRATION_AFTER_RESULT`, `..._AFTER_COST`, `..._AFTER_ENTRY`, `SELF_CURATE_FAULT_SCORING_ASSET_AFTER_POINTER`; fresh-process recovery records/repairs exactly once and rejects tampered/partial states. Tests/evidence in `runs/tgfinal2/p0-calibration-results.json`.

## Guided inner-revision scope binding (2026-12-23)

- Production server V3 passes `scope_run=str(output)` to `LoptEvidenceRunner`, so inner-revision work scope `run` matches the attempt toolbox `stage_data.scope.run`; this is required for tool results carrying `scope` (e.g. `operator_catalog` supplement) to pass `guided_steps._validate_result_scope`. Standalone `LoptEvidenceRunner` callers that omit `scope_run` keep the historical flow-header `run_id` default.


## 2026-12-24 Prompt/runtime review fixes (guided forms + Lexec/Leval projection)

- Guided-form resource contract bumped to `guided-prompt-contract-v2` (`template_version=prompt-templates-v2`, `projection_version=form-projection-v2`, `alias_contract=short-alias-table-v1`, `tool_contract=guided-tool-contract-v2`), file sha256 `c60b396aa0f4b8543d916bbc82364ba65e52c454f229dae0e2a69bfca585ad03`. `KnowledgeFormSteps._prompt_contract_fields` and `form_schema_hash` bind these hashes plus tool descriptions; `_restore` refuses old prompt/projection/alias/template/tool-contract checkpoints and states old results remain historical-readable. `render_prompt` rejects missing template values pre-dispatch.
- Wire layout (`guided_forms._ordered_payload`): `current_step`, role/decision, domain/skill, `verified_facts`, `guidance_and_limits`, `allowed_choices`, `answer_shape`, bookkeeping, then `tool_call` last; protocol identity/host paths removed from model-visible payload and preserved in events/guided-wire. Single alias table drives facts/choices/schema/example/compile. READ renders `Read {resource_label}...`; DECIDE renders mutually exclusive fixed/lookup paragraphs; lookup contract and tool list sync; no conflicting `required_tool`. Examples are validated against form schema, actual `final_answer` tool schema and compiler; no `<JSON object...>` / `<one fact...>` placeholders.
- Branch/revision/allocation: field-choice tables replace fixed NLL ascending default examples; allocation shares use readable two-decimal illustrative values with unchanged [0.01,0.99] and 1e-9 sum checks; revision selects minimal sufficient refs per target skill and labels R1 previous-attempt comparison vs R2 historical best; `round_best` passed from `v3_production` into Lopt work. Leval stages use F1.. aliases in schema/example/compile; per-skill deterministic cards and program/model source labels; representative samples validated per skill/sample against low cutoff, scope and selected route; missing paths explicit.
- `skill_distribution_summary` adds `n_fresh`/`freshness` (`fresh|mixed|historical_only|missing`) while keeping `availability` independent: stale values are visible historical values, not missing and not fresh; wrong current model/round sources rejected. Round policy card includes eligible pool, dev counts, previous accepted change (or explicit unavailable/round 1), exposure, overlap risk, refresh time, and separately marked rejected reports.
- Lexec summaries expose explicit preview projection metadata for outputs/exclusions and a structural-overlap note; no_trace emits aggregate reason counts only. Correction payload uses `Repair {field_path}...` template with type-only sensitive actuals; existing bounded correction/recovery budgets unchanged.
- Local acceptance root `runs/prompt-review-1224-final/`: `mapping.json` (147 old requests mapped: 76 real/reconstructed, 71 simulated supplement; 0 old P0 wire flags), `differential_results.json`, `offline_results.json`, `loopback_results.json`, `KEY_WIRES.md`, `REPORT_ZH.md`. Old root untouched; real model/GPU/server preflight not claimed.


### 2026-12-24 Guided acceptance

A stop response with native calls requires a forced named tool, parallel_tool_calls=false, one call, no extra prose and a registered parameter schema. Existing ID, name, arguments, usage and evidence checks still apply. Preserve stop in receipts. Reference diagnostics avoid duplicate _ref suffixes.


### 2026-12-24 Guided tool arguments

For a single declared native function with parallel calls disabled, no prose and stop/tool_calls, accept one extra JSON string layer only if it decodes to a finite, unique-key object passing the declared schema. Preserve the wire hash and unwrap only the execution copy.


### 2026-12-24 GPU0 guided acceptance

Read current_step and legacy guided_step consistently. Show the final_answer wrapper. Leval acceptance uses coordinator READs and final-only decisions. Only the GPU0 smoke explicitly enables GUIDED_ACCEPT_LEGACY_INITIAL_DESIGN=1 for incompatible legacy branch layouts. This requires a validated live policy and tests initial design, leaving inner revision unverified. Frozen NICE remains read-only. Local scripted CPU loopback passed. Server rerun pending.


GPU0 3s2bShHy follow-up (2026-12-24). Mandatory form READ pins the coordinator request string. A wrapped single forced READ missing request can use the existing correction budget. Compact intermediate Leval acceptance reports omit skill, cap observations and defer recommendations. Final evidence and truncation checks remain mandatory. Form tool identity changed, use a fresh smoke directory. CPU fixtures only.

GPU0 8T8nsvd7 follow-up. Guided forms mandatory READ uses coordinator-bound-empty-v1. Only a validated single named empty call is adapted on a private SDK copy to the bound request. Supplement and decision arguments remain explicit. Keep raw receipts, normalize verified wrapped arguments for diagnostics and count continuation pages separately. Use fresh form state.


### 2026-12-24 Guided strategy evidence

Round policy, initial design and revision hide compiler examples on the wire. The new strategy projection requires fresh guided state. Policy and initial branches cite supporting aliases when available. Explicit highest/lowest pass-rate phrases are checked against eligible counts. Initial branch score choices require positive valid counts in the selected skill, metric and scope. Partial coverage requires explicit exclusion. No score data is fabricated. Local CPU scripted checks under runs/strategy-audit24 used synthetic distributions and the previous eight choices. GPU0 acceptance still lacks a real score snapshot.

GPU0 74A4jK8O follow-up. Catalog attempts now include rejected queries and block further dispatch when exhausted. Allocation keeps exact shares and exposes the numeric deficit in correction expected fields. Local CPU targeted negative checks passed. The original server catalog rejection needs its persisted tool error before another GPU run.

2026-12-24 allocation-only tool permissions. GPU0 events show all nine branch decisions committed before allocation repeatedly queried operator_catalog. Allocation now exposes final_answer only and execute independently rejects catalog access. Local nine-skill check preserved nine accepted branches across sum=0.9 rejection and sum=1 correction. Tool contract identity versioned; fresh smoke required. Server result pending.


### 2026-12-24 relative-integer-weights-v1

New guided initial allocation wire requires token_weights rows with skill and integer weight in [1,1000]. Explicit conversion share=weight/sum(weights), followed by original share bounds and packing checks. No clipping or equalization. Raw weights persist as raw_answer; normalized shares and compiled program persist separately. Legacy token_shares remain strict on direct compiler paths. Identity changed; use fresh smoke state. Local nine-skill commit and three-round scripted HTTP passed under runs/weights24. Real-model validation pending.

GPU0 new framework preparation. prepare_gpu0_framework.sh creates an independent smoke root, bindings and config with current prompt hash. Bootstrap state and asset seal follow smoke_root, preserving default paths. Explicit serial UUID must match both roles. Preparation executes bindings/bundle/plan and read-only check, with no GPU probes or training. Local path/UUID checks passed; real server preparation pending.

Serial probes: same-card own role/compute mappings allowed; foreign checks retained. Single GPU handoff verifies role-release-compute-release-role with a distinct serial schema consumed by bootstrap. Local synthetic helper checks passed; real server service switching pending. run_gpu0_framework resumes probes before check and run.

Pagination accounting correction. ProblemTracker counts validated cursor continuations under the initial logical query. Continuation requires identical role/stage/tool/base query and a successful predecessor's exact next_cursor. Cached successful pages replay before logical budget charging. Existing pagination row/hash/reference and page-count checks remain. CPU 2 prerequisite plus 8-page and altered-query/recovery checks passed. Server root cause confirmation pending updated error.


### 2026-12-24 ???????????

?????? round_policy.selection ???? skills????????????????????????????????????????? round_policy.intent????????? skill?intent?refs?reason?????????????????????????????????????????????????????????????????????? intents ?????

?? round_policy ???????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

?????? selection-then-single-intents-v1?????????????????????????????????????? dev?????????????????????????????????? 13 ?????????? 24 ??????

????? runs/policy-split24???????????????????????????????? HTTP ??????34 ???/??????????????????????????????????????????????????? HTTP?????? synthetic????????????

Guided policy/initial-program wall-time budgeting. Multi-form role calls previously shared a fixed 180s wall deadline. Allocate 60s per required serial decision/read plus existing optional catalog slots, bounded by 900s (or the explicitly larger original budget). Nine-skill policy gets 780s and initial program 780s. This does not add retries or alter model request/context/token caps. Non-guided and single revision behavior unchanged. Local arithmetic, bound and source-compile checks passed; server timing pending. Persisted accepted substeps remain resumable.

Optional catalog failures reject the result without blocking mandatory evidence or valid form submission. Failed attempts consume lookup budget; wire removes lookup when exhausted. Complete canonical definitions remain on the card. Mandatory failures remain blocking. Original tool error details retained. CPU injected stage-budget rejection and final-only continuation passed; exact server error awaits updated diagnostics.

Catalog wire contract now uses native operator_names array, matching lookup instructions. After shared response validation and raw receipt publication, SDK copy wraps only the checked catalog request for existing deterministic tool execution. Initial/revision state key versions the wire change; prior decisions remain retained, these roles may regenerate. Policy and compute caches retain their identities. CPU schema/SDK/negative checks passed; real model pending.

Schema repair coverage: single correctly named calls with additional properties, invalid enums and schema bounds can use the existing limited correction loop. They remain unaccepted and cannot be committed until valid. Wrong forced tool, multiple calls, truncation/content filter remain fatal. Catalog examples describe executable operators; guided form schema owns allowable model fields, fixed seed remains code-owned. CPU three-round HTTP run injected seed into every branch first response and passed; response classification matrix also passed. Server validation pending.

Branch contract review. Optional seed echo must exactly match frozen seed and integer type; compiler removes the validated echo from operator model parameters and retains raw model answers. Different seed remains rejected. Unknown property diagnostics now name undeclared keys before long allowed-key lists. Initial/revision wire identity versioned. Local per-operator seed matrix and three-round HTTP loopback with extra-key injection passed. Real model remains unverified.

Final guided-chain review evidence: runs/final-chain-audit24/REPORT.md and results.json. Catalog attempt persistence and per-problem exhaustion-before-cursor checks corrected. Three-round scripted HTTP, policy negative cases and nine-skill recovery checked. Launch/probe/training/NICE source review is distinguished from execution. No real GPU, training or new NICE numerical computation performed in this review.

Production role proxy account forwarding fix. _DualRoleClientProxy previously shadowed token_account/tool_budget assignments made through ReplayClient.inner, leaving the real Smol client unconfigured. Forward per-stage context/tool accounts and runtime options to underlying client. Local proxy+replay identity test and three-round HTTP loopback using real proxy nesting passed with fake service lifecycle only. No real GPU executed. Existing generated policies and compute artifacts preserved.
# 2026-12-24 Selection feasibility feedback

`ExecutionContext.length_policy` optionally declares `last_skip_if_infeasible_v1` (default `strict`, omitted from legacy serialization). It participates in context/policy identity. `final_batch.details.length_policy` records deferred length filtering and fallback. Skill-conditioned quota-token-fair contexts treat `sample_count != max_samples` as `SAMPLE_QUOTA_SHORTFALL`.

An infeasible server inner attempt may return `status=infeasible`, `best=None`, a bounded validated `next_program`, and a hash-bound `feasibility_receipt`. It consumes the existing attempt slot, without NICE/training/exposure. `selection-feasibility-feedback-v1` is deterministic diagnostic input, not an evaluated reward or Leval evidence. Persist full traces/cost separately; model feedback contains bounded counts/constraints and no data-ID lists. Completion and restoration preserve the original rejected attempt and the validated next program.

# 2026-12-24 Registered signal scopes and refresh recovery

Optional registered_signal_scopes is a system-owned array of scope/skill pairs in framework work/flow headers. Form operators require both matching current summary availability and a registered pair. Assistant requires skill=null; skill_evidence requires its exact skill. Omitted metadata preserves legacy form behavior; an explicit empty array grants no score operators. The metadata does not manufacture signal values or authorize an implicit scoring call.

Server refresh restoration discovers fixed-depth ordinary and sharded publication layouts, retains one completed publication per round/lane, verifies checksums and cross-lane execution identities, and restores records and SignalContext from the same plans. Missing bound specs remain a clear restoration error. Existing published evidence is not migrated or overwritten.

# 2026-12-24 Single-worker publication layout

Supported bounded refresh publication discovery includes refresh/model/publication relative to the server refresh root, because the real single-worker entry passes run/refresh to a factory that appends another refresh directory. New selections may reconstruct an empty SignalContext tuple only from fully bound current-model SignalRecords compatible with the frozen snapshot; multiple candidate specs per scope/skill fail closed. Never fabricate a spec from a snapshot hash, substitute a scope, perform a forward pass, or rebind a published NICE context. Validate score-operator scope registration before Lexec.

# 2026-12-25 Per-request budget owner

SmolSharedRoleClient.wire_budget_owner identifies the sender enforcing per-request TokenAccount checks. ReplayClient forwards this read-only capability; role proxies preserve it. RoleRuntime validates sender type and account limit/reserve/margin before treating guided work as a coordinator envelope rather than a single model input. Actual request messages/tools/output reserves remain bounded by the sender's account. require_guided_wire_budget provides a no-HTTP/no-model preflight used by formal production before NICE and during recovery. Other client/protocol paths retain their existing packing checks.

# 2026-12-25 role-evidence-view-v1

project_role_evidence_work returns an explicit stage-scoped model view for large finding catalogs. Preserve all authorized aggregate facts, full per-skill statistics, fixed scope and source identities. Trace-stage views select bound low examples and deterministic count representatives; distribution stages defer trace cards. Full catalogs remain with Session/Runner validators and original artifacts. evidence_projection binds source/visible hashes and counts, completeness, stage and the program selection rule. Projection cannot expand explicit visible_finding_ids; applying a mutated or wrong-stage view is rejected. Small legacy work is returned unchanged.

This is an evidence presentation contract, not a change to NICE values, denominators, accepted manifests, training order or costs. A view is not a full-catalog assertion; additional detail requires authorized bounded tools or an explicit unresolved gap. Actual per-request TokenAccount checks still reject overlong requests before HTTP. Existing NICE publication recovery remains independent of role-view construction.

# 2026-12-25 Flow root ordering and recovery validation

The root pool consumed by eligible_pool/QualityGate is canonically sorted by data ID, matching operator execution. Restoring an equivalent view in a different storage order must not invalidate that root trace. All downstream input order and parent concatenation remain exact, including MixAllocate overlap semantics and final training order. Only the entry QualityGate may reference pool. New production flows are verified before NICE; recovered published flows are verified before post-NICE diagnostics. This does not authorize changing saved artifacts, batch identity, metric proofs or selection order.
# 2026-12-25 aggregate-revision-memory-v1

LoptEvidenceRunner accepts system-owned revision_history. Production builds it from committed same-round attempt links and their checked measurements, never by model-written history or another round's scores. Each entry separates the proposed change/prediction from subsequent measured macro/per-skill differences and denominator counts. Missing successors remain explicitly unmeasured. Full history and all exact manifests remain outside the role card.

The inner_revision card uses R1 for the latest previous-attempt comparison, H1 for earlier chronological summaries and R2 for aggregate retained-best context. These are non-citable context; changes still require authorized current F aliases and existing program/donor/skill/seed/budget checks. Summary text is bounded and shortened fields are declared. No-trace removes trace paths and trace-dependent predictions. Numeric distribution rows have explicit coverage_columns/quantile_columns; null is unavailable, not zero.

aggregate-best-v1 is shared by the R2 card and round_best tool output. It excludes training_order, per-sample rows, raw task score arrays and host references; complete values remain in coordinator/internal audit storage. Form identity binds actual revision facts and teacher guidance, independently of the unchanged bundled resource hash. A ContextBudgetExceeded is an engineering refusal and does not consume another identical outer Lopt retry. No acceptance, NICE objective, scoring, cache or historical training-order semantics change.
# 2026-12-25 evict_oldest_optional_history_v1

fit_messages may remove only oldest optional same_round_revision_history entries on an inner_revision DECIDE card, one per actual-wire recount. Latest R1 and all current finding/citation/schema/choice facts remain mandatory. Without an R1 attempt anchor, the newest available history summary is retained. history_retention declares omissions; context receipts bind each removed summary hash and original/final token counts. An absent optional history row is never interpreted as zero or failure.

The optional fitted_payload_out result returns the effective visible payload alongside the existing messages return value. Smol uses it to audit the actual card_hash, messages, card and history_retention sent to the model. The coordinator's original work and complete form/source identity remain unchanged. Mandatory overflow after exhausting optional history still blocks before HTTP. Fitting/recounting creates no extra model dispatch or billable retry.
# 2026-12-25 action-choice-then-bound-parameters-v1

Parent task/stage remains inner_revision. New form IDs are inner_revision.choice and inner_revision.parameters, with fixed substep IDs revision_choice and revision_parameters. The first response is exactly {choice: current_action_id}; it binds a target and has no executable program effect. The second response contains only its action-specific fields. Code inserts the immutable edit/skill/node and delegates to the existing complete inner-revision compiler/validator. Only the final substep can commit a parent decision. Partial and completed states replay both independent acceptance events; finalization recompiles the last substep with the saved choice. Old one-step form checkpoints are not relabeled or migrated; new production work includes an explicit revision_form_protocol identity.

Allocation parameters use transfers=[{donor,recipient,amount}], current F refs, basis, boolean unverified and an expected_effect of at most 240 characters. A transfer amount is a positive token-share fraction, not a final share or row quota. Code enforces an acyclic net plan of at most skill_count-1 transfers, no repeated/same-skill pair, conservation, fixed share bounds and all donor/recipient evidence. KEEP requires only a short reason, at most 240 characters; it cannot be synthesized on validation failure. Node parameters cannot redirect the confirmed target. Optional operator_catalog is available only during choice, never parameter filling.

Historical cards are exactly previous_attempt + phenomenon + revision. Preserve numeric observations and actual before/after parameter changes; missing measurement/detail remains unavailable. Free model narratives stay in the original audit. Oldest optional history eviction does not remove the latest comparison/current evidence or mutate full history.

revision_evidence_index is the common source of citation supports. Findings are authoritative when present; observations is an optional consistent mirror. Contradictory mirrors are engineering input errors before HTTP, not model repair tasks. A correction overlay or budget retention change recomputes the effective card hash, which is recorded with actual sent messages. Current form schema and field guide stay synchronized. Exhausted per-substep correction cannot be reset by outer Lopt retries; global request/time bounds remain in force.
Revision presentation contract revision-action-then-fields-v2-nonnoop reports unchanged edits at their controlled answer field, including the old value in the repair expectation. It does not accept explanation-only changes, invent different parameter values, increase retries or default to KEEP. The updated form identity separates older exhausted correction states while leaving experiment publications unchanged.

Leval explicit-required-arrays-v2 keeps the existing five required report fields. Empty lists must be sent as JSON arrays rather than omitted/null/string values. Full corrected answers remain schema-validated before execution/commit; the coordinator does not fill missing model statements or infer insufficient_evidence. No retry budget change or automatic KEEP is introduced.

framework-training-authorization-v1 is an explicit operator sidecar at the run root. It binds the absolute run and persisted effective config hash and authorizes only frozen outer training. It changes neither V3 state nor config hash. A not_started backend recovery is legal only for the dual4090 profile with that receipt, matching v1-training-request, no native job marker, and no nonempty native training directory. All launched/partial/completed native work retains checkpoint identity validation.

Later-round focus: for multi-skill catalogs, R2/R3 main_skills must be a nonempty proper subset of the catalog. This is enforced by the guided selection schema/compiler and server policy validator including saved policies; incompatible old later-round full-coverage decisions are refused without rewriting. Native row multilabels are not stripped and fixed quota/overlap feasibility still applies.

Native training argument projection is separate from immutable training_config/job identity. Missing logging_steps in existing framework jobs resolves to1 at the Trainer invocation only; new bundles declare it explicitly. Required argument/geometry failures are rejected before model work. LoRA sampler contract lora-manifest-sampler-v1 binds sequential positions to the ordered manifest hash and count; an old trained checkpoint without this proof cannot be silently resumed under new ordering semantics.

framework-pretrainer-retry-v1 authorizes one fresh initialization only for a verified logging_steps exception before Trainer construction. It binds failure log/attempt, native job and exact selected data, checks process exit and absence of any training/consumption/checkpoint evidence. Backend validates and consumes it before Popen; consumed proofs do not bypass checkpoint recovery. All failed logs, cost evidence and tokenization caches remain in place; frozen selection and publication contracts are unchanged.

Trained ModelRef receipts use canonical ModelRef.model_hash for model_hash and flattened identity/model_hash. checkpoint_identity is separate legacy/native provenance and cannot substitute for the ModelRef hash. Child refs inherit parent model/revision/tokenizer/parameterization and update only the actual trained adapter or full-checkpoint fingerprint. Typed parents are checked before launch; completed native receipts are consumed rather than retrained after a later handoff failure. Legacy untyped checkpoint identity formats remain unchanged.

Native registered LoRA artifacts without self-curate-lora.json require frozen approved native job plus complete checkpoint publication, matching parent reference/data/checkpoint cost/consumption and exact PEFT adapter settings. Consumers must not write metadata into already-published checkpoint trees to make them acceptable. Base/adapter fingerprints, wrapper consistency and canonical/artifact-key path registration remain enforced.


2026-12-26 Dual4090 refresh recovery. Worker refresh may reuse a completed matching publication across rounds after plan, model, history, computation and artifact validation. Explicit first-round reuse remains mandatory when requested. Idle service cleanup skips redundant after-stage/close waits. Stage release still requires free GPU and memory, records blocked PID/free memory in failure evidence and preserves the primary exception. Local runs/release26/check.py uses simulated NVML and a stub publication loader. Server GPU and cache bytes unverified.

2026-12-26 GPU0 existing-state launcher defaults DUAL4090_AUTO_MEMORY=1 only for serial resume after bootstrap. Set 0 for exclusive mode. Only identifiable other-UID compute PIDs may coexist. Minimum 13 GiB free at admission, vLLM fraction capped by free minus 1.5 GiB over total, prefill capped at 512/1024 below 16/20 GiB. CUDA child allocator reserves 1 GiB margin from available VRAM. No guarantee of peak fit or live resizing. Context, training geometry and experiment identities unchanged. runs/adaptive26/check.py and runs/release26/check.py use synthetic CPU mocks only.
2026-12-26 GPU0 serial adaptive resume defers initial adapter preload. Runtime context now capped below frozen 32768 using observed Qwen3-4B KV cost 4.5 GiB per 32K and 8.9 GiB estimated non-KV budget. Service validation and role token accounting use the effective ceiling. No mandatory request truncation. Local mocked runs/startup26/kv.py and check.py passed, real vLLM fit pending.
2026-12-26 ServerPolicy reopens only cited policy inputs from the production artifact registry before saved decision validation. Check run/round/model/stage/kind/role/path/content and derived artifact ID. No model dispatch for completed policy+program. Synthetic CPU runs/policy26/check.py reproduced the old failure and passed three rounds plus 24 rejection cases. Server artifacts not accessed.
2026-12-26 Existing dual4090 NICE runs may explicitly opt in via DUAL4090_CALIBRATE_RUN equal to the absolute BUNDLE_DIR/run for this invocation. No change to frozen bundle or initial supply precheck. Check accepted scoring asset before later skill policies and again at NICE. Existing verified assets/imports first. Missing assets require exact M0 calibration data and configuration hashes, 600 rows x 4 epochs, original exclusions and schedule, explicit per-model opt-in record, managed worker and existing cost journal. Use original adapter for PEFT bootstrap and register the accepted native reference for frozen scoring. See runs/scoring26/REPORT.md for CPU-only evidence.


### 2026-12-26 NICE 评分前恢复与后续轮方针

旧 LoRA NICE 操作恢复要求同运行目录下更晚的同轮同模型与适配器缺资产断点、原操作摘要与 flow 文件一致、无后续 NICE worker 或评分产物。重建操作须完整相等，归档至 scoring-assets/preflight-<operation_hash>.json，新操作绑定 preflight_recovery。新方针 previous_development_result 仅传可比父模型的逐技能汇总，previous_accepted_change 为当前通过率减父模型通过率。缺证据保留 unavailable。


### 2026-12-26 单卡断点换卡

用 bash scripts/ordinary/resume_gpu.sh 卡号或完整UUID 原运行根目录 续跑已准备的单卡任务。保留冻结配置，DUAL4090_DEVICE_RUN 将 DUAL4090_RESUME_UUID 限定到已有 v3-state.json 的运行目录。入口仅续跑，启用自适应显存与本次运行的评分资产校准，启动回执记录原卡和运行卡。本地模拟与 Bash 语法检查通过，未在服务器执行。


### 2026-12-27 评分前旧断点与轨迹恢复

缺 Adam 的已核实旧断点直接加载原 flow，逐项校验上下文、程序、批次、节点输出和训练顺序，不再重复发布。跨轮已排除记录仅从初始池及已校验的旧刷新分片匹配原始记录哈希。身份不符拒绝评分。本地 CPU 模拟第二、三轮以及轨迹篡改拒绝通过，服务器现场未复跑。


### 2026-12-27 Leval 证据范围

leval-finding-bound-v2 由程序按 evidence_alias 解析 finding 和适用技能。启用 finding_catalog_required 的 observation 仅含 evidence_alias 和 conclusion，缺证据时 observations 为空并写明 unresolved。Leval 新表单独立绑定状态，旧失败记录保留，NICE 发布和模型缓存身份不变。CPU 脚本化回环四阶段 F1 误填纠错及恢复通过，未运行服务器。


### 2026-12-27 证据请求预算

Leval 与 inner_revision 的 DECIDE 超限时先移除最早可选历史，再合并重复定义和共同字段，必要时同构行改用列名和数组。保留证据别名、数值、工具结果和原生 schema，重算实际卡片哈希和请求预算，超限仍阻断。CPU 回环 12288 估算预算通过，未验证服务器实际 tokenizer。

### 2026-12-27 Dual4090 角色时限
回放未命中后，代理将 30 秒的 Leval 调用调整为 180 秒，leval_trace 与 Lopt inner_revision 调整为 300 秒。其他时限保持原值。保留回放键与派发上限。CPU 回环及超时后上下文上限恢复检查通过，未验证服务器延迟。

### 2026-12-27 修订卡片超限处理
inner_revision 在列压缩后仍超限时，按节点复用重复参数，去除不可引用的比较样例及路径，进一步表格化技能和动作，最后可移除不可引用的技能比较明细。保留可引用事实、修订对比、原生工具模式和输出预算。每次重新计数，仍超限就阻断。

修订卡无 finding 时仍可压缩。相同节点存在冲突参数时保留各项原值。极限压力下可移除非节点参数表单中的 D_SUMMARY 分位明细并保留覆盖率，节点编辑参数始终保留对应分位。Qwen 本地模板回环 10 项通过，18432 上限下通过请求最大 17597，服务器模板等价性未验。

### 2026-12-27 LengthSelect 修订纠错
含 LengthSelect 的 inner_revision 使用 changed-bound-v1 提示与表单状态键。未提交的旧表单留存，重新选择动作并填写参数。长度区间示例按当前生效字段生成，重复旧值定位至 answer.interval，保留原纠错上限。CPU 脚本回环验证 [7,12] 拒绝、[7,13] 提交及完成态零 HTTP，未验证真实模型。

### Leval 截断恢复
仅 guided forms Leval 在 finish_reason=length 且用量有效、尚有派发和纠错额度时丢弃输出并以短提示重新生成一次，复用已有 READ。保留截断费用与拒绝事件。连续截断停止。CPU 脚本 HTTP 回环覆盖 4 个 DECIDE、3 个 READ 和连续截断，真实模型待验。

### 第三轮 NICE 审查与共享显存
需 finding 目录的 NICE Leval 在精确回放未命中后采用 bounded_leval_report v1。中间审查仅允许程序安排的读取和至多一条观察，末步最多三条观察、一条假设、一条建议及两个缺口。完整证据由程序保留。单卡自适应启动与本地阶段每五秒复查不足的显存，DUAL4090_MEMORY_WAIT_SECONDS 默认 1800 秒，释放检查与下阶段容量分离。运行中仅监测，重新启动服务时调整容量。已用 CPU HTTP 和模拟 NVML 验证，未在服务器执行。


## 2026-12-28 Focus28

guided forms ? remaining_skill_histogram ???????????????????????node_effects ? trace ??????????????DUPLICATE_TRAINING_ORDER ??????????????????? NICE ???benchmark --stage final --round-index 1/2/3 ????? committed ???????????????? benchmarks/Mi?

C1 ??????route_id ?????? evidence_id ?????????????Leval ??????? O1?Lopt ?????????????????????????? trace ??? C1?

Leval H1 ??????previous_attempt ???????phenomenon ??????revision ????????????????????????????????no_trace ?????????????


Focus28 turnover gate compares unique batch members against earlier complete selections within the frozen round. Below 10 percent new members is rejected before NICE and returned through bounded Lexec-to-Lopt feasibility repair. Order-only changes count as zero. Node differences are evidence of output effects, with causal limitations when inputs change or length filtering is deferred. Historical diagnostics and failed executions use scoped receipts and bounded role summaries. Local CPU verification only.


2026-12-28 EXP002 site handoff and bound CPU/API labeling entry added. Three models, LR5e-6; Coding/IF10% one epoch; old Numina10% two epochs. Completed Random/Full reused, Claude deferred, ablation/dynamic scope pending. See HANDOFF_EXP002_20261228_ZH.md and EXP002_LABELING_LAB_ZH.md. No remote/API/GPU execution performed.

2026-12-28 Optional LengthSelect ranges accept null and normalize [null,null] to inactive. All-inactive operator, reversed, boolean and negative bounds remain rejected. CPU targeted checks passed. No server execution.

2026-12-29 Shared repair-facts-v1 added for schema and form-semantic correction. See CORRECTION_GUIDANCE_ZH.md. CPU checks only; automatic replanning state transition remains pending.


2026-12-29 EXP002 model adaptation follow-up: Length uses each target model native tokenizer, with independent per-model selection keys (no cross-model subset reuse). Agent bundle materialization rejects missing guided profiles and mismatched hf/revision/family; non-guided non-Qwen requires explicit config. Existing Qwen-only Dual4090 guard is retained. Public SAE trees/configs inspected; Goodfire config.yaml is metadata rather than architecture, Mistral normalization/hook and Qwen single-layer file paths documented. See EXP002_MODEL_ADAPTATION_20261229_ZH.md. CPU config/static checks in runs/model-adaptation29/checks.json only; no real tokenizer/model/GPU/SAE execution. Previous delivery manifests do not cover these updates.


2026-12-30 User requested immediate reuse of completed results after device-switch authorization failure. See LORA_DEVICE_RESUME_FIX_20261230_ZH.md: scoped serial-training device bindings retain original authorization and per-round request hashes, route physical execution separately, and preflight verifies all other config fields unchanged. resume_gpu defaults to consumed refresh audit (plan/result/records checksums); unused per-sample scoring archive audit is explicitly deferred, full remains opt-in. CPU synthetic CLI/proxy/backend and negative checks passed in runs/training-device-fix30/. No real GPU/server execution. Earlier instruction to defer unrelated performance work remains in force; GPU lease front-loading is not implemented by this patch.


2026-12-30 User confirmed formal ablation/full framework training follows domain epochs (Coding/IF1, Math2); lab LoRA frozen recipe stays unchanged. Ablation scope Qwen3-4B + Coding. Dynamic value design explicitly confirmed Qwen/Coding, delta NLL M3-M2, four fixed groups each5%, same subsets trained independently from M2 and M3 (8 branches). New opt-in protocol configs and _framework_epochs dataset policy added; CPU resolver/scope checks only in runs/exp002-protocol-update30/config_checks.json. UDS online k/candidate ratio is configurable; requested10% global/tail/restore budget assigned to DS, not yet implemented. Returned runtime5 ordinary package audit found0 NICE rows among435 metrics and0 NICE receipts among85 completed trainings; this is not proof NICE never ran elsewhere. Detailed implementation/verification work order HANDOFF_DS_EXP002_ABLATION_UDS_DYNAMIC_20261230_ZH.md. Old reported manifests do not cover current exp002_formal.py change; do not hot-upload to active LoRA.


2026-12-30 EXP002 final delivery v3: user requested no new Initial/Random/Full execution and final-M3-only benchmark evaluation for ablation/full framework. Added opt-in exp002_release_{baseline,framework,ablation}_20261230_v3 configs; reuse_only Initial refuses missing receipts before backend startup, ablation benchmark_policy propagates into generated plan and final-only summary; legacy defaults unchanged. Formal _execute_ablation_job already evaluates verified final model after V3 completion. Math native-map-v1 compact source-bound mapping recovered from returned final-data:43125 IDs/6 observed skills/3782442 bytes; old model-specific lengths removed, explicit apply script validates ID/content/source, no raw conversations included. Authoritative server handoff HANDOFF_EXP002_H200_SERVER_ZH.md includes assets reuse/new labels/SAE/probe-resume/full-SFT/dynamic protocol. OpenCode paid Models catalog200 but one minimal inference402; no inference success or AutoSelection ready claim. Secret in ignored configs/local only, excluded from code/label packages; no GPU/formal training executed. Release evidence/manifests under runs/exp002-final-delivery30.


2026-12-30 user final scope correction: public GitHub repository acknowledged (plaintext credential exposure explicitly documented). Baseline/full-framework reproduction may inspect locked upstream source and fix implementation bugs; unresolved bugs or design incompatibility may be skipped per job with preserved evidence/costs, never redesign a method or block independent jobs. Coding and IF exclude unrelated/failed/missing/task-only labels, but 10% quota is anchored to original frozen100k:K10000, rounds3333/3333/3334, not 10% of remaining eligible rows. Added opt-in selection_reference_count with separate reference_N/eligible_N and shortage refusal; UDS receives explicit K when original-pool quota applies. Math and legacy configs retain meanings.
