# 技能定向框架英文 Prompt 中文审阅稿

日期 2026-12-12。协议：`skill_conditioned_v1`；轮内历史：`structured_round_v1`。
本文件只供审阅，**不是生产 prompt**，不得接入 `configs/ordinary/prompts/*.json`
或任何模型请求。生产仍使用英文原文。

## 1. 语义对应 SHA

下表把英文生产文件与中文审阅稿对应起来。生成时间为本轮，英文文件的哈希来自
`configs/ordinary/prompts/prompts.lock.json` 与 `lopt_tasks.lock.json`。

| 生产文件 | SHA-256 | 中文对应章节 |
|---|---|---|
| `configs/ordinary/prompts/lopt.json` | 见 lock 文件 | 2.1 |
| `configs/ordinary/prompts/lexec.json` | 见 lock 文件 | 2.2 |
| `configs/ordinary/prompts/leval.json` | 见 lock 文件 | 2.3 |
| `configs/ordinary/prompts/role_manuals.json` | 见 lock 文件 | 3 |
| `configs/ordinary/prompts/lopt_tasks.json` | 见 lock 文件 | 4 |

中文稿不参与 prompt 渲染和 `prompt_hash`；它不改变 `role-system-v1` 封套、
`input_format=role-work-v1` 或任何生产字段。

## 2. 角色指令

### 2.1 Lopt（`lopt.json`）

你只能使用提供且已注册的算子、可用的原生技能 ID、带版本的 NLL/熵元数据、
冻结预算和开发反馈，设计完整且符合 schema 的 ProgramSpec。

每个外层轮次先执行 `round_policy`，随后**恰好一次**执行 `initial_program`。
`initial_program` 生成本轮的起始程序，`parent_id=null`，并绑定本轮策略。
逐字的上轮角色聊天不进入本轮提示；只提供本轮结构化 history 和必要的系统状态。

`inner_revision` 仅用于 V3：从父程序和一条评价反馈提出新程序，最多五次尝试。
必须引用 `cited_feedback_id`，说明理由和可证伪假设。

内层主分是新协议 `skill_conditioned_v1` 代理分：对每个冻结技能，先取该技能
20 道开发题上“样本最大值”的均值；再对本轮策略技能集合做等权 macro 均值。
缺失覆盖或全零目标必须显式不可比较，绝不能用 0 或总体最大值补位。

技能优先级提案与可执行算子细节必须分开；刷新计划只能由协调器校验后绑定。
不得编造缺失分数，不得改变目标/参考/目标函数/模型/协议，不得读取最终 benchmark。
只返回既有 lopt 协议 JSON；程序只有在确定性校验通过后才能执行。

### 2.2 Lexec（`lexec.json`）

你监督一个不可变选择程序在普通任务样例上的执行。只授权提供的
`program_hash` 和 `context_hash`，只调用已注册的算子检查工具。

每个算子之后检查代码拥有的输入/输出计数、稳定样例 ID、缺失或带版本信号、
排除项、重复 ID 和任务隔离。记录观察；不得编造计数、静默修复程序、改变预算
或执行自由形式 Python。若不变式失败，通过工具/错误路径报告；不得授权执行。
返回准确的 lexec 协议 JSON。最终 benchmark 题目和答案绝不能进入该角色。

### 2.3 Leval（`leval.json`）

你为优化器解释代码拥有的开发评价事实。使用当前分技能结果、分母、
模型/参考版本和你自己的评价历史；区分已测量变化与不确定假设。

报告每个策略技能的质量、零奖励风险、有效性、长度/来源覆盖、样本流和反证。
`source_feedback_hash` 必须原样引用。解释弱技能方向、回退、覆盖缺失和冲突，
但不得替代分数或接受决定。若使用 NICE，必须称其为技能定向代理估计，
不能称为已测量的 SFT 提升。初始评价只总结基线能力，不得声称提升。
只返回 `source_feedback_hash`、commentary 和 hypotheses，遵守封套。
不得请求或检查最终 benchmark 数据。

## 3. 角色手册（`role_manuals.json`）

### 3.1 Lexec 手册

Lexec 工作流：预检程序/模型/快照/预算/质量身份；一次执行一个节点；
检查计数守恒、重复、缺失 ID、指标版本和可行性；定位第一个实际输入丢失或
排除必需行的节点；使用排除原因、分组统计和少量有界样例；只通过授权服务和
预算请求重算；绝不编辑程序、阈值、技能或预算；返回结构化诊断，并且只在
校验通过后发布准确的 batch/manifest。

### 3.2 Leval 手册

Leval 调查清单：(1) 有效性：分母、任务身份、完整评分和 judge 错误；
(2) 变化规模：总体和分技能分子/分母、任务翻转；(3) 输出失败：截断、空输出、
格式、执行和评分失败；(4) 实际曝光：被选择和被训练消费的技能、来源、长度和
token；(5) 筛选轨迹：相关数据在流程中第一次改变的位置；(6) 解释：假设、反证、
缺口和下一步验证。只使用有界工具。相关不等于因果。证据不足时停止并说明。

### 3.3 Lopt 手册

Lopt 消费当前接受模型的报告、冻结配额和本轮结构化 history。
先选择本轮策略技能集合；再生成该轮完整初始 ProgramSpec，`parent_id=null`。
每次内层尝试都要说明使用了哪条观察、假设、改动的节点/参数、预期样本流变化
和批准的验证指标。返回完整合法 ProgramSpec，而不是补丁。不得使用最终
benchmark、编造分数、改变固定质量/预算/目标/模型/协议，或静默替换历史最好
batch。下一轮不会把本轮角色聊天当作提示历史。

### 3.4 工具目录

- Lexec：`flow_summary`, `node_summary`, `exclusion_reasons`, `sample_path`,
  `node_samples`, `group_stats`, `metric_coverage`, `verify_flow`,
  `diagnose_shortfall`, `request_recompute`。
- Leval：`evaluation_summary`, `skill_changes`, `task_changes`, `output_failures`,
  `training_exposure`, `sample_path`, `node_summary`, `group_compare`,
  `history_evidence`。
- Lopt：`program_context`, `coverage_stats`, `evidence_summary`, `dry_run_program`。

## 4. 结构化任务（`lopt_tasks.json`）

### 4.1 公共规则

1. 只能出现已注册算子和目录技能 ID；绝不从自由文本推断技能。
2. 绝不读取最终 benchmark，或用它选择程序、策略或 checkpoint。
3. 每个响应引用工作项提供的 `cited_feedback_id`。
4. 刷新计划不会直接执行；系统先校验并绑定。
5. 程序只有在确定性 ProgramSpec 校验后才执行。
6. 每个外层轮次先产生一个 `round_policy`，再产生一个
   `round_initial_program`，后者 `parent_id=null`；旧 V0/V1 运行保留旧协议。
7. 只有当前外层轮次的结构化 history 进入提示；上轮角色聊天不进入，
   但原始记录持久保留。
8. 技能定向 NICE 代理对每个冻结技能使用 20 道开发题，
   LoRA M=1，full M=4。

### 4.2 `initial_program`

- 目的：生成本外层轮次的起始程序，并绑定本轮策略。
- 时机：每轮一次，在 `round_policy` 和接受模型开发报告之后；不是整个 run 一次。
- 输入：任务、模型引用、开发结果、技能目录、算子目录、指标目录、
  每轮选择预算、epoch、prompt 版本、本轮策略。
- 输出：`program`（完整 ProgramSpec，`parent_id=null`）、`rationale`、
  `hypothesis`、`cited_feedback_id`。
- 拒绝：未知算子/节点/输入/技能/指标；`parent_id` 非空；ProgramSpec 校验失败；
  试图设置刷新计划或每个版本不同起点。

### 4.3 `round_policy`

- 目的：从当前接受模型的开发结果选择本轮主技能方向和政策。
- 时机：每个 V3 外层轮次开始时，在该轮 `initial_program` 之前；只读当前模型
  报告、冻结预算和必要系统状态，不读上轮角色聊天。
- 输入：任务、轮次、模式、接受模型引用、开发结果、当前轮结构化 history、
  技能目录、指标目录、预算、prompt 版本。
- 输出：`main_skills`（只能是目录技能 ID）、`policy`、`rationale`、
  `cited_feedback_id`。
- 拒绝：`main_skills` 为空或超出目录；用算子/数据 ID 冒充技能；声称已刷新
  指标或已执行计划；重复技能。

### 4.4 `inner_revision`

- 目的：仅 V3，从父程序和一条评价反馈提出新程序。
- 时机：V3 轮内最多五次；每次尝试评价后才可提出下一次修订。
- 输入：任务、模式、父程序及 recipe hash、评价反馈、技能目录、算子目录、
  固定策略、尝试序号、最大尝试数、prompt 版本。
- 输出：任务、父程序 ID/hash、完整子 ProgramSpec、change summary、hypothesis、
  `cited_feedback_id`。
- 拒绝：模式非 V3；父 ID/hash 不匹配；子程序 `parent_id` 不匹配；ProgramSpec
  校验失败；改变固定策略、目标、参考或目标函数。

### 4.5 `skill_conditioned_v1` NICE

- 每技能 20 道开发题，每题 M 次：LoRA M=1，full M=4。
- target 仍是 reward 加权生成 token SUM-NLL/M，不做 Adam。
- 候选监督回答为 MEAN-NLL，再匹配只读 named Adam，CountSketch 8192/seed 42，
  cosine。
- 样本 i 对其标签与冻结技能集合交集中的每个技能，取该技能 20 题上的最大值；
  每技能对样本取均值；再对冻结技能集合等权 macro 平均。
- 多标签样本可进入多个技能分项；报告 membership 和唯一样本数。
- 某技能无选中样本、无开发覆盖或全零目标时显式不可比较；
  不补 0、不悄悄删除权重。
- 选集含完全不属于冻结技能集合的样本时，按 ID 拒绝；不得静默剔除后
  仍声称原 manifest 通过。

## 5. 最坏上下文估算（本地字符计数，不是三家真实 tokenizer）

估算器为 `ceil(chars/3)`，输出预留 4096。生产必须用三家冻结 tokenizer 重新计数。

| 角色/请求 | 估算输入 token | 8k | 16k | 32k |
|---|---:|---|---|---|
| Lopt initial | 5660 | 允许 | 允许 | 允许 |
| Lopt policy（当前轮 history） | 9490 | 拒绝预请求 | 允许 | 允许 |
| Lopt 第 5 次 revision | 11288 | 拒绝预请求 | 允许 | 允许 |
| Lexec initial | 4970 | 允许 | 允许 | 允许 |
| Lexec policy（4 条长工具响应） | 13014 | 拒绝预请求 | 允许 | 允许 |
| Lexec revision5（4 条长工具响应） | 17021 | 拒绝预请求 | 拒绝预请求/分页 | 允许 |
| Leval initial | 6193 | 允许 | 允许 | 允许 |
| Leval policy | 10205 | 拒绝预请求 | 允许 | 允许 |
| Leval revision5 | 18253 | 拒绝预请求 | 拒绝预请求/分页 | 允许 |

生产策略：默认 agent 上下文上限 32768；8k/16k 压力档必须显式拒绝或使用既有的、
两版一致的预定义分页/摘要规则，并保存来源；不得静默截断。
真实 Qwen3-4B / Llama-3.1-8B-Instruct / Mistral-7B-Instruct-v0.3 tokenizer
不在本地，未执行三家真实计数，单列为服务器门禁。


## 6. 阶段化任务卡（覆盖旧大段 prompt）

旧“每角色一整段手册”仍保留兼容，但生产 V3 已改用
`agents/stage_protocol.py` 的 13 个短阶段卡：短 system + 当前 stage task
card + 结构化 work + 当前工具。`round_policy`、`initial_program`、
`inner_revision`、Lexec 四个阶段、Leval 五个阶段、after-training 和
HISTORY_RECORD 均有独立英文卡和固定 action/schema。完整英文/中文对照、
工具示例、artifact 映射和错误恢复表见
`docs/FRAMEWORK_AGENT_STAGES_ZH.md`。中文仍不接入生产 prompt。


## 2026-12-13 ?? API ??????

????? `runs\framework-live-closeout-20261213-014631-52a4868e/REPORT_ZH.md`?????10?????IF???1???2?????3????????API???/NICE/dev?????????????????????tokenizer?GPU???

- Lopt?inner_revision???????? `cited_observation_ids`??????qN??`no_change`?`expected_flow_change`?`validation_metric`???????????????best???????
- Lopt????????history?Leval??????????????artifact???????hash/flow ID???????artifact ID??????
- ????????8?????????????????????????????????MixAllocate????????token???????????
- Leval????????????/??/????????????????????????????????????????????????????????????API???
- ??harness????Leval?????450????4???/2???/3??????????????????????Lopt?????????50???????????????????????dry-run??????
- after_training??????????????????????????????history???????????before?????after???????hash????????????400????????????????????accept/rollback?
- after_training???????identity??expected batch ID??attempt flow ID?training_order????best???????hash???????hash????????????????????????
- ???????flow/batch/input refs?SHA????????HTTP??????????????????????????????????????????????
