# EXP002：动态性消融与 baseline 比较

2026-11-25 用户决定。本文是本阶段的执行口径；旧 EXP002/EXP003 文档中的默认值已被本文件覆盖。
**未确定参数保持待定，不自行补默认值。** 不启动训练，不修改 EXP001 运行快照。

## 1. Ours 消融（仅 Qwen3.5-9B × coding）

| 项目 | 已确认安排 |
|---|---|
| 范围 | Qwen3.5-9B × coding；V0、V1、V3 |
| 外层 | 3 轮 |
| 模式 | 见 1.3；V0 固定程序/不刷新/无内层搜索；V1 固定程序/按冻结程序技能方向刷新/不调用 round_policy/无内层搜索；V3 可改程序/按 Lopt 方针刷新/每轮最多 5 次 |
| 选数 | 总预算待定；每轮预算 = 总预算 ÷ 3，**以初始冻结池为分母**；每轮取整后三轮总和必须准确等于总预算 |
| 跨轮 | 只选未曝光数据；真实进入过参数更新的数据，即使候选被拒也不得后续重用 |
| LR / seed | 5e-6、1e-5 独立运行；seed 42 |
| epoch / 内层评价 | 待定 |
| 接受 | 同时满足总体开发指标提升和本轮主攻方向提升（V1 使用冻结技能集合）；指标、阈值及多技能规则待定。**V1 例外：不做接受/回退，直接接续上轮模型** |
| 控制轨迹学习 | 不加入 |
| 报告 | 报告 3 轮结束时的最终已接受模型；不按最终 benchmark 选 checkpoint；保留每轮预测、测评、接受/拒绝、曝光和成本 |

### 1.1 初始程序（每个配对只生成一次）

```text
初始模型在开发集测评
→ 固定模板整理总体/分技能结果
→ Lopt 制定初始筛选程序
→ 确定性校验并冻结
→ V0/V1/V3 共用该程序
```

- 同一 (model, domain) 配对只生成一次；记录 `model_hash`、`development_result_id`、
  prompt 版本/hash 和 `program_hash`。
- V0/V1/V3 **不得各自生成不同起点**；后续轮次只读取冻结程序。
- 校验失败即拒绝；不把自由文本解释当程序。

### 1.2 后续轮次方针

```text
当前已接受模型在开发集测评
→ 固定模板整理结果与历史变化
→ Lopt 输出本轮方针和主攻技能
→ 系统校验并绑定刷新计划
→ 只刷新相关且尚未曝光的数据指标
```

首次完成初始化；后续依据外层状态进入下一轮。候选被拒后的具体安排仍待用户决定，不自行补流程。
**V1 例外**：不做接受/回退，直接接续上轮更新后的模型；3 轮固定程序、刷新冻结技能方向、跨轮只用未曝光数据。
实现入口：`experiments/ordinary/v1_experiment.py`（状态机）与 `v1_factory.py`（execute_program/backend/FocusedRefreshService 适配）；CPU fixture 已验证，真实 context/refresh 资产待接。
**V1 不调用 `round_policy`**：其方向来自初始程序中的显式技能 ID，冻结后各轮复用；V0 即使记录了方针，
也不得据此修改固定程序或刷新指标。

### 1.3 模式契约（由代码执行，不靠 prompt）

| 模式 | 程序 | 技能方向来源 | 指标刷新 | 内层搜索 |
|---|---|---|---|---|
| V0 | 固定初始程序 | 初始程序（不刷新） | 不刷新 | 无 |
| V1 | 固定初始程序 | **初始程序中的显式技能 ID，冻结后复用** | 仅这些方向中未曝光数据的指标 | 无；**不做接受/回退，直接接续上轮模型** |
| V3 | 允许修改 | 每轮开发测评 → Lopt 方针 | 按本轮方针刷新未曝光数据指标 | 每轮最多 5 次，返回历史最佳可行方案及实际清单 |

V1 方向解析只读合法 `ProgramSpec` 的 `SkillSelect.skills` 以及
`NLLSelect/EntropySelect(scope=skill_evidence).skill`，不解析 rationale。若程序没有显式技能限制，
使用“完整技能目录”作为确定性回退并记录 `full_catalog_no_explicit_restriction`，不允许 Lopt 每轮补方向。

### 1.4 Lopt 任务拆分与 prompt 协议

复用现有角色运行框架，区分三个任务：

| 任务 | 用途 | 输出 |
|---|---|---|
| `initial_program` | 生成唯一初始程序 | 完整合法 `ProgramSpec` + rationale/hypothesis |
| `round_policy` | 外层轮次方针（V0 仅审计 / V3） | 结构化主攻技能 ID、policy、rationale；V1 不调用 |
| `inner_revision` | 仅 V3 内层修订 | 基于 parent + 一条评价反馈的完整 `ProgramSpec` |

系统提供技能目录、可用指标、算子、预算和反馈身份；输出须 schema 校验，不能从自由文本猜技能，
也不能自动执行未经系统绑定的刷新计划。协议与冻结 hash：

- `configs/ordinary/prompts/lopt_tasks.json`
- `configs/ordinary/prompts/lopt.json`
- `configs/ordinary/prompts/lopt_tasks.lock.json`

输入/输出示例与拒绝用例见 [EXP002 Lopt prompt 协议](EXP002_LOPT_PROMPTS_ZH.md)。

### 1.5 开发集与隔离

开发集从完成标签认定的训练源中持出并在训练前冻结：

- **内层用 NICE**：小部分开发题用于 rollout / 目标梯度，其余用于 accept，按题隔离；题量待定。
- **内层用候选 SFT**：允许共用一套开发集做搜索评价与 accept，但必须明确声明该开发集已参与优化。
- 最终 benchmark 始终隔离，只测预定最终节点。

候选 SFT 的搜索曝光与外层正式训练曝光如何协调，仍是待定项；不得自行绕过禁重复规则。

### 1.6 仍待用户决定

1. 总体开发指标、最小改善量、退化限制。
2. 多个主攻技能是逐项提升还是聚合提升。
3. 每次候选被拒绝后的下一轮安排（比较对象恒为当前已接受模型）。
4. 选数总预算（每轮 ÷3 的分子）。
5. 内层评价用 NICE 还是候选 SFT；NICE 下 rollout/accept 的题量。
6. 候选 SFT 搜索曝光与外层正式训练曝光的协调规则。
7. 每轮/最终 epoch。

## 2. Baseline 比较

| 项目 | 已确认安排 |
|---|---|
| 范围 | 三模型 × coding/math/IF：Qwen3.5-9B、Qwen3.5-4B、Llama-3.1-8B-Instruct |
| 方法 | Base、Length、Superfiltering、LESS、NICE、UDS、AutoSelection-K、Claude Code、Ours 参照 |
| 选数比例 | 待 EXP001 结束后确定；每领域跨模型固定 |
| 最终任务训练 | epoch、学习率、随机种子与 Ours 对应协议一致 |
| 搜索预算 | 按各方法原论文/锁定官方实现逐方法核对并注明来源；**不统一填 3 或 15**。见 [搜索预算证据](baselines/SEARCH_BUDGETS_ZH.md) |
| 最终 benchmark | 只测预定最终节点；不按 benchmark 挑最好 checkpoint |
| 搜索过程评价 | 保留方法必需的开发测评；“仅最终节点”不等于删除搜索反馈 |
| Full / Random | 不重复训练；核对 EXP001 结果回执后引用；未覆盖模型不虚填结果 |
| 额外动态控制组 | **不加入** Random-dynamic、Fixed-policy-refresh、Frozen-controller |
| Random-recipe | **已移除**，不进正式清单、配置、矩阵或预算表；实现删除，历史保留 |

### 2.1 Claude Code 与 AutoSelection 的 controller 口径

- **AutoSelection**：原文 controller 是 OpenAI-compatible chat endpoint（`LLM_MODEL`；`THINKING_MODEL`
  默认同值；脚本默认 `gpt-4o-mini`），承担提议/总结/排序，仓库不固定具体模型。固定池信号由本地
  SAE/IFD/缓存计算，**不付费标注全池**。主预算仍是 `MAX_EVALUATIONS=15` 次 SFT 评价；controller
  的 model ID、单价、token/费用/调用数硬上限与账本另行记录。
- **Claude Code**：只做一次数据选择，选完直接进入公共 SFT；**每个数据集只选一次**，选择与模型
  无关，三模型复用同一份 ID。运行前必须设置 `hard_budget_usd`、input/output token 上限、
  `max_turns`、`max_reads`、`max_searches_per_dataset=1`；不设置即拒绝启动。禁止付费标注/改写
  全池，只允许有界采样读取。每次搜索写 `controller_call`（tokens、费用、累计、budget_status）。
  模型 exact ID 与计费路径（Anthropic API 按 token / Claude Code 订阅+超额）待确认。

选数比例和 epoch 参考 EXP001 结果决定，但必须记录选择依据。如果依据包含最终 benchmark 成绩，
必须披露这是实验设计选择，不能再声称这些 benchmark 完全未参与方案确定。

## 3. 原方法对齐

LESS、NICE、UDS 逐项按论文和锁定官方代码核对，迁移差异单独记录：

- **LESS**：warmup 5% 数据 × 4 epoch checkpoint；Adam 更新方向（beta 1/0.9、0.999、eps 1e-8，
  使用 warmup 一阶/二阶矩）；trak Rademacher 投影 8192；训练端 adam、开发端 sgd；
  checkpoint 权重 = 各 epoch 平均学习率并归一化；组内 mean、组间 max。
- **NICE**：每个 warmup checkpoint 各自生成 MC rollout、打分、算 reward 加权序列 NLL 梯度；
  MC 数、checkpoint 列表待定；trak Rademacher 8192；行 L2 归一化；组内 mean、组间 max。
  **不继承 EXP001 的单 checkpoint / CountSketch 近似方案。**
- **UDS**：在线核范数 + FIFO 队列多样性 + top-k；每步候选前向、只反传选中样本；
  队列只写选中样本。原协议按 epoch 停止（`num_epochs=1`），**不再强制 Ours 单轮/三轮
  token 预算**；token 仍照常记账，但不作为门禁。

模型、数据、模板、运行环境迁移的差异与证据见
[baselines/ORIGINAL_ALIGNMENT_ZH.md](baselines/ORIGINAL_ALIGNMENT_ZH.md)；
逐项源码对照与未完成项见 [EXP002_ALIGNMENT_TABLE_ZH.md](EXP002_ALIGNMENT_TABLE_ZH.md)。

## 4. 当前状态

- 本阶段为**设计冻结中（部分参数待定）**：已确认项写入文档/路线/配置模板；待定项保持 null。
- 没有启动 EXP002 训练，没有修改 EXP001 快照。
- baseline 代码与 CPU/mock 验收见 `docs/baselines/`；真实 GPU/容器验收仍未完成。
- 历史版本保留在文档末尾，不再作为执行依据。

## 5. 历史记录

- 2026-11-25：合并原 EXP002/EXP003；控制轨迹学习移除并延期；baseline 移除三项动态控制组和
  Full/Random 重跑；Ours 消融限定 9B coding。
- 2026-11-25：移除 Random-recipe；LESS/NICE/UDS 回到原文口径；UDS 解除强制 token 预算；
  V0/V1 不做内层搜索，V3 每轮最多 5 次；每轮预算以初始冻结池为分母分三轮。
- 2026-11-25 之前：3 轮×5 次、3 epoch、NICE/候选 SFT 等均为拟定值，不是批准配置。
- 2026-11-25：初始程序每配对只生成一次并三版本共用；轮次方针按主攻技能刷新；Lopt 拆三任务并加 schema 校验；接受改为总体+主攻方向双条件；prompt hash 冻结。
- 2026-11-27：V1 不调用 round_policy，方向改为冻结的程序显式技能集合；Length 保留为独立控制组；LESS/NICE 默认 trak 投影；NICE MC 分支明确；AutoSelection 正式入口拒绝 mock；新增选择身份复用校验。
- 2026-11-27：V1 三轮流程实现（无接受/回退、模型接续、冻结技能刷新、预算拆分、resume）；NICE 统一 MC=20；AutoSelection controller/runner/正式入口与选集发布/消费接线；CPU fixture 验证。
- 2026-11-27：V1 生产工厂（execute_program/backend/refresh）；AutoSelection controller/broker/run-autoselection；selection artifact 接 make-plan 与训练前校验；新增原算法差异清单。


## 2026-12-15 GIP+SC baseline addition

- ???? baseline `gip_sc`????? GIP+SC?????????????
  `configs/baselines/exp-baselines.json` ? `configs/baselines/exp-baselines-native.json`?
  registry/CLI/select/vector manifest/selection artifact/??????????
- ????? Algorithm 1/?(9) ?5.1 ??? C.2?SC ??????
  `g=X@(X.T@ones)`??????lambda=1??? `r=sum X` ????
  `argmax_unselected |X@r|` ? `r-= (X_s?r)X_s`???????? ID???? N?N Gram?
- ?? CPU synthetic tiny ModernBERT ???????????????/?? SFT
  ????????/??/????? `docs/baselines/GIP_SC_ZH.md`?
  ?? ModernBERT ??/tokenizer/????/benchmark ???????
