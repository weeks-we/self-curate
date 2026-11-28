# EXP002／EXP003实施交接与准备清单

更新2026-11-25。用户授权阶段合并；本次只修改路线和交接，不实现新训练算法、不启动实验、不批准未决配方。EXP001现场快照不变。

## 编号和范围

| 当前阶段 | 原阶段 | 范围 |
|---|---|---|
| EXP002-A 动态性消融 | 原EXP002 | **仅** 9B coding，V0/V1/V3；3 外层；V0/V1 无内层搜索，V3 每轮≤5 次 |
| EXP002-B baseline比较 | 原EXP003 | 三模型×coding/math/IF |
| EXP003 完整框架主表 | 原EXP004 | 9B math/IF，4B/Llama三领域；复用合法9B coding结果 |

阶段合并不表示三模型三领域全部自动做V0/V1/V3。单agent、筛选能力提升验证仍留后续设计。

## 已确认口径（2026-11-25）

| 项目 | 已确认 |
|---|---|
| Ours 版本/范围 | V0/V1/V3；仅 Qwen3.5-9B × coding |
| 外层/内层 | 3 轮外层；V0/V1 不做内层搜索；V3 每轮最多 5 次尝试，返回历史最好可行方案及实际评价过的数据清单，训练不重抽 |
| V1 方向 | 不调用 `round_policy`；从合法 ProgramSpec 显式技能 ID 冻结方向集合及 hash，各轮复用；无显式技能时用完整技能目录并记录回退；**不做接受/回退，直接接续** |
| V1 流程 | 已实现 `experiments/ordinary/v1_experiment.py`：冻结程序 → 3 轮选数/SFT/刷新 → 最终模型；CPU fixture 验证，预算/epoch 仍待定 |
| 初始程序 | 每个 (model, domain) 配对只生成一次：初始模型 dev 测评 → 固定模板 → Lopt → 校验冻结 → V0/V1/V3 共用；记录 model/dev-result/prompt/program hash |
| 轮次方针 | 当前已接受模型 dev 测评 → 固定模板+历史 → Lopt 主攻技能/方针 → 系统校验并绑定刷新计划 → 只刷新相关且未曝光指标 |
| Lopt 任务 | `initial_program`、`round_policy`、`inner_revision`（仅 V3）；schema 校验，禁止从自由文本猜技能或执行未绑定刷新 |
| 选数 | 总预算待定；每轮 = 总预算 ÷ 3，以初始冻结池为分母；每轮取整后三轮总和必须准确 |
| 跨轮重复训练 | 禁止；曾进入真实参数更新的数据即视为曝光，候选被拒绝也不能再选 |
| 学习率/种子 | 5e-6、1e-5 分别独立运行，轮间不切换；seed 42 |
| 开发集 | 从完成标签认定的训练源持出，训练前冻结隔离；缺额如实报告 |
| 开发集拆分 | NICE 内层：小部分做 rollout/目标梯度、其余 accept，按题隔离，题量待定；候选 SFT 内层：可共用一套并声明已参与优化 |
| 接受规则 | 候选须同时满足：总体开发指标提升 + 本轮主攻方向提升（V1 用冻结技能集合）；否则拒绝并保留当前已接受模型。指标、最小改善量和多技能规则待定 |
| 报告 | 3 轮结束报告最终已接受模型；不按最终 benchmark 选 checkpoint；保留每轮预测、测评、接受/拒绝、曝光、成本 |
| 控制轨迹学习 | 不加入 EXP002 |
| Baseline 范围 | 三模型 × coding/math/IF；Full/Random 复用 EXP001 已验证回执，不重跑 |
| Baseline 参数 | 最终任务 epoch/LR/seed 与 Ours 协议一致；LR/seed 已确认，epoch 待 EXP001 |
| 搜索预算 | 逐方法按原论文/锁定实现核对，禁止统一填 3/15；见[搜索预算证据](baselines/SEARCH_BUDGETS_ZH.md) |
| 原方法对齐 | LESS/NICE/UDS 逐项对照原文；见[对齐与迁移差异](baselines/ORIGINAL_ALIGNMENT_ZH.md) |
| 外部 controller | AutoSelection 用 OpenAI-compatible LLM（`LLM_MODEL`/`THINKING_MODEL`，默认 `gpt-4o-mini`），固定池信号本地计算，不付费标注全池 |
| Claude Code | 每个数据集只选一次，模型无关，选完直接训练；硬 USD/token 预算先行，逐次记账；禁止全池付费标注 |
| 最终 benchmark | 只测预定最终节点，不按 benchmark 选 checkpoint |
| 额外动态控制组 | 不加 Random-dynamic、Fixed-policy-refresh、Frozen-controller；Random-recipe 已移除 |

## 正式启动前仍需用户决定

1. 总体开发指标、最小改善量、退化限制。
2. 多个主攻技能逐项提升还是聚合提升。
3. 候选被拒绝后的下一轮安排（比较对象恒为当前已接受模型）。
4. 选数总预算（每轮按 ÷3、以初始冻结池为分母）。
5. 内层若用候选 SFT 估值，候选搜索曝光与外层正式训练曝光如何协调。
6. 开发集是否拆成 selection / accept 两部分；NICE 下 rollout/accept 的题量。
7. 每领域选数比例、每轮/最终 epoch（待 EXP001）。
8. 内层评价用 NICE 还是候选 SFT；目标技能权重与保持约束、停止政策。
9. AutoSelection 正式用 B=15 还是 B=3/5 预算曲线；controller 的 exact model ID、endpoint、单价与硬上限。
10. Claude Code 的 exact model ID、计费路径、`hard_budget_usd`、token/read/turn 上限；未设置即拒绝启动。
11. NICE MC（待 reward 稀疏度诊断）与 warmup checkpoint 列表。
12. Baseline 若依据 EXP001 benchmark 成绩选比例/epoch，必须在报告中披露 benchmark 参与了设计。

## 已有实现与缺口（静态核查，不是本轮运行验收）

| 所需资源/模块 | 已有依据 | 还需要做什么 |
|---|---|---|
| 三角色prompt | configs/ordinary/prompts/lopt.json、lopt_tasks.json、lexec.json、leval.json；agents/lopt_tasks.py | 已有模式约束、JSON协议、禁止最终测试、三类 Lopt 任务 schema 与确定性校验；仍需把“初始测评→模板→Lopt→冻结→共用”和“轮次测评→方针→绑定刷新”接到实验调度，并冻结运行时 prompt/结果 hash |
| 三角色模型与记忆 | agents/ordinary.py build_runtime；RoleRuntime、SmolSharedRoleClient | 将endpoint/model身份、工具白名单、每轮session/历史绑定到实验调度；真实模型工具调用尚待验证 |
| 数据/M1/operator | preparation/ordinary*.py、data/、operators/；P0/P1接口 | 冻结新实验train/selection_dev/accept_dev/final_test的身份与访问策略；复用prepare_selection/prepare_to_directory并validate_workflow；不手拼清单 |
| 开发任务 | 原生技能标签、EXP001标签发布、baseline splits | 每技能50题覆盖和排除报告；TACO train持出，math proof不进入自动判分；IF标签不等于完整checker参数，需可执行映射及覆盖率。若选择共用优化开发集须明确非独立验收 |
| NLL/entropy及定向刷新 | signals/refresh.py及refresh_contracts.py；有版本和未曝光数据逻辑 | 把Lopt技能方向转换为系统校验的refresh plan；验证V0不刷新、V1程序不变、V3允许改程序；刷新后绑定新ModelRef和数据版本 |
| 内层搜索 | search/inner_loop.py InnerSearch，历史最佳及精确批次约束 | EXP002 coordinator/CLI/正式配置尚需接线；固定停止、预算、评价方式；模式限制必须由代码执行，不能只依靠prompt |
| NICE/候选SFT评价 | valuation/nice.py、torch_nice.py、sft.py；EXP001 coding NICE及baseline采集器 | 普通任务三领域目标梯度/奖励/参数空间/Adam/投影的统一适配与数值验收；EXP001脚本不能直接当Ours内层后端；选定估值协议并记录近似 |
| 外层训练与接受 | orchestration/outer_loop.py OuterCycle；TrainingService/TaskValidator | 接普通任务真实训练/开发判分provider；冻结目标/保持技能、接受阈值、拒绝处理、参考模型切换和恢复。通用接口存在不代表新实验端到端已运行 |
| baseline | baselines/；CPU/mock日志报告83项 | 各方法真实GPU验收、协议公平性、与Ours预算对齐；AutoSelection controller/SAE及Claude真实链仍未完整验证 |
| 测评/资源/恢复 | ordinary backend、checker、日志/清理和资产封存 | 复用GPU/CPU边界，但新增开发判分与最终benchmark隔离；完整框架run/round/session、分阶段成本、曝光和失败恢复接线 |
| EXP003汇总 | ordinary reporting已有基础表 | 新矩阵需记录模式、轮次、预算、prompt/数据/模型身份；跨模型逐领域固定比例，收据验证后复用结果 |

## 正式启动前仍需冻结（工程侧）

1. 选数比例/监督 token 预算、外层训练方式（全参或其他）、epoch/调度器、报告节点；研究侧待定项见上节，roadmap 中的 `null` 是待定标记，不是默认值。
2. 目标技能权重与保持约束、停止政策（在用户决定指标与聚合方式之后）。
3. baseline 最终方法矩阵；Full/Random 复用需要同模型/数据/seed/训练协议回执，不同预算单独标记。
4. 开发集共用还是 selection/accept 分开；均不称最终独立测试。EXP001 Full 见过的未来开发题不能用于已曝光模型的独立验证；新实验从原始基座重新隔离。

## 本轮已实现与待实现已实现（协议/校验层，未接实验调度）：

- 新增 `configs/ordinary/prompts/lopt_tasks.json`：三类任务的输入/输出 schema、拒绝规则、冻结要求；
  `lopt.json` 指向该协议并列出 task IDs；
- 新增 `configs/ordinary/prompts/lopt_tasks.lock.json`：两份 prompt 文件的 SHA256；
- 新增 `src/self_curate/agents/lopt_tasks.py`：加载协议、构造并校验 `ProgramSpec`、校验
  `main_skills` 必须来自技能目录、校验 V3 parent 绑定；未知算子/技能/节点直接拒绝；
- 新增 `src/self_curate/search/skill_direction.py`：V1 方向冻结；新增
  `experiments/ordinary/v1_experiment.py`：3 轮冻结程序选数/SFT/刷新，无接受/回退，含预算拆分与恢复；
- 新增 `baselines/autoselection/{controller,runner}.py`：controller 适配、搜索历史/恢复、最终选集发布；
- 新增 `baselines/autoselection/upstream_mcts.py`：vendored `MCTSSearchLoop` 薄适配（LHS/GP/UCB/reseed 使用上游代码）；
- 新增 `experiments/ordinary/v1_factory.py`：ProgramSpec→execute_program、backend trainer、FocusedRefreshService 适配；
- 新增 `baselines/autoselection/{broker,broker_entry,openai_controller}.py`：公共候选 SFT/dev broker 与 OpenAI-compatible controller；
- `baselines/integration.py`：make-plan job 携带 `selection_artifact/selection_identity`；
- 新增 `baselines/selection_artifact.py`：不可变选集发布、身份校验、训练 job 消费；
- `scripts/baselines/collect_nice_taco.py`：MC 固定 20，非 20 需显式 override；
- `workflow.py`：训练前调用 `verify_training_job`；`cli.py select` 发布 selection artifact。

待实现（不依赖未决参数之外的部分也仍未接线）：

- 外层 coordinator：初始测评 → 固定模板 → Lopt → 冻结 → V0/V1/V3 共用的调用与存储；
- 轮次 coordinator：已接受模型测评 → 历史模板 → Lopt 方针 → 系统绑定 refresh plan；
- 把 V0/V1 的“无内层搜索”和外层接受判定接到运行调度（当前仅有通用 InnerSearch/OuterCycle 接口）；
- 接受阈值、多技能规则、拒绝后流程仍待用户决定。

## 后续执行顺序

先冻结以上研究参数 → 发布隔离数据和任务/checker清单 → 冻结prompt/work/tool与模式约束 → 接通9B coding V0/V1/V3最小CPU组合mock → 现场小GPU验证 → EXP002正式矩阵 → EXP003补齐主表。

本地能验收：协议解析、非法模式动作拒绝、精确历史最佳训练清单、缓存/版本切换、失败保留、成本/曝光、完整mock和恢复。依赖缺失应单独记录；83项baseline检查不代表EXP002/003通过。

只能现场验收：真实模型prompt遵循与工具调用、梯度及训练收益、FSDP2/多rank恢复、显存吞吐、vLLM和官方容器。不得用mock评价方法有效性。

## 阅读与执行边界

本文件配合EXP002_ORDINARY_ZH.md、EXP003_ORDINARY_ZH.md、p0_interfaces.md、p1_handoff_interfaces.md阅读。V1闭合状态见[V1状态表](EXP002_V1_STATUS_ZH.md)；逐项源码对照见[EXP002对齐表](EXP002_ALIGNMENT_TABLE_ZH.md)；AutoSelection接线/差异见[接线表](baselines/AUTOSELECTION_WIRING_ZH.md)、[差异表](baselines/AUTOSELECTION_DIFFS_ZH.md)。没有新增自动启动的EXP002/003生产配置。不要修改旧run或source_code_hash续跑；不要提交数据、权重、凭据或runs产物；Git由用户自行提交。

2026-11-25范围收缩：控制轨迹学习从EXP002移除并延期，暂不安排到EXP003。角色历史继续用于上下文与审计，不将角色决策日志编译为训练数据；现有通用curation接口保留，但本实验调度不得自动执行控制学习阶段。任务数据SFT及接受/拒绝仍保留。


2026-11-25 baseline范围收缩：不再安排Random-dynamic、Fixed-policy-refresh、Frozen-controller及Full/Random重跑。Full/Random只引用EXP001已验证结果；未覆盖模型不虚填结果。Ours的V0/V1/V3独立保留，仅Qwen3.5-9B×coding；这三种消融不等同于被移除的baseline控制组。UDS仍是独立在线baseline。


## 2026-11-27 V1????????

- `build_v1_runner`?`records`????????????????`refresh_records`??????M1????????dict???FocusedRefreshService?
- `refresh_service`??`factory(ModelRef) -> FocusedRefreshService`??????scorer??????????????SignalService??????
- `initial_metric_snapshot`??????????????V1ContextBuilder?????snapshot???????????????/???????snapshot???????????checksum?????
- SnapshotView?V1??MetricView???????????context????raw NLL/entropy????????????????????????????/?????????
- ??????????????Trainer/optimizer/scheduler???????`ServerBackend.prepare_training_resume`?????????native checkpoint???????????????
- ???????smoke?????EXP002_V1_STATUS_ZH.md??2026-11-27???????Full/Random?????????
