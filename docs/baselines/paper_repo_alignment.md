# 论文 ↔ 代码 ↔ 本项目 对齐表

三种标签的含义（与交接文档一致）：

- `native_reference`：尽量保留原任务与原始设置，只用于实现验证，不进主表。
- `transferred_core`：保留算法核心，换成当前模型/数据/公共 SFT 预算。主表用这一类。
- `adapted_variant`：改变搜索空间、采样数、最终数据量约束等，必须独立命名。

“统一训练配置”不等于“算法内部配置也统一”。下表列出每个方法的**核心机制**是否保留、
**实际执行分支**、参数来源与差异。

| 方法 | 核心机制 | 实际分支/文件 | 参数来源 | 与论文/上游的差异 | 表格名字 |
|---|---|---|---|---|---|
| Base | 不训练、不选数 | `evaluate` 既有流程 | 项目 EXP001 | 无 | `Base` |
| Full | 全池 1 份 | `simple/full.py` | 项目 | **复用 EXP001 结果，不重跑** | `Full` |
| Random-static | 稳定 ID 上按 seed 均匀无放回 | `simple/random_static.py` | 交接文档 §5.3 | **复用 EXP001 的 5/10/20/30**；10% 兼作 B 轨 token 参照 | `Random-static` |
| Length | 监督回答 token 降序 | `simple/length.py` | 交接文档 §5.4 | 用 tokenizer 真实长度，不用字符数 | `Length` |
| Max-NLL | 静态 response NLL 降序 | `simple/ppl.py` | 交接文档 §5.5 | 一次性 NLL，不是在线 MaxLoss，不自动进主表 | `Max-NLL (extension)` |
| Superfiltering | 弱模型 IFD = PPL(y\|x)/PPL(y)，阈值后降序取 K | `superfiltering/*` | ACL2024 + 锁定仓库 | 绝对 K；prompt 用学生真实 user 内容；长答案不静默截断 | `Superfiltering` |
| LESS | warmup Adam 方向特征 × 开发目标梯度匹配，加权 checkpoint 后组均值再最大 | `less/*` | ICML2024 + 锁定仓库 | trak Rademacher dense（fast_jl 未构建）；train adam / dev sgd；group 由 manifest 提供；绝对 K | `LESS` |
| NICE | reward 加权序列 NLL 策略梯度 vs 训练梯度特征匹配 | `nice/*` | ICML2025 + 锁定仓库 | 全部 warmup checkpoint 各自 rollout；Rademacher dense；MC 待诊断；group 由 manifest 提供 | `NICE` |
| UDS | logits 核范数 utility + 队列多样性，在线选 k | `uds/*` | ICML2026 + 锁定仓库 | 按 epoch 停止；token 预算可选仅记账；固定投影种子；显式 vocab/长度校验 | `UDS` |
| AutoSelection | seed + 局部编辑 + surrogate/ranker + 完整评估预算 + reseed | `autoselection/*` | EMNLP2026 + 锁定仓库 | 子集算子目录；exact-K 终端截断；非论文 18 维状态向量 | `AutoSelection-K` |
| Random recipe | 同一目录/范围/预算/quota 的随机配方 | `controls/random_recipe.py`（已删除） | 交接文档 §12.4 | **2026-11-25 移出 EXP002；历史保留** | — |
| Claude Code | 真实 CLI agent + broker 强制预算与权限；每个数据集只选一次，选择与模型无关 | `claude_code/*` | 商业 CLI | 硬 USD/token 预算先行；不标注全池；mock 只做流程，真实标未执行 | `ClaudeCode-fixed-pool` |
| Random-dynamic | 与在线参照相同阶段/批次/预算，随机选样 | `controls/random_dynamic.py` | 交接文档 §12.1 | **2026-11-25 移出EXP002待跑范围**；适配器保留为历史 | ~~`Random-dynamic`~~ |
| 固定策略+刷新 | 规则/阈值冻结，只刷新输入信号 | `controls/fixed_policy.py` | 交接文档 §12.2 | **2026-11-25 移出EXP002待跑范围**；适配器保留为历史 | ~~`Fixed-policy-refresh`~~ |
| 冻结 controller | 提议永远来自 M0 | `controls/frozen_controller.py` | 交接文档 §12.3 | **2026-11-25 移出EXP002待跑范围**；适配器保留为历史 | ~~`Frozen-controller`~~ |
| Ours | 项目自有闭环 | 不在本包 | 主框架 | V0/V1/V3，仅9B coding，3外层×5内层尝试；未改动、未被包装 | `Ours` |

逐项原文对齐与迁移差异见 [ORIGINAL_ALIGNMENT_ZH.md](ORIGINAL_ALIGNMENT_ZH.md)。

## 计数与预算口径

**每个方法的搜索预算按其原论文或锁定官方实现单独记录，不统一填 3 或 15。**
逐方法证据（含 commit 与文件）见 [SEARCH_BUDGETS_ZH.md](SEARCH_BUDGETS_ZH.md)。
未决预算写 `pending`，不写默认值：

- 每领域选数比例、每轮/最终 epoch：待 EXP001 结果。
- AutoSelection：上游 `MAX_EVALUATIONS=15`；B=3/5 只能作为另命名的预算曲线。
- NICE MC：仓库示例 20，论文 HumanEval 500；本项目待 reward 稀疏度诊断。
- UDS：原协议按 epoch 停止，token 预算不强制。
- Claude Code：`--max-turns`/`--max-budget-usd` 是客户端限制，不是完整训练评价次数。
- Random-recipe：已移除，不列为可选。

- `candidate_unique_ids`：被打分或读取过的不同 ID。
- `selected_unique_ids`：被方法选中、进入 receipt 的不同 ID。
- `trained_unique_ids` / `trained_example_presentations` / `trained_response_tokens` /
  `trained_total_tokens` / `optimizer_steps`：由训练回执填写；本包的 selection receipt
  在训练前只填 0，并明确 `receipt_scope = selection_only_not_training`。
- A 轨：K 个唯一记录 × `epochs_static`。
- B 轨：以 Random-static K×epochs 的**实测**回答 token 量为 T；动态方法用
  `TokenStopper` 在累计回答 token 接近 T 时停止，允许最后一个 microbatch 有界超额并
  记录 overshoot。step schedule 是另一个轨道，不声称与 token 等价。

## 方法不能被替换后仍挂原名

- 没有 optimizer state 时，LESS 拒绝运行，不退化到 SGD 或 loss 排序。
- 没有 reward 梯度时，NICE 拒绝用参考答案梯度顶替。
- 没有 SAE 时，MONA/semdedup 算子被拒绝，不填零特征。
- AutoSelection 的 exact-K 是迁移约束，表格名字必须带 `-K`。
- Claude Code 的 mock controller 不能记成真实 agent 运行。
