# 搜索预算与官方依据

2026-11-25。原则：**逐方法按原论文或锁定官方实现核对，不统一填 3/15**。下表只记录证据，
不是对未决参数的默认值。所有仓库 commit 与文件哈希见 `docs/baselines/upstream.lock.json`。

## 1. 搜索类方法

| 方法 | 原始预算/配置 | 证据 | 本项目状态 |
|---|---|---|---|
| AutoSelection | `MAX_EVALUATIONS=15` 完整 SFT 评价；`N_LHS_SEEDS=3`；`NUM_EPOCHS=3`；`STAGNATION_PATIENCE=4`；SAE `top_k=192`；eval batch64、train batch4/grad accum8/cutoff2048 | `runs/run_mcts_e2e.sh`（commit `28be1ff…`）本次已重新读取；交接 §10.3/§10.7 | 主参考 B=15；迁移可用 B=3/5 预算曲线，但必须另命名并报告 |
| Claude Code | 无同行评审论文；CLI 的 `--max-turns`、`--max-budget-usd` 是客户端限制，不是完整训练评价次数 | `code.claude.com/docs/en/cli-reference` / headless | **每个数据集只选一次**，选完直接训练；模型无关，三模型复用同一份选择；无候选 SFT 反馈 |

## 2. Controller 身份、模型与计费（先设硬预算，再运行）

### 2.1 AutoSelection

| 项目 | 原文/官方 | 证据 |
|---|---|---|
| controller 身份 | **OpenAI-compatible chat-completions LLM endpoint**，不是本地训练出的 controller；承担 Action/Feedback/Selection 三类角色（提议、总结、排序） | `README.md` “Model and Agent Configuration”；`runs/run_mcts_e2e.sh` |
| 模型配置 | 环境变量 `LLM_MODEL`；`THINKING_MODEL` 未设时等于 `LLM_MODEL`；脚本默认 `gpt-4o-mini` | `run_mcts_e2e.sh`: `export LLM_MODEL="${LLM_MODEL:-gpt-4o-mini}"` |
| 是否固定模型 | 仓库**不固定**具体模型；论文实验可换 endpoint。本项目必须写 exact model ID，禁止 alias | `README.md` “your_model_name” |
| 主搜索预算 | `MAX_EVALUATIONS=15` 次完整 SFT 评价；与 controller token/费用是两本账 | `run_mcts_e2e.sh` |
| 全池付费标注 | **不需要**：固定池信号（SAE/IFD/varentropy、子集状态）由本地模型/缓存在物化阶段计算；controller 只读摘要与候选状态 | `README.md` Method Overview；`src/recipe_sandbox` |
| 本项目附加预算 | `controller_budget`：`max_cost_usd`、`max_input_tokens`、`max_output_tokens`、`max_calls` 全部先设硬上限，再允许搜索；每次 controller 调用累计记账 | 本项目配置/账本 |

用户已确认外部 API 用 DeepSeek（不用 GPT）：API model `deepseek-flash`（当前服务版本 `DeepSeek-V4.1-Flash-1214`，非别名）、OpenAI-compatible endpoint `https://api.deepseek.com`。密钥仍通过 OpenAI-compatible 变量 `OPENAI_API_KEY` 注入（填 DeepSeek key）；单价按 DeepSeek 官方 Flash 价目，账本保守采用高峰价，四项硬上限沿用正式配置并在服务器调用前核验。

### 2.2 Claude Code（数据选择器）

| 项目 | 计划 |
|---|---|
| 角色 | 只做**一次数据选择**：读有界样本、产出 K 个 pool ID；选完直接进入公共 SFT，不再跑候选训练/反馈循环 |
| 每个数据集次数 | **1 次**；选择与模型无关，9B/4B/Llama 复用同一份 ID，不按模型重复付费 |
| 计划模型 | 建议 `claude-sonnet-4-5-20250929`（exact ID）；待用户确认，也可换 Opus/Haiku，但必须写 exact ID 与 CLI 版本 |
| 计费路径 | 二选一并写死：① Anthropic API 按 input/output token 计费（含 cache read/write）；② Claude Code 订阅额度 + 超额按用量。CLI 的 `--max-budget-usd` 只是客户端限制，账本才是权威 |
| 硬预算 | 运行前必须设置 `hard_budget_usd`、`max_input_tokens`、`max_output_tokens`、`max_turns`、`max_reads`、`max_searches_per_dataset=1`；任一为 null 拒绝启动 |
| 全池标注 | **禁止**：不付费标注/改写全池；只允许 broker 返回的有界 read_samples 与本地代码过滤 |
| 记账 | 每次搜索写 `controller_call`：model、input/output/cache tokens、单次费用、累计费用、hard budget、budget_status；超预算或有费用未报告即失败 |
| 搜索反馈 | 无候选 SFT 评价（`max_evaluations=0`），避免“先选再评再选”的额外付费；训练结果只用于最终表，不回流给 agent |

待用户确认：模型 exact ID、计费路径、hard budget 金额与 token 上限。

## 3. 静态/在线方法的内部预算

| 方法 | 原始配置 | 证据 | 状态 |
|---|---|---|---|
| Superfiltering | `filter_threash=1`；`sample_num=int(52002*sample_rate)`；GPT-2 | `code_ifd/select_data.py`；`data_analysis.py` | 绝对 K 替代 52002；K 待比例决定 |
| LESS | warmup 5%；4 checkpoints（105/211/317/420）；投影 8192；训练端 adam、开发端 **sgd**；checkpoint 权重=epoch 平均 LR | `README.md`、`run/unnormalized_grad/matching.sh`、`get_eval_lora_grads.sh` | warmup/投影沿用；train adam / dev sgd 已在 CLI 分开；Rademacher dense |
| NICE | 脚本示例 MC=20、4 checkpoints、投影 8192；论文附录 HumanEval MC=500 | `running_commands.sh`；交接 §8.2/§8.4 | coding=500（codex 分支）；math/IF=20（仓库默认 + adapted 奖励）；全部 warmup checkpoint |
| UDS | queue 1024；projection_dim1/2 = 128/8；alpha=1.5e-3（run 脚本），类默认 2.5e-3；k_base=1；batch128/micro8；1 epoch；LR1.5e-4；cutoff512；LoRA r8/a16；seed21 | `scripts/run_mmlu.sh`；`UDSamplingTrainer.py` | 机制沿用；按 epoch 停止；token 预算可选；k 按本项目 global batch 映射 |
| Length/Random/Full | 无搜索预算；Full/Random 复用 EXP001 | 项目配置 | 比例与 epoch 待 EXP001 后确定 |

## 4. 未决预算清单

- 每领域选数比例、每轮/最终 epoch：待 EXP001 结果；不得把 10% 或 3 epoch 写成已批准。
- AutoSelection 正式用 B=15 还是 B=3/5 预算曲线：待用户确认；B=3 不叫“完整原设”。
- AutoSelection controller 的 exact model ID、endpoint、单价，以及 `max_cost_usd`/token/调用数硬上限：待用户确认。
- Claude Code 的 exact model ID、计费路径、`hard_budget_usd`/token/read/turn 上限：待用户确认；未设置即拒绝启动。
- NICE checkpoint 列表与 math/IF checker 覆盖：待 warmup 运行与任务验收；MC 分支已明确。
- LESS/NICE 投影：默认 `trak` 官方适配；`fast_jl` 不可用走 trak `BasicProjector`，自写 dense 仅显式变体。
- UDS：原协议按 epoch 停止；token 预算不强制、不参考 Ours，除非用户另行指定。

## 5. 记录口径

每个方法结果必须记录：`search_evaluations_started/completed`、完整 SFT 评价次数、训练 token、
候选/无效候选数、代理评分次数/生成 token/API 费用、预计算/SAE/失败训练/最终重训成本。
没有执行的方法写 `not_run`，不得占位 0 分。
