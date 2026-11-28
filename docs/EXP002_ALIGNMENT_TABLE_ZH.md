# EXP002 源码对照与本地验证（2026-11-27）

原则：先列差异与未完成项，再谈完成度。历史 CPU 检查不覆盖本轮修改；真实 GPU 未运行。
锁定 commit 见 `docs/baselines/upstream.lock.json`。

## 1. V1 技能方向与 prompt

| 项目 | 内容 |
|---|---|
| 官方实现位置 | 无官方 V1；这是本项目消融定义 |
| 本项目入口 | `src/self_curate/search/skill_direction.py`；`configs/ordinary/prompts/lopt_tasks.json`；`agents/prompts.py` |
| 相同点 | V1 不调用 `round_policy`；方向只来自合法 ProgramSpec 的显式 `SkillSelect.skills` 与 `NLLSelect/EntropySelect(scope=skill_evidence).skill` |
| 迁移差异 | 程序无显式技能时，确定性回退为完整技能目录并记录 `full_catalog_no_explicit_restriction`，不逐轮让 Lopt 补方向 |
| 未完成项 | V1 状态机已实现；真实 selector/trainer/refresher 注入与外层调度未接 |
| 本轮证据 | `v1_experiment.py` CPU fixture：3 轮、模型递进、程序 hash 不变、无 accept、预算拆分、resume 不重训 |

## 2. Length 控制组

| 项目 | 内容 |
|---|---|
| 官方实现位置 | 无对应论文；项目通用控制组定义 |
| 本项目入口 | `src/self_curate/baselines/simple/length.py` |
| 相同点 | assistant 有效回答 token 降序；平局按 sample_id；真实目标 tokenizer；不截断/不改写；准入池与其他方法一致 |
| 迁移差异 | 无字符数回退；K 与公共配额一致；不同 tokenizer 排序不同 |
| 未完成项 | 跨 tokenizer 复用需固定参考 tokenizer 的命名变体；当前实现不默认跨模型复用 |
| 本轮证据 | 排序由 `ScoreTable.ranked` 的 `(-value, sample_id)` 保证；新增 `selected_answer_tokens`、min/p50/p90/max |

## 3. LESS

| 项目 | 内容 |
|---|---|
| 官方实现位置 | `less/data_selection/collect_grad_reps.py`、`matching.py`、`scripts/get_info/grad/*`、`run/unnormalized_grad/matching.sh` |
| 本项目入口 | `src/self_curate/baselines/less/*`、`cli.py collect-less` |
| 相同点 | warmup 5%×4 checkpoint；Adam 一阶/二阶矩方向；训练 adam、开发 sgd；投影 8192；行 L2；checkpoint 权重=epoch 平均 LR；组内 mean、组间 max |
| 迁移差异 | 默认走 `trak` 官方 projector；`fast_jl` 不可用时用 trak `BasicProjector`。自写 `torch_rademacher` 仅是显式命名变体，不宣称等价 |
| 未完成项 | 本机未安装 `trak`，无法做官方数值对照；新数据量的 warmup checkpoint 步号未定；LoRA 层名/模板迁移未在真实模型验证 |
| 本轮证据 | `make_projector("trak")` 在缺 trak 时阻断；`torch_rademacher` identity 明确 `equivalence_to_trak=not claimed` |

## 4. NICE

| 项目 | 内容 |
|---|---|
| 官方实现位置 | `nice/data_selection/collect_grad_reps.py`、`matching_nice.py`、`running_commands.sh` |
| 本项目入口 | `src/self_curate/baselines/nice/*`、`scripts/baselines/collect_nice_taco.py` |
| 相同点 | 每个 warmup checkpoint 各自 rollout/梯度；reward 加权序列 NLL；行 L2；权重与聚合；`nan_to_num(0)`；trak 投影 |
| 迁移差异 | coding/math/IF 统一 MC=20（用户确认的实验协议）；与官方 codex 500 不同，明确记录为协议差异 |
| 未完成项 | 未做零奖励、符号、长度归约、跨 checkpoint 的官方数值对照；math/IF checker 覆盖未验收；真实 rollouts 未运行 |
| 本轮证据 | 配置全 20；采集脚本默认 20 且拒绝非 20；`num_return_sequences=args.mc` 实际消费 |

## 5. UDS

| 项目 | 内容 |
|---|---|
| 官方实现位置 | `UDS/UDSamplingTrainer.py`、`finetune.py`、`scripts/run_mmlu.sh` |
| 本项目入口 | `src/self_curate/baselines/uds/*`、`training/ordinary.py` |
| 相同点 | no-grad 候选前向；核范数 utility；FastJL 128/8；FIFO 队列只存选中；top-k 后只反传选中；按 epoch 停止；不强加 token 预算 |
| 迁移差异 | `world×selected×accum=global batch` 作为本项目公共训练协议；每 rank 队列/状态；尾批记录；NumPy/SVD 路径 |
| 未完成项 | 缺 `transformers`，未跑 HF Trainer/FSDP2；未做真实 logits 的数值/内存基准；NumPy 转换的主机开销未测 |
| 本轮证据 | 用真实 `uds_training_step` + 小 torch 模型验证候选前向、top-k 子集、只对选中 loss 反传、token 计数；非 HF/FSDP2 |

## 6. AutoSelection

| 项目 | 内容 |
|---|---|
| 官方实现位置 | `runs/run_mcts_e2e.sh`、`runs/run_mcts_e2e_engine.py`、`src/recipe_sandbox/*` |
| 本项目入口 | `src/self_curate/baselines/autoselection/*` |
| 相同点 | 预算化 recipe 搜索、局部编辑、GP 排序、停滞重启、完整评价计数；controller 为 OpenAI-compatible LLM |
| 迁移差异 | exact-K 终端约束；子集算子目录；非论文 18 维状态；SAE 只接受有身份的资产 |
| 未完成项 | `openai_controller`/`broker_entry` 已实现；真实 endpoint/API、BrokerEvaluator 资产和 SAE 未运行；原算法差异见专项文档 |
| 本轮证据 | 直接调用 vendored `MCTSSearchLoop`：本地 3 次评价、LHS warmup、GP/UCB、reseed、artifact 发布；录制 controller + synthetic evaluator |

逐项原算法差异见 [AUTOSELECTION_DIFFS_ZH.md](baselines/AUTOSELECTION_DIFFS_ZH.md)，源码接线表见 [AUTOSELECTION_WIRING_ZH.md](baselines/AUTOSELECTION_WIRING_ZH.md)。**测试替身通过不等于原文算法完成。**

## 7. 复用策略与不可变身份

| 资产 | 复用规则 |
|---|---|
| Claude 一次性选集 | 相同冻结池、K、模型无关输入下按领域一次，跨目标模型复用 |
| Superfiltering | 固定代理模型、输入视图、长度策略、K 时复用 |
| Length | 目标 tokenizer 身份一致才复用 |
| LESS/NICE | 目标模型、warmup、开发目标相关，不跨模型复用梯度 |
| UDS | 不能预产静态选集 |
| AutoSelection | 候选训练/反馈依赖目标模型，不跨模型复用 |
| 标签/来源/去重 | 身份和版本一致时共享 |

实现：`reuse.selection_identity` 把 pool、排序后的候选 ID、quota、method、algorithm、scorer、
tokenizer hashes、template hash 与 extra 全部纳入 hash；`verify_selection_reuse` 任一字段不同即拒绝。
CLI `select` 已发布 immutable artifact；`workflow` 训练前调用 `verify_training_job`；其余方法接入未完成。


## 8. 本轮实际检查

检查脚本：`runs/check_exp002_alignment.py`（临时，已保留在 ignored `runs/`）。

| 检查 | 结果 |
|---|---|
| 新版 prompt loader 读取 `tasks_config/task_ids`、lock hash | 通过 |
| V1 显式技能解析、未知技能拒绝、无技能全目录回退 | 通过 |
| `trak` 缺失时阻断、`torch_rademacher` 命名变体 | 通过 |
| AutoSelection 无 controller proposer 拒绝 | 通过 |
| selection identity 同身份复用、quota/tokenizer/pool 变化拒绝 | 通过 |
| UDS 真实 step：候选前向、2/4 选中、选中梯度、token 计数 | 通过 |
| baseline 配置 `mc_by_domain`、LESS projector=trak | 通过 |

未运行：真实 trak 数值对照、HF Trainer/FSDP2、真实 NICE rollouts、真实 AutoSelection controller/API、
GPU、Docker、正式训练。共同训练/测评链截断问题未定位，未据此调整任何选数算法。

## 9. 2026-11-27 实现补齐

| 项目 | 实现入口 | 检查证据 | 剩余阻断 |
|---|---|---|---|
| V1 三轮流程 | `experiments/ordinary/v1_experiment.py`、`v1_factory.py` | CPU fixture：m0→m1→m2→m3，程序 hash 不变，预算拆分，刷新 2 次且只含冻结技能，曝光无重复，resume 不重训；trainer 适配用 MockBackend 验证 | 真实 ExecutionContext/FocusedRefreshService 资产与 GPU 未运行 |
| V1 无接受/回退 | 同上 | state `acceptance=not_applied_v1_carries_model_forward`；无 accept 调用 | V0/V3 接受机制未改 |
| NICE MC=20 | 配置 + `collect_nice_taco.py` | `mc_by_domain` 全 20；脚本默认 20，非 20 拒绝；`num_return_sequences=args.mc` | 真实 rollouts/checker 未运行 |
| AutoSelection 正式结构 | `autoselection/{controller,runner,openai_controller,broker,broker_entry}.py`、CLI `run-autoselection` | 录制 controller + synthetic evaluator：3 次评价、exact-K 发布、resume 不重复；openai adapter 缺凭据即阻断；broker 每次从 M0 | 真实 endpoint/API、SAE、候选 SFT/dev 未运行；原算法差异见专项文档 |
| 选集发布与消费 | `selection_artifact.py`、`cli.py`、`integration.py`、`workflow.py` | CLI length/auto 产出 artifact；make-plan 携带 identity；workflow 训练前校验；错误 quota/顺序拒绝 | 其余方法真实 plan 未跑 |

AutoSelection 端到端使用测试替身，结果标记 `synthetic=True`，不是真实算法效果。

