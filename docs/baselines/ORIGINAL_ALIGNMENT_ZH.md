# LESS / NICE / UDS 原文对齐与迁移差异

2026-11-25。范围：EXP002 baseline。原则：逐项对照论文和锁定官方 commit；不改名为“完全一致”，
实现差异单列。锁定版本见 `upstream.lock.json`：

- LESS `princeton-nlp/LESS@8abf9628…`
- NICE `JTWang2000/NICE@9516c140…`
- UDS `gfyddha/UDS@ca7fd019…`

## 1. LESS

| 项目 | 官方实现 | 本项目 | 证据 |
|---|---|---|---|
| warmup | 5% 数据；4 个 epoch checkpoint（105/211/317/420） | 同：`warmup_fraction=0.05`，`warmup_epochs=4`；checkpoint 列表待现场确定 | `less/scripts/train/warmup_lora_train.sh`；`running` 类脚本 |
| checkpoint | 全部 4 个一起匹配，不是只用最后一个 | 收集 `checkpoint-*` 全部；缺 optimizer state 时拒绝 | `run/unnormalized_grad/matching.sh` |
| 训练梯度 | `gradient_type=adam`：用 warmup 一阶/二阶矩做一次 Adam 方向更新 | 同：`flatten_direction`，beta1 0.9 / beta2 0.999 / eps 1e-8；缺矩拒绝 | `collect_grad_reps.py: obtain_gradients_with_adam` |
| 开发梯度 | 官方 README/脚本：validation 用 SGD 梯度 | `--dev-gradient-type sgd`（默认）；训练端 adam 独立 | `less/README.md`；`get_eval_lora_grads.sh` |
| 投影 | trak `BasicProjector`/`CudaProjector`，`ProjectionType.rademacher`，seed 0，block 128，dim 8192 | 默认 `trak` 薄适配；`fast_jl` 不可用时用 trak 自身 `BasicProjector`；自写 dense 仅作显式 `torch_rademacher` 变体 | `collect_grad_reps.py: get_trak_projector/collect_grads` |
| 归一化 | 同时产出 `all_orig.pt`（行 L2）与 `all_unormalize.pt`；标准 `matching.sh` 读目录→`all_orig.pt`，unnormalized 脚本显式读未归一化 | 默认 `normalized`；`unnormalized` 为显式变体并记录 | `merge_and_normalize_info`；`run/unnormalized_grad/matching.sh` |
| 权重 | 每个 epoch 的平均学习率，匹配前归一化到 1 | 同：`epoch_average_lr`，原始值保留 | `matching.sh`: `CHECKPOINT_WEIGHTS="1.6877e-05 …"` |
| 聚合 | influence = train @ dev.T；按 (N, n_subtasks, -1) 组内 mean、组间 max | 同；组由 manifest 给出 | `less/data_selection/matching.py` |

迁移差异：

1. `fast_jl` 的 CUDA 稀疏核未构建；dense PyTorch 实现不声称与 `CudaProjector` 数值逐位一致。
2. 参数空间是本项目的 warmup LoRA adapter；上游示例同样用 LoRA，但层名/精度/模板不同。
3. `N_SUBTASKS` 常量由显式 group manifest 替代。
4. checkpoint 数量、平均学习率由本项目 warmup 运行决定；未跑 warmup 前保持待定。
5. 数据、模板、max_length 迁移见 `paper_repo_alignment.md`。

## 2. NICE

| 项目 | 官方实现 | 本项目 | 证据 |
|---|---|---|---|
| rollout 数 | `collect_grad_reps.py` 默认 `mc=20`；`policy_codex` 分支固定 `mc=500` | coding=500（codex 分支），math/IF=20（仓库默认 + 本项目可验证奖励，标注 adapted）；不再无限期待定 | `collect_grad_reps.py`；`running_commands.sh` |
| 奖励梯度 | 每个 rollout：`loss = mean NLL`；`do_normalize=False` 时乘 answer token 数，再乘 reward，累加 | 同；`reward_gradient.py` / `collector.py` | `obtain_policy_gradients` |
| 候选梯度 | 训练候选特征 = warmup checkpoint 的 Adam 方向梯度，投影 | 同；`gradient_type=adam` | `collect_grad_reps.py` |
| checkpoint | 4 个 warmup checkpoint，权重=epoch 平均学习率并归一化 | 收集全部 warmup checkpoint；权重规则同 LESS | `running_commands.sh`；`matching_nice.py` |
| 投影 | trak Rademacher 8192，seed 0，block 128 | `trak` 薄适配；缺 trak 时阻断，自写 dense 仅作显式变体 | `collect_grad_reps.py` |
| 归一化 | 匹配读 `all_orig.pt`，即行 L2 归一化 | `row_l2` | `merge_and_normalize_info`；`matching_nice.py` |
| 聚合 | 加权 influence → `nan_to_num(0)` → 组内 mean、组间 max | 同 | `matching_nice.py` |

迁移差异：

- **不再继承 EXP001 的单 checkpoint / CountSketch 方案**：baseline 默认收集全部 warmup
  checkpoint，默认 `trak` 投影；自写 dense 与 CountSketch 只能作为显式命名变体。
- reward 用本项目 TACO/数学/IF checker；题源和模板不同。coding 用 codex 分支 MC=500，
  math/IF 用仓库默认 MC=20 + 可验证奖励，标注 adapted。
- checkpoint 列表、`do_normalize`、policy 变体必须写入 receipt。
- 未做小步符号诊断前，结果不能称为“复现成功”。

## 3. UDS

| 项目 | 官方实现 | 本项目 | 证据 |
|---|---|---|---|
| 在线评分 | 当前模型 no-grad 前向 logits；utility=核范数；队列平均 L2 距离；`score = u + alpha*d` | 同；`uds/scoring.py` | `UDSamplingTrainer.py` |
| 投影 | 双线性 SRFT，`d1=128`（词表）、`d2=8`（序列） | 同；固定 seed 并写 resume state | `UDSamplingTrainer.py` |
| 队列 | FIFO 1024，只写被选中样本；空队列距离为 0 | 同；每 rank 独立 `uds-state-rank<rank>.json` | `UDSamplingTrainer.py` |
| 选样/更新 | 每个候选 microbatch 选 top-k；只对选中样本 backward | 同；`k_base`/`selected_per_microbatch` | `finetune.py`/trainer |
| 更新 batch | 脚本 batch 128、micro 8、`k_base=1`；由 accumulation 组成更新 batch | 强制 `world × selected × accum = 配置 global batch`，不静默改 batch | `scripts/run_mmlu.sh`；`planning.py` |
| 停止协议 | `num_epochs=1`；无 token 预算；`start_sampling_step=0` | 默认按 epoch 停止；token 预算改为可选，只记账不门禁 | `scripts/run_mmlu.sh` |
| 超参 | queue 1024、128/8、alpha 1.5e-3（类默认 2.5e-3）、LoRA r8/a16、LR 1.5e-4、cutoff 512、seed 21 | 机制沿用；训练超参按本项目公共协议；alpha 默认 1.5e-3 | `scripts/run_mmlu.sh` |

迁移差异：

1. 我们的 `k` 必须与 global batch 对齐；上游 `k_base` 是每个候选 microbatch 的选样数，
   两者语义不同，receipt 必须写清。
2. 每 rank 队列与随机状态单独保存；上游没有多 rank 状态协议。
3. 长序列 SVD 显式拒绝，不做未验证近似；候选 logits 显存先预检。
4. token 预算不再是方法要求；只有用户显式给出预算时才启用停止门禁。
5. 评估节点使用项目的 progress/epoch 节点命名，这是运行契约，不是上游概念。

## 4. Random-recipe

2026-11-25 移除：不在 `methods.enabled`、正式矩阵、预算表；独立实现删除。
历史记录保留（曾实现、曾作为随机搜索对照），不改写为“从未实现”。
其复用的 `BudgetedRecipeSearch`/`RandomProposer` 属于 AutoSelection 公共代码，保留。
