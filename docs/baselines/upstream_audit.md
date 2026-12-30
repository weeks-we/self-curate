# 上游审计（2026-11-22）

本文件记录本次实际读取的上游源码，以及哪些结论有源码依据、哪些仍是待核对项。
哈希锁定见 `upstream.lock.json`；该文件只记录 URL/commit/文件哈希/许可证探测结果，
**没有**把上游代码 vendor 进仓库。

## 阅读方式

- 通过 `raw.githubusercontent.com` 在锁定 commit 上读取单文件，不做 `main` 跟随。
- 每条迁移结论都必须能指回具体文件与函数；指不回的写在“未核对”里。
- 本文不声称上游论文的全部实验设置都被复现。

## Superfiltering

| 事实 | 来源 | 用法 |
|---|---|---|
| `ppl_A_direct` 是“只有答案”的整段困惑度；`ppl_A_condition` 是把答案之前的位置 mask 成 -100 的条件困惑度 | `code_ifd/data_analysis.py`（`get_perplexity_and_embedding_whole_text` / `..._part_text`） | `superfiltering/scorer.py` 逐样本、无 padding 复现 |
| `ifd_ppl = ppl_A_condition / ppl_A_direct`，除零时置 0 | `code_ifd/put_analysis_to_data.py` | `ifd.py: ifd_from_losses` |
| 先保留 `ifd_ppl < filter_threash`（默认 1），再按 IFD 降序取前 `sample_num`；NaN 不满足 `<` 因而被排除 | `code_ifd/select_data.py` | 阈值与排序在 `adapter.py` 中固定 |
| K 被写死为 `int(52002*sample_rate)` | 同上 | 迁移为公共 pool 的绝对 K（deviation `superfiltering.absolute_k`） |

未在本轮核对：`code_diversity_fla/` 的 Diversity 变体（不实现、不混称）。

## LESS

| 事实 | 来源 | 用法 |
|---|---|---|
| 特征为 `u = (β1·m + (1-β1)·g) / sqrt(β2·v + (1-β2)·g² + eps)`，β1=0.9、β2=0.999、eps=1e-8；**无 bias correction** | `less/data_selection/collect_grad_reps.py: obtain_gradients_with_adam` | `adam_features.adam_direction`，CPU 逐项对照 |
| `m,v` 来自 warmup checkpoint 的 optimizer state，且在候选批次之间不更新（函数返回新值但不回写） | 同上 + `prepare_optimizer_state` | 每次候选都从同一 checkpoint 矩出发 |
| 投影后按行 L2 normalize；`all_orig.pt` 实际是归一化后的特征 | `merge_and_normalize_info` | `project_and_normalize` |
| 投影：trak `BasicProjector`，`ProjectionType.rademacher`、seed 0、block_size 128 | `collect_grad_reps.py` | 稠密 Rademacher 复现，记为 deviation（CUDA fast-JL 未使用） |
| 打分：train·valᵀ，checkpoint 权重归一化到和为 1，按 `(N, n_subtasks, -1)` 求均值再取组间最大值 | `less/data_selection/matching.py` | `matching.aggregate(aggregation="mean_then_max")` |
| checkpoint 权重 = **每个 epoch 的平均学习率**，示例 `1.6877e-05 1.2859e-05 7.7030e-06 2.5616e-06` | `run/unnormalized_grad/matching.sh`（`CHECKPOINT_WEIGHTS` 行注释 `# average lr of the epoch`） | `less/weights.py: weights_from_average_lr`，再按 `matching.py` 归一化 |
| 该示例传的是 `all_unormaize.pt`（未归一化），而 `get_info` 默认目录解析到 `all_orig.pt`（已归一化） | 同上 + `merge_and_normalize_info` | 归一化做成显式开关 `feature_normalization`，两种都记录在 receipt |
| `N_SUBTASKS` 写死 mmlu/bbh/tydiqa | `matching.py` | 由显式 group manifest 替代，禁止字符串顺序拼路径 |

未在本轮核对：最终论文版是否与仓库的 adam 语义一致；warmup 的 checkpoint 数与
学习率权重的官方取值。当前实现要求权重由配置显式给出，或由 `epoch_average_lr`
规则从每 epoch 平均学习率算出；不做“示例数字”硬拷贝。

## NICE

| 事实 | 来源 | 用法 |
|---|---|---|
| 采样 MC 条回答并追加参考答案，最后 `pop` 掉参考答案；vanilla 不使用参考答案 | `nice/data_selection/collect_grad_reps.py: obtain_policy_gradients` | `RolloutBatch` 显式区分采样与参考答案 |
| 每条样本：`loss(mean NLL) × 回答 token 数 × reward`，`do_normalize=True` 时不乘 token 数 | 同上 | `build_policy_gradient` 的 `weight = reward × (tokens or 1)` |
| `rejection` 跳过 `reward ≤ 0`；`hard_rejection` 跳过 `reward ≤ true_reward − 1e-5`；有保留样本时除以正样本数 | 同上 | 分支显式实现并单测 |
| `topk_*` 先取 reward 前 10，再做 rejection | 同上 | `TOPK=10` |
| 无保留样本且 `worst_case_protect` 时用参考答案梯度乘其 reward；否则零梯度 | 同上 | `fallback_used` 记录 |
| 开发端梯度是 `Σ R·∇(−log p)`，匹配用正点积，没有额外负号 | 同上 + `matching_nice.py` | `sign_convention` 写入 selection provenance |
| `nan_to_num(0)` 后再 reshape/mean/max | `matching_nice.py` | `aggregate(nan_to_num=True)`（LESS 不做这一步） |
| `N_SUBTASKS={"hh_rlhf":1,"tldr":1,"alpaca":5,"codex":10}` 写死 | 同上 | 由领域 group manifest 替代 |

未在本轮核对：论文附录与仓库脚本对 HumanEval 的 MC=500 与示例 20 的差异；本轮保留
`mc_samples` 为显式配置并同时报告“迁移预算”命名。

## UDS

| 事实 | 来源 | 用法 |
|---|---|---|
| `utility = sum(svdvals(logits))`（T×V 的核范数） | `UDSamplingTrainer.py: compute_top_index` | `scoring.nuclear_norm` |
| `diversity = mean_q ||z − q||₂`，队列空时为 0 | `compute_diversity_scores` | `queue.mean_distance` |
| `score = utility + alpha × diversity`，`topk(K_base, largest=True, sorted=False)` | 同上 | `combined_scores` + 按 (score, index) 稳定排序 |
| 队列只写入**被选中**样本的投影表示，FIFO 环绕 | `compute_top_index` + `update_repr_queue` | `ReprQueue.push(projected[selected])` |
| FastJL：`d2`/`idx2` 作用于 vocab 维，`d1`/`idx1` 作用于时间维，`scale_r=√V/√r2`、`scale_l=√T/√r1` | `FastJLProjector` | `scoring.FastJLProjector` 逐项复现 |
| 构造器调用为 `FastJLProjector(T=max_seq_len, V=vocab, r1=projection_dim2, r2=projection_dim1)`，输出展平为 `dim2×dim1` | `__init__` | 记录 `r1/r2` 与展平维数，不按参数名猜 |
| `seq_len < max_seq_len` 时右侧补零；`>` 时原实现会因广播失败 | `compute_diversity_scores` | 补零保持评分不变；超长显式拒绝 |

未在本轮核对：`k_base` 的 float 注解（实现按要求校验为 int）；多卡/Accelerate 的
梯度累积缩放；`model.config.vocab_size` 在嵌套 `text_config` 下的取值（迁移版要求
显式传入真实 vocab 并与 logits 校验）。

## AutoSelection

| 事实 | 来源 | 用法 |
|---|---|---|
| 冷启动两个种子：空 recipe 与 `semantic_dedup(minhash, 0.85)` | `src/recipe_sandbox/search/budgeted_search.py: search` | 同序执行 |
| 每轮由 controller 基于当前 best 提议一个 recipe，跑 pipeline → 评估 → 更新 best | 同上 | `BudgetedRecipeSearch.run` |
| 0 样本候选跳过昂贵评估并记 score 0，不消耗 evaluation 计数 | 同上 | 无效候选单列、不占评估预算但计入无效率 |
| 预算 `max_evaluations`，`utility` 带成本项 | 同上 | `utility = dev − cost_weight × cumulative_cost`（默认权重 0） |
| 算子目录 v4（truncate_samples / mona_filter / ifd_filter / varentropy / dedup / union …），参数范围与默认值 | `examples/recipes/operator_catalog.yaml` | `autoselection/recipe.py` 的子集目录，名称与范围一致 |

未在本轮核对：`runs/run_mcts_e2e.sh` 的实际调用图与“mcts”命名是否仍对应活跃算法；
`surrogate/model.py`、`feedback/state_vector.py` 的内部维度（因此本实现不声称复现
论文 18 维状态向量，见 `deviations.md`）。仓库示例 `MAX_EVALUATIONS=15` 保留为
`native_reference` 配置，迁移配置用 B=3 并单独命名。

## Claude Code

无公开源码快照。锁定的是运行时事实：`claude --version`、`--help` 实际支持的参数、
返回 JSON 中的真实 model 字段。`launcher.py` 只使用参数向量（无 shell），凭据只从
环境读取，最终测试目录在启动前被检查并拒绝。

## 本轮明确未做

- 没有下载任何上游代码到仓库；没有 vendor `third_party/`。
- 没有运行 GPU、容器、真实 TACO 判分、SAE 训练、付费 API。
- 没有核对论文 PDF 与仓库之间的全部数值差异；`paper_repo_alignment.md` 只写已读部分。

## 第二轮补齐（2026-11-23）

- `upstream.lock.json` 升级为 v2：GitHub tree API 的 git blob sha（sha1 对象 id）+ size，
  27 个文件全部命中；LICENSE blob 一并记录。sha256 仍可用 `lock --fetch-content` 补。
- 新读 `less/scripts/data_selection/matching.sh` 与 `run/unnormalized_grad/matching.sh`：
  checkpoint 权重是**每个 epoch 的平均学习率**（示例值已写入 `less/weights.py` 文档），
  由 `matching.py` 再归一化；官方示例使用未归一化梯度，因此归一化做成显式开关。
- 补齐 `canonical.py`（canonical 记录/manifest/verifier 覆盖）、`evaluation.py`
  （既有 checker 可用性 + 统一评测协议）、`training.py`（M0 lineage + job 校验）、
  `costs.py`（冷/热/final 三视图）、`sae.py`（身份校验）、`claude_code/workspace.py`
  （工作目录物化与测试不可见）、`uds/planning.py`（有效 batch 与 logits 容量预检）。
- `Ledger` 增加独占写者锁与 `cache_hit`；`select` 在锁内完成并输出成本报告。
- CPU 检查从 36 项增加到 48 项，全部通过；明细见 `docs/baselines/smoke_results.md` 与
  `docs/baselines/gap_audit.md`。


## 2026-12-25 corrections found by re-reading pinned upstream

- NICE `obtain_policy_gradients` divides accumulated gradients after rejection by `sum(score > rejection_score)` = number of retained rollouts, not by strictly-positive reward count; fixed in `reward_gradient.py` for hard/topk rejection cases where retained rewards can be zero/negative. Sign-check recomputation now accumulates gradients before projecting and row-normalizing once, matching the collector; per-rollout normalization was a different estimator.
- Superfiltering upstream catches per-record analysis failures; our adapter now records those rows as invalid with explicit reasons (`over_proxy_window`, `empty_target_span`, `empty_answer`, `non_finite`) rather than aborting the whole run.
- UDS upstream computes `svdvals` and FastJL on tensors; our previous trainer forced all logits to CPU float64 numpy. Added a torch tensor path with the same seeded masks/order and CPU/numpy parity checks; trainer also records candidate manifest indices and strips non-model keys.
- transformers v5.22.0 `Trainer._save_checkpoint(self, model, trial)` has no `metrics` parameter; callbacks must not forward an extra metrics argument. Both UDS and LESS save overrides now forward only accepted args and preserve parent exceptions.
- LESS upstream example script parameters (dropout 0.1, LR 2e-5, max length 2048, seed 0, batch32, warmup_ratio 0.03) differ from the user-confirmed short-test warmup (LR 5e-6, max 8192, seed 42, micro1/accum8); these are recorded deviations, not silently changed.
