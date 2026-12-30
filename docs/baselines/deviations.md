# 迁移差异（deviations）

代码在 receipt 的 `deviations` 字段里写下列 ID；`deviations.json` 逐条保存。
`changes_algorithm=true` 表示必须用独立名字进表，不能与“原版”混写。

## 逐条

| ID | 方法 | 改变算法? | 内容 | 表格名字 |
|---|---|---|---|---|
| `superfiltering.absolute_k` | Superfiltering | 否 | 用公共 pool 的绝对 K 替换 `int(52002*sample_rate)` | `Superfiltering` |
| `superfiltering.pool_user_prompt` | Superfiltering | 是（输入视图） | 评分用学生真实 user 内容，不用 Alpaca `instruction\ninput\n` 模板；弱模型与强模型的输入视图因此一致 | `Superfiltering`（记录） |
| `superfiltering.direct_span_full_answer` | Superfiltering | 是（长文本处理） | 直接分支按完整答案评分；上游在 `max_length-instruct_len+1` 处会截掉答案尾部。`upstream_window` 可还原该窗口。因果 shift 使无条件分支天然少 1 个 token；两分支 token 数差 > `max_token_count_delta`（默认 1）才判 invalid，不硬算比值 | `Superfiltering`（记录） |
| `superfiltering.proxy_window_truncation` | Superfiltering | 是（长文本处理） | 实际发生了代理窗口截断；记录被截断的样本数，结果按变体报告 | `Superfiltering-trunc` |
| `less.absolute_k` | LESS | 否 | 绝对 K | `LESS` |
| `less.gradient_type_<sgd|sign>` | LESS | 是 | 非 adam 梯度只在显式变体中使用，且必须另有名字 | `LESS-<gradient_type>` |
| `less.aggregation_<x>` | LESS | 是 | 非 `mean_then_max` 的组聚合 | `LESS-<aggregation>` |
| `less.dense_rademacher_projection` | LESS | 是（数值路径） | 用稠密 ±1 投影代替 trak CUDA fast-JL；同一 seed 下确定性可复现，但不保证与 fast-JL 数值一致 | `LESS`（记录） |
| `less.weight_rule_epoch_average_lr` | LESS | 否（官方规则） | 权重由每个 epoch 的平均学习率归一化得到（上游 `run/unnormalized_grad/matching.sh` 注释）；原始值保存在 artifact | `LESS` |
| `less.feature_normalization_unnormalized` | LESS | 是（数值路径） | 上游示例使用未归一化梯度 `all_unormaize.pt`；本实现默认归一化，未归一化必须显式声明 | `LESS-unnorm` |
| `nice.absolute_k` | NICE | 否 | 绝对 K | `NICE` |
| `nice.policy_<variant>` | NICE | 是（分支） | 实际使用的 rejection/topk 分支，必须与配置一致 | `NICE-<variant>` |
| `nice.mc_<n>_transferred_budget` | NICE | 是（预算） | MC 数是迁移预算，不是原任务设置（例如 HumanEval 500） | `NICE-mc<n>` |
| `nice.sign_check_pending` | NICE | 否（阻断） | 未完成小步符号诊断前，结果不能作为“复现成功” | 不填表 |
| `full.budget_exception` | Full | 否 | Full 训练整个池，预算高于 10% 子集 | `Full` |
| `ppl_static.single_shot_max_nll` | Max-NLL | 是（定义） | 一次性 NLL 排序，不是在线每步 MaxLoss | `Max-NLL (extension)` |
| `autoselection.exact_k_terminal_cap` | AutoSelection | 是（约束） | 最终子集必须恰好 K；上游保留可变保留规模 | `AutoSelection-K` |
| `autoselection.subset_catalog` | AutoSelection | 是（空间） | 只用本仓库可计算的算子；MONA/SAE/semdedup 明确不可用 | `AutoSelection-K` |
| `autoselection.no_paper_18d_state_vector` | AutoSelection | 是（特征） | 状态向量是本文档定义的命名特征，不冒充论文 18 维向量 | `AutoSelection-K` |
| `autoselection.evaluations_<n>` | AutoSelection | 是（预算） | B=3/5/15；B=3 不叫“完整原设” | `AutoSelection-K-B<n>` |
| `autoselection.search_modified` | AutoSelection | 是（搜索） | 关闭 `preserve_original_search` 时必须另起名字 | `AutoSelection-K-modified` |
| `autoselection.invalid_candidates_reported` | AutoSelection | 否 | 无效候选（<K 等）单列，不随机补齐、不占完整评估次数 | `AutoSelection-K` |
| `random_recipe.exact_k_terminal_cap` | Random recipe | 是（控制组定义） | **2026-11-25 移出 EXP002，实现已删除**；历史 ID 保留 | — |
| `random_recipe.subset_catalog` | Random recipe | 是 | 同上；历史保留 | — |
| `random_recipe.evaluations_<n>` | Random recipe | 是（预算） | 同上；历史保留 | — |

## 预算与范围（2026-11-25）

- 搜索预算逐方法按其原论文/锁定实现记录，不统一填 3 或 15；证据见
  [SEARCH_BUDGETS_ZH.md](SEARCH_BUDGETS_ZH.md)。`autoselection.evaluations_15` 是上游
  `MAX_EVALUATIONS=15` 的原设，B=3/5 只是另命名的预算曲线。
- 未决预算保持 `pending`：每领域选数比例、每轮/最终 epoch（待 EXP001）、NICE MC
  （待 reward 稀疏度诊断）、Claude Code 的完整评价次数。
- UDS 没有固定子集：receipt 必须写 `trained_unique_ids`、重复曝光和 optimizer steps；
  原协议按 epoch 停止，token 预算不强制，也不参考 Ours 单轮/三轮。
- LESS/NICE 默认使用 trak Rademacher dense 投影；CountSketch 只能作为显式命名变体。
- Random-dynamic、Fixed-policy-refresh、Frozen-controller 已移出 EXP002 待跑范围；
  Random-recipe 已移除且独立实现删除。适配器/历史回执保留，不占位打分。
- Full/Random-static 复用 EXP001 已验证回执，不重训；未覆盖模型写 `not_run`。

## 结构性差异（不按方法逐条写，但必须报告）

1. **公共 SFT**：LoRA/全参、LR、有效更新 batch、max_length 全部来自项目配置；
   本包不复制论文超参。`native_reference` 配置把上游参考值放在
   `training.method_overrides`，只用于实现验证。
2. **池单位**：K 以 canonical training record 计，不以题数计；TACO 一题一条确定性
   参考答案，因此题=记录。
3. **Group**：LESS/NICE 的 `N_SUBTASKS` 常量被显式 group manifest 替代；默认每领域
   一个组（开发题均值），多组时 `mean_then_max`。
4. **UDS 投影种子**：上游用全局 torch RNG 未显式播种；本实现用显式 seed 并写入
   resume state，否则无法重放。
5. **UDS 何时入队**：与上游一致，只写被选中的投影表示；但选出集合内部按
   `(score,index)` 稳定排序，`sorted=False` 的任意顺序不再影响重放。
6. **NICE MC**：所有 MC 数都带 `mc_<n>_transferred_budget`；不把 20 当论文设置。
7. **AutoSelection 控制器**：mock 局部编辑/随机提议只做流程与状态机验证；LLM 控制
   器需要 endpoint 与预算，未配置即阻断。
8. **Claude Code**：CLI 版本/模型 ID 在运行时记录；`--max-budget-usd` 是客户端估算，
   最终费用以外部 ledger 为准。mock controller 不算真实 agent 实验。
9. **输出格式**：交接文档写 `scores.parquet`；本实现写 `scores.jsonl`（扁平
   `sample_id/value/valid/reason/provenance`），避免给 baseline 子包强加 pyarrow。
   需要 parquet 时由外部脚本转换，不改变语义。

## 不保留的“近似”

- 不使用 loss 排序冒充梯度匹配。
- 不使用 hidden-state cosine 冒充 MONA/SAE。
- 不使用字符长度冒充 token 长度。
- 不使用 logits 均值冒充核范数。
- 不把参考答案梯度混入 NICE 目标。


## GIP+SC (gip_sc, 2026-12-15)

- `gip_sc.input_view.paper_v1`: fixed target-model-independent role serialization; IF Alpaca instruction/context/response semantics with canonical history preserved; Coding canonical problem+starter context+reference solution; Math question-only default (answer excluded; paper did not specify, independent `math_question_solution_v1` includes answer).
- `gip_sc.pooling`: ModernBERT eval/inference_mode last_hidden_state masked mean over tokenizer attention mask (including tokenizer default special tokens), L2 per-row normalize, FP32 stored vectors, FP64 residual/scan accumulation.
- `gip_sc.max_length`: uses actual encoder/tokenizer support (not paper pretraining 512); overlong rejects with ID/length/stats; explicit `length_weighted_v1` is a separately identified variant, never auto switched.
- `gip_sc.static_k`: uses public `data.selection_ratio` floor rule (EXP002 default 0.1); different K reuses vectors and publishes a separate selection artifact.
- Algorithm itself is paper Algorithm 1 Eq.9 at lambda=1; no top-score sort, no clipping, no orthogonal refit, no renormalization, no random backfill, no implicit approximation.
