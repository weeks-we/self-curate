# AutoSelection 原算法逐项差异（2026-11-27）

锁定：`w253/AutoSelection@28be1ff…`，主入口 `runs/run_mcts_e2e.sh` / `runs/run_mcts_e2e_engine.py`，
算法包 `src/recipe_sandbox/`。下表区分“同”“迁移差异”“未实现”。**测试替身端到端通过只证明调用链，
不证明原算法已复现。**

| # | 项目 | 官方实现 | 本项目 | 差异/状态 |
|---|---|---|---|---|
| 1 | 固定池物化 | canonical schema、稳定 ID、缓存任务/数据/模型信号 | `PoolView` + canonical record；复用固定池 | 同（数据 schema 不同） |
| 2 | 算子空间 | 上游完整 registry | `build_default_operator_registry` 直接使用；资产/特征缺失时算子返回空或阻断 | 同（资产仍缺） |
| 3 | SAE/必需特征 | 上游 SAE/MONA/state | `MonaStateAdapter` + `SparseFeatureCache`；`sae_topk` 接入状态 | 适配已接；真实 SAE 资产未跑 |
| 4 | 状态表示 | 上游 `DataStateComputer`（7 scalars + per-task） | 直接使用上游状态计算 | 同（fixture 验证） |
| 5 | warmup probe | `generate_lhs_seeds` staged LHS | 直接调用上游 `MCTSSearchLoop._run_warmup_phase` | 同 |
| 6 | 提案 | 上游 `ActionLLMGenerator` | `agents_factory` 官方构造器；本地假 HTTP 验证 | 真实 endpoint 未配 |
| 7 | 反馈 | 完整 SFT→dev→历史 | `BrokerEvaluator` + `OrdinaryCandidateBroker` + `FrozenDevEvaluator`；按 benchmark 名称、task-file sha 和 final identity 拒绝 | 项目基础评估契约已接；真实 broker 未运行 |
| 8 | 排序 | 上游 `ANOVARegressor` UCB | 直接使用上游 `MCTSSearchLoop`/`ANOVARegressor` | 同（数据 pass-through） |
| 9 | 重启 | 上游 stagnation/reseed | 直接使用上游 `MCTSSearchLoop` | 同 |
| 10 | 预算 | `MAX_EVALUATIONS=15` 完整 SFT 评价 | 同：上游 `completed_evaluations` | 同 |
| 11 | exact-K | 上游保留可变规模 | 最终 exact-K 截断 | **迁移差异**：`AutoSelection-K` |
| 12 | 候选训练 | 每次从 M0 独立训练，不串联 | `OrdinaryCandidateBroker` 每次新输出目录，`backend.train` 从 M0 | 结构同；真实重置未验证 |
| 13 | 历史/恢复 | JSONL search log + resume | `search-state.json` + `prior_history` 恢复；progress hook | 同结构；未做真实中断测试 |
| 14 | 最终发布 | 最优 recipe + 选集 | `selection_artifact` 不可变发布 + identity | 新增项目约束 |
| 15 | controller 身份 | OpenAI-compatible，`LLM_MODEL`/`THINKING_MODEL`，默认 `gpt-4o-mini` | exact model ID 必填；HTTP adapter 读 env | 同；真实 endpoint 未配 |
| 16 | 全池付费标注 | 无：本地 SAE/IFD/缓存 | 同；controller 只读摘要 | 同 |

## 未完成/不能声称的部分

- 上游主循环 `MCTSSearchLoop`、`generate_lhs_seeds`、`ANOVARegressor`、`DataStateComputer`、
  `build_default_operator_registry` 已直接调用；算子/状态是上游实现。
- 上游三个 LLM agent 由 `agents_factory` 官方构造；真实 endpoint/凭据未配置。
- SAE/MONA 适配器已实现；真实模型/SAE/target-vector 资产未运行。
- 本地端到端使用假 HTTP + synthetic evaluator，结果 `synthetic=True`。
- 真实候选 SFT/dev 与完整 LoRA/vLLM engine 未跑；不能声称论文数值复现。
