# AutoSelection 调用图（已核对部分）

上游入口文件名叫 `run_mcts_e2e.sh`，但“mcts”是历史命名，不能据此认定当前活跃算法
就是标准 MCTS。本文件只写本轮**实际读到**的路径，其余标为未核对。

## 已读

```
examples/recipes/operator_catalog.yaml      # v4 目录：算子/参数/范围/默认值
runs/run_mcts_e2e.sh                        # 环境变量入口（BASE_MODEL / SAE_PATH / RAW_TRAIN_DATA /
                                            #  LLM_MODEL / THINKING_MODEL / OPENAI_BASE_URL / OPENAI_API_KEY /
                                            #  MAX_EVALUATIONS / NUM_EPOCHS）
src/recipe_sandbox/search/budgeted_search.py
    BudgetedRecipeSearch.search()
      1) _evaluate_candidate(seed_baseline)            # 空 steps
      2) _evaluate_candidate(seed_clean_dedup)         # semantic_dedup(minhash, 0.85)
      3) while _has_evaluation_budget_remaining():
             best = _get_best()                        # max(score)
             next_recipe = action_generator.propose_next_recipe(best, ...)
             candidate = _evaluate_candidate(next_recipe)
             if candidate.utility > best.utility: best = candidate
      4) return best
    _evaluate_candidate():
      pipeline = recipe_executor.run(recipe)           # 产出 ids + step traces + final state
      if output_samples == 0: score=0, 不做 LoRA 评估（不消耗 evaluation 计数）
      eval = evaluator.evaluate(dataset_path, recipe_name, state_vector)
      utility = compute_utility(dev_score, search_cost, train_cost, config)
```

## 本项目的对应实现

```
autoselection/recipe.py          OPERATOR_CATALOG（子集）+ validate_recipe + encode_recipe
autoselection/operators.py       execute(): 顺序过滤/去重/截断/union，产出 ids + named state
autoselection/quota_adapter.py   exact-K 终端截断（<K 直接 infeasible）
autoselection/search.py          BudgetedRecipeSearch.run(): 种子 → 提议 → materialize
                                 → quota → state → ranker(GP/UCB) → 评估 → incumbent → reseed
autoselection/surrogate.py       RBF GP，Cholesky 求解，UCB 排序
autoselection/bridge.py          prepare()=搜索，score()=成员表，select()=固定 ID
autoselection/evaluator_bridge.py MockEvaluator（synthetic）/ BrokerEvaluator（M0 重置+账本）
```

## 与上游的路径差异

| 上游 | 本项目 | 原因 |
|---|---|---|
| `RecipeExecutor` + `RecipeDataBus` | `operators.execute`（纯函数） | 只支持已实现算子，避免把 MONA 填零 |
| `ActionLLMGenerator`（外部 LLM） | `LocalEditProposer` / `RandomProposer` / 注入的 controller | 无 API 时不伪造 agent；mock 明确标记 |
| `RecipeConfig`（yaml/pydantic） | `dataclass Recipe/RecipeStep` + 严格校验 | 与项目 JSON 风格一致，无 pydantic 依赖 |
| 18 维 `state_vector` | 命名特征 + 固定顺序数值向量 | 未核对上游维度，不冒充 |
| `lora_evaluator` | `BrokerEvaluator` 调用项目候选 SFT | 复用既有训练/评测，不新起后端 |
| 成本感知 utility | `dev − w·cost`，默认 w=0 | 没有真实 GPU 成本时不编造效率结论 |

## 未核对

- `run_mcts_e2e_engine.py` 的实际装配（TaskManager / executor / evaluator 实例化顺序）。
- `search/mcts_search.py`、`search/operator_policy.py` 是否仍是活跃分支。
- `surrogate/model.py` 的输入维度、核函数与训练方式。
- `feedback/state_vector.py` 的 18 维定义。
- `evaluation/utility.py` 的成本权重与归一化。

在这些句子被核对之前，本实现不写“复现了论文搜索算法”，只写“实现了同一目标与
同一接口下的子集搜索，并明确标记差异”。
