# AutoSelection 上游源码接线表（2026-11-27）

锁定：`w253/AutoSelection@28be1ffb84fa7d1870de18c66d170ba279cdd80a`。
源码 vendored 在 `runs/vendor/autoselection-28be1ff/AutoSelection-…`（ignored），运行期由
`upstream_mcts.vendor_src()` 校验 lock 后加入 `sys.path`，**不进入公共 `PYTHONPATH`**。
README 已读；该 commit **没有 LICENSE 文件**，授权需现场确认。

## 1. 上游文件/函数 → 本项目入口

| 上游文件/函数 | 本项目调用/适配入口 | 必要修改 | 实际对照检查 |
|---|---|---|---|
| `runs/run_mcts_e2e.sh` / `run_mcts_e2e_engine.py::run_e2e` | 未直接执行；沿调用链定位 `MCTSSearchLoop` | 用本项目数据/训练/评估边界替换 LoRA/vLLM | engine→MCTSSearchLoop 调用链已核对 |
| `search/mcts_search.py::MCTSSearchLoop` | `upstream_mcts.UpstreamMCTSRunner` | 注入 executor/evaluator/agents；保留 warmup/UCB/reseed | 本地 3 次评价、best recipe、artifact |
| `surrogate/lhs_sampler.py::generate_lhs_seeds` | `MCTSSearchLoop._run_warmup_phase` 直接调用 | 无 | 本地 LHS warmup |
| `surrogate/model.py::ANOVARegressor` | `MCTSSearchLoop.surrogate` 直接使用 | 无 | 本地 GP/UCB 排序 |
| `pipeline/recipe_executor.py::build_default_operator_registry` | `FixedPoolExecutor` | 固定池执行器 | 注册全部上游算子 |
| `operators/*`（Monafilter/IFD/varentropy/dedup/mix） | 直接 `operator.apply` | 固定池样本 + 上游 metadata | 本地 fixture 跑通多算子 |
| `feedback/state_vector.py::DataStateComputer` | `FixedPoolExecutor.state_computer` | 无 | 每步 `state_after` 为上游状态向量（含 per-task） |
| `scoring/mona.py::MonaScorer` | `mona_adapter.MonaStateAdapter` | 资产存在性/hash 校验；懒加载 | 构造与缺失阻断检查 |
| `scoring/sparse_features.py::SparseFeatureCache` | `FixedPoolExecutor` | `sae_topk` 特征构建 | 本地 fixture 构建成功 |
| `agents/action_llm.py::ActionLLMGenerator` | `agents_factory.build_agents` | 官方 LLMConfig + catalog | 假 HTTP 服务跑通提案 |
| `agents/feedback_llm.py::FeedbackLLM` | `agents_factory.build_agents` | 同上 | 构造通过 |
| `agents/selection_llm.py::SelectionLLM` | `agents_factory.build_agents` | 同上 | 构造通过 |
| `evaluation/evaluator_base.py::EvalResult` | `BrokerBackedEvaluator` | 映射公共 broker | 本地 synthetic evaluator |
| `pipeline/task_manager.py::TaskManager` | 空 manager stub | 上游 loop 不依赖其写入 | 无异常 |

## 2. 官方 agent 生产构造器

`self_curate.baselines.autoselection.agents_factory.build_agents(model_id, base_url, api_key, catalog_path)`
直接实例化上游三个 agent。缺 endpoint/key 抛 `blocked_resource`；不需要现场另写模块。
`run-autoselection` 默认使用该工厂（`--agents-module` 可覆盖）。

本地验证：`runs/check_agents_http.py` 用本地假 HTTP 服务 + `openai_offline` SDK shim
驱动上游 `ActionLLMGenerator`，产出 `parent_mutated` 配方；agent 代码是上游原实现。

## 3. 离线获取与校验

- 清单：`configs/baselines/autoselection_upstream.lock.json`（commit、zip sha256、关键文件 sha256、**全树 97 文件 tree hash**、catalog hash）。
- 获取：`python scripts/baselines/fetch_autoselection_upstream.py --out runs/vendor`
  - 校验 zip sha256、commit 目录名、关键文件 hash；任一不符即拒绝。
- 运行期：`upstream_lock.verify()` 对全树逐文件重算并比对；篡改非关键文件、catalog 或删文件均拒绝（已测）；缺源码/commit 不符直接
  `blocked_resource`/`integrity`。
- 部署机需准备：vendored 源码、Python 依赖（numpy/scipy/scikit-learn/pandas）、
  `openai` 包（或本地 shim 仅测试）、模型/SAE/target-vector 资产、训练/评测 bindings。

## 4. 本地成功路径与失败路径

- 官方三 agent：`runs/check_agents_full.py` 用假 HTTP 跑通 Action 提案 → Feedback 摘要 → Selection 排序，
  并由同一组官方 agent 驱动上游 `MCTSSearchLoop` 4 次评价；`runs/check_agents_failure.py` 验证
  Feedback 传输失败返回空、Selection 非法 JSON 回退策略、Action 非法 JSON 显式失败。
- 正式路径：`agents_factory` 不安装 shim；本机缺 `openai` 时抛 `ImportError`，不静默回退。
  `openai_offline` 仅在 `SELF_CURATE_OFFLINE_OPENAI=1` 的显式测试进程使用，并提供上下文管理器恢复
  `sys.modules`。
- MONA/SAE：`runs/check_mona_fixture.py` 用 synthetic 资产目录/文件、synthetic extractor 构造官方
  `MonaScorer`，经 `MonaStateAdapter.annotate` → 上游 `MonaFilterOperator` → `DataStateComputer`，
  核对 ID、d_sae、layer、score_per_task、retain_ratio。**边界：fixture 不是真实模型/SAE 结构，
  不构成真实 SAE 验收。**

## 6. 仍不能声称的

- 真实 controller/API、SAE/MONA 资产、候选 SFT/dev 未运行；本地使用 synthetic evaluator 与假 HTTP。
- 上游完整 engine 的 LoRA/vLLM 训练流程未替换为本项目真实 GPU 流程。
- 因此只能声明“上游搜索/算子/状态/agent 已接线并用 fixture 验证”，不能声明论文数值复现。
