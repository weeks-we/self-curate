# 交接文档逐项核对（第二轮，2026-11-23）

本文件回答一个问题：**第一轮交付里，交接文档要求的哪些项已实现、哪些只做到一半、哪些没有做、
哪些是有意不做。** 状态只有四种：

- `done`：代码 + 配置 + CPU 检查；有可执行入口。
- `partial`：接口/数据存在，但缺少真实资源或只覆盖部分分支。
- `not done`：本轮没有实现，且不是有意省略。
- `intentional`：按项目约束明确不做（写明理由）。

## 0. 任务边界

| 要求 | 状态 | 位置 / 说明 |
|---|---|---|
| 读 AGENTS/现有训练、数据、评测并复用 | done | 复用 `ordinary` 池与训练/评测入口；未复制 trainer/grader |
| Ours 不改、不包装 | done | `registry.ours` 仅占位，无适配器 |
| 只做代码/配置/CPU；GPU 仅按配置放行 | done | 所有 GPU 路径都需 `approvals.approved`，本机未跑 |
| 不自动启动 3×3 全矩阵、不买 API | done | `matrix` 全部 `pending`，`auto_launch_full_matrix=false` |
| 三种标签 native / transferred / adapted | done | `config.PROFILES` + 两个配置 |

## 1. 证据与上游锁定

| 要求 | 状态 | 说明 |
|---|---|---|
| 锁定 commit 并记录文件 hash | done | `docs/baselines/upstream.lock.json`（v2）：GitHub tree API 的 **git blob sha**（sha1 对象 id）+ size，27 个文件全部命中；另记 LICENSE blob。sha256 未持久化（`sha256_persisted=false`），因为逐文件下载在本机超时；`lock --fetch-content` 可补。 |
| 记录许可证 | partial | 只自动探测 LICENSE；本次仅 LESS 在根目录有 LICENSE（blob 已记，SPDX 未取内容）。其余仓库根目录无 LICENSE 文件，已写 `spdx_detected=null` 并注明“再分发前先读许可证”。 |
| `paper_repo_alignment.md` | done | 方法级核心/分支/参数/差异 |
| `deviations.md` | done | ID 与代码里的字符串一一对应 |

## 2. 公平比较协议

| 要求 | 状态 | 说明 |
|---|---|---|
| A/B 两轨分开 | done | `registry.MethodSpec.track`；`interface.StaticSelector` / `OnlineSelector` |
| 七个计数定义 | done | `contracts.Counts`；selection 阶段 trained_* 写 0 并标 `receipt_scope` |
| K=floor(0.1N) | done | `common.floor_ratio`，含边界与 infeasible |
| B 轨 token 预算 + 有界超额 | done | `budget.TokenStopper`，单测覆盖 |
| Full 预算例外单列 | done | `full.budget_exception` + artifact |
| 同方法同领域统一 SFT | done | `training.build_job` 只读取公共 `training` 段 |
| 参数调优只看 dev、test 不回传 | done | 开发集切分只从 train；`final_test` 门禁 |

## 3. 数据工程

| 要求 | 状态 | 说明 |
|---|---|---|
| canonical JSONL + 不可变 manifest | **done（本轮补）** | `baselines/canonical.py`：`sample_id/problem_group_id/messages/source/metadata/verifier_ref`；`verifier_ref` 无文件时为 null+原因；拒绝图像/多模态字段；拒绝覆盖 |
| split：train/selection_dev/accept_dev/final_test | partial | 池内只有 train；`development_split` 提供 selection_dev；accept_dev/final_test 由既有主框架管理，本包不生成 |
| 稳定 ID、不按行号 join | done | 池指纹 + content hash；`data.PoolView` |
| TACO 题/答案折算 | done（复用） | preparation 已按题选一条确定性答案；本包只读 `problem_group_id` |
| 数学/IF 可验证覆盖 | partial | IF 只搬运原生约束，不声称 checker 覆盖率；数学证明题由 preparation 标 `evaluation_eligible=false` |
| benchmark 锁定状态 | done | `benchmarks_locked` 门禁 |

## 4. 工程结构与接口

| 交接要求 | 实际位置 | 状态 |
|---|---|---|
| `baselines/registry.py` | `src/self_curate/baselines/registry.py` | done |
| `baselines/interfaces.py` | 同名 | done（Static/Online/Search 三个协议） |
| `simple/{random_static,length,ppl}.py` | `simple/` + `full.py` | done |
| `superfiltering/adapter.py` | 同名 + `ifd.py`/`scorer.py` | done |
| `less/{adapter,gradient_store,matching}.py` | 同名 + `adam_features.py`/`weights.py` | done |
| `nice/{adapter,reward_gradient}.py` | 同名 | done |
| `uds/{trainer_adapter,scoring,queue}.py` | 同名 + `planning.py` | done |
| `autoselection/{bridge,quota_adapter,evaluator_bridge}.py` | 同名 + `recipe/operators/search/surrogate/sae.py` | done |
| `claude_code/{launcher,prompt_template,tool_bridge}.py` | 同名 + `workspace.py` | done |
| `controls/*` | 四个控制 | done（generic-agent 见 §12.5） |
| `configs/baselines/` | 两个完整配置 | done |
| `src/data/{canonicalize,split,manifest}.py` | `baselines/{canonical,data,reporting}.py` | done（路径不同，见 deviations） |
| `src/evaluation/{registry,code,math,if}.py` | `baselines/evaluation.py` | **done（本轮补）**：复用既有 checker 的可用性注册 + 统一评测协议；不新写 grader |
| `src/training/common_sft.py` | `baselines/training.py` | **done（本轮补）**：M0 lineage + job 校验；训练仍走既有 trainer |
| `src/budget/{ledger,meter,stopper}.py` | `baselines/{budget,costs}.py` | done（本轮补冷/热成本视图与独占锁） |
| `scripts/baselines/{audit,prepare,select,train,evaluate,run_matrix}.py` | 同名 + `canonicalize/doctor/simulate/matrix/status` | done |
| `third_party/<method>/` | 未创建 | intentional：不 vendor 上游代码；只记录 URL/commit/blob sha |
| `reports/*.md` | `docs/baselines/*.md` | done（路径按项目文档惯例，见 deviations） |
| 产物：`selected_ids.jsonl` / `scores.parquet` / `selection_trace.jsonl` / `run_manifest.json` / `budget_ledger.jsonl` / `metrics.json` / `deviations.json` | 同名，`scores.jsonl` 代替 parquet | done（parquet 见 deviations） |

## 5–12. 各方法

| 方法 | 状态 | 仍缺什么 |
|---|---|---|
| Base / Length | done | 服务器真实 tokenizer 长度与训练 |
| Full / Random-static | **reused（EXP001）** | 把既有回执路径填入 `reused_results.receipt`；不重跑 |
| Max-NLL | partial | 需要真实 NLL 缓存；本机未产生 |
| Superfiltering | done | GPT-2/代理权重；真实 batch 与非 batch 逐条对照 |
| LESS | done（权重规则本轮补） | warmup checkpoint + optimizer state + 特征；上游 `matching.sh` 证实权重=**epoch 平均学习率**并归一化；官方示例用未归一化梯度，已做成显式开关 |
| NICE | done | 真实 MC rollout、判分器、dev 梯度；MC 是迁移预算 |
| UDS | done（工程预算本轮补） | 服务器 Trainer hook、长序列显存实测；`planning.preflight_logits` 先估容量并拒绝 |
| AutoSelection | partial | 控制器 endpoint；SAE 只接“有身份”的（本轮补 `sae.py` 校验）；真实候选 SFT |
| Claude Code | partial | CLI/凭据/OS 隔离；本轮补 workspace 物化与“测试不可见”检查；mock 未冒充真实 |
| Random-dynamic / 固定策略刷新 / 冻结 controller | **移出EXP002待跑范围（2026-11-25）** | 适配器保留为历史，不删除、不占表；不再要求服务器 hook |
| Random recipe | **已移除（2026-11-25）** | 独立实现删除；AutoSelection 公共 search/quota 代码保留；历史记录保留 |
| 同模型通用 agent（§12.5） | not done | 条件项（“预算允许时”）；未实现，不占表 |

## 13–16. 配置、缓存、账本、测试

| 要求 | 状态 | 说明 |
|---|---|---|
| 未解析 null 不得生产执行 | done | `require_resolved` + `production_gate` |
| resolved 配置 + hash | done | JSON 快照（交接写 YAML，见 deviations） |
| 缓存 key 完整 | done | `GradientCache.IDENTITY_FIELDS` |
| checkpoint 状态不泄漏 | done（本轮补） | `training.build_job/verify_job`：M0 lineage、禁止 adapter/resume、数据 sha |
| 每 stage 记账 | done | `STAGES` 14 项；`cache_hit` 本轮补 |
| cold / warm 两种成本 | **done（本轮补）** | `costs.cost_report`，final_test 单列，失败计数 |
| 结果 schema | done | `SelectionReceipt` + 每方法 `metrics.json` |
| CPU 检查 1–9 项 | done | 当前 83 项（`runs/baselines-cpu-check-20261122/run59.log`）；早期记录为 48/72/81，均已被 83 取代 |
| GPU smoke | not done | 无 GPU/权重；不伪造日志 |

## 17. 阶段

P0/P1/P2/P3 的**代码与 CPU 检查**完成；P4 的 mock 分支完成、真实分支 blocked；P5 未启动。
没有把任何方法从 `implemented` 写成 `experiment_completed`。

## 18. 交付清单

`upstream.lock.json` ✅（git blob sha）· `paper_repo_alignment.md` ✅ · `deviations.md` ✅ ·
`data_audit.md` ✅ · `model_compatibility.md` ✅（本轮改名）· `smoke_results.md` ✅ ·
`reproduce.md` ✅ · `experiment_matrix.csv` ✅（357 行：351 pending + 6 reused）· 预算/结果 schema ✅ ·
阻塞项与下一条命令 → 见下一节。

## 19. 集群部署适配（第二轮追加）

| 要求 | 状态 | 位置 / 说明 |
|---|---|---|
| 提前打镜像 | done（脚本） | `docker/Dockerfile.baselines`（CPU：选择/审计）+ 既有 `docker/Dockerfile`（GPU：训练/IFD/UDS）；基础镜像 digest 复用 `environment-lock.json` |
| 镜像保存/载入 | done（脚本） | `cluster/build_images.sh`（docker save + sha256 + image id）、`cluster/load_images.sh` |
| 资产预先下载 | done（脚本） | `baselines/assets.py` + `assets --prepare`：解析 commit sha、写整树 hash；拒绝 branch |
| 离线校验 | done | `baselines/deployment.py` + `deploy --init/--verify`：文件/资产/镜像 tar/env 全查，失败即拒绝 |
| 网络硬隔离 | done | `baselines/offline.py`：`lock`/`assets --prepare`/Claude CLI 直接拒绝；HF 三变量；容器 `--network none` |
| 集群运行入口 | done（模板） | `cluster/run_select.sh`、`cluster/run_train.sh`、`cluster/slurm/*.sbatch` |
| 真实构建/多节点 | not done | 本机无 Docker；多节点 FSDP2/NCCL/Apptainer 参数未验证，首次上集群须留单节点 8 卡记录 |

镜像清单（需要在工作站构建）：

| 角色 | Dockerfile | 基础镜像（已锁） | 用途 |
|---|---|---|---|
| `self-curate-baselines-cpu:<tag>` | `docker/Dockerfile.baselines` | `python@sha256:05a994…4177` | audit/plan/canonicalize/select/costs/matrix |
| `self-curate-gpu:<tag>` | `docker/Dockerfile`（target `gpu`） | `vllm/vllm-openai@sha256:cf5b2f…c484` | 公共 SFT、IFD 代理、UDS、NICE/LESS 特征 |
| 判分镜像 | 既有 `prepare`/`grader` 与 BCB | 同上/BCB digest | 官方 checker；不在本包重建 |

`superfiltering` 需要 torch/transformers，因此用 GPU 镜像（可 `--device cpu`）；
CPU 镜像只有 numpy，缺失时显式 `BLOCKED_RESOURCE`，不会静默降级。

## 仍未实现 / 需你决定的项

1. **真实权重、GPU、容器、SAE、Claude 凭据**：全部 blocked，本机无法推进。
2. **SAE 具体资产**：`sae.py` 只做身份校验；没有 SAE 文件，AutoSelection 的 MONA 分支仍不可执行。
3. **同模型通用 agent（§12.5）**：未实现；需要决定是否在 EXP001 后单独做。
4. **accept_dev / final_test 切分**：留给主框架；本包不生成，避免两套 split 冲突。
5. **upstream sha256**：可用 `lock --fetch-content` 补；本机网络不稳定，未完成。
6. **Claude 真实小任务回放**：需要 CLI 与凭据；当前只验证拒绝路径与 mock broker。
## GPU 可运行补齐（2026-11-24）

| 方法 | 之前 | 现在 |
|---|---|---|
| Length / Random | 可跑 | 可跑 |
| Superfiltering | 有真实 scorer，未跑 | 可跑（`select --method superfiltering`，本地 GPT-2） |
| LESS | 只有匹配，无采集器 | `warmup-less` + `collect-less`：LoRA warmup/Adam 状态/逐样本反传/CountSketch/缓存/dev 特征；可出 `features-manifest.json` |
| NICE | 只有权重数学 | `collect_nice_taco.py`：TACO MC20 rollout + 官方 checker + 同 checkpoint 反传 + 零 reward 拒绝；可接候选子池 |
| UDS | 只有选择器 | `cfg['uds']` 打开 `UDSTrainer`：候选 no_grad、top-k、仅选中反传、计数回调 |
| AutoSelection-K | 需要特征文件 | `features` 生成 IFD/varentropy/ngram/AST；无 SAE 也可搜索；MONA 仍关闭 |
| 训练/评测 | 需要手写 job | `make-plan` 把选集按 ID join 回记录，生成 ordinary plan；`execute` 复用 ServerBackend（含 Initial 门禁） |

**仍需现场 GPU 验收（本机无 GPU）**：真实 9B 的 LESS/NICE 数值、FSDP2 下 UDS
候选前向显存与 resume、TACO rollout 墙钟。GPU 侧命令见 `cluster_runbook.md`。
