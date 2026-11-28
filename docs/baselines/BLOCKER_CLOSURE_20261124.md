# 交接阻断项闭合（2026-11-24）

对应 `HANDOFF_LOCAL_SERVER_ZH.md` 的每一条。只列本地能做的：代码、配置、CPU 验收。
GPU/FSDP2/vLLM/官方容器仍按该文件保留现场验收。

| 阻断项 | 本次处理 | 证据 |
|---|---|---|
| UDS 真实训练钩子未持久化/恢复队列 | `UDSTrainer` **每个 rank** 在每个 checkpoint 写 `uds-state-rank<rank>.json`（队列/指针/历史/已花 token/预算），恢复时各 rank 读自己的文件，缺失即拒绝；summary 汇总各 rank | 状态路径/ID 传递检查；真实多卡恢复仍需 GPU smoke |
| UDS 评分未传 padding mask | `select_and_subset` 把 GPU `attention_mask` 先 `.detach().cpu().numpy()` 再交给 selector；selector 显式把 padding 位置置零，mask 形状不符即拒绝 | 新增检查：tensor mask 路径与手工置零一致 |
| UDS 未接回答 token 预算 | `training.uds.response_token_budget`：按选中回答 token 跨 rank 求和；越过预算的最后一个 microbatch 保留并保存后停止；保存点按 `save_at_token_fractions`（默认 0.5/1.0）触发 | 新增动态节点检查 |
| UDS 预算停止与整 epoch checkpoint 冲突 | `training.ordinary` 在 `cfg['uds']` 时改用 `collect_dynamic`：按实际 `checkpoint-*` 收集、校验每 rank state 与 training-cost，标为 `progress-01..`；`ordinary_jobs` 的 UDS 分支按 progress 节点评测，不再要求 1..N 整 epoch | 新增检查：动态节点命名/进度/标签 |
| UDS 训练步骤位置参数误当 return_outputs | `uds_training_step` 单独提取位置/关键字 `num_items_in_batch`，只以关键字传给 `compute_loss`；`return_outputs` 保持默认 False | 新增检查：位置参数 8 正常反传，不返回 tuple |
| UDS 选择记录缺 sample ID | 公共编码在 UDS 分支写入 `sample_id`，collator 传 `sample_ids`，`training_step` 在模型前向之前取出并传给 selector；记录里保留实际选中 ID | 新增检查：选中 ID 回传；`training.ordinary` 字段静态检查 |
| LESS dev 与候选池同源 | 新增 `make-splits`：按题/来源族/技能冻结 `selection_dev`、`warmup`、`candidate` 三份互斥角色；剩余池同时排除 dev 的 **question_hash** 与来源族；dev ID 落在候选池即拒绝 | 新增检查：六条同题不同 ID 的合成池中，同题兄弟只出现在 dev；三份角色 ID/题面/族互斥 |
| NICE 与 EXP001 NICE 混用 | baseline NICE 走独立入口（`collect_nice_taco.py` + 独立 warmup/特征 manifest），manifest 记录 `policy/mc/do_normalize/reward`；文档明确不得复用 EXP001 配方 | `cluster_runbook.md`、`nice-features.json` 字段 |
| make-plan 字段与 ServerBackend 不对齐 | `--trainer-config <approved exp001.json>` 复用 ordinary 的 training/runtime/evaluation/hardware 契约；未 approved 拒绝；`world_size` 等缺失即补/拒绝；plan 默认逐 epoch 测评 | 新增检查：完整 mock 执行（Initial 3 + 分支 1，4 次评测，checkpoint 清理，报告） |
| cluster/run_train.sh 入口错误 | 交接复核发现脚本写 `execute`，实际子命令是 `run`；已改为 `self_curate.experiments.ordinary run --plan --bindings`，并加静态检查禁止再写 `execute` | 新增入口静态检查（脚本 + 文档） |
| Full/Random 复用只是声明 | 新增 `check-reuse`：要求回执路径存在、非 synthetic、method/model/domain/seed/ratio 一致；缺回执即拒绝 | 新增检查：合法回执通过、缺路径/seed 不符拒绝 |
| AutoSelection/Claude | 仍未接真实 controller/SAE/外部 broker；mock 不填表 | `gap_audit.md` 保留 |

## 仍然只能现场做的

1. 8 卡 FSDP2 下 UDS 候选前向显存、`uds-state.json` 的真实恢复、跨 rank token 预算。
2. 9B 上 LESS/NICE 的真实梯度数值、耗时与 TACO rollout 判分墙钟。
3. vLLM/官方 grader 容器与镜像 digest 的实际加载。
4. AutoSelection 的 LLM controller、SAE 身份与授权；Claude CLI/凭据。
5. Full/Random 回执的实际路径与协议核对（`check-reuse` 只做字段校验，不代表结果已批准）。

## 本地验收

`runs/baselines-cpu-check-20261122/check.py`：**83/83**。新增 2 项覆盖本轮复核：
accumulation>1 的停止边界、全部 rank 状态的校验，以及 LESS dev 兄弟/checkpoint 内容哈希。

## 2026-11-25 UDS 训练链复核

- 后端不再重建 stage：`build_training_stages` 保留 `node/token_progress/
  spent_response_tokens/token_budget`，并把它们写进 stage model；reporting 支持
  `progress-NN` 节点、`is_primary` 取最后一个节点。
- 预算严格判定：`uds-summary.json` 记录 `budget_status=reached|insufficient|
  not_configured`、shortfall、overrun、last_optimizer_step、tail_batches；
  未达预算时 `complete.json.status=incomplete_budget`，评测照常但
  **不 retire**，checkpoint 保留。
- 停止边界：达到预算后只在梯度累积边界（`(global_step+1) % accum == 0`）停止并保存，
  记录跨预算的 microbatch/token 超额；最后一个真实 optimizer update 记入 summary。
- loss 分母：`uds_training_step` 用选中样本的监督 token 数作为 `num_items_in_batch`，
  不再转发候选批次的计数；backward 仍由 `accelerator.backward` + `args.gradient_accumulation_steps` 归一。
- 有效更新 batch：`planned_update_batch = world×selected_per_microbatch×accumulation`，
  与 `global_batch_size` 不一致直接拒绝；候选 batch、选中 k、tail 次数分开记录。
- 组合 mock 通过：reached → 5 次评测、checkpoint 清理；insufficient → 状态
  `incomplete_budget`、checkpoint 保留。故障/恢复/篡改/清理中断各自有检查。
- 公共回归：保留的 ordinary CPU smoke 在 `runs/ordinary-regression-20261125.log`
  以 exit 1 阻断（缺 `smolagents`），按交接记为未通过，不写成功。

## 仍需现场 GPU/容器验证

真实 9B 的 FSDP2 每 rank 恢复、候选前向显存/吞吐、vLLM 与官方 grader 容器、实际预算
停止步与 optimizer update 对齐。本轮没有 GPU/Docker 结论。

## 公共代码变更（需复核）

本轮为关闭阻断项，除 `training/ordinary.py` 的 `cfg['uds']` 分支、UDS 编码的
`sample_id` 字段与完成回执外，还修改了：

- `experiments/ordinary/workflow.py`：新增 `label_publication` 开关（默认 `true`）。
  baseline plan 设为 `false`，避免对 baseline 子集误跑 EXP001 标签发布；EXP001 计划没有
  该字段，行为不变。
- `experiments/ordinary/parallel_run.py`：仅当 `cfg['training']['uds']` 存在时按
  `progress-NN` 节点组织训练/评测；其他计划走原分支。

这属于公共行为变更，不能称为“完全没有改原框架”，请 codex 复核后再合并。

