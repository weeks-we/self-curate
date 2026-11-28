当前验收和阻断项以[交接](HANDOFF_LOCAL_SERVER_ZH.md)为准。

# 复现指南

所有命令都在仓库根目录执行。`runs/` 已被忽略：检查脚本、日志、选择结果都放那里。

## 0. 安装（本机只做 CPU 部分）

```bash
python -m pip install -e '.[baselines]'      # numpy
# 真正训练/评分还需要服务器 extra：
# python -m pip install -e '.[server]'
```

本包子系统不新增训练器；训练仍由 `experiments.ordinary` 的服务器后端执行。

## 1. 环境与注册表

```bash
python -m self_curate.baselines status
python -m self_curate.baselines status --json > runs/baselines/status.json
```

输出方法矩阵、上游 commit、被阻断的资源。`ours` 永远是本包之外的实现。

## 2. 池审计（不选数、不训练）

```bash
python -m self_curate.baselines doctor --config configs/baselines/exp-baselines.json
python -m self_curate.baselines audit \
  --pool <prepared-pool-dir> \
  --config configs/baselines/exp-baselines.json \
  --dev-per-skill 50 --json
python -m self_curate.baselines canonicalize \
  --pool <prepared-pool-dir> --out runs/baselines/canonical
```

`doctor` 一屏给出：numpy/torch/transformers/Docker/Claude CLI 是否存在、既有 checker
模块的可用性、配置待填项、上游锁定文件状态。

`audit` 检查 manifest 哈希、行数、skill 覆盖、真实 tokenizer 长度分布、
selection_dev 分组与短缺；失败以 `invalid_pool`/`integrity` 退出。

`canonicalize` 产出 `canonical.jsonl` + `canonical_manifest.json`：ID/题目组/来源/
verifier 覆盖。答案原样拷贝、不生成、不改写；`verifier_ref` 只有在 verifier 文件
真实存在时才填，否则为 null 且标 `not_materialized`。目录已存在则拒绝覆盖。

## 2.1 复用已跑过的 Full / Random

`full` 和 `random_static` 不从 `methods.enabled` 里跑，而是写在
`experiment.reused_results`：

```json
{"method": "full", "source": "EXP001", "models": ["qwen35_9b"],
 "domains": ["coding", "math", "if"], "seeds": [0], "receipt": null}
```

- `matrix` 会为它们生成 `status=reused, source=EXP001` 的行，不会被静默丢掉；
- 报告前把 `receipt` 填成既有 selection/结果回执路径，`deploy`/汇总才能引用；
- B 轨的 token 参照来自既有的 Random-10%：填 `budget.online_reference_receipt`；
- 同一个方法不能同时出现在 `enabled` 和 `reused_results`（配置会拒绝）。

若 Initial/Base 也已跑过，可同样加一条 `method: "base"` 的复用记录。

## 3. 解析配置并冻结计划

```bash
python -m self_curate.baselines plan \
  --config configs/baselines/exp-baselines.json \
  --pool <pool-dir> --out runs/baselines/plan
```

产物：`plan.json` + `resolved-config.json`（含 `config_hash` 与未决字段清单）。
生产执行前必须没有 `blocking`；`--dry-run` 只用于展示待填项。

## 4. 静态选择（CPU 可跑）

```bash
M=random_static
python -m self_curate.baselines select \
  --config runs/baselines/plan/resolved-config.json \
  --pool <pool-dir> --method $M --out runs/baselines/$M
```

方法参数：

- `full`：整池，自动把 quota 设为 N。
- `random_static` / `length`：无外部依赖。
- `ppl_static`：需要 `--nll-cache`（格式见 `simple/ppl.py`）。
- `superfiltering`：需要配置里 `methods.superfiltering.scorer.kind = torch` 与本地
  代理权重；CPU 检查可用 `kind=synthetic`（未批准配置限定）。
- `less` / `nice`：需要 `--features-manifest`（缓存的投影特征 + 身份元数据）。
  select不计算梯度；独立warmup-less/collect-less命令负责生成特征，缺缓存时select拒绝。
- `autoselection_k` / `random_recipe`：需要 `--features`（真实特征 JSON）或显式
  synthetic 特征（未批准配置限定），评估用 mock 或 broker。

产物（写在输出目录，`complete.json` 最后落盘）：

```
run_manifest.json  selection_receipt.json  selected_ids.jsonl
scores.jsonl       deviations.json        metrics.json
budget_ledger.jsonl  complete.json
```

`metrics.json` 明确写 `training_executed: false`；selection 不是结果。

## 5. 在线选择（合成检查）

```bash
python -m self_curate.baselines simulate-online \
  --config runs/baselines/plan/resolved-config.json --pool <pool-dir> \
  --method uds --out runs/baselines/uds-sim \
  --steps 4 --batch 10 --vocab 64 --seq-len 16 --token-budget 5000
```

只验证：核范数/投影/队列、`k_base` 校验、预算停止、resume state 往返。
logits 是合成的，`metrics.json` 标 `synthetic: true`。真实集成需要在服务器
Trainer 的 `training_step` 里调用 `UDSSelector.select_indices`（候选前向 no_grad，
仅选中样本 backward，队列只入选中表示）。

## 6. 训练 job（服务器）

```bash
python -m self_curate.baselines emit-train-job \
  --config <approved-config> --selection runs/baselines/$M \
  --trainer-job <approved job JSON from the ordinary flow> \
  --initial-model-hash <64-hex M0 hash> --checkpoint <path> --revision <sha> \
  --out runs/baselines/$M/job.json
```

超参数不来自本包：它读取既有 ordinary 流程产出的 approved trainer job
（`execution=server`、GPU UUID、world size、FSDP2、LR、epochs），只把
`data/data_sha256/output` 换成该 selection，并追加 `baseline` 块。以下情况直接拒绝：
trainer job 未 approved、global batch 乘不回去、selection 与 receipt 不一致、
输出目录已有 `checkpoint-*`、M0 lineage 缺 64-hex hash、数据哈希变化、
adapter/optimizer/resume 非空。训练入口仍是 `self_curate.training.ordinary.train`。

最终评测同样只生成 job，并且要求 `benchmarks_locked=true`：

```bash
python -m self_curate.baselines emit-eval-job \
  --config <approved-config> --selection runs/baselines/$M --out runs/baselines/$M/eval-job.json
```

判分本身由既有官方 runner 执行；`baselines/evaluation.py` 提供的是统一协议：
注入 `predict` 与官方 `grader`，逐条记录 passed/wrong/failed/unsupported/timeout，
分母排除 unsupported 并单独报告。`doctor` 会列出可注入的 checker 模块。

## 7. 矩阵

```bash
python -m self_curate.baselines matrix \
  --config configs/baselines/exp-baselines.json --out runs/baselines/matrix
```

未运行行 `pending`，声明复用的行可能为 `reused`（仍需真实回执），`launch: manual`。不要自动铺满；正式启动前逐项检查
`docs/baselines/upstream_audit.md` 的“未核对”清单和服务器验收门。

## 8. 成本与结果

- 每次选择/搜索/候选训练/评估都写 `budget_ledger.jsonl`（追加、fsync、独占锁）。
  `Ledger.exclusive()` 保证同一账本只有一个写者；第二个进程被拒绝而不是排队。
- `Ledger.spent()` 汇总 token/ID/步数/GPU 小时/API 金额/缓存命中；重启不从零。
- 冷/热成本分开：

```bash
python -m self_curate.baselines costs \
  --ledger runs/baselines/$M/budget_ledger.jsonl \
  --shared warmup,train_gradient --amortization 2 --out runs/baselines/$M/cost
```

  `cold_end_to_end` 保留共享阶段全价；`warm_reuse` 只按 amortization 摊销共享阶段；
  `final_test` 单列，另给 `with_final_test`。失败行单独计数，不会从汇总消失。
- 结果最小 schema 见 `docs/baselines/paper_repo_alignment.md` 与
  `contracts.SelectionReceipt`。失败/OOM/阻断不得填 0 分，也不得从汇总里删除。

## 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `invalid_pool: checksum` | 池被改过或不是完整发布 | 重新发布池，不要改 manifest |
| `blocked_resource: optimizer state` | LESS/NICE 缺 warmup optimizer state | 先跑 warmup 并保存 state；不要换 SGD |
| `infeasible_quota` | 阈值后合法候选 < K | 报告不可行；如需补齐必须另起名字 |
| `stale_cache` | 特征/队列属于别的 pool/model/seed | 重新计算，不要复用旧文件 |
| `integrity: final test visible` | agent 工作目录能看到测试 | 重新挂载目录；不要改提示词绕过 |
| `budget_exhausted` | 评估/读取/步骤预算用完 | 停；按预注册规则提交已合法候选 |

## 不能由本指南替代的验收

真实 GPU 训练、FSDP2 保存/恢复、vLLM 推理、官方判分容器、SAE 训练、付费 API
调用都必须在服务器上单独验收。本仓库只提供接口、CPU 数值检查和明确的阻断。
