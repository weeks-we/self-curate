执行前先读[当前交付边界](HANDOFF_LOCAL_SERVER_ZH.md)。以下是待现场核对的命令模板，不是已跑通记录；不要使用EXP001运行目录。

# 集群上直接跑 baseline：命令单

前提：`images.lock.json` 已载入、`deploy --verify` 通过、模型/数据/判分资产在工作站准备好并挂载。
所有命令在仓库根目录执行；`runs/` 被忽略。

## 0. 预检

```bash
python -m self_curate.baselines gpu-preflight \
  --model qwen9b=/models/qwen35-9b --path /data --min-disk-gb 2000 --require-peft
```

要求 `cuda.available=true`、`transformers` 存在；LESS/NICE 还要 `peft`。失败即退出码 2。

## 1. 直接可跑的静态方法（无需方法特有预计算）

```bash
# Length：按目标 tokenizer 的回答长度
python -m self_curate.baselines select --config <approved> --pool /data/pools/coding --method length --out runs/length-coding

# Superfiltering：GPT-2 IFD（GPU，逐条无 padding）
python -m self_curate.baselines select --config <approved> --pool /data/pools/math --method superfiltering --out runs/sf-math
```

Superfiltering 的配置块：`scorer.kind=torch`、`scorer.model_path=<本地 GPT-2>`、
`max_length=1024`、`over_length_policy=reject|proxy_truncate`。若出现 `infeasible_quota`，
说明阈值后不足 K，必须报告而不是随机补齐。

## 2. LESS（隔离 split → warmup → 特征 → 匹配）

```bash
# 2.1 先冻结 selection_dev / warmup / candidate 三个互斥角色
python -m self_curate.baselines make-splits \
  --pool /data/pools/coding --out runs/split-coding \
  --dev-per-skill 50 --warmup-fraction 0.05 --seed 42

# 2.2 只用 warmup-pool 做 LoRA warmup
python -m self_curate.baselines warmup-less \
  --pool runs/split-coding/warmup-pool --model-path /models/qwen35-9b \
  --out runs/less-warmup-coding --epochs 4 --fraction 1.0 --checkpoints 4

# 2.3 候选池特征 + 独立 dev 文件的参考梯度
python -m self_curate.baselines collect-less \
  --pool runs/split-coding/candidate-pool --warmup runs/less-warmup-coding \
  --model-path /models/qwen35-9b --model-hash <64hex> \
  --dev-file runs/split-coding/selection_dev.jsonl \
  --out runs/less-features-coding \
  --epoch-average-lrs 1.6877e-05,1.2859e-05,7.7030e-06,2.5616e-06

# 2.4 离线匹配取 K
python -m self_curate.baselines select --config <approved> --pool runs/split-coding/candidate-pool \
  --method less --features-manifest runs/less-features-coding/features-manifest.json \
  --out runs/less-coding
```

`warmup-fraction` 已在 split 里扣除；warmup 时用 `--fraction 1.0`（只训练该子池）。
`collect-less` 缺 `--dev-file` 直接拒绝；dev 文件里的任何 ID 落在候选池里也会拒绝。
`epoch-average-lrs` 用实际 warmup 的每 epoch 平均学习率；不给则显式均匀权重并记 deviation。

## 3. NICE（TACO 开发集）

```bash
# 3.1 用现有 NICE 计划生成 20 个开发题与 3000 候选，然后给候选做子池
python -m self_curate.baselines make-subpool \
  --pool /data/pools/coding --ids runs/.../nice-plan/candidates.jsonl --out /data/pools/nice-candidates

# 3.2 候选池的 LESS 训练特征（NICE 与 LESS 共享训练侧特征）
python -m self_curate.baselines collect-less \
  --pool /data/pools/nice-candidates --warmup runs/less-warmup-coding \
  --model-path /models/qwen35-9b --model-hash <64hex> \
  --out runs/nice-train-features

# 3.3 20 个开发题 × 20 rollouts，官方 TACO checker 打分，同 checkpoint 反传
python scripts/baselines/collect_nice_taco.py \
  --tasks runs/.../nice-plan/tasks.jsonl --warmup runs/less-warmup-coding \
  --model-path /models/qwen35-9b --model-hash <64hex> --taco-root /assets/graders/taco \
  --out runs/nice-dev-features --mc 20 \
  --candidate-manifest runs/nice-train-features/features-manifest.json

# 3.4 匹配
python -m self_curate.baselines select --config <approved> --pool /data/pools/nice-candidates \
  --method nice --features-manifest runs/nice-dev-features/features-manifest.json \
  --out runs/nice-coding
```

全零 reward 会直接拒绝（先扩 MC 或修 checker，不能换参考答案梯度）。

## 4. AutoSelection-K（无 SAE）

```bash
# 4.1 特征：ngram/AST 自动算；IFD/varentropy 由已有缓存给出（可选）
python -m self_curate.baselines features --pool /data/pools/if \
  --ifd runs/sf-if/ifd-scores.json --out runs/features-if.json

# 4.2 mock evaluator 只用于流程；真实表用 BrokerEvaluator（需 approved 配置与 M0 hash）
python -m self_curate.baselines select --config <approved> --pool /data/pools/if \
  --method autoselection_k --features runs/features-if.json --out runs/as-if
```

MONA/semdedup 仍关闭；SAE 有身份时才可通过 `sae.py` 校验，不能填零。

## 5. UDS（在线训练）

UDS 不是静态选集。用 `make-plan --uds` 生成全池在线计划：

```bash
python -m self_curate.baselines make-plan --config <approved> --model qwen35_9b \
  --selection uds=/data/pools/coding= --uds \
  --out runs/plan-uds-coding --gpu-uuids $GPU_UUIDS --epochs 1 \
  --benchmarks-json configs/benchmarks.json \
  --trainer-config <approved exp001.json>

python -m self_curate.experiments.ordinary run --plan runs/plan-uds-coding/plan.json \
  --bindings <server-bindings.json>
```

`training.uds` 里的 `projection_dim1/2`、`queue_size`、`alpha` 与 `selected_per_microbatch` 决定
选择；候选 microbatch 由训练 batch 决定。有效更新 batch 是 `world_size × selected_per_microbatch ×
gradient_accumulation_steps`，必须等于配置的 `global_batch_size`（项目两条 4 卡 lane、accum4、
global32 → `selected_per_microbatch=2`），否则启动前直接拒绝。候选 batch、选中 k、tail 次数分开记录。
`response_token_budget` 是**可选**的：上游协议按 `num_epochs` 停止，没有 token 门禁，也不要求对齐
Ours 的单轮/三轮预算。只有显式给出预算时才启用停止逻辑：按**选中的回答 token**累计（跨 rank 求和），
只在梯度累积边界停止，跨预算的 microbatch/token 记为 overrun，并记录最后一个真实 optimizer step。
预算未达但 epoch 用尽时才会出现 `complete.json.status=incomplete_budget`；无预算的 epoch 运行按正常
完成处理。两种情况都保留 checkpoint。
checkpoint 在 `save_at_token_fractions`（仅在有预算时可用，默认 0.5/1.0）或 epoch 边界触发，
每个 checkpoint 带 `uds-state-rank<rank>.json` 与 `training-cost.json`；恢复时各 rank 读自己的文件，
缺失即拒绝。预算停止后不再要求整 epoch：`collect_dynamic` 把实际 checkpoint 标为 `progress-01..`，
`ordinary_jobs` 只评测这些节点；无预算的运行仍可用 epoch 节点。评分把 `attention_mask` 先转 CPU
再传给选择器，padding 显式置零。

CPU 上已验证选择/子集/计数/状态路径/位置参数/动态节点；真实 8 卡 FSDP2 的候选前向显存与
恢复仍需现场 smoke，通过前不要把正式 UDS 结果填表。本次改动只在 `cfg['uds']` 存在时生效，
未设置时 EXP001 行为不变。

## 6. 把静态选集接回现有训练/评测

```bash
python -m self_curate.baselines make-plan --config <approved> --model qwen35_9b \
  --selection less=/data/pools/coding=runs/less-coding \
  --selection nice=/data/pools/nice-candidates=runs/nice-coding \
  --out runs/plan-baselines --gpu-uuids $GPU_UUIDS --epochs 3 \
  --benchmarks-json configs/benchmarks.json \
  --trainer-config <approved exp001.json>

python -m self_curate.experiments.ordinary run --plan runs/plan-baselines/plan.json \
  --bindings <server-bindings.json>
```

`make-plan` 会：
- 按 ID 把选集中的 ID join 回原记录，写 `selections/*.jsonl`（不改答案）；
- 生成与项目一致的 Initial + 分支 job（同一 benchmark、LR、epochs）；
- 记录 `plan_hash`、`source_code_hash`；
- 拒绝未 approved 配置、缺失 benchmark、非 MD5/哈希不符的选集。

Initial 门禁仍会先跑；已有 Initial 回执不能自动跳过，需人工复用。

## 7. 还需要现场验证的两项

1. **GPU 数值**：`gpu-preflight` 通过后，先用 2 条样本跑 IFD、8 条跑 LESS、1 题跑 NICE，
   对比 batch=1 与真实日志；本机没有 GPU，这些只做了 CPU 数学验收。
2. **FSDP2 + UDS**：`UDSTrainer` 在 CPU 上用假模型验过选择/子集/计数；真实 FSDP2 下的
   候选前向显存、梯度累积与 resume 需要在 8 卡上跑一次短 smoke。

完整边界见 `docs/baselines/gap_audit.md`；未运行的部分没有写成已验收。
