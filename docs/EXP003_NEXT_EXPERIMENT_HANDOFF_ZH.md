# EXP003 新数据、框架短测与 E01-E48 本地交接

日期：2026-12-10。独立 profile，不改变 EXP001/EXP002 旧配置或历史回执。

## 1. 新数据固定子池 CLI

入口：`src/self_curate/preparation/subpool.py`。

```powershell
python -m self_curate.preparation.subpool source-lock --output <source-lock.json>
python -m self_curate.preparation.subpool prepare `
  --domain coding --input <OpenCode parquet/jsonl> --output <pool-dir> `
  --target 100000 --dev-per-group 50 --tokenizer <qwen> --tokenizer <llama> --tokenizer <mistral> `
  --benchmark <final-benchmark.jsonl>
python -m self_curate.preparation.subpool prepare ... --resume
```

支持 parquet 分批、JSONL/gzip、三份官方 schema、稳定题目/内容/来源身份、
同题多答案按 content hash 固定、benchmark 题目/家族隔离、开发持出、分层最大余数、
三 tokenizer 8192 共同准入、原子暂存/发布和 resume 身份校验。`--char-test` 只用于
本地工程检查，不能进入正式 pool；正式 CLI 要求恰好三个真实 tokenizer。

输出：`pool.jsonl`、`dev.jsonl`、`excluded.jsonl`、`manifest.json`、
`source-lock.json`、`checksums.json`、`complete.json`。数据源 revision 固定为：

- OpenCodeInstruct `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`
- OpenMathInstruct-2 `469216e3f46f4dacf476b382e192485ea51a143e`
- UltraIF-sft-175k `1c14ef537756de2a41ee75a61c34711719f18d74`

## 2. 独立实验配置

- `configs/ordinary/exp003_three_models.json`：旧数据 48 分支（Llama/Mistral，
  Random10/20/30 2 epoch、Full 1 epoch，两 LR，只测最后 epoch）；新数据 54 分支
  （三模型，Random10/20 2 epoch、Full 1 epoch，两 LR，每 epoch 测评）；不跑 Random5。
- `configs/ordinary/exp003_llama_coding_nice_control.json`：独立 Llama 旧 Coding
  NICE 控制，20 题/20 rollout/3000 candidates/600 warmup/High-Low 1000。
- `configs/ordinary/exp003_engineering_smoke.json`：`inner_mode=nice`、
  `acceptance=accept_completed`、`synthetic=false`、`approved=false`；不是正式研究预算。
- `configs/ordinary/sources_next.json`：数据/模型来源锁模板，缺 tokenizer 内容清单
  时明确 pending。

模板/监督：三家官方 chat template/EOS 分别验证；UltraIF 保留完整 history，
`training.ordinary.encode_example(..., last_assistant_only=True)` 只监督最后
assistant 及原生 EOS；cache identity 包含 `supervision_policy`。

## 3. 框架内部 NICE

`src/self_curate/experiments/ordinary/framework_nice.py`：
Lopt 程序→BatchManifest→NICE 估值；固定20题/20 rollout；target reward-weighted
SUM-NLL/20；candidate supervised-token MEAN-NLL；只读 named Adam（epsilon inside
sqrt、无 bias correction、不 clip）；CountSketch8192/seed42；逐样本跨20任务 max，
batch层 mean 显式命名 `framework-nice-batch-mean-max-v1`；不调用 optimizer.step。
缺 scoring checkpoint/Adam 时抛 `missing_scoring_checkpoint_or_adam`，不伪造
fresh-Adam/零矩。生产 preflight 和 `exp003_engineering_smoke.json` 均保留该缺口。

## 4. 运行与本地证据

```powershell
python -m self_curate.experiments.ordinary.exp003_plan run `
  --plan <plan-dir>/plan.json --output <run-dir> --mock --models qwen3_4b
python -m self_curate.experiments.ordinary.exp003_plan run `
  --plan <plan-dir>/plan.json --output <run-dir> --preflight-only `
  --models llama8b --bundle-dir <one-frozen-bundle-per-branch>
python runs/check_next_configs.py
python runs/check_subpool.py
python runs/check_framework_nice.py
python runs/check_engineering_preflight.py
python runs/run_final_checks.py
SELF_CURATE_SHORT_PYTHON=D:\Anaconda\envs\ai\python.exe python runs/verify_baseline_short.py
```

本轮日志：`runs/final-next5.log`（39/39）、`runs/verify-next4.log`（18/18，
`runs/baseline-short-verification-20261211-001734`）、`runs/subpool-check5.log`、
`runs/framework-nice3.log`、`runs/engineering-preflight2.log`、
`runs/v3-next6.log`、`runs/server-final-next.log`。CPU/mock/tiny/脚本化 HTTP 只证明
工程行为；真实模型/GPU/官方 grader 未执行。

## 5. E01-E48

逐项矩阵见 `docs/EXP003_ERROR_MATRIX_ZH.md` 和 `runs/error-matrix.json`。
目前的表只把“本地代码路径存在”与“历史根因已证实/已修复”分开；没有把任何
未复现的现场根因写成已修。E14/E16/E33/E39/E40/E44 等已有代码路径仍需要
服务器/历史日志复现后才能确认修复；真实云权限、容器、CUDA、官方 grader
继续列为外部验收。

## 6. 真实启动前缺口

1. 三模型权重、tokenizer、chat template、服务 identity 和 GPU 资产。
2. 三领域新数据实际下载快照与 100k 准入；开发题正式规模未批准。
3. 首轮 NICE 评分 checkpoint 的只读 named Adam 状态、坐标、step、来源 hash。
4. 真实 IF dev 判分/task labels，NICE rollouts 与候选梯度。
5. Server site bindings、asset seal、role client、dev evaluator、trainer、
   refresh、acceptance、vLLM/官方 grader。
6. 真实 FSDP2 恢复、GPU 内存、端到端成本。

Engineering smoke with framework NICE + accept_completed: `runs/engineering-smoke-nice-final.log` (15 attempts).

Real-site builder entry: `src/self_curate/experiments/ordinary/site_builder.py`; missing-list check in `runs/next-configs2.log`.


## 2026-12-11 普通实验启动补充

普通三模型/新旧数据实验以[独立启动交接](HANDOFF_DATA_MODEL_EXTENSION_ZH.md)为现行执行说明。新三源都按原生结构抽100k；source-access/download已含HF gated实际文件预检；Llama NICE使用exp003_nice_control独立入口、仅最终125步。此前“Llama仅有JSON未适配”的记录已由本次显式入口替代；不据此宣称真实GPU已验收。框架LoRA短测仍使用其独立handoff，不能混入普通102分支。
