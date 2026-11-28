# Superfiltering 本地 GPT-2 部署（2026-11-27）

Superfiltering 使用本地固定 revision 的 GPT-2 124M（`gpt2`），**不接付费 API**。
它只做代理模型 IFD 评分，不需要对话服务。

## 入口

1. 准备本地快照（不自动下载；下载需显式授权）：

```bash
# 已授权下载时（本会话未执行）
SUPERFILTERING_ALLOW_DOWNLOAD=1 python scripts/baselines/prepare_superfiltering.py \
  --model-id gpt2 --revision <exact-commit> --model-dir /data/models/gpt2 --download \
  --max-length 1024 --out runs/superfiltering/proxy.json

# 已有离线快照
python scripts/baselines/prepare_superfiltering.py \
  --model-id gpt2 --revision <exact-commit> --model-dir /data/models/gpt2 \
  --max-length 1024 --out runs/superfiltering/proxy.json
```

2. `prepare_superfiltering.py` 检查 `config.json`、权重、tokenizer；读取 `n_positions/n_ctx` 作为
   context limit；`max_length > context limit` 直接拒绝。输出 `superfiltering-proxy-v1` manifest，
   含模型、revision、config/weights hash、tokenizer 文件、`over_length_policy=reject`、
   `no_silent_truncation=true`、`paid_api=false`。

3. 评分与选集：

```bash
python -m self_curate.baselines select --config <approved> --pool <frozen-pool> \
  --method superfiltering --out runs/baselines/sf-<domain>
```

`scorer.kind=torch`、`model_path`、`revision`、`max_length`、`over_length_policy=reject` 来自
配置；`local_files_only=True`，缺文件即阻断，不静默下载或截断。

## 长样本与 context

- GPT-2 位置上限由模型 config 决定（124M 通常 1024）；不得把 `max_length` 设为超过上限。
- 超窗样本在 `TorchCausalLMScorer.nll` 中 `over_length_policy=reject`，整条样本拒绝并记录；
  不截断答案尾部。
- `proxy_truncate` 只能作为显式变体并单独命名，不能默认。

## 复用

- 同一领域、同一冻结池、同一代理模型/revision、同一输入视图/模板/长度策略/K 下，
  Superfiltering 只评分一次；选出的 ID 可供三个目标模型复用。
- 复用通过 `selection_artifact` + `selection_identity`：pool、候选 ID、quota、method、
  algorithm、scorer、tokenizer/template hash 全参与；任一变化拒绝。
- 它不是其他 baseline 的前置过滤，独立选数后交公共 SFT。

## 覆盖率

`scripts/baselines/superfiltering_coverage.py` 必须使用 **GPT-2 代理 tokenizer** 对 prompt+answer 计数，
不能用 9B 训练池的 token 计数判断 1024 窗口。输出每域 scorable/coverage/K feasible；scorable≥K
只是必要条件，IFD 过滤后仍可能不足 K。本机无三领域真实池与 GPT-2 快照，未产生真实覆盖率。

## 当前状态

- 代码入口与本地 manifest 校验已完成；本会话**未下载模型、未加载 GPT-2、未运行 GPU**。
- 配置中 `revision=null` 为待钉死；执行前必须填 exact commit/revision。
- 真实 GPT-2 IFD 数值与 GPU 验收只能在有资产/授权的机器上做。
