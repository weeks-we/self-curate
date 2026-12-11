# 独立服务器框架工程短测：Qwen3-4B + 旧 IF + LoRA + NICE

本文是 B 实验的服务器启动交接。它与 A 的 run/storage/bindings/seal/端口/服务/配置完全独立；不得假设本机可访问 A 的绝对路径或共享磁盘。配置默认 `approved=false`，不得自动批准。

## 0. 目标与边界

- 先做 **Qwen/Qwen3-4B non-thinking + 旧 IF 冻结池/原生标签 + 现有 Smol harness + LoRA + NICE 内层 + 三轮五次 + 有效完成即接受**。
- 不追求涨分；工程通过不等于能力提升或论文复现。
- 后续 Llama/Mistral 走同一入口，不自动下载全部模型，不自动三模型并行。
- 真实 GPU/容器/付费 API 未授权；本交接只供执行端启动。

## 1. 独立环境

从干净 checkout 安装/验证：

```powershell
python --version
python -c "import torch, transformers, peft, smolagents, openai; print(torch.__version__, transformers.__version__, peft.__version__)"
python -m self_curate.baselines.cli gpu-preflight --require-peft ...
```

必须记录：

- Python/CUDA/torch/transformers/PEFT/smolagents/OpenAI client/vLLM 版本锁或容器 digest。
- Qwen3-4B 官方模型：`https://huggingface.co/Qwen/Qwen3-4B`，revision 从已核验本地 manifest 读取。
- IF checker 依赖和 tokenizer/chat template/EOS。
- 没有 Docker 时列出实际支持替代；不能声称缺容器能力也能跑官方 grader。

## 2. IF 数据/标签

优先复用旧 IF 冻结池及 `final-data/labels/if/labels.jsonl`。通过受控传输，逐文件记录相对路径、SHA256、来源和 revision。若不可获得：

```powershell
# 只使用已下载锁定快照；不在运行时联网补数据
python -m self_curate.preparation.subpool prepare `
  --domain if --input <IF_RAW> --output <IF_POOL> `
  --target <N> --dev-per-group <D> --seed 42 `
  --tokenizer <QWEN_TOKENIZER> --benchmark <IF_BENCHMARK_JSONL>
```

必须保留完整历史；只监督最后 assistant 回答及原生 EOS；历史/user/system/pad 不监督。待标池 `label_status=pending` 不能进入训练；补标后 `attach_labels` 再进入 M1/普通训练。

## 3. 工程 LoRA profile

配置：`configs/ordinary/exp003_framework_lora_smoke.json`

- r8、alpha16、dropout 0、bias none。
- target modules：`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`。
- base 冻结；只训练 LoRA A/B；不改变 base 权重。
- micro1、max_length 2048；Agent context 8192，可显式设 16K。
- 三轮、每轮五次、round_budgets `[2,2,2]`。
- 低并发串行；训练和 NICE 不回落全参路径。
- 跨轮从上轮 adapter 继续训练；新轮 optimizer/scheduler 重置；轮内 resume 恢复完整状态。
- `ModelRef.parameterization` 为 `lora`；base revision、adapter 字节 hash、组合身份、tokenizer/template 贯通 store/服务校验。

## 4. 生成 server bundle

```powershell
python -m self_curate.experiments.ordinary.exp003_bundle make `
  --config configs/ordinary/exp003_framework_lora_smoke.json `
  --output <B>/bundle `
  --pool <IF_POOL> --program <INITIAL_PROGRAM_OR_EMPTY> `
  --bindings <B>/bindings.json --site-module <B>/site.py `
  --model-path <QWEN_4B_LOCAL> --tokenizer <QWEN_TOKENIZER> `
  --endpoint <VLLM_ENDPOINT> --model-id <SERVED_MODEL_ID> `
  --revision <PINNED_REVISION> --skill <IF_SKILL_1> [--skill ...] `
  --initial-adapter <INITIAL_LORA_ADAPTER> --initial-adapter-hash <SHA256> `
  --refresh-module <REFRESH_ADAPTER_MODULE> `
  --if-generator-module <IF_GENERATOR_MODULE> --if-checker-module <IF_CHECKER_MODULE> `
  --if-dev-rows <IF_DEV_JSONL> --if-dev-usage <USAGE_JSON>
```

生成结果默认 `approved=false`，`missing_assets` 明确列出未填项；缺 revision/资产时命令返回非 0，不把 placeholder 当真实。生成后先核验：

```powershell
python -m self_curate.experiments.ordinary.exp002_entry `
  --bundle <B>/bundle/bundle.json --preflight-only --output <B>/preflight
```

preflight 不加载权重、不启动训练；缺 NICE scoring Adam 转移项必须列
`missing_scoring_checkpoint_or_adam`，不得自动 fresh-Adam/零矩/SGD/warmup。

## 5. 首轮评分 Adam（明确阻断）

首轮匹配 LoRA scoring checkpoint 的只读 named Adam 是本实验启动依赖，当前没有真实资产。

执行端必须提供：

1. 同一 LoRA A/B 参数坐标的 scoring checkpoint。
2. named Adam state 文件（含 `exp_avg`、`exp_avg_sq`、`step`）。
3. 参数名/顺序/shape/dtype/numel 清单。
4. 文件 SHA256、模型 identity、来源、hyperparameters、坐标 hash。
5. receipt 通过 `nice_optimizer.create/verify` 的校验。

匹配规则：

- 参数名必须是同一组 LoRA A/B 坐标；顺序显式，不能靠 sorted 名称猜。
- 2-D A/B 矩按坐标 flatten；CPU/分块加载；不拼接全参数 float64 副本。
- 模型/step/dtype/坐标任一不匹配即阻断。
- 评估前后权重/Adam 字节 hash 不变，不调用 optimizer.step。

填好后运行不变；未提供时 B 的状态必须写“代码/本地 tiny 组合完成，真实启动被评分 Adam 资产阻断”。

## 6. 项目自带 adapter

`src/self_curate/experiments/ordinary/framework_adapters.py` 提供：

- `if_development_tasks`：历史/约束/参考答案的 dev task 视图。
- `score_if_development`：真实 checker 输出 → task rows/denominator。
- `build_refresh_adapter`：`SignalService/FocusedRefreshService` → `SkillFocus` → `ExecutionContext`。
- `nice_skill_scores/framework_nice_report`：NICE sample-max → 每技能解释值；主分仍是 batch surrogate，不复制 overall。
- `lora_profile`：r8/alpha16 工程 profile。

执行端只需填资产、endpoint、硬件；不得另写三份业务 Python 工厂。真实 dev 生成器、IF checker 和 scoring Adam 文件仍是资产注入点。

## 7. 启动、resume 与探针

只读探针：

```powershell
python -m self_curate.experiments.ordinary.exp002_entry `
  --bundle <B>/bundle/bundle.json --preflight-only --output <B>/preflight
```

实际运行：

```powershell
python -m self_curate.experiments.ordinary.exp002_entry `
  --bundle <B>/bundle/bundle.json --mode v3 --output <B>/run
```

同 run resume：

```powershell
python -m self_curate.experiments.ordinary.exp002_entry `
  --bundle <B>/bundle/bundle.json --mode v3 --output <B>/run --resume
```

要求：

- 训练前/训练完成未回评/评价后未提交/第三轮恢复都不重复训练、评分、曝光或计费。
- 每轮 `round_policy` 引用当前 accepted model 的真实 dev 报告，不能上一 attempt 的 NICE 代理冒充。
- NICE 改变 best；dev-only 指标改变不改变内层 best。
- best 的确切 batch/training_order/program/hash 进入外层训练。
- 模型身份链 M0→M1→M2→M3 与实际加载路径一致。
- 三角色同版本、独立 memory/task state；历史隔离。
- 服务只停止本 run owned 进程；不杀未知进程。

## 8. 显存与串行策略

- 单份 BF16 base；三角色串行；不加载三份权重。
- micro1、样本完整 2048，不截断。
- Agent context 8192 起，16K 需显式配置。
- LoRA A/B 梯度；只读 Adam CPU/分块加载。
- 阶段释放：NICE/训练/服务串行切换，释放 owned 进程。
- 硬件未知先盘点容量；不能保证任意 24GB 卡成功，不能静默降精度或改公式。

## 9. 结果报告

至少报告：

- 工具调用成功率、程序合法率、证据引用。
- 每轮真实 adapter 身份（dev/refresh/NICE/LoRA）。
- 选集/BatchManifest/评分/训练链和精确 best。
- resume/中断去重、成本 receipt、显存峰值。
- 明确区分：代码完成 / tiny 组合通过 / 真实资产缺失 / 服务器未验收。

## 10. 当前阻断

- 首轮匹配 LoRA scoring Adam 资产未提供。
- 真实 Qwen3-4B 权重/tokenizer/模板、IF 标签、IF checker。
- vLLM/GPU/容器/PEFT 实际训练、LoRA 保存加载恢复、显存峰值。
- 真实 dev 生成和 accepted-model 报告。
