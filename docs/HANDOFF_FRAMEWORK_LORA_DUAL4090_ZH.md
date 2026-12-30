# 双4090 双卡 LoRA 框架短测实施与启动手册（Qwen3-4B）

本手册对应新增的独立配置
`configs/ordinary/exp003_framework_lora_dual4090.json`
（`profile=framework_lora_dual4090`，six-run 键 `lora_dual4090`）。
原单卡 `framework_lora_lab24`、48GB LoRA `framework_lora_smoke` 与
正式全参入口保持原义；本 profile 不改写已有 bundle，也不继承相邻项目配置。

## 0. 首次服务器 bootstrap（2026-12-19 补齐，可直接复制执行）

新增统一入口 `scripts/ordinary/framework_lora_dual4090_bootstrap.py`（需要时也可用
`bash scripts/ordinary/framework_lora_dual4090.sh bootstrap ...`；脚本内部会激活
`LAB24_ENV`/`rsi`）。它复用现有 `rsi` 环境与 `lab24` 资产，不下载模型、数据或
grader 仓库，不重写框架。每一步写入带 SHA256 的回执到项目忽略目录
`lab24/dual4090/...`，失败保留现场；`run`/`resume` 会跳过已校验完成的步骤。
缺项由 `check` 打印具体解决命令，不再要求用户自行提供现场 Python 模块。

### 0.1 资产、模块与 scoring Adam 的合法来源

- **IF checker**：dev 题使用项目内真实可执行模块
  `self_curate.experiments.ordinary.framework_if_checker`，复用冻结 180 题
  `if_dev180` 的逐题提示规则（绑定题目 ID 与 prompt hash，返回
  `{passed, failed_rules, ...}`，显式 `official=false`，不是最终 benchmark
  评分）；三个正式 benchmark 仍走 `grade.py` 的 CPU-only grader 容器 +
  bindings 中固定 digest 的官方 grader 镜像，不跳过、不替代评分。
- **角色 identity**：默认
  `self_curate.experiments.ordinary.framework_site_identity:check_identity`，
  实际请求在线 `/v1/models` 校验服务端确实提供指定 model/LoRA 模块，不是只做
  结构检查的 `default_identity_check`；双卡运行时还会额外校验 base/adapter
  文件指纹、服务归属与 GPU 映射。需要时可用 `FRAMEWORK_ROLE_ENDPOINT` 覆盖
  端点。
- **真实 NICE evaluator**：默认
  `self_curate.experiments.ordinary.framework_nice_evaluator`，复用
  `framework_nice`/`framework_adapters.NICEProductionProvider`/
  `nice_projection`/`if_dev180`。只对当前 accepted LoRA adapter 加载真实模型：
  每题按冻结 M=1 生成、打分、计算 `reward × SUM-NLL` 目标方向；候选样本只在
  被选中时计算 supervised-answer token MEAN-NLL 并经只读 named Adam 变换；
  两边都立即流式 CountSketch(8192, seed=42)，不把全量 LoRA 梯度/图留在显存或
  落盘；缓存身份绑定 model/adapter/base 字节、tokenizer/template、题目内容、
  rollout 配置、checker、loss/supervision、参数坐标、Adam 与投影，缓存命中不
  重复计费。评分前后校验权重/Adam 不变且 `optimizer_step_called=false`。
- **首轮 scoring Adam 的生成（不是零矩/伪 warmup）**：
  首轮 accepted 模型 A0 由 `init-adapter` 生成（冻结 BF16 base + PEFT LoRA
  r8/alpha16，零初始化的合法工程 adapter）。A0 没有训练 Adam 历史，而 NICE
  必须使用与当前 accepted ModelRef 坐标一致的只读 named Adam。bootstrap 的
  `scoring-adam` 步骤在计算卡执行真实 **frozen-weight Adam 矩校准**：
  - 从与 `framework_prepare` 完全相同的冻结训练池（去重、长度 2048 准入、
    排除 dev 与三个 benchmark）按 seed=42 排序取 600 条训练记录；
  - 真实加载 base+A0，在固定 A0 权重上按 `micro=1 × accum32 = global 32`、
    `max_length=2048`、BF16 前向 / FP32 loss、gradient checkpointing 做真实
    assistant-token MEAN-NLL 反向；累计 batch 后按 AdamW 公式更新一阶/二阶矩
    （β1=0.9, β2=0.999, ε=1e-8），共 `600 × 4 epoch` 个样本、每个 epoch
    按 global batch 32 切批；
  - **只更新矩，不调用参数更新/不改变权重**；校准结束校验 base 文件 SHA、
    A0 adapter 文件 SHA 与 LoRA 参数字节 hash 前后完全相同，并记录到
    `lab24/scoring/lora-qwen3_4b/calibration.json`；
  - 输出 FP32 named state 与 `nice-named-adam-v1` receipt，再用
    `export_scoring_asset` 发布 `framework-scoring-adam-asset-v1`
    `lab24/scoring/lora-qwen3_4b/asset.json`，其中 `adam_model_identity`
    必须等于 A0 accepted 组合 `ModelRef.model_hash`（base bytes、tokenizer/
    template、revision 与 adapter fingerprint 全绑定），`adapter_hash` 等于
    A0 adapter 文件指纹。换 adapter/base 或 receipt/state 被篡改立即失败。
  - 说明：这不是修改初始模型或假装训练 checkpoint；它只补齐 NICE 预处理
    所需、与 A0 同坐标的真实 Adam 矩。后续轮次若 accepted adapter 改变，
    evaluator 按新 canonical `model_hash`/`adapter_hash` 在 `by-model/` 或
    `FRAMEWORK_SCORING_ASSET_DIR` 查找各自匹配的 named Adam 资产；缺项明确
    阻断，绝不沿用旧 adapter 矩。
- **初始 adapter**：`adapter` 步骤在缺失时用 `exp003_bundle init_adapter`
  生成 `lab24/initial/qwen3_4b/adapter` 与 `initial-model.json`；若已有 A0 则
  校验 hash 后复用，不覆盖、不重新初始化。
- **benchmark 去污染与 dev**：`inputs` 复用 `dual_bootstrap.prepare_inputs`，
  从已下载原始 IFBench/Multi-IF/IFScale 生成三份冻结题单、确定性排除 ID
  `lab24/dual4090/benchmark-excluded-ids.txt` 与 dev 题单预览；长度与 tokenizer
  回执必须匹配。
- **bindings 与 smoke 循环拆解**：
  1. `prepare-bindings` 生成 `lab24/bindings-qwen3_4b.json`（含 models、
     benchmarks、grader roots/image、storage/project/run_root、asset seal），
     此时 `framework_smoke_passed=false` 是显式草稿；
  2. `prepare-bundle` 使用该 bindings 路径先写新 profile bundle，预检只把
     smoke 字段列为 `pending_before_formal` 而不放行正式启动；
  3. 真实双卡探针在全新目录顺序运行，`verify-smoke` 逐项读取真实 probe 回执
     （preflight、role-service 工具往返与 exact echo、compute-dev reload、
     train-step 2048 更新、nice-contract、自动生成真实 batch 的 nice-score、
     two-card-handoff 清理/显存回落），全部满足才写 smoke receipt 并把
     bindings 更新为 `framework_smoke_passed=true`；随后实例化真实
     `ServerBackend` 验证生产门禁；旧的 provisional bindings 归档保留；
  4. `final-preflight` 不带任何 provisional 开关重新严格预检，必须通过才可
     启动正式 run。正式 `ServerBackend` 从不接受 server smoke 代替 framework
     smoke，也不会在缺 framework smoke 时放行。

### 0.2 服务器可复制命令（从已有 lab24 资产继续）

以下命令在服务器项目根目录执行；先按实际 rsi 环境激活：

```bash
cd "/data/fqzhou/self-curate qz"
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate rsi
export LAB24_ENV="$CONDA_PREFIX"
export LAB24_ROOT="$PWD/lab24"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export DUAL4090_SMOKE_ROOT="$PWD/lab24/dual4090"
export ROLE_PORT=8101 COMPUTE_PORT=8102
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 两张独占卡（4号角色卡 / 5号计算卡；已有 UUID 时直接 export）
export ROLE_GPU_UUID="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
export COMPUTE_GPU_UUID="$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)"
test "$ROLE_GPU_UUID" != "$COMPUTE_GPU_UUID"

# 模型/池/长度默认已位于 lab24 标准路径；若实际位置不同，用环境变量指向现有资产：
export MODEL_PATH="${MODEL_PATH:-$PWD/lab24/assets/models/qwen3_4b}"
export TOKENIZER="${TOKENIZER:-$MODEL_PATH}"
export POOL="${POOL:-$PWD/lab24/if-pool.jsonl}"
export LENGTHS="${LENGTHS:-$PWD/lab24/lengths-qwen3_4b.json}"
export IFBENCH_SOURCE="${IFBENCH_SOURCE:-$PWD/lab24/assets/datasets/ifbench}"
export MULTI_IF_SOURCE="${MULTI_IF_SOURCE:-$PWD/lab24/assets/datasets/multi_if}"
export IFSCALE_SOURCE="${IFSCALE_SOURCE:-$PWD/lab24/assets/ifscale}"
# 官方 grader 根目录（若已放在 lab24/assets/graders/* 会自动发现；否则指向现有固定副本）
export IFBENCH_GRADER_ROOT="${IFBENCH_GRADER_ROOT:-$PWD/lab24/assets/graders/ifbench}"
export MULTI_IF_GRADER_ROOT="${MULTI_IF_GRADER_ROOT:-$PWD/lab24/assets/graders/multi_if}"
export IFSCALE_GRADER_ROOT="${IFSCALE_GRADER_ROOT:-$PWD/lab24/assets/ifscale}"
# 已构建 CPU grader 镜像的不可变 ID（必须是 sha256:... 或 repo@sha256:...）
export GRADER_IMAGE="${GRADER_IMAGE:?export GRADER_IMAGE=<fixed docker image digest>}"
```

先做只读诊断；输出每项 OK/MISSING 和缺项的具体解决命令：

```bash
python scripts/ordinary/framework_lora_dual4090_bootstrap.py check \
  --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
```

执行 CPU 准备（数据/题单/去污染/excluded ids → A0 adapter → scoring Adam →
provisional bindings → bundle → plan）。若 `scoring-adam` 缺失会使用计算卡
真正跑冻结权重 Adam 矩校准（real GPU，不改变 A0/base）：

```bash
python scripts/ordinary/framework_lora_dual4090_bootstrap.py run \
  --root "$LAB24_ROOT" \
  --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json" \
  --steps cpu
```

确认两张卡空闲后运行全部真实双卡探针、smoke 验证与严格 final preflight
（会自动生成真实 dev batch 的 NICE probe 输入，不需要用户提供 pickle；可重复执行，
已完成且回执校验通过的步骤自动跳过，失败现场保留）：

```bash
python scripts/ordinary/framework_lora_dual4090_bootstrap.py run \
  --root "$LAB24_ROOT" \
  --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json" \
  --steps all
# 中断/换 shell 后：恢复同一 root，跳过已完成步骤
python scripts/ordinary/framework_lora_dual4090_bootstrap.py resume \
  --root "$LAB24_ROOT" \
  --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
```

分步执行同名步骤也可单独调用，例如：

```bash
BOOT="python scripts/ordinary/framework_lora_dual4090_bootstrap.py"
$BOOT prepare-inputs --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT prepare-adapter --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT prepare-scoring-adam --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT prepare-bindings --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT prepare-bundle --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT plan --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT run-probes --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
$BOOT step final-preflight --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
```

探针/探针验证的关键输出在 `lab24/dual4090/probes/probe-*/`、
`lab24/dual4090/receipts/framework-smoke-*.json`、`lab24/dual4090/bootstrap-receipts/`、
`lab24/dual4090/bootstrap-state.json`、`lab24/bindings-qwen3_4b.json`。
`check` 在 `ready_for_formal: true` 之前不得启动正式 `run`。全部真实探针通过前，
不得把本地 CPU 检查说成 4090 显存/服务器验收通过。

## 1. 固定协议与禁止项

- 模型：`Qwen/Qwen3-4B`，固定 revision
  `1cfa9a7208912126459214e8b04321603b3df60c`，non-thinking。
- 两张独占 24GB 卡；角色卡只运行三角色共享的 Qwen vLLM 推理服务；
  计算卡负责信号刷新、NICE、外层 LoRA 训练、dev 与 benchmark 推理，
  计算卡各阶段串行。初始实现不并发执行不同算法阶段，只允许角色服务驻留。
- 训练保持 `world_size=1`、`micro_batch_size=1`、
  `gradient_accumulation_steps=32`、`global_batch_size=32`、
  `max_length=2048`、`epochs=1`、边界 `gradient_checkpointing=true`；
  BF16 冻结 base + PEFT LoRA `r=8, alpha=16, dropout=0, bias=none`，
  目标模块为 q/k/v/o/gate/up/down 文本投影，不是 DDP 双卡训练。
- 协议不变：完整英文三角色工作流、3 轮 × 每轮最多 5 次内层、每轮
  `round_policy` + `initial_program`、`skill_conditioned_v1`、10% 初始池
  `K=floor(0.1N)`、每技能 20 题 dev、LoRA NICE `M=1`、32K Agent 上下文
  （预留输出 2048、margin 64）、精确 best manifest、`accept_completed`、
  Initial/Final 三个 IF benchmark `ifbench`/`multi_if`/`ifscale`。
- 禁止量化、缩短训练 2048 或角色 32K 上下文、修改 M/配额/轮次/数据/评分、
  用 fixture/零矩/临时 warmup 冒充真实资产或跳过评分；最终 benchmark 数据
  不进入角色上下文或优化。
- 资源与设备显式配置：`hardware.role_gpu_uuid` 与
  `hardware.compute_gpu_uuid` 必须非空、以 `GPU-` 开头且互不相同。
  临时 `--role-gpu-uuid`/`--compute-gpu-uuid` 在 prepare 时写入新 bundle。

### 默认服务生效参数（实际传入 vLLM 并打印）

角色服务与计算卡 dev/benchmark 服务均使用独立端口与目录：

| 项 | 默认值 |
| --- | --- |
| `backend` / `dtype` | `vllm` / `bfloat16` |
| `max_num_seqs` | `1` |
| `max_model_len` | `32768` |
| `gpu_memory_utilization` | `0.75`（初始值） |
| `max_num_batched_tokens` | `2048`（初始值） |
| `max_lora_rank` | `16` |
| `enable_chunked_prefill` / `enable_tool_calling` | `true` / `true` |
| `tool_parser` | `hermes` |
| 角色服务端口 `port` | `8101` |
| 计算卡服务端口 `compute_port` | `8102` |
| `context_output_reserve` / `context_margin` | `2048` / `64` |
| `required_free_gpu_gb` | `20.0` |

运行时启动注册表/回执记录每个组件的实际 GPU UUID 与 NVML 设备名/总显存：
`run/dual4090/startup-receipt.json`、`role/service-receipt.json`、
`compute/service-receipt.json`、`stages/*.json`、`events.jsonl`、
`gpu-cost.json`。父进程保持 CUDA-free；每个子进程只暴露其负责的一张物理卡
（`CUDA_VISIBLE_DEVICES` 为单个 UUID，子进程内 `cuda:0` 即该卡）。
两卡分别持内核文件租约，端口与目录隔离，只停止本运行时启动的进程。

## 2. 环境与固定资产复用（rsi 环境 / 空格路径项目）

项目和资产路径都要加引号；复用 lab24 已下载的 Qwen、IF 池/长度回执、
bindings、初始 adapter 与 scoring Adam 资产，不重新下载、不复制第二份完整
base、不改已有冻结 bundle。双卡运行目录与单卡 lab24 独立。

```bash
export PROJECT='/data/fqzhou/self-curate qz'
cd "$PROJECT"
# 使用服务器现有的 rsi conda 环境；LAB24_ENV 取 CONDA_PREFIX
conda activate rsi
export LAB24_ENV="$CONDA_PREFIX"
export DUAL4090_SMOKE_ROOT="${DUAL4090_SMOKE_ROOT:-$HOME/framework-lora-dual4090-qwen3-4b}"
mkdir -p "$DUAL4090_SMOKE_ROOT"
export MODEL=qwen3_4b
export JOB_ROOT="${JOB_ROOT:-$DUAL4090_SMOKE_ROOT/jobs/dual4090/$MODEL}"
export ROLE_PORT=8101
export COMPUTE_PORT=8102
```

`bash scripts/ordinary/framework_lora_dual4090.sh env` 会激活同一环境
（若已导出 `LAB24_ENV` 则激活其前缀，否则激活 `rsi` 并把
`LAB24_ENV="$CONDA_PREFIX"`），打印 Python 与关键包版本、执行
`python -m pip check` 并写 `dual4090-packages.txt`；不会自行创建环境或安装包。

复用 lab24 资产（把以下变量指向服务器已有真实路径；缺一即阻断）：

```bash
# 复用 lab24 已下载 Qwen3-4B 目录、IF 池、长度回执、bindings、初始 adapter
export MODEL_PATH="${MODEL_PATH:-/path/to/lab24/assets/models/qwen3_4b}"
export TOKENIZER="${TOKENIZER:-$MODEL_PATH}"
export POOL="${POOL:-/path/to/lab24/if-pool.jsonl}"
export LENGTHS="${LENGTHS:-/path/to/lab24/lengths-qwen3_4b.json}"
export BINDINGS="${BINDINGS:-/path/to/lab24/bindings-qwen3_4b.json}"
export BENCHMARK_IDS="${BENCHMARK_IDS:-/path/to/lab24/benchmark-excluded-ids.txt}"
export INITIAL_ADAPTER="${INITIAL_ADAPTER:-/path/to/lab24/initial/qwen3_4b/adapter}"
export INITIAL_ADAPTER_HASH="${INITIAL_ADAPTER_HASH:?必须来自該 initial-model.json 的 adapter_hash}"
export SCORING_ASSETS="${SCORING_ASSETS:-/path/to/lab24/scoring/lora-qwen3_4b/asset.json}"
```

若 lab24 尚未生成初始 adapter 或 scoring asset，直接运行上面的
`framework_lora_dual4090_bootstrap.py run --steps cpu`：它使用既有
`exp003_bundle init_adapter` 生成/校验 A0，并用真实冻结权重 Adam 矩校准生成
匹配的 `nice-named-adam-v1` 收据与 `asset.json`；不重新下载模型，也不覆盖已有
adapter。手工命令与生成细节见第 0 节。
`scoring_assets` 必须绑定当前 accepted 角色模型身份（`adam_model_identity`
等于 accepted `ModelRef.model_hash`，adapter hash 一致），不得用零矩、随机
warmup 或其他 adapter 的 Adam 代替。

现场模块已由项目提供真实实现，不需要用户另写或提供占位模块；bootstrap
默认使用：

```bash
export ROLE_IDENTITY_CHECK="${ROLE_IDENTITY_CHECK:-self_curate.experiments.ordinary.framework_site_identity:check_identity}"
# 仅当使用旧 bundle/手工脚本时才需要显式导出；新 bundle 已直接写入以下真实模块：
# framework_if_checker（dev 规则检查）与 framework_nice_evaluator（真实 NICE）
export FRAMEWORK_IF_CHECKER_MODULE="${FRAMEWORK_IF_CHECKER_MODULE:-self_curate.experiments.ordinary.framework_if_checker}"
export FRAMEWORK_NICE_MODULE="${FRAMEWORK_NICE_MODULE:-self_curate.experiments.ordinary.framework_nice_evaluator}"
```

`bindings` 必须包含 `framework_smoke_passed=true` 且
`framework_smoke_receipt.profile == framework_lora_dual4090`、
`world_size=1`、`parameterization=lora`、模型身份/asset seal 一致的真实收据，
以及 `benchmarks.ifbench`、`benchmarks.multi_if`、`benchmarks.ifscale`
的冻结任务路径/哈希和真实 grader 镜像/根目录；缺项会在预检/运行前明确阻断。

从服务器实际 GPU 查询两张空闲卡（不要硬编码卡号；选两张不同的独占卡）：

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,compute_mode \
  --format=csv,noheader
export ROLE_GPU_UUID="${ROLE_GPU_UUID:?从上面选择第一张独占24GB卡的 GPU-... UUID}"
export COMPUTE_GPU_UUID="${COMPUTE_GPU_UUID:?从上面选择另一张独占24GB卡的 GPU-... UUID}"
[[ "$ROLE_GPU_UUID" != "$COMPUTE_GPU_UUID" ]] || { echo "UUID must differ" >&2; exit 2; }
```

## 3. prepare / plan / preflight

准备新 profile bundle（不要改已有 lab24 或旧冻结 bundle）：

```bash
bash scripts/ordinary/framework_lora_dual4090.sh prepare
bash scripts/ordinary/framework_lora_dual4090.sh plan
```

等价核心命令（脚本已封装；`--role-gpu-uuid` 与 `--compute-gpu-uuid` 会写入
新 bundle 的 `hardware` 并保留 `resources.gpus=2`、训练 `world_size=1`）：

```bash
BENCH_ARGS=()
while IFS= read -r id; do
  [[ -n "$id" ]] && BENCH_ARGS+=(--benchmark-id "$id")
done < "$BENCHMARK_IDS"
python -m self_curate.experiments.ordinary.framework_prepare \
  --config configs/ordinary/exp003_framework_lora_dual4090.json \
  --output "$JOB_ROOT/qwen3_4b-lora_dual4090" \
  --rows "$POOL" --lengths "$LENGTHS" \
  --model-path "$MODEL_PATH" --tokenizer "$TOKENIZER" --bindings "$BINDINGS" \
  --world-size 1 \
  --role-gpu-uuid "$ROLE_GPU_UUID" --compute-gpu-uuid "$COMPUTE_GPU_UUID" \
  "${BENCH_ARGS[@]}" \
  --role-identity-check "$ROLE_IDENTITY_CHECK" \
  --model-key qwen3_4b --model-family qwen3 \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --skill format --skill lexical --skill length --skill case \
  --skill language --skill punctuation --skill composition \
  --skill required_content --skill boundary \
  --role-endpoint "http://127.0.0.1:${ROLE_PORT}/v1" --role-model-id lora-role \
  --initial-adapter "$INITIAL_ADAPTER" --initial-adapter-hash "$INITIAL_ADAPTER_HASH" \
  --scoring-assets "$SCORING_ASSETS"
python -m self_curate.experiments.ordinary.exp003_six_run plan \
  --root "$JOB_ROOT" --models qwen3_4b --profiles lora_dual4090
python -m self_curate.experiments.ordinary.exp003_six_run validate \
  --plan "$JOB_ROOT/plan.json"
```

准备输出：`$JOB_ROOT/qwen3_4b-lora_dual4090/bundle/bundle.json`、
`prepare.json`、`preflight/server-preflight.json`；plan 条目只有
`qwen3_4b-lora_dual4090`（资源 `2 GPU / 24GB`，训练 `world_size=1`）。
`prepare.json` / preflight 若列出 `missing_assets` 或非 ready，先补齐真实
资产；缺项只能报告 blocked，不能修改旧 bundle 或用占位代替。

## 4. 双卡服务器探针（独立目录，不写正式 run）

每个探针在独立 `PROBE_DIR` 顺序执行；本地 CPU 检查不能替代服务器真实探针。
先执行一次 preflight，后续子命令沿用同一 `PROBE_DIR`：

```bash
export BUNDLE="$JOB_ROOT/qwen3_4b-lora_dual4090/bundle/bundle.json"
export PROBE_DIR="$DUAL4090_SMOKE_ROOT/probes/dual4090-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$PROBE_DIR"

bash scripts/ordinary/framework_lora_dual4090.sh probe preflight
bash scripts/ordinary/framework_lora_dual4090.sh probe role-service
bash scripts/ordinary/framework_lora_dual4090.sh probe compute-dev
bash scripts/ordinary/framework_lora_dual4090.sh probe train-step
bash scripts/ordinary/framework_lora_dual4090.sh probe nice-contract
# 真实 NICE 评分探针由 bootstrap 的 probe-nice-input 步骤从冻结池/dev 自动生成：
#   $BOOT step probe-nice-input --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
#   $BOOT step probe-nice-score --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"
# 手工调用时也可传入 bootstrap 生成的 nice-probe-input.pkl（--input-pickle），不需要用户自造 pickle：
# bash scripts/ordinary/framework_lora_dual4090.sh probe nice-score --input-pickle <bootstrap 生成的 nice-probe-input.pkl>
bash scripts/ordinary/framework_lora_dual4090.sh probe two-card-handoff
```

探针内容与验收点：

- `preflight`：校验配置、双 UUID 不同、NVML 设备名/总显存/空闲显存/无进程、
  两个端口空闲、BF16 模型、dev 题单、模块/checker/scoring 资产/模板与
  `tool_parser=hermes`；输出各组件实际 GPU 映射与默认生效服务参数。
- `role-service`：在角色卡按精确参数启动自有 vLLM，发送完整真实 dev 行组成的
  接近最大合法上下文请求，加入 system/tools/messages 估算 token，确认
  `输入 + tools/system + output reserve(2048) + margin(64) <= 32768`；
  验证真实 tool_calls 往返并记录两卡 NVML 峰值、CPU 内存与退出后回落。
- `compute-dev`：在计算卡启动 dev 服务并完成真实 dev 请求；可带
  `--second-adapter`/`--second-adapter-hash` 验证真实 adapter 切换前后指纹；
  不带时只验证同 adapter unload/load 契约并明确记录（不伪造第二 adapter）。
- `train-step`：在计算卡独立子进程执行真实 2048 长度 LoRA
  forward/backward/AdamW step，记录 Torch allocated/reserved 峰值、两卡 NVML
  峰值、base 前后指纹不变、子进程退出与显存回落。
- `nice-contract`：核对真实 `framework_nice_evaluator`（或环境变量覆盖的真实
  模块）与 `scoring_assets` 对 accepted `ModelRef`（`adam_model_identity` 与
  adapter hash）的身份契约；`nice-score` 使用 bootstrap `probe-nice-input` 从
  冻结训练池真实选中样本与冻结 dev 题单生成真实 request/batch pickle，在计算卡
  子进程执行真实 NICE 评分（真实 rollout/checker/autograd/只读 Adam/投影），
  否则明确 blocked，不制造分数/零矩。
- `two-card-handoff`：同时驻留角色卡与计算卡服务，核对两服务 PID 分别只出现
  在各自 UUID；两卡同时发请求；停止计算卡服务后确认计算卡进程/显存回落、
  角色服务仍存活且可请求；再清理角色服务并记录采样。
- 任何 OOM/失败回执保存在探针目录，不自动重启或改协议；只有真实探针全部
  通过后才宣布可以在服务器启动完整运行。真实资产/依赖缺失必须逐项列出。

## 5. Initial / run / resume / Final

Initial（SFT 前，独立 benchmark 输出目录，不写 V3 角色上下文）：
```bash
bash scripts/ordinary/framework_lora_dual4090.sh initial
```
后台 tmux 与日志（单条启动命令；先确保上面环境变量已在当前 shell 导出）：
```bash
tmux new-session -d -s dual4090-qwen3-4b "cd '/data/fqzhou/self-curate qz' && export PATH='$PATH' LAB24_ENV='$LAB24_ENV' DUAL4090_SMOKE_ROOT='$DUAL4090_SMOKE_ROOT' JOB_ROOT='$JOB_ROOT' MODEL='$MODEL' ROLE_GPU_UUID='$ROLE_GPU_UUID' COMPUTE_GPU_UUID='$COMPUTE_GPU_UUID' ROLE_PORT='$ROLE_PORT' COMPUTE_PORT='$COMPUTE_PORT' PYTHONPATH='$PYTHONPATH' && bash scripts/ordinary/framework_lora_dual4090.sh run >> '$DUAL4090_SMOKE_ROOT/run.log' 2>&1"
tmux attach -t dual4090-qwen3-4b
tail -f "$DUAL4090_SMOKE_ROOT/run.log"
tail -f "$JOB_ROOT/qwen3_4b-lora_dual4090/run/progress.log"
tail -f "$JOB_ROOT/qwen3_4b-lora_dual4090/run/dual4090/events.jsonl"
```
前台运行（同样命令）：
```bash
cd '/data/fqzhou/self-curate qz'
export DUAL4090_SMOKE_ROOT JOB_ROOT MODEL ROLE_GPU_UUID COMPUTE_GPU_UUID ROLE_PORT COMPUTE_PORT LAB24_ENV PYTHONPATH
bash scripts/ordinary/framework_lora_dual4090.sh run
```
中断后在同一 `JOB_ROOT`、同一双 UUID 与同一 bundle/run 目录恢复（不得重复
prepare/bundle 或覆盖 state）；会从 state 权威 current_model 重建角色/计算
服务，验证 adapter/base 指纹，不重复已完成训练：
```bash
bash scripts/ordinary/framework_lora_dual4090.sh resume
```
tmux 单条恢复命令：
```bash
tmux new-session -d -s dual4090-qwen3-4b-resume "cd '/data/fqzhou/self-curate qz' && export PATH='$PATH' LAB24_ENV='$LAB24_ENV' DUAL4090_SMOKE_ROOT='$DUAL4090_SMOKE_ROOT' JOB_ROOT='$JOB_ROOT' MODEL='$MODEL' ROLE_GPU_UUID='$ROLE_GPU_UUID' COMPUTE_GPU_UUID='$COMPUTE_GPU_UUID' ROLE_PORT='$ROLE_PORT' COMPUTE_PORT='$COMPUTE_PORT' PYTHONPATH='$PYTHONPATH' && bash scripts/ordinary/framework_lora_dual4090.sh resume >> '$DUAL4090_SMOKE_ROOT/run.log' 2>&1"
```
Final（完成三轮 V3 后，读取 `run/v3-state.json` 的 `current_model`；要求
`complete=true`；benchmark 独立目录/独立 receipt，结果不进入角色上下文）：
```bash
bash scripts/ordinary/framework_lora_dual4090.sh final
```
最终 benchmark 命令仅复用现有冻结 `ifbench`/`multi_if`/`ifscale` 任务、
模板、checker/grader 资产与 `ServerBackend.evaluate`；缺任务/grader 会阻断。
日志/状态位置：`run.log`、`run/progress.log`、
`run/dual4090/events.jsonl`、`run/dual4090/startup-receipt.json`、
`run/dual4090/stages/*.json`、`benchmarks/{initial,final}/summary-*.json`。

## 6. OOM/失败、目录隔离与成本口径

- 所有阶段严格串行；计算卡任一模型阶段退出后必须通过 NVML 确认进程清空与
  空闲显存达到阈值才进入下一阶段；仅清理本作业启动的进程，绝不终止未知进程。
- OOM/失败先保存诊断：`run/dual4090/stages/<stage>.failure.json`、
  `run/dual4090/service-failure-*.json`、`capacity-retry.json`，包含两卡
  NVML 进程/显存、CPU 内存、已持久化 state 路径和允许调整项。
- 服务启动 OOM 最多允许**一次**有记录容量参数重试（`capacity-retry.json`）：
  仅把 `gpu_memory_utilization` 降低 0.05（不低于 0.50），或必要时把
  `max_num_batched_tokens` 减半（不低于 512）；不改变 `max_num_seqs=1`、
  `max_model_len=32768`、训练 2048、数据、配额、M、评分与数值算法。
  仍失败即明确 blocked 资源不足并停止，不无限重启/重训。
- 双卡目录独立于 lab24：角色服务 `run/dual4090/role/`、计算服务
  `run/dual4090/compute/`、stage/worker 回执在 `run/dual4090/`。
- `run/dual4090/gpu-cost.json` 的 `gpu_hours` 按每张卡实际租约/驻留秒数
  分别记录后求和，每张卡只计一次，并明确 `basis`；美元成本缺失记为
  `monetary_cost=null`、`monetary_cost_status="missing"`，不把训练子收据重复
  叠加，也不以双卡 wall time 混算。
- 核心状态/评分/证据写入失败直接报错；观测显示降级仅影响终端进度显示/
  `progress.log`，不会吞训练、评分、状态、成本或证据写入错误。

## 7. 本地定向验收与服务器待办

本地定向 CPU/fake 设备验收（只证明接口/路由/拒绝/恢复/观测逻辑，不证明
4090 显存、真实 vLLM/NICE/训练）：

```bash
cd '/data/fqzhou/self-curate qz'
PYTHONPATH='src;runs;runs/jiter_shim;runs/qwen3-rerun-review/cpu-deps;runs/role-harness-deps' \
  python runs/check_dual4090_framework.py
PYTHONPATH='src;runs;runs/jiter_shim;runs/qwen3-rerun-review/cpu-deps;runs/role-harness-deps' \
  FRAMEWORK_PROFILE=lora FRAMEWORK_FAMILY=qwen3 python runs/check_framework_composition.py
```

结果分别保存在 `runs/dual4090-check-<时间>/results.json` 与
`runs/framework-lora-qwen3-composition/`；新 CPU 检查根仅保存本地 fake
证据。它验证：双卡路由（角色/计算 UUID 与端口）、计算卡串行与重叠拒绝、
refresh/NICE 子进程只在计算卡、角色驻留、compute-dev 切换且训练后角色不
提前切换、adapter 指纹/base 不变、重复 UUID 与错误设备拒绝、一次容量重试、
state 恢复不重复训练、观测不进入角色 payload、两卡租约释放、`gpu_hours`
口径与缺失美元成本。

服务器仍待真实验收（未完成前不得宣称 4090 显存通过）：真实双 24GB 卡与
NVML 空闲/峰值、真实 vLLM 参数组合（0.75/2048/chunked prefill/32K/tool
parser）、接近 32K 的完整真实 tool 往返、真实 2048 LoRA step、真实 NICE
评分模块/ Adam 资产及 dev 切换、双卡同时驻留资源交接、真实 bindings smoke
收据/seal、真实 checker/identity/NICE 模块、Docker grader 镜像与服务器
wheel/依赖解析。任一项缺失或探针失败都必须报告 blocked 与具体缺项。


## 9. 本地 CPU 契约验收（2026-12-19 bootstrap 补齐）

新增 `runs/check_dual4090_bootstrap.py`，本地 tiny Qwen3 真实 autograd CPU
验收以下契约（不是真实 Qwen3-4B/4090/vLLM/官方 grader 验收）：项目默认
identity/IF checker/NICE/Adam 模块可导入；冻结权重 Adam 矩校准产生真实
`nice-named-adam-v1` + `framework-scoring-adam-asset-v1` 且权重/base/adapter
字节不变、篡改拒绝；真实 NICE evaluator 对 20 条技能 dev 任务与选中样本给出
comparable 报告、只读权重、缓存命中不重复计费、模型/adapter 不匹配拒绝；
provisional bindings → bundle → preflight 只显示 pending smoke，真实
`ServerBackend` 在无 framework smoke 时拒绝，更新为 framework smoke 后生产
门禁与严格 preflight 接受；plan 生成与 `check` 缺项诊断命令输出。

```bash
PYTHONPATH="src;runs" python runs/check_dual4090_bootstrap.py
```

最新日志/结果：`runs/check_dual4090_bootstrap_latest.log` 与
`runs/bootstrap-check-*/results.json`（16 checks）。继续保留既有双卡 fake 检查
`PYTHONPATH="src;runs;runs/jiter_shim;runs/qwen3-rerun-review/cpu-deps;runs/role-harness-deps"
python runs/check_dual4090_framework.py` 与单卡回归
`python runs/check_lab24_framework.py`。真实服务器探针仍由用户执行第 0 节命令。


## 8. 双卡子进程设备、Ray 隔离与监控审计

- 每个子进程（vLLM 服务、训练、refresh/NICE/dual_worker）在导入 torch/vLLM 前设置自己的 `CUDA_VISIBLE_DEVICES` 为单个物理卡 UUID，清除共享 `RAY_ADDRESS`/`RAY_CLUSTER_ADDRESS`/`RAY_JOB_ID` 并隔离 `RAY_TMPDIR`；父进程保持 CUDA-free。
  ?? vLLM/??/refresh/NICE/??/????????????????
  ???? `RAY_ADDRESS`/`RAY_CLUSTER_ADDRESS`/`RAY_JOB_ID` ??????
  ???? `RAY_TMPDIR`??????????? `CUDA_VISIBLE_DEVICES`
  ?? UUID????? `cuda:0` ?????????????????? Ray
  ???
- ?????run/bench/probe ????site ?????? CUDA ?????
  `CUDA_VISIBLE_DEVICES=""`?vLLM ???`torch.distributed.run` ???
  dual_worker Torch/NICE/refresh ?????? train-step/nice-score/vLLM
  ???? CPU grader ?????????????????grader ????
  `-e CUDA_VISIBLE_DEVICES=`?`-e NVIDIA_VISIBLE_DEVICES=`???? GPU?
- ?????????? `role_gpu_uuid`/`compute_gpu_uuid` ?? UUID ??
  NVML????????`startup-receipt.json`?`stages/*.json` ??
  `monitored_gpu_uuids`?`queried_gpu_uuids`?`observed_pids`?
  `monitor_thread_stopped` ??? `nvml_before/after/sampling`??????
  ??????/???????????????? NVML ???/?????
  `close()` ?????????????/??????????????????
- ???????????? GPU UUID ???`role-service`?`compute-dev`?
  `two-card-handoff` ? `process_gpu_mapping`/`process_gpu_mapping_before_stop`/
  `process_gpu_mapping_after_stop` ???? NVML pid???????? pid?
  `in_owned_process_group`?`all_processes_owned`?`foreign_pids`?????
  UUID?????????????????????????????????
  `train-step`/`nice-score` ??????? PID/? PID?`CUDA_VISIBLE_DEVICES`
  ????? pid?????????????????????`cleanup_verified`
  ?????????????????????????/??????

## 首次服务器 bootstrap（现行入口）

统一入口为 `python scripts/ordinary/framework_lora_dual4090_bootstrap.py`
（完整命令见第 0 节）。旧的 `bash scripts/ordinary/framework_lora_dual4090.sh bootstrap`
现在转发到该入口；`dual_bootstrap.py` 仍作为其调用的离线 CPU 数据准备组件。
先运行 `check` 查看缺项和具体解决命令；`run --steps cpu` 准备输入/adapter/scoring
Adam/provisional bindings/bundle/plan；`run --steps all` 或 `resume` 运行真实双卡
探针、自动生成真实 NICE probe 输入、验证 smoke、更新 bindings 并执行严格
final preflight。真实 grader 根目录、`GRADER_IMAGE` 和 GPU 探针仍是服务器验收项。

### 2026-12-18 lab dev180
Opt in with FRAMEWORK_IF_CHECKER_MODULE=self_curate.experiments.ordinary.if_dev180 only for the lab format smoke. Run python -m self_curate.experiments.ordinary.if_dev180 lab24 to verify the split. check(task, answer) binds ID and user prompt, returns passed and failed_rules. Partial surface rules only, including heuristic language, segmentation and inferred lowercase for the chess task. No semantic grading, official benchmark use or formal reward validation. CPU replay matched 180 tasks, rejected 180 empty answers and accepted 101 supplied responses. Server and Adam remain unverified.

Lab only, 2026-12-18. With rsi active and ROLE_GPU_UUID and COMPUTE_GPU_UUID set, run python scripts/ordinary/check_dual4090_all.py from the project. See lab24/dual4090/audit-*/summary.json. Only supply a trusted local NICE_PROBE_INPUT pickle. Uses isolated probe outputs and the dev180 proxy by default. No formal run. CPU missing-input propagation tested, hardware pending.

Dual4090 lab diagnostics. When formal assets are absent but hardware checks pass, check_dual4090_all.py runs isolated hardware-only train-step (one disposable update on an admitted training row), role-service, compute-dev and two-card-handoff. Rechecks both devices and ports before each probe. No dev answer in generation input. See audit-*/hardware and hardware-*.log. A blocked formal preflight still exits nonzero. CPU mocked dispatch tested only.

2026-12-19 Dual4090 lab only. The audit and shell launcher default VLLM_USE_FLASHINFER_SAMPLER=0 because nvcc rejected --compress-mode=size in FlashInfer sampling JIT. Explicit 1 opts back in. Record sampler choice for reproducibility. Real GPU verification pending.

Dual4090 audit --services-only checks three hardware services only. Each checks its own ports with bounded wait and Linux SO_REUSEADDR. Exit zero in this mode covers only these three probes. Windows socket check passed. Linux GPU pending.

2026-12-19 Dual4090 original Qwen3-4B uses hermes and non-thinking probe messages. python scripts/ordinary/check_dual4090_all.py --role-only checks automatic lookup, arguments and nonce return only. Mocked HTTP checks passed. GPU validation pending.

Dual4090 role probe wraps the full dev prompt as inert JSON. First request uses auto, second disables further tools and requires a stopped exact random echo after stripping whitespace. CPU mocked positive and four negative cases passed. GPU pending.

Dual4090 role-only update. Separate longest fitting dev generation (role-dev-generation.json, capacity only) from standalone auto lookup and exact nonce echo (role-lookup.json). Both required. No combined long-context tool-use claim. Mock checks only.

Dual4090 role-lookup.json separates tool_result_seen from exact_echo. The latter remains mandatory. reply_shape masks the random value. CPU mocked checks only.

2026-12-19 实验室 xiao 续跑请先读 [现场状态、恢复环境及角色复测命令](DUAL4090_RESUME_ZH.md)。

### 2026-12-19 xiao 双卡 IF 本地判分选项

仅本地双卡短测可显式设置 `export DUAL4090_IF_GRADER=local_python`。在已激活 rsi 的项目根目录执行 `python -m self_curate.experiments.ordinary.lab_if_grader check`。三仓库应在 lab24/assets/graders/{ifbench,multi_if,ifscale}，使用手册锁定的提交。检查会读取冻结题单并分别用第一题和诊断文本调用判分器，日志在 lab24/dual4090/logs/local-grade-*.log。不会生成正式分数。判断 IFScale 完整性时检查 src/inputs/pruned_rules.csv。保持该变量贯穿 bindings、Initial、Final。默认 Docker 模式不变。
本地模式仅支持三个可信 IF 源，使用独立 CPU Python 进程，环境变量白名单、临时 HOME、不可见 GPU，无容器级网络或文件隔离。不要用于代码评测。容器一致性及服务器判分仍待验证。

Dual4090 local IF grader supports DUAL4090_GRADER_PYTHON pointing to a dedicated Python venv with system site packages, and NLTK_DATA pointing to lab24/nltk_data. IFBench imports the nested package from a disposable copy to keep the checkout clean. Mocked CPU import tested. Server pending.

2026-12-19 xiao 已完成 scoring-adam、bindings、bundle、plan，三个 IF 本地样题通过。首次 preflight-a1 因启动器日志占用空目录而阻断。两级 preflight 启动日志现与输出目录同级，CPU 子进程已验证空目录与旧日志保留。上传 framework_dual4090_bootstrap.py 后在原 screen 执行 python scripts/ordinary/framework_lora_dual4090_bootstrap.py resume --root "$LAB24_ROOT" --steps probes，等待服务器验证。

Dual4090 bootstrap and shell launcher preserve existing proxy exclusions and bypass local vLLM endpoints. Server direct health 200 vs proxied 502. Allow the old health timeout to clean up before resume --steps probes. Local urllib bypass test passed.

## 双 4090 信号刷新（可选）

在两张已绑定的卡均可用时，启动前导出 `DUAL4090_REFRESH_GPUS=2`。默认 1。仅用于默认刷新服务且未另设全池硬上限的双卡配置。按 token 负载分片，暂时停止本作业角色服务，两个单 UUID 子进程各加载冻结模型，按输入顺序合并并保留各自的成本回执。下次角色请求按需重启服务。单个样本仍须适合单卡。CUDA 冻结批次在设备上分块做全词表 FP64 统计，浮点归约可能有末位差异。子进程传输时重建成本事件索引，指标来源按当前模型匹配。不要在运行中覆盖源码或跨已提交轮次切换信号实现。两条 [refresh] GPU= 日志分别列出 PID 和 worker.log，进度为各分片独立计数。仅本地 CPU 子进程验证，实际显存及速度待服务器确认。

2026-12-20 双4090按轮数目配额打包。旧 2048 × 1.9 监督 token 上限会截短整批，执行时改用配额与序列长度推导的宽窗口，在 NICE 前校验精确条数和主技能标签覆盖。首轮首尝试若存在已明确不可比的短批，可用 DUAL4090_RETRY_SHORT_OPERATION 指定原 operation_hash 配合原分片数 resume。校验刷新产物后复用，旧证据保留在原目录，重试写入 attempt-01-quota-retry。不可比报告不参与选优。CPU 验收，真实服务器恢复待测。

## 2026-12-20 双 4090 并行选项

仅用于 framework_lora_dual4090。旧单卡训练探针只证明单卡能跑，以下并行扩展需要现场验收。已有进程运行期间请保持源码不变。首次外层训练尚未创建训练请求时可启用，后续恢复沿用完全相同的开关和卡序。

```bash
export DUAL4090_REFRESH_GPUS=2
export DUAL4090_NICE_GPUS=2
export DUAL4090_TRAIN_GPUS=2
```

各项默认 1。并行阶段开始前释放本作业的角色服务，下一次角色调用再加载。角色和 Dev/benchmark 服务仍独立单卡。启动日志记录各阶段 GPU 数，startup-receipt.json 记录 UUID。两卡都须已获分配且可独占使用。

- NICE 使用内置 LoRA M=1 评分器。按任务缓存键分配唯一写入者，样本按 manifest 奇偶位置分片。两子进程完成后在计算卡按原序只读归并，缺失或损坏即失败。新梯度与命中次数取分片计数之和，阶段总耗时看管理器回执。worker.log 的 [NICE] shard=0/1 记录进度。
- 外层训练采用 torchrun 两个 DDP rank，共同可见两张授权卡，按 LOCAL_RANK 选择设备。冻结基座，每卡一份模型。micro1 × 2 × 16 = global32。按 manifest 顺序交错读取，取代旧训练器的按长度分组。按全局更新的实际监督 token 数归一化。奇数末尾补一个零损失同步位置，不计曝光。987 条单 epoch 应为 31 次更新，末次 27 条。检查 training-recipe.json、checkpoint 内 training-cost.json、两个 rank 的 RNG 文件以及恢复。训练身份包含新拓扑，单卡旧训练请求或断点禁止换拓扑继续。
- 本地仅验证 CPU Gloo 梯度与模拟 NICE 缓存分片。需实测双 4090 NCCL、BF16、峰值显存、服务切换及训练恢复。

2026-12-20 双卡 LoRA 已有任务可设置 DUAL4090_SERIAL_UUID 为原角色卡完整 UUID，使用 framework_lora_dual4090.sh resume。串行切换角色、评测、刷新、NICE 和单卡训练，脚本将三项 GPU 数设为 1。保留原计划，禁止此模式重建或运行双卡探针。仅通过 CPU 模拟设备检查，真实单卡峰值和恢复待验。

2026-12-20 单卡首轮已发布 NICE 恢复。保留 DUAL4090_RETRY_SHORT_OPERATION，设置 DUAL4090_RESUME_LEVAL_BATCH 为已发布的首轮 quota-retry 批次 ID 后执行 resume。保留原报告、工具消耗，验证原预算前缀和发布哈希，缺失时阻断。CPU 校验刷新缓存后从 Leval 重新读证据。leval-report.json 的 skill_feedback 按技能内非零最大值均值升序，以批次等权均值比较。每技能取最低四分之一向上取整，分数并列按 ID。完整追踪写 leval-skill-paths.json，记录节点参数、输出位置与 Lexec 决策，位置不代表指标排名。证据不全只报告已核实聚合结果，no_trace 不输出路径。CPU 结构、旧回执、模拟设备检查通过，真实服务器恢复待验证。


## 2026-12-20 框架决策与恢复复核

探针通过后仍需检查有效训练配置的 approved 和当前 adapter 对应的 named Adam。不得用 A0 评分资产冒充 A1。训练后核对 round-N/post-training-dev/evaluation.json 和下一轮 adapter_hash。复盘失败后按原运行目录恢复，保留已发布 NICE 和梯度缓存。旧 dev 报告缺少内容绑定时可能需要重新评测。


## 2026-12-20 分技能执行与程序溯源

正式技能分支规则和配额算法已更新。旧合并技能链及旧预算身份不保证兼容。保留旧运行及已发布 NICE，使用原版本复核旧证据。新协议另建运行目录，不覆盖旧回执。

## 2026-12-21 Serial role preload
The single-GPU launcher defaults DUAL4090_PRELOAD_ROLE to 1. Site attachment starts the existing owned role service after startup validation. Role requests reuse this service. Existing serial stage entry stops it before compute work. Set DUAL4090_PRELOAD_ROLE=0 to disable. CPU checks passed for serial-only activation, disabled mode, and startup failure cleanup. Real GPU service and stage transitions remain server acceptance work. Residency does not reserve the device against other users.