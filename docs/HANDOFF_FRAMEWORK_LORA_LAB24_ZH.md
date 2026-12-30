# 框架 LoRA 单机 24GB 实验室启动交接（Qwen3-4B）

本文件只说明显式选择的
`configs/ordinary/exp003_framework_lora_lab24.json`
（profile `framework_lora_lab24`，`exp003_six_run` 键 `lora_lab24`）。
原来的 48GB LoRA 入口 `exp003_framework_lora_smoke.json` 与全参入口
`exp003_framework_full_smoke.json` 保持不变。

## 1. 固定范围与禁止项

- 模型：`Qwen/Qwen3-4B`，原 revision
  `1cfa9a7208912126459214e8b04321603b3df60c`，非 thinking。
- 单卡 BF16 冻结基座 + PEFT LoRA：`r=8, alpha=16, dropout=0, bias=none`，
  目标模块为 q/k/v/o/gate/up/down 文本投影；base 不更新。
- 训练：`micro_batch_size=1`，`gradient_accumulation_steps=32`，
  `global_batch_size=32`，`max_length=2048`，`epochs=1`，
  `gradient_checkpointing=true`，`last_assistant_only_v1`。
- 协议不变：完整英文三角色工作流、3 轮 × 每轮最多 5 次内层、
  每轮先 round_policy 再 initial_program、`skill_conditioned_v1`、
  10% 初始池 `K=floor(0.1N)`、配额 `[q,q,K-2q]`、每技能 20 题 dev、
  LoRA NICE `M=1`、32K Agent 上下文、完整阶段卡和本轮 history。
- 保留 Initial（SFT 前）、每轮 dev、三个 IF benchmark
  `ifbench`/`multi_if`/`ifscale` 的独立 final 评测；最终 benchmark 不进入
  优化或角色上下文。`exp003_six_run run` 只运行 V3，最终 benchmark 必须由
  现场按同一冻结题单/模板/checker/grader 单独执行并核对回执。
- 禁止量化、缩短 2048 训练长度或 32K 角色窗口、修改 M=1、跳过评分、
  用 tiny/fixture 冒充、用零矩或临时 warmup 代替 scoring Adam。
- 低显存选项只做阶段串行和显存管理，不改变算法、数据、配额和身份。

## 2. 依赖与环境（普通用户 SSH）

使用独立的 `conda create -p` 环境、独立工作目录和独立 `SMOKE_ROOT`。
不要修改共享账号的 base、全局 conda/pip 配置、其他人的作业或共享缓存；
凭据只放环境变量，不写入配置、日志、镜像或结果包。

```bash
export SMOKE_ROOT="${SMOKE_ROOT:-$HOME/framework-lora-lab24-qwen3-4b}"
mkdir -p "$SMOKE_ROOT"
export LAB24_ENV="$SMOKE_ROOT/conda-env"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -p "$LAB24_ENV" python=3.11 pip -y
conda activate "$LAB24_ENV"
python -m pip install '.[server,ordinary]'
python -m pip check
python -m pip freeze > "$SMOKE_ROOT/framework-packages.txt"
```

也可以执行封装脚本：

```bash
bash scripts/ordinary/framework_lora_lab24.sh env
```

`pyproject.toml` 当前固定/要求的核心版本是 Python `>=3.11`、
`torch>=2.1`、`transformers==5.22.0`、`vllm==0.34.0`、`peft==0.22.0`、
`accelerate==1.16.0`、`smolagents==1.26.0`、`openai==3.57.0`、
`nvidia-ml-py>=12`。本地 CPU 环境不能验证这些服务器端 wheel 与 CUDA/
驱动是否能同时解析；服务器必须记录 `pip check`、实际版本和镜像 digest。
若出现冲突，报告具体包而不是覆盖共享环境或强装不兼容版本。

## 3. 固定资产（复用或下载；不要在共享账号覆盖别人缓存）

以下路径中的 `ASSETS` 都是本作业独立目录。联网节点下载固定 revision；计算
节点使用 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`。

```bash
export ASSETS="$SMOKE_ROOT/assets"
mkdir -p "$ASSETS/models" "$ASSETS/datasets" "$ASSETS/grader"
hf download Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --local-dir "$ASSETS/models/qwen3_4b"
hf download allenai/tulu-3-sft-personas-instruction-following \
  --repo-type dataset --revision fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e \
  --local-dir "$ASSETS/datasets/personas_if"
hf download allenai/IFBench_test --repo-type dataset \
  --revision ed7c12452594b7028b15807b86d3938150b663ae \
  --local-dir "$ASSETS/datasets/ifbench"
hf download facebook/Multi-IF --repo-type dataset \
  --revision 0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa \
  --local-dir "$ASSETS/datasets/multi_if"
git clone https://github.com/DistylAI/distylai.github.io.git "$ASSETS/ifscale"
git -C "$ASSETS/ifscale" checkout 4ee2d961c9847993d8101d32be0d9b3f888ba94c
```

如果站点已经放置了同一 revision 的资产，设置 `ASSETS`/`MODEL_PATH` 复用，
不要覆盖旧池或旧 receipt。项目内已有 `configs/ordinary/framework_if_labels.json.gz`
及清单，不复制旧标签包。重建 IF 池并检查 rows=29960：

```bash
unset HF_TOKEN
HF_HUB_OFFLINE=1 python -m self_curate.experiments.ordinary.framework_if_pool \
  --dataset "$ASSETS/datasets/personas_if" \
  --output "$SMOKE_ROOT/if-pool.jsonl"
```

按真实 Qwen3-4B tokenizer 计长，禁止套用旧 Qwen 长度：

```bash
python -m self_curate.experiments.ordinary.framework_lengths \
  --tokenizer "$ASSETS/models/qwen3_4b" \
  --rows "$SMOKE_ROOT/if-pool.jsonl" \
  --output "$SMOKE_ROOT/lengths-qwen3_4b.json" --max-length 2048
```

## 4. 真实资产/身份/Adam/模块准备（缺项必须阻断）

需要现场提供，不能由本地脚本伪造：

1. **bindings**：绑定 `qwen3_4b` 的真实 `model_hash`、本地
   `ASSETS/models/qwen3_4b`、`loader=AutoModelForCausalLM`、模型
   `repo/revision`、真实 checker/grader 路径、`storage`/`run_root`、
   `asset_seal_file`/`asset_seal_hash`，并写入通过的
   `framework_smoke_passed=true`、`framework_smoke_receipt`、
   `framework_smoke_sha256`、`framework_model_identity`。本 profile 的
   receipt `profile` 必须是 `framework_lora_lab24`（单卡、LoRA、world_size=1、
   模型身份一致）。没有可靠 probe receipt 时不得启动。
2. **角色服务**：lab24 site 会自己拥有并启动 vLLM 进程，不需要外部预启动
   服务；`role_endpoint` 仍填本机端口 `http://127.0.0.1:${ROLE_PORT}/v1`，
   `role_model_id` 填 `lora-role`。lab24 运行时实际传给 vLLM 的参数是：
   `--dtype bfloat16`、`--max-model-len 32768`、
   `--max-num-seqs 1`、`--gpu-memory-utilization <配置值，默认0.82>`、
   `--max-num-batched-tokens 4096`、`--enable-lora --max-lora-rank 16`、
   `--lora-modules lora-role=<当前adapter>`。它只在自有阶段结束后停止
   自己启动的进程；不是本次作业拥有的进程绝不 kill。
3. **真实 IF checker**：设置 `FRAMEWORK_IF_CHECKER_MODULE` 为现场模块，暴露
   `check(task, answer)`，返回 `{"passed": bool, ...}`；不得用空 checker 或
   用标签代替可执行 checker。
4. **真实 NICE 模块**：设置 `FRAMEWORK_NICE_MODULE` 为现场模块，暴露
   `build_nice_evaluator(bundle=..., output=...)`。`build_nice_evaluator`
   必须使用传入的 NICE 资产和真实 GPU/CUDA 模型；禁止返回伪分数、零矩或
   用项目转发入口递归调用。
5. **scoring Adam**：必须是匹配当前 base+初始 adapter 的真实
   `nice-named-adam-v1` 收据。先初始化 A0，再用
   `exp003_bundle import-scoring-asset` 导入；不要把初始/任意 warmup 状态
   冒充 scoring Adam：

```bash
export MODEL_PATH="$ASSETS/models/qwen3_4b"
export INITIAL_ADAPTER="$SMOKE_ROOT/initial/qwen3_4b/adapter"
python -m self_curate.experiments.ordinary.exp003_bundle init-adapter \
  --config configs/ordinary/exp003_framework_lora_lab24.json \
  --base "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
  --output "$INITIAL_ADAPTER" --model-id qwen3_4b \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c
python - <<'PY'
import json, pathlib
p=pathlib.Path("initial-model.json")
d=json.loads(p.read_text())
print("initial adapter", d["adapter_hash"], "base", d["base_fingerprint"])
PY
# 现场真实 warmup Adam 已存在时，先核对其 model_identity 与 A0 的 adapter_hash：
python -m self_curate.experiments.ordinary.exp003_bundle import-scoring-asset \
  --receipt "$SMOKE_ROOT/scoring/warmup-adam-receipt.json" \
  --model-identity "$(python -c 'import json;print(json.load(open("initial-model.json"))["model_ref"]["model_hash"])')" \
  --adapter-hash "$(python -c 'import json;print(json.load(open("initial-model.json"))["adapter_hash"])')" \
  --output "$SMOKE_ROOT/scoring/lora-qwen3_4b/asset.json"
```

导入后检查 `asset.json` 的 `scoring_model_ref.adapter_hash` 等于
`initial-model.json` 的 `adapter_hash`，且 `adam_identity`/`coordinates` 非空；
A0 与 scoring asset 的前后身份都必须记录。若 warmup Adam 不存在或只匹配
其他 adapter，必须阻断；不能用零矩、随机 warmup 或旧 adapter 的 Adam。

## 5. 准备 bundle 与六-run 单模型计划

设置现场变量；`ROLE_IDENTITY_CHECK` 必须指向真实 endpoint/权重 probe
（例如现场模块 `module:function`），不能使用 `default_identity_check`。
`benchmark-excluded-ids.txt` 每行一个已核验排除的训练池 ID。

```bash
export ROLE_PORT=8101
export ROLE_IDENTITY_CHECK="site_assets.lab24_identity:check_identity"
export FRAMEWORK_IF_CHECKER_MODULE="site_assets.if_checker"
export FRAMEWORK_NICE_MODULE="site_assets.nice_provider"
export FRAMEWORK_DEV_ENDPOINT="http://127.0.0.1:${ROLE_PORT}/v1"
export FRAMEWORK_DEV_MODEL_ID="lora-role"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GPU_UUID="$(nvidia-smi -i "${GPU_INDEX:-0}" --query-gpu=uuid --format=csv,noheader)"
```

建议由 `scripts/ordinary/framework_lora_lab24.sh prepare` 调用同一命令；
核心步骤为（`framework_prepare` 的排除集是重复 `--benchmark-id` 参数）：

```bash
BENCH_ARGS=()
while IFS= read -r id; do
  [[ -n "$id" ]] && BENCH_ARGS+=(--benchmark-id "$id")
done < "$SMOKE_ROOT/benchmark-excluded-ids.txt"
python -m self_curate.experiments.ordinary.framework_prepare \
  --config configs/ordinary/exp003_framework_lora_lab24.json \
  --output "$SMOKE_ROOT/jobs/lab24/qwen3_4b/qwen3_4b-lora-lab24" \
  --rows "$SMOKE_ROOT/if-pool.jsonl" \
  --lengths "$SMOKE_ROOT/lengths-qwen3_4b.json" \
  --model-path "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
  --bindings "$SMOKE_ROOT/bindings-qwen3_4b.json" \
  --world-size 1 --gpu-uuid "$GPU_UUID" "${BENCH_ARGS[@]}" \
  --role-identity-check "$ROLE_IDENTITY_CHECK" \
  --model-key qwen3_4b --model-family qwen3 \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --skill format --skill lexical --skill length --skill case \
  --skill language --skill punctuation --skill composition \
  --skill required_content --skill boundary \
  --role-endpoint "http://127.0.0.1:${ROLE_PORT}/v1" --role-model-id lora-role \
  --initial-adapter "$INITIAL_ADAPTER" \
  --initial-adapter-hash "$(python -c 'import json;print(json.load(open("initial-model.json"))["adapter_hash"])')" \
  --scoring-assets "$SMOKE_ROOT/scoring/lora-qwen3_4b/asset.json"
```

准备成功输出：
`$.../bundle/bundle.json`、`prepare.json`、`preflight/server-preflight.json`；
如果 `missing_assets` 或 preflight 非 ready，先补齐真实资产，不要修改已有
bundle，缺项只能报告 blocked。

生成单模型计划并核对：

```bash
export JOB_ROOT="$SMOKE_ROOT/jobs/lab24/qwen3_4b"
python -m self_curate.experiments.ordinary.exp003_six_run plan \
  --root "$JOB_ROOT" --models qwen3_4b --profiles lora_lab24
python -m self_curate.experiments.ordinary.exp003_six_run validate \
  --plan "$JOB_ROOT/plan.json"
```

计划只包含 `qwen3_4b-lora_lab24`，资源 `1 GPU / 24GB`；原 `lora` 48GB 与
`full` 入口仍存在。首次与续跑必须使用同一 `JOB_ROOT`、`GPU_UUID`、模型名
和 WORLD=1；不要覆盖 `plan.json` 或 bundle。

## 6. 单卡最小探针（独立目录，不污染正式状态）

先设置 `PROBE_DIR="$SMOKE_ROOT/probes/$(date -u +%Y%m%dT%H%M%SZ)"`，在
独立 probe 目录执行，禁止与正式 `JOB_ROOT` 共用目录：

```bash
export BUNDLE="$JOB_ROOT/qwen3_4b-lora-lab24/bundle/bundle.json"
export PROBE_DIR="$SMOKE_ROOT/probes/$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/ordinary/framework_lora_lab24_probe.py preflight \
  --bundle "$BUNDLE" --probe-dir "$PROBE_DIR" --gpu-uuid "$GPU_UUID" --port "$ROLE_PORT"
python scripts/ordinary/framework_lora_lab24_probe.py service \
  --bundle "$BUNDLE" --probe-dir "$PROBE_DIR" --gpu-uuid "$GPU_UUID" \
  --port "$ROLE_PORT" --preflight-receipt "$PROBE_DIR/preflight.json"
python scripts/ordinary/framework_lora_lab24_probe.py reload \
  --bundle "$BUNDLE" --probe-dir "$PROBE_DIR" --gpu-uuid "$GPU_UUID" --port "$ROLE_PORT"
python scripts/ordinary/framework_lora_lab24_probe.py train-step \
  --bundle "$BUNDLE" --probe-dir "$PROBE_DIR" --gpu-uuid "$GPU_UUID"
python scripts/ordinary/framework_lora_lab24_probe.py nice-contract \
  --bundle "$BUNDLE" --probe-dir "$PROBE_DIR"
```

探针内容与边界：
- `preflight`：真实 BF16 model config、32K 服务配置、单 UUID、端口空闲、
  NVML 空闲显存/总显存；任何不满足直接报错并给出具体数值。
- `service`：在独立 probe 目录启动本作业拥有的 vLLM，强制传入
  `max_num_seqs=1/gpu_memory_utilization/max_model_len=32768/
  max_num_batched_tokens` 和 `--lora-modules`，做 near-32K 真实请求
  （输入来自锁定 dev/pool 行，保留输出预留）；若模型返回 tool_calls 再发
  tool 结果做真实工具往返。完成后只终止自己启动的 PID。
- `reload`：同一服务执行 `/v1/unload_lora_adapter` 后
  `/v1/load_lora_adapter`，核对 `/health`、`/v1/models` 和 adapter 文件
  指纹前后一致。
- `train-step`：真实基座 + 初始 adapter 上执行一个 2048 token 级 LoRA
  forward/backward/AdamW step，只更新 LoRA 参数并记录显存峰值。
- `nice-contract`：检查真实 `FRAMEWORK_NICE_MODULE` 和真实 named-Adam
  manifest 可加载；不会制造分数。一次完整 NICE 评估仍须在真实模块和
  真实评分资产就绪后，通过现场 NICE 评估接口/主链执行；若模块缺少可调用
  的 NICE 接口，必须报告 blocked，不得用本地 synthetic NICE 代替。

探针期间和主运行的阶段证据保存在 `PROBE_DIR` 或 `run/lab24/`：
`startup-receipt.json`、`service-receipt.json`、`service-stop.json`、
`service-capacity.json`、`stages/<name>.json`、`stages/<name>.failure.json`、
`events.jsonl`。真实 24GB 是否足够以服务器实测为准，不得宣称本地已测。

## 7. 启动、查看日志、前台/tmux 与恢复

普通 SSH 可直接执行；需要后台时用独立 tmux 会话，不要改全局配置：

```bash
# tmux 方式
tmux new-session -d -s lab24-qwen3 "cd '$PWD' && bash scripts/ordinary/framework_lora_lab24.sh run >> '$SMOKE_ROOT/run.log' 2>&1"
tmux attach -t lab24-qwen3          # 查看/附加；退出用 Ctrl-b d
tail -f "$SMOKE_ROOT/run.log"       # 查看日志
tail -f "$JOB_ROOT/qwen3_4b-lora-lab24/run/lab24/events.jsonl"

# 无 tmux 前台方式（同样命令）
cd "$PWD"
export SMOKE_ROOT LAB24_ENV GPU_UUID ROLE_PORT MODEL_PATH
export MODEL=qwen3_4b
bash scripts/ordinary/framework_lora_lab24.sh run

# 恢复（新 shell 先恢复变量，同一 JOB_ROOT/UUID/WORLD；不要重复 prepare/bundle）
bash scripts/ordinary/framework_lora_lab24.sh resume
```
`run`/`resume` 会经 `lab24` 运行时按顺序串行：角色推理/策略/搜索 -> 释放
服务 -> 信号刷新 -> NICE -> 释放 -> 训练 -> 释放 -> dev/审查/下一轮；
角色服务、dev 与当前模型同版本复用，adapter 变化通过受控 reload 切换并
校验；旧 `v3-state`、stage、history、恢复逻辑和成本/回执保留。运行输出另写
`<run>/progress.log`（带 UTC 时间戳的阶段事件、周期性进度摘要；不含
`\\r`/ANSI 等动态控制字符），终端 TTY 使用动态进度条，重定向/tee/非 TTY
使用及时刷新的普通进度行；恢复时打印已完成/跳过/剩余数量和内层恢复进度。
总进度包含外层轮次、内层尝试和当前阶段；三角色仅打印任务、工具名、调用
次数、输入/输出 token、耗时和成功/失败状态，不刷完整 prompt/思考内容。
信号刷新、NICE 逐样本评分/rollout/样本梯度、训练 step、dev/benchmark
逐题生成与评分使用进度条并显示实际完成速度的估算 ETA；观测不足时显示
“估算中”，并区分阶段 ETA 与整轮/整体 ETA。内层完成打印有效样本数、
NICE 分布摘要、本次/当前 best 及是否更新；每轮结束打印实际训练条数、
dev 变化与已有成本回执。长静默时定期打印阶段与等待时长。任何阶段
`Lab24ResourceError` 先看 `run/lab24/stages/<stage>.failure.json` 的
`failure_stage`、`observed` 显存/进程和 `required_adjustment`；可在不改变
`max_num_seqs=1/max_model_len=32768/2048/M=1` 的前提下调低
`serving.gpu_memory_utilization` 或 `serving.max_num_batched_tokens`，或换
更大 GPU；仍不足必须如实报告 24GB 不够，不能量化、截断、改 M 或用替身。

最终 `ifbench`/`multi_if`/`ifscale` 评测需在第三轮完成后使用同一冻结题单、
模板、checker/grader 单独运行并核对回执；不得把 V3 完成当成全部 benchmark
完成。不要把凭据、日志、旧池或别人的资产写入共享缓存或工程文件。

## 8. 本地定向检查入口（CPU synthetic）

```bash
PYTHONPATH="src;runs;runs/qwen3-rerun-review/cpu-deps;runs/role-harness-deps" \
  python runs/check_server_v3_harness.py
```

- 正常组合：`skill_conditioned_v1`，32K 角色上下文/2048 输出预留，完整保留
  Initial dev、round policy/initial program、Lexec/Leval NICE 四阶段、Lopt
  内层修订、after-training review、acceptance/resume/interruption recovery。
- 8K 负例：8K/1024 上下文在 HTTP 发送前明确阻断；无重复修复调用、无训练；
  `compatible_pass=false`，是预期负例，不得记为兼容通过。
- 最新结果：`runs/check_server_v3_harness_v2.log`、
  `runs/server-v3-harness/check-summary.json`（本地 CPU synthetic，不能替代
  真实 GPU/vLLM/NICE 服务器验收）。
- 观测输出降级只影响终端显示和独立 `progress.log`；尽可能写一条
  `[观测降级]` 诊断。训练、评分、状态、成本、证据文件写入错误不会被观测
  异常保护吞掉。
