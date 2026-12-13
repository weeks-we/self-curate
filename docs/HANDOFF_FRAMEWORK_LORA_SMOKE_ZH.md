# 框架 LoRA 真实试运行服务器启动交接

日期 2026-12-13。协议 `skill_conditioned_v1`。本文件替代旧双 profile 交接中
冲突的预算、NICE M、初始化和 history 参数；旧 15/3/6、M=2/M=20 只是历史证据。

## 1. 范围与固定值

- 三个模型：Qwen3-4B、Llama-3.1-8B-Instruct、Mistral-7B-Instruct-v0.3；
  每个模型独立 run/状态/成本/曝光/梯度/Adam/token 缓存。
- LoRA：r8/alpha16/dropout0/bias none，base frozen；训练完整输入 2048；
  单卡 48GB；NICE 每题 M=1。
- 3 个外层轮，每轮最多 5 次内层；每轮 1 epoch；LR 5e-6/seed42 及既有优化器
  超参沿用工程设定。`accept_completed`。
- 使用完整英文 prompt、角色手册、工具 schema 和结构化轮内 history。
- 10% 固定初始池：K=floor(0.10*N)，配额 `[q,q,K-2q]`，q=K//3。
- 每轮先 `round_policy`，再该轮 `initial_program`（`parent_id=null`），
  初始程序计入五次尝试，之后最多修订四次。
- 最终 benchmark 不进入优化/agent 上下文。

### 单卡执行

只申请一张 48 GB GPU，每次仅运行一个模型。先 Qwen，再 Llama 和 Mistral。三个模型分别指定 MODELS 和新的 LANE。训练 micro 1、累积 32、global 32，NICE 每技能 20 题，每题一次。角色推理、梯度计算和训练按阶段串行，切换前释放上一阶段显存。每次更新后先加载新 adapter 并核对模型身份，A0 只供首轮。48 GB 是目标资源，首轮须记录实际峰值，超限时先降低推理并发和单页数据量，保持完整阶段卡、配额和开发题不变。

## 2. 在线准备（联网节点，无需 GPU）

从独立检出目录执行。此文件可单独交给执行端。冻结源码版本，禁止改动新实验一工作目录。使用与计算节点驱动兼容的 Linux 镜像，在项目根目录安装。保存镜像 digest、Python 版本、包版本及离线镜像或 wheelhouse，另准备三个基准的 grader 环境。HF_TOKEN 只在下载阶段私下注入。下载模型前核验 Llama 权限，不将令牌写入脚本、日志和镜像。

```bash
set -euo pipefail
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[server,ordinary]'
python -m pip check
python -m pip freeze > .venv/framework-packages.txt
hf auth whoami
```

```bash
set -euo pipefail
export HF_HOME=/data/hf
: "${HF_TOKEN:?Inject the Llama read token privately}"
ROOT=/data/framework-skill-lora
ASSETS=$ROOT/assets
mkdir -p "$ASSETS/models" "$ASSETS/datasets" "$ASSETS/grader"

# 固定 revision 下载三个模型和 tokenizer；不要解析 main。
hf download Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --local-dir "$ASSETS/models/qwen3_4b"
hf download meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
  --local-dir "$ASSETS/models/llama8b"
hf download mistralai/Mistral-7B-Instruct-v0.3 \
  --revision c170c708c41dac9275d15a8fff4eca08d52bab71 \
  --local-dir "$ASSETS/models/mistral7b"

# IF 训练源和三个 IF benchmark；完整 shard/模板/标签来源必须校验。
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

项目内提供 `configs/ordinary/framework_if_labels.json.gz` 及同名 JSON 清单。无需复制旧标签包。只复用原生技能映射，问答从上面锁定的 Personas IF train 快照重建。先确认在项目根目录，再执行以下命令。不要覆盖旧池。

```bash
unset HF_TOKEN
HF_HUB_OFFLINE=1 python -m self_curate.experiments.ordinary.framework_if_pool \
  --dataset "$ASSETS/datasets/personas_if" --output "$ROOT/if-pool.jsonl"
```

检查 `if-pool.jsonl.receipt.json` 的 rows 为 29960，校验 ID、原始内容 SHA、原生技能和版本。三模型可共享这一份池。按模型重新计算长度，按基准题单隔离之后冻结配额。style 覆盖为 0，不进入正权重方针，其余九项各留 20 题。技能标签不能代替可执行 checker。

## 3. 长度、开发集、配额和 bundle

先按模型真实 tokenizer 计数，禁止套用旧 Qwen 长度：

```bash
for MODEL in qwen3_4b llama8b mistral7b; do
  python -m self_curate.experiments.ordinary.framework_lengths \
    --tokenizer "$ASSETS/models/$MODEL" \
    --rows "$ROOT/if-pool.jsonl" \
    --output "$ROOT/lengths-$MODEL.json" \
    --max-length 2048
done
```

`if-pool.jsonl` 必须包含完整 messages、稳定 `record_id`/`question_hash`、
`content_hash`、`source`、`skills`、`label_status/label_version`。开发题从
train 整族持出 20/技能，与训练/benchmark 隔离；`framework_prepare` 会冻结
ID 清单和 10% 配额。

先逐模型初始化 adapter。用于 NICE 的 Adam 须与实际 A0 匹配。

```bash
for MODEL in qwen3_4b llama8b mistral7b; do
  REV=$(python -c "import json;print(json.load(open('configs/ordinary/exp003_three_models.json'))['models']['$MODEL']['revision'])")
  python -m self_curate.experiments.ordinary.exp003_bundle init-adapter \
    --config configs/ordinary/exp003_framework_lora_smoke.json \
    --base "$ASSETS/models/$MODEL" --tokenizer "$ASSETS/models/$MODEL" \
    --output "$ROOT/initial/$MODEL/adapter" --model-id "$MODEL" --revision "$REV"
done
```

外层 SFT 与新实验一普通训练一致，global batch 32。单卡 micro 1 × 累积 32。筛选器 effective_batch=1 只负责精确选数，不允许为了整除 32 改选集。核对实际训练尾批和曝光记录。

每个模型分别准备 `$ROOT/scoring/lora-$MODEL/asset.json`。使用 `exp003_bundle import-scoring-asset`，传入 `--receipt` 指向匹配的 nice-named-adam-v1 JSON、`--model-identity`、`--output`，另传 `--adapter-hash`。裸状态还须传 `--warmup-data-sha` 和 `--warmup-config-hash`。无匹配 Adam 时先确认来源，不可用零矩或随意 warmup 替代。

在分配到目标 GPU 后填写实际 UUID 列表 GPU_UUIDS（逗号分隔），按分配顺序设置可见卡。ROLE_IDENTITY_CHECK 指向现场校验权重身份的 module:function。另备各模型 bindings 和已核验的 benchmark 排除 ID 文件，每行一个训练池 ID。预先设置 FRAMEWORK_DEV_ENDPOINT、FRAMEWORK_DEV_MODEL_ID、FRAMEWORK_IF_CHECKER_MODULE 和 FRAMEWORK_NICE_MODULE。后两者分别实现 check(task, answer) 和 build_nice_evaluator(bundle=..., output=...)。不允许 NICE 模块指回项目转发入口。准备入口会运行预检，生成的 bundle 默认未批准，须审核缺项与授权，未通过不得启动。不要重写已生成的 bundle。

```bash
set -euo pipefail
# 新 GPU shell 先恢复 ROOT、ASSETS、虚拟环境和现场服务变量。
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${GPU_UUIDS:?set assigned UUIDs}"
MODEL=${MODELS:?one model key per job}
case "$MODEL" in qwen3_4b|llama8b|mistral7b) ;; *) exit 2 ;; esac
ROLE_PORT=${ROLE_PORT:-8101}
JOB_ROOT="$ROOT/jobs/${LANE:?unique lane}/$MODEL"
mkdir -p "$JOB_ROOT"
IFS=, read -ra GPU_IDS <<< "${GPU_UUIDS:?set assigned UUIDs}"
WORLD=${#GPU_IDS[@]}
[[ "$WORLD" == 1 ]] || exit 2
GPU_ARGS=()
for id in "${GPU_IDS[@]}"; do GPU_ARGS+=(--gpu-uuid "$id"); done
BENCH_ARGS=()
while IFS= read -r id; do
  if [[ -n "$id" ]]; then BENCH_ARGS+=(--benchmark-id "$id"); fi
done < "$ROOT/benchmark-excluded-ids.txt"
: "${ROLE_IDENTITY_CHECK:?set site identity probe}"
  python -m self_curate.experiments.ordinary.framework_prepare \
    --config configs/ordinary/exp003_framework_lora_smoke.json \
    --output "$JOB_ROOT/$MODEL-lora" \
    --rows "$ROOT/if-pool.jsonl" \
    --lengths "$ROOT/lengths-$MODEL.json" \
    --model-path "$ASSETS/models/$MODEL" \
    --tokenizer "$ASSETS/models/$MODEL" \
    --bindings "$ROOT/bindings-$MODEL.json" \
    --world-size "$WORLD" "${GPU_ARGS[@]}" "${BENCH_ARGS[@]}" \
    --role-identity-check "$ROLE_IDENTITY_CHECK" \
    --model-key "$MODEL" \
    --model-family "$(python -c "import json;print(json.load(open('configs/ordinary/exp003_three_models.json'))['models']['$MODEL']['family'])")" \
    --revision "$(python -c "import json;print(json.load(open('configs/ordinary/exp003_three_models.json'))['models']['$MODEL']['revision'])")" \
    --skill format --skill lexical --skill length --skill case \
    --skill language --skill punctuation --skill composition \
    --skill required_content --skill boundary \
    --role-endpoint "http://127.0.0.1:$ROLE_PORT/v1" \
    --role-model-id lora-role \
    --initial-adapter "$ROOT/initial/$MODEL/adapter" \
    --initial-adapter-hash "$(python -c "import json;print(json.load(open('$ROOT/initial/$MODEL/initial-model.json'))['adapter_hash'])")" \
    --scoring-assets "$ROOT/scoring/lora-$MODEL/asset.json"
```

## 4. 离线执行与恢复

新 shell 请先执行 set -euo pipefail。在本作业环境中先核实 prepare.json、预检回执、模型身份及服务拓扑。由现场负责人按审批流程生成已批准的运行副本，保留原始证据。检查 bundle 及训练 config 的批准状态和完整性。缺 Adam、checker、真实权重身份探针、服务切换或 grader 时只能报告阻断。正式运行前验证三模型各自的模板、EOS、assistant 监督及真实工具调用。Qwen 使用 qwen3_xml，Llama 使用 llama3_json，Mistral 使用 mistral，具体以锁定版本的工具往返测试为准。角色服务模型名须与上面 --role-model-id 对齐，端口使用 ROLE_PORT。独立服务管理器负责启动、停止和重载。

按模型单独生成计划，首次运行和恢复复用相同 JOB_ROOT、UUID、MODEL 与 WORLD。恢复只调用 run 并追加 --resume，不重复下载、构建或覆盖 bundle。

```bash
python -m self_curate.experiments.ordinary.exp003_six_run plan \
  --root "$JOB_ROOT" --models "$MODEL" --profiles lora
python -m self_curate.experiments.ordinary.exp003_six_run validate --plan "$JOB_ROOT/plan.json"
python -m self_curate.experiments.ordinary.exp003_six_run run \
  --plan "$JOB_ROOT/plan.json" --bundle-root "$JOB_ROOT" --models "$MODEL" --profiles lora
```

运行入口只调度 V3。现场执行者负责在 run 前完成独立 benchmark 初测，在第三轮完成后运行最终测评并核对回执。使用同一冻结题单、模板和 grader。不得把完成 V3 当成完成全部基准测评。

## 5. 初始与最终评测

- Initial：三个 IF benchmark + 全部可用技能 dev，冻结当前模型报告；
  在 SFT 前完成。
- 每次外层训练完成：全部可用技能 dev（同一套优化开发集，不称最终泛化验证）。
- 最终：`ifbench`、`multi_if`、`ifscale`；不按 benchmark 挑程序/模型，
  不向 agent 暴露题目或结果。
- 不得每 optimizer step 跑全量 dev；内层只用 NICE 和固定当前报告。

## 6. 故障与恢复验收

本地 runs/ 下的临时验证脚本不随仓库分发。服务器在独立测试目录验证以下场景。

必须覆盖：optimizer step 后新进程完整续训；after-dev 失败不重训；
commit 失败不重训/重评；两轮后只跑第三轮；round policy 持久化后崩溃不重复
policy、只补该轮 initial program。保存 optimizer/scheduler/RNG/step/
data_position，并对照无故障基线的参数、步骤、消费、曝光和成本。

## 7. 证据与保留

所有 run/session 用 UTC 时间 + 短 hash；恢复使用同 run 新 session。
保留样本流、best manifest、技能报告、完整英文 prompt 和中文副本、
原始/结构化 history、服务/模型/Adam 身份、成本、NVML、恢复回执。
大权重/Adam/cache 留服务器；仍被 NICE 或恢复引用的资产不自动清理。

## 8. 本地已验收与未验收

本地 tiny synthetic 已通过：两 profile 正常主链、四类故障 + 轮级初始程序
故障、六 run 三 family 调度、10% 配额/20 题 dev、M=1 NICE、结构化 history、
上下文压力估算、真实 IF 标签 envelope、三 family tiny LoRA 更新/保存/加载。

仍单列未验收：三家真实 tokenizer/chat template/EOS/tool parser 计数、
真实权重、真实首轮 scoring Adam、vLLM/GPU/显存/NVML、官方 grader、
真实 IF 池重建、真实上下文 token 计数。不得用 tiny 结果替代。


## 阶段任务卡与 artifact 读取

框架 V3 已接入 `self_curate.agents.stage_protocol` 的固定 stage registry；
server 运行时会在 `run/artifacts/assets-index.json` 登记 flow/batch/NICE/
分布等 artifact，在 `run/history/stage-history.json` 保存按角色/轮次隔离的
结构化 history。Leval 必须在 NICE 机器结果和文字分布登记后调用。工具按
ref 分页，禁止字符串截断；final benchmark 不在角色权限域。完整任务卡和中文
对照见 `docs/FRAMEWORK_AGENT_STAGES_ZH.md`。


## 2026-12-13 上下文预检和超限处理

每次阶段组装看角色输出目录 events.jsonl 中的 context_pack。每次 HTTP 前（含工具返回后）按 request_id 对照子目录 events.jsonl 和 context/*.jsonl、各尝试的 context-exec.jsonl、context-search.jsonl。先查 initial_total、total_tokens、context_limit、output_reserve、margin_tokens、trimmed、exact。相同 call_id 的多行是同一请求的逐次试装，不能按行计费。dispatch 表示开始调用，response 表示已收到响应，transport_error 时不能推断服务端未执行，blocked_before_http 表示没有发送。估算值与 provider_input_tokens 分开汇报。

保留任务、硬约束、当前程序、最新结果、核心评测和证据索引。空间不足时优先移除通用说明、节点预览、旧轮内历史细节、可重新查询的旧明细，必要时移除已完整结束的较早只读工具交互。历史与证据原件独立保存。核心信息仍放不下时保留失败记录，检查窗口、模板及工具返回大小，不允许截断训练数据或降低配额。
