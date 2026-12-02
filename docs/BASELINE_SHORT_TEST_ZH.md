# baseline短测

本文件只授权 Coding baseline 工程短测。使用 Qwen3-4B；复用已核验的旧 Coding 原始数据、判分器与环境，补齐模型和依赖。不要运行完整 EXP001/EXP002 矩阵，不训练 Full/Random，不运行 Math/IF、消融或实验一 NICE。不要改旧运行目录、旧结果和旧 checkpoint。执行机器上的 Codex 先读本文件，再解析实际入口的 `--help`。

短测不是论文效果复现；CPU/mock 通过不能替代下面的真实服务验收。

## 1. 固定范围和解释

| 方法 | 实际工作 | 到哪里停止 |
|---|---|---|
| Length | 按 Qwen3-4B tokenizer 的 assistant 回答长度排序，选 K 条 | 发布选集；不训练、不测 benchmark |
| Superfiltering | 本地 GPT-2 算 IFD，过滤并选 K 条 | 发布选集；不训练、不测 benchmark |
| LESS | 共享 warmup 的 4 个 epoch checkpoint；候选 Adam 方向梯度、dev SGD 梯度、trak 投影与匹配 | 发布 K 条；不做子集 SFT |
| NICE | 共享同一 warmup 和候选侧梯度；每个 checkpoint 独立生成 20 题×20 rollout，算真实奖励和 dev 梯度 | 发布 K 条；不做子集 SFT |
| UDS | 当前模型逐步前向、选样、反传；连续训练 **2 epoch** | 两轮训练和 dev 检查完；保留 checkpoint |
| AutoSelection | 上游真实搜索循环，最多 **2 次完整候选 SFT→dev 评价**；每次从 M0 训练 K 条、1 epoch | 发布实际评价过的最好 K 条；不追加最终 SFT |
| Claude Code | 从单独的 200 条 Coding 小池中一次性选 10 条（5%） | 发布选集；无训练、无 dev 反馈、无全池标注 |

UDS 的“两轮”在本短测中解释为一个连续训练作业的 2 epoch，第二 epoch 承接模型及轮内 optimizer 状态；不是两个从基座重启的独立分支。它是在线方法，不能解释成只访问唯一 5% ID：静态 5% quota 不施加到 UDS。记录唯一覆盖、累计曝光、选中回答 token 和 optimizer updates。

AutoSelection 两次评价使用 `n_lhs_seeds=1`，尽量覆盖 warmup+后续搜索；回执必须列出实际调用了哪些 agent。两次评价不保证每种 agent 都被调用，不得伪造调用记录或称为正式原文预算。正式预算和原配置不在本短测中改变。

## 2. 资产复用与补充

新 checkout、新 run 目录，资产目录尽量复用。先核验文件、revision、hash、可加载性；存在且匹配就复用，缺失才下载，版本不符另存新目录。不要覆盖旧资产。

| 资产 | 官方来源 | 用法 |
|---|---|---|
| Qwen3-4B | https://huggingface.co/Qwen/Qwen3-4B | 固定 `1cfa9a7208912126459214e8b04321603b3df60c`；关闭 thinking，独立新模型目录 |
| GPT-2 124M | https://huggingface.co/openai-community/gpt2 | 固定 `6c0e6080953db56375760c0471a8c5f2929baf11`；Superfiltering 代理，1024 上下文 |
| TACO | https://huggingface.co/datasets/BAAI/TACO | 复用锁定 train 原始资产；不得拿 test 做开发 |
| TACO checker | https://github.com/FlagOpen/TACO | 复用旧实验实际固定的 checker commit 与容器，不能直接切最新 |
| AutoSelection | https://github.com/w253/AutoSelection | 按 `configs/baselines/autoselection_upstream.lock.json` 获取、校验，不替换成简化搜索 |
| AutoSelection SAE | https://huggingface.co/gzxiong/sae-qwen3-4b | 本次短测指定 RAGLens 的第 22 层（论文记作 `layers.22`）。下载并验收后使用，记录 SAE 仓库 commit 和权重 SHA256 |
| trak | https://github.com/MadryLab/trak | 使用锁定环境版本，核验 projector 可用；不得静默换成 CountSketch |

旧 Qwen3.5-9B 可保留，但不用于本次训练。旧数据的下载资产可复用；旧 9B tokenizer/template/EOT 生成的 tokenized pool、长度、梯度和特征缓存不能直接给 Qwen3-4B 使用。

沿用原环境镜像前检查 torch/CUDA、transformers/tokenizers、PEFT、Accelerate/FSDP2、vLLM、numpy/scipy/sklearn、trak 和 CPU checker。缺依赖在原镜像基础上构建补充镜像并记录 digest，不为本短测重建整套环境。对 Qwen3-4B 做实际 tokenizer/model/vLLM 加载预检。API 环境另需 OpenAI SDK、Claude Code CLI。不要把 API key 放进镜像、bindings、日志或结果包。

GPT-2 下载/核验入口（仅执行站点下载；已有快照时去掉 `--download`）：

```bash
export SUPERFILTERING_ALLOW_DOWNLOAD=1
python scripts/baselines/prepare_superfiltering.py --model-dir "$GPT2" \
  --model-id openai-community/gpt2 --revision 6c0e6080953db56375760c0471a8c5f2929baf11 \
  --max-length 1024 --download --out "$PREP/gpt2-proxy.json"
python scripts/baselines/fetch_autoselection_upstream.py --out runs/vendor
python -m self_curate.baselines gpu-preflight --model "qwen3_4b=$MODEL" \
  --model "gpt2=$GPT2" --require-peft --path "$RUN_PARENT"
```

变量必须绑定执行站点真实路径；不要把 Windows 本地路径照抄到服务器。先安装当前 checkout 或设置 `PYTHONPATH="$PWD/src"`。API 命令与禁止联网的训练/判分分开执行。

## 3. 数据与准备入口

用当前 Qwen3-4B tokenizer/template，重新准备 Coding 完整输入≤8192 的冻结池。保留 assistant payload 和 assistant `<|im_end|>` 的监督，user/system/padding 不进入 loss；抽查实际 `input_ids/labels` 并保存证据。超长整条排除，不静默截断。

`configs/baselines/short-test.json` 是本短测范围清单，**不是**可以直接传给 `--config` 的正式 baseline 配置。打包的准备器会写独立的 resolved 配置和题单：

```bash
python scripts/baselines/prepare_short_test.py \
  --pool "$QWEN4B_FROZEN_POOL" --out "$RUN" \
  --model-path "$MODEL" --proxy-path "$GPT2" \
  --bindings "$VERIFIED_SITE_BINDINGS" --gpu-uuids "$FOUR_IDLE_GPU_UUIDS"
```

要求 bindings 已注册 Qwen3-4B 和可信的 `taco_dev` checker。准备器不凭路径名假定模型正确，不制造资产 seal/smoke 证明。准备后，对新 bindings 的真实资产和新 dev 题单重新完成现有站点 seal/preflight/smoke；任何旧 seal 不得手工改 hash 冒充新证明。`$RUN` 必须位于绑定的 run_root 内，供 CPU 判分容器挂载。

准备器确定性持出 TACO train 20 个可判分问题，按 ID/题面/来源族隔离其兄弟，剩余池写 `$RUN/pool`；K=`floor(0.05×剩余池条数)`。保存源池/新池 hash、排除后的数量、固定 dev、quota 和单独的 Claude 200 条小池。不足时阻断，不能复制或放松隔离凑数。各静态方法和 AutoSelection 使用同一候选池及 K。

产物：`baseline.json`、`ordinary.json`、`baseline-auto.json`、`ordinary-auto.json`、`bindings.json`、`benchmarks.json`、`selection_dev.jsonl`、`tasks.jsonl`、`pool/`、`claude-pool/`、`short-test-receipt.json`。准备器不会启动训练/API。resolved 配置批准范围仅为本短测。

## 4. GPU 与训练边界

适配 8×H20；先用 `nvidia-smi` 核实实际显存、空闲 UUID、驱动，不能假定是 H200。初始按四张独占卡执行 UDS/AutoSelection，另一组留空或仅独立的 selection 任务。不要为了占满 8 卡自动开更多全参训练。

- UDS：4 卡 FSDP2，全参，candidate micro2、selected1、累积8，**选中 global batch32**；2 epoch，LR5e-6，BF16 前向、FP32 master/Adam、激活检查点。token 预算不设门禁，按 epoch 停止。
- AutoSelection：每次候选 4 卡，全参、普通 micro2×累积4×4=global32；LR5e-6、1 epoch；每个候选从原始 M0 重置，不能承接另一个候选的权重。
- 共享 warmup：LoRA r128/alpha512、q/k/v/o，候选池5%、4 epoch、LR5e-6；单卡 micro1×累积8。这是 LESS/NICE 辅助 warmup，不是实验一全参训练的替代。
- LESS/NICE 梯度采集：单卡串行、一个 checkpoint 一次，候选梯度不做 optimizer.step；默认 trak8192。
- NICE：MC20不改；`--rollout-batch-size 1` 控制显存并发，不减少 rollout 总数。4 checkpoint×20题×20次=1600次生成。
- dev 生成：训练停止、释放卡后，4 个 TP1 副本，每卡最多8并发、memory utilization0.7、max_model_len16384。CPU sandbox 判分，保留旧 checker 资源上限。

准备器分别输出 `ordinary.json/baseline.json`（UDS）和 `ordinary-auto.json/baseline-auto.json`（AutoSelection），已设置各自的 global32，不要混用。显存预检不足先报告实际峰值；只调整并发或 micro/accum 的等价几何，不偷偷改总 quota、MC、epoch、精度、输入上限或全参为 LoRA。

训练前确认卡空闲；不杀未知进程。所有本短测 checkpoint、optimizer 与回执均保留，关闭 checkpoint cleanup；不要套用 EXP001 选优删除逻辑。训练中断恢复需要轮内 optimizer/scheduler/RNG，不能因为“测试”就只保存模型。

## 5. 执行顺序与命令

先准备/验证资产与冻结池，再依次做 selection 方法、UDS、AutoSelection、Claude。变量：`POOL=$RUN/pool`，`C=$RUN/baseline.json`；`MODEL_HASH` 必须取自可信模型资产回执。

### Length / Superfiltering

```bash
python -m self_curate.baselines select --config "$C" --pool "$POOL" --method length --out "$RUN/length"
python scripts/baselines/superfiltering_coverage.py --pool "coding=$POOL" --tokenizer "$GPT2" \
  --revision 6c0e6080953db56375760c0471a8c5f2929baf11 --max-length 1024 --k "$K" --out "$RUN/superfiltering-coverage.json"
python -m self_curate.baselines select --config "$C" --pool "$POOL" --method superfiltering --out "$RUN/superfiltering"
```

先从 short-test-receipt.json 读取 K，生成 GPT-2 1024 窗口覆盖率，再跑 IFD；记录可评分数量、IFD过滤后数量、K 是否满足。不够 K 就报告，不补随机样本、不扩大 GPT-2 窗口、不静默截断。两个方法到 selection receipt 即停止。

### 共享 warmup → LESS / NICE

```bash
python -m self_curate.baselines warmup-less --pool "$POOL" --model-path "$MODEL" \
  --out "$RUN/shared-warmup" --epochs 4 --checkpoints 4 --fraction .05 --lr 5e-6 \
  --lora-r 128 --lora-alpha 512 --max-length 8192 --micro-batch 1 --accumulation 8 --seed 42 --device cuda
python -m self_curate.baselines collect-less --pool "$POOL" --warmup "$RUN/shared-warmup" \
  --model-path "$MODEL" --model-hash "$MODEL_HASH" --out "$RUN/less-features" \
  --dev-file "$RUN/selection_dev.jsonl" --dev-gradient-type sgd \
  --max-length 8192 --projector trak --projection-dim 8192 --seed 0 --device cuda
python scripts/baselines/collect_nice_taco.py --tasks "$RUN/tasks.jsonl" \
  --warmup "$RUN/shared-warmup" --model-path "$MODEL" --model-hash "$MODEL_HASH" \
  --domain coding --taco-root "$TACO_CHECKER" --out "$RUN/nice-features" \
  --candidate-manifest "$RUN/less-features/features-manifest.json" \
  --mc 20 --rollout-batch-size 1 --max-new-tokens 4096 --projector trak --projection-dim 8192 --seed 0 --sign-check
```

NICE 奖励执行候选代码；运行采集器的容器必须隔离、无网络、无凭据、无宿主 socket，仅只读挂载本次所需资产，输出挂载限于本次运行目录。不得在有 API key 的工作 shell/宿主直接执行生成代码。复用现有 checker 镜像/固定源码；记录 checker 身份。

共享成立条件：同一个基座、候选池、warmup选集、LoRA参数布局、tokenizer/template、loss、named Adam状态、4个checkpoint和LR轨迹。LESS 的候选侧特征可被 NICE 引用；**两者 dev 梯度不能共用**。读取 warmup-complete.json 的真实 checkpoint_names 和 average_learning_rates；不能手填105/211等论文数据规模专属步数或伪造等权。

warmup 完成后，把真实 `checkpoint_names` 写入一份新的 `$RUN/baseline-with-warmup.json` 的 `methods.less.checkpoints` 和 `methods.nice.checkpoints`，保存来源回执/hash，令 C 指向该文件。不要改仓库正式配置。然后：

```bash
python -m self_curate.baselines select --config "$C" --pool "$POOL" --method less \
  --features-manifest "$RUN/less-features/features-manifest.json" --expected-model-hash "$MODEL_HASH" --out "$RUN/less"
python -m self_curate.baselines select --config "$C" --pool "$POOL" --method nice \
  --features-manifest "$RUN/nice-features/features-manifest.json" --expected-model-hash "$MODEL_HASH" --out "$RUN/nice"
```

NICE 全零奖励/符号核验失败/缓存身份不符要保留诊断并停止该方法，不能改 MC、换题或填零后宣布成功。warmup 不覆盖非空输出；中断保留旧目录，报告后使用新目录重新 warmup，不能把部分4epoch当完成。

### UDS 两 epoch

```bash
python -m self_curate.baselines make-plan --config "$C" --model qwen3_4b \
  --selection "uds=$POOL=" --out "$RUN/uds-plan" --gpu-uuids "$FOUR_IDLE_GPU_UUIDS" \
  --epochs 2 --lrs 5e-6 --seed 42 --uds --eval-epochs 1,2 \
  --benchmarks-json "$RUN/benchmarks.json" --trainer-config "$RUN/ordinary.json"
python -m self_curate.experiments.ordinary run --plan "$RUN/uds-plan/plan.json" --bindings "$RUN/bindings.json"
```

plan 审核只能包含 coding、taco_dev Initial、一个 UDS 作业及两个 epoch 的 dev；不能出现正式 Coding benchmark 或其它方法。Initial dev 是该小链路自身预检，不是重跑完整 EXP001。验证选中-only loss、每步队列、尾批、训练更新、epoch2接续、cost和checkpoint；至少在匹配 checkpoint 上验证一次恢复，不重复累计曝光和费用。

### AutoSelection 两次完整评价

本次使用 [RAGLens 发布的 Qwen3-4B SAE](https://huggingface.co/gzxiong/sae-qwen3-4b) 第 22 层权重。以发布仓库实际文件为准定位权重，不假定子目录名。AutoSelection 原文发布的 Qwen2.5/Llama SAE 对应不同模型，本次不可替用。

1. 核对 SAE 对应的基座权重与本轮锁定的 `Qwen/Qwen3-4B` revision，确认第 22 层的实际 hook、输入归一化和编码规则。用相同激活对照发布方编码与项目 MONA 加载路径，检查稀疏特征索引及强度。只通过加载或张量形状检查不足以验收。
2. 用一小批真实 Coding 样本跑通激活提取、SAE 编码、MONA 打分和子集状态，保存基座与 SAE 身份及检查结果。通过后用同一套冻结的模型与 SAE 编码候选池和独立的训练来源目标样本，构建 Coding 目标向量。最终 benchmark 不进入目标样本或搜索。
3. 继续原定 5% 选集和两次候选 SFT＋dev 评价，报告注明使用 RAGLens SAE 的 Qwen3-4B 迁移短测。如果基座来源、hook 或编码对照无法核实，报告具体阻断项，其他独立方法照常执行。

使用前述独立 `baseline-auto.json/ordinary-auto.json`。完整上游算子需要真实特征和资产（quality/IFD/varentropy/SAE/MONA等）；`features` CLI 只能生成其中一部分，不能用它冒充齐全。按锁定上游的生产器准备并绑定完整特征文件，逐项检查实际 ID、pool、模型、checksum 和缺失情况。不能填0.5、fixture_dev或合成 sae_topk。缺资产时报告具体算子/生产器阻断，不能静默退化为只测truncate/dedup并宣布原方法通过。

```bash
python -m self_curate.baselines run-autoselection --config "$RUN/baseline-auto.json" --pool "$POOL" \
  --features-manifest "$REAL_AUTO_FEATURES_MANIFEST" --engine upstream \
  --broker-module self_curate.baselines.autoselection.broker_entry \
  --max-evaluations 2 --n-lhs-seeds 1 --stagnation-patience 4 --seed 42 \
  --env-file "$KEY_FILE" --out "$RUN/autoselection"
```

`runtime.bindings`、`runtime.ordinary_config`、`runtime.dev_evaluator_module` 已有打包适配器，无需现场写 broker。检查每次 SFT 的 ID、顺序、K与其 dev 分数一一对应；发布最优实际评价选集，禁止评价后重新抽样。保留两候选 checkpoint；不额外训练最终选集。

### Claude Code 小池选择

仅此方法的分母是单独200条小池，K=10。把用于 Claude 的 resolved 配置中 max_reads 设为200，保留 token/金额/turn 硬上限。key 文件只需相应 API key；模型 exact ID 与现有 API_CONFIG_ZH 的默认配置一致。先检查真实 CLI 版本/认证/文件工具授权；不用 mock。预检后：

```bash
python -m self_curate.baselines run-claude-selection --config "$C" --pool "$RUN/claude-pool" \
  --include-answers --env-file "$KEY_FILE" --out "$RUN/claude"
```

该模式将有界样本放在工作区的 data/pool_index.jsonl，使用 CLI 文件工具一次选完；未连接的 read_samples/evaluate_recipe 工具不宣称可用。只允许该独立工作区和必要 API 网络，不能给 agent 挂载旧结果、最终 benchmark、凭据目录。缺费用/usage按现有规则报未知或阻断，不编造费用；本短测不修改既有失败政策。

## 6. 成功、阻断与交付

每方法独立目录。静态选集验证 exact-K、唯一、属于冻结池、顺序/内容/身份/hash，消费检查到 job 即止，不因验证消费接口启动 SFT。一个方法阻断不能写成全体通过；其余独立方法可继续。涉及共享资产不可信时停止依赖它的步骤。

返回一个紧凑包，目标20MB以内：REPORT.md、方法汇总CSV、profile/resolved配置去敏版、资产与依赖版本清单、运行命令/退出码、selection IDs与receipt/hash、少量代表日志、UDS两epoch和Auto两评价的cost/恢复摘要、NICE奖励/符号/截断诊断、Superfiltering覆盖率、API usage/费用账本去敏版。超过大小时先列文件清单再精简，不静默丢弃失败证据。

不要返回权重、optimizer、完整梯度矩阵、全量rollout、容器、大缓存。它们保留在服务器，报告路径和checksum。不得提交、推送、合并 Git，不得删除旧证据。

## 7. 本地证据和边界

本地重跑原29项CPU检查；新增短测准备契约、warmup hash篡改拒绝、NICE chat模板/20次生成/并发1/真实EOS保留检查。均是CPU、tiny model或显式替身；真实Qwen/GPT-2、GPU/FSDP2、完整上游SAE资产、真实API和容器仍由执行站点验收。不要把这份handoff理解成已经跑通上述服务器任务。


## 8. 2026-12-02 ??????????

`prepare_short_test.py` ???? `--model-path` ? Qwen3-4B fast tokenizer ??
`tokenizer_hash/template_hash`??????????
`tokenizer_hash` ? `length_tokenization.tokenizer_hash/template_hash`??????
`manifest.tokenized=true`?`manifest.max_length=8192`????????????
???????????????? tokenize???? `--preparation-receipt` ????
??????????? 9B ?????????????? TACO ????????

```bash
python scripts/baselines/prepare_short_test.py   --pool "$QWEN4B_FROZEN_POOL" --out "$RUN"   --model-path "$MODEL" --proxy-path "$GPT2"   --bindings "$VERIFIED_SITE_BINDINGS" --gpu-uuids "$FOUR_IDLE_GPU_UUIDS"   --preparation-receipt "$TOKENIZER_TEMPLATE_RECEIPT"
```

??????????/tokenizer/template ? TACO ????? Qwen3-4B ??
tokenized pool??????????? Qwen3.5-9B tokenized pool ?????

AutoSelection ????????? versioned feature manifest?IFD/varentropy
????????tokenizer/template/algorithm ???ngram/action-object ???
?????MONA ???????? SAE sparse vector ?????????????
? feature dict???? manifest ?????????????????

????????????? `materialization-*.jsonl + .manifest.json`???
?? ID??? content checksum?pool fingerprint?recipe identity?selection hash?
?? SFT?dev ?????????? selection ??????????????
?? recipe??????? resume ????????


API cost caps (2026-12-02): AutoSelection USD 1 per search; Claude Code USD 5 per selection. Generated configurations inherit these caps. Check and update previously generated run configurations before starting; do not reset an existing spend ledger.


2026-12-02: Claude Code selection now uses the explicit official model ID claude-sonnet-5-5 (Sonnet 5.5), per user request. Standard USD/MTok pricing: input 2, output 10, cache read 0.10, cache write 5m 2.50 / 1h 4 (official Claude pricing). Per-selection cap remains USD 5. No real API invocation; server must verify CLI/model access and record actual model/usage before selection. Existing generated configs/environment overrides require updating.


## OpenCode Go ???2026-12-02?

???????? baseline.json / baseline-auto.json ?????? Go ????? exp-baselines{,-native}.json ???
??????????? .env ?? `OPENCODE_API_KEY=...`??????? `--env-file` ?????????????????????????????

- AutoSelection?`deepseek-v4.1-flash`?Go OpenAI-compatible transport?????? self-curate-baseline-short/1.0?????????? x-opencode-session?
- Claude Code ????Go `claude-haiku-5-5`????????? Go ? ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN?????????????? Haiku??????? Claude settings ??????
- ????? Go Console ? Extra Usage????????????????????????????
- ????? Go ???????????AutoSelection ???????????/????????? GPT-4o-mini ???????????Go allowance/cash ? CLI ???????????????????? unknown????? AutoSelection $1 / Claude $5???? token/call/turn ???
- API ??????? SELF_CURATE_OFFLINE=1 ? HF_HUB_OFFLINE=1?????????????????????????????????
- ??? Go provider variant ?????? GPT-4o-mini / Sonnet 5.5 ????????????

??????????????????? --config ???????????????
```bash
python -m self_curate.baselines.opencode_go --config "$RUN/baseline.json" --out "$RUN/baseline-go.json"
python -m self_curate.baselines.opencode_go --config "$RUN/baseline-auto.json" --out "$RUN/baseline-auto-go.json"
```
??????? key ????????CLI ??????????????
```bash
python -m self_curate.baselines api-preflight --config "$RUN/baseline-auto.json" --env-file "$KEY_FILE" --require-keys --check-cli
```
??????? https://opencode.ai/docs/console/harnesses/claude-code/ ? https://opencode.ai/docs/console/api/models/ ?
