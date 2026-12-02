# EXP001 Qwen3-4B rerun — 执行交接（2026-12-01）

## 0. 执行范围：先读本节

这是新一轮 EXP001，不是继续旧 Qwen3.5-9B run，也不是 EXP002。
执行者是服务器上的 Codex；先盘点并复用现场资产，再补齐新资产和派生镜像，完成预检后执行本轮完整流程。
不要调用默认 `exp001.json` / `sources.json`；以下所有命令必须明确指定新文件。
不暂存、不提交、不推送、不合并 Git；不修改旧结果、旧冻结计划、旧镜像tag、旧缓存或旧asset seal。
不调用付费API。遇到资源、文件身份或checker错误停止对应阶段，不能伪造通过或因零分换题。

本轮权威文件：

- `configs/ordinary/exp001_qwen3_4b.json`：普通训练、测评、调度与最终checkpoint保留。
- `configs/ordinary/exp001_qwen3_4b_nice.json`：EXP001简化NICE，非EXP002论文复现版。
- `configs/ordinary/sources_qwen3_4b.json`：仅本轮主模型及所需源，固定revision。
- `configs/ordinary/environment_qwen3_4b.json`、`docker/Dockerfile.qwen3-rerun`：新环境派生与验收。
- 本文：执行顺序、资产复用及交付要求。

模板配置 `approved=false`、GPU UUID为空是刻意保留的机器绑定门禁，不代表研究参数未决定。
复制一份到新运行目录，填写8张实际H200的UUID；做完真实预检才写 `approved=true` 并冻结计划。
禁止复用旧 `server_smoke_passed`、旧smoke回执或手写一个passed=true代替新验收。

## 1. 已批准研究方案

主模型为原版 `Qwen/Qwen3-4B`，不是Base、Qwen3.5-4B或2507；本轮不自动展开Llama/Mistral三模型矩阵。

| 参数 | 固定值 |
|---|---|
| 全参 | embedding/lm_head在内全部参数，BF16前向、FP32 master/Adam状态 |
| LR | 5e-6、1e-5，每个分支独立从原始基座开始 |
| AdamW | beta=0.9/0.999、eps=1e-8、weight_decay=0.01、max_grad_norm=1 |
| Decay分组 | 使用锁定HF Trainer默认分组；保存实际分组，bias/norm排除，不能声称所有参数都衰减 |
| Scheduler | cosine；warmup=总更新步的3%，记录实际整数warmup步及LR曲线 |
| 完整训练输入 | 模板化总长8192；超长整条排除；packing=false |
| 监督 | 仅assistant payload及模板原生EOS；user/system/pad=-100 |
| 普通global batch | 32，不因调度、OOM或卡数偷偷改变 |
| 普通几何 | 六组1/1/2/2/1/1卡；micro4，单卡accum8/双卡accum4，均global32；见§5预检 |
| Seed | 42，随机比例嵌套；同方法两LR使用完全相同冻结ID和顺序 |
| Full | 1epoch |
| Random5 | 3epoch |
| Random10/20/30 | 各2epoch；不加Random50 |
| 每领域/每LR组内顺序 | Random10→20→30→5→Full |
| 测评/报告 | 每个保存epoch均测，不用benchmark选最优节点；最后epoch为primary |
| 长期保留 | 普通同领域/方法两LR比较最后epoch主指标宏平均，保留胜者1份；NICE保留high−low宏平均差最大那档LR的high/low两份；详见§7 |

共30个普通SFT分支、60个epoch节点、11组Initial + 220组节点测评 = 231组普通评估。
旧结果只能作为历史参照，不替代新模型Initial。

## 2. Benchmark与资产链接

| 领域 | 本轮任务 |
|---|---|
| Coding | LiveCodeBench release_v6；MBPP+；BigCodeBench instruct/full |
| Math | AIME2025；AIME2026；OlympiadBench英文纯文本开放数学；GSM-Plus；HMMT February2026 |
| IF | IFBench；Multi-IF英文完整三轮；IFScale本地单次适配 |

删除HumanEval+、MATH500、IFEval；不加入LiveCodeBench Pro，不额外下载它。
保留项沿用旧锁定revision/题量/逐benchmark输出预算，不按分数筛题。
GSM-Plus仍10552记录ID/10551题面hash；Multi-IF仍896完整三轮、13排除记录。
新HMMT/IFScale固定输出8192、逻辑上下文16384；训练8192与输出8192不是同一个限制。
所有请求检查实际模板化prompt长度+输出预算不超过对应逻辑窗口。

| 新资产 | 官方入口 | 固定版本 |
|---|---|---|
| Qwen3-4B | https://huggingface.co/Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` |
| HMMT文本题集 | https://huggingface.co/datasets/MathArena/hmmt_feb_2026 | `589a53fe152febc0f4f99f3e561007bf8da8e664` |
| HMMT原题/解答 | https://www.hmmt.co/www/archive/292 | 2026-02-14赛事 |
| MathArena实现参考 | https://github.com/eth-sri/matharena | 本项目不调用其模型裁判 |
| IFScale | https://distylai.github.io/IFScale/ | 见下行 |
| IFScale源码/规则 | https://github.com/DistylAI/distylai.github.io/tree/4ee2d961c9847993d8101d32be0d9b3f888ba94c/src | `4ee2d961c9847993d8101d32be0d9b3f888ba94c` |

HMMT用MathArena **33题版本**，不是整个赛事所有题。HF split名虽为train，在本项目用途只能是final_test。
判分采用已有Math-Verify boxed答案协议，不能标为完整复现MathArena评分器。

IFScale没有在本轮核实到官方HF题集，不造HF链接。使用官方500个关键词CSV（无表头）、官方build_prompt/sample_options/evaluate_constraint纯函数。
固定density=10..500、步长10、seed=0..4，共250条题单；只生成一次并冻结，用同一题单测Initial和全部节点。
实现是 `ifscale_local_single_attempt_v1`：本地greedy生成一次，关键词约束准确率，报告50档均值/标准差及等权宏平均。
**与上游差异必须写进结果**：上游有外部LLM coherence检查和重试；本轮不运行这两个环节、不调用OpenRouter，不把单词列表得高分解释成完整报告能力。
保留原始答案供报告质量审计；不因短答、不连贯或低分重生成，也不默默丢失败样本。
这属于本地适配而不是完整官方协议；如果研究上必须要coherence评审，先单独报告并讨论，不现场引入付费评审。

## 3. 复用清单：哪些复用，哪些必须重建

先在服务器找回旧EXP001的 source-lock/source-bindings/asset-seal、raw导出与source sidecar、Numina抽样回执、benchmark manifest、EvalPlus缓存、grader镜像digest、GPU镜像digest。
记录实际绝对路径及sha到新目录的 `asset-reuse-inventory.json`，标注reuse/new/rebuild及来源。不要猜测路径。

可以复用：

- TACO **train原始导出**及source sidecar；Numina1.5原始源和已验证的按source→problem_type抽50k文件；Tulu IF原始导出。
- 同revision的旧benchmark源文件和官方checker；MBPP+官方增强测试缓存；BCB独立grader及其所有依赖。
- 现场HF下载缓存、已验收CUDA/PyTorch/vLLM基础镜像；CPU沙箱、NVML监控基础设施。
- 原生技能标签/来源映射可按ID+内容/来源hash验证后复用，不按行号拼接。

必须新建：

- Qwen3模型快照、真实tokenizer/template身份及完整输入长度；不能复用Qwen3.5 tokenized/Arrow缓存。
- HMMT/IFScale题单、隔离manifest；并将**全部11项实际题单**用于新准入隔离。
- 新Qwen3准入池、新seed42嵌套Random清单、新plan/run/session/Initial。
- 新配置及新代码环境smoke回执、新镜像digest、新source lock/bindings与版本化asset seal。

不要把旧8192准入池直接当新raw：旧模型排除的样本可能在新tokenizer下可准入，反之亦然。
原来Random5清单保留作历史证据；本轮分母是新准入池，应重新冻结并报告清单变化，不能沿用旧名字暗示同一清单。
长度报告必须返回领域级准入前后数量、排除原因和长度分位数；另外核查source/技能排除分布。
正式准入 `--blocked` 从新benchmark manifest逐项枚举path，不通配JSONL；排除记录不是任务题单。
TACO test不用于开发；数学proof可SFT、不能进入自动判分dev。标签末尾发布仍保留，50/技能不足如实记缺额。

## 4. 网络准备与镜像：复用旧文件，不覆盖旧元数据

以下为Linux示例，执行Codex先填写真实路径；所有参数必须是服务器可见的绝对路径，容器内外挂载路径一致。

```bash
export PROJECT=/absolute/path/to/new/checkout
export ASSETS=/absolute/path/to/existing/shared/assets
export PREP="$ASSETS/reruns/qwen3-4b-20261201"
mkdir -p "$PREP"
cd "$PROJECT"
export PYTHONPATH="$PROJECT/src"
python -m self_curate.experiments.ordinary lock \
  --registry configs/ordinary/sources_qwen3_4b.json --output "$PREP/source-lock.json"
python -m self_curate.experiments.ordinary download \
  --lock "$PREP/source-lock.json" --storage "$ASSETS" --include-models \
  --bindings-output "$PREP/source-bindings.json"
```

同HF缓存/同git revision已存在时复用；不同revision的旧grader目录不可覆盖或checkout，另选资产目录后做显式路径绑定。
新registry不含旧9B/3.5-4B/Llama模型，不重新下载它们。
将已核验的旧EvalPlus缓存根目录写入**新**source-bindings的evalplus_root（读其manifest并校验MBPP+文件sha），不要重新生成/覆盖旧缓存。若旧缓存缺失或损坏，按§13下载到新缓存目录并绑定，不能跳过MBPP+增强测试。

```bash
python -m self_curate.experiments.ordinary benchmarks \
  --lock "$PREP/source-lock.json" --bindings "$PREP/source-bindings.json" \
  --output "$PREP/benchmarks"
python -m self_curate.experiments.ordinary seal \
  --storage "$ASSETS" --lock "$PREP/source-lock.json" \
  --bindings "$PREP/source-bindings.json" --output "$PREP/asset-seal.json"
```

`--bindings-output`与`seal --output`为本轮新增：必须使用新路径；禁止覆盖 `$ASSETS/source-bindings.json` / `$ASSETS/asset-seal.json`。
封存会校验大文件，需要时间；复用是避免重复下载/重新准备，不是跳过身份核验。

派生镜像从现场旧GPU/CPU grader的**实际sha256 digest**构建；不给一个未经现场验证的registry tag当成已可用镜像：

```bash
docker build -f docker/Dockerfile.qwen3-rerun --target gpu --build-arg BASE_IMAGE="$OLD_GPU_DIGEST" -t self-curate-qwen3-gpu:20261201 .
docker build -f docker/Dockerfile.qwen3-rerun --target grader --build-arg BASE_IMAGE="$OLD_GRADER_DIGEST" -t self-curate-qwen3-grader:20261201 .
```

新Dockerfile保留已验收CUDA/PyTorch/vLLM，不盲升依赖；要求Transformers5.22.0及pandas/pyarrow，与当前Trainer API一致。
该版本 `warmup_steps=0.03` 本身表示比例，实际步数为ceil(total_steps*0.03)，不要按旧版本API认定它是0.03个step。
缺依赖/版本不符时在新派生环境修复、pip check、freeze，再做新验收，不能在旧环境原地升级。
本地未构建镜像；`environment_qwen3_4b.json`中的新digest留空，执行方构建成功后记录实际值、Dockerfile hash、pip freeze及驱动/CUDA版本。
BCB继续用其独立验收过的grader digest，检查它实际执行的是当前project挂载，避免镜像旧代码覆盖新代码。

## 5. GPU调度与预检

机器：8×H200 141GB。当前正式模板显式配置6个lane，顶层 `pipeline.lane_gpu_counts=[1,1,2,2,1,1]`。
按稳定domain/LR组序：coding两个单卡组、math两个双卡FSDP2组、IF两个单卡组；GPU UUID连续且互斥。单卡micro4×accum8、双卡micro4×accum4，均global32。
这是明确分配8张卡的布局，不是经过实测的最快布局。现场须比较单卡分支并行和双卡FSDP2，再冻结运行副本；不自动切换。
若选择8个单卡lane，必须同时显式设置 `lanes=8,lane_gpu_counts=[1,1,1,1,1,1,1,1]`；这里只有6个顺序组，因此只有6个lane有任务。
旧的嵌套 `server_layout_alternative` 已移除，校验器拒绝该无效字段，不能以为它会自动生效。
长序列预检不通过可显式冻结micro2：单卡accum16、双卡accum8，仍global32。不能逐分支自动改变配置。
不在同卡同时放两个完整FP32 master/Adam训练副本；训练与vLLM不得在同卡重叠；不通过量化优化器/LoRA挤显存。
`pipeline-layout.json` 保存实际widths、GPU UUID、layout name及width hash。不得仅凭8卡有进程声称吞吐最优；后期组结束时不复制任务填卡。
Initial使用8个TP1 vLLM副本并跨benchmark复用；单卡lane使用1个、双卡lane使用2个TP1生成副本，其他lane可继续训练/生成。
CPU grading仍最多2路，每路8CPU/48GB；不能因为多了lane放开无限CPU判分。
NICE在普通实验全部通过后独占机器；warmup仍8卡global32，子集仍两路4卡/global8，梯度采集独占授权卡。

冻结正式配置前，必须在**新镜像、新Qwen3快照、新代码**上通过：

1. Qwen3真实模板/ID/offset/labels表：答案末尾原生EOS恰好被监督；user/system/pad不监督；不是手工拼字符串冒充模板。
2. 8192真实/构造长度的full backward+optimizer update、FP32 master/Adam与BF16前向证据。
3. 单卡micro4/accum8与双卡micro4/accum4，以及必要的micro2备选短测：有效监督token/s、峰值显存、步时；统一冻结layout及对应累积，不得逐分支自动调参。
4. 原生checkpoint保存/加载/轮内继续：模型、optimizer、scheduler、单rank `rng_state.pth`（双/多卡为每rank rng_state_<rank>.pth）、global_step和成本匹配。
5. 新模型vLLM TP1，非thinking；检查native EOS停止、finish_reason、length截断和重复输出；Initial/SFT模板及停止设置一致。
6. 三个coding checker及其余保留checker的小样本真实判分；HMMT参考答案解析；IFScale 250任务与关键词判分。
7. 8张UUID授权/旧进程占卡拒绝与NVML利用率、显存、功耗；不杀未知进程。
8. NICE梯度probe用本轮模型通过，probe不冒充正式400rollouts/训练。

只记录通过的内容。预检失败保留错误，不改分数或换benchmark。global32、WD/LR/epoch等研究参数不自动变化。

## 6. 正式顺序与命令

1. 资产盘点→下载新模型/新benchmark、复用其余源→派生镜像→真实预检。
2. 用Qwen3 tokenizer重做三领域8192准入（数学复用已验证的准入前50k抽样）；冻结新池及长度/隔离报告。
3. 在运行目录生成配置副本，填真实UUID、保留全部研究参数、记录预检后approved=true；写pools.json领域到准入目录映射。
4. 准备server-bindings，保存新的seal/smoke/checker digest绑定。

```bash
python -m self_curate.experiments.ordinary server-bindings \
  --lock "$PREP/source-lock.json" --sources "$PREP/source-bindings.json" \
  --benchmarks "$PREP/benchmarks/manifest.json" --storage "$ASSETS" \
  --asset-seal "$PREP/asset-seal.json" --project "$PROJECT" \
  --run-root "$NEW_RUN_ROOT" --grader-image "$NEW_GRADER_DIGEST" \
  --output "$PREP/server-bindings.json"
```

生成的bindings会保留 `server_smoke_passed=false`；执行Codex应将真实smoke报告路径/sha、通过状态、同一asset seal及grader digest、独立BCB digest补入新bindings，禁止照抄旧报告。
服务端原始模型的 `base_path/loader/model_hash` 从新bindings读取，禁止拿旧训练checkpoint代替原始Qwen3。

```bash
python -m self_curate.experiments.ordinary plan \
  --config "$NEW_RUN_ROOT/exp001_qwen3_4b.runtime.json" \
  --pools "$NEW_RUN_ROOT/pools.json" --output "$NEW_RUN_ROOT/plan"
python -m self_curate.experiments.ordinary run \
  --plan "$NEW_RUN_ROOT/plan/plan.json" --bindings "$PREP/server-bindings.json"
# 同一run恢复，确认无遗留占卡进程：
python -m self_curate.experiments.ordinary run \
  --plan "$NEW_RUN_ROOT/plan/plan.json" --bindings "$PREP/server-bindings.json" --resume
```

实际流程：**新基座Initial完成全部11项生成、判分、题量/文件校验 → 三领域普通分支 → coding NICE → 标签发布/分布/未来dev缺额报告 → 汇总打包**。
不能边补Initial边启动正式SFT；真实零分允许，只要基础设施正常。
计划冻结后改代码/数据/配置需要新计划；不能手改plan hash掩盖变化。

## 7. Checkpoint与恢复

每个普通epoch都保存并测评；在该分支所有节点的结果、成本与权重身份通过后，先清理中间checkpoint，暂留最后epoch。普通阶段全部分支测完后，按同领域、同方法配对两档LR：用最后epoch该领域各benchmark的主指标（0..1）等权平均，保留宏平均更高那档的最终完整checkpoint，另一档最终checkpoint再清理。平分保留较小LR=5e-6；任一分支缺评测/分数/回执或候选权重核验失败，不执行这一轮择优删除。最终3领域×5方法=15份普通checkpoint。
NICE所有节点均测评；最后progress=1.0的三个正式coding benchmark主指标等权平均。对每档LR计算有方向差值 `high_mean - low_mean`（不是绝对值），保留差值最大的那档LR的high、low最终checkpoint配对，共2份；不跨LR各挑一个，不用taco_dev诊断选权重，不从中间节点挑。平分保留较小LR=5e-6；warmup最后checkpoint及命名Adam评分状态仍独立保留。
失败不清理；原始模型永不清理；不保存额外重复final大副本。
清理receipt记录被删与保留目录及hash；重启验证receipt后跳过完成分支，保留checkpoint缺失或被改必须拒绝。
保留最后native checkpoint目前也保留optimizer/scheduler/RNG以维持完整身份和恢复能力；没有实现完工后瘦身，不要手动删状态造成identity失配。
最终长期保留为15个普通+2个NICE子集checkpoint，另加warmup和原始基座。择优清理在各阶段全部分支完成后执行，阶段结束前会暂存两档LR的最终权重，因此磁盘峰值不能按17份估计；执行方用实际保存体积测算并预留空间。节省的是磁盘，并不减少训练显存。
run/session UTC时间+短ID；恢复同run新增session，不覆盖旧日志。

## 8. 结果返回：紧凑且能诊断

返回小型压缩包：REPORT.md、Initial与逐epoch分数CSV、训练成本CSV、各benchmark题量/协议版本、停止/截断/重复统计、长度准入汇总、环境与资产/配置/计划hash、保留checkpoint路径/体积/hash、失败清单、标签汇总。
IFScale另附50档均值/标准差，明确无coherence judge；HMMT注明33题及项目判分器。
保留全部逐题答案、逐rank完整日志、权重/optimizer和大缓存在服务器，返回索引与少量代表样本；不要打包巨型原始结果给用户。
货币价格未提供时只报GPU-hours/CPU时间/token/墙钟时间，不编造费用。

## 9. 本地与服务器边界

本地可以验证配置/调度分片/Mock完整普通矩阵、官方IFScale纯规则与题单、HMMT字段、保留/恢复/篡改拒绝等CPU契约。
真实Qwen3 tokenizer、全参梯度/多卡NICE、vLLM、容器构建与官方grader仍须执行现场验收。
本地CPU通过不能替代本节真实预检，也不能声称已测得H200吞吐最优。

## 本轮本地验收记录（2026-12-01）

- `runs/qwen3-rerun-review/check.py`：退出0；8组CPU检查覆盖旧/新配置、两种GPU布局/global32、官方IFScale250题及评分、HMMT字段、最后checkpoint保留/恢复/篡改拒绝、版本化seal，以及公共plan→Initial→30分支/60节点/231组模拟评估与resume不重写结果。
- `runs/qwen3-rerun-review/check-contracts.py`：退出0；实际固定版本HMMT33题+IFScale250题进入公开prepare接口并产出manifest；生产TrainingArguments表达式的单/双/四卡配置；单/双rank RNG文件恢复及缺失拒绝；全部新JSON可解析。
- compileall及git diff --check通过；旧exp001.json、exp001_nice.json、sources.json无差异。
- retained ordinary smoke实际重跑退出1：缺smolagents，记为阻断，不能写通过。
- 日志在 `runs/qwen3-rerun-review/check-final.log`、`contracts.log`、`ordinary-smoke.log`。这些文件仅存在忽略的runs/中，结果均不作为模型能力或服务器吞吐证据。
- 未下载模型权重、未执行GPU/训练/容器构建、未调用付费API、未操作Git提交。


## 2026-12-01 审计修复与再次验收

- 11项benchmark都冻结expected_count：LCB1055、MBPP+378、BCB1140、AIME25/26各30、Olympiad674、GSM-Plus10552、IFBench300、Multi-IF896、HMMT33、IFScale250。任何偏差均拒绝，不按模型得分换题。Multi-IF逐轮验证prompt/role/content、instruction list、kwargs及长度对应，异常行保留原记录和原因；仍要求英文909、完整896、排除13。
- recipe callback保留HF CallbackHandler的optimizer注入方式；实际optimizer不存在或groups为空直接失败。没有因为错误的审计根因迁移Trainer生命周期。
- NICE `reference.json`绑定warmup配置和数据；Adam回执绑定模型identity、文件hash、全部named parameter key/shape/FP32 moment dtype/step，worker重新读取核验并与当前模型坐标逐一匹配。旧格式回执不自动迁移。
- NICE `rollout-cost.json`、`gradient-cost.json`累计各launcher attempt的分配GPU时间，包含加载、等待和已记录失败；不代表真实GPU利用率。`cost-summary.json`汇总warmup、评分和每个子集最后累计训练成本，不相加三个checkpoint累计值。benchmark测评成本仍单列在summary.csv，货币价格未知则不填。
- 评分attempt若进程被强制终止，可能留下running状态；先核对进程、日志并补实际资源回执，禁止删除记录后假装零成本继续。原输出不覆盖，不静默重训。
- CountSketch保持GPU计算并开启PyTorch严格确定性模式，CUBLAS workspace配置在worker启动前设置；不支持确定性内核时显式失败。服务器必须在固定环境重复评分、核对向量与最终ID一致性；本地CPU重复不代表CUDA验收。
- GPU/grader镜像分别按environment_qwen3_4b.json required_modules_by_target验证依赖；缺包在新派生镜像修复，不能跳过或污染旧环境。仍需执行真实tokenizer EOS/user/pad、FSDP2恢复、vLLM和官方grader预检。


本轮最终CPU统一检查：`runs/qwen3-rerun-review/final-audit-20261201-120918/results.json` 的8个命令全部退出0，包含targeted、contracts、ordinary mock、NICE mock、legacy smoke、compileall、diff-check、旧配置无差异。targeted为8组；legacy smoke在runs/隔离依赖和loopback NO_PROXY下完整通过50项，先前缺包/代理失败日志保留。以上“retained smoke退出1”属于修复前记录，以此处最终记录为准。实际GPU/tokenizer/容器验收仍未完成。修复明细和DS复审指令见 `EXP001_QWEN3_4B_AUDIT_FIXES_ZH.md`。


## 11. 最终启动核对（2026-12-01 补齐）

执行入口只使用本文件和四份profile：`configs/ordinary/exp001_qwen3_4b.json`、`configs/ordinary/exp001_qwen3_4b_nice.json`、`configs/ordinary/sources_qwen3_4b.json`、`configs/ordinary/environment_qwen3_4b.json`，不要启动旧9B交接或Coding短测/EOT重训交接。主模板 `approved=false`、GPU UUID及环境digest未填写是有意的：执行端完成真实预检后，在新运行目录复制配置并填真实值，再生成新plan。不得直接篡改冻结plan。

- 普通实验：全参、完整输入8192、global32、seed42、LR5e-6/1e-5、weight_decay0.01；Random10→20→30→5→Full。epoch依次2/2/2/3/1，各LR独立从原始Qwen3-4B开始；每epoch测，阶段末按§7在两LR之间择一保留最后epoch原生checkpoint。
- 先完成全部11项Initial再训练。普通30分支/60节点/231组（含Initial）；随后NICE四分支/12节点/48组。NICE每分支为3节点×（3个coding benchmark+1个诊断）=12组，不是16组。
- 正式NICE仅20题×20rollout=400；2题×1次仅是梯度probe，不改变正式计划。warmup数据/config身份必须由生产job传入worker核验；缺失或不一致直接拒绝。
- 吞吐预检覆盖world_size=1和2：单卡micro/accum为4/8或2/16，双卡为4/4或2/8，全部global32。记录每卡峰值显存、有效token/s、步时和完整保存/恢复结果；现场选择后冻结配置，模板不表示已测得最优。
- 完成态恢复核对完整low/high选集、候选成员及顺序、四分支、全部progress节点和48项评测，再核对结果/模型/清理/成本回执；缺项不得直接跳过。
- 成本汇总以 `cost-summary.json` 为准。CSV的 `gpu_hours` / `cumulative_gpu_hours` 是各分支节点累计值；跨节点统计使用 `increment_gpu_hours`，不能直接求和累计列，不能把每benchmark重复附带的训练成本再次累加。辅助阶段成本独立列出。
- 旧9B NICE运行缺新receipt/cost-summary时不支持用新代码继续恢复。保留原目录，使用旧冻结代码和环境只读查看或恢复；不要现场补造receipt，也不要覆盖旧结果。本次新目录不受此兼容边界影响。
- 11项实际资产prepare、真实Qwen3结束符labels、FP32 Adam/FSDP2恢复、CUDA重复性、vLLM/官方判分，仍在执行端完成并保留证据；CPU/mock通过不能替代。任何门禁失败先保留日志并定位，不放宽研究协议。


2026-12-01最终收尾检查：`runs/qwen3-rerun-review/final-audit-20261201-125137/results.json`，targeted、contracts、ordinary mock、NICE mock、legacy smoke、compileall、diff-check、旧三配置无差异共8个命令全部退出0。NICE mock新增完整分支/评测/选集/节点缺失拒绝、错误completion计数、MC=10拒绝及实际worker核验语句的数据/config错误绑定拒绝。ordinary mock 30分支/60节点/231组；NICE 4分支/12节点/48组；旧ordinary smoke 50项通过。本地CPU与synthetic/mock结果，不代表GPU/真实模型/容器已验收。首次新增检查的Python包上下文错误日志保留，最终重跑已通过。未启动正式实验或提交Git。


## 12. 训练末尾监督：启动前必须返回实际证据

生产入口是 `src/self_curate/training/ordinary.py::encode_example`，通过统一非thinking renderer渲染完整对话，再由 `training/supervision.py::assistant_eos_index` 精确定位最后assistant正文之后的tokenizer原生EOS。代码不在原始答案文本末尾手工拼字符串、不猜测最后一个EOS ID；未知后缀或无法一对一定位EOS直接报错。

执行端用本轮固定revision的真实Qwen3-4B tokenizer及实际Coding/Math/IF样本，检查真正送入Trainer的 `input_ids/attention_mask/labels`（含一次实际collate后batch），保留小型 `supervision-audit.json`：

1. 记录tokenizer/template hash、`eos_token/eos_token_id`、`pad_token/pad_token_id`和监督策略 `assistant-payload-and-template-eos-v2`。核对本轮实际assistant结束标记（预期为 `<|im_end|>`）与tokenizer原生EOS一致；若不一致停止并报告，不擅自把 `<|endoftext|>` 等另一个token硬填进去。
2. assistant正文的有效token参与loss，正文之后那个原生EOS位置必须满足 `labels[eos_index] == input_ids[eos_index] == eos_token_id`。它经过shift后仍应作为预测目标；EOS之后的换行、角色头、user/system及padding均为-100。user自己的结束标记不得因此被监督。
3. padding即使与EOS共用token ID，也只能按真实位置区分：正文结束位置监督，collator新增pad位置保持-100；禁止按“所有EOS ID”统一改mask。
4. 同时给出每条样本总token数、正文监督token数、末尾EOS监督数，以及末尾少量token的ID/可读形式/label；不需要回传整池原文。至少覆盖不同长度和实际padding批次。
5. 本轮重新生成tokenized缓存；新旧目录分开，不能只改缓存文件名后复用旧labels。训练保持完整输入8192上限，超长整条排除，不截掉EOS，不静默截断。

此项检查失败不得开始正式SFT。Initial与训练节点测评复用同一模型原生chat template、non-thinking和已冻结停止协议，保留finish_reason/输出长度/截断/重复统计。原始数据、benchmark源和已验收镜像基础可以复用，但真实EOS监督证据与新模型环境smoke必须重新生成。


## 13. 加载时检查全部旧资产和环境，缺失必须补齐（2026-12-02）

“复用”不等于假定文件齐全。本轮 `download --include-models` 遍历**新source lock的全部来源**，不仅新模型/HMMT/IFScale；HF使用同一缓存及固定revision，已有文件复用，缺失文件由snapshot下载补齐。下载后检查声明的数据文件、模型config/tokenizer及权重分片。grader checkout核对revision及工作树；旧目录版本错误、缺文件或有修改时不覆盖，改用 `graders/<key>-<revision>` 下载干净副本。若该恢复目录也不完整，停止并保留现场，选择新的资产目录重新下载；不要删除旧目录或跳过检查。

在§4下载完成后，对GPU和CPU grader的**各自实际执行环境**分别运行以下命令。两个容器都挂载同一资产路径和当前项目；不要在宿主机检查一次就当两个镜像通过：

```bash
python -m self_curate.experiments.ordinary preparation-check \
  --lock "$PREP/source-lock.json" --bindings "$PREP/source-bindings.json" \
  --environment configs/ordinary/environment_qwen3_4b.json --target gpu \
  --output "$PREP/preparation-check-gpu.json"
# 在实际CPU grader环境运行，参数路径保持相同：
python -m self_curate.experiments.ordinary preparation-check \
  --lock "$PREP/source-lock.json" --bindings "$PREP/source-bindings.json" \
  --environment configs/ordinary/environment_qwen3_4b.json --target grader \
  --output "$PREP/preparation-check-grader.json"
```

报告逐来源给出固定revision、实际路径、官方URL、缺失原因，并检查Python模块可发现性及Transformers版本。`ready=false`退出1；报告必须保留，补齐后重新检查并保存新回执。此检查是文件存在/revision/依赖发现门禁，**不替代**asset seal的checksum、Dockerfile实际import/pip check及freeze、真实tokenizer/GPU/checker smoke。网络失败、权限问题或损坏文件不能写成已补齐。

- 原始数据/benchmark缺失：重新执行§4固定lock的download；必要时重做export、数学按比例50k抽样和benchmarks prepare，保留source sidecar和抽样证据。不能拿旧tokenized池顶替raw。
- 旧镜像缺依赖或版本不符：在新派生环境安装相应依赖/构建新镜像，再实际import、pip check、freeze并重新smoke；不能只下载模型就忽略环境。依赖是Python/CUDA包时用对应官方包源，不虚构HF链接；不盲升CUDA/PyTorch/vLLM，不改旧镜像。
- MBPP+增强测试缓存缺失/损坏：在含锁定EvalPlus实现的准备环境运行下面命令，写入新目录；随后校验manifest并重新prepare benchmark。HF镜像数据不能代替官方增强测试：

```bash
python -m self_curate.experiments.ordinary evalplus-cache \
  --storage "$PREP/recovered-evalplus" --bindings "$PREP/source-bindings.json" --key mbpp_plus
```

该命令只更新本轮新bindings的evalplus_root，不覆盖旧缓存。已有完好缓存仍按§3直接复用。Numina原始数据和抽样、所有保留benchmark、grader与环境依赖都必须核对；并非只检查新增的两项benchmark。所有补下载在联网准备阶段完成，计算阶段保持离线。

以下HF入口由本轮固定来源表生成；**下载必须使用sources_qwen3_4b.json里的revision**，不能追随网页main。Git checker/IFScale官方地址和固定revision同样在该表，不给IFScale编造HF题集：

| 资产键 | HF仓库 | 官方入口 |
|---|---|---|
| taco_train | BAAI/TACO | https://huggingface.co/datasets/BAAI/TACO |
| numina | project-numina/NuminaMath-1.5 | https://huggingface.co/datasets/project-numina/NuminaMath-1.5 |
| personas_if | allenai/tulu-3-sft-personas-instruction-following | https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following |
| livecodebench | livecodebench/code_generation_lite | https://huggingface.co/datasets/livecodebench/code_generation_lite |
| mbpp_plus | evalplus/mbppplus | https://huggingface.co/datasets/evalplus/mbppplus |
| bigcodebench | bigcode/bigcodebench | https://huggingface.co/datasets/bigcode/bigcodebench |
| aime25 | math-ai/aime25 | https://huggingface.co/datasets/math-ai/aime25 |
| aime26 | math-ai/aime26 | https://huggingface.co/datasets/math-ai/aime26 |
| olympiad | Hothan/OlympiadBench | https://huggingface.co/datasets/Hothan/OlympiadBench |
| gsm_plus | qintongli/GSM-Plus | https://huggingface.co/datasets/qintongli/GSM-Plus |
| ifbench | allenai/IFBench_test | https://huggingface.co/datasets/allenai/IFBench_test |
| multi_if | facebook/Multi-IF | https://huggingface.co/datasets/facebook/Multi-IF |
| taco_test | BAAI/TACO | https://huggingface.co/datasets/BAAI/TACO |
| qwen3_4b | Qwen/Qwen3-4B | https://huggingface.co/Qwen/Qwen3-4B |
| hmmt_feb_2026 | MathArena/hmmt_feb_2026 | https://huggingface.co/datasets/MathArena/hmmt_feb_2026 |


2026-12-02本轮检查：`runs/qwen3-rerun-review/preparation-final-20261202-045911/results.json`，inventory/recovery/contracts/CLI/compile/diff/旧三配置检查共7项exit0。恢复下载为显式mock，覆盖缺文件补齐、模型缺分片、缺依赖/错误版本、旧git副本保护、MBPP-only缓存恢复及重复复用；实际固定HMMT/IFScale prepare回归通过。未下载真实模型/数据，未运行GPU或容器。


## 14. 两档LR最终权重择优保留（2026-12-02用户确认）

新增 `runtime.checkpoint_cleanup.final_lr_retention=best_domain_macro_mean` 和 `nice_final_lr_retention=largest_high_minus_low_macro_mean`，只在本轮新profile启用。所有LR/epoch结果仍完整报告，最后epoch仍是各分支primary；择优仅决定磁盘存档，不能把报告改成只展示胜者，也不能把按最终benchmark择优的权重宣称为独立验证胜者。训练轮次、学习率、Initial门禁和全部测评不变。

普通阶段与NICE阶段分别在所有分支完成、生成服务退出后，先校验全部候选最终权重和结果，再发布 `checkpoint-selection.json`（规则、逐benchmark分数、宏平均/差值、胜者与模型身份）。删除前持久化授权；`checkpoint-retirement.json` 保留被删文件checksum和选择身份，状态记录新receipt hash。恢复依据选择和清理回执跳过被清理分支，不重新训练；胜者checkpoint缺失/被改、选择回执丢失/变化、完成运行的清理回执变化均拒绝。所有分数/成本/日志保留；CSV用 `retained_final_checkpoint` 标识是否仍保留该节点权重。

缺少真实分数不得当0参与正式比较；synthetic mock若无分数，只用显式synthetic的确定性平分路径测试清理，不形成研究结论。旧9B配置没有这两个字段，沿用原行为。


2026-12-02择优存档最终验收：`runs/qwen3-rerun-review/final-audit-20261202-051229/results.json` 八个统一检查全部exit0，另 `checkpoint-selection.log` 数值/实际CPU临时文件清理检查exit0。验证普通宏平均胜者、NICE差最大同LR配对、诊断排除、删除授权后中断恢复、不重复清理及缺评测拒绝；普通30分支/60节点/231组与NICE4分支/12节点/48组mock及恢复通过，旧ordinary smoke50项通过。全部本地CPU/mock，不是GPU验收。
