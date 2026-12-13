# 新旧数据与三模型普通实验启动交接

更新2026-12-11。本文仅普通全参实验；独立LoRA框架短测不在此启动。当前CPU工程检查不是正式GPU/官方grader验收。

## 现行实验配置

旧数据TACO/Numina/Tulu：Llama、Mistral；Random10/20/30各2epoch，Full1epoch，两LR5e-6/1e-5，仅最后epoch测，共48分支。新数据：Qwen3-4B、Llama、Mistral；Random10/20各2epoch、Full1epoch，两LR，新数据每epoch测，共54分支。无Random5，各分支从原始基座独立开始。

全参含embedding/lm_head，global32，完整输入8192，seed42，WD0.01，warmup3%，cosine，Adam0.9/0.999/eps1e-8、clip1。BF16前向、FP32主参数及状态。最后assistant正文和原生EOS监督；user/system/历史assistant/pad不监督。实际三家模板必须检查，不复用旧tokenized缓存。

数学AIME25/AIME26/HMMT主分pass@8：temperature0.6、top_p0.95、seed42派生八次；另独立greedy pass@1，avg@8只作辅助。关闭thinking，参数是ADE启发的统一协议，不声称各模型最优。其余benchmark原单次协议不变。三个基座先测11项，共33逻辑组/105单draw执行组，Initial与SFT协议完全相同。

## 环境准备P与集群执行G严格分开

P和G都先激活各自已验收环境，明确本次checkout路径，避免误导入之前checkout的editable包：

```bash
export PROJECT=/absolute/path/to/current/self-curate
export PYTHONPATH="$PROJECT/src"
python -c "import self_curate; print(self_curate.__file__)"
```

输出必须指向本次PROJECT；容器内PROJECT是实际挂载路径。也可在准备镜像时执行 `python -m pip install --no-deps -e "$PROJECT"`，但仍核验导入路径；不在GPU任务中联网装依赖。

P在联网准备端操作，不提交GPU任务。新checkout/PREP/RUN，先只读核验旧模型/数据/11题单/checker/EvalPlus完整缓存/BCB离线NLTK/DNS/TLS/镜像及seal。已核验快照复用，缺失或损坏补到新目录，不能覆盖旧证据。下载不等于完整性验收。

sources_next.json现在可直接用于现有ordinary lock/download，包含原benchmark/grader和新三模型/三数据。执行端HF访问凭据只放环境变量。P准备命令（PREP必须位于ASSETS下的新目录，RUN位于bindings.run_root；准备端与所有计算节点使用相同绝对挂载路径）：

```bash
python -m self_curate.experiments.ordinary lock --registry "$PROJECT/configs/ordinary/sources_next.json" --output "$PREP/source-lock.json"
python -m self_curate.experiments.ordinary source-access --lock "$PREP/source-lock.json" --storage "$ASSETS" --include-models --output "$PREP/source-access.json"
python -m self_curate.experiments.ordinary download --lock "$PREP/source-lock.json" --storage "$ASSETS" --include-models --bindings-output "$PREP/source-bindings.json"
python -m self_curate.experiments.ordinary evalplus-cache --storage "$ASSETS" --bindings "$PREP/source-bindings.json" --key mbpp_plus
python -m self_curate.experiments.ordinary benchmarks --lock "$PREP/source-lock.json" --bindings "$PREP/source-bindings.json" --output "$PREP/benchmarks"
python -m self_curate.experiments.ordinary seal --storage "$ASSETS" --lock "$PREP/source-lock.json" --bindings "$PREP/source-bindings.json" --output "$PREP/asset-seal.json"
python -m self_curate.experiments.ordinary server-bindings --lock "$PREP/source-lock.json" --sources "$PREP/source-bindings.json" --benchmarks "$PREP/benchmarks/manifest.json" --storage "$ASSETS" --project "$PROJECT" --run-root "$RUN" --grader-image "$GRADER_IMAGE_DIGEST" --asset-seal "$PREP/asset-seal.json" --output "$PREP/server-bindings.json"
```

新lock与旧lock不同，在新PREP下重建manifest/bindings并核验题单内容相同，不能手改旧receipt的lock_hash。环境沿用旧依赖后检查三模型和官方grader所需项，必要时派生新镜像并锁digest，CPU准备环境与GPU镜像分别记录。P发布清单、hash、环境锁和missing，不造GPU smoke通过回执。

G离线消费P资产，先真实GPU UUID/显存/挂载/FSDP2/结束符监督/官方容器/NVML/共享锁检查，单分支真实smoke后批准独立研究配置副本，再冻结计划。计算端不静默联网安装。实际资源布局交执行端Codex，不在本地自动申请集群。

## 三个固定子池：都抽约10万条，不依赖旧技能标签

- Coding：按原生domain的generic/algorithmic比例，保留generation_algorithm、llm_judgement、unit_tests、tests_execution_status、average_test_score等存在字段；teacher评价不当作独立正确性证明。
- Math：按problem_source的gsm8k/math/augmented_gsm8k/augmented_math比例；同题稳定保留一份答案，保留expected_answer。使用full train分片，不能混入train_1M等派生split造成重复。
- IF：UltraIF约18.1万源记录，本次同样抽10万；history原生from/value映射human/gpt到user/assistant，保留完整历史，按single/multi及用户轮数比例抽样。

先去重/隔离/整族开发持出，再三tokenizer共同8192准入、分层最大余数及seed42稳定hash抽取。开发题另计，--dev-per-group50是每来源层预留，不是旧技能每类50。超长整条排除，同层补取，不足报缺额。没有native技能则保持pending，不阻塞普通训练，不伪造标签。未来框架标签另行处理。

子池--input支持重复参数/显式glob；--benchmark-manifest读取ordinary-benchmarks-v1并验证题单hash，不通配排除记录。IF同题面别名hash和家族传递闭包均检查；hash隔离不能证明所有语义近重复无污染。

## 实际训练与多worker入口

运行模板configs/ordinary/exp003_runtime.example.json，填UUID及world/micro/accum乘积32。默认8卡micro1×acc4；分支可配置1/2/4/8卡，推理replicas与授权卡匹配，不能直接套8个副本。数值训练参数/监督策略不允许runtime静默修改。NVML已接入新executor的独立worker/session，CPU mock不造测量。

```bash
python -m self_curate.experiments.ordinary.exp003_plan training-plan --config "$PREP/experiment.approved.json" --output "$RUN/plan" --pool old:coding="$OLD_CODING" --pool old:math="$OLD_MATH" --pool old:if="$OLD_IF" --pool new:coding="$NEW_CODING" --pool new:math="$NEW_MATH" --pool new:if="$NEW_IF"
python -m self_curate.experiments.ordinary.exp003_execute preflight --plan "$RUN/plan/plan.json" --bindings "$BINDINGS" --runtime "$PREP/runtime.json" --output "$PREP/preflight"
python -m self_curate.experiments.ordinary.exp003_execute initial --plan "$RUN/plan/plan.json" --bindings "$BINDINGS" --runtime "$PREP/runtime.json" --output "$RUN/initial"
python -m self_curate.experiments.ordinary.exp003_execute run --plan "$RUN/plan/plan.json" --bindings "$BINDINGS" --runtime "$PREP/runtime-worker0.json" --initial-root "$RUN/initial" --output "$RUN/branches" --shard-index 0 --shard-count 2
```

第二worker用index1和同shard-count2、独立GPU runtime，共享冻结plan/Initial及结果根；可用--models/--domains/--data/--job-ids分工。每分支独占lease，不能多worker同时改全局state。普通实验不要使用旧exp003_plan run --bundle-dir V3桥接。

旧Random IDs通过training-plan --selection old:coding:random10=/path/ids.json导入（数组或{ids:[...]}），验证成员/配额/嵌套并记录SHA；其他领域比例同理。不导入时生成新固定清单，不能假称与旧Qwen相同。

## 代码版本和计划

首次启动可以在完整的最新检出上重新执行环境预检、生成 training-plan 和 Initial。记录 commit 和 plan.source_code_hash。生成计划后冻结整个 src/self_curate 及安装环境。即使只更新框架模块也会改变源码哈希，已有计划的后续分支、补测和恢复应使用原目录及对应源码。需要更新时另建检出和运行目录，勿覆盖旧计划或修改哈希。

## 命名、恢复与清理

计划UTC时间+短ID，分支带plan run ID和完整job hash，每次启动新session。训练input/监督token、更新步和墙钟/GPU资源，生成input/output token、CPU判分耗时、NVML分别保存。无价格金额null，不与云区间重叠相加。

默认每50更新步和每epoch保存完整恢复状态；恢复optimizer/scheduler/匹配rank RNG/global_step。最后未保存更新可能重做；无完整节点不静默从头跑。相同输出--resume，已训练只补测评，未启动分支fresh；更改配置/数据/协议须新计划，不手改hash。恢复专用节点不增加评测，但纳入最终清理。

runtime retire_checkpoints=true仅在所有规定结果/成本/模型身份核验并停止服务后删除本分支权重；失败保留，清理receipt可恢复。预估恢复节点磁盘峰值。不删基座、数据、题单/旧证据。返回紧凑报告/CSV/失败索引/固定代表答案，不返回权重和完整大日志。

## 启动前未验收的真实边界

本地已核对三个源原生样例和tiny/CPU接口，但真实10万池及三tokenizer、GPU/FSDP2保存恢复、vLLM采样、官方grader/镜像、NVML及跨主机文件锁仍需执行端验收。现场错误并非全部修复，按EXP003_ERROR_MATRIX_ZH.md检查；未知根因不追认已修，不换分/减题/继承历史豁免绕过。

独立Llama旧Coding NICE控制已提供exp003_nice_control显式入口；CPU/mock入口检查通过，真实GPU、named Adam和官方判分仍须现场验收。可选global64对照独立启用，不混102主矩阵。

---

## 1. 资产盘点与来源

先只读盘点旧资产根目录，逐项验证文件、revision、checksum、seal。旧资产不能因为“曾跑过”而跳过验证。

模型官方链接：

- Qwen：`https://huggingface.co/Qwen/Qwen3-4B`
- Llama：`https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct`
- Mistral：`https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3`

模型revision已固定：Qwen 1cfa9a7208912126459214e8b04321603b3df60c；Llama 0e9e39f249a16976918f6564b8830bc894c89659；Mistral c170c708c41dac9275d15a8fff4eca08d52bab71。执行端核验完整快照；Llama访问权限不足明确阻断。

新数据：

| 领域 | 官方链接 | 固定 revision |
|---|---|---|
| Coding | https://huggingface.co/datasets/nvidia/OpenCodeInstruct | `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d` |
| Math | https://huggingface.co/datasets/nvidia/OpenMathInstruct-2 | `469216e3f46f4dacf476b382e192485ea51a143e` |
| IF | https://huggingface.co/datasets/kkk-an/UltraIF-sft-175k | `1c14ef537756de2a41ee75a61c34711719f18d74` |

旧数据：

| 数据 | 官方链接 | revision | split |
|---|---|---|---|
| TACO train | https://huggingface.co/datasets/BAAI/TACO | `d593ed0a2becbbc952230bb89be09189bf1056dc` | train |
| NuminaMath-1.5 | https://huggingface.co/datasets/project-numina/NuminaMath-1.5 | `1b05109f9e5c1ad06c0663519502416c30b300f8` | train |
| Tulu personas IF | https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following | `fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e` | train |

## 2. Benchmark 资产（不得猜链接）

以下是 `configs/ordinary/sources_qwen3_4b.json` 中的现行条目；执行端仍需核验题量、split、checker 和 manifest。

| benchmark | 官方链接 | revision | 题量 |
|---|---|---|---|
| LiveCodeBench | https://huggingface.co/datasets/livecodebench/code_generation_lite | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | 1055 |
| MBPP+ | https://huggingface.co/datasets/evalplus/mbppplus | `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | 378 |
| BigCodeBench | https://huggingface.co/datasets/bigcode/bigcodebench | `b74c0d0bf70d2c0bc459be537895cca163007f1a` | 1140 |
| AIME25 | https://huggingface.co/datasets/math-ai/aime25 | `563bb8404243c5f09de6ec262f2db674fe5bce9b` | 30 |
| AIME26 | https://huggingface.co/datasets/math-ai/aime26 | `79037aebdb6580008fb960d17cb21fd3099083e3` | 30 |
| OlympiadBench | https://huggingface.co/datasets/Hothan/OlympiadBench | `91184b52131e7fc9455fef848035173aea8cc01a` | 674 |
| GSM-Plus | https://huggingface.co/datasets/qintongli/GSM-Plus | `3b708db57b96a16e8e3368ed2956990c0809440e` | 10552 记录 / 10551 题面 |
| HMMT Feb2026 | https://huggingface.co/datasets/MathArena/hmmt_feb_2026 | `589a53fe152febc0f4f99f3e561007bf8da8e664` | 33 |
| IFBench | https://huggingface.co/datasets/allenai/IFBench_test | `ed7c12452594b7028b15807b86d3938150b663ae` | 300 |
| Multi-IF | https://huggingface.co/datasets/facebook/Multi-IF | `0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa` | 英文源909；保留896完整三轮，另存13排除 |
| IFScale | https://github.com/DistylAI/distylai.github.io.git | `4ee2d961c9847993d8101d32be0d9b3f888ba94c` | 250，`ifscale_local_single_attempt_v1` |

说明：HMMT 使用项目 Math-Verify，不是官方 MathArena scoring；IFScale 使用官方关键词规则，单次尝试，不引入外部 coherence judge/retry；Multi-IF 的 13 条不完整英文三轮记录以 `multi_if-exclusions.jsonl` 保留原因。

## 3. 环境与离线资源

必须验证：

- Python 支持版本、CUDA、torch、transformers、PEFT（仅独立LoRA框架短测必需）、smolagents、OpenAI 客户端、vLLM。
- 三模型 tokenizer/chat template/EOS，不能硬编码 Qwen 终止符或 thinking 参数。
- FSDP2、GPU UUID/几何、vLLM、官方 grader、BigCodeBench 离线依赖/DNS/TLS、CPU grader 容器。
- 新镜像必须从旧镜像派生并单独锁 digest，不覆盖旧标签。
- 准备端能力与执行端能力分别验收。缺少资源写为具体 blocker，不用“权限不足”一行代替。

## 4. 新数据子池命令

正式 CLI 要求恰好三个真实 tokenizer，禁止 `--char-test` 进入正式 pool。

```powershell
python -m self_curate.preparation.subpool prepare `
  --domain coding `
  --input "<NEW>/OpenCodeInstruct/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d/data/train-*.parquet" `
  --output <NEW>/pools/coding `
  --target 100000 --dev-per-group 50 --seed 42 `
  --tokenizer <QWEN_TOKENIZER> --tokenizer <LLAMA_TOKENIZER> --tokenizer <MISTRAL_TOKENIZER> `
  --benchmark-manifest <BENCH>/manifest.json

python -m self_curate.preparation.subpool prepare `
  --domain math `
  --input "<NEW>/OpenMathInstruct-2/469216e3f46f4dacf476b382e192485ea51a143e/data/train-*.parquet" `
  --output <NEW>/pools/math `
  --target 100000 --dev-per-group 50 --seed 42 `
  --tokenizer <QWEN_TOKENIZER> --tokenizer <LLAMA_TOKENIZER> --tokenizer <MISTRAL_TOKENIZER> `
  --benchmark-manifest <BENCH>/manifest.json

python -m self_curate.preparation.subpool prepare `
  --domain if `
  --input "<NEW>/UltraIF-sft-175k/1c14ef537756de2a41ee75a61c34711719f18d74/UltraIF_llama31_8B_generated_sft_175k.jsonl" `
  --output <NEW>/pools/if `
  --target 100000 --dev-per-group 50 --seed 42 `
  --tokenizer <QWEN_TOKENIZER> --tokenizer <LLAMA_TOKENIZER> --tokenizer <MISTRAL_TOKENIZER> `
  --benchmark-manifest <BENCH>/manifest.json

# 上述路径是模板：以 download 生成的实际本地目录为准。
# --resume 只接受完整 request identity 相同的 staging。
```

同题多答案由 seed42 + content hash 固定；benchmark 题面/家族隔离；dev 整族持出；三 tokenizer 共同 8192 准入；缺额显式失败。技能标签保持pending，普通Random/Full训练不依赖技能标签，不要求先补标。未来框架使用时另行按ID和内容身份标注。

## 6. 独立 NICE 控制与可选对照

该控制不在102分支矩阵内，不是框架内部NICE。先将独立control配置复制到PREP并显式批准；主矩阵也须批准，完成三个模型全部Initial后才能训练。本入口要求8张独占GPU：600候选warmup4epoch/global32，随后两路4卡/global8训练high/low各1000×两LR，重置原始Llama基座；最终仅125步评测，不测42/84。20题×20rollout、只读warmup最后checkpoint及其named Adam、SUM目标/MEAN候选、max任务聚合、CountSketch8192均沿用EXP001简化实现。不能冒称原论文完整NICE。

```bash
python -m self_curate.experiments.ordinary.exp003_nice_control prepare --matrix-plan "$RUN/plan/plan.json" --runtime "$PREP/runtime-nice.json" --control-config "$PREP/nice-control.approved.json" --pool "$LLAMA_OLD_CODING_POOL" --output "$RUN/nice-plan"
python -m self_curate.experiments.ordinary.exp003_nice_control run --plan "$RUN/nice-plan/plan.json" --bindings "$BINDINGS" --initial-root "$RUN/initial" --output "$RUN/nice-probe" --gradient-smoke
# 将nice-probe/gradient-acceptance.json的路径与SHA作为nice_gradient_smoke_receipt/nice_gradient_smoke_sha256绑定到NICE专用bindings副本；不改旧bindings/旧seal。
python -m self_curate.experiments.ordinary.exp003_nice_control run --plan "$RUN/nice-plan/plan.json" --bindings "$NICE_BINDINGS" --initial-root "$RUN/initial" --output "$RUN/nice-control"
# 中断后相同输出加 --resume；不得重建plan或换参考题。
```

GPU runtime必须保持与Initial一致的模型/benchmark/判分身份和采样协议。NICE pool需要Llama模板下8192准入核验，固定原始TACO训练数据，不能用模型分数换20参考题。正式四分支共4个最终节点、16组结果（12正式benchmark+4诊断）；全部结果与成本验证后清理四分支checkpoint，独立warmup保留供receipt/只读Adam验证。清理不按benchmark挑学习率。

- `configs/ordinary/exp003_llama_coding_nice_control.json`：Llama old Coding，20 task × 20 rollout、3000 candidates、600 warmup、High/Low 1000、两 LR；只测最终节点。先诊断旧 20 参考题 13/20 通过，不继承豁免、不自动换题。
- 可选 global64 对照必须使用独立配置，不混主矩阵。
- 新实验不做按最终成绩保留优胜 checkpoint；每分支所有评测/成本/身份核验后停服再删该分支 checkpoint，失败不删，保留结果/成本/状态/hash receipt。

## 7. 结果、清理与打包

- 结果：每分支 `complete.json`、`epoch_checkpoints`、评测结果、成本、状态、失败索引。
- 清理：先 dry-run 列绝对路径和引用关系；只清理已完整评测且无依赖的分支 checkpoint；不删原始模型、数据、题单、旧证据。
- 打包：`summary.json`、`results.csv`、失败索引、少量代表答案、SHA256SUMS；权重和大日志不回传。
- 报告逐分支、逐 benchmark、逐 epoch；不得只报总数。

## 8. 资产/执行阻断清单

- 模型revision已锁定，执行端仍需核验文件完整性。
- 新三领域各100k目标已确定；实际子池与三tokenizer共同准入须在执行端生成并验收。开发持出默认每来源层50条种子、整族扩展，实际规模须写入manifest。
- 普通Random/Full不要求新IF技能标签；HMMT/IFScale/Multi-IF原题单和checker、官方grader镜像digest仍须验收。
- 三模型权重、GPU UUID/几何、FSDP2、vLLM、server smoke receipt、asset seal。
- 真实训练成本和显存未验证。


## HF授权、链接与下载失败处理（2026-12-11核对）

三个模型、三个新数据集官方页面均可访问；页面可读不等于权重下载已授权。Llama API明确gated=manual：

1. 打开 https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct ，登录HF账号，接受条款并申请访问，等待获批。授权归个人账号，另一账号不自动继承。
2. 在 https://huggingface.co/settings/tokens 创建Read或合适fine-grained读取token，允许访问该账号已获准的gated仓库。使用 `hf auth login` 交互登录，或在准备端安全注入HF_TOKEN；不要把key写进handoff、配置、日志或Git。OpenAI/DS/Claude推理API key不能代替HF_TOKEN。
3. 普通lock可读元数据仍不代表下载获批。source-access会HEAD实际权重/数据文件，401/403即报告blocked并exit1，报告不保存凭据/带签名URL；download也会自动先检查，不等到GPU作业失败。
4. 完整本地固定revision模型缓存可复用，source-access标记local_ready，不强制再次联网认证；多分片数据集仍核对远程文件清单，snapshot_download复用已有分片，不因只看到一个Parquet就认为全部齐全。随后仍需asset seal做完整hash验收。账号曾在另一台机器登录不代表新准备机已登录。
5. Qwen/Mistral及三个新数据集本次官方页面无相同的手动Llama授权门禁；仍逐仓库验证锁定revision、实际文件可读、网络/限流。链接可达不保证执行端网络可达。模型/数据集完整下载未在本地执行。

官方授权说明：https://huggingface.co/docs/hub/models-gated 。环境准备在联网准备机完成；离线GPU任务只使用已验收快照，HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE保持启用。

下载清单已按三模型分别设置family/parser，不能将Llama/Mistral当Qwen处理。只下载HF模型分片、tokenizer/config和许可文件；Mistral的consolidated原生格式重复权重不必再下。原有完整HF快照可复用。


## 2026-12-11 通篇复核后的执行要求

- 新计划包含source_code_hash；冻结后不热更新源码。修复前本地生成的旧计划需重新生成；已有正式运行保留其旧代码/计划，绝不手改hash续跑。
- server-bindings现在保存模型repo/revision/loader；本实验重新生成bindings并与锁定三模型核对。不能把旧Qwen绑定改名当Llama/Mistral。
- Initial gate绑定生成/判分协议和资产，不绑定replica数/并发/显存比例；允许Initial8卡、worker1/2/4/8卡，但任务题单、输出上限、温度、采样种子、checker和模型身份必须相同。各worker推理replicas须等于授权UUID数、TP1。
- 多worker必须使用相同bindings.run_root，按UUID共享kernel lease；不重叠分配GPU。NVML仍拒绝未知占卡进程，不杀未知进程。GPU共享锁在现场文件系统上做验收。
- 新普通实验是直接benchmark生成，不启用tool calling/parser；框架harness实验仍使用独立配置，不受此开关影响。
- 每50步及每epoch保存逻辑已合并到唯一on_step_end；未发布的保存中断节点保留并隔离，恢复最近完整节点。已发布节点若损坏则阻断，不静默降级。未发布残片不冒充已验证checkpoint自动删除。
- Dataset投影由rank0原子发布，所有rank经barrier后读取，避免多rank同时写同一文件。
- Mistral原生模板trim assistant两端空白的对齐已适配；源messages不变，渲染tokens必须与原生模板一致，仍仅监督最后assistant+原生EOS，历史/user/system/pad不监督。三个真实tokenizer仍须在准备端抽样核验。
- runtime示例取消旧六lane/按分数留checkpoint元数据；普通executor按每worker配置执行分支，完成验证后清理。多组8卡使用独立runtime与分支shard分工。


准备端路径补充：download必须显式使用新的--bindings-output，不能覆盖ASSETS里旧实验的source-bindings.json。PREP置于ASSETS下，避免题单/子池在grader的/assets、/results、/app三个允许挂载范围之外。模型授权等待期间可先不带--include-models准备数据/checker；完整三模型Initial未完成时仍禁止正式SFT。

MBPP+官方原生缓存中的NaN/Infinity是测试输入，不删除、不替换、不严格JSON重编码；缓存原样复制，项目题单采用带path/SHA/row_index的引用。server-bindings默认server_smoke_passed=false、BigCodeBench独立image为空；执行端必须完成镜像digest与真实smoke后补充真实回执，禁止手填passed绕过。

正式子池算法v4除长度外，还用三家实际tokenizer分别构建训练labels校验native EOS/掩码；无法对齐时显式排除并在本层补取，不到GPU训练时才发现不可训。旧v3 staging不可混用。新Initial回执带backend_kind，mock结果不能作为正式Initial门禁。


## 本次交付的HF认证（密钥单独交付）

Llama访问申请已获批；用户提供的token已通过官方认证及固定revision权重分片读取测试；真实值保存在本地Git忽略文件 `runs/hf-auth.env`，不随仓库推送，需单独交给执行端。以下仅为占位符，不能原样执行。仅在联网资产准备进程中加载，不传入grader容器，不打印环境变量或打开shell tracing。

```bash
export HF_TOKEN='<HF_ACCESS_TOKEN_PROVIDED_SEPARATELY>'
export HF_ENDPOINT=https://huggingface.co
```

在执行前文source-access/download命令前加载。Llama优先采用已验证的官方认证路线；镜像仅做过匿名对照，不保证更快。无需另行执行持久化login；下载完成后可执行 `unset HF_TOKEN`。离线GPU任务继续使用已验收的本地资产。


认证文件交付：将本地 `runs/hf-auth.env` 单独传至准备端的私有位置，例如 `$HOME/.config/self-curate/hf-auth.env`，运行下载前执行：

```bash
source "$HOME/.config/self-curate/hf-auth.env"
```

不要将认证文件加入Git、结果包或grader挂载。仓库中的占位符不是有效token。
