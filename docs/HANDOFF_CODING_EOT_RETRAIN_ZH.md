# Coding Random5：assistant 结束符监督重训交接

版本：2026-11-30。执行地点：师兄 A 原 EXP001 工作站／服务器。此文件仅授权下述 Coding 重训，不恢复或扩展整轮 EXP001。旧运行及其配置、权重、日志、正式分数保持原样。

## 0. 给接手 Codex：新代码目录，复用上次 EXP001 的数据和环境

执行者可以将包含此次修复的代码放入全新目录。本次不是从零准备实验环境：**新建代码目录和输出目录，不代表重新下载模型、重新准备数据或重建 benchmark／环境。直接复用上次 EXP001 已验收的资产和运行环境。** 旧代码目录和实验结果保留原样。

| 对象 | 本次复用要求 |
|---|---|
| Python／训练和推理环境 | 复用上次 EXP001 的实际 Python/Conda 环境或 GPU 镜像、依赖版本、CUDA及优化内核；不自动新建环境、升级依赖或重建镜像 |
| Qwen3.5-9B | 使用原固定 revision 的完整基座快照和 tokenizer；不再下载，不用旧 SFT 权重代替基座 |
| Coding Random5 | 使用旧 plan 既有选择 JSONL及manifest；原ID、顺序、内容、seed42和SHA不变；不重新抽样、不重新导出TACO |
| Coding benchmark | 使用上次冻结的四项题单、manifest、协议、官方grader和完整EvalPlus缓存；不重新下载或更换题目 |
| 判分环境 | 复用原官方grader镜像digest，尤其BigCodeBench专用镜像；保持CPU沙箱隔离 |
| 新训练缓存 | 必须在本次新输出目录按新EOS监督身份生成；不能复用旧encoded.arrow或旧labels |
| 新训练和测评产物 | 写入本次新run，与旧结果隔离；保留所有checkpoint |

先从上次运行证据定位真实 OLD_PLAN、原server bindings、资产storage、基座路径、Python／镜像和原run_root。上一份诊断引用的旧实验根目录为：

```text
/cpfs01/data/shared/Group-m6/chenqiaosheng.cqs/nice-rsi/experiments/self-curate-exp001-20261122-035247-4340a62c63
```

该路径用于查找原回执；具体plan、bindings、模型和环境路径必须从现存文件核实，不猜测子路径。若资产已移动，先定位相同checksum的资产并记录路径映射；无法找到时报告缺失，不自动改用不同数据或环境。

新目录适配步骤：

1. 旧plan只读，不改写数据路径、plan_hash或source_code_hash。原选择文件继续按原绝对路径读取；共享资产在计算节点和容器内必须可达。
2. 在本次新运行区复制一份server bindings，保留原storage、models、benchmarks、镜像digest、asset seal与真实smoke证据；仅将 `project` 改为本次**新代码目录的绝对路径**，将 `run_root` 改为容纳本次新run的独立输出根目录。原bindings不修改，模型和数据仍指向旧共享资产，不复制大资产到新仓库。
3. 使用原环境的Python，从新代码目录启动，设置 `PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"`。先用同一Python打印 `sys.executable` 和 `self_curate.training.ordinary.__file__`，确认环境正确、代码来自新目录，避免旧editable安装或旧PYTHONPATH抢先导入。
4. 复用旧GPU镜像时，将新代码目录挂载为实际执行的 `/app`，使用 `/app/src`；grader通过新bindings.project挂载新代码，继续使用旧镜像和旧资产。核对实际源码hash，避免宿主机修复了、容器仍运行旧副本。
5. 校验既有asset seal及真实smoke证据，并完成下文新监督核验。路径适配不授权手填passed或放宽校验；如验证失败，报告具体阻断。

下文 `BINDINGS` 均指这份**适配本次新代码和输出路径的副本**；`OLD_PLAN` 仍指原计划；`NEW_RUN_ROOT` 位于新bindings.run_root内，与旧plan目录树不交叠。不要运行lock/download/export/benchmarks/prepare来重造已有资产，也不要执行整轮EXP001启动脚本。


## 1. 本次明确执行的矩阵

- 模型：复用原 EXP001 固定 revision 的 Qwen/Qwen3.5-9B，关闭 thinking，全参数 SFT（包括 embedding/lm_head），不用 LoRA。
- 数据：直接复用原计划中 Coding Random5 的 JSONL、原始顺序、ID、内容和 checksum。seed42；两档 LR 使用完全相同清单，不重新抽样，不重做数据准入，不重新下载。
- 两个独立分支：LR=5e-6、1e-5，各自从原始基座开始，各训练3 epoch。不能接续旧 SFT checkpoint，也不能从另一个 LR 的 checkpoint 开始。
- 每个 epoch 都测四个 Coding benchmark：LiveCodeBench release_v6、HumanEval+、MBPP+、BigCodeBench instruct/full。总计2个训练分支、6个保存节点、24组 benchmark 测评。所有节点都报告，不按分数挑最好节点。
- 不新增 Initial 全量测评，不运行 Math、IF、NICE、标签发布或其他 baseline。已有 Initial 仅在题单、模型及推理协议身份匹配时引用，否则注明不可直接比较，不擅自扩跑。
- 所有6个 checkpoint 保留，包括轮内恢复必需的 optimizer、scheduler、逐rank RNG；不调用 retire，不运行自动／定时清理，不生成重复 final 大权重副本。

## 2. 唯一预定训练干预

2026-11-30 诊断证明：实际训练序列已有 assistant `<|im_end|>`，但它的 label=-100。此次更改普通 SFT 的 labels：答案正文保持原监督，模板原有的 assistant EOS 也参与 loss。共享 M1 正文 mask 不改变。

`src/self_curate/training/ordinary.py::encode_example` 通过实际模板对齐后的字符／token offsets，定位最终 assistant 的原生 tokenizer.eos_token。只接受正文后一个原生 EOS 加可选空白的已识别结构；遇到未知格式直接拒绝，不猜测、不追加 token。padding仍按位置补-100。

本次固定 Qwen revision 中预期 `<|im_end|>`=248046；代码不硬编码该 ID，而是检查执行现场固定 tokenizer 的 eos_token/eos_token_id 和精确 offset。开跑前必须实际确认该映射。不能把 PAD `<|endoftext|>` 当作需要额外追加的回答结束符。user内容、user结束符、角色头和模板尾换行继续掩码。

新监督身份：`assistant-payload-and-template-eos-v2`。原生training-job/job.json写入此身份；encoded Arrow缓存路径绑定此身份、真实tokenizer/template、数据SHA、max_length。旧payload-only训练job无法按新身份恢复。必须使用新输出目录，绝不把新权重／labels写入原EXP001目录。

不要同时调整EOS停止设置、max_tokens、采样惩罚、训练样本、学习率以外参数或模板。此次直接按用户决定跑修正后的双LR三epoch；不额外重跑旧监督A组，历史旧节点只作为已存在的对照，结论中注明非同场A/B。

## 3. 复用的资产与启动前核验

复用原站点source lock、原始基座、固定Random5选择文件、四项冻结benchmark题单、完整EvalPlus增强测试缓存、官方grader镜像与server bindings。BigCodeBench必须沿用独立digest固定的镜像。不要下载Math/IF或重新制题单。

See section 0: use the NEW source directory via the copied bindings.project; preserve the old source directory. Verify actual training/grader source hashes and record environment/image versions.

原asset seal与smoke回执按真实校验器验证，不手填passed、不复制其他站点回执。新监督专项开跑检查必须读取真实tokenizer及原Random5至少8条样本，保存input_ids/labels尾部及如下断言结果：

1. 与旧正文掩码编码相比input_ids逐项相同，完整输入仍≤8192；禁止静默截断。
2. 每条样本只新增assistant原生EOS监督；EOS确实单token且ID=现场tokenizer.eos_token_id。
3. user/system/角色头不进入loss，PAD位置为-100；shift后最后一个回答位置预测EOS。
4. 核对新Arrow实际labels与重编码一致，不能只打印函数结果却训练旧缓存。
5. 未通过时停止并报告，不改变规则、换样本或启动长训练。

原始池清单上的supervised_tokens是旧payload统计，仅作历史元数据；本轮真实训练／成本使用新编码重新统计（每条有效单轮样本额外一个监督token）。不要把旧统计误当新实际监督总量。

## 4. GPU、训练和推理配置

师兄 A 原8×H200（141GB/卡）站点：两路各4卡，不混用师兄另一站点H20短测配置。

- 每路训练：world4 × micro2 × accumulation4 = global32。全参FP32 master/Adam、BF16 forward、激活检查点、原FSDP2和优化内核。max_length8192，warmup_ratio0.03、weight_decay0、cosine及其余参数均继承旧冻结配置。
- 每路最多4个TP1生成副本，复用本路4卡；该路训练与生成不重叠。另一LR路可同时训练／生成。并发沿用原本已验收配置，若OOM记录基础设施失败，不静默改预算／batch。
- 原逐benchmark预算不改：LCB2000、HumanEval+768、MBPP+768、BigCodeBench1280（应以旧冻结evaluation协议的实际值逐项核对）。不新增32768组。temperature0、top_p1、thinking=false。
- CPU判分最多两路，每路原8CPU/48GB；四项完整官方判分，不能用语法检查替代。
- 每路训练保存3个epoch节点，然后逐节点测评；这与原训练后逐节点测评顺序一致。所有6个节点留服务器。
- 开始前检查已有任务占卡，禁止重叠占用，不能杀未知进程。记录实际NVML采样与成本，不凭卡数宣称利用率。

## 5. 专用入口：不要执行 ordinary run

仓库新增 `scripts/diagnostics/coding_eot_retrain.py`，复用ServerBackend训练、保存与官方测评。它只读取旧计划选定的Coding Random5，不调用整轮workflow/Pipeline，不包含清理路径。所有输出必须位于原bindings.run_root挂载下的全新独立目录，且与旧plan所在目录树无交叠。

在项目根目录设置PYTHONPATH=src。以下为Linux服务器示例，OLD_PLAN、BINDINGS、NEW_RUN_ROOT及GPU UUID由师兄填入已有真实路径／空闲设备，不要原样使用占位值：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# OLD_PLAN: original plan.json; BINDINGS: execution-local copy from section 0 (new project/run_root).
# NEW_RUN_ROOT=bindings.run_root下新建的YYYYMMDD-HHMMSS-短ID目录
# GPU0..GPU7=8张经核验空闲且有授权的卡的完整GPU-UUID
python scripts/diagnostics/coding_eot_retrain.py \
  --plan "$OLD_PLAN" --bindings "$BINDINGS" \
  --output "$NEW_RUN_ROOT/lr5e-6" --lr 5e-6 \
  --gpu-uuids "$GPU0" "$GPU1" "$GPU2" "$GPU3" \
  --port-base 8200 --prepare-only
python scripts/diagnostics/coding_eot_retrain.py \
  --plan "$OLD_PLAN" --bindings "$BINDINGS" \
  --output "$NEW_RUN_ROOT/lr1e-5" --lr 1e-5 \
  --gpu-uuids "$GPU4" "$GPU5" "$GPU6" "$GPU7" \
  --port-base 8300 --prepare-only
```

prepare-only不初始化ServerBackend、不加载模型、不使用GPU；检查旧plan/选择文件/题单hash，生成独立request.json。检查两份request及真实tokenizer专项核验后，在两个独立终端运行各自相同命令，**去掉--prepare-only，加入--resume**。两组GPU和端口必须无交集且空闲。保留终端日志；原生训练每次启动已有session与逐rank日志。

这里--resume表示沿用刚冻结的新request；尚未有native job时从原始基座全新训练。有本轮native job后按匹配checkpoint恢复，不能恢复旧EXP001训练。若训练在首个原生checkpoint之前失败而无可恢复节点，应保留失败目录并报告，再使用新run目录重启该分支，不伪称精确恢复。

该入口校验旧plan本身hash但不要求旧source_code_hash等于新源码：本次正是有意修复监督；新源码／driver／bindings／配置身份另存request，恢复时必须完全相同。它不接受synthetic计划，也不能把历史plan改成approved。

恢复同一分支使用完全相同参数加--resume；已核验评测通过结果回执复用，不能把旧模型、另一epoch、另一LR结果放入新目录冒充。变更任何冻结身份需要新输出目录。失败保留全部checkpoint与日志。

## 6. 必须返回什么

先给简短进度；最终返回紧凑报告，目标约1MB，完整预测、逐题token、权重、optimizer、大日志留服务器。不打包checkpoint，不回传整套缓存。

- 一个2LR×3epoch×4benchmark表：通过数/总数、pass@1、length/stop数与比例、错误/超时、平均/P50/P95输出长度、重复及提取失败统计。基础设施失败不填真实0分。
- 每个节点的模型身份、父基座身份、训练更新步／输入与监督token／曝光、时间、GPU采样和成本回执路径及hash。无价格不编货币成本。
- 新监督真实训练缓存至少8条尾部token/label核验表；新job与cache identity；两LR确实从同一原始基座开始的证据。
- 复用此前诊断固定的两道HumanEval+题，按原诊断方法对6节点收集输出头尾、原始末尾token、im_end/endoftext计数、finish_reason/stop_reason与重复指标；这些是补充诊断，不当作独立能力验证、不据此选checkpoint或改训练。历史输出无原始token时明确缺失，不能用重编码冒充。
- 逐节点记录实际resolved EOS/stop/ignore_eos、模板／prompt hash；确认停止恢复不是因为同时换了推理配置。保留HF／vLLM加载警告。
- 保留6节点的路径与checksum，声明未retire；报告文件清单和SHA256。

判断关注：是否恢复生成原生im_end、length率与重复是否下降，以及答案是否完整、四项真实分数是否恢复。若仍异常，保留证据继续诊断，不自行加入重复惩罚／新停止字符串或扩跑全矩阵。

## 7. 本地与服务器验收边界

本地已做synthetic fast-tokenizer形状的真实renderer→encode_example、因果CE梯度、掩码／拒绝路径、旧job恢复拒绝、双LR专用入口准备契约检查。没有下载／加载真实Qwen权重或tokenizer，没有GPU训练、vLLM或容器验收；上述真实检查由执行站点完成。此次不提交、推送或合并Git。
