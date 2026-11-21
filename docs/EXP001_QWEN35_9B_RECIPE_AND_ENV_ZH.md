# EXP001 与 NICE：全参数训练配置及环境

2026-11-21更新。本文件及 configs/ordinary/exp001.json、exp001_nice.json 覆盖此前LoRA和统一3epoch配方，仅作用于实验一及其NICE对照，不自动改未来实验。运行地点独立准备并验收；本地只做CPU测试。

## 训练配方

| 参数 | EXP001 | NICE高／低分子集 |
|---|---|---|
| 模型 | 固定revision Qwen3.5-9B，thinking关闭 | 同左，每个分支从原始基座开始 |
| 更新范围 | 全参数SFT，不使用PEFT/LoRA adapter；包含embedding和lm_head，文本任务无视觉输入 | 同左 |
| 学习率 | **5e-6、1e-5**，独立训练 | 同两档 |
| epoch | Full=1；Random5%=3；Random10/20/30%=2 | 1 |
| 卡组 | 两路各4张H200，FSDP2 FULL_SHARD，reshard_after_forward=true | 同左 |
| 每卡micro／累积／global | 2／4／32 | 1／2／8 |
| 精度／激活 | FP32 master／Adam状态，BF16 forward、FSDP activation checkpoint | 同左 |
| 优化器 | AdamW fused，β=.9/.999，ε=1e-8，weight_decay=0，clip=1 | 同左 |
| 学习率调度 | cosine，warmup为该分支总步数3% | 同左 |
| 长度 | 完整输入8192，整条超长排除、不截断，不监督题面／模板／padding | 同左 |
| 保存／测评 | 每epoch保存并测对应领域benchmark；最后epoch为主报告 | 42/84/125更新步保存，均测20题诊断及4个代码benchmark |

学习率现为**5e-6、1e-5**。上轮1e-6是保守经验位，不是目标模型的实测最优值。本轮扩展原始来源后，以5e-6作为较保守配方，1e-5作为更强更新对照。两档沿用到NICE子集SFT，warmup独立LR仍5e-6。详见[学习率证据与调度说明](EXP001_LR_AND_SCHEDULING_ZH.md)，其中区分base／post-trained、全参／LoRA、损失归一化和数据规模，不能把参数量相近当成可直接照抄。

各领域的随机样本嵌套，seed42，两个LR共用成员与顺序；各方法、各LR从同一基座独立开始。由于epoch不同，这是固定数据比例与各自训练配方的比较，**不是等token／等计算量对比**。表格必须同时提供实际曝光和token。

训练构建入口为training/ordinary_model.py；ordinary.py与nice_worker.py均调用它，未调用旧LoRA兼容模块。

## 调度与权重清理

按领域、学习率成组：**Random10 → Random20 → Random30 → Random5 → Full**。每个分支训练完所有epoch，逐节点生成并判分，全部结果与成本校验成功后，先停止该路vLLM，再删除本分支checkpoint目录。之后才进入同组下一方法。两个训练组分配给互不重叠的4GPU lane，允许一组训练时另一组推理。

4个单卡vLLM副本／路，TP1，每副本并发64、显存比例.90、物理context16384、chunked prefill。全参模型每换checkpoint重新加载完整权重，**不走LoRA热切接口**。各benchmark输出与有效上下文继续用benchmark_budgets，不改官方checker。CPU判分最多2路，每路8CPU/48GB；为了限制权重峰值，同分支判分结束后才释放权重并进入下个分支。不能同时保证无限跨分支流水和最低磁盘占用。

保存训练中的optimizer/scheduler/4rank RNG，支持真实native恢复；不再额外保存重复的final权重副本。失败、漏测或结果checksum不一致时不清理。清理前写checkpoint-retirement.json授权与全文件checksum；保存checkpoint-receipts中的训练成本、trainer_state、模型配置。清理中断可以续做，完成后再次resume验证结果与清理凭据，不重训已完成分支。原始模型资产永不清理；已删除权重无法再用于新测评，需要明确新建run重训。

9B推理BF16副本约18GB十进制；本次全参训练保存FP32 master，单节点权重约36GB，另有约72GB FP32 Adam状态和RNG，不能按18GB估完整checkpoint。单分支最多保留3个完整节点、两路并行，另有一个NICE warmup参考；先按至少约1.2TB checkpoint暂存空间（含余量）规划并在服务器用真实文件实测，原始资产另算。训练、全状态CPU聚合和2个48GB判分容器也需要足够主机RAM，不只看GPU显存。两路4卡full-length反向／保存／恢复必须实测通过；不得宣称CPU测试已证明容量。

## 规模与结果

常规33分支（3免训＋30次SFT）、60个epoch节点、252组benchmark。NICE另4次子集SFT、12个节点、48组benchmark＋12组原题诊断，合计300组benchmark＋12组诊断；另有独立warmup训练，不能漏算它的成本。

结果在 results/<UTC时间-ID>/；summary.csv、scores_wide.csv、training_costs.csv、REPORT.md保留，NICE子目录独立汇总。权重清理不删除逐题生成、判分、时间／token／曝光记录、源码／数据／模型身份。累计成本不要跨checkpoint重复相加。warmup成本在nice/warmup/reference.json与training日志／training-cost中，不能算作零成本筛选。

## 5. 模型、数据与 benchmark 来源

以下固定revision均通过公开HF元数据查询核对；这只验证来源存在，不代表权重/测试资源已经在本地下载。Llama需要访问授权。规模是原始来源口径，最终准入池/测试题单另记manifest。

| key | 官方/HF链接 | 固定revision | split/config |
|---|---|---|---|
| qwen9b | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |   |
| qwen4b | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |   |
| llama8b | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | `0e9e39f249a16976918f6564b8830bc894c89659` |   |
| taco_train | [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) | `d593ed0a2becbbc952230bb89be09189bf1056dc` | train default |
| numina | [project-numina/NuminaMath-1.5](https://huggingface.co/datasets/project-numina/NuminaMath-1.5) | `1b05109f9e5c1ad06c0663519502416c30b300f8` | train default |
| personas_if | [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | `fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e` | train default |
| livecodebench | [livecodebench/code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | test release_v6 |
| humaneval_plus | [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus) | `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | test  |
| mbpp_plus | [evalplus/mbppplus](https://huggingface.co/datasets/evalplus/mbppplus) | `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | test  |
| bigcodebench | [bigcode/bigcodebench](https://huggingface.co/datasets/bigcode/bigcodebench) | `b74c0d0bf70d2c0bc459be537895cca163007f1a` | v0.1.4  |
| math500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | test  |
| aime25 | [math-ai/aime25](https://huggingface.co/datasets/math-ai/aime25) | `563bb8404243c5f09de6ec262f2db674fe5bce9b` | test  |
| aime26 | [math-ai/aime26](https://huggingface.co/datasets/math-ai/aime26) | `79037aebdb6580008fb960d17cb21fd3099083e3` | test  |
| olympiad | [Hothan/OlympiadBench](https://huggingface.co/datasets/Hothan/OlympiadBench) | `91184b52131e7fc9455fef848035173aea8cc01a` | train OE_TO_maths_en_COMP |
| gsm_plus | [qintongli/GSM-Plus](https://huggingface.co/datasets/qintongli/GSM-Plus) | `3b708db57b96a16e8e3368ed2956990c0809440e` |   |
| ifeval | [google/IFEval](https://huggingface.co/datasets/google/IFEval) | `966cd89545d6b6acfd7638bc708b98261ca58e84` | train  |
| ifbench | [allenai/IFBench_test](https://huggingface.co/datasets/allenai/IFBench_test) | `ed7c12452594b7028b15807b86d3938150b663ae` | train  |
| multi_if | [facebook/Multi-IF](https://huggingface.co/datasets/facebook/Multi-IF) | `0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa` |   |
| evalplus_grader | [evalplus_grader](https://github.com/evalplus/evalplus.git) | `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e` |   |
| lcb_grader | [lcb_grader](https://github.com/LiveCodeBench/LiveCodeBench.git) | `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` |   |
| bcb_grader | [bcb_grader](https://github.com/bigcode-project/bigcodebench.git) | `09dd993f46c3fbf3a799465bb96d524edcb0b199` |   |
| taco_grader | [taco_grader](https://github.com/FlagOpen/TACO.git) | `245eba3beb2d23a07082307de303de2589e4321a` |   |
| ifeval_grader | [ifeval_grader](https://github.com/google-research/google-research.git) | `c878a53ec1764bcb91a6178dc5c315202a3b5fa2` |   |
| ifbench_grader | [ifbench_grader](https://github.com/allenai/IFBench.git) | `488918665d53f867fa908a293769ec6e71e74aec` |   |
| multi_if_grader | [multi_if_grader](https://github.com/facebookresearch/Multi-IF.git) | `1cdb53ed18499ad729e0766e5d3099dd5344406f` |   |
| olympiad_grader | [olympiad_grader](https://github.com/OpenBMB/OlympiadBench.git) | `ba5b26a7e2849940b598a9159c1190daa2b9175f` |   |
| taco_test | [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) | `d593ed0a2becbbc952230bb89be09189bf1056dc` | test default |

数据：TACO train25,443题（test1,000仅保留测试来源，不作开发集）；NuminaMath1.5原896,215题，**先按source、再按source内problem_type同比例抽50,000原题**，seed42、最大余数补齐精确总额，之后准入，因此合格池可能少于50k；Tulu IF原29,980条。证明题可SFT，不能进入自动判分开发题。三域末尾完成原生标签映射、长度标签与分布、每技能50题的未来开发集；EXP001 Full可能见过这些题，因此不能当EXP001独立验证，后续从基础模型重启并隔离。

12个benchmark：LCB release_v6、HumanEval+、MBPP+、BCB instruct/full；MATH500、AIME25/26、Olympiad英文纯文本开放数学、GSM-Plus；IFEval、IFBench、Multi-IF英文三轮。EvalPlus完整增强测试不能只用HF镜像顶替。LCB/EvalPlus/BCB/TACO生成代码只在无网络受限CPU容器执行，LCB官方多进程8路；IF官方规则判分，Multi-IF只报英文三轮对应口径。MathVerify用于MATH/AIME/GSM答案等价是项目协议；Olympiad采用其单独依赖的官方checker。

## 6. 软件与镜像

工作站联网完成模型、数据、源码checker、增强测试、NLTK等资源下载和镜像构建，再seal文件checksum并导出docker save/load给离线集群。GPU镜像和CPU通用判分、BCB专用判分分开；不在集群pip install或下载。当前base image已锁linux/amd64 digest；最终项目镜像须在工作站构建后再记录自己的digest，不能把base digest冒充项目镜像digest。

| 镜像用途 | 已锁定的base image |
|---|---|
| gpu | `vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484` |
| prepare_grader | `python@sha256:05a994d2344eb364cc186910f4fc8786a38215f39f00d0acc25bff33a08f4177` |
| bigcodebench | `bigcodebench/bigcodebench-evaluate@sha256:1327bddf60be9bc241648c59e6060cac4ca50248a0588ab735cd0200b17cc8c2` |

对应标签为vllm/vllm-openai:v0.34.0、python:3.12-slim、bigcodebench/bigcodebench-evaluate的本次解析版本；Dockerfile实际用摘要，不再追随latest。来源检查记录在configs/ordinary/environment-lock.json。

GPU项目显式版本：Transformers5.22.0、Accelerate1.16.0、PEFT0.22.0、datasets5.2.0、PyArrow26.0.1、smolagents1.26.0、OpenAI SDK3.57.0、flash-linear-attention0.6.0、causal-conv1d1.7.0；vLLM0.34.0来自固定base。Torch/CUDA/NCCL/Triton由该base提供，不自行另装一个Torch破坏vLLM配套。jsonschema/nvidia-ml-py/PyYAML仍有允许范围，最终pip freeze和pip check作为环境锁证据，不声称当前所有传递依赖已静态完全锁死。

官方入口：[vLLM镜像](https://hub.docker.com/r/vllm/vllm-openai)、[BCB镜像](https://hub.docker.com/r/bigcodebench/bigcodebench-evaluate)、[Transformers](https://huggingface.co/docs/transformers)、[Accelerate FSDP](https://huggingface.co/docs/accelerate/usage_guides/fsdp)、[PEFT](https://huggingface.co/docs/peft)、[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)。这些Python包的选定版本已查公开发布元数据；**没有在CPU本机真实构建CUDA镜像**，版本存在不保证组合兼容。


## 发布与验收边界

GSM-Plus正式分母10552，记录ID绑定revision、行序及完整记录；相同题面仍共用question_hash用于隔离。Multi-IF固定英文完整三轮896条，排除13条两轮会话，另存原记录和原因；英文原分母909与实际测评分母896同时报告。修改后重新生成来源锁、benchmark manifest与实验计划，不改旧快照。

本地已经执行CPU mock与数值／边界回归；没有运行目标权重、GPU、Docker。固定两份全量测试源本轮下载失败，完整分母需工作站通过来源锁重新导出核验。服务器还需填写UUID、挂载、最终镜像digest，实测FSDP2全参恢复、warmup named Adam状态、vLLM完整权重加载及所有官方判分。NICE rollout已确认每题20次，共400次；真实服务器验收门继续保留。


当前补充：所有已保存epoch均进入分数／成本表，不能只报告is_primary节点；Initial在任何正式SFT前，在12个对应benchmark各测一次；全部通过才训练，coding NICE最后。学习率已更新5e-6/1e-5，NICE已确认20rollouts/题（400总数）；调度保留逐分支完成即清理，详见[证据与效率说明](EXP001_LR_AND_SCHEDULING_ZH.md)。


2026-11-22最终流程：Initial使用全8卡复用base服务、12个benchmark全部完成后才启动正式SFT；普通训练／测评结束后才跑coding NICE，最后自动导出标签。每个attempt有时间-ID日志、NVML采样、墙钟记录；训练和生成用GPU，官方沙箱／规则判分用CPU。标签输出见HANDOFF_EXP001_ZH.md，所有epoch照常报告。
