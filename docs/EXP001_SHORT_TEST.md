# 实验一短测：Coding SFT截断诊断

版本：2026-11-27，短测硬件：8×H20。用户本轮授权以本文件为准。交付目标是复现并分析SFT后严重截断，不是重新完成EXP001。请完整阅读后执行。

## 1. 硬边界与实验矩阵

- 不修改仓库src/、configs/或已有运行证据，不提交、推送、合并。允许在独立、忽略的runs/<UTC时间-短ID>/下写一次性诊断驱动、运行配置和日志；驱动只调用现有函数，不改训练mask、EOS或正式评分逻辑。
- 与其他实验的机器、运行目录、端口、结果和权重完全分离。所有下载、环境与本站验收由本运行地点完成，不能伪造其他运行的验收回执。
- 仅下载一个模型：Qwen/Qwen3.5-9B，revision c202236235762e1c871ad0ccb60c8ee5ba337b9a，关闭thinking。
- 仅TACO train和coding四个benchmark及相应checker。不下载4B、Llama、Numina、Tulu、math/IF题集、TACO test，不跑NICE、Full、Random10/20/30或实验二。
- Random5固定一档LR=5e-6（本交接选用较低一档作诊断，不依据benchmark挑选）；seed42，3epoch，全参数SFT。保留全部3个epochcheckpoint，最终epoch3预先指定为完整测评对象，不挑最好epoch。
- 主实验仅16组：Initial×2预算×4benchmark + Random5最终epoch3×2预算×4benchmark。epoch1/2仅保留用于小样本诊断，不额外安排完整benchmark；与EXP001逐epoch全测不同，此处是用户授权的独立诊断设计。
- 全程禁止删除checkpoint，包括零步保存副本、训练epoch、optimizer、scheduler和RNG。runtime.checkpoint_cleanup.enabled=false；save_total_limit=3，3epoch不产生额外checkpoint，不另存重复final权重。不得调用retire或启用定时清理。

| benchmark | original预算：最大新输出token | 原logical context | long32768预算 |
|---|---:|---:|---:|
| LiveCodeBench release_v6 | 2000 | 16384 | 32768 |
| HumanEval+ | 768 | 2048 | 32768 |
| MBPP+ | 768 | 2048 | 32768 |
| BigCodeBench instruct/full | 1280 | 12800 | 32768 |

“官方预算”在此指EXP001锁定官方runner默认口径，并非benchmark不可改变的硬规则。两档都独立生成、完整判分，不把original答案复制到long目录，不截取长答案冒充original。

## 2. 准备环境与只下载coding资产

优先复用仓库docker/Dockerfile的prepare、gpu、grader和Dockerfile.bigcodebench构建本站镜像；模型生成用GPU，生成代码只能进入无网络CPU判分沙箱，不能在宿主机执行。记录最终镜像digest、pip freeze/check、Torch/Transformers/Accelerate/vLLM/CUDA和内核版本。只构建必需环境，不跑全量环境验收矩阵中的math/IF。

在新runs目录复制sources.json为coding-sources.json，sources仅保留：

qwen9b、taco_train、livecodebench、humaneval_plus、mbpp_plus、bigcodebench、evalplus_grader、lcb_grader、bcb_grader。

保留每个条目完整revision/allow_patterns，不修改仓库源配置、不把main作为下载版本。taco_grader不属于本次必需资产（不做NICE）；如确有本地训练数据检查需要，记录额外下载理由。

可使用现有真实CLI（执行前--help确认）：

```bash
python -m self_curate.experiments.ordinary lock --registry RUN/coding-sources.json --output ASSETS/source-lock.json
python -m self_curate.experiments.ordinary download --lock ASSETS/source-lock.json --storage ASSETS --include-models
python -m self_curate.experiments.ordinary evalplus-cache --storage ASSETS --bindings ASSETS/source-bindings.json
python -m self_curate.experiments.ordinary benchmarks --lock ASSETS/source-lock.json --bindings ASSETS/source-bindings.json --output ASSETS/benchmarks
python -m self_curate.experiments.ordinary export --lock ASSETS/source-lock.json --bindings ASSETS/source-bindings.json --key taco_train --output ASSETS/raw/taco-train.jsonl
```

RUN/ASSETS为执行者填入的独立绝对路径，不要原样复制占位符。benchmarks等函数若当前版本假定全部12项，禁止补下载math/IF或改源码绕过：在runs驱动中按同一导出/适配函数仅构建四项，保留同等校验，记录入口限制。EvalPlus必须有完整增强测试缓存，不能用HF简化镜像替代。LCB使用release_v6六批累计题单。

prepare时使用真实固定模型tokenizer，完整输入8192，超长整条排除。从四项benchmark manifest枚举题单作为--blocked，不通配排除JSONL。冻结pool.jsonl/manifest/ID顺序/tokenizer/template hash。随机方案按workflow.plan相同规则：对pool原文件顺序的记录random.Random(42).shuffle，取floor(N*0.05)，冻结实际ID及内容hash，不按训练轮次重抽。若与原实验池hash不同，标记独立复现，不能称同批次重跑。

本站source-lock、bindings、asset seal均只绑定此coding子集。ServerBackend要求有效本站server_smoke_receipt；不可把passed手填true或复制A回执。必要时在runs实现coding专项实测预检并保存真实证据，不能修改核心验证器。预检验证本次训练、保存加载及四checker，不能把CPU检查冒充GPU通过。

## 3. 本次禁止使用的正式入口及推荐调用方式

不要执行ordinary plan/run来创建全EXP001矩阵，也不要运行nice_experiment。当前workflow.validate_config强制三领域、四Random比例及双LR；不能为通过它伪造job或修改正式plan/source hash。

请在runs建立一个可审阅的diagnostic_driver.py，调用现有底层模块：

- sources/workstation/benchmarks/preparation复用现有coding数据适配；
- ServerBackend.initial(runtime_cfg)取得基座；
- ServerBackend.evaluate(job,cfg,model,benchmark,cell_output,resume=...)完成生成和官方CPU沙箱判分；
- ServerBackend.train(random5_job,train_cfg,branch_output,resume=...)只执行一个训练分支，返回epoch_checkpoints；
- 也可直接用training.ordinary的--job入口经原生torchrun启动训练，但job身份、GPU校验、返回stage仍按既有契约，不能手写另一套loss。

驱动不使用Pipeline.retire，不创建label publication，不执行删除操作。始终try/finally backend.stop()退出所属服务；只停止自己run的进程，不杀未知GPU进程。

冻结四份evaluation case身份：initial/original、initial/long32768、random05-epoch03/original、random05-epoch03/long32768。每格独立输出目录，身份包括模型、题单、协议、tokenizer与代码hash，缓存只在完全相同格子内恢复。

基座两档各四项全部生成/判分校验完成后才训练Random5。训练后按epoch字段固定取epoch3，而非结果最高者，再跑两档全部四项。必须确认full_checkpoint=true、base_path指向该checkpoint且adapter=None，避免把全参checkpoint当LoRA或误测基座。

## 4. 训练和GPU配置

复制EXP001训练块到runs运行配置，设置epochs=3、learning_rate=5e-6、learning_rates=[5e-6]、seed42、nice.enabled=false、清理关闭，并采用下述H20资源配置。保留full、FP32参数/Adam、BF16前向、激活检查点、max_length8192、优化器和scheduler原实现。此次复现不修EOS、mask、warmup_ratio或模板，疑似问题先记录。

短测服务器为8×H20，不沿用H200 141GB假设。执行前用nvidia-smi记录每卡型号、memory.total/free、UUID、MIG状态及其他进程。H20存在不同显存规格，按实际最小可用容量验收；不能仅凭型号承诺无OOM。

| 阶段 | 本次H20保守起始配置 |
|---|---|
| 训练 | 独占8卡FSDP2，world_size=8，micro_batch_size=1，gradient_accumulation_steps=4，global_batch_size=32 |
| 训练精度/长度 | FP32 master/Adam，BF16前向，激活检查点开启，reshard_after_forward=true，max_length8192，不packing |
| 测评 | 训练进程完全退出后启动；8个TP1副本，每卡一份BF16模型 |
| 每副本生成并发 | H20 96GB：original起始32，long32768起始16；141GB：original起始48，long起始24。均须通过下述容量校验；不是固定降为1 |
| vLLM显存比例 | gpu_memory_utilization=0.90作为独占GPU预检起点，不能与其他GPU作业共卡 |
| Prefill | enable_chunked_prefill=true，max_num_batched_tokens=8192起步，验证锁定vLLM版本允许该组合 |
| 服务上下文 | 按下节最小足够C配置；65536只在容量和模型支持都通过时使用 |

训练spec必须使用全部8个授权UUID，环境WORLD_SIZE=8；服务器绑定、运行配置和job字段一致。相比原实验的4卡micro2，改为8卡micro1是显存适配，global32、累积4、数据及优化协议不变，但微批分组/数值不能声称逐位相同；报告中明确记录。训练和vLLM严格串行，不开双训练lane，也不同时加载HF诊断模型。只训一个分支。

预检必须实测完整训练步（含optimizer.step，Adam常在首步分配）、至少2个更新、8192长样本/尾批及原生保存恢复。以独立scratch分支从基座做容量探测；正式Random5仍从原始基座新建、reset seed42，不继承预检optimizer/权重。记录allocated/reserved/NVML峰值，建议至少留10%物理显存余量，并检查主机RAM/全权重聚合和保存空间。scratch也保留，不触发自动清理。

若8卡micro1仍OOM，停止并返回具体阶段（加载/forward/backward/optimizer/save）和峰值；不得暗改FP32状态、训练长度、LoRA、量化或样本。CPU offload/其他分片方案会改变后端路径，需先报告再授权。不得启动另一次完整训练来碰运气。

训练日志保留每次loss、实际LR、grad_norm、更新步、曝光及监督token、rank/session/RNG和保存事件，核查NaN/Inf及resume。检查label位置时仅观察，不改现有代码。

## 5. 32768输出与上下文（最容易执行错误的地方）

32768是max_tokens/max_new_tokens（新生成token数），不是输入+输出的总max_length。原服务max_model_len16384不够；不能把预算设32768却仍使用原上下文窗口。

先用固定tokenizer、相同non-thinking模板实测四benchmark最大prompt token P。long逻辑窗口C至少P+32768；H20上先按P+32768向上对齐到1024的最小C设置；若有充分KV余量也可固定65536，并核对锁定模型支持，不静默使用RoPE扩展或截断输入。共同服务窗口可统一65536以减少混杂；original仍保留表中的逻辑窗口、original最大输出，不能扩大original预算。

long配置同时修改evaluation.benchmark_budgets四项的max_output_tokens=32768和context_tokens=C，以及evaluation.max_model_len>=C；只改evaluation.max_tokens会被resolve_protocol覆盖，无效。原预算和长预算使用不同protocol hash。非coding预算不传入本驱动。

按实际显存适度降低并发，不采用生产并发1。96GB先试original32/long16，141GB先试original48/long24；单请求仅用于功能诊断。上述数字是容量候选而非保证，正式并发在启动前按以下实测规则冻结。

读取每副本启动日志的GPU KV cache token容量K，以及混合线性注意力额外state/cache限制。对每benchmark每档，令L=最大实际prompt token+对应输出上限，以floor(0.85*K/L)作KV侧保守并发上界，并与引擎报告的最大序列/state限制取小值。Qwen3.5混合结构不能只凭普通GQA公式估内存；K/L只是必要容量检查，不替代长decode及CUDA graph峰值验证。若版本不报告可用K或其含义不同，以对应版本引擎容量信息和小样本压力检查为准，不能填造K。

例：long时L约35000、希望并发16，则可用KV至少需要约16*35000/0.85=659000 token；日志若低于此值，先减到8/4，不等待正式任务OOM。容量有余量且压力检查稳定，96GB可试original48、long24；141GB可试original64、long32。若低于候选值，按16→8→4→2→1回退并记录原因；1只是容量不足的最后回退，不是默认。

initial与SFT同一预算必须使用一致的已验收并发；original与long可因长度不同使用不同并发，报告明确该资源差异，不将吞吐差异归因于模型。另以同一并发1做固定小样本配对对照，排除批处理数值变化造成诊断混杂。原预算与32768输出上限均不变。小样本容量预检须验证prompt+32768的完整可用KV空间及长decode稳定性；自然EOS提前结束的短回答不能证明32k输出容量。必要的强制长decode容量探测只能是单独标注的synthetic probe，其ignore_eos设置绝不进入主测评。

启动时检查vLLM报告的KV容量、最大序列长度和并发能力；若单请求仍不够，先退出所有相关进程，再在独立scratch尝试更小的足够C、关闭CUDA graph（enforce_eager）或调整gpu_memory_utilization，但只有实测内存充足才提高比例，禁止盲设0.95。除两档预先声明的并发差异外，正式两档和两模型采用冻结一致的引擎设置，并保留与原实验的差异。若TP1无法容纳所需32k输出，不能静默TP2：当前ServerBackend只支持TP1/4或8副本，需报告接口阻断并取得后续实施安排，不修改仓库或降低输出预算。

请求侧max_num_seqs_per_replica、semaphore与vLLM max_num_seqs必须同步为本档验收后的并发值，避免客户端超量在途。不能自动降32768、丢题、换模型或提前截断。请求timeout现有实现300秒，长输出可能超过：先测；若不足，可在runs驱动做透明客户端适配，复用相同messages与完整响应/usage/缓存语义，仅改变timeout，记录差异，不修改仓库。API拒绝上下文或超时记基础设施失败，不填0分。

两档均temperature0、top_p1、thinking=false；repetition/presence/frequency penalties、min_tokens、stop与EOS沿用实际默认并记录，不为长预算另加惩罚或停止符。长预算是诊断分支，不能并入EXP001正式主表。

## 6. 必采证据：定位截断原因

### A. 原始生成行为

全量预测留服务器；每题记录benchmark/task ID、模型/预算/协议hash、prompt/output token、finish_reason、stop_reason、请求耗时、提取后答案及失败类型。原客户端只保存message.content，特殊token可能被隐藏，不能从显示文本推断没有EOS。

按模型×预算×benchmark报告：pass@1、通过数/题数、length率、stop率、错误/超时数、平均/P50/P95输出长度、重复率、空答案和代码提取失败率。long/original题目一一配对，分开统计短错长对、短对长错、两者错；长输出不保证短输出为前缀，实际比对而非假定。

### B. 停止配置与保存加载

分别记录基座与三个epochcheckpoint：config顶层及text_config中的EOS/BOS/PAD、tokenizer特殊token到ID映射、generation_config完整小文件、chat模板hash、模型/权重分片hash、loader和实际vLLM命令、生效采样与停止集合、ignore_eos/min_tokens。注意Qwen多模态嵌套text_config，不能只看顶层。

不修改参数的条件下检查HF Trainer是否对tokenizer/model/generation config做过特殊token对齐并记录警告；区分保存时变化与服务加载时变化。不得硬编码网上的248044/248046，必须用锁定revision解码确认。

### C. 训练mask与目标

从实际Random5固定取8条训练样本：记录正文范围，序列尾30token的ID/文本/label，assistant结束符是否存在且label是否-100，PAD是否按位置屏蔽，shift后有效监督位置是否正确。核验输入模板和推理generation prompt前缀是否一致，关闭thinking时空think块如何处理。

现有实现只监督assistant payload，可能排除轮次结束符；这是待验证嫌疑，不是已确诊根因。本次不可修mask再训练，否则失去原实现复现对照。

### D. 保存而不训练的对照（小样本，无额外SFT）

将基座经当前相同loader加载、零optimizer step，使用同版本HF保存为独立zero-step目录并保存tokenizer/generation config，验证权重数值等价（允许格式/dtype差异单列）。在固定诊断题上走同一checkpoint评测入口，对比原路径。记录HF Trainer保存钩子与直接save_pretrained的覆盖差异，不能把零步save_pretrained说成完整FSDP2保存验收。该副本保留，不清理。

### E. HF与vLLM对照（小样本）

选TACO train中不进入Random5的固定8题作工程诊断，避免根据benchmark错题调参数。基座、zero-step、epoch1/2/3均在HF和vLLM上做短预算对照；异常样本再以32768运行。相同rendered prompt token、greedy、thinking及原始停止配置，HF用max_new_tokens，不用总max_length。

通过支持原始token输出的版本接口或独立离线vLLM诊断调用取得output token IDs；保存skip_special_tokens=false解码、末尾30token及首个实际结束token位置。不能重新tokenize API文本后称为原始输出ID。若需要新增诊断采集，脚本只放runs，不修改生产客户端；拿不到字段明确not_captured。

### F. 模型是否真的加载/训练正确

比对固定参数的小块统计、embedding/lm_head、权重绑定与vocab尺寸、dtype、分片索引，验证epoch1/2/3确有变化且非随机初始化；检查missing/unexpected keys。使用HF小样本teacher forcing比较训练前后参考答案NLL、答案末尾结束token的rank/logprob；此处只是诊断，不生成新checkpoint或优化器更新。

### G. 评分提取与模型能力分开

读取原始回答及实际传给checker的代码，记录两者hash及提取规则。当前grade.code可能选最后一个markdown代码块：若模型先给正确代码后继续续写，最后块可能不是答案。保持正式原提取逻辑，另做小样本只读对照以定位，不替换主分数、不按通过率挑解析器。

判分环境用已知正确/错误/超时控制验证四checker；资源失败、编译失败、测试失败、解析失败分别统计。正确参考解仅供checker隔离验证，不进入生成prompt或训练。

## 7. 原因判别表（允许多因素，不预设结论）

| 观察 | 支持的原因 | 下一证据 |
|---|---|---|
| 输出含真实结束token但未停 | 生效停止集合不匹配/ignore_eos/引擎路径 | 首次结束位置、实际停止ID、服务日志 |
| 基座原目录正常、零步保存路径异常 | 保存配置/特殊token对齐/加载目录差异 | 文件字段diff、权重等价及实际采样diff |
| 同checkpoint HF正常、vLLM异常 | 引擎、模板、精度/内核或服务配置 | 完全相同prompt tokens、小样本原生内核对照 |
| 两引擎均不输出结束符、正文正常后续写 | 结束监督缺失/终止概率退化 | labels及结束符logprob/rank |
| 两引擎从开头就乱码/重复 | 权重加载、训练数值、embedding或模板问题 | loss/grad、missing keys、参数差异 |
| long显著改善且输出自然停止 | 原预算不足/风格变长 | 解答完整性、长度、停止token |
| long仍大量length/重复 | 不是单纯预算偏短 | 重复片段、EOS概率、停止集合 |
| 正文可解题但checker失败 | 代码提取/格式/测试环境 | checker实际输入与控制样本 |
| 只批量或长上下文异常 | KV/并发/内核/请求超时 | 单题相同配置复现及基础设施状态 |

必要的纠正停止配置、关闭工具parser、改generation config、native/优化内核切换只能在附加小样本诊断分支做，先保存原样证据，不覆盖16组主结果、不重新训练、不升级依赖静默替换。若涉及修改训练mask或重训，先提交结论和方案给用户。

## 8. 恢复、保留和轻量返回

所有run/session采用UTC时间-短ID；恢复沿用原run、新session，逐题身份和checksum一致才复用；不同输出预算不得共享缓存。未知在途请求先对账，不把重新生成当零成本。checkpoint未经检查也不可删，磁盘紧张先报告，不擅自清理。

服务器保留完整权重、原始逐题输出/token、训练/服务/判分日志及GPU采样。返回包目标1MB以内，必要时说明略超原因，不把全量32768回答装回本地：

- DIAG_REPORT.md：结论、证据、已排除/未排除原因、是否需要重评或重训；
- scores.csv：16组，模型/预算/题量/通过数/分数/length率/token统计/成本；
- config_diff.json：基座、zero-step及epoch1/2/3小配置diff；
- sample_diagnostics.jsonl：固定少量题首尾各约1000字符、末尾token及终止证据；
- training_summary.csv：3epoch loss/LR/grad及曝光、时间；
- completion_status.json：16格状态、全部checkpoint路径/保留状态、失败及恢复；
- FILES_SHA256.json与原始证据索引。不含权重、optimizer、缓存、凭据或完整日志。

验收必须同时满足：仅coding下载；只训练Random5一次/单LR/3epoch；16格均完整且预算身份正确；所有checkpoint仍在；原配置生成证据与诊断分支分离；未修改src/config；没有误启动EXP001/NICE。

## 9. 执行前打印本次计划并自行核验

driver应先输出dry-run摘要：资产9项白名单、训练1分支、LR5e-6、seed42、3epoch、8GPU/micro1/accum4/global32、16组、long输出32768/上下文C、cleanup=false、NICE=false、输出目录和磁盘估算。任何意外出现math/IF/4B/Llama/多LR/更多训练分支即停止纠正。本站真实环境预检通过后执行，无需再问常规工程选择；遇到必须改源码、改研究协议或不支持32768时报告阻断，不偷换要求。

参考（帮助理解，不代替锁定版本源码）：
- https://docs.vllm.ai/en/stable/api/vllm/sampling_params/ （EOS、ignore_eos、stop_token_ids）
- https://huggingface.co/docs/transformers/main_classes/text_generation （max_new_tokens与max_length）
- https://github.com/huggingface/trl/issues/8564 （结束token配置缺失的同类症状；不能直接认定本项目同因）

本地文档作者仅检查了入口和参数约束，没有下载模型、启动GPU/Docker或验证本站环境。执行者需记录实际版本和所有接口适配差异。

H20参考：NVIDIA列出H20 96GB及部分141GB产品，实际显存以本站nvidia-smi为准：
https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html
https://docs.nvidia.com/ai-enterprise/release-7/latest/infra-software/vgpu/reference/hopper.html
本节参数是保守预检起点，不是未经实测的容量保证。


2026-11-27用户复核：训练global batch保持32（8×1×4），仅调整分片规模与micro；测评不默认并发1，改为按96GB/141GB候选并发及引擎实测KV/state容量适度调整。vLLM依据：https://docs.vllm.ai/en/v0.8.3/performance/optimization.html 。以实际锁定版本支持为准。
