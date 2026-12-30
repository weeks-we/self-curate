# DS 任务：正式 epoch 对齐、Qwen Coding 消融、UDS10% 与动态价值验证

日期：2026-12-30。按本任务书直接实现、检查和做本地 CPU 验收；不做 Git 操作，不运行真实 GPU、付费 API、容器或大权重下载。旧证据/运行/包保留，不热覆盖实验室正在运行的 LoRA。

先读 AGENTS.md、blueprint、decisions、progress、p0/p1接口，及最近三轮 EXP002 handoff/报告。以下用户已确认的研究决定取代旧的“Math曝光差异/消融范围/动态设计待定”说明；无须再重复询问这几项。站点资产与真实运行仍需验收。

## 1. 已确认的权威配置

机器意图：configs/ordinary/exp002_user_decisions_20261230_v2.json。它记录设计，不是已执行回执。

- 三模型和三领域完整框架不变，LR5e-6、global32、full-SFT、其余沿各模型EXP001有效配方。
- 正式框架和消融按各领域数据配置训练：Coding/IF每个当轮选中批次1 epoch，Math每个当轮选中批次2 epochs。不要继承实验室LoRA smoke的差异。
- 框架三轮总唯一选择预算仍是合法池10%，按已有三轮配额分配；不是每轮10%，不重复曝光同一个选中ID来凑总配额。Math总累计训练曝光为2K，Coding/IF为K；优化器/学习率调度仍按原外层轮次定义，分段训练与静态baseline不宣称完全等价。
- 消融固定Qwen3-4B + 新OpenCodeInstruct Coding，v0/v1/v3_no_trace/v3四组、相同总配额、LR和epoch。v3是完整对照，与全框架Qwen/Coding任务身份完全一致时复用同一结果，不重复训练。不要扩大为全部三模型三领域消融。

主会话已经新增（旧配置未覆盖）：
- configs/ordinary/exp002_ablation_qwen3_4b_coding_20261230_v2.json。
- configs/ordinary/exp002_framework_three_models_20261230_v2.json。
- exp002_formal._framework_epochs() 新增 opt-in framework_epoch_policy=dataset_epochs，ablation job训练epoch接此函数；旧配置继续legacy_per_round。preview新增epochs_per_round_by_dataset，旧标量只是fallback。

请逐项核验并补齐所有实际消费者：formal plan、独立完整框架入口、ablation builder、bundle、BackendTrainer、H200调度、design lock与summary。不能只改preview却让Math bundle仍训1epoch；不能让新的policy被旧scalar覆盖。补版本/错误值校验；新实验按新配置，旧LoRA状态/bundle含义不变。刷新本轮设计锁，删除已解决的pending项，保留真正未验收的站点状态。

## 2. UDS：可以控制比例，明确实现数量控制

当前源码 UDSSelector.k_base 控制每个candidate microbatch选多少；trainer/formal使用candidate_batch与selected_per_microbatch。它能控制在线选择率，不能再笼统说“UDS不能设置选多少”。

本次目标为10%在线选择率，可从candidate group10、selected1实现；不要把目前模板2选2误称10%。保持UDS随当前模型在线更新和原utility/diversity/queue语义，不先固定一个离线子集再跑第二次SFT。

请实现并冻结：
- N为同一合法候选TRAIN池，K=floor(N×0.10)。每个候选epoch/完整pass目标选中K个样本曝光；Coding/IF一个pass，Math两个pass，因此Math目标累计2K训练曝光。
- 候选分片每pass无重复、无遗漏，实际选中ID与token成本分别记账；Math第二pass可选不同ID，唯一ID union可能超过K，必须照实报告，不能声称与静态K子集相同。
- 明确每rank candidate group、k、accum与effective update batch32，候选batch不等于训练batch。所有rank预算同步，尾组/尾更新/样本数不整除/断点恢复不产生超预算或DDP死锁；正常尾更新与其他方法一致，不能为保持固定32补入额外研究样本。
- 10%比例与全局K需可配置；优先全局已选样本计数，不能只配置response token统计却没有停止门禁。0或非法比例拒绝；不要静默退回100%。
- 长序列/vocab使10条logits超显存时，可在同一逻辑候选组内分块forward并收集必要score/projected representation，但必须验证选择与队列更新等价。不能通过缩成2选1改变选择率或多次小组选择来冒充同一组10选1。
- 输出candidate_rows、selected_exposures、unique_selected_ids、每epoch/rank计数、response tokens、额外前向/GPU成本、边界误差和实际停止原因。
- 把显式预算控制相对上游UDS的工程适配写清楚，不冒称完全未改动原算法。给出选中预算与已确认epoch的协议解释，不默默改研究配方。

CPU验收必须覆盖N不整除10/DP world/global32、Math两pass、最后rank预算不同、队列和预算恢复、新OS进程重启、完成态零新增与篡改拒绝。对照当前真实消费者而非只验证一个比例函数。

## 3. 动态数据价值：用户已选定8分支配对设计

### 3.1 模型、checkpoint和候选池

Qwen3-4B + Coding。使用同一正式完整框架运行第二轮与第三轮结束的实际M2、M3；冻结ModelRef、weights/adapter（正式full-SFT应无LoRA）、训练/曝光与轮次回执、tokenizer/template/监督mask。不是从两个不同训练run按名称拼M2/M3，也不根据最终test分数选checkpoint。

保留两父checkpoint，在一般checkpoint清理/retirement之前登记动态实验依赖。若两轮实际接受的ModelRef相同，标记设计退化并阻断动态结论，不能伪造模型变化；拒绝模型/接受模型身份明确。

共同候选池只取TRAIN，排除dev/final-test及问题家族污染。主方案使用未被两父模型的本实验训练历史消费过的公共候选池，避免D_down只是第三轮直接训练过的数据；无法验证完整预训练见过与否不作声明。记录原池→各阶段排除→最终N与K，5%以该冻结公共候选池为分母，不先从旧10%训练子集再抽5%。如果真实历史无法判定，缺口显式记录，不擅自放宽或编造曝光。

### 3.2 信号和四组选择

对同一批完整样本，分别在M2/M3上计算最终监督assistant答案的token-mean NLL，使用完全相同tokenizer/template/mask/精度/归一化、eval模式。δ=NLL_M3−NLL_M2，不能混用整段context损失或把缺失分数填0。完整样本超长时显式排除，不能截断后比较不同答案。固定共同可评分池后重新确定N/K。

每组K=floor(0.05N)，同一组ID/顺序供两个父模型完全复用：

| 组 | 程序确定的选择 | 含义（假设，非结论） |
|---|---|---|
| D_down | 负δ中最小的K，ID打破平局 | NLL明显下降、可能已逐渐掌握 |
| D_up | 正δ中最大的K，ID打破平局 | NLL明显上升、可能相对遗忘/适配下降 |
| D_stable | 排除上下组后绝对δ最小的K | 变化小的稳定对照 |
| D_random | 相同池seed42均匀随机K | 随机对照 |

上下/稳定三组互斥；随机组独立取样，允许与前三组重叠，输出完整交集/Jaccard/重复计数，不能悄悄从删去前三组的残池抽样改变随机对照分布。上/下方向不足K或“stable”实际变化很大时明确报告，不能掺入符号相反样本或静默减小组规模。报告δ范围/分位数、近零噪声与并列处理，不把浮点噪声称为明显升降；如需显著阈值，事先固定且不能用最终benchmark调阈值。

记录每组长度、监督token、技能、来源、NLL_M2/NLL_M3/δ分布；NLL变化可能混杂难度或长度，不能仅从分组直接得出价值结论。主分析固定样本数相同但token预算未必相同，训练tokens/GPU成本必须报告。可预留匹配长度/技能敏感性分析接口，本轮不自动扩大分支或增加付费计算。

### 3.3 训练与评测

4组×2父模型=8个独立训练分支。每组不是两份不同选集；两个起点使用同一manifest和顺序。每个分支从指定M2或M3重新加载，fresh optimizer/scheduler、LR5e-6、1epoch、global32及其余Coding正式配方一致；不从上一组训练结果接着训，不向原框架晋升这些分支，不改写M2/M3。

先复用两父模型同协议评测；缺少时按本实验协议单独补基线评测。完成固定选择和训练之后再跑正式Coding benchmarks。重点输出：
- 各父模型原分数、各组训练后分数。
- Δscore(parent,group)=score(parent+group)−score(parent)。
- 同组跨阶段差异Δscore(M3,group)−Δscore(M2,group)，以及相对random的增益差。
- benchmark逐项与明确等权Coding平均、tokens/曝光/成本/失败；没有多seed不能虚构置信区间。

最终benchmark不能参与选组、阈值、checkpoint挑选、early stopping。δ是选择信号，训练后收益才是价值验证证据；允许NLL_up或NLL_down组不符合直觉，不强行改组使结果漂亮。

实现单独版本的plan/select/train/evaluate/summary与H200 DAG适配，8个分支可在父资产就绪后独立并行；父模型只读共享，服务别名、output与checkpoint不串用。支持中断恢复、已完成结果复用、信号模型/数据错配/manifest顺序篡改拒绝。静态选择与单分支SFT复用现有基础设施，避免另造一套训练器。

## 4. 实验一NICE返回包只读核对及师兄查询

已核查 D:\Downloads\experiment-data-model-extension-runtime5-handoff random full exp ：
- metrics.csv/results.csv各435行，method只有initial/random10/random20/random30/full；NICE为0行。
- training-costs.csv85行，85份branches/*/complete.json仅ordinary方法，NICE为0。
- frozen-plan-summary原计划102分支也是上述ordinary训练方法；NICE/warmup命名文件未找到。
- summary.complete=true仅说明此包声明的ordinary范围完成，不能证明NICE已完成或从未运行。路径中的nice-rsi不能当NICE方法证据。

实验一历史另有独立NICE配置/任务设计（如exp001_qwen3_4b_nice相关配置），不要以当前包缺失直接启动重跑。给师兄服务器Codex准备只读inventory/export命令与handoff，检索独立NICE plan/state、warmup/scoring Adam、rollouts/reward、候选梯度/投影、high/low selection、训练与benchmark回执、cost、保留/清理记录；不靠文件名猜执行状态。

必须区分：①只编排未执行；②warmup/打分完成；③subset训练完成但评测缺失；④评测完整；⑤结果已交付但在别包；⑥资产已清理但证据仍在。只导出轻量索引/manifest/results/cost/SHA和站点绝对路径，不要求回传模型或全量梯度。

实验一NICE候选3000、高低各1000之类的历史对比不是本次大池10%NICE baseline；任务域/目标模型/池/Adam/投影/损失身份相同才可复用。身份不兼容仍可引用研究结果，但不能冒充已完成EXP002方法。不要改写历史实验一配置或回执。

## 5. 交付与验收

新产物放runs/exp002-protocol-update30/；保留旧快照/证据，当前LoRA不热更新。实现影响正式配置后重新freeze design lock、requirements、调度计划和manifest，不继续拿97/119文件旧清单当当前快照。

至少CPU验证：
- 新正式Coding/IF1、Math2穿过plan→bundle→training spec；旧LoRA epoch不变。
- 消融恰为Qwen/Coding四组，全框架恰为三模型三领域9组；Qwen/Coding v3身份一致时不重复启动。
- UDS数量预算/epoch/DDP尾部/队列与checkpoint恢复，选择率不回退到100%。
- 动态δ符号/相同mask/K/互斥/随机重叠/并列/缺分与不足K/相同父模型拒绝、8分支父身份/独立optimizer/manifest不变、测试隔离、恢复零重复工作。
- 信号选取和训练消费者组合路径，用明确synthetic CPU backend跑新OS进程；不能只测排序函数。
- 独立检查原始回执/顺序/哈希，统计实际命令返回码；不宣称真实模型/GPU/API或科学结论。

交付REPORT_ZH.md、results.json、commands.json、独立核验、EXPERIMENT_DESIGN_LOCK.json、UDS_BUDGET_PROTOCOL.json、DYNAMIC_VALUE_PLAN.json及8分支表、NICE_RETURNED_PACKAGE_AUDIT.json、给师兄的NICE只读查找导出指令、H200实际执行handoff、分别的完整/增量上传清单与SHA。遇到真正未定义的研究选择保持明确pending；已确认的模型/领域/epoch/四组5%/两父起点不要再退回pending。
