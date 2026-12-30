# DS 最终优先任务：baseline真实可执行与集群重排后的可靠恢复

> 给师兄的最终服务器交接形式另须完成 [独立 handoff 与两个标签ZIP使用说明](HANDOFF_DS_SERVER_DELIVERY_DOC_20261230_ZH.md)，参照实验一交接结构；不能用本开发任务书替代现场执行handoff。

2026-12-30用户澄清：师兄运行于集群，报错可能使任务退出，需要重新排队。代码不能保证保住allocation。本轮目标是尽可能消除可预见执行错误，并把重排后的重复计算和损失降到最低。

本文件取代 HANDOFF_DS_JOB_RESILIENCE_20261230_ZH.md 中“父allocation常驻、同allocation自动重启supervisor、父PID保持、暂停后继续持卡”等要求。不要另造云作业管理系统、不改平台退出/排队规则、不无限占卡。已有独立任务并行、日志、锁和有界局部重试保留，不为了架构改造打断既有成果。

请遵守AGENTS.md，读最近baseline/协议/UDS/动态/站点handoff和原始证据后直接实现与CPU验收。不做Git操作，不运行真实GPU/API、容器或大权重下载，不热更新LoRA。新产物放 runs/exp002-baseline-resume-final30/，旧证据保留。

## 1. P0：七个baseline不能有“纸面接通”

逐个检查 Length、Superfiltering、LESS、NICE、GIP-SC、UDS、AutoSelection 的正式 CLI→生产器→资产→选择/在线hook→训练→评测→汇总实际路径。构造明确synthetic CPU backend注入真实正式调用链，区分“代码没实现”和“站点权重尚缺”，禁止mock/synthetic冒充正式资产。

重点查：参数名/缺字段/坏默认值、正式profile不支持、路径含空格、工作目录、HF/model/tokenizer revision、dtype/device、训练参数与global32、方法specific loss/gradient/optimizer、DataLoader与UDS预算/队列、命名Adam、目标grader、向量/SAE loader、实际选中顺序、错误class和退出码、summary消费路径。不能只对独立selector的numpy输入跑通就声称baseline可执行。

缺真实资产/服务审批是站点门禁，尽量在申请大卡或训练前检查出来。一个方法缺SAE/API不应隐藏其他方法是否可跑；给出每组合prepared/blocked和原因。不要以重跑已完成Random/Full/Initial来测试新框架；只读核验旧回执。

对于 AutoSelection 外部API，检查实际非思考请求、共享预算、未知费用与调用恢复；本轮只做loopback，无付费调用。对真正不支持或未确认的研究协议明确说明，不能静默变算法。

## 2. P0：断点覆盖完整阶段，而非只支持completed态复用

### 2.1 资产与选择

- 生产中断前的临时文件不作为完整资产；原子发布/完整marker，已提交缓存按完整内容身份复用。
- score/gradient/rollout/reward/vector等支持已有分片/样本复用，缺失才补，不因重排重新全池计算。
- 选集、训练顺序、父模型、tokenizer/template、标签和source等冻结；完成选择恢复不能重采样。
- NICE只能微分评分，无optimizer.step；LESS/NICE共享资产只计一次，目标特征不能串用。
- AutoSelection候选从同一固定M0独立启动，已完成候选及实际dev结果复用；搜索状态/预算/动作/费用持久化，不能重排后重置纠错或API预算。

### 2.2 训练过程

- 真正验证已提交checkpoint包含模型/adapter、optimizer、scheduler、RNG、global step、epoch、数据sampler/manifest位置和必要方法状态；FSDP每rank状态及完整发布证明齐全。
- UDS额外包含每rank queue/projection/selection history、每pass/全局样本预算、token与尾批状态。恢复不跳过/重复消费已提交样本，不把候选forward当已训练样本。
- 明确训练checkpoint落在optimizer update边界；梯度累积中断的未提交microsteps如何重放、丢失计算如何计费。不要声称恢复保留了没有保存的梯度。
- checkpoint频率可配置，用少量真实站点短测选择合理间隔，兼顾写盘和最大损失窗口；不能只依赖epoch末保存，也不擅改LR/epoch/研究数据预算。精度和batch几何保持。
- 新作业GPU UUID、端口、路径变化与科学身份分开。之前设备补丁只证明prelaunch换卡授权，不能冒充原生训练中途跨设备/拓扑checkpoint恢复已验证。明确哪些world size/分片变化支持，哪些必须拒绝或专门转换；禁止删掉旧state“恢复”。
- 损坏/半写最新checkpoint只能回退到可验证的完整旧checkpoint并记录损失，不能把损坏结果当完成。没有合法checkpoint明确从何处重启及预计重复工作，不假造resume。

### 2.3 训练后评测和汇总

- 训练完成但未评测：复用训练产物，不重新SFT。
- 按benchmark/shard/任务记录生成与grader回执，已完成部分复用，只补缺失；完整pass@k采样/seed身份固定，重排不能重复计成功样本或把不同采样拼成一轮。
- 部分评测失败不生成完整平均分；保存已有结果与错误。恢复后聚合唯一正式回执，费用不重计。
- summary/branch receipt/state在提交边界保持一致；完成态零新增训练/评分/API；元数据提交失败不导致重新训练。

## 3. P0：启动检查与最小站点smoke

本地补齐一条CPU-only launch-check命令，逐方法列清入口/真实runtime/bindings schema/必要文件/输出目录/配置锁/API用途授权/依赖版本，失败在昂贵作业开始前明确暴露。不能把缺权重与NotImplemented/必抛错占位混在同一个pending_site。

给师兄现场最小真实smoke指令：真实tokenizer、各模型服务/工具（需要时）、小批前向/梯度、一个可恢复训练checkpoint、单项grader及中断恢复。复用已有验收，按独特执行路径覆盖，不要求把完整Initial或全部benchmark再跑一遍。现场smoke通过才启用相应大任务，不能承诺本地CPU证明所有真实GPU问题消失。

H200仍比较2×4与1×8的实际吞吐；沿现有executor调度，不新增allocation守护系统。任务退出后使用同一run目录和冻结计划重新提交/--resume，设备映射重新验证；只有确实需要重排由平台/师兄执行，不在代码中暗中创建新的DLC/Slurm作业。

## 4. 动态实验接口缺口仍需补齐，但不抢占baseline优先级

实查 h200_executor 的dynamic_branch非synthetic分支仍会直接抛 real backend integration required；exp002_dynamic._load_backend也明确拒绝真实后台。这是代码缺口，不只是M2/M3权重尚缺。完成正式runtime/bindings/ServerBackend注入、selected-plan消费和summary路由，不允许等前面训练全部结束才发现无法调用。CPU注入后台测试真实路由，现场真实验收另列。

设计维持已确认Qwen/Coding、M2→M3 NLL变化、四组各5%、同组选集分别从M2/M3独立训练8分支，fresh optimizer，不改父checkpoint，不晋升动态分支。消融Qwen/Coding四组；全框架9组合，Coding/IF1epoch、Math2epoch，不退回待用户研究确认。

## 5. 必须跑的新OS进程故障验收

使用合成CPU worker/loopback及可用时CPU分布式进程，不运行真实GPU。不能只杀scheduler证明有journal；必须验证消费/训练状态。

- 选择发布前后中断；已有score分片不重复计算。
- 训练第一个完整checkpoint之前、之后、梯度累积中间中断；恢复全状态/数据位置/损失窗口照实。
- UDS跨pass/尾批/多rank预算与queue保存恢复；恢复和无中断run的结果/顺序在可比较条件下符合合同，允许的非确定性边界明确记录。
- SFT完成后、评测第一项完成后、生成与grader之间、summary写入时中断；原始调用日志证明恢复未重训/未重复完成评测。
- 模型/池/标签版本/选集顺序/optimizer参数/完成回执被改，零新工作拒绝；合法路径/设备变化与研究身份变化区别处理。
- 完成态新OS进程resume零工作；原始错误与费用保留；retry计数不会因重排重置。
- 模拟OOM、401、429、服务退出、grader失败、I/O错误，确认错误定位准确、失败产物可恢复；不要求父allocation PID永不变化。

验收不只信passed，独立重读checkpoint/state/消费日志/调用计数/hash并比较恢复前后。每个baseline给出覆盖矩阵，未实测项目明确pending_site。

## 6. 交付

REPORT_ZH.md、results.json、commands.json、independent_results.json、BASELINE_EXECUTION_MATRIX.json、CHECKPOINT_RESUME_MATRIX.json、LAUNCH_CHECK.json、FAULT_RECOVERY_RESULTS.json、站点最小smoke与重排后resume手册、最新H200完整/增量manifest及SHA。若影响LoRA共享源码，单列增量和兼容，不热更新。

报告应回答：哪些故障已经在提交前消除、各阶段失败后从哪里续、最多重复多少已知工作、哪些真实GPU/集群条件未验收。不要承诺永不down；交付目标是baseline实执行链扎实、断点恢复可靠、重排不白跑。
