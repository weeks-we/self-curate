# DS 增量任务：EXP002 baseline 与正式实验配置执行闭环

日期：2026-12-30。请直接执行本地检查、实现、修复和 CPU 验收。本轮不调用付费 API、不下载真实大权重、不启动 GPU/容器/正式实验，不做 Git 操作。不要重新交一份仅复述上一轮检查的报告。

## 1. 接续位置与本轮重点

遵守 AGENTS.md，读 blueprint、decisions、progress、p0/p1接口，以及：
- docs/HANDOFF_DS_EXP002_H200_20261229_ZH.md。
- runs/exp002-h200-readiness29/REPORT_ZH.md、results.json、BASELINE_MATRIX.json、H200_SCHEDULER_PLAN.json、HANDOFF_SERVER_CODEX_ZH.md。
- 最新 exp002_formal 配置、api_services、标签合并配置及其真实 consumer。

上一轮 CPU合同、合成消费者和恢复验收已有证据，保留不改。本轮针对还没有形成真正执行入口的环节补代码和验收。

已观察到的关键缺口：
1. h200_orchestrator 当前公开 CLI 只有 validate-probe / plan / choose-layout，另有 simulate；给站点的正式命令仍是单个 exp002_formal execute。必须核实 2×4 lane 是否真正驱动并行子进程，不能把调度仿真当真实执行闭环。
2. baseline 矩阵大多数因真实资产缺失 blocked 是正确的，但仍需逐个区分“生产器代码已实现，等权重”与“仅消费者接通，生产入口根本没有”。只列资产文件名不能让执行站自动准备完成。
3. 正式训练、benchmark协议、旧结果复用、标签准入分母和预算公平性，需要生成统一可机器核对的有效配置，而非散落在文字中。

新增产物放 runs/exp002-execution-closure30/；旧两轮/三轮证据保持只读。可引用旧结论，受本轮修改影响的检查必须重新执行到实际路径。

## 2. P0：把 H200 调度接入真正运行器

实现显式 execute/resume/status/cancel 入口，或对现有等价入口证明真实调用；名字可沿现有设计，不要另建一套与正式执行脱节的框架。

- 从正式已验证计划解析可执行 jobs，按DAG驱动真实子进程，使用明确类型的任务适配器，不执行模型生成的任意shell。
- 两条4卡lane各自具备UUID租约、CUDA_VISIBLE_DEVICES、端口组、独立runtime/bindings/输出目录；单条8卡可选。CPU准备与GPU队列分开，资源租约按阶段申请释放。
- 严禁两个runner并发更新同一个plan/state/selection发布文件：锁定读写责任，分支状态分别提交，最终汇总单writer。依赖不满足的job保持blocked且无训练副作用。
- scheduler/worker/子进程意外退出后能够凭durable journal恢复；保存PID与出生身份避免PID复用误杀；取消仅作用自有子树并回收lease。跨机器或不同执行站不能沿用旧PID。
- 共享资产单producer、完整发布后多consumer；Length逐目标模型独立。完成态恢复零工作，局部失败不重跑其他分支。
- 训练global32不变；micro×accum×DP world=32，TP不能误算成DP。尾批和多卡分片保持定义一致，真实模型数值差异不宣称bitwise等价。
- 基线可独立并行，框架同一分支的轮次/reference更新严格串行。角色服务与候选服务不能指向同一可变checkpoint别名。
- 现场短测选择2×4或1×8的规则、配置和结果进入run身份；不能在正式执行中无记录地任意切换拓扑。OOM不通过改学习率/epoch/数据预算补救。

用本地真实 OS 子进程（小型合成 CPU worker，不要真实训练）验证两个任务确实时间重叠、环境/端口隔离、状态写锁、共享资产一次生产、崩溃恢复/取消和独立汇总。不能只调用simulate函数。

## 3. P0：资产生产入口与baseline执行一一对应

按每个 blocker 查到真实生产入口、输入身份、命令、产物schema、消费者及剩余站点依赖。没实现的补齐可运行驱动，不能写一个永久 raise NotImplementedError 的占位脚本当闭环。

| 方法/资产 | 本轮必须核实的生产与消费链 |
|---|---|
| Length | 真实 tokenizer/template 统计监督答案token→逐模型 length-asset→selection；不裁完整对话，不用字符或共享长度替代。 |
| Superfiltering | 锁定GPT2→原定义conditioned/direct NLL与IFD→完整有效性/超长/不足处理→单次共享选集；按tokenizer和规则锁producer identity。 |
| GIP-SC | 锁定ModernBERT→编码输入视图→向量manifest→正式选择器；缺权重与缺实现分开列明。 |
| LESS | 正确warmup checkpoint/named Adam→样本与dev特征→投影/预条件与聚合→最终选集。 |
| NICE | TRAIN持出目标任务/checker→生成与奖励→奖励加权目标梯度→候选特征匹配；评分零optimizer step。 |
| UDS | 在线hook真正接入正式HF/FSDP训练器；候选前向、选择、有效更新batch32、epoch停止、曝光/丢弃/token统计和恢复。 |
| AutoSelection | 正式upstream搜索→外部controller+三代理共享账本→隔离候选训练broker→冻结dev评分→实际最佳已评价materialization→最终SFT。 |
| SAE/MONA | 不同架构真实loader驱动、特征producer、目标向量与消费者；不能用合成值/hidden-state cosine替代缺失资产。 |

在CPU检查中运行真实控制流，但注入明确标记synthetic的小型backend；formal配置必须拒绝synthetic。区分算法实现验收与真实模型验收。

梯度复用只在完整身份相同才允许，分别说明 raw gradient、projected gradient、Adam-conditioned feature、reward target 的复用边界。不得为了占满GPU突破已有“选择后补缺失梯度”的框架约束；原baseline本身要求的全池评分按其正式算法和成本单独报告。

## 4. P0：配置冻结、研究预算与结果可比性

用户已确认：三个模型、LR5e-6；新Coding/IF各合法池10%训1epoch，旧Math合法池10%训2epochs；其余沿各模型EXP001有效full-SFT配方。不要继承小卡LoRA，勿改旧配置含义。Random/Full已完成，只验证引用，不自动重训；Claude暂不跑。

生成实验设计锁文件，至少包含：model/revision、dataset/source snapshot、原池→质量→标签→dev/test/家族排除→最终N各阶段ID及哈希、K/floor、taxonomy、seed、training recipe、监督mask、采样/epoch/steps、评测协议、资产/服务版本、复用回执及理由。所有方法尽可能同一合法候选池，不允许方法单独排除困难样本却沿用旧N。

三类预算不能混报：
- 静态baseline的exact-K训练子集与指定epoch。
- 完整框架的三轮总配额10%和每轮训练曝光；当前framework_epochs_per_round=1，Math baseline=2，对总曝光的差异明确列出，不擅自修改研究设置来抹平。
- UDS在线候选曝光/实际selected更新与训练tokens；它不是静态exact-K，不能宣称“同样10%数据”而没有证据。

若存在研究级未决参数，保留有版本的pending字段并列出最小差异，不阻断资产准备、其他确定方法和执行器实现；不要通过悄悄改变epoch使计划通过。除这些真实研究选择外，不要重复向用户请求工程确认。

评测协议：逐模型、逐领域、逐benchmark列明split/题单哈希/排除/生成参数/seed/样本数/k/pass@1或pass@8/官方grader/聚合方式。Qwen表中AIME按pass@1，其他两模型按用户既有要求pass@8；核对原始回执，不把avg或best-of-k混作pass@k。HMMT26已被用户要求从主表删除，表格删除不自动意味着允许改已冻结真实评测协议：在锁文件中分别标注实际已执行/正式拟执行/论文报告，不默默覆盖历史。

逐领域avg先明确等权benchmark聚合，总avg明确等权领域（避免题数或某领域benchmark数隐式加权）；缺分时不能悄悄按剩余项目算完整avg。只有原始计数/任务结果支持时才能重算pass@k。最终测试不进选择或teacher。没有多seed不能编造方差/误差条。

核对Initial/Random/Full旧回执的池、K、epoch/LR/有效recipe、模型、题单和grader是否可比；不匹配保留non_comparable原因，不自动补跑或捏造得分。配置锁与论文主表生成器联动，baseline占位保持空，不把synthetic数字写进表。

## 5. 标签、开发集与三模型agent的实际联动

沿已授权Coding8/IF6合并版本，真实consumer输出skill catalog/prompt/dev plan后，检查正式baseline/框架实际读的是这些产物，不是旧10类或全局legacy skills.json。Math沿旧原生映射。IF原空约束行的task_*独立维度及训练排除规则保留。

多标签dev持出按唯一ID/家族去重，报告每技能目标数/实际覆盖/重叠与短缺，不为凑per-skill20重复计任务、不复制题、不补最终benchmark。样本标签不是质量通过证明；needs_review、无法标注、缺失、任务补标各有明示规则并进入最终N审计。

三模型分别作为共享角色，reference内层冻结、角色记忆隔离；外部AutoSelection服务不等同框架角色。继续核对原生模板、parser、Mistral ID、Llama数组、单工具调用和逐步teacher壳子，历史诊断及失败禁区实际送达，token预算按本模型模板。跨轮能力变化作为判断线索而非“下降就选择”的硬门禁；第2/3轮尽可能选择不超过一半技能，建议基于当前能力、改善空间、供给与之前干预结果生成，不能为了凑数强制拓展。建议与最终选择及其证据写回执。

## 6. API配置：接入可配置，不沿用旧Go强制权威

当前Go未批准状态不被本轮绕过。完成可选DeepSeek官方服务profile的结构、端点/型号/关闭thinking与账本兼容、环境凭据和本地HTTP仿真。剩余IF标注已有授权不自动覆盖AutoSelection controller付费调用；本轮不执行真实API，不硬编码任何密钥、代理端口或把密钥拷贝入交接。

有限退避、共享429门禁、未知费用对账、截断/坏JSON已计费、预算前拒绝、实际模型/usage/缓存token与现金支出的区别均保留。已有明确授权优先，不能为每个可逆工程步骤新建人工审批流程；尚未授权的真实消费只作为站点待办。

## 7. 本轮验收与交付

至少新增/更新并实际执行：
1. H200真实子进程执行器CPU并行/故障/恢复，检查raw process日志而非只信passed。
2. 每个baseline生产器→真实消费者组合路径，缺权重/缺实现分开；不跑真实模型。
3. 配置锁的三模型×三领域×方法矩阵与正常/错误预算、泄漏、旧回执不兼容、标签版本漂移负例。
4. 结果导出/论文avg原始计数核对，缺失和不同pass@k不混报。
5. 修改涉及恢复路径时，复验新OS进程恢复、完成态零工作、篡改零新增工作拒绝。
6. 独立原始证据重算哈希和顺序，验证最终上传清单与当前源码一致。

交付：
- REPORT_ZH.md / results.json / commands.json / independent_results.json / logs / evidence。
- EXECUTION_GAPS.json：每个旧缺口的实际入口、改动、证据、剩余站点依赖、影响范围。
- PRODUCER_CONSUMER_MATRIX.json：每资产生产/消费命令及身份依赖。
- EXPERIMENT_DESIGN_LOCK.json：可执行字段与真实研究pending严格区分。
- BASELINE_COMPARABILITY.json / BENCHMARK_PROTOCOL_MATRIX.json / REUSE_AUDIT.json。
- 可执行H200调度入口、站点runtime/bindings模板、CPU dry-run及中断恢复命令。
- HANDOFF_SERVER_CODEX_ZH.md：师兄只需补站点资产/设备和已批准服务信息即可执行；不能留“自行把这些函数接起来”的空白。
- 最小upload_manifest_h200.json及SHA256；若动了旧LoRA共享源码，另出独立LoRA增量清单和兼容性检查，不把full-SFT配置混传。当前小卡实验正在续跑，本轮不要要求用户立即热覆盖运行中的模块。

静态、CPU合成实测、真实站点待验收、研究结果四层分开。不要宣称八卡已提速、真实SAE可用、benchmark已跑或baseline已完成。实际完成本轮已授权本地工作后再报告。
