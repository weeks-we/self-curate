# DS 交付任务补充：仿照实验一生成给师兄服务器 Codex 的独立 handoff

用户2026-12-30明确：交给师兄的必须是面向那边Codex的一份handoff，并写清两个Coding/IF标签压缩包怎么用。参考实验一的结构与执行严谨性，不照抄实验一的模型范围、学习率、epoch、数据集或资源拓扑。

本任务与 HANDOFF_DS_BASELINE_RESUME_FINAL_20261230_ZH.md 同时执行。可靠恢复、baseline真实入口及动态adapter缺口仍需实际修复；文档不能代替代码。未做真实GPU/API本轮验收，不要求用户再回答工程问题。

## 1. 阅读参考与交付形式

阅读 docs/HANDOFF_EXP001_QWEN3_4B_ZH.md、docs/HANDOFF.md，以及最新EXP002用户决策/设计锁。参考其“先读范围→权威配置→已批准参数→资产与复用→环境与预检→执行顺序→恢复→回传”的结构。

最终生成一个权威服务器交接文件：
`docs/HANDOFF_EXP002_H200_SERVER_ZH.md`

另在本轮交付目录放同内容便于传输的副本、交付物索引和代码补丁包。主handoff必须自包含：师兄Codex只读该handoff并查看两个标签包和现有仓库就能理解全流程；不要求翻本地runs审计历史或聊天记录。原始开发报告可作为附件，但不是启动前必读几十份文件。

两个用户包指Coding8与IF6轻量标签ZIP，不是原数据集、原始API响应或源码包。服务器若缺本轮新增源码，必须另交独立代码补丁ZIP或明确现场已有的精确代码身份；不能假定仅标签包能补齐执行代码。该技术附件由DS生成并在handoff列清，不能让师兄临时“自行把函数接起来”。

## 2. 第一屏必须写清

- 接收者为8×H200集群服务器上的Codex；先盘点复用EXP001已验收资产，不覆盖旧run/结果/镜像/计划/数据。
- 这是EXP002，正式full-SFT，不是当前实验室Qwen LoRA smoke，不能拿LoRA配置开大卡。
- 唯一有效baseline、full-framework v2、Qwen/Coding ablation v2、dynamic意图/plan模板、API policy、标签merge版本及代码清单。
- 哪些研究参数已由用户确认、哪些仅待现场填路径/UUID/资产身份；已确认项不能退回待定或擅改。
- 本地CPU证据与现场smoke/正式结果的边界；不Git提交/推送、不因缺分伪造结果、不自动重跑Random/Full。

## 3. 两个标签ZIP的使用必须写到可执行

提供 `LABEL_PACKAGE_INDEX.json` 模板/生成工具，现场得到两个真实ZIP后填：实际文件名、domain、bundle schema/version、bytes、ZIP SHA256、内部manifest路径和哈希、原池source_index_hash/source_records_hash、导出覆盖/排除/复核/空标签数量。若本地没有真实ZIP，只标待现场填写并提供命令，不能编文件名/大小/哈希。

两个包从任意上传目录接收，不要求放代码根目录；路径用单一变量集中定义，带空格正确引用。

handoff需给出一套实际CLI/脚本串联：
1. 核验ZIP外部哈希、内部文件列表，安全解压到新prep目录；保留原ZIP只读，拒绝路径穿越/意外覆盖。不要假设直接解压后manifest就在顶层：当前exporter的ZIP含一个output.name顶层目录，应按manifest的domain识别实际bundle根目录。
2. 校验manifest中的文件集合、bytes/SHA、merge-config、source-taxonomy、skills定义/版本及source-bindings。
3. 在师兄原冻结池找到对应index与canonical records；相同source revision和适配器按id/content_hash/source/context_hash验证。缺canonical records时从同一source snapshot/已交付pool定位器按同版适配器重建并验证，不重新随机抽10万，不按行号join，不复制声明hash冒充验证。
4. 调用真实consumer `python -m self_curate.experiments.ordinary.exp002_merged_labels consume --bundle <已解压bundle目录> --index <原index> --records <canonical记录> --domain coding|if --output <新consumed目录> --dev-per-skill 20 --seed 42`，核实输入压缩格式支持与实际CLI一致，不把.zip直接传给只读目录的consumer。
5. 调用validate、审计版本/身份/计数，产出pool.jsonl、skill-catalog.json、prompt技能表、dev-plan.json、audit与manifest；将实际路径写入正式dataset registry/runtime，不仅输出文件后继续读旧pool或skills.json。

Coding为8类，IF为6类，多标签合并按唯一ID去重。needs_review、empty、缺失、无法标注、task_*保留区分。IF仅任务补标的原空约束行默认训练/筛选排除，不冒充新的约束技能；空标签不等于质量差。training_eligible只表示标签门槛，不替代质量/dev/test/家族隔离。Math沿旧Numina原生映射，禁止误用新OpenMath标签。

输出原始100k池→标签/质量/持出/家族排除→合法N→floor(10%N)K完整表，解释两ZIP没有原始对话/权重/梯度、必须与师兄原池对应。开发题多标签重叠按ID/家族去重，短缺报告不造题。

## 4. 资产盘点与执行顺序

像实验一一样列“可复用/必须新建/条件兼容”表，每项给代码入口、真实站点路径、源revision/哈希、消费方和缺失阻断范围：三模型/tokenizer、原池/标签、Initial/Random/Full、benchmark题单/grader、GPT2、逐模型Length、ModernBERT、warmup/Adam/梯度、NICE目标任务与checker、SAE/MONA、API。

已完成Random/Full/Initial先按回执核验；缺回执先查询导出，不自动重跑。实验一NICE返回包只有ordinary的审计写清，附师兄只读inventory/export命令与状态判定，不能把不存在于该包说成服务器没跑。历史NICE与本次baseline身份不同不能直接替代。

具体实验安排写成表：
- 七baseline，三模型×三领域，LR5e-6；Coding/IF选10%训1epoch、Math选10%训2epochs。
- UDS10%在线数量预算，Math两pass、唯一union另报，不伪称静态exact-K；给明确运行参数与预算验收字段。
- 消融Qwen3-4B/Coding四组；完整框架三模型三领域9组；三轮总配额10%，每轮批次按领域1/2/1epoch。相同Qwen/Coding v3结果身份一致则只跑一次。
- 动态实验依赖正式M2/M3同run的父模型；按NLL M3−M2四组各5%，同组manifest从两个父独立训练，共8分支。写明无链式训练/fresh optimizer、父只读、保留checkpoint与曝光历史、数据泄漏隔离、父基线评测复用和Δscore报告。
- 阶段依赖按用户顺序组织，缺资产只阻断对应方法；不要因为某个API/SAE未就绪让所有准备停滞。

## 5. 8×H200现场流程与可复制命令

集中设置PROJECT/ASSETS/PREP/RUN_ROOT/LABEL_UPLOAD/RUNTIME/BINDINGS等少量路径，后续命令从这些变量推导。无机器信息的UUID/path在配置模板明确site填，不猜值。

盘点→代码/标签包校验导入→CPU launch-check→实际8卡probe→独特路径真实smoke→2×4/1×8短测→冻结layout/运行配置/asset seal→Initial复用gate→七baseline→消融与完整框架→动态依赖计划→summary。

列明两种拓扑global32和技术容量调整规则，数据并行数不能等同TP world；服务端口/UUID租约/输出隔离，预计算共享只生产一次，GPU和I/O成本监控。禁止套用实验一六lane或旧4090串行拓扑。

全部示例命令实际跑过--help/参数解析或无GPU的dry-run/mock注入验收。不能放不存在的子命令、未实现的真实backend或只写“自行调用函数”。真实dynamic adapter/producer未接通必须先修，再交文档；站点缺权重另列，不混称代码ready。

API密钥只写环境变量名，不写真实值；Go不自动激活，DeepSeek官方显式非思考及账本，不因标签用途已授权扩展为无限controller预算。尊重既有授权，不新建重复工程审批。

## 6. 报错退出与重新排队后的恢复手册

师兄集群报错退出后可能必须重排，不要求allocation常驻，也不另建云作业系统。handoff按阶段列状态文件、完整发布marker、checkpoint路径、恢复命令和最大可能重放窗口：
- 分片评分/梯度/rollout/奖励/选择已完成只复用，缺失才补。
- 完整训练checkpoint恢复模型+optimizer+scheduler+RNG+sampler；UDS预算/queue一并恢复。梯度累积未提交的工作允许回滚但成本要保留。
- 训练完成只补评测；按benchmark/shard复用生成/grader，不重训。
- GPU UUID/路径改变与研究身份分开；不支持的checkpoint拓扑变更明确拒绝，不能删除state重来。
- 身份/哈希损坏不能绕过，checkpoint半写回退规则明确；认证/余额错误与429/短时网络区别，有限重试不重置预算。
- 正常结束/部分失败/待处理的退出码和日志索引，重排后使用同一冻结plan/run，完成态零新增工作。

解释快速consumed恢复只校验实际消费发布资产，未消费前向归档全审计可显式full；不能说归档都已验证。正常运行不要反复校验几万个无关小文件，无进度等待必须有具体阶段/文件计数。

## 7. 回传交付

给师兄明确回传清单：轻量results/metrics/逐模型域方法状态、K/N/实际曝光/选中manifest hash、M0/M1/M2/M3身份、benchmark协议和实际metric、成本与失败索引、恢复回执、保留资产目录和SHA。结果/检查/费用缺失用明确null或missing，不造零，不按剩余分数重归一化AVG，不复制模型权重到轻量结果包。

要求保留后续动态实验依赖的M2/M3、scoring资产与NICE状态；不按最终benchmark在新实验选择checkpoint。旧EXP001已执行的保留策略不追溯改写。

## 8. DS 本轮交付与检查

交付主文件HANDOFF_EXP002_H200_SERVER_ZH.md、交付索引DELIVERY_INDEX.json、两标签ZIP使用索引/验证导入脚本、确需的独立代码补丁包和manifest/SHA、站点配置模板、演练日志。归档到本轮baseline-resume验收目录，不覆盖旧证据。

用临时目录模拟“师兄已有实验一资产+当前代码基线+两个小型合成标签ZIP”，不依赖开发机未声明文件，从主handoff顺序实际走到可运行plan/dry-run、选择/训练/部分评测恢复、结果导出。只做明确synthetic CPU检查，不把它写成真实资产验收。两ZIP域识别错误/哈希错/顶层目录差异/缺canonical records/旧标签版本必须报清楚。

最终报告指出主handoff每条命令的检查证据，不将几十份开发handoff原样拼接。参数权威唯一、旧说明标superseded、交付包与代码身份一致，接收Codex无需理解我们的开发过程就能执行。
