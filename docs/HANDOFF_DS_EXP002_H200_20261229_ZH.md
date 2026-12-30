# DS 执行任务：EXP002 完整准备、恢复优化与 8×H200 编排

日期：2026-12-29。接收方：当前仓库中的 DS/Codex。请实际检查、修复、做 CPU 验收并交付可执行站点流程，不只写建议。工作站没有空闲 GPU，本轮不要运行真实模型、GPU、API、容器或下载大权重，不做 Git 操作。正式执行站为 8×H200；本轮交付的是代码和执行方案，不宣称现场验收或正式实验已执行。

## 0. 先读权威与既有成果

遵守 AGENTS.md，读 docs/self_curate_codex_blueprint.md、decisions.md、progress.md、p0_interfaces.md、p1_handoff_interfaces.md。随后读：

- docs/HANDOFF_EXP002_20261228_ZH.md（历史交接，API 等过时段落由本文件和最新配置取代）。
- configs/ordinary/exp002_20261228_plan.json（用户意图，不直接冒充可执行 schema）。
- configs/ordinary/exp002_formal_20261228_three_models.json 及对应 knowledge_forms 配置。
- runs/baseline-review29/REPORT_ZH.md、results.json。
- runs/model-adaptation-review29/REPORT_ZH.md、results.json、HANDOFF_SERVER_CODEX_ZH.md、各矩阵。
- docs/EXP002_MODEL_ADAPTATION_20261229_ZH.md、API_CONFIG_ZH.md、CORRECTION_GUIDANCE_ZH.md。
- docs/EXP002_MERGED_LABEL_BUNDLE_ZH.md、configs/ordinary/exp002_merged_skills_v1.json。
- scripts/ordinary/export_merged_label_bundle.py、最新 Length 身份、模型启动和 API 配置实现。

不要重复实现已经完成并有证据的合同；独立核验后补齐剩余实际执行缺口。既有静态/fake tokenizer/MockBackend/loopback 通过不等于真实三模型或 SAE 已验收。保留旧报告、证据与有效历史配置，不覆盖它们来获得通过。

## 1. 实验范围与研究配置

三模型：Qwen3-4B、Llama-3.1-8B-Instruct、Mistral-7B-Instruct-v0.3，使用对应 EXP001 冻结 revision/有效配方。

| 领域 | 数据 | 静态 baseline 筛选预算 | 最终 subset SFT |
|---|---|---|---|
| Coding | 新 OpenCodeInstruct 冻结100k池 | 合法训练池10% | 1 epoch，LR5e-6 |
| Math | 旧 NuminaMath-1.5 准入池 | 合法训练池10% | 2 epochs，LR5e-6 |
| IF | 新 UltraIF 冻结100k池 | 合法训练池10% | 1 epoch，LR5e-6 |

原始抽样池、质量准入池、开发持出、去污染/家族排除、最终合法池分别记录数量和哈希。Math 旧准入43125不等于原始抽样50000；不能直接把已知数量当作本次最终分母。K=floor(N*0.1)，明示N和取整。无可用标签或仅任务补标的行如何排除，按新标签合同记录，不能静默改变所有方法的分母。

其余研究参数沿各模型 EXP001 有效配置：full-parameter SFT、global batch32、max length8192、seed42、WD0.01等以原回执为据，不继承小卡 LoRA smoke。记录有效配置差异，不用描述文字代替核对。

执行顺序：
1. 七个 baseline：length、superfiltering、less、nice、gip_sc、uds、autoselection_k。
2. 模块消融：实现编排与对齐，但具体模型/领域范围仍 deferred，不擅自扩大为全矩阵。
3. 当前完整框架：三个模型×三个领域，共9组合，待前阶段满足依赖。
4. 数据价值动态变化：设计未定，保留资产与接口，不执行。

Random、Full 用户确认已跑，Initial 尽可能复用；只核验模型、池、配方、题单和协议匹配回执，不自动重训。不匹配标 non_comparable/missing，不能为了填表悄悄重跑。ClaudeCode deferred。

框架三轮总选择预算是合法池10%，不是每轮10%；冻结三轮分配、去重曝光与 exact evaluated manifest。框架每轮 epoch 与静态 baseline 的总曝光不等价：当前 framework_epochs_per_round=1，Math baseline=2。请审计并明确每样本曝光、总steps/tokens，不自行把框架改成每轮2或把 baseline 改成1来伪造公平；将未决研究差异单列待确认，其余准备继续完成。

## 2. Baseline：逐条核对实际消费者

- Length：各模型自己的 tokenizer/template，answer_tokens 降序、ID破平；三模型独立资产和选集。验证 length-asset→selection→artifact→materialization→training consumption→receipt，禁止共享池中的单列长度被所有模型误用。
- Superfiltering：锁定 openai-community/gpt2 revision 6c0e6080953db56375760c0471a8c5f2929baf11，检查真实 scorer、IFD定义/方向/阈值、超长处理、候选不足处理。相同池/scorer/template/规则可只算一次并复用三模型；调度器必须实际命中，而非只在文档允许。评分成本记一次，引用不重复摊成真实支出。
- LESS/NICE：仅完整 checkpoint/参数坐标/tokenization/loss reduction/precision/projection/optimizer identity 一致才共享底层候选梯度。不同 warmup、Adam 变换、目标梯度不能混用。NICE 奖励加权目标与 LESS 目标单独生成，评分期间禁止 optimizer.step。不得为了占满GPU提前对全池生成本应选后才补的昂贵梯度；算法本身要求全池评分者按其正式定义单独记账。
- NICE 目标任务：TRAIN固定seed随机持出，候选池排除ID/问题/家族重叠，冻结可靠奖励 checker。不是最终 benchmark；任务数/rollout数按正式配置和用户既有授权核验，实验室M=1不得自动冒充正式预算。
- GIP-SC：核对真实向量生产器、encoder revision、输入视图、聚类/选择定义及选中顺序，不能以文件存在冒充真实特征可用。
- UDS：用当前训练模型 logits/历史缓存在线选择，无外部teacher。在线额外前向与缓存策略、epoch停止、有效训练曝光和丢弃比例照实报告；不能伪称静态 exact-K 子集。核对与10%研究预算的实际关系，不强行改原算法或输出假选集。
- AutoSelection：专用正式 controller+三官方agent+候选SFT broker+dev evaluator+实际MCTS消费链。每个候选从固定M0隔离训练，不链式晋升；候选失败保留历史最佳和成本。缺真实SAE只能明确 reduced/no-SAE，不能报完整方法。API账本与算法配置分离，禁止mock/synthetic进入formal。

所有方法最终训练使用系统保存的实际已评估选集及原顺序，不重采样。最终测试不能用于选择、搜索奖励、teacher语境或权重挑选。方法自身 warmup/搜索/评分与最终训练费用分开。不要借用邻居 NICE 仓库。

## 3. 标签与资产准备闭环

新标签采用显式 opt-in exp002-coding8-if6-v1（Coding8、IF6），保留原标签、needs_review、empty、排除和模型来源。IF补标task_*独立维度，按用户决定从之后训练/筛选默认排除仅有这些任务标签的原空约束行。不得把空标签推断为质量差，也不得把标签复核状态当成质量通过。

核验合并小包的 manifest/SHA、原池/content/source/context哈希，不能按行号join。检查现有legacy consumer不能直接消费新包的问题，补齐真正的站点导入适配器、技能注册、dev构造、角色prompt技能表和审计统计，全链路采用同一版本。Math沿旧原生problem_type映射，缺失显式报告，不改用新OpenMath标签。共享开发集仅来自TRAIN，避免为稀有技能造题或重叠泄漏。

盘点并生成内容身份驱动的资产DAG：模型/tokenizer/template、数据快照、labels、split、Initial/Random/Full、GPT2分数、逐模型Length、warmup/Adam、rollouts/rewards/gradients、encoder/SAE/MONA、官方grader和运行依赖。资产按 producer identity 判定复用，不单看路径，失败只阻断受影响组合。并行生产同一资产使用锁/唯一发布者，完整发布标记之后消费者才能读取；部分文件不能算命中。

SAE候选（不要求本地下载）：
- Qwen gzxiong/sae-qwen3-4b@8dafc417af1938d98a6ec79826d0ea0953300a8c，layers.22/cfg.json、sae.safetensors，只取所需层。
- Llama Goodfire/Llama-3.1-8B-Instruct-SAE-l19@f6775a221e47b44233af4bac2c7b65189265519a，.pth；config.yaml是wandb元数据，L0≈91不是固定k，移除特征需披露。
- Mistral lmxxf/mistral-7b-v03-sae-layer22@4de8e6dfab93b7495e49989565d31659cc4c23e6，cfg.json、sae_weights.safetensors；JumpReLU、expected_average_only_in、BOS与center_writing_weights配置不能丢。

每项分别给出可访问、模型/配置匹配、真实loader验收、真实特征验收四级状态；权重哈希/架构/归一化/基座revision无证据不编造。目标模型revision不能伪装成作者训练声明。准备站脚本锁文件和commit，按实际权重key/shape加载，对少量真实样本检查hook/重建/有限值/稀疏输出和MONA消费者，再放行。不同模型字典索引绝不共享。

## 4. 三模型角色与消融

分别用本轮目标模型作为Lopt/Lexec/Leval，内层冻结同一reference，各角色记忆隔离。外部AutoSelection API代理是另一条路径，不混淆。

复核最新 model_profiles、framework_three_model、agent configs 和实际正式调用，不把“新增启动入口”当成真实适配成功。Qwen hermes且禁thinking；Llama llama3_json与工具模板；Mistral短ID唯一映射和结果配对。parallel_tool_calls=false，实际模板计数和服务上限一致；未知/不完整工具、错误数组、截断、超时、NOOP、重复策略均有有限、明确纠错。给出禁止旧值、可改字段、合法范围，保留教师组织的语境和诊断历史。

消融除明确variant开关外应与完整框架共享模型、数据、总预算、训练、角色合同、恢复和评测协议。no_trace权限必须真关闭相应证据访问。无动态/分层选择等变体不能只是改配置名但代码仍执行相同算法。每个变体列明数据依赖、禁用行为和预期差异，CPU验证实际路径。

## 5. P0：恢复性能、进度与搜索健壮性

真实小卡案例：原UpjRs97f运行打印两行startup后约50分钟无恢复进度；D态wchan=folio_wait_bit_common，累计rchar约32.8GB、read_bytes约7.8GB；10秒实际读取10,625,024bytes。标注同期大量I/O可能竞争，但不能认定唯一原因。此前另一次运行state达302MB，不是本次实测。

测量 startup→profile校验→saved evidence→refresh view/verify_flow/skill_feedback→scoring precheck→runner._load→accepted资产恢复→initial dev/policy复用各阶段。排查多次完整读取state、反复扫描refresh、深拷贝/序列化、逐样本全量扫描。优化一次恢复内的进程内缓存与按需读取，不关闭验证、不以mtime当身份、不引入未授权持久operator索引。给出修改前后同一合成输入的读取/解析/哈希次数、墙钟与结论一致性。

长阶段立即开始日志、每约30秒真实心跳，报告步骤、已完成量/总量、耗时和缓存命中；避免伪造ETA。异常/中断正确清理线程。CPU检查尽可能在GPU资源租约/启动服务之前完成，查清真实占卡时间。预检到运行之间变更需重新验证，不用过时回执跳过身份校验，也不因新增预检让读取加倍。

策略格式/NOOP/不可行/选集变化不足10%等失败属于搜索反馈：程序定位无效节点和旧值，组织Lexec→Lopt修订，有界动作重选；耗尽后保留真正已评估可行最佳。无可行最佳明确停止，不伪造成功。身份/证据/资产错误仍拒绝；不能吞掉所有Exception。保留失败、费用、曝光；已完成恢复零新增工作；不把已训练模型重训。

## 6. 8×H200：资源编排必须实际实现

目标是整机有效吞吐与成本可观测，不能把4090串行脚本原样当H200正式入口。也不能为了GPU利用率改变研究配方、并行共享可变模型或制造无意义重复计算。

### 6.1 站点探测与技术边界

执行站先记录8卡UUID、实际显存规格、空闲显存、NVLink/NVSwitch/P2P、驱动/CUDA/torch/vLLM/FSDP、CPU核/内存、存储类型和带宽。不预设H200一定某个容量。使用显式分配GPU清单，不抢占他人进程；申请不到资源进入有日志的等待队列。

检查当前正式路径只支持world_size4/8及global32的限制。若评测/预计算支持单卡，单独调度；若训练需要1/2卡新拓扑，必须完整实现并验收后才可启用，不能只改resources字段。不强行把所有3模型永久分配成2/3/3卡；不得用tensor_parallel_size=3等未经实测的设置。

### 6.2 提供候选拓扑并由现场短测选择

- 初始保守训练方案：两条不相交4卡lane（2×4），让独立baseline/模型/领域并行。另一候选为单条8卡。默认实现支持两者，并按实测tokens/s、总完成时间、显存和通信选择，不承诺哪种一定快。
- 训练global batch32固定。micro×accum×data_parallel_world=32；若存在TP/其他并行，不能把全部world_size误当数据并行数。增加micro减少accum可提升效率，但要保持每个optimizer step的数据顺序和真实有效batch；尾批/packing/长度/精度不能静默改变。
- 1卡/2卡训练若值得实现，作为独立已验收选项，以同样global32和一致消费顺序验证；失败自动回退已验收拓扑，不能回退算法/模型或重跑已完成任务。
- eval/dev/rollout/特征生产根据实测每卡驻留成本，优先多副本DP吞吐；单请求延迟瓶颈或模型容量需要时才TP。锁定采样seed与任务→seed映射，分片不能丢题/重复题，不随worker数改变问题身份。
- 只读同一模型不同角色可共享服务，角色历史隔离；不同candidate/reference/checkpoint不得指到同一可变端点。需要切换时验证served model身份和reload完成回执。

### 6.3 调度器与存储

用DAG/任务队列描述 CPU准备、评分资产、选择、候选训练、最终训练、评测和汇总的依赖；同一分支严格串行，不同独立分支可并行。63个baseline jobs是上限矩阵，不代表63次全部新增训练，实际按复用/blocked区分。

每任务显式GPU UUID租约、互斥锁、端口组、输出目录、进程归属、资源预算；不能用全局CUDA_VISIBLE_DEVICES污染另一lane。OOM只调整技术容量（并发/micro/accum满足不变量），记录变化；无法保持配方就阻断。服务资源阶段结束只清理自有进程，不能杀别人的服务。

支持CPU池与GPU队列分离、预检提前、检查点保存后尽快释放资源。避免两个lane并发扫描/写大state或重复小文件海；节点本地SSD可做内容校验后的只读缓存，原始资产与发布回执保留。路径变化不能改变模型/样本身份。缓存预热/拷贝也计时。共享打分或向量资产用单producer，消费者等待完整发布。

监控每lane/阶段GPU利用率、显存峰值、tokens/s、samples/s、训练steps/s、CPU/I/O、等待和空闲原因。单列GPU秒、墙钟、API成本、失败/重试、缓存复用，不把并行任务墙钟相加当整机耗时。目标是不让卡因无进度CPU校验闲等；不能用硬编码“利用率达标”替代吞吐和正确性证据。

## 7. API 授权边界

configs/ordinary/api_services.json 维持服务与算法/账本分离。Go旧统一权威已失效，不重新激活或通过换session/key规避限制。用户已为剩余IF标注授权DeepSeek官方API并完成标注，这不是对AutoSelection付费控制器的自动授权：准备可配置DeepSeek官方接入、关闭thinking和共享账本，但不在本轮付费调用，也不扩展标注密钥用途。密钥只读执行站环境，日志/命令/配置禁止明文。

每次真实调用预算预检、usage/实际model/finish_reason/缓存token/响应哈希记录，未知请求保留并对账，429尊重Retry-After加抖动，认证/余额不足不无限重试。服务商切换不抹掉历史账本；不自动替代模型。给出执行站配置与最小能力探针，待明确批准后执行。

## 8. 验收、产物与给师兄的最终 handoff

本轮新产物放 runs/exp002-h200-readiness29/，不要覆盖旧两轮证据；恢复性能子任务可放其下 resume-performance/。可复用之前已写脚本，但结果写新目录。

至少执行：
1. 三模型×三领域×七方法的计划/配方/缺资产隔离/复用矩阵；无真实资产保持blocked而非mock ready。
2. 新标签包实际consumer合同与负例，技能prompt/dev一致。
3. H200调度CPU仿真：2×4与1×8、UUID/端口互斥、任务依赖、共享资产只生产一次、预算/显存不足排队、取消和孤儿清理边界、global32/消费顺序不变量。
4. 完整恢复组合路径及真正新OS进程故障注入：选择发布前后、训练提交前后、部分评测、最终汇总；完成态零工作，篡改零新增工作拒绝。
5. 恢复性能前后测量和心跳异常退出检查，不只AST/编译。
6. 独立核验原始计划、输入/输出、request、receipt、state、cost/consume与哈希，不依赖被测passed字段。

报告必须分开：静态发现、CPU合成/loopback实测、真实站点待验收、正式研究结果。没有真实模型不得宣称三个agent可靠、SAE可用、H200吞吐达标或baseline研究结论。

交付文件：
- REPORT_ZH.md、results.json、commands.json、independent_results.json、logs/、evidence/。
- EXP002_REQUIREMENTS_MATRIX.json：每项需求→生效代码/配置→证据→缺口→阻断范围。
- ASSET_REUSE_DAG.json、BASELINE_MATRIX.json、LABEL_CONSUMER_MATRIX.json。
- H200_SCHEDULER_PLAN.json：候选拓扑、设备租约/端口、队列、global batch几何、回退边界、现场短测和选择规则；不编造具体GPU UUID/峰值/吞吐。
- RESUME_PERFORMANCE.json、FRAMEWORK_ABLATION_ALIGNMENT.json。
- HANDOFF_SERVER_CODEX_ZH.md：师兄在8×H200从资产盘点到预检/smoke、baseline执行、恢复、汇总的完整复制命令；消融范围/动态设计/API授权未决项明确标注，独立工作不因此中止。
- LORA_RESUME_ZH.md：小卡旧Qwen LoRA运行独立补丁，不混入大卡full-SFT配置。
- 分开的upload_manifest_h200和upload_manifest_lora及SHA256，逐文件当前哈希/依赖闭包/目的地；不含数据、权重、缓存、凭据或旧runs证据。

收尾时确认快照生成期间源文件未变；复核最终manifest，不再引用已过时的17/40/67文件清单声称覆盖新改动。不要commit/push。完成所有已授权本地准备后再报告，真实站点缺口写清楚交给师兄执行。
