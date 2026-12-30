> 2026-12-29 后续准备任务以 [DS EXP002 / 8×H200 handoff](HANDOFF_DS_EXP002_H200_20261229_ZH.md) 为准。下文 Go 统一 API、旧标签及未验收资产描述属于历史记录，不作为新的正式执行授权。

# 实验二服务器 Codex 交接 2026-12-28

权威意图清单 configs/ordinary/exp002_20261228_plan.json。本次用户授权优先于旧模板待审批状态。意图清单不是legacy formal可执行schema，站点Codex须装配现有正式入口并通过校验，不能直接作为正式配置加载。

三模型 Qwen3-4B、Llama-3.1-8B-Instruct、Mistral-7B-Instruct-v0.3，源revision沿用本站实验一。LR只用5e-6。Coding OpenCodeInstruct选10%、1 epoch；Math旧NuminaMath-1.5选10%、2 epochs；IF UltraIF选10%、1 epoch。其他参数逐模型继承实验一有效配置，包括batch、累积、WD、max length、seed、训练方式与评测协议。不要继承实验室LoRA smoke配方。10%基数为冻结准入训练池，显式记录取整、开发集持出及排除规则。

先执行基线 length、superfiltering、less、nice、gip_sc、uds、autoselection_k，核对本站方法注册和上游锁，禁止替代算法冒名。Random/Full用户确认均已完成，验证并引用回执不重跑。ClaudeCode暂不跑。然后模块消融，模型与数据集待用户指定，不自行决定。之后当前完整框架三模型乘三领域9组合。最后数据价值动态实验等待详细设计，保留checkpoint与资产。

内层冻结参考模型，NICE不做optimizer step。训练消费历史最佳已评估manifest和原始训练顺序。框架总配额10%沿现有正式三轮合同分配，不能变成每轮10%。跨轮曝光不重复。每个任务独立配置哈希、依赖、资源UUID/端口、输出目录与状态，失败只恢复未完成工作。所有拒绝、成本和不确定操作保留。模型改变后评分Adam必须绑定新模型，禁止复用M0替代M1/M2。

先盘点本站新实验一的最终数据池、源锁、各模型有效配置、tokenizer/template、dev报告、标签、Random/Full回执、benchmark与grader，生成资产矩阵。身份完整相同的资产复用，不因换路径重算；跨模型缓存禁止。先CPU计划和恢复检查，再小GPU贯通，之后执行已确定基线。基准测试不能进入选择或教师上下文。正式模型节点依站点协议评估，M1/M2/M3注明候选/接受/拒绝身份，不按测试分数选权重。

请师兄只读导出新Coding/IF最终完整准入池索引，不是Random10%子集、不重抽。每域pool-index.jsonl.gz含id/content_hash/source（完整repo/revision/split）及原始shard/row定位，另附manifest、抽样/排除统计、文件SHA256、哈希算法与适配器源码。推荐同时提供canonical-records.jsonl.gz，含同顺序id/content_hash/source/messages完整对话与最终监督答案。仅导出ID时实验室须用同版适配器从相同快照重建并验证池哈希。复制声明的content_hash不代表重建验证。排除heldout/benchmark。

收到标签后检查taxonomy版本、池身份、逐ID内容哈希和source、完整覆盖与重复，needs_review和空标签保留不伪造，不按行位置拼接。Math旧标签43125条可按身份复用，522条无映射、概率缺失须报告，不能改用OpenMath九类。

交付命令、计划、资产复用证据、逐节点结果/成本与失败索引。baseline完成后报告并等待消融范围。保留已接受模型、优化器和评分资产供后续动态实验选择，不擅自开展待定实验。

 
## 2026-12-29 AutoSelection controller 与 SAE 资产补充

本次用户指定 controller 使用 OpenCode Go，不使用旧模板的 DeepSeek 直连配置。正式物化配置 methods.autoselection_k.controller_base_url 设置为 https://opencode.ai/inference/go/openai/v1，controller_model_id 设置为 deepseek-v4.1-flash。OPENAI_API_KEY 在任务环境中取 OPENCODE_API_KEY，禁止写进计划或日志。Action/Feedback/Selection 三个官方代理必须都通过 BudgetedLLMClient 和同一个预算账本，不能只接备用 openai_controller 而漏掉正式 build_agents 路径。已在预算客户端为此端点加入稳定 x-opencode-session、User-Agent 和 thinking disabled。保留既有调用、token和费用上限；返回 usage/model 和未知请求照实结算，不把Go订阅额度当成美元现金扣费。本站先用一个最小真实controller请求确认服务能力，现阶段未调用真实API验收。

历史已找到的Qwen SAE为 https://huggingface.co/gzxiong/sae-qwen3-4b ，出处见 docs/BASELINE_SHORT_TEST_ZH.md，历史指定 layers.22。2026-12-29读取仓库主页可访问，但README为空，尚不能从主页确认具体权重文件、revision及hook契约。资产准备时查询真实文件列表并锁定commit，记录权重SHA256、模型revision、训练基座/指令版身份、层编号、hook位置、输入维度、字典维度、激活归一化与top-k语义，并运行最小提取验收。下载应由执行站资产准备流程完成，本轮未下载权重。

禁止把这份Qwen SAE用于Llama或Mistral。两者匹配SAE尚未在本次核对中确认，需要继续查历史和发布来源。找不到兼容资产时单列相关算子不可用，不能用hidden-state cosine或零向量冒充MONA，也不能静默把缩减算子版本当作完整AutoSelection。SAE依赖问题仅阻止受影响组合，不阻断无关baseline。

 
## 已补充的 Llama / Mistral SAE 候选与消融核对
Llama-3.1-8B-Instruct 首选候选 https://huggingface.co/Goodfire/Llama-3.1-8B-Instruct-SAE-l19 ，发布卡明确针对Instruct第19层，L0约91，且移除了部分特征，需要在方法差异里记录。另一候选 https://huggingface.co/andyrdt/saes-llama-3.1-8b-instruct 提供BatchTopK不同层与k值。不得把Base版Llama-Scope直接当作匹配Instruct的验收结果。
Mistral候选 https://huggingface.co/lmxxf/mistral-7b-v03-sae-layer22 ，配置 https://huggingface.co/lmxxf/mistral-7b-v03-sae-layer22/blob/main/cfg.json 明确model_name为mistralai/Mistral-7B-Instruct-v0.3，hook blocks.22.hook_resid_post，d_in4096，d_sae16384，JumpReLU，normalize_activations expected_average_only_in。缺完整模型卡，训练revision和真实性仍需站点核验。v0.1的公开Mistral SAE不可冒充v0.3。
以上都仅锁定候选来源，未下载或GPU验收；资产准备需核查commit、权重SHA256、官方加载方式、规范化、非空稀疏输出、池覆盖与缓存完整身份。不同SAE架构不能强行套相同top-k。
源码检查表明exp002_ablation.execute通过exp002_entry.build_bundle(mode=v3)进入生产链路，exp002_formal调用该消融入口。共用代码不证明实际配置一致，正式计划必须对照框架测试逐项审计guided_forms开关/资源哈希、轮次配额、模型、评分Adam、特征scope、no_trace权限及恢复设置。
本次扩大已测量候选后Lopt模型纠错耗尽的容错范围，从单一NOOP改成该类型的明确LoptRevisionBlocked.reason；记录停止标记后结束剩余搜索，仍用历史最佳真实已评价manifest训练。其他身份/证据/资源失败不吞掉。该策略是结束剩余搜索，尚不是退回动作重选；恢复与正式消融端到端验收仍待完成。
