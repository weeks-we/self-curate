# EXP002 三模型 agent、Length 与 SAE 核查

2026-12-29。静态代码与公开仓库核查；未下载权重、未执行 GPU 或真实模型请求。

## Length

用户确定各目标模型使用自己的 tokenizer。每模型、每领域独立统计 answer_tokens 并降序选取，ID 打破平局；禁止跨模型直接复用选集。现有 exp002_formal.SELECTION_SCOPES['length']='model' 已分离选集键。两份新正式配置增加 length_selection_policy 明确这一决定；该字段是声明，不代替真实 tokenization 校验。准备站必须提供每模型 tokenizer/template/hash 对应的长度，不能只凭 manifest 有 answer_tokens 字段就认定与目标模型匹配。当前 _method_blockers 的存在性检查不构成此身份验收。

## 三模型作为共享角色

此处指 Qwen/Llama/Mistral 分别运行本模型的 Lopt/Lexec/Leval，不是把三个模型的共享角色都换成外部 DS。AutoSelection 外部 API controller 是另一条路径。

已有 configs/ordinary/model_profiles.json、原生工具 ID 转换和 smol_client family 分流：Qwen hermes 并关闭 thinking；Llama llama3_json；Mistral mistral。逐步 knowledge_forms 使用同一语义合同；模型输出只填写内容，字段解释、证据和历史由系统组织。真实模型的正确率不能由合成回环证明。

补充代码：guided 模型不再缺省回退 Qwen；非 guided 的非 Qwen 缺省配置显式拒绝；materialization 对 hf/revision/family 与目标 registry 逐项核对。不会修补或覆盖既有已完成 bundle。

站点三模型必须各自执行以下检查并保存原始请求/响应和版本：

- 锁定 vLLM、tokenizer、实际服务模板与工具 parser；Llama 应核验对应 JSON 工具模板。
- 每步单个工具调用、工具结果回填、final_answer；Llama 数组不能被字符串代替，Mistral 原生短工具 ID 必须唯一且请求/结果一一对应。
- 正常填写、缺字段、枚举错误、旧值 NOOP、超长工具结果、截断、超时；有限纠错后保留原因及成本。搜索策略失败只有存在已评估可行候选时才复用历史最佳；不能吞掉身份/资产错误。
- 实际模板预算计数；服务端降 context 后同步本地预算；禁止把 Qwen 的 thinking kwargs 发给其他模型。
- 本轮历史摘要和之前失败禁区传给对应角色；按模型/轮次/程序/卡片 schema 隔离恢复身份；新进程恢复不重复评价/训练。
- 三轮 CPU 合同回归与每模型服务器 smoke 分开验收，不能只报告编译成功。

framework_dual4090.py 当前是明确冻结的 Qwen 实验室启动器，只接受 hermes。它不是三模型通用启动入口，不删除其身份约束来伪装支持 Llama/Mistral。后者需使用对应正式站点配置/服务启动并通过上述检查。

vLLM 依据：https://docs.vllm.ai/en/latest/features/tool_calling/ 。官方指出 Llama3 不支持并行工具调用且可能把数组生成为字符串；Mistral7B 并行调用能力有限，HF 模板还需核验短 ID 与服务模板兼容性。

## SAE 公开内容核查

| 模型 | 锁定仓库与文件 | 本次结论 |
|---|---|---|
| Qwen3-4B | https://huggingface.co/gzxiong/sae-qwen3-4b/tree/8dafc417af1938d98a6ec79826d0ea0953300a8c/layers.22 ，cfg.json、sae.safetensors | main 文件树可访问，单层约1.68GB；只准备 layer22，不下载约60.4GB全仓。README 空，hook/归一化/基座训练 revision 仍缺公开证明，配置中的 base_revision 是目标绑定要求而非作者训练声明。 |
| Llama3.1-8B-Instruct | https://huggingface.co/Goodfire/Llama-3.1-8B-Instruct-SAE-l19/tree/f6775a221e47b44233af4bac2c7b65189265519a ，Llama-3.1-8B-Instruct-SAE-l19.pth | main 文件树可访问，约2.15GB；模型卡明确对应 Instruct layer19，L0约91并移除部分特征。config.yaml 是 wandb 元数据，不是完整加载配置；需核对作者 notebook、权重 key/shape、实际稀疏架构与归一化。不能把经验 L0=91 设成固定 top_k。 |
| Mistral7B-Instruct-v0.3 | https://huggingface.co/lmxxf/mistral-7b-v03-sae-layer22/tree/4de8e6dfab93b7495e49989565d31659cc4c23e6 ，cfg.json、sae_weights.safetensors | main 文件树可访问，约537MB。cfg 明确 Instruct-v0.3、blocks.22.hook_resid_post、d_in4096、d_sae16384、JumpReLU、expected_average_only_in、prepend_bos=true、center_writing_weights=false；无模型卡，作者说明/许可仍需核验。 |

文件树存在不等于权重已验收。本次没有下载大文件或证明锁定 commit 下所有对象可下载。站点只下载指定文件，重算 SHA256，核对 loader/hook/输入归一化/BOS/token mask，以少量真实样本验证 encode/decode、有限值和非空稀疏输出，再生产 MONA。不同 SAE 使用不同加载器；不得一律套 TopK 或共用 feature index。保留 producer receipt，真实特征回执齐备前不能宣称完整 AutoSelection 已就绪。

历史 baseline-review29 报告与上传清单在本次配置/代码修改后只代表旧快照；不能继续拿旧清单哈希宣称覆盖新文件，需要正式交付前重建清单并重新回归。

## 2026-12-29 本轮落地实现与本地验收（CPU/loopback/合成夹具）

本轮已把上述核查落成代码、配置、闸门与证据，全部在 `runs/model-adaptation-review29/`（旧 `runs/baseline-review29/` 只读保留）：

- Length 端到端身份：新增 `baselines/length_identity.py`（`length-asset-v1` / `length-binding-v1`，绑定 model key、HF model_id、revision、family、field、tokenizer_files 哈希、tokenizer_hash、template_hash、pool_sha256/ids_sha256/content_hash、逐行 sample_id/content_hash/row_sha256/answer_tokens 与 rows_sha256）。Length CLI 必须显式 `--length-asset`；缺资产仅阻断对应模型组合，跨模型/篡改/字符长度字段/顺序错误拒绝；synthetic 资产仅用于合成夹具，正式禁止。Formal job 绑定长度身份，selection key 纳入 `length_identity_hash`，写入 `length-consumption.json`，训练强制校验 `training_order` 与 `training_consumption`；独立新进程恢复不重复训练/已完成 benchmark，篡改 state 零工作拒绝。三目标模型在合成 tokenizer 夹具上产生不同排序，仅验证合同，不替代真实 tokenizer。
- 三模型 agent：新配置 `exp002_agent_{qwen3_4b,llama8b,mistral7b}.json`、`guided_acceptance_knowledge_forms_{...}.json` 与新 `exp003_knowledge_forms_qwen3_4b_lora_dual4090_20261229.json`；旧配置未覆盖。`framework_three_model.py` 提供逐模型正式启动计划/bundle route 校验（仅显式 `execute=True` 才启动），`framework_dual4090` 保持 Qwen-only 身份门禁。SmolClient 无 Qwen 静默回退、非 Qwen 不发 thinking kwargs、有工具时无条件 `parallel_tool_calls=False`；Mistral 9 字符原生工具 ID 唯一性与调用-结果引用配对、拒绝未完成/未知结果/数组 arguments/多模态；纠错提示给出具体禁止值、合法/必填字段、可修改范围与不可变项；恢复身份含 model_profile/model_family 与卡片 schema。均为本地 fake tokenizer/MockBackend/loopback 证据，真实 vLLM/Llama JSON 数组行为/Mistral 原生 ID 仍待站点验收。
- 框架与消融：修复消融外层轮次沿用数据集子集 epoch（Math=2）导致与框架 1 epoch 不一致的问题；消融训练/round_epochs 统一取 `framework_epochs_per_round`（默认 1），静态 baseline SFT 仍按数据集 1/2/1。合成三领域 plan 显示 12 个消融 job 的模型/池/配额/训练参数/角色协议/历史管理/评测一致，仅 variant 开关不同；最终 benchmark 对 selection 与角色上下文不可见。消融/动态范围仍 deferred，正式配置 `ablation_variants=[]`，未声称已对齐或启动。
- API 分离：`configs/ordinary/api_services.json` 独立承载 provider/terms/用途确认/执行站配置；OpenCode Go 保留为未批准候选（`approved_for_use=false`），记录最新客服说明（429 共享请求速率、面向编程代理非脚本批量标注、训练/蒸馏另有条款）。Formal/baseline 模板移除 active provider endpoint/model，引用 policy；未知 profile 无自动切换；未批准用途在目录/HTTP 前硬阻断。预算账本独立；loopback 复验 429 Retry-After、稳定 session、`thinking: disabled`、截断计费与账本记录。没有真实付费/供应商调用。
- SAE：`sae_asset_matrix.json` 与正式配置 `sae_assets` 元数据逐项区分链接历史观测、配置匹配、真实加载、真实特征验收；三模型权重 SHA-256 均未锁定且本轮本地网络复核失败（timeout），未下载权重。Mistral 明确 JumpReLU、无固定 top_k、`expected_average_only_in`、`prepend_bos=true`、`center_writing_weights=false`；Llama 的 L0≈91 是经验值不是固定 top_k，config.yaml 是 wandb 元数据，移除部分特征需在结果披露；禁止跨模型/revision/layer/hash 替换及 Mistral 套 TopK loader。合成合同检查通过，真实加载/特征验收待站点。
- 机器结果：`REPORT_ZH.md`、`results.json`（分 static/CPU 合同/真实站点待验收）、`model_agent_matrix.json`、`sae_asset_matrix.json`、`framework_ablation_alignment.json`、`independent_results.json`（独立读取原始产物 7 组核验）、给执行站 Codex 的资产准备/验收 handoff、重建的最小上传清单与 SHA-256。上一轮 `runs/baseline-review29/upload_manifest.json` 不再适用于本研究修改后的文件，仅其自身证据目录文件经独立核验未变。
