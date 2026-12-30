# 有界分步角色交互：真实服务器最小验收入口（Qwen3-4B 优先）

本手册对应 `scripts/ordinary/guided_role_acceptance.py` 与显式配置
`configs/ordinary/guided_acceptance.json`、`configs/ordinary/model_profiles.json`。
它在真实服务器上以**真实模型响应**运行 `guided-read-decide-v1` /
`guided-step-v3` 的最小角色验收；不重算 dev、不计算梯度、不训练、不跑完整搜索，
也不以脚本化 HTTP 或 fixture 冒充真实验收。

## 1. 范围、边界与复用

- 首个可执行验收 profile 是 `qwen3_4b`（`Qwen/Qwen3-4B`，revision
  `1cfa9a7208912126459214e8b04321603b3df60c`）。三个模型的显式配置都会校验：
  - `qwen3_4b`：family `qwen3`，`tool_parser=hermes`，请求携带
    `chat_template_kwargs={"enable_thinking":false}`，模板必须含
    `enable_thinking` 与工具调用标记，并验证 false/true 渲染存在差异。
  - `llama8b`：`meta-llama/Llama-3.1-8B-Instruct`，family `llama3`，
    `tool_parser=llama3_json`，native non-thinking，不发送 Qwen thinking 标志；
    模板不得含 `enable_thinking`。
  - `mistral7b`：`mistralai/Mistral-7B-Instruct-v0.3`，family `mistral`，
    `tool_parser=mistral`，native non-thinking，不发送 Qwen thinking 标志；
    模板须含 `[INST]`、`trim` 与工具调用标记，并识别 native assistant trim。
- 已修正的 Qwen 旧解析器冲突：`exp003_three_models.json`、
  `exp002_formal.json` 的 `model_registry`、`exp003_framework_lora_lab24.json`、
  `sources_next.json`、`framework_lab24.py` 默认值与 `framework_lora_lab24_probe.py`
  均已统一为 `hermes`；旧协议/旧运行目录中的历史记录不重写。`SmolSharedRoleClient`
  真实调用必须显式给出 `model_profile` 或 `model_family`（不再默认 `qwen3_5`）；
  `backend.py` 不再猜测 parser，`evaluation.py`/`site_builder.py`/
  `v3_production.py` 不再以 `qwen3_5` 填充缺失 family。
- 只使用执行现场已有的本地模型、tokenizer、工具实现、冻结开发集/池与冻结
  evidence；验收入口从现有服务器运行目录只读加载以下证据，并要求它们与当前
  live `ModelRef.model_hash` 一致：
  - 冻结 dev/ability 报告（`initial-dev-report.json` 或 artifacts 内 `ability_dev`）；
  - 冻结 flow、NICE 报告（含 `skill_conditioned_v1` per-skill 分数/覆盖）与
    `leval-report.json`；
  - 冻结 pool JSONL、父程序（`round-protocol-state.json` 或显式 `--program`）。
  缺失或不一致的证据明确 blocked，不编造零值或使用另一模型证据。
- 验收入口自启动唯一一个 vLLM 进程，仅绑定用户给定的**单个物理 GPU UUID**
  （`GUIDED_ACCEPT_GPU_UUID`，`GPU-...`）。父进程不初始化 CUDA；仅查询该 UUID
  的 NVML 设备/进程；仅终止自己启动的 PID/进程组；不终止、不扫描其他 GPU 上的进程。
  最终 vLLM 参数由显式 profile 生成并在启动前校验：`--dtype bfloat16`、
  `--tensor-parallel-size 1`、`--max-model-len 32768`、`--max-num-seqs 1`、
  `--gpu-memory-utilization 0.75`（Qwen；Llama/Mistral profile 为 0.90）、
  `--max-num-batched-tokens 2048`、`--enable-auto-tool-choice
  --tool-call-parser <profile parser>`、`--enable-chunked-prefill`，可选
  `--enable-lora --max-lora-rank 16 --lora-modules <role_id>=<adapter>`。
  子进程环境含离线标志、`TOKENIZERS_PARALLELISM=false`、单 UUID
  `CUDA_VISIBLE_DEVICES`，默认 `VLLM_USE_FLASHINFER_SAMPLER=0`（可显式覆盖并记录）。
- 所有真实请求经本进程 loopback `RecordingProxy` 透明转发到自有 vLLM；代理只记录
  原始请求/响应、状态、耗时、usage 与工具调用，**不生成、不改写任何模型响应**。
- 输出目录必须是不存在的新目录，且不得与旧运行/证据目录相同、为其父目录或子目录；
  写入旧运行目录的任何尝试都会阻断。

## 2. 上传文件与环境

上传清单见 `runs/guided-acceptance-delivery-*/upload-manifest.json`。核心新增/更新
运行文件：

```text
src/self_curate/experiments/ordinary/model_profiles.py
src/self_curate/experiments/ordinary/guided_acceptance_proxy.py
src/self_curate/experiments/ordinary/guided_acceptance_evidence.py
src/self_curate/experiments/ordinary/guided_role_acceptance.py
src/self_curate/agents/dispatch_budget.py
src/self_curate/agents/context.py
src/self_curate/agents/smol_client.py
src/self_curate/agents/stage_protocol.py
src/self_curate/preparation/ordinary_tokenization.py
src/self_curate/experiments/ordinary/framework_site_identity.py
scripts/ordinary/guided_role_acceptance.py
configs/ordinary/model_profiles.json
configs/ordinary/guided_acceptance.json
```

并同步前一版 strict-chain/guided 服务器最小并集及其他依赖；完整上传并集与 hash
以当次交付的 `upload-manifest.json` 为准，不要只传单个文件。

并同步前一轮 strict-chain/guided 服务器最小并集、`framework_dual4090.py` 等依赖、
prompts 目录与已修正的显式配置（见 manifest 的完整并集，不要只传单个文件）。
不需要上传 `runs/` 下的本地检查脚本或合成证据；不要上传凭据、数据或权重。

在服务器项目根目录激活现有环境（示例，按现场实际路径）：

```bash
cd "/data/fqzhou/self-curate qz"
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate rsi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

环境变量模板文件：`runs/guided-acceptance-delivery-*/env.template`。把占位值替换为
服务器既有真实资产/目录后导出（不要在 Git 或交付物中保存凭据）：

```bash
# 常见既有 lab24 资产位置示例，按实际修改
export GUIDED_ACCEPT_MODEL_PROFILE=qwen3_4b
export GUIDED_ACCEPT_MODEL_PATH="$MODEL_PATH"          # 例如 $PWD/lab24/assets/models/qwen3_4b
export GUIDED_ACCEPT_TOKENIZER="$TOKENIZER"            # 例如 $MODEL_PATH
export GUIDED_ACCEPT_POOL="$POOL"                      # 例如 $PWD/lab24/if-pool.jsonl
export GUIDED_ACCEPT_SOURCE_RUN="/path/to/existing/server/run"  # 只读冻结证据来源
export GUIDED_ACCEPT_OLD_RUNS="/path/to/other/old/run1;/path/to/old/run2" # 可选，分号分隔
export GUIDED_ACCEPT_GPU_UUID="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"  # 用户指定，单张空闲卡
export GUIDED_ACCEPT_PORT=8131                          # 本机空闲端口
export GUIDED_ACCEPT_OUTPUT="$PWD/guided-acceptance-$(date -u +%Y%m%dT%H%M%SZ)"
export GUIDED_ACCEPT_ROLE_MODEL_ID="lora-role"          # vLLM 服务模型/LoRA 模块名
export GUIDED_ACCEPT_BASE_MODEL_ID="qwen3_4b"           # 既有 bundle 使用的 ModelRef base id（如有不同请显式覆盖）
# 可选（既有证据位置非默认或使用已有 A0 adapter 时）：
# export GUIDED_ACCEPT_ADAPTER="$INITIAL_ADAPTER"
# export GUIDED_ACCEPT_ADAPTER_HASH="$INITIAL_ADAPTER_HASH"
# export GUIDED_ACCEPT_DEV_REPORT="/path/to/initial-dev-report.json"
# export GUIDED_ACCEPT_FLOW_DIR="/path/to/evidence/round-01/attempt-01/flow"
# export GUIDED_ACCEPT_NICE_REPORT="/path/to/nice-analysis.json"
# export GUIDED_ACCEPT_PROGRAM="/path/to/program.json"
# export GUIDED_ACCEPT_VLLM_USE_FLASHINFER_SAMPLER=0
```

GPU UUID 应从现场获授权且确认空闲的卡查询；不要把多卡 UUID 逗号拼接。验收入口
会再次检查端口空闲、该 UUID 无占用进程、空闲显存不少于 profile 要求，并只监控该 UUID。

## 3. 一条验收命令

```bash
python scripts/ordinary/guided_role_acceptance.py --config configs/ordinary/guided_acceptance.json
```

也可用 `--env-file <env.template>` 或在命令行显式覆盖路径/端口/UUID；命令行参数优先于
环境文件，环境变量优先于环境文件。命令不自动启动后续短测或训练。

退出码：`0` 仅当六个最小用例全部通过、只读旧状态哈希未变、冻结证据未变且服务清理
验证通过；`1` 验收失败或证据/清理未通过；`2` 预检/配置阻断；`3` 没有失败但存在
`not_exercised`（例如真实模型首次即给出合法 `inner_revision`，未自然触发纠错路径），
整体状态为 `incomplete_not_exercised`，不与通过或失败混同；`130` 用户中断
（`KeyboardInterrupt`），仍保留最终回执并清理自有服务。`max_model_requests` 在
**每次聊天完成 HTTP 派发前**原子预留并扣减，包含首请求、纠错重试、已发但超时/未知
usage 的结果；SDK 隐式重试已关闭。健康/模型列表/身份探针作为非模型请求单独计数与
记录，不消耗聊天派发预算，并受剩余全局/用例 deadline 约束。所有现场文件保存在
`$GUIDED_ACCEPT_OUTPUT/`：`preflight.json`、`old-runs-readonly.json`、
`frozen-evidence-summary.json`、`dispatch-budget.json`、
`service/launch-receipt.json`、`service/stop-receipt.json`、
`service/proxy/requests/*.json`、`cases/*/...`、`result.json`。失败同样保留现场，
不无限重试。

## 4. 六个最小真实模型用例

1. **READ exact call -> evidence -> DECIDE**：真实 `GuidedSteps` + `RoleRuntime` +
   `SmolSharedRoleClient` 在 `round_policy` 上先按计划精确 READ `skill_report`、再
   READ `pool_summary`（每次单一 native tool、named `tool_choice` 强制、
   `parallel_tool_calls=false`），校验冻结证据后进入 DECIDE，最终 `round_policy`
   通过既有 `validate_round_policy` 并原子 COMMIT。任何提前/错误工具调用由现有
   guided 校验器纠正/记录，不脚本化响应。
2. **合法补读算子参数**：在 `inner_revision` 的 DECIDE 状态，协调器按策略开放
   `operator_catalog` 补读并使用剩余预算；真实模型必须实际调用
   `operator_catalog`（合法 `operator_names`，预算 > 0），补读结果经验证后返回
   DECIDE 提交最终修订并通过 `validate_inner_revision`。未观察到补读则用例不通过。
3. **Leval 代表样本 -> `sample_path` -> per-skill feedback**：使用真实
   `LevalSession` + `LiveToolbox`/`EvidenceToolbox` + 冻结 flow/NICE/evidence；
   仅跳过 Leval 自带的 trace 预取一次，由 GuidedSteps 动态计划要求模型 READ
   `representative_samples` 再 READ `sample_path`（样本 ID 与请求精确绑定），随后
   验证交互报告及由代码确定性计算的 per-skill `skill_feedback`（冻结 findings、
   `skills_low_to_high`、scope hash）。
4. **一次错误纠正**：真实 `inner_revision` 不再要求模型故意遗漏格式必填项（与约束
   解码互斥）；模型正常提交当前 schema 合法答案。若自然触发真实校验拒绝（如 schema
   合法但业务内容违反父程序/引用契约），观察拒绝原因、在剩余预算内纠正后通过
   `validate_inner_revision` 并 COMMIT，记 `passed`；若首次即合法、未观察到任何校验
   拒绝，记 `not_exercised` 并整体返回 `incomplete_not_exercised`/退出码 3，不伪造
   模型错误、不篡改响应，也不把未演练路径报为失败或已覆盖。CPU 本地检查用明确标注
   的脚本化传输替身分别验证格式错误边界与 schema 合法/业务违法纠错，不替代真实
   模型判断。
5. **`no_trace` 权限**：真实 `LevalSession(allow_trace=false)` 只允许聚合
   `nice_validity`/`nice_distribution` 路径，不暴露/不调用 `sample_path`、
   `representative_samples` 等 trace 工具；检查全部实际请求体/工具 schema/报告无
   冻结样本 ID 与 trace 标记，`leval_trace` 标记 `disabled_by_variant`；额外直接调用
   `sample_path` 返回 `TRACE_DISABLED_BY_VARIANT` 且不增加工具调用。
6. **已完成步骤恢复**：对用例 1 的 COMMITTED guided state，创建新的
   RoleRuntime/SmolSharedRoleClient（同一独立验收输出根下的状态路径）再次进入；
   只读工具重放并逐项核对观察哈希后返回原始完整决策，状态文件字节不变，
   `guided_committed_recovery` 事件 `model_calls=0,tool_calls=0`，代理记录零新的
   `/v1/chat/completions` 请求且新增 token 为 0（允许 `/v1/models` 身份探针）。
   不改写、不迁移旧状态。

所有用例的输出/失败均保存原始 role wire、工具执行、HTTP 原始请求/响应、token
计数和墙钟时间；`result.json` 区分：
- `service_protocol_failure`：vLLM 非 200、传输/连接/超时、响应非 JSON 或不完整、
  usage 缺失/bool 冒充 int/不一致、强制 named `tool_choice`/`parallel_tool_calls=false`
  未被遵守、多工具或重复调用、坏参数 JSON 等；
- `output_format_failure`：缺字段、错 action/工具参数未满足声明 schema、数组被字符串化
  等输出格式问题；
- `policy_content_rejection`：引用未知/越界 finding、证据/技能/配额/程序/报告策略拒绝；
- `truncated_output`：`finish_reason=length` 即使 JSON 恰好完整也保留截断事实，不静默
  接受，按显式规则拒绝；
- `provider_content_filter`：服务端 `finish_reason=content_filter`；
- `budget_exhausted`：聊天派发数/墙钟 deadline 已耗尽，超限在 HTTP 发送前拒绝；
- `acceptance_evidence_failure`：代理原始 HTTP 记录写盘失败，真实响应仍原样返回客户端
  但证据不完整，不伪装成功记录；
- 另有 `coordinator_precondition_failure`（证据/配置前置条件）与 `timeout`。
请求数/总时间/单用例时间/每请求超时/步数/Leval 工具数均由
`configs/ordinary/guided_acceptance.json` 显式限制；实际每请求 timeout 取
`min(全局剩余, 用例剩余, 请求配置)`。`RecordingProxy` 对程序自有 loopback 显式绕过
环境代理，独立设置上游 deadline，在请求开始时原子分配唯一 `seq` 并分别保留开始/完成
顺序；客户端取消/停止时在途请求记 `usage_known=false`/成本 unknown，不伪造零值。
默认 `guided_acceptance.json` 固定为 `qwen3_4b` 配置；Llama/Mistral 需使用与各自
profile `serving`（如 `gpu_memory_utilization=0.90`）一致的配置副本，错配在配置加载
最早边界拒绝。

## 5. 只读旧运行与 `guided-step-v2` 兼容检查

每条验收命令在启动自有服务前只读扫描 `GUIDED_ACCEPT_SOURCE_RUN` 与
`GUIDED_ACCEPT_OLD_RUNS`：记录根目录 `v3-state.json` / `round-protocol-state.json`
兼容信息，统计 `roles/**/guided-state/**/*.json` 的 schema；发现旧
`guided-step-v2` 时仅复制到本次新验收根下做拒绝检查，当前 `guided-step-v3`
`GuidedSteps` 必须拒绝该副本（错误含 checkpoint/version），副本与原文件字节均不变。
整个验收前后比较旧运行目录文件树与只读证据哈希；任何变化即失败。禁止删除、迁移、
覆盖旧运行目录或旧状态。

## 6. 服务器待验证与本地边界

本地 CPU 定向检查（`runs/guided-exhaustive-contract-20261221-235123-e2fbea/` 的
`run_checks.py`/`results.json` 与 retained protocol check）覆盖三模型配置/launch/
tokenizer/renderer/请求/解析、真实 `RequestTemplateTokenizer`+完整模板含工具计数
（Qwen-family 已有本地 tokenizer 资产；Llama/Mistral 为本地合成 HF tokenizer 模板，
真实模板等价性仍未证明）、模板行为探针（拒绝仅标记/反转 thinking/缺 Mistral ID 配对）、
原子派发预算（0/1/N、并发、超时、未知 usage、纠错中拒绝、恢复零聊天派发）、代理绕过
环境代理/deadline/并发序号/写盘失败/在途停止、finish_reason 分层分类、schema 合法但
业务非法纠错与 `not_exercised`/退出码、site_builder/backend/evaluation/formal/framework
配置与入口传参、全部 12 个阶段真实 guided wire 快照及只读旧三轮/旧 v2 拒绝复核。
**不是**真实模型、真实三模型 tokenizer 资产、vLLM 或 GPU 验收。

真实服务器仍需实测：Qwen3-4B/Llama-3.1-8B-Instruct/Mistral-7B-Instruct-v0.3 的真实
权重与各自 tokenizer 模板（工具渲染、Mistral 9 位原生 ID/trim/调用返回配对、Qwen 非
思考方向的实际模板等价性）、vLLM named `tool_choice` 与
`parallel_tool_calls=false`、32K 上下文容量、单卡显存/NVML 归属与清理、实际 evidence
文件布局/模型哈希/仓库 revision 来源真实性、真实模型对 READ/DECIDE/补读/Leval/纠错/
no_trace/恢复的输出行为、官方 grader 与正式评分资产（本入口不运行 grader 或训练）。

## 2026-12-22 audit3 响应校验一致性与恢复/时限修复

- 验收入口与生产 `/v1/chat/completions` 路径现在共享 `src/self_curate/agents/response_validation.py` 的分类/校验规则：`RecordingProxy` 继续按原样记录并分类每个上游响应，`SmolSharedRoleClient.send_once` 在把 SDK 原始响应交给 Smol/引导工具前应用同一规则；`guided_role_acceptance.classify_failure` 识别 `provider_response_rejected` 与 `ProviderResponseRejected`。三配置×READ/DECIDE 的合法、length、content_filter、多 choice、非法 usage、不同 index 冲突 content 双 choice 均在合成本地 HTTP 下验证：异常单次 1 HTTP、0 角色工具调用、无 COMMITTED 状态，代理与生产分类字段一致；合法响应成功提交且状态收据 `response_sha256` 等于代理原始响应 hash，新进程恢复零新增 HTTP。
- 验收 `classify_response_payload` 区分截断 `truncated_output`、内容过滤 `provider_content_filter`、协议错误 `service_protocol_failure`/`output_format_failure`；非法 usage 结算 `completed_unknown_usage`/usage_known=false 与 API unknown，不伪造零值；真实派发费用保留。异常不会触发工具执行或 COMMITTED 写入，拒绝事件/代理记录保留；业务非法最终答案的原有有界纠错仍只提交新合法响应。
- `DispatchBudget` 与 `send_once` 的日志窗口修复：先写 dispatch 事件再 `mark_dispatched`（在真实发送时重算 deadline），超时/日志异常取消未派发预留并释放可选 API 预算预留；发送后超时只记一次 timeout/unknown。`guided_role_acceptance.zero_dispatch_recovery_gate` 将已完成步骤恢复门禁改为仅墙钟约束：请求数恰好耗尽但墙钟充足且前置决策完成时必须零新派发恢复；真实墙钟超时仍 timeout 阻断。
- `after_training.measured` 必须精确复制工作包 `deterministic_comparison` 的 `common_task_count`、`training_count`、`output_failure_count`、`task_flips`；缺字段、错误计数、额外/越权字段在阶段校验与生产 `_after_training_review` 均拒绝；报告始终以代码派生 comparison 为事实，保留模型 `raw_review` 作为意见。旧缺校验合同 guided 检查点、曾误提交 audit3 状态一律只读拒绝，不迁移/改写；旧保存 after_training 报告只读返回。合成本地证据根 `runs/audit3-fix-20261222-131642-f44202/`，真实模型/模板/GPU/vLLM/grader 仍为服务器未验边界。

## 2026-12-22 audit3 独立接受事件校验与输出格式有界纠错

- 已提交 guided 状态恢复现在对照独立持久 `events.jsonl` 实际派发/接受事件核对 request/response/dispatch 链与最终决策，而不能只信状态内自校验收据；旧 `runs/audit3-independent-1222` 三个 profile 的合法原始状态可零请求恢复，篡改 `request_id`/`response_sha256` 并重算状态 hash 的副本均拒绝（0 HTTP/0 工具），普通未重算 hash 损坏单列为 hash 完整性失败。合法无代理/无 dispatch_budget 入口与全新进程恢复继续支持。
- 小模型输出纠错：唯一指定/允许工具的参数缺必填字段或类型错误（外层协议与工具名/数量均合法）时，阶段现有预算内触发一次定向纠错请求；纠错包含字段路径、预期类型、实际值与当前 allowed_actions，不放宽 schema、不自动填策略、不重跑已完成 READ、不嵌套重试，坏响应保留拒绝事件和真实 token/派发成本，最终提交仅绑定新合法响应。错误 forced tool、提前 final、多个调用、截断、content_filter 仍直接拒绝且不执行错误工具。
- 验收入口代理与 `_finalize_case` 完整保留首错 `response_classification.ok=false` 记录，并新增 recovered/fatal/initial/final 分类字段；仅可恢复 schema 首错且随后有合法终态时保留最终通过并显式标记 `recovered_after_observed_schema_rejection`；致命首错或连续错误仍失败。三模型实际 guided wire 复核 `final_answer.answer` 为 object、`skill_report.request` 为 string；证据见 `runs/audit3-independent-fix-20261222-141115-e79bf5/`。真实模型输出能力/模板/GPU/vLLM/grader 仍未验证。

## 2026-12-22 全链路复核：验收事件链与训练消费证据

- guided 恢复的独立事件校验新增同文件严格顺序（dispatch < response < provider_response_validated < decision_complete）、冲突重复和全字段绑定拒绝；三配置的逆序、重复、缺失、请求/哈希错绑均零 HTTP 拒绝，旧无 `identity` 的 decision 记录兼容，合法零 HTTP 恢复保留。
- 训练消费证据 `training-consumption-v1` 由训练器/加载器实际 epoch/rank 访问产生，绑定规范 `training_order`、batch_id/manifest hash、成本与模型身份；`outer_train` 不再覆盖训练器返回的顺序，`V3Runner` 首次运行与 `trained_pending_evaluation`/已提交阶段恢复均在验收和发布前校验，允许合法 shuffle/rank 分区/惰性 padding，拒绝空、缺失、重复、换 ID、同集合不同顺序、错 batch、篡改访问/成本/模型。配置 profile 校验兼容生成 bundle 的 `config.model` 运行时键 + `config.model_metadata` 显式元数据。合成证据见 `runs/rfc-a8ec9a/`；真实模型能力与服务器训练/评测仍单独验收。

## 2026-12-22 knowledge_forms_v1 验收入口扩展

- `guided_acceptance_evidence.load_acceptance_config` 支持 v2 配置（`ordinary-guided-role-acceptance-config-v2`，协议 `guided-knowledge-forms-v1`、schema `guided-form-step-v1`、`knowledge_forms_version=knowledge_forms_v1`、资源 sha256 校验）；旧 v1 配置语义不变。
- `guided_role_acceptance._make_runtime` 改为调用共享 `agents/ordinary.build_runtime` 构造器并传入显式 `guided_forms` 块（domain 来自 `GUIDED_ACCEPT_DOMAIN`/override，默认 `if`）；`_make_toolbox` 为冻结证据提供诚实的 all-missing 分布摘要绑定（不推理、不伪造分位数），case1/2/4/6 适配新协议子步、状态目录 `form-state`、摘要 READ 与恢复；`configs/ordinary/guided_acceptance_knowledge_forms.json` 启用三 profile。真实服务器仍需自有单 GPU vLLM、真实模型/tokenizer/冻结证据；本地 CPU 脚本化验收见 `runs/tg1222/`，不替代真实模型验收。
