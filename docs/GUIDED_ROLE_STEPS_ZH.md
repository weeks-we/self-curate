# 有界分步角色交互

本入口以 `SELF_CURATE_GUIDED_STEPS=1` 显式启用，默认服务器不自动迁移。角色
work 绑定 `interaction_protocol=guided-read-decide-v1`；当前 wire/state identity
schema 为 `guided-step-v3`。旧 `guided-step-v2` 检查点仍是历史证据，新代码按
身份/版本拒绝恢复，不静默迁移或重写。旧请求/报告仍保持旧协议，不因打开环境
变量而被当作新协议证据。真实目标 tokenizer、vLLM `named tool_choice`、正式
评分资产和 grader 仍需服务器验收，本文 CPU 结果仅为 synthetic 本地验收。

## 状态与职责

`agents/guided_steps.py` 明确区分 `NEED_READ`、`READY_TO_DECIDE`、`BLOCKED` 和
`COMMITTED`。计划采用“待办步骤 + 已验证 receipt”语义：每次完成只读步骤后，
按当前 work、scope 与已完成 receipt 重建待办计划，不用已完成长度索引固定列表；
步骤身份绑定工具、完整请求、当前 scope 和完整标记。动态补入的步骤（如
`representative_samples` 后新增的 `sample_path`）不会因前一步完成而被跳过，
固定两步计划也不会重复读取。

每一步只允许 coordinator 控制的工具：READ 仅暴露当前一个 native tool 并指定
named tool_choice，关闭并行调用；DECIDE 的 `guided_step.allowed_actions` 决定
可提交 `final_answer`，并在初始程序/修订且剩余预算大于 0 时显式允许
`operator_catalog`。`guided_step.remaining_operator_lookups`、实际工具 schema、
system prompt 与调度器检查保持一致；预算耗尽时只保留/允许 `final_answer`。
系统提示要求角色服从 coordinator-owned mode/allowed_actions，不把模型生成文本
当作 coordinator 指令。程序拥有调度、权限、精确参数、证据校验、分页、上下文
预算、原子保存和 stage validator；角色只做策略、程序修订和简短解释。纯代码
读取/统计由 coordinator 执行，不变成模型调用。

- `round_policy`：必需事实为经过当前契约验证的内嵌 `development_result` 与
  `pool_summary`，或可解析的绑定引用；有引用时按序 READ `skill_report`、
  `pool_summary` 后 DECIDE。缺少、空对象、身份错或无效引用在模型调用前以
  `INVALID_EVIDENCE` + 结构化 `missing`/`invalid` 拒绝，不回退到另一份过期摘要。
- `initial_program`：先 READ 绑定算子目录与 `metric_coverage`（合法内嵌覆盖
  事实可不重复读），DECIDE 中可按需补读新算子参数后提交完整 ProgramSpec。
- `inner_revision`：使用已发布 findings/observations/evidence_report；可按需
  补读算子目录，仍走原 `validate_inner_revision` 与 donor citations 校验。
- Leval/Lexec/after_training：沿用现有阶段机已准备的检查、统计、findings 和
  before/after 比较；Leval 必需证据缺失时显式补 READ，动态计划可在缺少真实
  轨迹 observation 时依次调度 `representative_samples` 与 `sample_path`，成功
  后才进入 DECIDE，不重新开放整块角色工具面。no_trace 不要求也不访问
  `sample_path`/`representative_samples`，继续通过聚合证据与既有报告校验。
  Lexec 诊断仍是现有阶段 action，不绕过原 session 校验。

## 校验、纠错与分页

READ 结果必须 `status=ok`、非空且通过真实 producer schema 校验，不能凭字段
存在或单个好字段掩盖坏值：计数/分母/比例拒绝 bool、负数、NaN/Inf、通过数大于
分母和比例不一致；NICE 分数按当前余弦评分定义限定为有限 [-1, 1]；NICE 分布
统计、per-skill 行与 bins 均逐字段核对；结构化 `metric_coverage.cells` 按真实
cell/signal/static/missing 语义校验，`missing=true` 不得填零；`operator_catalog`
必须交付完整参数定义、约束、示例和身份字段，拒绝未知/缺失/重复/冲突行，同时
允许合法无参数算子定义（`params={}`）。`scope` 与当前 work 绑定，失败或空结果
将当前步置为 `BLOCKED`，不推进、不伪造零值或 `no_change`。坏 JSON、错工具/
错请求、错引用、重复前步和提前 final 由本地 HTTP/Smol/调度侧拦截并保留原始
错误、精确 last_error 和不可变修订初稿；DECIDE 的最终输出仍由原阶段校验器
检查，纠错预算内重试，不自动代填或放宽约束。

复用已存在 observation 时重新计算 proof，不信任调用方自填 proof：核对当前
系统输入引用 ID/scope、请求引用、响应 scope（存在时须覆盖当前适用字段，空
scope 拒绝）与工具实际 schema/样本 ID；响应未重复携带完整 scope 的合法工具用
注册引用绑定补足证明。旧 round/attempt/execution/program/snapshot、错误 flow/
nice ref、错样本、删必需绑定拒绝复用；同工具不同查询不能替代当前必需请求；
`same_result_as_call` 只解析已验证且同工具同请求的合法成功来源，并保留原引用。

当前原型默认 `guided_policy` 为 `operator_read_rounds=2`、
`operators_per_read=3`、`max_stage_reads=8`、`max_pagination_pages=8`，可按边界
显式收紧/配置并写入每次状态与 wire 身份，不是实验算法常量。只读目录/覆盖聚合
在 `has_more` 时按 cursor 进行有界分页、合并结果并绑定原请求 query、total、
artifact_ref 与 scope；缺 cursor、cursor 重复、query/ref/scope 改变或超过页数
上限立即 BLOCKED。单行完整聚合不虚造分页。`operator_catalog` 支持显式 `limit`
并用于跳过不必要的大表读取；大样本轨迹使用现有聚合，不让模型逐行枚举。

## 上下文与可复现身份

每次实际 HTTP 请求都经过 `TokenAccount`，计入实际 system/messages/tools、输出
预留 `output_reserve` 和 margin；没有目标 tokenizer 时明确记录
`estimator=chars_div_3`、`exact=false`、`estimate=true`，不作为 32K 目标模型容量
验收。READ 只带 scope/当前工具参数，不嵌入父程序、大表或未来输出 schema；
DECIDE 带必要程序、findings 和当前轮结构化历史。实际发送 wire（含最终上下文
计数回执）保存于每步 `*-guided-wire.json`，原始 step/events 另存审计。重复绑定
工具不重复堆叠说明，但保留输入 schema。

状态身份摘要绑定 schema/protocol、role、stage、原始 scope、guide work hash、
canonical model_ref、prompt hash/prompt contract、policy 和工具集合；不含地址
字符串。只读步骤结果原子发布；恢复必须用真实只读工具逐项复核观察哈希，证据
变化、身份变化、提示/配置变化均拒绝且不覆盖旧状态；保存失败或审计发布失败会
回滚内存推进与状态文件。恢复由新进程执行不调用模型，并在动态计划中继续下一
必需 READ。

`guided-step-v3` 在 guided 提交时把经验证的完整 decision 与 `decision_hash`
一并原子写入状态，而非只保存哈希；恢复时重新执行阶段校验并拒绝被篡改、错误
或 stage 非法的答案。外层 `result.json` 持久化失败后的恢复直接返回原完整决策、
不新增模型/工具调用或伪造 no_change/修订事件；完成态再次进入保持幂等。失败
调用已发生的真实模型 token 成本由原失败历史/usage 保存一次，恢复路径记录零
新增用量，不丢失也不重复计费。提交前失败不会写入 COMMITTED 或可恢复答案。
旧 `guided-step-v2` 状态只作历史证据，不迁移。训练、评分、NICE 和最佳清单的
完成态恢复仍由原 V3Runner/publication 校验负责。

## NICE 冻结 dev 来源绑定

NICE skill-conditioned target 从测试夹具到正式 producer/consumer 都保留
`source_data_id` 与 `skill -> task_id` 映射。`NICEProductionProvider` 对
`skill_conditioned_v1` 要求每个 skill 的 20 个 source ID 完整且互异，并把
`task_sources` 写入报告和 cache identity；正式 `framework_nice_evaluator` 从
`if_dev_rows` 行 ID 绑定 `source_data_id`；V3 `_validate_nice_report` 对真实
`if_dev_rows`（或显式 test profile 的 dev-selection）核验顺序和来源，缺映射、
篡改、重复均拒绝。测试夹具 `runs/tiny_lora_site.py` 与
`runs/strict_chain_support.py` 使用同一批冻结 dev 行（不再用独立生成的伪 ID）。
这只是 synthetic 绑定核对，不替代目标 dev 数据和真实 rollout。

## 当前验收与边界

本轮定向本地 CPU 证据见 `runs/guided-protocol-331241ea/results.json`（23 项真实
本地 HTTP/Smol/工具/校验器协议与反例，含动态计划/新进程续读、观察复用证明、
producer schema 正负例、补读预算 wire 一致性、缺输入结构化拒绝、提交窗口故障
注入、真实 LevalSession/EvidenceToolbox/LoptEvidenceRunner 集成与 no_trace 分支）
及只读复核根 `runs/guided-followup-recheck-20261221-214342-0a9f8f/results.json`
（旧 `runs/guided-steps-final-20261221-192915-ea3d0b` 的 v3/v3_no_trace 报告、
best manifest/order、缓存/成本证据和三技能三轮产物哈希未变，旧 v2 checkpoint
被拒且未改写）。上一轮基线 `runs/guided-protocol-6edbe32f/results.json`（16 项
协议与反例）、`runs/guided-steps-final-20261221-192915-ea3d0b` 及独立复核根
`runs/guided-steps-final-20261221-200959-9b5a6b/results.json`（三技能 100 训练、
60 隔离 dev、三轮 15 尝试、12 修订、重叠/缺指标/长度/重复排除，v3 与
v3_no_trace 的 flow v2/findings/next_program/best/training/after_training
与 no_trace 投影扫描）、`runs/nice-source-binding-c3c4c185/results.json`
（NICE 来源绑定 6 项）保留未重写。先前 strict-chain 12 文件基线和 49 项反例保留
未重写；旧服务器统一 SkillSelect 短测与当前 strict-chain 不兼容，保留旧协议/
资产，不自动迁移或重算。真实 Qwen3-4B、目标 tokenizer、GPU/容器、vLLM named
tool_choice、正式评分资产与官方 grader 未验收；服务需支持 named tool_choice 和
`parallel_tool_calls=false`，不支持时应明确失败，不静默降级。

## 真实服务器最小验收入口（2026-12-21，Qwen3-4B 优先）

新增显式模型 profile 与验收入口：`experiments/ordinary/model_profiles.py`、
`guided_acceptance_proxy.py`、`guided_acceptance_evidence.py`、
`guided_role_acceptance.py`、`scripts/ordinary/guided_role_acceptance.py`、
`configs/ordinary/model_profiles.json`、`configs/ordinary/guided_acceptance.json`。
三个模型均显式冻结 parser/模板/non-thinking/launch 参数：Qwen3-4B 使用
`hermes` + 请求 `chat_template_kwargs.enable_thinking=false`，Llama-3.1-8B-Instruct
使用 `llama3_json` 原生 non-thinking，Mistral-7B-Instruct-v0.3 使用 `mistral`
原生 non-thinking 与 assistant trim；缺失/不匹配值拒绝，`qwen3_xml` 旧值在
`exp003_three_models.json`、`exp002_formal.json`、`exp003_framework_lora_lab24.json`、
`sources_next.json`、`framework_lab24.py` 以及相关脚本默认值已修正。真实角色 client
必须显式给出 `model_profile` 或 `model_family`（不再默认 `qwen3_5`）；`backend.py`
不再猜测 parser，`evaluation.py`/`site_builder.py`/`v3_production.py` 去除
`qwen3_5` family 回退。

验收命令只启动自有单 GPU vLLM，复用现场已有模型/tokenizer/冻结 evidence 与现有
`GuidedSteps`/`SmolSharedRoleClient`/`RoleRuntime`/`EvidenceToolbox`/`LiveToolbox`/
`LevalSession`/校验器，经透明 loopback 记录代理保存真实请求/响应、工具调用、token、
耗时与分类失败；不脚本化 HTTP、不重算 dev、不计算梯度、不训练/搜索。六个真实
模型最小用例为：READ exact call -> evidence -> DECIDE；合法 `operator_catalog`
DECIDE 补读；Leval `representative_samples -> sample_path -> per-skill feedback`；
一次真实校验错误纠正；`no_trace` 权限；已完成步骤恢复（零新模型调用/零新 token）。
旧运行与 `guided-step-v2` 检查只读并在独立新根复核拒绝，旧状态不迁移不重写。
完整操作、环境变量模板、上传清单与验收后短测续跑计划分别见
`docs/GUIDED_ROLE_ACCEPTANCE_ZH.md`、`docs/POST_ACCEPTANCE_SHORT_TEST_RESUME_ZH.md`
及新交付根。本地 CPU 检查仅覆盖配置/假 tokenizer 契约/只读检查/证据加载/权限视图/
分类，真实模型、tokenizer、vLLM、GPU/显存、正式评分资产与 grader 仍未验收。

## 2026-12-22 穷举契约 P0 A–F 关闭

- **A（tokenizer/renderer 错配）**：`prepare_assets` 分离原生 tokenizer、`NonThinkingTokenizer`
  监督包装与 `ChatTemplateTokenizer`/`NativeAssistantTrimTokenizer` renderer；验收计数
  改由 `RequestTemplateTokenizer` 包装原生 tokenizer，按 profile 请求
  `chat_template_kwargs`（仅 Qwen3 注入 `enable_thinking=false`）并**一次**
  `apply_chat_template(messages, tools=..., tokenize=True, add_generation_prompt=True)`
  计入完整请求。`TokenAccount` 拒绝监督 renderer 的原生接口错配，工具 token 不再单独
  encode 后拼接成“模板 token”；收据明确 `tools_included_in_template`、
  `template_proof=local_apply_chat_template_only_not_server_verified`、
  `server_template_equivalent=false`、`exact=false`。fallback=error 拒绝，fallback=estimate
  显式标记估算；不允许“有 tokenizer 即 exact”。
- **B（纠错自相矛盾）**：删除要求省略 schema 必填 `change_summary`/`hypothesis` 的
  验收指令。真实 `error_correction` 正常提交，自然触发真实校验拒绝时纠正并计
  `passed`；首答合法未触发时计 `not_exercised`，整体状态
  `incomplete_not_exercised`/退出码 3，与 `failed`/已覆盖分离；`KeyboardInterrupt` 退出码
  130，仍清理自有服务并写最终回执。格式负例在边界校验器验证，业务纠错使用 schema
  合法但违反父程序/引用契约的答案（CPU 脚本化传输替身明确标注）。
- **C（仅验标记）**：`validate_tokenizer_profile` 改为真实模板行为探针：检查工具名/
  描述/参数 schema 确实进入渲染、`tools` 缺席时不出现、工具调用与结果/非 ASCII/生成
  提示均渲染，Qwen3 `enable_thinking=false` 产生闭合空 think 块而 true 不闭合（反向
  开关拒绝），Llama3 原生 header/`eot_id` 与 JSON 参数（拒绝 Qwen 标记），Mistral
  `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[TOOL_RESULTS]`、9 位字母数字 call ID 与调用/
  返回配对、assistant `trim`；仅含标记、忽略工具或反转方向的假 tokenizer 拒绝。真实
  tokenizer 模板等价与仓库 revision 来源仍需服务器证明。
- **D（逐派发预算）**：新增 `agents/dispatch_budget.py`：线程安全 `DispatchBudget`
  在每次聊天 HTTP 发送前原子预留请求数（含纠错重试/超时/未知 usage），有效 timeout=
  `min(全局剩余, 用例剩余, 请求超时)`；SDK 隐式重试强制关闭；拒绝发生在 HTTP 前并保留
  refusal 记录。usage 缺失/非法（含 bool 冒充 int）记 unknown 不补零。健康/模型列表/
  身份探针单独记 `non_model_requests`，不消耗聊天预算；恢复零新聊天派发。验收用例、
  `_make_runtime` 与 `run_acceptance` 统一接入该门禁并持久化 `dispatch-budget.json`。
- **E（代理与取消）**：`RecordingProxy` 上游请求显式使用 `ProxyHandler({})` 只直连
  程序自有 loopback；上游等待受代理 deadline 约束（发送前超时直接 504 且不访问上游，
  已发上游超时记录 timeout/unknown）；请求开始即原子分配唯一 `seq`，另记完成顺序，
  支持并发/范围查询；写盘失败保留真实响应但在内存/摘要标
  `persisted=false/recording_error` 并使证据失败（`acceptance_evidence_failure`）；
  `stop()` 有界等待在途 handler，仍在途者记 `in_flight_at_stop` 与成本 unknown，不
  伪造成功记录。`framework_site_identity` 也仅对 loopback 绕过环境代理且有界超时。
- **F（finish_reason 与响应边界）**：`classify_response_payload` 按
  transport/service/schema/tool_call/truncated/content 分层，覆盖 HTTP 非 200、不完整
  JSON、顶层非对象、空/多 choices、空 message、缺失/非法 usage、finish_reason
  stop/length/tool_calls/content_filter、无/多/重复/错名调用、坏 JSON/数组/双重字符串
  参数、声明 schema 违规（含 bool 当 integer）等。`length` 即使 JSON 完整也保留截断
  事实并默认拒绝（显式 opt-in 才可接受但保留 `truncated=true`）；`content_filter` 单列
  `provider_content_filter`；代理记录 `response_classification`，`_finalize_case` 对
  任何未通过分类的聊天响应将用例降为 failed，不静默进入通过路径。
- **入口修正**：`site_builder` 要求显式 `model_profile` 并校验 config/model/metadata/
  parser/族一致，构建 `request_tokenizer` 与真实 tokenizer/计数身份；`v3_production`
  全路径使用 profile 请求包装；`evaluation.generate` 仅对 Qwen 族本地模板注入
  `enable_thinking=false`；`backend.validate_serving_config` 在 GPU 探测前校验显式 parser；
  `SmolSharedRoleClient` 结构化阶段补齐 `lexec_preflight`/`lexec_shortfall`/
  `lexec_final_batch` 的 schema/validator，`guided` 引导 wire 不再含
  `coverage|exploration` 等伪枚举；默认 `guided_acceptance.json` 仍为 Qwen3-4B-first，
  Llama/Mistral 验收配置须匹配各自 profile serving，错配在配置加载时拒绝。
- 本地合成 HF tokenizer 模板用于 Llama/Mistral 正例（非真实资产），Qwen-family 使用已有
  本地 tokenizer 资产；真实三模型权重/tokenizer 模板、vLLM、GPU/NVML、grader 与评分
  资产仍未验证。详细证据见新交付根 `runs/guided-exhaustive-contract-20261221-235123-e2fbea/`。

## 2026-12-22 audit3 共享响应校验、派发窗口、恢复门禁与 measured 绑定

- 生产 `SmolSharedRoleClient.send_once` 在 SDK 原始响应可见后、工具执行与 guided COMMIT 前调用共享 `agents/response_validation.py`；`guided_acceptance_proxy` 复用同一 `classify_response_payload` 规则。每个响应在提交前校验 HTTP/transport、非空唯一 choice、message/tool_calls 结构、`finish_reason`、usage 整数与 total 一致性、forced tool/parallel_tool_calls 与声明参数 schema；`finish_reason=length` 记截断并拒绝，`content_filter` 记 provider_content_filter，usage 非法按 unknown 结算且禁止作为可信提交。
- 拒绝保留 `provider_response_rejected` 审计事件、派发预算真实费用/失败记录与拒绝分类；异常单次不调用角色工具也不写 COMMITTED，只有新的合法响应可以提交。提交状态保存 `provider_validation` 收据（contract/request_id/dispatch_id/response_sha256/finish_reason/usage_known），其 `response_sha256` 与验收代理原始响应哈希一致；验收 `classify_failure` 复用分类结果。旧 `guided-step-v3` 状态缺少 `identity_fields.provider_response_validation` 合同、或新合同 COMMITTED 状态缺少/无效收据，均只读拒绝，不静默复用、迁移或改写。`after_training.measured` 由 `stage_protocol.validate_after_training` 严格绑定 `work.deterministic_comparison` 的四个必填字段并要求无缺字段/无越权字段；越权顶层字段同时被 provider schema 拒绝。程序派生 `content.measured` / `deterministic_comparison` 是事实权威，模型 `raw_review`/hypotheses 仅意见；业务非法最终答案仍可在有界纠错内由新合法响应提交。
- `smol_client` 将派发日志写入放在 `mark_dispatched` 之前并在实际 HTTP 前再次检查 deadline；日志异常取消未派发预留（`cancelled_not_sent`、counted=false）并取消可选 ApiBudget 预留（append-only cancelled 行不收费），使日志窗口/日志异常不发送 HTTP 且不泄漏配额；已发送后超时仅结算一次 unknown，不重复计费。验收完成步骤恢复门禁只检查墙钟剩余时间，不再绑定剩余请求数；请求预算耗尽但墙钟充足且前置决策已完成时零新派发恢复，真正墙钟超时仍以 timeout 原因阻断。
- 本地合成 CPU 证据见 `runs/audit3-fix-20261222-131642-f44202/`：36 个三模型×六场景×READ/DECIDE 矩阵（经验收代理）、新进程重建、有界修复、生产 `_after_training_review` 假 harness、派发窗口/日志异常/发送后超时、恢复门禁、15 个旧 audit3 状态只读拒绝。真实模型/真实 tokenizer 模板/vLLM/GPU/grader 仍未验证。

## 2026-12-22 audit3 independent 恢复绑定与有界 schema 纠错

- `GuidedSteps` 恢复已提交状态时先核对独立、持久的实际接受事件（`roles/<role>/*/events.jsonl`），再重放 READ 验证证据。校验同时绑定任务 identity、`guided_request`、实际 `dispatch`/`response` 请求链、`provider_response_validated`（request_id、可用的 dispatch_id、response_sha256、finish_reason、usage_known）以及 `guided_decision_complete`（decision_hash、response_sha256、COMMITTED）。仅替换状态内 `provider_validation` 字段并重算外层 hash 不再能通过；缺事件、错绑请求/响应/决策、跨任务合法收据互换、修复前后两次响应错绑、自洽替换决策均只读拒绝且 0 HTTP/0 工具执行。无代理、无 `dispatch_budget` 的正常入口（dispatch_id=null）与合法新进程恢复仍可零请求恢复；写入/审计失败回滚语义保持不变，不重算 NICE。信任边界：能同时改写状态与全部事件文件的外部攻击不在本地完整性保护范围内。
- `response_validation` 为工具参数 schema 失败保留结构化 path/expected/actual/rule。唯一指定/允许工具且外层协议有效时，仅对 `required_missing` 与 `type_mismatch` 提供一次有界定向纠错：在同阶段现有 `rejected_policy` 预算内由外层 Smol 循环发起一次新请求，`guided_step.correction` 告知字段路径、预期类型、实际值与当前 allowed_actions；不放宽 schema、不自动填策略、不嵌套重试、不执行错误工具、不重跑已完成 READ。坏响应保留拒绝审计与真实费用，修正成功仅绑定新合法响应收据。错误 forced tool、提前 final、多个工具调用、截断与 content_filter 仍直接严格拒绝，不进入纠错。
- 验收代理与 `_finalize_case` 保留首错分类并区分最终状态：`response_classification_failures` 完整保留，新增 `recovered_response_classification_failures`、`fatal_response_classification_failures`、`response_classification_status`、初始/最终分类。仅有可恢复 schema 首错且后续出现合法响应时可保持最终 passed；致命首错或连续错误仍降级 failed，不抹掉已观察异常。

## 2026-12-22 全链路复核：严格事件链与同一步纠错额度持久化

- `find_guided_acceptance_event` 现在要求同一请求的持久化日志严格满足 `guided_request(identity) < dispatch < response < provider_response_validated < guided_decision_complete(COMMITTED)` 顺序，并核对请求/响应/事件实际字段；逆序、冲突重复、缺失事件、请求错绑、响应哈希/决策哈希不一致均零 HTTP 拒绝。旧记录没有 `guided_decision_complete.identity` 字段保持兼容，额外写入该字段不构成证据。`_restore` 将阶段名传给验收事件校验，dispatch 记录若带 role/stage 必须匹配。
- 同一步骤 schema 纠错额度（最多 2 次拒绝：首错 + 一次纠正）现在写入 `guided-state/<role>/<state>.correction.json`，包含 identity、role/stage、rejected_policy、rejected_count、max_rejections、remaining_budget、status 与 pending_correction，并带内容 hash。进程在首错/耗尽后中断，新进程在同一工作恢复时读取持久化额度：首错中断后只允许一次补发，耗尽后自动恢复零派发并记录 `guided_correction_exhausted_before_dispatch`。干净结束的成功或失败会清理该步纠错文件，人工显式重新尝试不受永久锁死；读取损坏或被改写 hash 的纠错检查点拒绝静默重置。证据根 `runs/rfc-a8ec9a/`（合成 CPU；真实模型/GPU/vLLM 仍为服务器边界）。

## 2026-12-22 knowledge_forms_v1 知识引导与结构化策略填写（新协议）

- 新增随项目分发的英文资源 `src/self_curate/resources/teacher_prompts.en.json`（`knowledge_forms_v1`，文件/内容 sha256 固定并校验；`src` 运行时不依赖 `runs/`）。新协议 `guided-knowledge-forms-v1` / `guided-form-step-v1` / `guided-form-state-v1` 与旧 `guided-read-decide-v1` / `guided-step-v3` 完全分离，旧协议、旧配置与旧状态保持原样且不迁移。
- 显式启用：bundle/config `guided_forms` 块（`enabled=true, protocol=guided-knowledge-forms-v1, knowledge_forms_version=knowledge_forms_v1, domain=...`）或 `SELF_CURATE_GUIDED_FORMS=1`；声明新协议的 work 缺少显式启用时在 HTTP 前 fail-closed，不会因缺少 `SELF_CURATE_GUIDED_STEPS` 静默退回旧/无引导逻辑。生产 `build_team`、`site_builder`、`fullchain_site` 与 `guided_role_acceptance` 共用 `agents/ordinary.py` 构造器。
- `agents/knowledge_forms.py` 负责资源校验、领域别名/25 个真实技能显式释义、指标合同卡、动态合法选项/表单 schema、动态最短示例、严格编译器与预演摘要；`agents/guided_forms.py` 负责多子步会话、动态 READ/DECIDE 卡（固定 7 段顺序）、严格子步身份/事件链、独立持久化、纠错额度与恢复；`agents/skill_distribution.py` 提供受检只读 `skill_distribution_summary`（snapshot/SignalSpec/model/scope 绑定、assistant vs skill_evidence、重叠分母、N/valid/missing/stale、P10/P25/P50/P75/P90/P95/P99、ties/小样本/全缺失规则、分页与预算）。
- `round_policy`/`initial_program`（逐技能 branch + 多分支 allocation）/`inner_revision`（delta + donor/recipient share + no_change）/`after_training`（程序持有 measured）均编译回原契约并走原校验器；严格拒绝额外字段、重复键、bool 数字、NaN/Inf、越权/不可见引用、错单位、越界/份额不归一化、no-op 修订；单分支不造 MixAllocate；no_trace 禁用预演并裁剪轨迹工具/提示。
- 验收/生产配置：`configs/ordinary/guided_forms.json`、三模型 `exp003_knowledge_forms_{qwen3_4b,llama8b,mistral7b}.json`、Qwen LoRA 单/双卡副本、`exp002_formal_knowledge_forms.json`、`guided_acceptance_knowledge_forms.json`；使用说明见 `docs/KNOWLEDGE_FORMS_ZH.md`。本地 CPU 证据根 `runs/tg1222/`；真实模型/tokenizer 模板/vLLM/GPU/grader 仍未验证。
