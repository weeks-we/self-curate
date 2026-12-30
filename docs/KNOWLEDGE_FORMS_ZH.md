# knowledge_forms_v1 知识引导与结构化策略填写

本功能是显式 opt-in 的新协议，不改变旧 `guided-read-decide-v1` / `guided-step-v3` 的语义，也不迁移旧检查点。运行时资源为 `src/self_curate/resources/teacher_prompts.en.json`（版本 `knowledge_forms_v1`，文件 sha256 `c60b396aa0f4b8543d916bbc82364ba65e52c454f229dae0e2a69bfca585ad03`，内容 sha256 `256ecd051210687f1d58711a12650e99e6476056cda97ec6b53f210b0e309113`），`src` 不读取 `runs/`。

## 显式启用与 fail-closed

- 新协议：`interaction_protocol=guided-knowledge-forms-v1`，`knowledge_forms_version=knowledge_forms_v1`，wire/state schema 为 `guided-form-step-v1` / `guided-form-state-v1`。
- 配置块（bundle/config）：
  ```json
  "guided_forms": {
    "enabled": true,
    "protocol": "guided-knowledge-forms-v1",
    "knowledge_forms_version": "knowledge_forms_v1",
    "resource_sha256": "c60b396aa0f4b8543d916bbc82364ba65e52c454f229dae0e2a69bfca585ad03",
    "domain": "if"
  }
  ```
- 或环境变量 `SELF_CURATE_GUIDED_FORMS=1`（显式启用；生产 bundle 配置块会通过共享构造器传给 Smol/RoleRuntime，不依赖 `SELF_CURATE_GUIDED_STEPS`）。
- 若 work 声明新协议/版本但既无显式配置也无 `SELF_CURATE_GUIDED_FORMS=1`，构造器/运行时在 HTTP 前以 `GuidedFormsConfigError`/`INVALID_CONFIG` 拒绝，绝不静默退回旧 guided 或 unguided 逻辑。旧配置未声明新协议时保持原行为（仍由 `SELF_CURATE_GUIDED_STEPS=1` 控制旧 guided）。
- 验收与生产共用 `agents/ordinary.py` 的 `make_role_client` / `build_runtime` / `build_team` 构造器；`site_builder`、`v3_production`、`guided_role_acceptance` 均传入同一规范化配置。

## 知识卡与表单

- 固定展示顺序：`role_and_decision`、`domain_and_skill`、`verified_facts`、`guidance_and_limits`、`allowed_choices`、`answer_shape`、`tool_call`（其后才是 coordinator 元数据）。READ 只给当前工具、授权 ref、序列化 request（JSON 字符串）和读什么；DECIDE 才给当前表单、合法选项、真实短引用和动态最短合法示例（标注 illustrative，不是观测/推荐）。
- 领域从冻结配置/池身份解析，显式映射 `coding`/`math`/`if` 别名；技能释义来自 `configs/ordinary/skills.json` 的 25 个真实技能 ID 的显式映射，未知技能或跨域错配拒绝；合成技能必须显式 `fixture_skill_semantics` + `synthetic_fixture=true`。
- 指标卡按真实 SignalSpec 合同说明 NLL/Entropy 的单位、token mask、scope、模型来源、freshness、length、NICE 边界；joint 卡只在同一 scope 同时观察到两种指标时出现，且明确不是配对统计。
- 表单：
  - `round_policy`：`skills` + 每技能 `intents`（`skill/intent/refs/reason`）；程序编译为原 `validate_round_policy` 契约。
  - `initial_program`：每个主技能一个 branch 子步（`skill/steps/refs/hypothesis`，有序算子与原始单位参数），多分支再一个 `allocation` 子步（`token_shares`，[0.01,0.99] 合计 1，不归一化、不补最后一份）；单分支不创建 `MixAllocate`。程序生成独立 `SkillSelect` 链、稳定节点 ID、固定 seed、真实 `reference_group`、`MixAllocate` 与 coordinator `BudgetPack`；合并后走原 `ProgramSpec`/`skill_branches`/配额/覆盖校验，可用时在既有 dry-run 预算内预演（no_trace 禁用预演）。
  - `inner_revision`：基于父程序节点短别名（N1...）与技能选择差量编辑（range/rank_direction/keep_fraction/missing_policy/length range/dedup/sample/task_limit/share/no_change），未改分支原样继承；share 必须列出并引用所有 donor/recipient；程序反验 `change_intent`/diff/引用支持/固定预算后交 `LoptEvidenceRunner`；第五次尝试不调用修订。
  - `after_training`：模型只填 `action/hypotheses/unresolved`，程序回填并严格校验四个 measured 字段，拒绝越权改写。
- 严格拒绝额外字段、重复 JSON key、bool 冒充数字、NaN/Inf、越权/不可见引用、错单位、非法方向/越界/份额和 no-op 修订；不做裁剪、近似或宽松解析。

## 只读技能分布摘要

- 新工具 `skill_distribution_summary`（lopt 只读、受检、分页，无额外推理、无持久算子索引、不每请求全池重扫）复用已加载记录与 `MetricSnapshot`/`MetricView`，按 `data_id`/snapshot/SignalSpec/模型/scope 绑定；区分 `assistant` 与 `skill_evidence`，多技能分母可重叠。
- 输出每技能×metric×scope 的 N/valid/missing/stale/stale_share、来源（model_hash/produced_round/spec_hash/definition_hash/scope/skill/unit）、availability（available/single_value/small_sample/all_missing/no_eligible_rows）、P10/P25/P50/P75/P90/P95/P99、ties、min/max、quantile 算法（`linear_interpolation_position_(n-1)*p_float64`）与并列定义；缺失不补零，单值/小样本/全缺失显式标注。请求 `snapshot_ref` 必须匹配当前绑定；分页超过 `max_pagination_pages` 在模型派发前拒绝。
- 生产 `V3Runner` 在每轮策略前/刷新后把当前可见的已绑定快照同步给运行时；策略生成早于刷新时只使用当时可见的共享 S0 或上一次已发布刷新快照，按 `produced_round`/`model_hash` 标 stale，不偷跑刷新或读取未来轮。若冻结快照仍含已曝光行而当前合法池为其子集，聚合只统计当前合法 `data_id` 记录、保留原快照 hash 并绑定当前 `pool_hash`；当前模型/轮实际产出的单元格使用其真实 computation spec 身份，旧 spec 单元格仍记 stale。

## 身份、事件与恢复

- 每个子步身份绑定 run/model/round/attempt/role/skill/parent/decision version/card+form hash/可见证据/前序子决定/snapshot；状态文件 `form-state/<role>/<state_key>.json` 与旧 `guided-state` 分离，旧/异协议/换卡片/换证据/篡改状态只读拒绝。
- 分离保存：原始子步响应（`substeps/*-response.json` + provider validation receipt）、已验子决定（`*-subdecision.json` + state）、父阶段编译结果（`compiled-result.json`）、最终接受回执（`acceptance-receipt.json`）。事件链要求每个子步 `guided_request < dispatch < response < provider_response_validated < form_subdecision_complete`，以及 `form_parent_compiled < guided_decision_complete(COMMITTED)`；恢复时独立校验事件链并重放 READ 证据哈希。
- 已完成步骤恢复零新 HTTP；部分子步完成恢复不重做已完成子步；纠错额度跨子步不重置并持久化；全子步已接受但父提交未完成时可零 HTTP 完成父编译提交；父提交事件窗口缺失/错序拒绝静默复用。

## 三模型配置与命令

- 功能说明/命令汇总：`configs/ordinary/guided_forms.json`。
- 三模型 full 配置：`configs/ordinary/exp003_knowledge_forms_qwen3_4b.json`、`exp003_knowledge_forms_llama8b.json`、`exp003_knowledge_forms_mistral7b.json`。
- Qwen3-4B 单卡/双卡 LoRA：`exp003_knowledge_forms_qwen3_4b_lora_lab24.json`、`exp003_knowledge_forms_qwen3_4b_lora_dual4090.json`。
- EXP002 正式消融 opt-in：`configs/ordinary/exp002_formal_knowledge_forms.json`（`approved=false`、`subset_epochs=null` 保持不变）。
- 真实服务器验收入口：`configs/ordinary/guided_acceptance_knowledge_forms.json`（三 profile enabled，协议 v2；仍要求自有单 GPU vLLM、冻结证据、无脚本化回退）。
- 生成 bundle 示例（`make` 不伪造 10% quota，必须显式给冻结资产；完整资产参数见 `configs/ordinary/guided_forms.json` 的 `commands`）：
  ```powershell
  python -m self_curate.experiments.ordinary.exp003_bundle make --config configs/ordinary/exp003_knowledge_forms_qwen3_4b.json --output <new_bundle_dir> --model-key qwen3_4b --model-family qwen3 --domain if --pool <frozen_pool_dir> --program <initial_program.json> --bindings <bindings.json> --model-path <local_model_dir> --tokenizer <tokenizer_dir> --site-module <site_module.py> --role-endpoint <vllm_url> --role-model-id <served_name> --role-identity-check <module:function>
  python -m self_curate.experiments.ordinary.exp003_bundle make --config configs/ordinary/exp003_knowledge_forms_llama8b.json --output <new_bundle_dir> --model-key llama8b --model-family llama --domain if --pool <frozen_pool_dir> --program <initial_program.json> --bindings <bindings.json> --model-path <local_model_dir> --tokenizer <tokenizer_dir> --site-module <site_module.py> --role-endpoint <vllm_url> --role-model-id <served_name> --role-identity-check <module:function>
  python -m self_curate.experiments.ordinary.exp003_bundle make --config configs/ordinary/exp003_knowledge_forms_mistral7b.json --output <new_bundle_dir> --model-key mistral7b --model-family mistral --domain if --pool <frozen_pool_dir> --program <initial_program.json> --bindings <bindings.json> --model-path <local_model_dir> --tokenizer <tokenizer_dir> --site-module <site_module.py> --role-endpoint <vllm_url> --role-model-id <served_name> --role-identity-check <module:function>
  ```
- 正式预览/规划：`python -m self_curate.experiments.ordinary.exp002_formal preview --config configs/ordinary/exp002_formal_knowledge_forms.json --out <new_preview_json>`；正式 `plan` 仍需用户显式提供 `--dataset/--subset-epochs/--selection-fraction` 等未决参数与资产，配置默认保持 `approved=false`、`subset_epochs=null`。服务器真实验收入口：`python scripts/ordinary/guided_role_acceptance.py --config configs/ordinary/guided_acceptance_knowledge_forms.json --env-file <server_env_file> --output <fresh_accept_dir>`（不得用脚本化回退替代真实模型）。
- 本地 CPU 验收脚本与证据在 `runs/tg1222/`；真实模型权重/tokenizer 模板等价性、vLLM named tool_choice、GPU/FSDP2/LoRA、官方 grader 与正式评分资产仍需服务器验收，本地脚本化结果不代表真实模型能力或研究收益。

## 2026-12-23 接口补充：紧凑表单、教师卡与 Full/评分资产合同

- 表单信息流：`round_policy` 的已验 `strategy_intent`（intent/短理由/假设/授权 refs）和当轮能力进入 `initial_program.branch` 的 `round_policy_context`/`round_capabilities` 与 `initial_program.allocation` 的 `branches`/`capacity_note`/`overlap_risk`/`operator_knowledge`；换意图/哈希拒绝复用旧决定。`inner_revision` 的 `verified_facts` 区分可引用 `finding`（`citable_as_finding=true`，含 `ref_alias_authority_hash`）与不可引用 `leval_opinions`/`skill_comparison`/`distribution_summary_context`/`revision_comparison`，公共短别名映射留程序侧并通过身份绑定校验。
- Leval 表单输出对象使用 `report` 键（observations/hypotheses/unresolved/recommended_changes/insufficient_evidence），`stage_protocol` 示例与真实 `LevalSession` 阶段推进校验一致；建议必须 `requires_verification=true`，意见不得当作事实引用；no_trace 对自然语言/路径/ID/历史/纠错/预览全面裁剪。
- 教师卡按需注入：branch 仅允许算子/指标；allocation MixAllocate/容量/重叠/单位；Lexec 仅当前算子；revision 当前算子/指标；Leval 仅有效指标分布与 NICE 卡；joint 需同 scope/model/snapshot 配对依据否则仅作条件性教学。
- 评分资产/Full 接口：新增 `experiments/ordinary/framework_scoring_assets.py`（`ScoringAssetGateError`、`import_accepted`、`ensure_scoring_asset_for_accepted`、`register_scoring_assets`）与 `framework_full_contract.py`（`FullNICEContractError`、`validate_full_nice_module`、`validate_full_nice_result`、`wrap_full_nice_evaluator`）。Full bundle 必须声明外部 Full 合同模块（`NICE_EVALUATOR_CONTRACT="framework-full-nice-v1"` 或显式校验入口）；内置 `framework_nice_evaluator` 仍为 LoRA M=1，并对 Full 显式拒绝。评分资产按模型发布到受校验的 `by-model/` 根，校准仅显式 opt-in 并验证冻结权重/成本/完整标记，恢复不重复计费/训练/评分/rollout。
- 打包/入口：`pyproject.toml` package-data 含 `resources/*.json`；离线 wheel、干净 venv、项目外与子进程载入同一教学资源；shell/launcher/formal/acceptance/六轮构造器统一传递 guided 配置，环境变量单独 opt-in 在 bundle 生成时 fail-closed。真实模型/服务器边界不变。


## 2026-12-24 Prompt/runtime review fixes (knowledge_forms_v1, new contract)

- ?? `src/self_curate/resources/teacher_prompts.en.json` ??????????`prompt_contract=guided-prompt-contract-v2`?`template_version=prompt-templates-v2`?`projection_version=form-projection-v2`?`alias_contract=short-alias-table-v1`?`tool_contract=guided-tool-contract-v2`??? sha256 `c60b396aa0f4b8543d916bbc82364ba65e52c454f229dae0e2a69bfca585ad03`??? sha256 `256ecd051210687f1d58711a12650e99e6476056cda97ec6b53f210b0e309113`?`validate_prompt_document` ???????????????????????`render_prompt` ??????????????????
- ?????? prompt_contract/template_version/projection_version/alias_contract/tool_contract/tool_contract_sha256???? form_schema_hash?? `knowledge_forms_v1` ????? prompt_contract/????/??/??/?????? `incompatible resume refused` ???????????????flow?receipt ??????????????????????????
- Wire????????????/schema/choices/compile/correction/replay?????? `evi-...` ???????????READ/DECIDE ????????????DECIDE ???? `tool_call` ?? `operator_catalog|final_answer` ???? `required_tool=final_answer` ???payload ??????/??????????? `guided-wire` ??????`tool_call` ???????????? `final_answer` ?? schema ????????
- ??????branch ? scope/scale/refs ??????????????? field-choice table ???? NLL ascending ?????allocation ???????????0.5/0.5?0.34/0.33/0.33 ???????/?????revision ????????????????????? share?share ???? donor/recipient?????????????????R1/R2??
- Leval?F1.. ?????? facts/schema/example/compile????????????/??/?????/???????/????/???/????/????????/??????????NICE ? dev ??????????????????????????????? scope/batch??? selection route ???????????? unresolved?????no_trace ??????/??/??/??/?????
- Lexec????? `{preview,sample_rule,shown,total,has_more}` ???output_ids/exclusions ? no_trace reason ????`overlap_removed` ??????????? flow ????
- ??????? `Repair {field_path}. Expected {expected}. Received {safe_actual}. Keep valid choices unchanged. Use only {allowed_action}. Submit one corrected call.`?????????????????????????????????????
- ??????? `resource_sha256` ?????????? bundle/??????????? sha????????????????????? `runs/prompt-review-1224-final/`?mapping/differential/offline/loopback ???? CPU/????? HTTP?????/GPU/API/?????????


### 2026-12-24 Guided strategy evidence

Round policy, initial design and revision hide compiler examples on the wire. The new strategy projection requires fresh guided state. Policy and initial branches cite supporting aliases when available. Explicit highest/lowest pass-rate phrases are checked against eligible counts. Initial branch score choices require positive valid counts in the selected skill, metric and scope. Partial coverage requires explicit exclusion. No score data is fabricated. Local CPU scripted checks under runs/strategy-audit24 used synthetic distributions and the previous eight choices. GPU0 acceptance still lacks a real score snapshot.


### 2026-12-24 relative-integer-weights-v1

New guided initial allocation wire requires token_weights rows with skill and integer weight in [1,1000]. Explicit conversion share=weight/sum(weights), followed by original share bounds and packing checks. No clipping or equalization. Raw weights persist as raw_answer; normalized shares and compiled program persist separately. Legacy token_shares remain strict on direct compiler paths. Identity changed; use fresh smoke state. Local nine-skill commit and three-round scripted HTTP passed under runs/weights24. Real-model validation pending.


### 2026-12-24 ???????????

?????? round_policy.selection ???? skills????????????????????????????????????????? round_policy.intent????????? skill?intent?refs?reason?????????????????????????????????????????????????????????????????????? intents ?????

?? round_policy ???????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

?????? selection-then-single-intents-v1?????????????????????????????????????? dev?????????????????????????????????? 13 ?????????? 24 ??????

????? runs/policy-split24???????????????????????????????? HTTP ??????34 ???/??????????????????????????????????????????????????? HTTP?????? synthetic????????????
# 2026-12-25：弱模型的内层修订拆步

内层修订分为两个显式步骤。第一步只选择一个当前父程序上的动作编号；程序尚不执行修改。第二步只填写该动作的专属字段。技能、节点、修改类别、父程序、seed 与连接关系由程序绑定，不要求模型再次抄写。选择 KEEP 后，仍需模型给出简短理由；校验失败不会自动生成 KEEP。

每一步在调用前给出字段解释。份额调整使用 donor（减少份额的技能）、recipient（增加份额的技能）、amount（转移的 token 份额，例如 0.02 是两个百分点）。程序计算净份额，不归一化，不改总配额；检查边界、守恒、环路、重复转移和所有受影响技能的证据。节点参数按已选算子解释单位、枚举和边界；不再同时展示无关修改类型的输出字段。需要补读算子定义时只能在选择动作阶段进行。

历史统一为 `previous_attempt / phenomenon / revision`：现象取自已验证测量，修订取自实际程序差分。不将自由文本假设、模型自述或长轨迹堆入历史卡。原报告和完整记录仍保留。最新反馈、旧历史、历史最佳分别放在 R1、H1、R2；预算不足时程序逐条淘汰最旧的可选 H1 并重计数，保留最新反馈与当前证据。

格式纠错针对当前步骤列出唯一允许的键和必填键，不要求模型猜测应该改哪层字段。纠错额度耗尽、源证据矛盾或必需上下文无法容纳时明确失败并保留成本，避免外层重试重置额度。已确认动作和参数分别持久化；中断恢复不重新选择动作、重跑 NICE 或伪造成功修订。完整本地检查证据见 `runs/revision-forms25/`，不代表真实模型或 GPU 验收。
