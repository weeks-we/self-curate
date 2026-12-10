# 实验交接入口

**当前新一轮执行交接：[EXP001 Qwen3-4B重跑](HANDOFF_EXP001_QWEN3_4B_ZH.md)。** 使用新profile与新计划；先复用现场原始资产，再加载新模型、HMMT/IFScale及派生环境。旧Qwen3.5-9B冻结实验和结果仍按[历史实验交接](HANDOFF_EXP001_ZH.md)解释；下文旧参数不用于新一轮启动。

## 历史Qwen3.5-9B交接摘要（不用于当前Qwen3-4B启动）

顺序固定为：工作站准备环境／镜像／模型／数据／benchmark → 轻量环境验收 → **原始基础模型Initial测全部12个benchmark** → 三领域Full／Random训练与逐epoch测评 → **coding NICE最后** → 汇总与打包。Initial未全部通过不得启动正式训练。

参数及来源见[总表](EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md)，NICE方法见[说明](EXP001_NICE_ZH.md)。LR5e-6/1e-5；Full1、Random5%3、Random10/20/30%2epoch，所有epoch均报告；NICE20题×20rollout。日志和结果均归属UTC时间-ID，断点恢复保留原run并新增session。测评生成使用GPU，规则／沙箱判分使用CPU。已取消独立的B交接。

资产URL/revision和镜像清单见[准备清单](EXP001_ASSET_INVENTORY_ZH.md)，本地验收与服务器边界见[验收记录](CONFIGURATION_AUDIT_20261121_ZH.md)。实验末尾自动保存data-labels/、label-summary.json、LABEL_REPORT.md，缺标／开发覆盖不足明确报告。


后续阶段（2026-11-25）：原实验二/三合并为EXP002，原实验四改为EXP003。需求、实现盘点与待办见[后续实验交接](HANDOFF_EXP002_EXP003_ZH.md)。此变更不替换EXP001正在运行的冻结方案。

2026-11-25 EXP002 口径部分冻结：Ours 仅 9B coding、V0/V1/V3、3 外层 x 5 内层尝试、seed 42、LR 5e-6/1e-5 独立、跨轮禁重复训练已曝光数据、严格 dev 接受、无控制轨迹学习；baseline 搜索预算逐方法按原论文/锁定实现，Full/Random 仅复用 EXP001，最终只测预定节点。详见 [EXP002 说明](EXP002_ORDINARY_ZH.md)、[实施交接](HANDOFF_EXP002_EXP003_ZH.md) 与 [搜索预算证据](baselines/SEARCH_BUDGETS_ZH.md)。

2026-11-25 EXP002 收紧：移除 Random-recipe；LESS/NICE/UDS 按原文对齐（NICE 全 warmup checkpoint、Rademacher dense；UDS 按 epoch 停止、token 预算可选）；Ours V0/V1 无内层搜索、V3 每轮≤5 次、每轮预算=总/3 以初始冻结池为分母。见 [EXP002 说明](EXP002_ORDINARY_ZH.md) 与 [原文对齐](baselines/ORIGINAL_ALIGNMENT_ZH.md)。

2026-11-25 外部 controller：AutoSelection 使用 OpenAI-compatible LLM（默认 gpt-4o-mini，exact ID 待定），本地信号不付费标注全池；Claude Code 每个数据集只选一次、模型无关、选完直接训练，硬 USD/token 预算先行并逐次记账，禁止全池付费标注。见 [搜索预算](baselines/SEARCH_BUDGETS_ZH.md)。

2026-11-25 Lopt 协议：initial_program 每配对一次、V0/V1/V3 共用；round_policy 输出主攻技能并由系统绑定 refresh；inner_revision 仅 V3；prompt schema/hash 见 [协议](EXP002_LOPT_PROMPTS_ZH.md)。协调器接线与接受阈值仍待完成/决定。
\n2026-11-27 EXP002 对照：V1 不调用 round_policy（方向冻结自程序显式技能）；Length 独立控制组；LESS/NICE 默认 trak；NICE MC 分支明确；AutoSelection 正式入口拒绝 mock；选择产物身份/复用校验已加。见 [对齐表](EXP002_ALIGNMENT_TABLE_ZH.md)。

2026-11-27 实现：V1 三轮固定程序流程（无接受/回退、模型接续、冻结技能刷新、预算拆分、resume）；NICE MC=20；AutoSelection controller/runner/run-autoselection；选集 artifact 发布/消费与训练前校验。见 [对齐表](EXP002_ALIGNMENT_TABLE_ZH.md)。

2026-11-27：V1 工厂、AutoSelection 真实 controller/broker 适配器、selection artifact→make-plan→训练消费链已接；原算法差异见 [AutoSelection diffs](baselines/AUTOSELECTION_DIFFS_ZH.md)。真实外部执行未运行。

2026-11-27：AutoSelection 锁定源码已 vendored 到 runs/，直接调用上游 MCTSSearchLoop（LHS/GP/UCB/重启）；接线表与差异表更新。真实 controller/SAE/GPU 未运行。

2026-11-27：AutoSelection vendored 源加锁校验；上游算子/状态/官方三 agent 已接；MonaStateAdapter 与离线获取脚本完成。真实资产/API/GPU 未运行。

2026-11-27：三官方 agent 假 HTTP、MONA synthetic 成功路径、全树源码锁、V1 状态表完成；真实 API/SAE/GPU 未运行。见 runs/exp002-final-checks.md。

2026-11-27：冻结池→M1/MetricView、信号版本 fixture、refresh 不限制候选、cost 回执恢复、dev/final task 身份校验完成；11 项检查真实退出码 0。

## Coding baseline 短测（2026-12-02）

单独执行说明：[baseline短测](BASELINE_SHORT_TEST_ZH.md)。只做所列选择、UDS两epoch、AutoSelection两次候选评价和Claude有界小池选择；不启动本页的完整EXP001/EXP002。复用核验后的Coding资产，补充Qwen3-4B/GPT-2；全部短测checkpoint保留。真实服务器验收结果以独立短测回执为准。


## 2026-12-02 baseline short-test identity handoff

Before preparing a short-test bundle on the executing site: verify the model
assets and trusted preparation receipt, rebuild the tokenized pool with the exact
Qwen3-4B tokenizer/template (the old 9B pool is rejected), then run
`prepare_short_test.py`. Every pool row must carry the same
`tokenizer_hash/template_hash`; missing or mixed identities block. AutoSelection
formal runs require the v2 feature manifest and the evaluated materialization
artifact; bare feature dicts and recipe re-execution are not accepted.


## 2026-12-06 EXP002 evidence handoff

The local implementation now has atomic sample-flow traces, bounded Lexec/Leval/Lopt tools, versioned role manuals (`configs/ordinary/prompts/role_manuals.json`), and report/flow/tool-call receipts under each V3 attempt directory. On the server, validate the site asset seal/bindings and real role client/dev evaluator before using the server V3 branch; `build_server_v3_bundle` lists missing fields and refuses, and never falls back to local_tiny. Manuals, prompt hashes, tool names and task states must be restored together. Real model/GPU/API evidence is still required.


## 2026-12-06 EXP002 server entry and evidence contract

Use `preflight_server_v3_bundle` (or `exp002_entry --preflight`) before starting
a server run; it only validates. `run_server_v3_bundle` imports the bundle
`site_module` and calls `build_site(bundle, output)`, which must provide the
backend, frozen records/rows, initial/store/model_ref, trainer, task-level dev
evaluator, role-client factory, refresh and acceptance. The core V3 flow is in
the project. Production bundles must not set `test_profile`; that flag is only
for the synthetic local harness and is recorded in the preflight report.

Prompt identity now includes `role_manuals.json` and the template/protocol
composition (`prompts.lock.json`). Formal Lexec/Leval are interactive sessions
through the harness; Lopt uses `inner_revision` with report/observation
citations. Real model/GPU/API evidence remains server-only.


## 2026-12-06 request/tool/mode handoff

Every model request now carries a `context-*.jsonl` receipt and is checked inside
the real BoundedModel.generate path; output reserve must match `max_tokens`.
Every tool call, native or session-driven, uses `tool-budget.json`; resume keeps
consumed quota and replays completed requests by hash. Formal server bundles
must not set `test_profile` or any proxy/fixture/tiny/mock/synthetic flag; test
runs are marked in preflight, `run-profile.json` and artifacts, and cannot be
resumed as formal. See `docs/EXP002_EVIDENCE_ZH.md` for the receipt format,
commands and the new local checks.


## 2026-12-07 side-effect/token handoff

A side-effect service binding must expose stable operation IDs, idempotent
submission and receipt query. `LiveToolbox` persists the operation before
submission; on resume it queries completed/running/not_executed/unknown state
and refuses to redo uncertain work. Legacy callables without query/idempotency
are explicitly blocked after uncertainty. Token receipts distinguish message,
tool and protocol methods/exactness; production must choose fallback=error or
estimate explicitly and record the tokenizer/template identity.
