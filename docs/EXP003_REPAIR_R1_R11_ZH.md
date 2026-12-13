# DS复审修复 R1-R11 状态（2026-12-11）

本文件记录 2026-12-11 复审修复轮的实际本地状态。未提交 Git，未启动真实 GPU/容器/付费 API。
真实模型、真实 NICE rollouts、真实 tokenizer/开发/刷新/官方 grader 仍属服务器验收。

| 项 | 状态 | 生产入口/关键文件 | 本轮验收 |
|---|---|---|---|
| R1 NICE 数学 | **本地闭合** | `experiments/ordinary/framework_nice.py` | target 为逐 rollout reward 加权 raw SUM-NLL / 固定20，不做 Adam；candidate 先 token MEAN 再只读 named Adam；零 reward 严格零；全零 `comparable=false`；COUNT/Sketch 8192/seed42；固定超参篡改拒绝。`runs/framework-nice-r13.log` |
| R2 NICE 内层 Provider | **本地闭合** | `v3_production.py NiceValidationProvider` | NICE 生成 `ValidationResult` 参与 `InnerSearch` best；dev 仅作能力/Leval 证据；provider 绑定精确 `BatchManifest`；NICE 分数改变 best、dev-only 改变不影响 best。`runs/nice-provider1.log`、`runs/engineering-smoke-nice-r13.log` |
| R3 只读 Adam | **本地闭合（真实资产待接）** | `framework_nice.load_readonly_adam`、`nice_optimizer.verify` | 真实 tiny named state：文件 SHA、模型身份、named shape/dtype/坐标、step、receipt identity 全校验；支持 named state 扁平化；文件同尺寸篡改/错误坐标/错误 step/缺 receipt 全部拒绝；评估前后权重/Adam 字节不变。`runs/framework-nice-r13.log` |
| R4 监督策略 | **本地闭合** | `training/supervision.py`、`training/ordinary.py` | `last_assistant_only_v1` 贯通配置、cache identity、`TokenizedConversation.message_spans`、encode/collator；真实类型单轮/多轮 mask 检查；历史/user/system/pad 不监督。`runs/subpool-r14.log` |
| R5 家族/题面身份 | **本地闭合** | `preparation/subpool.py` | `family_ids` 多值规范化、显式家族+题面连通、train/dev 整族隔离、benchmark 同一规范化；IF `question_hash` 含完整历史；`group_name` 随所选记录 upsert；仅捕获数据异常。`runs/subpool-r14.log` |
| R6 发布/恢复 | **本地闭合** | `preparation/subpool.py` | request 绑定输入分片 SHA、source revision、seed、target/dev、benchmark 文件 SHA、隔离题单/family SHA、tokenizer/template、算法/监督版本、shortfall/test；发布文件逐项 checksum；篡改/换 seed/换 benchmark 拒绝；staging SQLite/WAL 私有发布。`runs/subpool-r14.log` |
| R7 tokenizer/消费者 | **本地闭合（真实三 tokenizer 待接）** | `preparation/subpool.py`、`pool_m1.py` | AdmissionTokenizer 身份含完整 chat template、special tokens、revision、eos/pad、`enable_thinking=False`；重复身份拒绝；待标池不能冒充训练就绪，`attach_labels` 绑定消息/标签/answer tokens 后进入 `frozen_pool_to_records`。`runs/subpool-r14.log` |
| R8 真实 site | **部分闭合** | `experiments/ordinary/site_builder.py` | JSON identity 只接受 callable/module:function；预检校验 callable、endpoint、model_family、文件/模块路径；`build_team` 字段和 model_family 贯通；真实 dev/refresh/NICE adapter 与真实 endpoint/weights 仍缺。`runs/next-configs-r13.log` |
| R9 接受/阶段/历史最佳 | **本地闭合（真实 before/after 待接）** | `v3_experiment.py`、`v3_production.py` | `in_progress→trained_pending_evaluation→evaluated_pending_commit→committed` 持久化；恢复复用训练/评价结果，不重复训练/评分；`next_program`、policy hash、baseline、refresh excluded hash、cost receipt 绑定；accept_completed 校验完成、身份、成本、有限前后值。`runs/v3-r14.log`、`runs/engineering-smoke-nice-r13.log` |
| R10 48项 | **本地已知缺陷修复，外部项保留** | E06/E11/E12/E14/E15/E16/E33/E39/E40/E44 | E06 二次解码；E11 训练列投影；E12 tokenizer pickle 递归；E14 abort 不发布；E15 effective batch；E16 checkpoint 完成标记/故障隔离；E33 future 失败落盘且成功进度保留；E39 hardlink 私有化/symlink 拒绝；E40 实际 import 来源；E44 有序归档门禁。`runs/e-known-defects-r13.log`、`docs/EXP003_ERROR_MATRIX_ZH.md` |
| R11 新配置可消费 | **本地 mock 闭合（真实训练待接）** | `experiments/ordinary/exp003_plan.py`、`exp003_mock.py` | 48+54=102 分支展开；LR/epoch/eval 节点/global batch 校验；mock backend 消费 102 分支、506 个评测节点、174 个 checkpoint 清理、中断恢复不重复；旧 EXP001 smoke 回归通过。`runs/next-configs-r13.log`、`runs/smoke-r13-cpudeps.log` |

## 实际命令与退出码

```powershell
python -m compileall -q src                                  # 0
python runs/check_framework_nice.py                          # 0, runs/framework-nice-r13.log
python runs/check_nice_provider.py                           # 0, runs/nice-provider1.log
python runs/check_subpool.py                                 # 0, runs/subpool-r14.log
python runs/check_next_configs.py                            # 0, runs/next-configs-r13.log
python runs/check_e_known_defects.py                         # 0, runs/e-known-defects-r13.log
python runs/check_exp002_v3_bundle_cpu.py                    # 0, runs/v3-r14.log
python runs/check_engineering_smoke_nice.py                  # 0, runs/engineering-smoke-nice-r13.log
python runs/check_server_v3_harness.py                       # 0, runs/server-r12.log
python runs/run_final_checks.py                              # 0, 41/41, runs/final-r15.log
SELF_CURATE_SHORT_PYTHON=D:\Anaconda\envs\ai\python.exe ^
  python runs/verify_baseline_short.py                       # 0, 20/20, runs/verify-r13.log,
                                                              # baseline-short-verification-20261211-132115
python -m self_curate.experiments.ordinary smoke ^
  --output runs/smoke-r13-cpudeps                            # 0, 50 checks, runs/smoke-r13-cpudeps.log
```

## 仍未完成/外部阻断

- R3 首个真实匹配 scoring checkpoint 的只读 named Adam；CPU tiny 真实 named 状态不等于真实 9B/8B/7B 资产。
- R7 三家真实 tokenizer/chat template/EOS 与真实 IF 标签；真实 100k 子池尚未生成。
- R8 项目内真实 dev/refresh/NICE 生产 adapter、真实 endpoint/weights identity、initial_program Lopt 真实入口。
- R9 正式 outer training 的真实开发 before/after 与真实成本；本地测试使用显式 synthetic profile。
- R10 E01—E05/E07—E10/E17—E38/E41—E43/E45—E48 的现场源码/云/容器/官方 grader parity 未在本地复现；历史 unknown 根因保留 unknown。E39 symlink 分支因本机无创建权限，仅验证了 hardlink 路径和 symlink 拒绝代码。
- R11 真实 FSDP2/HF/vLLM mock 之外的 102 分支训练、真实成本与真实清理；当前仅证明 plan 展开和 mock 节点闭环。
- 真实模型、GPU、CUDA、FSDP2、vLLM、官方 grader、付费 API、云端资源与凭证。

## 2026-12-11 ????

| ? | ???? | ?? |
|---|---|---|
| R2/R9 Lopt ???? | ServerPolicy ???? `initial_program` ??????? `parent_id=null` ????????????????? local ?? fallback | `runs/server-r18.log` |
| R5/R9 ??? dev | ServerValidator ? task-level report ????????????????????????????????? overall ??????? | `runs/server-r18.log` |
| R2/R5 ????? | inner search ?? `RefreshResult.focused_context`?callable?? focused eligible-id dict?????????? view | `runs/server-r18.log`?`runs/v3-r15.log` |
| R9 ?? | `analyze_sft` ? before ?????`analyze_nice` ??? influence ?????????? `analysis_status`?V3 ? `nice-influence-analysis.json` | `runs/e-known-defects-r15.log` |
| R10 E45 | ? size/mtime ??????? SHA ?? | `runs/e-known-defects-r15.log` |
| R11 ???? | `exp003_plan run` ?? `--mock/--preflight-only/--resume/--models/--domains/--data/--bundle-dir`?????????????? mock 18 ??/110 ??/30 ?? | `runs/next-configs-r15.log` |

?????`runs/final-r18.log` 41/41?`runs/verify-r15.log` 20/20
?`baseline-short-verification-20261211-142643`??`runs/smoke-r14-cpudeps.log` 50 checks?
`runs/engineering-smoke-nice-r15.log`?`runs/server-r18.log`?

## 2026-12-11 最新追加：U1-U6、LoRA、生产 adapter、双启动交接

| 项 | 实际交付 | 验收证据 |
|---|---|---|
| U1 二维 named Adam | `framework_nice._moments` 对 2-D Linear / LoRA A/B detach+reshape(-1)，显式参数顺序，CUDA→CPU，shape/numel/dtype/step 校验；顺序置换拒绝 | `runs/framework-nice-r16.log`，2×3 Linear + LoRA A/B |
| U2 NICE 主分/Provider | NICE 主分保持逐样本20任务max再mean；`nice_batch` 权重1、领域技能权重0仅作解释；无覆盖技能显式失败而非复制 overall | `runs/nice-provider3.log`、`runs/engineering-smoke-nice-r18.log` |
| U3 能力报告复用/成本 | `CachedDevValidator` 同轮五次只调用一次 dev；NICE `usage` 入账，缺失不伪造零成本 | `runs/e-known-defects-r18.log`、engineering smoke |
| U4 生产 adapter | `framework_adapters.py`：IF dev tasks/checker、focused refresh→ExecutionContext、NICE 报告→skill 解释；site builder 支持 `builtin_if`、LoRA store | `runs/next-configs-r21.log`、`runs/server-r20.log` |
| U5 LoRA profile | `exp003_framework_lora_smoke.json` r8/alpha16/micro1/max2048；base 冻结、adapter-only 训练、`parameterization=lora`、adapter hash、保存/加载 | `runs/lora-framework7.log` |
| U6 tiny 组合 | 真实 tiny Torch + 2-D LoRA + named Adam receipt + 20×20 NICE + adapter 保存/更新/加载；base bytes 不变 | `runs/lora-framework7.log` |
| E04 纠正 | 不再以“严格 JSON 拒绝 NaN”冒充 E04；EvalPlus 原生 cache row 用 path/SHA/row_index 版本化引用，nonfinite 字段显式记录，测试未改、题量未减 | `runs/e-known-defects-r18.log` |
| refresh eligible_ids | `LocalRefreshResult.focused_context(template)` 走真实 callable 语义；`eligible_ids` 只作为可进入内层的可选题池，不当作最终 batch | `runs/v3-r17.log` |
| A 生产入口 | `exp003_plan training-plan` 生成 102 job；`exp003_execute initial/run` 接 ServerBackend；`exp003_bundle make` 生成真实 server bundle | `runs/next-configs-r21.log` |
| 双启动交接 | `docs/HANDOFF_DATA_MODEL_EXTENSION_ZH.md`、`docs/HANDOFF_FRAMEWORK_LORA_SMOKE_ZH.md` | 文件已写入；参数/资产阻断逐项列出 |

最新回归：`runs/final-r22.log` 41/41，`runs/verify-r17.log` 20/20
（`baseline-short-verification-20261211-151307`），`runs/smoke-r16-cpudeps.log` 50 checks，
`runs/lora-framework7.log`，`runs/engineering-smoke-nice-r18.log`，`runs/server-r20.log`。

## 2026-12-11 框架 LoRA 小测 F01-F11 本地修复

| 项 | 实际交付 | 证据/边界 |
|---|---|---|
| F01 schema/site/preflight | `exp003_bundle` 与 `site_builder` 共用 required；role_endpoint/role_model_id/model_family/role_identity_check、NICE scoring_assets、训练运行字段、model_key 与 metadata 分离；preflight 支持包名/module:function，不再把合法包名当文件 | `runs/framework-handoff-audit-new3.log`、`runs/next-configs-r23.log`；真实 endpoint 探针仍需服务器提供 |
| F02 LoRA 配置/模块/store | `LoRASettings.from_dict` 严格分离算法/编排字段；Qwen3 CausalLM `model.layers` 目标；`initialize_adapter`/`PeftModelStore` 支持 CausalLM；adapter sidecar/config 一致；base fingerprint 与 ModelRef 分开；private no-symlink snapshot helper | `runs/peft-store5.log`：tiny HF+PEFT init/store/train/save/reload，base 不变，错误 target/hash 拒绝 |
| F03 跨轮 adapter | `training_spec` 转发 parent_adapter；`ordinary_model` 从父 adapter 加载；v3 `_as_model_ref/_sync_current` 保留 parameterization/adapter_hash/weights_hash；store register 仅对支持的 store 调用 | `runs/peft-store5.log`、`runs/v3-r18.log`；真实 M0→M3 服务切换未服务器验收 |
| F04 初始 dev/程序 | `ServerPolicy` 用 `initial_generated` 独立状态；initial work 带 development_result/预算/算子；`run_initial_dev` 入口生成 ability report；不把 bootstrap program 冒充 Lopt 产物 | `runs/server-r23.log` 初程序路径；真实 ability generator 仍资产 |
| F05 NICE 生产 provider | `NICEProductionProvider` 只消费精确 batch/order，20×20 rollout 缓存、真实 autograd 梯度、只读 asset、usage、skill 解释；主分 nice_batch | `runs/nice-production3.log`：400 rollouts、2 samples、order 精确、optimizer_step=false |
| F06 scoring Adam | `export_scoring_asset/load_scoring_asset`、`import-scoring-asset` CLI、显式 parameter_order/step/base-adapter identity；preflight 输出 `ADAM_SOURCE_DECISION_REQUIRED` | `runs/framework-handoff-audit-new3.log`；真实首轮 LoRA Adam 仍缺 |
| F07 IF 数据 | `subpool` old Tulu 可用 `--source-repo/--source-revision/--allow-single-tokenizer`；能力任务保留 skills/constraints；IF generator 必须返回 answers+当前 usage | `runs/subpool-r16.log` |
| F08 技能缺覆盖 | NICE 主分只由 `nice_batch` 决定；零权重缺技能为 None，不阻断；正权重缺技能拒绝；`ValidationResult`/`check_external_result` 允许零权重解释缺失 | `runs/nice-provider7.log` |
| F09 refresh | `RefreshAdapter` 支持 per-round service_factory、当前 records 合并、last_refreshed；不把未刷新样本排除 | 代码 + `runs/v3-r18.log`；真实 SignalService 组合未服务器验收 |
| F10/F11 | 现有 harness/阶段恢复/成本/服务契约保留；framework smoke receipt 可选，不再被旧八卡 receipt 永久卡住 | `runs/server-r23.log`、`runs/final-r26.log` |

最新回归：`runs/final-r26.log` 41/41，`runs/verify-r18.log` 20/20
（`baseline-short-verification-20261211-182444`），`runs/smoke-r17-cpudeps.log` 50 checks，
`runs/peft-store5.log`，`runs/lora-framework9.log`，`runs/nice-production3.log`，
`runs/engineering-smoke-nice-r21.log`，`runs/server-r23.log`。

F01 正向契约：`runs/bundle-contract3.log` 同一次 make→preflight→site_missing 全部为空，
role endpoint/model/family/identity、LoRA、IF 模块、scoring assets 均贯通；
生成器/consumer 缺项与 approved/synthetic/ADAM 阻断见 `runs/framework-handoff-audit-new3.log`。

## 2026-12-11 Framework LoRA final review P1-A..G

| 项 | 修复 | 证据 |
|---|---|---|
| P1-A smoke gate | `ServerBackend(execution_profile=...)`：普通 full 只能正式 server smoke；framework receipt 仅 `framework_lora_smoke`，校验 profile/world1/LoRA/model | 代码检查；server harness 回归 |
| P1-B canonical ModelRef | `canonical_model_hash` 统一解析；NICE/IF dev 用派生 model_hash；`_as_model_ref/_sync_current` 不再回填旧 adapter，LoRA 缺 adapter 拒绝 | `runs/framework-ds-followup-new.log`、`runs/nice-production5.log` |
| P1-C base/snapshot | site builder 用已校验 base fingerprint；HF symlink 源经 private no-symlink snapshot；init-adapter 同样接入 | `runs/peft-store6.log` |
| P1-D scoring asset | export 独立 receipt JSON + manifest identity；load 校验 receipt/state SHA、order/coords/step/expected model/adapter；篡改拒绝；export→load→NICE 正向 | `runs/scoring-asset6.log` |
| P1-E NICE provider | 生产 provider 接精确 batch/order、400 rollout 缓存、真实 autograd、canonical reference | `runs/nice-production5.log` |
| P1-F 初始/报告持久化 | initial-program 文件持久化、server policy 从文件恢复；initial-dev 文件复用且绑定模型；resume 后不再无条件 M0 dev | `runs/server-r24.log`、`runs/final-r29.log` |
| P1-G 同 run 组合 | 现有同 run 组合仍是 full tiny + fake HTTP + fake NICE；LoRA+SignalService+真实NICE 同 run 未完成，单列未完成 | 不得称为完整组合通过 |

最新：`final-r29` 42/42，`peft-store6`，`scoring-asset6`，`nice-production5`，
`engineering-smoke-nice-r22`，`server-r24`，`framework-ds-followup-new`。

## 2026-12-11 收口补充

`training/artifacts.materialize_private_snapshot` 已改为逐文件 resolve 授权根校验、流式 copy/hash、`.staging` 可恢复发布、完整 `SNAPSHOT_COMPLETE.json`；`runs/private-snapshot1.log` 覆盖 HF snapshots→blobs、复制中断恢复；本机 symlink 创建权限不可用，root-escape symlink 分支标记未执行。最终回归 `runs/final-r29.log` 42/42。

P1-G 仍未完成：同一生产装配的 tiny LoRA + 真实 SignalService/FocusedRefreshService + Smol harness + 真实 NICE+Adam + 三轮五次 + 故障恢复尚未作为同一 run 跑通；当前 `engineering-smoke` 仍是 full tiny/fake NICE，不能据此宣称完成。

## 2026-12-11 P1-G same production assembly

`runs/check_framework_composition.py` 使用 `exp003_bundle.make` → `build_bundle` 正常 V3 入口，
tiny Qwen3 CausalLM + 真实 PEFT LoRA + Smol fake-HTTP + 真实 SignalService/FocusedRefreshService
+ NICE autograd + read-only Adam + V3 三轮五次。结果：`runs/framework-composition26.log`
exit0；15 attempts、3 outer LoRA rounds、6 unique training IDs；round2/3 各加载上一 adapter；
base fingerprint 不变；best/order 与 manifest 对齐；initial program/dev 持久化。

故障分支（训练中断、after-dev 失败、commit 失败、两轮后新进程）尚未在同一组合中完成，
不能声称 P1-G 全部闭合。`final-r36` 42/42 只是普通回归。

## 2026-12-11 Two profiles

Added `configs/ordinary/exp003_framework_full_smoke.json` and full-parameter tiny site mode.
Same production V3 entry now passes tiny LoRA and tiny full runs:
`runs/framework-composition27.log` and `runs/framework-full-composition6.log`
(15 attempts, 3 rounds, 6 unique IDs each). Fault injection script exists but did not pass;
it is not claimed as complete. Real three-family/full GPU/vLLM/Adam assets remain external.

## 2026-12-12 ?-run ???

- `exp003_six_run plan` ?? qwen3_4b/llama8b/mistral7b ? lora/full ????? --models/--profiles?`runs/next-configs-r25.log`?
- LoRA ???? `runs/check_framework_faults.py` ?? accept/commit/two-round ???`runs/framework-faults-lora8.log`???? optimizer ??????
- Full ???????`runs/framework-faults-full1.log` exit -1073741819?????
- ?????`runs/framework-composition27.log`?lora??`runs/framework-full-composition6.log`?full??
- `final-r36` 42/42 ???

## 2026-12-12 ??????

- ?-run ?????`runs/check_six_run_execute.py` exit 0?`runs/six-run2.log`?6 entries ?? complete???????? `already_complete` ???
- ? family tiny?`runs/check_three_family.py` exit 0?`runs/three-family1.log`?Qwen3/Llama/Mistral ? LoRA/full ???????/???base ???
- LoRA ?????`runs/check_framework_faults.py` exit 0?`runs/framework-faults-lora11.log`?????? checkpoint ???accept?commit????????
- Full ??????????????/???`runs/framework-faults-full7.log` ????????????
- ? profile ?????`runs/framework-composition27.log`?`runs/framework-full-composition6.log`?

## 2026-12-12 ????????

- LoRA/full ?????`runs/framework-composition28.log`?`runs/framework-full-composition7.log`?? 15/3/6?
- LoRA/full ????????? checkpoint ???after-dev/accept?commit????????`runs/framework-faults-lora14.log`?`runs/framework-faults-full11.log`?? exit0?
- ?-run ?????`runs/six-run3.log` exit0?6 entries ???????? already_complete?????????? tiny Qwen ?????????????
- ? family tiny ???`runs/three-family1.log` exit0??? tokenizer/template/EOS/tool parser ????
- M=2/M=20 ???`runs/framework-nice-r20.log`?
- ?????`runs/final-r36.log` 42/42?


## 2026-12-12 ??????????

- ??/??/???/history/????`runs/skill-protocol-check.log`?exit0?
- M=1/M=4 NICE???? macro????/??????????`runs/nice-m-check.log`?exit0?
- ? profile ?????Qwen3 tiny??`runs/fw-skill-lora-qwen.log`?`runs/fw-skill-full-qwen.log`?
- ???? + ?? initial program ???Qwen3??`runs/fw-skill-faults-lora-qwen.log`?`runs/fw-skill-faults-full-qwen.log`?
- ? run ? family x ? profile?`runs/six-run-skill-protocol.log`?6 ????????????
- ?? IF ?? envelope?`runs/if-labels-check.log`?29960 ??ID/question/content ???publication SHA ???style=0?
- ? family tiny LoRA/full ??/??/??/??/Adam/base ???`runs/three-family2.log`?
- ????????`runs/context-budget.log`????? tokenizer ?????
- ????????`runs/prepare-check.log`?10% ??/20 ? dev/M=4 bundle?
- ? 15/3/6 ? M=2/M=20 ?????????
