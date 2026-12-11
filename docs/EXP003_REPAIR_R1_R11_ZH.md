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
