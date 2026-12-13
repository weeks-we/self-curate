> Latest training/evaluation protocol: [3 epochs, save and evaluate every epoch checkpoint](THREE_EPOCH_PROTOCOL_ZH.md). 18 training branches, 54 epoch checkpoints, 228 benchmark results; all prior 1-epoch/final-only estimates are superseded. Remaining hyperparameters are unapproved.

> Current proof policy: valid reference proofs are retained for SFT; proof examples carry evaluation_eligible=false and are excluded from automatically graded development tasks. Earlier blanket proof-exclusion statements below are superseded. Full input length is prompt + answer + chat-template tokens, not answer tokens alone.

> Latest TACO split policy: development tasks come from train only, 50 per skill; test is reserved exclusively for final evaluation. Historical test-as-development instructions below are superseded.

> Latest math source: NuminaMath-1.5, hierarchical source/problem_type proportional sample of 50,000. See [current sampling protocol](MATH50K_STRATIFIED_ZH.md). The earlier external20k/enrichment description below is superseded.

> Current update: see [EXP001 update](EXP001_UPDATE_20261120_ZH.md). It supersedes the earlier math pool, random ratios, and development split timing below. Random now includes 30% and 50% (21 branches / 18 SFT / 84 evaluations). Math uses the fixed 20k question pool but needs reference-solution enrichment. Development splits are published AFTER EXP001; they are not independent validation for already exposed EXP001 checkpoints. Hyperparameters remain unapproved.

# 状态：普通任务迁移

## 本轮实现

- smolagents ToolCallingAgent 适配既有共享模型调用协议，三角色独立工具/历史/日志；固定业务 prompt 和工厂接口。
- 三领域原生数据/标签适配、静态准入、重复及题面隔离、超长排除账本、M1 适配。
- 固定 27 项官方来源 revision，工作站下载/导出、benchmark 清单、完整 EvalPlus 缓存、资产 seal 与服务器绑定。
- 普通任务 FSDP2/LoRA 后端、HF checkpoint 恢复、input/supervised token、loss、时间和显存日志。
- EXP001 15 分支的不可变选择、显式 mock/real、状态恢复与逐题/逐轮生成缓存；直接生成与官方判分分开。
- 新 Docker 分阶段构建及唯一 HANDOFF；旧 SWE 实验文档/交接退出。

## 本地验收边界

真实 TACO、Numina、Tulu 少量公开记录已取得并检查，数据不提交 Git。临时 CPU 检查验证原生标签到 M1、工具调用、费用统计、随机嵌套子集、中断恢复、重复启动与技能覆盖缺口。smoke 命令可在师兄机器重复执行，使用合成模型回复，不消耗 API。

已执行：34 项临时 CPU 检查；新 ordinary smoke 的 10 项验收；原有三外层/每层五内层 mock 回归（含独立进程恢复和 zip 校验）。另使用固定 revision 的真实 Qwen3.5-9B tokenizer，验证代码/数学/IF 各一条真实样本：总 token 1130/403/536，监督 token 390/302/486，答案正文掩码完全一致，thinking 为空。没有下载模型权重。

**尚不能宣称正式实验可直接放行：** 没有目标权重/GPU/Docker 正式运行；8 卡 FSDP2 保存/恢复、vLLM 线性注意力 LoRA、12 grader 容器及镜像依赖解算须实际验收。正式配置 approved=false。

## 科研/平台待确认

学习率与 batch 等训练参数；数学/IF 开发题的分组和持出数量；TACO 每技能 50 题的真实覆盖是否充分；题面改写污染复查；集群可否调用 Docker CPU grader。原生标签不代表 teacher 已重标，也不代表完整质量重执行。

用户后续明确数学先抽一部分：抽样规模/方法待商讨实现，不启动 Numina 全池训练。训练超参也未确认。

EXP002—004 目前为分开的宏观路线；真实动态实验、控制轨迹学习科研定义、baseline 选择及完整主表仍需按阶段实现和验收。


Latest implementation: 21-branch smoke passed after adding Random30/50. Fixed 20k source schema checked with two real records. Exact reference join, prompt-only SFT rejection, real-tokenizer answer length fields, and synthetic seven-skill 50-per-skill split/disjoint remainder passed CPU checks. No full real pool label distributions, paid teacher run, GPU training or container build performed.


Benchmark audit: see BENCHMARK_ENV_AUDIT_ZH.md. Fixed EvalPlus read import, full LaTeX gold parsing, IFBench read-only import path, preloaded IF resources, and separated BigCodeBench image binding. Docker is unavailable locally; full container acceptance remains pending. Twelve sample loading routes passed, four math gold samples and the official Olympiad judge passed CPU checks; IF keyword positive/negative tests passed but full resource/type coverage is not a completed container acceptance.


Proof-policy CPU acceptance: seven synthetic math skills, 60 evaluable + 5 proof examples per skill. All 350 development examples are non-proof; all 35 proofs remain in the future training pool. Real Qwen tokenizer character/token previews: coding n=1 ratio3.16; math n=10 ratio2.53; IF n=3 ratio5.41. These are small-sample estimates, not corpus statistics.

2026-11-20：取消Random50，统一3epoch；新增原生checkpoint训练曝光/有效输入token/监督token/墙钟计量，8rank求和并绑定恢复。测评单列生成与CPU判分计量；自动输出summary/training_costs/scores_wide/REPORT。NICE重做指导书是忽略的个人交接，使用用户确认Qwen3.5-9B，不修改邻居NICE代码。

本轮CPU验收：33项全流程smoke通过，含18分支/192结果/45成本行、恢复与幂等；生产计数器使用真实CPU tensor检查监督mask、模拟8rank归约、恢复offset，另核对45行epoch增量/48行宽表。结果zip含表格并通过CRC。验收凭据位于忽略的runs/checkpoint-accounting-acceptance-20261120。真实FSDP2/9B/vLLM/判分容器未在本机验证。

2026-11-21：benchmark只测最终epoch3，保存3份训练成本，EXP001为72结果，B短训12结果。官方审计修正IFBench loose主分、Multi-IF逐轮四指标均值、BCB调用完整官方evaluate并使用冻结本地题单。训练保留global32、启用fused AdamW/8对齐/固定global吞吐预检与FSDP2少重分片；真实GPU与容器待服务器验证。

本轮验收：12/12 HF固定revision/文件在线存在；CPU全流程33项通过（72测评、45训练成本行、断点与幂等）；IFBench/IFEval/Multi-IF指标数值fixture及BCB完整evaluate接入参数、离线注入、异常后恢复的mock检查通过。BCB真实执行、官方容器构建、GPU吞吐与FSDP2恢复仍待服务器。凭据：runs/benchmark-official-audit-20261121。

2026-11-21新增用户授权：NICE并入EXP001，20×4/3000/top-bottom1000、两档共享LR、1epoch、42/84/125保存。参考旧NICE r16/alpha32/batch8；通用SFT仍r32/alpha64/global32/3epoch。新增真实HF回放/独立GPU梯度、官方TACO沙箱适配、四分支全链路及环境梯度probe凭据。A执行完整实验，B仅环境/短训和NICE梯度检查。主LR草案1e-5/2e-5统一配置，未批准。


## 内置NICE本轮验收（2026-11-21）

22项完整CPU显式mock集成检查通过：共享两档LR、20/3000隔离、高低各1000、4分支/12节点/60评测、B只反向、普通132+NICE60、90+12训练成本行、断点/幂等与选样篡改拒绝。保留的普通基线/三角色隔离33项回归通过。

真实CPU小模型完成反向/有限差分、sum-vs-mean、流式投影对照已有NICE数学实现、base/LoRA权重不变、19零题仍计入20分母、sample-mean Trainer扩展与42/84/125保存回调。恢复/凭据用明确的文件fixture验证，非真实FSDP恢复。

发现并修复Windows短时文件占用造成原子替换失败：只对指定Win错误限次重试，故障注入验证旧状态不损坏，随后全流程重跑通过。结果zip含普通与NICE的报告/表格并通过CRC（247文件）。凭据见忽略的runs/integrated-nice-acceptance-20261121。

本机没有下载目标权重或运行GPU/Docker/真实TACO代码判分。B负责真实9B梯度和既有环境验收，A负责正式TACO参考解自检、80rollout与全量梯度、FSDP保存/恢复和所有节点真实测评；不能拿本地mock成绩作研究结论。

2026-11-21最终配置核查：[当前配置与待填项](CONFIGURATION_AUDIT_20261121_ZH.md)。修正roadmap Random30/NICE、NICE进度协议元数据和配置一致性校验；当前仍为未批准草案，真实容量/镜像/凭据由B/A验收。

本轮最终验收：26项配置一致性/非法覆写检查、22项NICE整合集成、33项原基线回归通过；CPU数值和恢复凭据校验复查通过。配置快照和凭据位于忽略的runs/final-configuration-audit-20261121。仍未在本机执行真实9B/GPU/Docker；科研超参整体保持draft/approved=false。当前launcher为单机8卡，多节点部署需单独适配。


2026-11-21：用户授权按经验选择EXP001/NICE专用配方：LR5e-5/1e-4，两路各4卡FSDP2；global32/8不变；异步CPU判分、LoRA热切与owned进程取消。三个base镜像锁linux/amd64 digest。CPU33项smoke、22项全矩阵/恢复、26项配置检查和真实微型CPU反向通过；真实GPU/Docker仍需B验收。详细依据和全参数见EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md。

2026-11-21用户更新：EXP001三个epoch checkpoint均测benchmark，epoch3主报告；不改变训练超参或NICE节点。常规372＋NICE60＝432测评记录。

2026-11-21长度与预算核查：真实Qwen tokenizer测TACO/IF全池与Numina2000窗口样本；8192先保留，prepare新增长度排除前精确分布。12个benchmark分项预算，区分官方runner默认、模型示例和项目fallback；真实生成检查每轮全历史窗口。缺Numina监督文本明确排除。见TRAINING_LENGTH_AND_BENCHMARK_BUDGETS_ZH.md。

2026-11-21再次配置核对：18项必需HF来源有URL/revision。修复finalize对三epoch矩阵的数量适配；修复原生IF约束空格／别名、复合标签与未知标签显式复核。IF29980全量映射九类、无缺标；math probability／IF style及少量数学Other补标仍需口径确定，尚未修改taxonomy提案。见EXP001_READINESS_CHECKLIST_ZH.md。

2026-11-21用户最终标签口径：保留预设Coding8／数学7／IF10，未映射先不补标。配置native_only、teacher禁用；finalize把未映射排除出按技能开发集并保留训练池，零覆盖技能保留、50题不足仍显式报告。9项专项CPU检查通过；对应关系见NATIVE_SKILL_MAPPING_ZH.md。

2026-11-21用户纠正部署：A与B异地；A独立从零准备工作站／集群环境及本机验收，B只提前测试／反馈。重写完整交接，移除跨地点共享资产／B凭据前置要求；实际验收门继续保留但由运行地点自身生成，接口字段不变。


## 2026-11-21 EXP001 full-parameter redesign

User-authorized full SFT/LR1e-6,5e-6; per-method1/3/2epoch; grouped training/evaluation/retirement with crash receipts; GSM record IDs and MultiIF896/13 scope fixed. NICE auxiliary4epoch warmup/last-only named Adam/max subtask with explicit CountSketch approximation; rollout count pending formal gate. See EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md and current A/B handoffs. CPU tests passed; no real GPU/container/full-source acceptance claim.


## 2026-11-21 LR evidence and confirmed rollout

Expanded primary-source review updates EXP001/NICE subset learning rates to5e-6/1e-5; warmup remains5e-6. User confirmed20NICE rollouts/task (400total). All saved epoch results remain in reports. Ordinary trained branches finish/grade/retire before Initial once per domain. Keep per-branch train/evaluate/cleanup; grouping10/20/30 does not remove checkpoint weight loads and increases peak storage. CPU acceptance must be repeated on fresh plans.


## 2026-11-21 Initial-first final experiment order

User supersedes the previous Initial-last order: workstation preparation and local smoke, Initial all12 benchmarks on8GPU replicas with a durable hard gate, ordinary Full/Random training/every-epoch evaluation, coding NICE last. Remove B handoff and rename formal handoff toHANDOFF_EXP001_ZH.md. Keep native full-state resume and result/cleanup replay. Time-ID run/session logs and real-only8GPU NVML telemetry added; bundle now retains rank training logs while excluding weights/caches. CPU tests are not real GPU/container acceptance.

## 2026-11-22 Baseline subsystem (CPU acceptance only)

Added `src/self_curate/baselines/` (Ours unchanged), `configs/baselines/`
(transferred_core B=3 and native_reference B=15), `scripts/baselines/`, and
`docs/baselines/` (upstream audit, alignment, deviations, compatibility, data
audit, call graph, reproduce, 405-row pending matrix, smoke record).

35/35 temporary CPU checks passed: pool checksum/split, exact-K, deterministic
tie-break, IFD formula/threshold, LESS Adam formula + matching, NICE weighting/
rejection/fallback, UDS nuclear norm/FastJL/padding/queue/resume, budget
stoppers, append-only ledger, publication marker, config gates, search budget,
quota adapter, Claude broker, CLI end-to-end and replay hash equality. Scripts
and outputs stay in ignored `runs/baselines-cpu-check-20261122/`.

Status: implemented/reference-checked for the arithmetic; **not**
`smoke_passed` on any real model. Blockers: target weights, GPU/FSDP2, verifier
containers, SAE/MONA assets, controller endpoint, Claude CLI/credentials.
`upstream.lock.json` records repo+commit+read files but `sha256_persisted=false`
(the bulk hash fetch timed out locally); run the `lock` command on a host with
reliable network before relying on byte identity.

## 2026-11-23 Baseline gap closure (second pass)

Second pass over the first delivery against the handoff, requested by the user.
Filled what was interface-only or unaccounted:

- upstream.lock.json v2: GitHub tree API git-blob-sha (sha1 object id) + size for
  27 files at the pinned commits, LICENSE blob included; no vendoring; sha256
  remains an explicit `--fetch-content` option.
- LESS checkpoint weights verified from `less/scripts/data_selection/matching.sh`
  and `run/unnormalized_grad/matching.sh`: **epoch-average learning rate**,
  renormalized by matching.py. The official example uses unnormalized gradients,
  so normalization is now an explicit switch with its own deviation id.
- New modules: `canonical.py` (canonical JSONL/manifest, verifier coverage),
  `evaluation.py` (existing-checker registry + pass/wrong/failed/unsupported/
  timeout protocol), `training.py` (M0 lineage + job verification, no adapter or
  resume), `costs.py` (cold/warm/final-test views), `autoselection/sae.py`
  (identity validation), `claude_code/workspace.py` (workspace materialization,
  final test never visible), `uds/planning.py` (effective update batch + logits
  capacity preflight).
- Ledger: exclusive single-writer lock, `cache_hit`; select runs inside the lock
  and publishes a cost report.
- CPU acceptance 36 -> 48 checks, all passing (temp scripts under ignored runs/).

Still blocked, unchanged: target weights, GPU/FSDP2, verifier containers, SAE
assets, controller endpoint, Claude CLI/credentials. No method is
`experiment_completed`; no result table is filled.

## 2026-11-23 Cluster/offline adaptation (user request)

Delivery will run on a company cluster with poor network, so the baseline
subsystem is now offline-first:

- Two images, both based on digests already pinned in
  configs/ordinary/environment-lock.json: `docker/Dockerfile.baselines` (CPU,
  numpy only, for audit/plan/select/canonicalize/costs/matrix) and the existing
  GPU target in `docker/Dockerfile` (SFT, IFD proxy, UDS). Grader images are the
  project's existing ones; nothing new is invented for grading.
- `baselines/offline.py`: SELF_CURATE_OFFLINE gates network operations (upstream
  lock refresh, asset preparation, Claude CLI) and sets HF offline vars before
  any model import.
- `baselines/assets.py` + `assets --prepare`: resolves a commit sha (branch names
  refused), snapshots into a directory, records per-file sha256 and a tree hash.
- `baselines/deployment.py` + `deploy --init/--verify`: manifest of code/config/
  assets/image-tar hashes; verification requires the offline env and fails on any
  missing or changed file.
- `cluster/`: build/save images, assemble bundle, load images, run select/train
  with `--network none`, plus Slurm/Apptainer templates. No cluster specifics are
  hard-coded.
- Receipt determinism fixed: wall-clock fields stay in metrics.json and no longer
  enter the receipt hash.
- CPU checks 48 -> 53, all passing. Image build, multi-node FSDP2/NCCL and
  Apptainer remain unverified here (no Docker on this machine).

## 2026-11-23 Reuse EXP001 Full/Random; revised scope

User already ran Full and Random-static, so they are no longer part of the
baseline rerun. `experiment.reused_results` records them with source=EXP001;
`matrix` emits `status=reused` rows instead of pending ones (357 rows: 351
pending + 6 reused). A method cannot be both enabled and reused; the config
validator rejects that. `budget.online_reference_receipt` is the B-track token
reference and only blocks dynamic methods, not static selection. The adapters
remain in the code so a deliberate rerun is still possible, but they are not in
the default plan.

## 2026-11-24 GPU-runnable baseline collectors

Closed the "only math, no producer" gap:

- `baselines/gpu.py`: local-only model/tokenizer loading, CUDA preflight, exact
  training renderer reuse.
- `less/warmup.py` + `less/collector.py` + `less/projection.py`: LoRA warmup with
  named Adam moments, per-sample backward, Adam direction, GPU CountSketch,
  normalized feature cache, dev reference gradients. CLI: `warmup-less`,
  `collect-less`; also emits a `features-manifest.json` for `select --method less`.
- `nice/collector.py` + `reward_gradient.kept_weights` + `scripts/baselines/
  collect_nice_taco.py`: TACO MC20 rollouts with the pinned checker, reward-weighted
  sum-NLL gradient at the same checkpoint, projected dev features, all-zero
  reward refusal.
- `uds/trainer.py` + an optional `cfg['uds']` branch in `training.ordinary`:
  candidate no-grad forward, top-k, selected-only backward, accounting callback;
  EXP001 behavior unchanged when the block is absent.
- `autoselection/features.py`: IFD/varentropy pass-through + n-gram entropy + AST
  branching proxy, so AutoSelection-K runs without an SAE.
- `integration.py`: ID join of a selection back to raw records, subpool helper,
  and `make-plan` that emits the ordinary `plan.json` consumed by the existing
  `ServerBackend` train/evaluate pipeline (Initial gate included).
- `gpu-preflight` and `docs/baselines/cluster_runbook.md` with exact cluster
  commands.

CPU acceptance 53 -> 62 checks, all passing. Still not run on GPU: real FSDP2
UDS step, real 9B LESS/NICE numerics, TACO rollout wall time.


## 2026-11-24 当前运行与baseline交付对齐

用户确认EXP001正在服务器运行，保留现场冻结快照和原run；本地模板approved=false不代表服务器未启动。文档入口统一到docs/README.md，baseline当前阻断与交付见baselines/HANDOFF_LOCAL_SERVER_ZH.md。本次修正LESS导入、checkpoint结果键及baseline逐epoch测评声明；不将历史CPU记录作为当前验收。UDS恢复/padding/预算、LESS开发隔离、计划契约和集群启动仍待闭合，不得仅因缺GPU而认定代码已准备完成。

## 本轮实际检查结果

使用D:/Anaconda/python.exe（Python3.12.4、torch2.5.1+cpu）。baseline CLI help、status、doctor均已执行；doctor明确报告模板缺正式模型/预算等字段。五项针对性CPU检查通过：baseline全部Python语法、文档涉及子命令、LESS公共renderer导入、三epoch测评声明、UDS纯子集helper。检查日志在runs/doc-baseline-alignment-20261124/。

保留的ordinary smoke已尝试执行，在角色检查处因缺smolagents依赖失败；不能报告完整smoke通过。未安装依赖或联网下载，未执行服务器preflight/GPU/FSDP2/vLLM/Docker。git diff --check通过；检查目录已确认被忽略。以上不证明完整baseline训练链已可运行，仍按本文件阻断项交接。## 2026-11-24 Blocker closure per HANDOFF_LOCAL_SERVER_ZH

Closed locally: UDS checkpoint state/queue/budget and padding mask; isolated
LESS selection_dev/warmup/candidate split and collector wiring; make-plan now
reuses an approved ordinary trainer config and was executed end-to-end with the
mock backend (Initial + branch + all-epoch evaluation + cleanup); cluster
run_train now calls the ordinary backend instead of hand-rolled torchrun; reuse
of Full/Random requires a verified receipt (`check-reuse`). NICE baseline keeps
its own entry and manifest fields. GPU/FSDP2/vLLM/grader-container acceptance
remains on-site; see docs/baselines/BLOCKER_CLOSURE_20261124.md. CPU checks
66/66.

## 2026-11-24 Review fixes (codex findings)

- Split leakage: remaining pools now exclude the development question_hash and
  source family, not just IDs; warmup/candidate also exclude each other's
  questions/families (relaxation is explicit and recorded). A six-sibling pool
  is reproduced in the CPU checks: siblings never leave the dev role.
- Cluster entry: run_train/slurm/docs now call the actual `ordinary run`
  subcommand; a static check rejects `ordinary execute`.
- UDS multi-rank resume: per-rank `uds-state-rank<rank>.json` is written and read;
  a shared file would change the sampling trace and is refused.
- UDS sample IDs: encoding/collator now carry `sample_id`, the trainer pops it
  before model forward and records the exact selected IDs.
- Public changes: workflow.py gained a default-true `label_publication` switch
  (baseline plans set false); training/ordinary.py gained the optional UDS branch
  and sample_id column. EXP001 plans/configs are unchanged, but this is public
  code and needs review before merge.
CPU checks 69/69; GPU/FSDP2 remains on-site.

## 2026-11-24 UDS chain review fixes

- Mask: attention_mask is detached/moved to CPU before numpy conversion; this was
  a real GPU-only failure and is now covered by a tensor-mask check.
- training_step: num_items_in_batch (positional or keyword) is passed only as a
  keyword to compute_loss; return_outputs stays False. A fake Trainer reproduces
  the previous tuple failure and now passes.
- Budget vs epoch publishing: UDS saves at token-progress fractions, forces a
  final save on budget stop, and training.ordinary collects actual checkpoints as
  progress-01.. (`collect_dynamic`). parallel_run has a UDS-only branch that
  evaluates progress nodes instead of requiring epochs 1..N.
- Public changes now also include parallel_run.py (UDS branch). All public edits
  are listed in BLOCKER_CLOSURE_20261124.md for review.
CPU checks 72/72; GPU/FSDP2 resume remains on-site.

## 2026-11-25 UDS chain closure

- ServerBackend now builds stages through build_training_stages, preserving node,
  token_progress, spent_response_tokens and token_budget into evaluation; reporting
  accepts progress-NN nodes and marks the last node primary.
- Budget status is strict: uds-summary records reached/insufficient/not_configured,
  shortfall, overrun, last_optimizer_step and tail batches. Incomplete runs publish
  complete.json with status=incomplete_budget, evaluate progress nodes but never
  retire checkpoints.
- Stop is honored only at a gradient-accumulation boundary; the crossed-budget
  overrun is recorded. Loss uses selected supervised tokens, not candidate counts.
  planned_update_batch enforces world*selected*accum == global_batch_size; tail
  batches are recorded.
- Combination mock passed for reached and insufficient budgets; missing rank state,
  missing cost, incomplete retirement, resume skip, tampered results and interrupted
  cleanup are covered by checks. 81/81 CPU checks pass.
- Retained ordinary smoke exits 1 because smolagents is absent
  (runs/ordinary-regression-20261125.log); reported blocked, not passed.
Public changes: workflow.py incomplete status/label switch, parallel_run.py UDS
progress branch, backend.py stage builder, reporting.py progress nodes,
training/ordinary.py UDS branch/sample_id/budget. Review before merge.

## 2026-11-25 Accumulation boundary and all-rank state

- Boundary: global_step counts optimizer updates, not microbatches. UDS now uses
  Accelerate sync_gradients (fallback: microbatch counter) and stops only after a
  complete update; accumulation=4 test stops at microbatch 4, not update 16.
- collect_dynamic now requires every rank's uds-state-rank<rank>.json, matching
  step, budget, spent tokens and selector identity; any missing/mismatch refuses
  evaluation/publication/cleanup.
- Plan-time UDS validation: response_token_budget must be set; selected*accum*world
  must equal global_batch_size.
- LESS: dev file checked for sibling question_hash/source family against the
  candidate pool; checkpoint content hash is part of the feature cache key.
- UDS tail batch count persisted in selector state.
CPU checks 83/83. Ordinary smoke still blocked by missing smolagents
(runs/ordinary-regression-20261125.log, exit 1). No GPU/Docker.


## 2026-11-25 实验阶段合并

用户决定原EXP002动态消融与原EXP003控制学习/baseline合并为EXP002；原EXP004改为EXP003完整主表。保留子实验原模型/领域范围，3外层×5内层仍为拟定值；不自动批准新训练协议。已更新路线JSON、阶段说明、总入口和HANDOFF_EXP002_EXP003_ZH.md，盘点已有prompt/runtime/search/refresh/outer接口及未接线的普通任务控制学习/实验调度。仅文档与路线元数据修改，EXP001运行配置未改，未运行GPU或新实验。


## 2026-11-25 控制学习延期

用户要求实验二暂不加入控制轨迹学习。EXP002只保留动态性消融与baseline比较；EXP003保持补齐完整框架主表，不自动接收控制学习。已同步路线与交接，保留角色记忆、审计日志和任务SFT；不改prompt/runtime或删除通用curation接口。


## 2026-11-25 baseline控制组移除

按用户要求移除Random-dynamic/Fixed-policy-refresh/Frozen-controller待跑项；Full/Random仅引用EXP001结果，不新增训练。V0/V1/V3保留为9B coding的Ours消融，UDS仍独立保留。配置enabled和方法块、路线补跑任务与静态矩阵已同步；历史适配器保留，不动EXP001实现。


## 2026-11-25 EXP002 口径部分冻结

用户确认：Ours 消融仅 Qwen3.5-9B x coding，V0/V1/V3，3 外层 x 每轮 5 次内层尝试；返回历史最好可行方案及其实际评价清单，训练不重抽；跨轮禁止重复训练已曝光数据；seed 42，LR 5e-6/1e-5 独立运行不切换；开发集从标签确认训练源持出并冻结；接受须严格优于当前已接受模型；不做控制轨迹学习。Baseline：三模型 x coding/math/IF，搜索预算逐方法按原论文/锁定实现，Full/Random 仅复用 EXP001 已验证回执，最终只测预定节点。

仍未定（保持待定）：dev 指标/聚合/最小改善/退化限制；拒绝后下一轮安排；比例分母（初始池或剩余未曝光池）；候选 SFT 曝光计账；dev 是否拆 selection/accept；选数比例与 epoch（待 EXP001）；内层 NICE 或候选 SFT；AutoSelection 用 B=15 还是 B=3/5；Random-recipe 是否保留；Claude Code 预算；NICE MC；UDS token 预算参考单轮还是三轮。

已更新：docs/EXP002_ORDINARY_ZH.md、docs/HANDOFF_EXP002_EXP003_ZH.md、configs/ordinary/roadmap.json、docs/baselines/{README,paper_repo_alignment,deviations,gap_audit,SEARCH_BUDGETS_ZH,UDS_METHOD_ZH}.md、configs/baselines/exp-baselines.json。仅文档与配置元数据；未启动训练，未修改 EXP001 快照。本轮实际检查：roadmap.json 可解析、baseline 配置可加载（pending 项正常列出），未运行 GPU/训练。


## 2026-11-25 EXP002 口径收紧与原文对齐

用户决定：移除 Random-recipe（正式清单、methods.enabled、待跑矩阵、预算表；独立实现删除，AutoSelection 公共代码保留，历史不改写）。LESS/NICE/UDS 回到原文口径：LESS 保留 warmup 5%×4 checkpoint、Adam 方向、Rademacher 8192、train adam/dev sgd、epoch 平均 LR 权重、组内 mean 组间 max；NICE 每个 warmup checkpoint 各自 rollout 与梯度、Rademacher 8192、行 L2、组均值再最大，不再继承 EXP001 单 checkpoint/CountSketch；UDS 保持在线核范数+队列+top-k，按 epoch 停止，取消强制 Ours token 预算门禁，token 只记账。Ours：V0/V1 不做内层搜索，V3 每轮最多 5 次；每轮预算=总预算÷3、以初始冻结池为分母、三轮取整后总和准确；跨轮只用未曝光数据；dev 按 NICE/候选 SFT 两种情形拆分，最终 benchmark 始终隔离。

修改：baselines/registry.py、controls/{__init__,random_recipe}.py、cli.py、integration.py、less/{projection,collector}.py、scripts/baselines/collect_nice_taco.py、training/ordinary.py、configs/baselines/exp-baselines{,-native}.json、configs/ordinary/roadmap.json；docs/EXP002_ORDINARY_ZH.md、HANDOFF_EXP002_EXP003_ZH.md、baselines/{README,SEARCH_BUDGETS_ZH,paper_repo_alignment,deviations,gap_audit,cluster_runbook}.md、新增 baselines/ORIGINAL_ALIGNMENT_ZH.md。

本轮检查：compileall 通过；两个 baseline 配置可加载且无 random_recipe；TorchRademacher 形状/确定性/线性通过（CPU）；CLI 新参数可解析；status 列表无 random_recipe。未运行 GPU、真实训练或 EXP002；历史 83 项检查不作为本轮证据。


## 2026-11-25 Controller 身份、硬预算与 Claude 一次性选数

AutoSelection 原文 controller 是 OpenAI-compatible chat endpoint（`LLM_MODEL`，`THINKING_MODEL` 默认同值；脚本默认 `gpt-4o-mini`），承担提议/总结/排序，仓库不固定具体模型；固定池信号由本地 SAE/IFD/缓存计算，不付费标注全池。Claude Code 定位为一次性数据选择器：每个数据集只选一次，选择与模型无关，三模型复用同一份 ID，选完直接训练，不做候选 SFT 反馈。运行前必须设置 hard USD/token/turn/read 预算；每次搜索写 controller_call（input/output/cache tokens、费用、累计、budget_status），超预算或未报告费用即失败；只允许有界读取，禁止付费标注/改写全池。

代码：claude_code/launcher.py 强制 max_cost_usd、单数据集搜索次数、费用核验与 token/费用账本；prompt_template.py 明确一次性、模型无关、不标注全池；configs 增加 controller 身份、计费路径与硬上限字段。检查：compileall、配置加载、无预算拒绝启动、prompt 需硬预算、一次性文案通过。未运行真实 CLI/API，未产生费用。


## 2026-11-25 Lopt 任务协议与初始程序口径

用户决定：初始程序在初始模型开发集测评后，经固定模板、Lopt、确定性校验后冻结，同一 (model, domain) 配对只生成一次，V0/V1/V3 共用，记录 model/dev-result/prompt/program hash。后续轮次按“当前已接受模型测评→固定模板+历史→Lopt 主攻技能与方针→系统校验并绑定刷新→只刷新相关未曝光指标”执行；V0 程序/指标均固定，V1 程序固定、按主攻技能刷新，V3 可改程序且同 V1 刷新、每轮≤5 次。Lopt 拆为 initial_program / round_policy / inner_revision 三任务，输出 schema 校验，禁止自由文本猜技能、禁止执行未绑定刷新。接受需同时满足总体 dev 与主攻方向提升；阈值、多技能规则、拒绝后流程、内层 NICE/SFT 仍待定。报告 3 轮最终已接受模型，不按 benchmark 选 checkpoint。

新增 configs/ordinary/prompts/lopt_tasks.json、lopt_tasks.lock.json、docs/EXP002_LOPT_PROMPTS_ZH.md、src/self_curate/agents/lopt_tasks.py；更新 lopt.json、roadmap、EXP002 文档与 handoff。已实现协议加载/ProgramSpec 校验/技能目录校验/V3 parent 校验；外层 coordinator、refresh 绑定、V0/V1 无搜索调度、接受判定尚未接线。CPU 检查：协议+lock hash 一致、策略未知/空技能拒绝、初始程序 parent/未知算子拒绝、V3 模式/attempt/parent hash 拒绝、roadmap 字段解析通过。未启动实验、未改 EXP001 快照。


## 2026-11-27 V1 方向、Length、LESS/NICE/UDS/AutoSelection 对照

V1 取消 round_policy：方向只从合法 ProgramSpec 的显式技能 ID 解析，冻结 SkillDirection(skills, program_hash, source, direction_hash)，各轮复用；无显式技能时确定性回退完整技能目录并记录。新增 search/skill_direction.py 与 CPU 检查；prompt loader 兼容 tasks_config/task_ids 并更新 lopt 协议。Length 保留为独立控制组，定义不变，新增长度分布与监督 token 统计。LESS/NICE 投影改为 trak 官方适配，trak 缺失即阻断，自写 dense 仅为显式变体；NICE MC 明确 coding=500、math/IF=20（adapted）。AutoSelection 正式入口拒绝 mock，CLI 仅 --mock 显式路径；新增不可变 selection identity 与复用校验。UDS 用真实 uds_training_step + 小 torch 模型验证候选前向/top-k/选中梯度/token 计数。

检查：compileall agents/baselines/search；prompt lock、V1 技能、trak 阻断、AutoSelection gate、reuse identity、UDS step、配置字段均通过。未安装 trak/transformers，未跑 HF Trainer/FSDP2、真实 rollouts、真实 controller/API、GPU。共同训练/测评链截断问题未定位，未调整选数算法。

## 2026-11-27 V1 完整流程、MC20 与 AutoSelection 接线

V1 已实现完整 3 轮状态机（experiments/ordinary/v1_experiment.py）：冻结程序→选数→SFT→刷新冻结技能方向→下一轮；不做接受/回退，模型直接接续；跨轮排除已曝光；每轮预算=总/3，三轮取整总和准确；记录模型身份、指标版本、批次、曝光、成本；resume 不重训。V0/V3 接受机制未改。NICE 实验二与 Ours 内层统一 MC=20，配置与采集 CLI 均强制，非 20 需显式 override。AutoSelection 新增 controller 适配器、正式 runner 与 run-autoselection 入口，mock 仅显式测试。新增不可变选集发布/消费，CLI select 发布 artifact，workflow 训练前校验顺序与身份。

检查：V1 fixture m0→m1→m2→m3、程序 hash 不变、预算拆分、刷新方向、无重复、resume 不重训；AutoSelection 录制 controller + synthetic evaluator 完成 3 次评价与发布、resume 不重复；CLI length/auto 产出 artifact，job 顺序/身份校验与错误拒绝；NICE 配置全 20。未运行真实 controller/API、HF Trainer/FSDP2、真实 rollouts、GPU。

## 2026-11-27 V1 工厂、AutoSelection 适配器与选集链路

V1 生产工厂 v1_factory.py 已接 execute_program（ProgramSelector）、ordinary backend（BackendTrainer）和 FocusedRefreshService（RefreshAdapter），状态机仍由 v1_experiment 执行，无接受/回退。AutoSelection 新增 openai-compatible controller、OrdinaryCandidateBroker（每次 M0 独立候选训练）、broker_entry（ServerBackend + 冻结 dev evaluator）与 run-autoselection CLI；缺凭据/资产只阻断执行。selection artifact 已接入 CLI select、make-plan（job 携带 identity）和 workflow 训练前校验。新增 AutoSelection 原算法逐项差异文档，明确未实现 LHS warmup、完整算子目录、MONA/18 维状态。

检查：v1_factory trainer 用 MockBackend 验证；openai controller 缺凭据阻断；V1 三轮/resume；Auto 录制 controller + synthetic evaluator；CLI length/auto→artifact→make-plan→job 顺序/身份校验。真实 endpoint/API、SAE、候选 SFT/dev、GPU 未运行。

## 2026-11-27 AutoSelection 上游源码接入

已按锁定 commit 28be1ff 下载上游到 runs/vendor（ignored），读取 README；该 commit 无 LICENSE 文件，授权需现场确认。追踪主脚本确认实际搜索为 MCTSSearchLoop，而非简化 BudgetedRecipeSearch。新增 upstream_mcts.py：运行期加入 vendored src，直接调用 MCTSSearchLoop、generate_lhs_seeds、ANOVARegressor 与重启逻辑；固定池 executor、BrokerBackedEvaluator、可注入上游 LLM agents。run-autoselection 默认 engine=upstream，本地行为需显式 --allow-deterministic-agents，真实 LLM 需 --agents-module。新增接线表与更新差异表；仍缺 18 维状态、SAE/MONA、完整算子目录与真实 controller/broker。

检查：本地 upstream MCTS 3 次评价、LHS warmup、GP/UCB、最终 recipe/选集发布；V1、artifact→make-plan→job、CLI 检查继续通过。未运行真实 API/GPU。

## 2026-11-27 AutoSelection 上游状态/算子/agent 与离线锁

已将上游源码 vendored 到 runs/vendor 并加锁文件 configs/baselines/autoselection_upstream.lock.json（commit、zip sha256、关键文件 sha256、无 LICENSE 声明）。运行前 upstream_lock.verify 校验目录名与文件 hash，缺源码/commit 不符直接拒绝。FixedPoolExecutor 改为直接使用上游 build_default_operator_registry 与 DataStateComputer，执行完整算子并输出上游状态向量；MonaStateAdapter 接 MonaScorer/SparseFeatureCache，缺资产阻断真实运行；agents_factory 用官方 ActionLLM/FeedbackLLM/SelectionLLM + LLMConfig，run-autoselection 默认使用，本地假 HTTP 验证 Action agent 提案。

检查：上游 MCTSSearchLoop 3 次评价（LHS/GP/UCB/reseed）、算子与状态计算、官方 agents 假 HTTP、lock 校验与错误目录拒绝、V1 factory、artifact→make-plan→job 通过。未运行真实 API/SAE/GPU。

## 2026-11-27 最终本地成功路径检查

官方 Action/Feedback/Selection 三 agent 均在假 HTTP 下实际生成请求与解析；Action→Feedback→Selection 接入上游 MCTSSearchLoop 完成 4 次评价。失败路径：Feedback 传输失败返回空、Selection 非法 JSON 回退策略、Action 非法 JSON 显式失败；正式路径缺 openai 包 ImportError，openai_offline 仅显式环境启用。MONA/SAE 用 synthetic 小 fixture 经真实适配器/官方 MonaScorer/operator/DataStateComputer 跑通，边界为非真实模型结构。上游 lock 扩为全树 97 文件 + catalog；非关键/ catalog /缺文件篡改均拒绝。V1 状态机/训练/刷新/恢复已验；生产 context_for_round 与 refresh→下一轮 context 仍是代码缺口。

检查脚本与记录：runs/exp002-final-checks.md、check_agents_full.py、check_agents_failure.py、check_mona_fixture.py、check_upstream_tamper.py。未运行真实 API/SAE/GPU。

## 2026-11-27 V1 数据流、信号与成本回执

新增 preparation/pool_m1.py：冻结池经现有 ordinary_m1.to_m1 转 TrajectoryRecord，再建 MetricView；fixture 20 行通过。新增 preparation/signal_fixture.py：make_signal/attach_signals 生成模型版本相关 NLL/entropy，重建 MetricView；round-1/round-2 指标值和 ModelRef hash 均变化。V1ContextBuilder 不再用 refresh eligible_ids 限制候选范围，refresh 只更新指标版本；候选由固定程序+未曝光决定。BackendTrainer 读 checkpoint training-cost.json，记录 path+sha，resume 校验后复用。FrozenDevEvaluator 按 benchmark 名称、task-file sha 与 final identity 拒绝 dev/final 混用。Superfiltering coverage 改为 GPT-2 tokenizer 计数，并注明 scorable≥K 仅为必要条件。

检查：runs/run_final_checks.py 11 项 returncode 全 0；新增 pool_m1、signal_flow、dev_evaluator。未运行真实 tokenizer/forward/SAE/API/GPU。


## 2026-11-27 ???????V1??????????smoke

??????????????Full/Random????????EXP001?????????????????

- V1???CPU??????V1Runner?ProgramSelector?V1ContextBuilder?BackendTrainer?RefreshAdapter?FocusedRefreshService?SignalService?????????tiny CPU??????9B/FSDP2???
- ?????????Adam??????????Runner/context/adapter???optimizer??????????????????optimizer??????Adam????/????????training_order???
- ??????????????hash?MetricSnapshot?????????????????tokenization????????????????????????????????????
- ??????M1????JSONL???checksum????????snapshot????????view???snapshot??????????????????????raw NLL/entropy?????CDF??????
- ???????????native job???/??/???step????optimizer?scheduler??rank RNG?????checkpoint????????????????????????????
- ?????manifest??/???snapshot?????????/??/????rank RNG???????????????approved AutoSelection??????????????/endpoint???????
- ???????synthetic??Length????29?CPU??????????exit7????exit1?????snapshot?????????????????
- ordinary smoke????????mock??/??/???????????ModuleNotFoundError: smolagents??1?????????????????????GPU/???????API?
- ?????LESS/NICE?????????baseline???????????????????????3?5????EXP001????/???????Git????

???`runs/v1-closure-20261127-220310/regression-final/`?`targeted-final.log`?`failure-injection/exit.log`????????????????


## 2026-11-30 ? Coding EOS supervision correction
Implemented ordinary training-only supervision of the existing assistant native EOS with exact template/offset validation, unchanged input_ids and shared M1 masks. Added supervision-policy-bound native jobs and content-addressed Arrow cache identity. Added dedicated dual-LR (one invocation per branch) Coding Random5 retraining driver and docs/HANDOFF_CODING_EOT_RETRAIN_ZH.md. Synthetic CPU checks verify sole assistant-EOS label addition, user framing exclusion, causal EOS gradient, overlength/unknown framing rejection, dual-LR frozen-subset preparation and legacy-resume rejection. Real Qwen tokenizer/GPU/vLLM/grader validation remains server work. No EXP001 config/snapshot or Git submission changes.

Local final evidence: `runs/eot-supervision-20261130/results.json` records contract/orchestration and driver help exit0; explicit mock orchestration verifies two independent base branches, six stages, 24 evaluations and validated-result reuse on resume. compileall and git diff --check passed. No real tokenizer/model/GPU/container run performed.


## 2026-12-01 EXP001 Qwen3-4B rerun

User confirmed original Qwen3-4B non-thinking full SFT, LR5e-6/1e-5, AdamW weight_decay0.01, global32, complete input8192, seed42 and original per-method epochs including Random5. New explicit configs/sources/handoff preserve legacy profiles. Remove HumanEval+/MATH500/IFEval; add HMMT Feb2026 (MathArena33) and IFScale local single-attempt adaptation, no LCB Pro. All11 Initial before SFT; every epoch evaluated; final native checkpoint retained after verified intermediate cleanup. Ordinary independent single-GPU lanes (micro4 accum8; measured alternative2x16), original simplified NICE warmup/subset geometry preserved. New versioned seals/source-bindings avoid replacing old metadata. IFScale upstream coherence judge/retry is NOT reproduced; official prompt/rules plus deterministic keyword score only, no paid API. Environment is a derived-image recipe, real build/tokenizer/GPU acceptance remains server work. See docs/HANDOFF_EXP001_QWEN3_4B_ZH.md. No experiment/Git mutation executed.

Local acceptance for 2026-12-01 rerun: check.py exit0 (8 CPU groups including public mock 30 branches/60 nodes/231 evaluations and resume); check-contracts.py exit0 (4 contract groups including actual pinned HMMT33/IFScale250 preparation and single/two-rank RNG refusal). Both eight single-GPU and six-group [1,1,2,2,1,1] full-eight-GPU layouts preserve global32; freeze a measured layout on server. compileall/diff whitespace pass; original three legacy config/source files unchanged. Retained ordinary smoke rerun exit1, ModuleNotFoundError: smolagents, blocked. Evidence: runs/qwen3-rerun-review/{check-final,contracts,ordinary-smoke}.log. No real tokenizer/model/GPU/container acceptance claimed.


## 2026-12-01 Qwen3-4B audit corrections

User authorized direct fixes after the read-only audit. New rerun defaults now explicitly allocate six domain/LR groups over [1,1,2,2,1,1] GPUs; this is not a measured throughput claim. Global32/epochs/LRs/seed/input cap and benchmark protocol are unchanged. New source registry freezes all eleven benchmark denominators and rejects missing expected counts; Multi-IF validates all three user turns and corresponding constraint structures, saving exclusions. Retain HF CallbackHandler optimizer injection and fail on missing/empty actual groups. NICE adds model/data/config-bound named FP32 Adam state metadata, strict deterministic projection mode (CUDA repeat still pending), phase attempt allocated-GPU-time receipts and final-cumulative-only training cost aggregation. Failed/unknown worker attempts remain evidence; unknown running attempts block rather than fabricate cost. Derived GPU/grader image targets validate their own required modules. Legacy configs/runs untouched. See HANDOFF_EXP001_QWEN3_4B_ZH.md and EXP001_QWEN3_4B_AUDIT_FIXES_ZH.md for interfaces and final CPU evidence.


Final audit-fix CPU evidence (2026-12-01): `runs/qwen3-rerun-review/final-audit-20261201-120918/results.json`, all eight commands returncode0. Targeted8 groups; contracts4; ordinary mock30 branches/60 nodes/231 groups; NICE mock4 branches/12 nodes/48 groups plus auxiliary cost rows and completed-resume/tamper rejection; retained legacy smoke50 checks passes with ignored runs/cpu-deps and loopback NO_PROXY. Earlier missing-dependency/HTTP dependency/proxy502 logs retained, superseded by the successful final run. compileall/diff-check and legacy three-config no-diff pass. No real HF tokenizer, target weights, GPU, container build or paid API acceptance. DS review checklist: docs/EXP001_QWEN3_4B_AUDIT_FIXES_ZH.md.


## 2026-12-01 Qwen3-4B交付收尾

正式EXP001 NICE强制20题×20rollout；warmup数据/config预期hash传到worker使用点并核验。完成态必须匹配完整选集、四分支、12节点和48评测keys及completion计数。成本CSV增加increment/cumulative GPU小时；权威汇总仍只取每分支最终累计。吞吐预检覆盖单/双卡global32。handoff增加明确启动核对及旧NICE不可用新格式直接恢复的边界。未启动真实训练、GPU、容器或API；未提交Git。实际本轮检查记录另附，不继承历史通过结论。


2026-12-01最终收尾检查：`runs/qwen3-rerun-review/final-audit-20261201-125137/results.json`，targeted、contracts、ordinary mock、NICE mock、legacy smoke、compileall、diff-check、旧三配置无差异共8个命令全部退出0。NICE mock新增完整分支/评测/选集/节点缺失拒绝、错误completion计数、MC=10拒绝及实际worker核验语句的数据/config错误绑定拒绝。ordinary mock 30分支/60节点/231组；NICE 4分支/12节点/48组；旧ordinary smoke 50项通过。本地CPU与synthetic/mock结果，不代表GPU/真实模型/容器已验收。首次新增检查的Python包上下文错误日志保留，最终重跑已通过。未启动正式实验或提交Git。


## 2026-12-02 加载阶段资产/依赖补齐

用户要求新模型/benchmark加载时核对全部保留资产和原环境。download继续遍历固定lock全来源，新增HF文件/权重分片完整性检查；脏/缺失/错误revision的旧git资产不覆盖，使用revision独立副本。新增preparation-check CLI发布来源URL/缺项及目标环境模块/Transformers检查，失败exit1；不能替代seal/import/GPU smoke。EvalPlus支持--key mbpp_plus在新目录恢复缺失缓存。handoff新增完整检查、补下载、依赖修复、官方HF入口及离线边界。未实际下载模型/数据，未启动GPU/容器，未提交Git。


2026-12-02本轮检查：`runs/qwen3-rerun-review/preparation-final-20261202-045911/results.json`，inventory/recovery/contracts/CLI/compile/diff/旧三配置检查共7项exit0。恢复下载为显式mock，覆盖缺文件补齐、模型缺分片、缺依赖/错误版本、旧git副本保护、MBPP-only缓存恢复及重复复用；实际固定HMMT/IFScale prepare回归通过。未下载真实模型/数据，未运行GPU或容器。


## 2026-12-02 最终checkpoint按两LR择优存档

用户确认普通按同领域/方法最后epoch各benchmark主指标等权宏平均保留一个LR；NICE按最后节点high_mean-low_mean最大保留同LR配对，不含诊断。平分较小LR；阶段完整测完后择优清理，所有结果保留，selection/retirement回执先持久化，恢复不重训。最后15普通+2子集权重，warmup独立。新增checkpoint_selection生产模块，旧配置不启用。Initial仍先完成11项。未运行真实GPU/容器，未提交Git；本地实际检查证据另列。


2026-12-02择优存档最终验收：`runs/qwen3-rerun-review/final-audit-20261202-051229/results.json` 八个统一检查全部exit0，另 `checkpoint-selection.log` 数值/实际CPU临时文件清理检查exit0。验证普通宏平均胜者、NICE差最大同LR配对、诊断排除、删除授权后中断恢复、不重复清理及缺评测拒绝；普通30分支/60节点/231组与NICE4分支/12节点/48组mock及恢复通过，旧ordinary smoke50项通过。全部本地CPU/mock，不是GPU验收。

## 2026-12-02 EXP002 local production closure

Added a strict v2 LESS/NICE feature-manifest consumer (pool/ordered IDs, full identity, checkpoint content hashes, tensor checksums/shape/dtype, dev task identity, weights/rule and NICE sign receipt gates); collector-side manifest writing; AutoSelection API reservation/settlement with fake-HTTP success/overlimit/missing-usage/timeout checks; candidate-broker M0/order/cost/resume checks; V0 no-refresh mode; V1 `exp002` bundle entry; and a V3 orchestration contract (3x5 inner attempts, exact best BatchManifest, explicit acceptance). Local evidence: `runs/exp002-closure-final/results.json` (all listed checks exit0), `runs/run_final_checks.py` 29 checks exit0, ordinary smoke 50 checks exit0 with the isolated CPU deps, `compileall`/`git diff --check`/legacy config diff exit0. All are CPU/mock/fake-HTTP; no real model, GPU, container or paid API was run. EXP001 configs/runs were not changed.


## 2026-12-02 EXP002 local production closure (round 2)

API configuration is now user-key-only: `.env.example` contains `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`; endpoint/model/price/protection caps are project config values. `api-preflight` loads `.env` without printing values and validates model/endpoint/limits. AutoSelection uses the official OpenAI endpoint and exact `gpt-4o-mini-2024-07-18` with upstream `MAX_EVALUATIONS=15`, `N_LHS_SEEDS=3`, `STAGNATION_PATIENCE=4`; all Action/Feedback/Selection calls reserve/settle through one ledger with cache usage, unknown/timeout and overlimit gates. Claude uses exact `claude-sonnet-4-5-20250929`, one selection per dataset, $20/50-turn/100-read/$1M-input/$100k-output caps, and Anthropic API billing. Prices and verification dates are recorded in the config.

Warmup now writes `warmup-complete.json` with the checkpoint list, steps and interval average learning rates; LESS collector/CLI reads them automatically and refuses a missing/mismatched list. NICE collector writes per-checkpoint development task files and can run the real sign check in the same command. `nice/sign_check.py` recomputes reward x sequence-SUM-NLL gradients for every checkpoint/task, verifies different lengths, row-L2 normalization, multi-checkpoint aggregation, numeric equality and the opposite +log-p sign convention, then writes a non-circular receipt bound to features identity, checkpoint hashes, implementation hash and per-checkpoint task files. The consumer revalidates all of those bindings; synthetic receipts are rejected.

EXP002 bundle entry now actually executes V0/V1 with a local tiny CPU model (`execution=local_tiny`): checkpoint registration in the model store, three rounds, model continuation, refresh, V0 no-refresh, cost receipts and resume were exercised. V3 also has a production assembly in source: Lopt proposal (`propose_program`), `InnerSearch`, `BackendTrainer`, and deterministic acceptance, with saved attempt reuse on resume. Evidence: `runs/exp002-closure-final/results.json` all exit0 including final regressions, both bundle checks, NICE sign check, warmup metadata, API preflight and ordinary smoke 50/50. All evidence is CPU/mock/fake-HTTP; no real weights, GPU, Claude CLI, container or paid API was used.

## 2026-12-02 baseline short-test delivery

Added configs/baselines/short-test.json, scripts/baselines/prepare_short_test.py and docs/BASELINE_SHORT_TEST_ZH.md. Scope is coding-only Qwen3-4B selection/online/search engineering acceptance; no full EXP001 launch. Fixed native epoch warmup saves and optimizer LR trace, per-checkpoint fresh base loading, warmup content verification, optional epoch-based UDS budget gate, AutoSelection feature wrapper/value identity and baseline-to-ordinary broker configuration, per-candidate dev output separation and generation-only cost estimate basis, static selection pool fingerprint consistency, and file-only Claude prompt. NICE rollout generation uses Qwen-compatible chat formatting, concurrency one and actual sampled tokens including EOS.

Actual checks: retained 29-check CPU runner passed during this turn; new short-test bundle contract and warmup/NICE generation checks passed using explicit synthetic assets/CPU test doubles. No model download, GPU/container training or external API call executed locally. Final short-test verification receipts live under ignored runs/. Real assets, tokenizer/EOT, ServerBackend/FSDP2, checker isolation, official complete SAE/MONA features, API credentials/availability remain site acceptance tasks. No Git stage/commit/push/merge performed.

Short-test follow-up acceptance: six targeted checks returned 0 (bundle preparation, warmup/NICE generation, full-SFT candidate adapter=None, warmup metadata, feature identity, NICE feature chain); receipts in runs/baseline-short-verification-20261202-172635/. The bundle check also emitted a real CPU UDS make-plan with exactly Initial+one two-epoch coding job. Ordinary smoke was rerun at runs/baseline-short-ordinary-smoke-20261202.log and exited 1 because smolagents is absent; it is blocked, not passed. No GPU/API claim follows from these checks.


## 2026-12-02 baseline review fixes (five local gaps)

AutoSelection now persists each evaluated candidate as an immutable
`materialization-*.jsonl` plus `.manifest.json` with ordered IDs, per-row content
checksums, pool fingerprint, recipe identity and selection hash. Candidate SFT,
dev evaluation, search log and final selection consume that exact artifact; final
publication no longer calls `executor.run`, and evaluation is closed before
finalization. Resume validates the saved artifact; missing/tampered artifacts are
refused, not resampled. Tests cover an actual random upstream `truncate_samples`
recipe, broker/evaluator/final ID equality, resume without extra evaluation and
tamper rejection.

AutoSelection features are now `autoselection-features-v2`: scalar scores, MONA
per-task dictionaries and SAE sparse vectors retain their native structures, and
the adaptation layer maps them to the upstream paths (`metadata.extra.ifd.score`,
`varentropy.score`, `ngram_entropy.score`, `action_object.score`, MONA/SAE).
Action-object remains an explicitly labelled AST migration approximation. The
formal CLI requires this manifest and validates pool, checksums, finite values,
IDs and model/tokenizer/template/algorithm identities; a bare feature dict is
restricted to the unapproved test path.

Feature gates now check every current input row before each operator, not `any`.
Partial/missing features report operator, feature, count and bounded examples;
prior steps may legally remove rows before a later operator. Exact-K feasibility
is checked before evaluation/training.

`prepare_short_test.py` now derives the expected Qwen3-4B tokenizer/template
identity from the model asset and optional trusted preparation receipt, then
checks every frozen row. Old 9B, different template, mixed or missing identities
are rejected with a rebuild instruction; source TACO assets and the original pool
are not modified. The short-test docs include the new receipt/identity command.

Evidence: `runs/autoselection-review.log` (materialization/features/gates/manifest),
`runs/short-tokenizer-check.log`, `runs/review-final-checks.log` (30/30 exit0),
`runs/review-verify-short.log` (8/8 exit0), `runs/review-smoke-isolated.log`
(50/50 exit0) and `runs/review-smoke-base.log` (exit1, smolagents missing).
All local evidence is CPU/mock/synthetic; no real GPU/API/model/download.


Final review acceptance (2026-12-02): `runs/review-final-checks2.log` 30/30 exit0;
`runs/review-verify-short2.log` 8/8 exit0; `runs/autoselection-review.log` exit0;
`runs/short-tokenizer-check.log` exit0; `runs/review-smoke-isolated.log` 50/50 exit0;
`runs/review-smoke-base.log` remains exit1 with `ModuleNotFoundError: smolagents`
in the base interpreter (isolated CPU deps were not installed into it). No real
GPU/API/model/container acceptance claimed.

Final receipt refresh: runs/review-final-checks3.log (30/30 exit0), runs/review-verify-short3.log (8/8 exit0), runs/baseline-short-verification-20261202-184335/results.json, runs/autoselection-review.log, runs/short-tokenizer-check.log. Base interpreter smoke remains blocked by missing smolagents; isolated runs/qwen3-rerun-review/cpu-deps smoke passed 50/50.


2026-12-02: User requested lower baseline API limits. AutoSelection max_cost_usd=1 per search; Claude Code max_cost_usd=hard_budget_usd=5 per selection, in both baseline configs. Token/call limits unchanged. No API calls or existing run-ledger changes. Both configs loaded successfully in local validation.


2026-12-02: Claude Code selection now uses the explicit official model ID claude-sonnet-5-5 (Sonnet 5.5), per user request. Standard USD/MTok pricing: input 2, output 10, cache read 0.10, cache write 5m 2.50 / 1h 4 (official Claude pricing). Per-selection cap remains USD 5. No real API invocation; server must verify CLI/model access and record actual model/usage before selection. Existing generated configs/environment overrides require updating.


2026-12-02: Added explicit OpenCode Go short-test transport (DeepSeek V4.1 Flash controller; Claude Code / Haiku 5.5). Only OPENCODE_API_KEY is needed for newly generated short-test configs; formal GPT-4o-mini/Sonnet 5.5 configs unchanged. Authenticated model catalog validates availability/prices before inference; missing metadata blocks. Stable session headers, scoped Claude subprocess auth, token/call/USD caps retained. Go cost estimates are not cash-charge evidence. Localhost HTTP and mocked CLI validation only; no external inference or credentials used. See BASELINE_SHORT_TEST_ZH.md.


2026-12-02: User-authorized live Go connectivity passed: model catalog and tiny DeepSeek/Haiku requests HTTP 200, both OK; usage reported billing_source=go and cost=0. Evidence: runs/go-connectivity-20261202-112440/results.json. Actual responses required conservative catalog multiplier reservation and nested usage.opencode preservation; adapters corrected. No selection/training or Claude CLI run.


## 2026-12-06 EXP002 tri-role evidence chain

Implemented the deterministic sample-flow/evidence layer (`src/self_curate/analysis/`) and wired it into the V3 local production bundle. `execute_program` traces now receive node-level ordered IDs, content/tokenization identities, exclusions, decision details and per-cell metric model/spec versions; publication uses atomic flow directories with checksums and resume/tamper checks. Lexec diagnostics, Leval's six-step investigation, NICE excluded-sample disclaimer, SFT analysis, Lopt report citation/program revision, bounded role tools, task states, server V3 preflight, and candidate-SFT exposure are connected.

Evidence: `runs/tri-role-evidence8.log` (trace/query/tamper, Lexec shortfall, Leval denominator/truncation/coverage, NICE disclaimer, Lopt revision, tool isolation/budget, server gate), `runs/v3-evidence9.log` (actual V3 local 3x5 attempts, evidence paths, program hash change, resume), `runs/evidence-final-checks2.log` (31/31), `runs/evidence-verify-short.log` (9/9). All local CPU/mock/tiny; no GPU/API/real model. Pending formal parameters and server assets remain listed in docs/EXP002_EVIDENCE_ZH.md.


Final tri-role acceptance refresh (2026-12-06): runs/evidence-final-checks5.log (32/32 exit0), runs/evidence-verify-short4.log (11/11 exit0), runs/tri-role-evidence13.log (sample flow/query/tamper, stepwise Lexec, Leval, NICE/SFT, Lopt citation/dry-run, tool isolation/budget, server gate), runs/v3-evidence9.log (V3 local 3x5, evidence paths, program revision, resume), runs/evidence-smoke-isolated.log (50/50), runs/evidence-smoke-base.log (exit1 smolagents dependency). All CPU/mock/synthetic; no GPU/API/model/container.


Final tri-role refresh: runs/evidence-final-checks6.log (32/32 exit0), runs/evidence-verify-short5.log (11/11 exit0), runs/tri-role-evidence17.log, runs/v3-evidence10.log, runs/evidence-smoke-isolated-final.log (50/50 exit0), runs/evidence-smoke-base-final.log (exit1, smolagents missing). Checkpointed role history/task-state restore and dry-run identity are included. All CPU/mock; no real GPU/API/model/container.

Latest tri-role closure: runs/evidence-final-checks7.log 32/32 exit0; runs/evidence-verify-short6.log 11/11 exit0; runs/v3-evidence11.log actual stepwise V3 with report-driven revision/resume; runs/tri-role-evidence17.log; runs/evidence-smoke-isolated-final.log 50/50 and base exit1 (smolagents). No real model/GPU/API evidence.

Final evidence receipts: runs/evidence-final-checks8.log 32/32 exit0; runs/evidence-verify-short7.log 11/11 exit0; runs/v3-evidence12.log; runs/tri-role-evidence18.log; runs/evidence-smoke-isolated-final.log 50/50 exit0; runs/evidence-smoke-base-final.log exit1 (smolagents missing). CPU/mock only.

Final receipt: runs/evidence-final-checks9.log (32/32 exit0), runs/evidence-verify-short7.log (11/11 exit0), runs/tri-role-evidence19.log, runs/v3-evidence12.log. No Git mutation.

Latest rerun: runs/evidence-final-checks9.log 32/32; runs/evidence-verify-short8.log 11/11; runs/baseline-short-verification-20261206-212800/results.json; ordinary smoke isolated-final2 50/50 exit0, base-final2 exit1 smolagents missing. CPU/mock only.


## 2026-12-06 EXP002 five-gap closure

Implemented the separate server V3 preflight/run entry with a site factory
contract, unified template+manual+protocol prompt composition with a prompt
lock, real Lexec/Leval interactive sessions through the existing harness,
model-driven Lopt `inner_revision` with citation/parent/budget validation, and
full context budgeting with restore rebinding. Local acceptance:
`runs/server-v3-harness25.log` (normal server entry, scripted HTTP tool round
trips, manual identity, evidence-driven ranked program, resume, interruption
recovery, missing-asset refusal), `runs/tri-role-evidence27.log` (flow/tamper,
Lexec shortfall, Leval investigation, NICE disclaimer, Lopt invalid-response
rejection, tool isolation/budget, context budget/restore), `runs/check_prompts.py`,
`runs/v3-evidence19.log`, `runs/server-final-checks4.log` (33/33),
`runs/server-verify-short4.log` (12/12, baseline
`runs/baseline-short-verification-20261206-224708`). Ordinary smoke: base
interpreter exit 1 (`smolagents` missing); CPU-deps environment exit 0 50/50
(`runs/server-smoke-cpudeps.log`); 3.10 isolated environment exit 1 (cp312 jiter
in vendored deps). No real model/GPU/API/container was used.


## 2026-12-06 request budget/tool ledger/mode isolation

Added per-request `TokenAccount` checks inside the real
SmolSharedRoleClient/BoundedModel path, a single persistent `ToolBudget` shared by
native and session tool calls, bounded tool-result persistence, and strict
test-profile/formal-profile validation with resume profile locking. Targeted
acceptance: `runs/budget-tools-modes7.log` (request-shape budgets, unified
quota, failure/retry, resume/replay, multi-call recovery, synthetic gates,
profile switch), `runs/native-tool-budget6.log` (real ToolCallingAgent native
calls), `runs/context-harness4.log` (tool-observation growth refused before the
second HTTP send), `runs/server-budget8.log` (same-run server evidence, context/
tool receipts, test profile, resume/interruption). Regressions:
`runs/final-budget4.log` 34/34, `runs/verify-budget4.log` 13/13, V3 local
`runs/v3-budget3.log`, ordinary smoke CPU-deps 50/50
(`runs/smoke-cpudeps-budget.log`); base smoke blocked by missing `smolagents`.


2026-12-07: Fixed UDS _save_checkpoint override to match the pinned Trainer two-argument API (model, trial). Parent checkpoint save completes before per-rank selector state publication. CPU explicit-stub contract check runs/check_uds_save_signature.py passed, including internal save TypeError propagation without retry or state publication; check_uds_geometry.py and git diff --check passed. Local base interpreter lacks transformers; real HF checkpoint serialization and multi-rank FSDP2 restore remain server acceptance.



## 2026-12-07 side-effect recovery and token exactness

Implemented stable operation IDs and receipt-query recovery for side-effect
tools, including running/not-executed/unknown/failed-confirmed/legacy states and
explicit new operations. `LiveToolbox` persists operation identity before
submission and reuses the same ID on resume. Token receipts now distinguish
message/tool/protocol methods and exactness, with explicit tokenizer-failure
fallback policy. Acceptance: `runs/side-effect-recovery9.log` (including
service-executed/complete-unwritten execute_count=1 and fallback `exact=false`),
`runs/budget-tools-modes10.log`, `runs/native-side-effect-final.log`,
`runs/context-side-effect-final.log`, `runs/server-side-effect-final.log`, 35/35 final checks and
14/14 short checks.


## 2026-12-10 EXP003 data/framework short-test preparation

Added independent next-experiment configs, streaming sub-pool CLI
(`preparation/subpool.py`), framework-internal NICE estimator
(`framework_nice.py`), multi-turn last-assistant supervision support, improved
V3 per-attempt evidence revision/best program binding/round policy, and the
E01-E48 audit matrix. Local checks: `runs/final-next5.log` 39/39,
`runs/verify-next4.log` 18/18 (`runs/baseline-short-verification-20261211-001734`),
`runs/subpool-check5.log`, `runs/framework-nice3.log`,
`runs/engineering-preflight1.log`, `runs/v3-next3.log`,
`runs/server-next2.log`; ordinary smoke CPU-deps 50/50, base exit1 due missing
`smolagents`. Real data/model/GPU/Adam/grader assets remain external.


## 2026-12-11 DS???? R1-R11

Fixed framework NICE target semantics (raw reward-weighted SUM/20, no Adam;
candidate MEAN then named Adam), added NICE as inner ValidationProvider, added
read-only Adam receipt verification, versioned last-assistant supervision with
message_spans, family-aware sub-pool isolation and full request/checksum resume,
tokenizer identity composition, callable site identity loading, V3 next_program/
stage persistence and stricter accept_completed, plus E06/E11/E12/E14/E15 local
defects. Remaining gaps are listed in docs/EXP003_REPAIR_R1_R11_ZH.md; no Git
mutation and no real GPU/API/container run.

## 2026-12-11 DS??????

Local closure expanded: named Adam receipts now use flattened canonical named
state with SHA/model/coordinate/step verification; V3 persists
in_progress/trained_pending_evaluation/evaluated_pending_commit/committed and
recovery reuses training/evaluation; sub-pool requests bind benchmark and
isolation SHAs; labeled pending rows have an explicit M1 adapter; EXP003 plan
consumption has a 102-branch/506-node/174-retirement mock with interruption
resume; E16/E33/E39/E40/E44 have local fault-injection checks. Final checks
41/41, short baseline 20/20, CPU-deps smoke 50 checks. Real assets, GPU,
official graders, real dev/refresh/NICE adapters and the first matching named
Adam checkpoint remain server work.

## 2026-12-11 DS?????wiring?

ServerPolicy now generates the initial_program through the real Lopt task
protocol (parent_id=null) instead of accepting an executor-written program.
ServerValidator derives every skill from the task-level report and refuses
missing per-skill denominators; the fixed weighted total is recomputed from
those values. Inner search now consumes the actual focused refresh context
(callable or eligible-id dict), and Lopt initial/round-policy evidence is
written. SFT analysis refuses a missing before report; NICE analysis refuses
an empty influence claim and writes an explicit status. EXP003 plan CLI now
supports mock/real/preflight/resume and single-model/domain/data selection.

## 2026-12-11 DS??????

Server V3 now generates the initial Lopt program through the real
initial_program task and consumes focused refresh contexts; development
reports must carry real per-skill denominators and the fixed weighted total is
recomputed from them. SFT/NICE analysis guards and E04/E05/E45 local contracts
are covered. EXP003 plan CLI has mock/real/preflight/resume and model/domain/data
selection. Latest: final checks 41/41, short verification 20/20, CPU-deps smoke
50 checks, server harness and engineering smoke pass. Real assets, real accepted
round reports, GPU/FSDP2/vLLM/grader execution remain server work.

## 2026-12-11 U1-U6 / LoRA / adapters / startup handoffs

Implemented 2-D named Adam/LoRA coordinate flattening with explicit order,
NICE batch main score plus explanatory skill values, cached dev ability report,
project IF/refresh/NICE adapters, LoRA profile and PEFT training branch,
real EXP003 training-plan and server-bundle generators, and two independent
startup handoffs. E04 was corrected to reference the untouched EvalPlus cache
row by path/SHA/index instead of claiming strict-JSON rejection. Local tiny
LoRA receipt/NICE/save-load passed under the ai environment. Real Qwen/GPU/
vLLM/grader and first matching LoRA Adam remain asset/server blockers.


## 2026-12-11 ordinary matrix execution repair

Added branch-specific model/LR/epoch configs, frozen nested Random materialization (and explicit historical ID import), mandatory 33-result three-base Initial receipts, branch leases and deterministic worker shards. Plans carry UTC run IDs; sessions append separate logs. New runtime template separates hardware bindings from approved research config. Default periodic recovery saves every 50 optimizer updates plus epoch nodes; recovery-only saves are included in retirement, while prescribed epoch evaluation is unchanged. Added repeated-draw avg@n/pass@k API with explicit confirmed protocols and identical Initial/SFT settings; AIME/HMMT avg@8 remains unconfirmed and is not silently enabled. Corrected IFScale key. Local CPU checks: runs/check_matrix_execution_review.py exit0 (102 selections, Initial gate/resume and no repeated training); actual tiny fast-tokenizer encode checked final-answer/EOS-only labels; sampled 8-draw metric/resume and recovery-node collection checked. Targeted compile passed after redirecting PYTHONPYCACHEPREFIX under runs (default external cache location was unwritable); git diff --check exit0. No GPU/container/API, no old EXP001 config edit, no Git staging/commit. Real three-model templates, native HF/FSDP2 saves/restores, grader/container, multi-host filesystem locks and repeated vLLM decoding remain server acceptance.


2026-12-11 user confirmed avg@8 for AIME2025/AIME2026/HMMT Feb2026 in the new matrix. Config/runtime frozen together; implementation sampling settings temperature0.6/top_p0.95/seed42, 8 draws, no pass@8 primary. Initial and SFT share protocol; old single-draw Initial not reused. CPU matrix check passed with 33 logical Initial groups / 96 draw groups. No real inference/GPU executed.


2026-12-11 final user correction: AIME25/AIME26/HMMT Feb2026 primary is pass@8, not avg@8. Eight stochastic draws (temperature0.6/top_p0.95/seed42; ADE-inspired shared non-thinking adaptation) plus a separate greedy pass@1. avg@8 remains auxiliary from the same draws. Config/runtime agree; fresh matching Initial required. No real inference executed.


## 2026-12-11 三个新源均抽100k与原生schema修正

- 用户确认OpenCodeInstruct/OpenMathInstruct-2/UltraIF全部抽样，目标各100000；按domain/problem_source/单多轮及用户轮数分层，seed42、最大余数比例分配、层内稳定hash，超长同层补取；不要求旧技能标签。
- 修复UltraIF原生from/value history解析、数学problem_source/expected_answer保留、IF单轮benchmark题面别名和整族传递闭包隔离；benchmark从manifest枚举并核验SHA。新算法身份阻止复用旧staging。
- sources_next接入现有lock/download并固定三模型revision；普通执行器接入真实NVML监控且适配授权UUID数量，runtime不得覆盖冻结训练数值。交接区分联网资产准备与离线GPU执行，补齐三领域命令。
- 本轮验证：runs/check_native_subpools_review.py与runs/check_matrix_execution_review.py均exit0（native-subpools-review-final.log、matrix-native-review-final.log）；6400条真实来源记录解析通过，100条/领域测试池使用显式字符tokenizer；不是正式100k或三真实tokenizer验收。
- 仍需服务器实际资产/GPU验收；独立Llama旧coding NICE控制的模型适配入口未据此宣称完成，历史未知现场错误仍保留unknown。未操作Git提交。


## 2026-12-11 Llama NICE显式入口与HF下载授权

- 新增exp003_nice_control.prepare/run，复用EXP001简化NICE数值；Llama仅通过exp003_llama_old_coding_nice_control显式profile启用，旧9B/4B白名单/三节点协议不改变。600条warmup×4epoch，20×20 rollout，3000候选，high/low各1000×两LR；只保存/评测最终125步，共4节点16结果。完成后验证成本再清理四分支；warmup及只读Adam仍保留供恢复身份核验。
- 修复新控制恢复时将未启动warmup/分支误当resume的路径；已有native job沿用生产checkpoint身份检查，无job但有checkpoint拒绝静默重训。主矩阵三模型Initial gate与实时NVML仍在入口执行。
- 新增ordinary source-access；download自动先检查实际文件HEAD权限，仓库元数据公开不冒充gated权重授权。完整本地模型缓存可复用；单个缓存Parquet不冒充完整多分片数据集。错误报告不保存token/headers/签名URL，记录401/403和仓库；Llama需获批个人HF账号的HF_TOKEN，推理API key不可替代。
- 浏览核验六个官方仓库页面；Llama HF API gated=manual，Mistral gated=false；并未用执行端HF账号完成真实权重下载。handoff补授权步骤、离线边界、source-access及独立NICE启动命令。
- 实际验收：check_source_access_review.py exit0（含拒绝/脱敏/缓存复用/单分片拒绝认证）；check_llama_nice_control_review.py exit0（四final节点/16结果、完成后恢复、旧profile不接受Llama）；native_subpools与matrix_execution exit0；nice_numeric exit0；check_next_configs修正旧脚本过期execute签名后exit0；ordinary包compileall与git diff --check exit0。检查为CPU/mock，不是真实模型/GPU/100k池验收。
- 真实完整资产、三tokenizer准入池、FSDP2/vLLM/grader/NVML需执行端验收；历史未知现场错误仍为unknown。不提交/推送/合并Git。

本轮最终补验：exp003_nice_control生产启动类在CPU/mock下经过全矩阵Initial→独立NICE→完成恢复，check_llama_nice_control_review.py exit0，输出runs/llama-nice-control-8wwvf1be。下载清单另修复Llama/Mistral误继承Qwen的family/parser，限定HF格式分片避免Mistral重复下载consolidated权重；跨配置身份检查exit0（runs/source-access-yb7gqep0）。交接补充PROJECT/PYTHONPATH导入本次checkout，CLI --help在正确src路径下exit0。


## 2026-12-11 普通实验通篇复核与本地修复

本轮限定普通三模型/新旧数据实验，Llama人工授权单列；没有下载目标权重、启动GPU/容器/付费API或操作Git提交。

- training/ordinary.py：合并重复on_step_end，恢复每50步保存；rank0原子发布Dataset投影后barrier，避免多rank同时写文件。
- backend.match_training_checkpoint：跳过没有training-cost完成标记的中断保存，保留并恢复前一完整节点；已发布节点损坏继续拒绝，不静默降级。
- exp003_execute：Initial绑定生成/判分协议而非副本/并发资源；新bindings强制模型repo/revision/loader；按GPU UUID共享kernel lease；Initial与分支隔离mock/real；完成状态校验完整节点与retirement身份。exp003_plan增加source_code_hash，禁止源码变化后偷改hash恢复。
- ordinary_tokenization：显式适配Mistral原生assistant trim，源messages不改，native渲染tokens必须一致；最后assistant和EOS监督，历史/user/pad不监督。subpool真实tokenizer准入复用encode_example验证mask/EOS，算法升级v4并验证tokenizer名称唯一。
- workstation.cache_evalplus：复现并修复原生NaN/Infinity缓存被严格重编码拒绝的问题；原样复制官方JSONL，保留SHA/row_index引用及非有限字段诊断，绝不修改tests。
- 新普通runtime关闭不需要的tool parser，删除旧六lane/优胜LR保留元数据。handoff补新bindings-output、ASSETS内PREP路径、完整lock/cache/benchmarks/seal/server-bindings命令、模型授权等待和真实smoke门禁。

实际证据：独立新目录runs/exp003-full-review-xv4rl_3m/results.json统一47/47，未覆盖旧统一日志；后续修改相关专项重新运行：matrix-review-5waxli1s、exp003-audit-oyxiit4u、native-subpools-vm_yxdnc均exit0；fast tokenizer Mistral/EOS/准入拒绝exit0（显式synthetic）；evalplus-native-review-kxt6bu4b exit0；e_known_defects exit0（symlink权限分支仍只覆盖hardlink）；独立NICE完整入口llama-nice-control-frihqpso exit0。上述都是本轮CPU/mock，不是真实研究结果。

本地未生成正式100k池或加载三家目标tokenizer/权重；FSDP2/vLLM/grader/NVML、云资源和共享锁文件系统必须执行端验收，历史unknown现场错误不追认已修。

## 2026-12-11 Framework LoRA smoke F01-F11

Implemented unified bundle/site/preflight schema and role fields, strict LoRA
algorithm/orchestration split, Qwen3 causal-LM target resolution, tiny HF+PEFT
init/store/train/save/reload, parent-adapter forwarding, initial-dev/initial-
program separation, real NICE production provider, scoring-Adam import/export,
old-IF single-tokenizer engineering admission, zero-weight missing skill
handling, and refresh adapter state. Local tiny tests pass; full real Qwen/
vLLM/SignalService/harness/LoRA three-round composition and first matching Adam
remain server assets.

## 2026-12-11 Framework LoRA final P1 fixes

Canonical composite ModelRef handling, profile-scoped smoke gate, private base
snapshots, complete scoring receipt/manifest with tamper checks, canonical NICE
reference, and persisted initial-program/initial-dev state were implemented.
Local tiny PEFT/NICE/scoring/harness checks pass. A same-run LoRA +
SignalService + real NICE + three-round/five-attempt composition still is not
completed; it is not replaced by segmented passes.


## 2026-12-12 Skill-conditioned framework protocol implementation

Implemented `framework_skill_protocol`, per-round policy/initial-program state,
skill-conditioned NICE with M=1/M=4, per-family tiny Qwen3/Llama/Mistral sites,
the 10% quota/dev-selection production adapter, six-run per-family execution and
round-level fault recovery. Local tiny checks cover composition, faults, six-run,
deterministic quota/dev/history/context, M/cache identity, real IF label envelope,
three-family tiny LoRA/full update/save/load and context estimates. Real
three-model tokenizer/template/EOS/tool parser, real weights, first scoring Adam,
vLLM/FSDP2/GPU/NVML, official graders and real IF pool reconstruction remain
server work; they are not replaced by tiny results.


## 2026-12-12 Framework stage layer

Implemented stage registry/task cards, artifact registry with paginated bound
cursors, per-role/per-round structured history, NICE-before-Leval publication,
stage tools (skill/pool/length/operator/preflight/node/batch/NICE/distribution/
representative/round-best/exposure/task changes), and stage cards in the real
Smol requests. Local tiny composition and a production behavior check pass;
real three-family tokenizer/checker/NICE assets and GPU runs remain server work.


## 2026-12-12 External API proxy audit

Real DeepSeek-compatible API role calls were exercised through the existing
harness (probe HTTP 200 with a real tool call). Live failures exposed and fixed
stage-system/task-card mismatches, tool schema/return-shape bugs, round_best
and history scope, and partial-flow diagnostics. The workflow did not complete
3x5 because the provisional 200k input cap was exceeded; paid calls stopped.
CPU tests and the Qwen3 LoRA composition still pass. Real target weights,
tokenizers, checkers, GPU/NICE and final benchmarks remain server work.


## 2026-12-12 API budget and usage accounting

Audited 181 role sessions: 998 model steps with usage, 1,244 tool calls, 197
steps without usage (unknown). Input 8,636,390 is per-step cumulative prompt
tokens (median 7,626, max 26,328), not a provider invoice. Added a shared
persistent ApiBudget (reserve before send, settle usage after, unknown blocks,
restart-safe) and CPU boundary checks.


## 2026-12-12 Lopt feedback repair

Added NICE count/denominator fields, metric_score_profile, ProblemTracker,
schema-field rejection and the expanded Lopt revision card. CPU stage and Qwen3
LoRA composition checks pass. A fresh 60-call/150k-input/12k-output live run
stopped before HTTP on an unresolved unknown usage receipt; no complete live
feedback loop is claimed.


## 2026-12-12 API budget adapter offline repair

Fixed Smol usage extraction for SDK 1.26.0, null/complete accounting, full
payload reservation, blocked_budget propagation and ProblemTracker/schema
guards. Local Smol+HTTP integration and core budget tests pass; no new paid
calls. Old unknown ledger rows remain unknown and block spending.


## 2026-12-12 Verified closeout (offline)

Completed Smol 1.26 usage extraction, full-payload budget reservation, unknown
null accounting, idempotent settlement/reconciliation, blocked budget
propagation, ProblemTracker quota-before-replay, Leval stage completion and
stable observation indices. Local Smol real-HTTP tool-loop and Qwen3 LoRA
composition checks pass. No new paid API call; old unknown ledger remains
blocked. Complete two-inner/synthetic-outer chain and >8-observation dedicated
test remain open.


## 2026-12-12 Local closeout additions

Added and executed >8 Leval observation citation test, after_training stage in
the V3 composition, and best/consumed manifest verification. Local Smol HTTP
tool-loop and budget tests pass. No live call; unknown ledger call is documented
for user reconciliation.


## 2026-12-12 Independent offline closeout

Added explicit append-only acknowledgment of unknown API usage: actual values stay null, reservation estimates consume budget and are not claimed as upper bounds or invoices. Applied only to the user-authorized historical call. After-training reports now bind review identity, reuse completed reports, and propagate failures even in test profiles. Independent local Smol tool-loop, observation-index, budget and tiny three-round composition checks passed; no paid API/GPU call was made. Full evidence and remaining live-fixture limitations: runs/INDEPENDENT_CLOSEOUT_20261212_ZH.md.


## 2026-12-13 Multi-sample external proxy follow-up

Added a strictly synthetic external-proxy-only one-round/two-attempt interaction profile; formal V3 remains three rounds/five attempts. Proxy test selects three records per candidate. Live calls exposed unresolved policy artifact references: now publish actual references before work generation, use record.stats lengths and MetricView skills, align operator enum values, restrict stage tools, skip final unused revision and disallow external-proxy revision fallback. Shared budget reached 148906 input tokens under the original 150000 cap; paid calls stopped before the full loop completed. Sticky per-agent budget refusal rechecked with real Smol/local HTTP: exit0, runs/multi-sample-closure-20261212-160053-47da7/smol-http.log. Earlier full tiny composition passed before these later interface changes; do not treat it as acceptance of every latest change. Detailed actual limitations: runs/multi-sample-closure-20261212-160053-47da7/REPORT_ZH.md. No Git operations.


## 2026-12-13 Multi-sample interface closure

User approved shared limits300k input/30k output/60HTTP. Existing run/ledger resumed; actual live calls exposed missing Leval refs, generic tool descriptions, a serialized ModelRef mismatch, and report metadata appended after hashing. These were repaired without weakening identity/hash checks. Local production-entry one-round/two-candidate/three-record synthetic chain now passes, including trace, revision, best, train and after-training; saved report hashes revalidated. Paid calls stopped at cumulative287705 input/14966 output/43 accounted calls (includes acknowledged estimates); live end-to-end remains unverified after final fixes. Evidence: runs/MULTI_SAMPLE_CLOSED_LOOP_REPORT_ZH.md.


## 2026-12-13 Live continuation and final offline fixes

Continued under user-approved450k input/30k output/60HTTP in original ledger/run. Real Leval exposed missing refs/descriptions, incorrect guessed skill mapping, wrong-kind artifact acceptance, and typed final_answer parsing. Fixed those interfaces; complete same-production-entry local three-record/two-candidate synthetic loop and typed-final Smol HTTP tests pass. Real API loop still incomplete; accounted calls57/input413897 leave only3 calls under cap. No silent cap increase. See runs/LIVE_CLOSURE_450K_REVIEW_ZH.md for failures, fixes, knownness and evidence.


## 2026-12-13 Batch audit and history-publication recovery

Adopted offline independent-case batch checks that retain failures and continue other cases; runs/run_framework_batch_checks.py self-test proves a failed child does not skip the next case. Five offline checks passed in runs/batch-audit-20261212-163532-20e909/results.json. Found report-published/history-not-published recovery gap: cached after-training reports now repair history through idempotent event_key, reject changed event content and verify report body hash. Fault injection passed in runs/report-history-fault.log (no repeated model call/event; tamper rejected); full local multi-sample chain rerun passed in runs/minimal-offline-closure5.log. No new API calls/GPU/Git operations in this batch. Real-API closure remains separately unverified.


## 2026-12-13 Additional CNY5 autonomous API repair authorization

User authorized continuing fixes and real proxy calls until closure or additional CNY5 exhausted. Original ledger/run retained. Accounting policy uses USD0.50 incremental ceiling (10 CNY/USD safety conversion, not market quotation), absolute configured ceiling0.53745635; authorization receipt under runs/live-api-framework-audit. Cache input without configured discount is now charged at full configured input rate; provider opencode.list_cost is a lower bound for recorded estimated cost when available. Real cash charges remain unknown. Local check_api_budget passed in runs/cny5-budget-check.log. Live continuation in progress; no closure claim yet.


## 2026-12-13 Real API minimal framework closure accepted

Latest confirmation `runs\live-api-framework-audit\20261212-173716-50e7bb44-confirmation` completed production V3/Smol external-role loop:10 synthetic records,1outer/2inner,3records per candidate,verified historical best training manifest and bound after-training evidence tools/report. Fresh process exit0; completed resume exit0 with identical state/ledger SHA and zero new API calls. Strict reference/source/order audit passed. Additional326 HTTP calls during repairs+confirmation,provider catalog USD0.27990106,cash charge unknown; 5CNY budget not exhausted (conservative10CNY/USD policy). Six-case local batch and four targeted checks passed; compileall passed with workspace pycache. Real weights/tokenizers/GPU/NICE/training remain unexecuted. Full report:runs\framework-live-closeout-20261213-014631-52a4868e/REPORT_ZH.md. No Git operations.
Leval reviews the current NICE subset without a round-best comparison. Trace reports name the node, score group, retention or exclusion, and supported count. Individual paths support examples only.

The 3-by-5 live proxy exposed tool investigation budgets and replay entries shared across rounds. Evidence toolbox problem tracking now binds role and stage to run, round, attempt, batch, and model whenever that scope is present. A local check verified independent budgets across attempts and rounds.

## 2026-12-13 Stage context and dev_summary_v5

Audited 114 saved proxy requests. Offline replay and synthetic 3,333-ID/200-task review check passed (runs/test_ctx13.py). Local HTTP batch runs/batch-audit-20261213-062747-919e32 includes a two-attempt synthetic closure. No new paid run or real tokenizer measurement.

## 2026-12-13 上下文预检和超限处理

每次阶段组装看角色输出目录 events.jsonl 中的 context_pack。每次 HTTP 前（含工具返回后）按 request_id 对照子目录 events.jsonl 和 context/*.jsonl、各尝试的 context-exec.jsonl、context-search.jsonl。先查 initial_total、total_tokens、context_limit、output_reserve、margin_tokens、trimmed、exact。相同 call_id 的多行是同一请求的逐次试装，不能按行计费。dispatch 表示开始调用，response 表示已收到响应，transport_error 时不能推断服务端未执行，blocked_before_http 表示没有发送。估算值与 provider_input_tokens 分开汇报。

保留任务、硬约束、当前程序、最新结果、核心评测和证据索引。空间不足时优先移除通用说明、节点预览、旧轮内历史细节、可重新查询的旧明细，必要时移除已完整结束的较早只读工具交互。历史与证据原件独立保存。核心信息仍放不下时保留失败记录，检查窗口、模板及工具返回大小，不允许截断训练数据或降低配额。

本地合成 HTTP 压力检查 runs/ctx-http-c022b29f，离线回归 runs/batch-audit-20261213-063442-ec37f9 六项通过。

## 2026-12-13 IF 框架标签和外层 batch

framework_if_pool 按旧 IF 发布的 ID、内容 SHA 和原生技能重建 29,960 条记录，压缩映射不包含问答或历史长度。具体长度按模型重算。框架 LoRA 1 卡与 Full 4/8 卡均为 global 32，micro 1，累积分别 32/8/4，筛选配额独立。普通实验一配置保持原值。CPU 核验标签索引及 training_spec，真实数据重建和多卡执行待现场验收。

## 2026-12-13 独立框架手册和全参卡数

exp003_six_run plan --full-gpus 4 或 8 固定单个全参作业的 world size 和 global 32。双四卡用各自独立的计划、目录、GPU 和服务。已有计划不得覆盖。CPU 测试覆盖 9 个模型与拓扑组合及错配拒绝，新实验一当前源码的 102 分支 mock 矩阵验证通过。并行吞吐及现场服务仍待 GPU 验证。
