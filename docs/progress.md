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


## 2026-12-14 EXP002 ablation implementation

Implemented the four-variant plan/execute entry and fixed/single V3 path using
the existing runtime, tiny fixtures, after_training, and best verification.
CPU 12-run acceptance is in progress; real GPU/model/checker/Adam remain server
gates.


## 2026-12-14 EXP002 ablation CPU acceptance

`runs/check_exp002_ablations.py` completed 12 runs (qwen3/llama/mistral ?
v0/v1/v3_no_trace/v3), all complete, exact rounds/attempts, shared first batch,
best/consumed manifest verification, after_training reports, and second-run
skip. Evidence: runs/exp002-ablation-check13.log and results.json.
The old Full/LoRA compatibility fake-server rerun still failed in the Leval
fake stage harness; production V3 code is unchanged in that path and the
failure is retained, not counted as pass.


## 2026-12-14 Ablation repair checkpoint

12-run tiny acceptance (qwen/llama/mistral x v0/v1/v3_no_trace/v3) passed in
runs/exp002-ablation-check13.log with results.json. Original Full and LoRA
composition restored and re-run in runs/ablation-compat-composition3.log and
runs/ablation-compat-composition-full.log (exit 0). Full shared-init package,
true fixed execution without inner candidate evaluation, v0 S0 metric binding,
and strict no-trace projection remain open; see final report.


## 2026-12-14 EXP002 ablation repair execution

Implemented a single locked/atomic shared M0/S0/P0 package and consumer
validation; formal `plan/validate/shared-init/preflight/run/resume/summary`
commands; fixed execution without inner evaluation; v0 frozen S0 and v1 mixed
metric versions; strict Leval observation/stage semantics; no-trace role/tool,
after-training and history projections; and fault-injection hooks. The old
Full/LoRA composition paths were re-run with default limits and passed
(`runs/repair-compat-lora6.log`, `runs/repair-compat-full*.log`). New evidence
roots are timestamp+hash directories; historical logs are retained.


## 2026-12-14 EXP002 ablation repair final local evidence

- Shared init: `runs/check_ablation_shared.py` exit 0
  (`runs/ablation-shared-check2.log`): one locked/atomic M0/S0/P0 package,
  four consumers, reuse without regeneration, tampered S0/manifest and live
  lock rejected.
- Leval stage machine: `runs/check_leval_observation.py` exit 0
  (`runs/leval-observation-check4.log`): strict success predicate, real
  `sample_path` required for trace, representative-only incomplete, empty /
  unavailable / failed observations do not advance, early final cannot skip
  preflight, legacy non-NICE path separate.
- v1 versions: `runs/check_v1_metric_versions.py` exit 0
  (`runs/v1-metric-check2.log`): three-skill/single-skill refresh keeps all
  records and mixed `s0/refreshed` provenance.
- Full/LoRA compatibility: `runs/repair-compat-lora6.log` and
  `runs/repair-compat-full3.log` exit 0 under default limits.
- Formal 12-run CLI acceptance: `runs/repair-ablation-check13.log` exit 0,
  root `runs/e2a-12142042-9042a2`; all six bound source hashes match the final
  tree (`results.json`); six fixed runs with 3 selections each, six search runs
  with 15 attempts; same first batch across all four variants per model; v0
  all-S0, v1 round 1 S0 and rounds 2/3 mixed `174/6` and `168/12`; no fixed
  NICE or Leval evidence; resume skipped all completed entries. Result table:
  `runs/e2a-12142042-9042a2/evidence-table.md`; full source binding:
  `source-binding.json`.
- Formal CLI: `preflight`/`run --resume`/`summary` exit 0
  (`runs/cli-preflight-final.log`, `runs/cli-run-final.log`,
  `runs/cli-summary-final.log`); a wrong-variant bundle is rejected by
  preflight (`runs/preflight-tamper.log` exit 1).
- No-trace leakage: `runs/check_exp002_no_trace.py` exit 0
  (`runs/no-trace-check6.log`): Leval/Lopt requests, observations, history,
  after-training and recovery surfaces contain no trace tool or training IDs;
  trace control still records `sample_path`.
- Fault matrix: `runs/check_exp002_faults.py` exit 0
  (`runs/repair-faults12.log`): training-step, training-end, pre-dev,
  pre-commit, two-round restart, policy and NICE interruptions; round receipts,
  optimizer/scheduler/RNG state, disjoint exposures and costs preserved.
- Legacy stage audit: `runs/check_legacy_stage_audit.py` exit 0
  (`runs/legacy-stage-audit.log`), 854 reports scanned, 650 flagged for review,
  no historical evidence modified.
- Source binding: `runs/e2a-12142042-9042a2/results.json` matches all six
  runtime source hashes in the final tree; `source-binding.json` additionally
  binds every changed production/check file (combined hash
  `7bc94ff00bd9d86f9a3ae6df9e9f8599de249613561f2b0b5b8f77c81c1105e8`).

All evidence is local CPU/synthetic tiny models. Real GPU, formal weights,
tokenizer/checker, named scoring Adam, official grader and benchmark runs
remain server-only.


## 2026-12-14 EXP002 Lopt real-revision closure and final local matrix

- Root cause: `LoptEvidenceRunner.__init__` used an undeclared `trace_enabled`
  free variable; the server test-profile fallback swallowed the resulting
  `NameError` and reused `prepared.program`. A second indentation bug placed
  `attempt_program = next_program` outside the inner attempt loop.
- Fixed signature and all callers; removed exception fallback; only a
  model-returned, validated `no_change` is accepted. A real one-branch test
  (`runs/check_lopt_revision.py`, `runs/lopt-revision-check7.log`, exit 0)
  executes 12 revision tasks, verifies parent->next program hashes and proves
  each next attempt consumes the revision. Injected `TypeError` propagates and
  leaves no fake revision.
- Original Full/LoRA now execute 12 real revisions each (3 changed + 9 valid
  `no_change`): `runs/repair-compat-full6.log`, `runs/repair-compat-lora9.log`,
  both exit 0.
- No-trace Lexec work now exposes aggregate counts only (no `output_ids`,
  `examples`, `data_id`), task cards/tools/native observations are filtered, and
  `LiveToolbox.call` blocks denied tools. `runs/no-trace-check11.log` exit 0.
- Shared init now binds a complete `request_identity` (seed/pool/program/
  tokenizer/request) and rejects changed seeds and packages swapped across
  models; real path uses `AutoTokenizer`/device/limits and resolves P0 focus
  from frozen SkillSelect. `runs/ablation-shared-check7.log` exit 0 includes a
  changed-single-S0-value ranking positive test.
- v1 now records per-metric, per-model provenance across rounds. Final matrix
  shows round 3 with M2, retained M1 and S0 cells (`720` metric cells per
  round); unrefreshed samples remain selectable.
- Ablation states now bind `plan_hash`, branch key and shared root; preflight
  rejects missing/mismatched plan hashes, old completed states, wrong
  `--shared-root` and wrong variant. Summary adds cost totals and marks
  benchmark `not_evaluated`.
- Final 12-run matrix: `runs/repair-ablation-check17.log` exit 0, root
  `runs/e2a-12142236-693496`; six fixed branches 0 revisions, six search
  branches 12 real revisions each, all four variants share the same first
  attempt batch per model. Table `evidence-table.md`, source binding
  `source-binding.json` (combined
  `0526625770b9b6808ca7bc98e00a5aae4e7ba01fbe1baae3e0a33da7e201e7e2`).
- Fault matrix: `runs/check_exp002_faults.py` exit 0 (`runs/repair-faults17.log`,
  8 scenarios): v0 five faults, v1 new-process resume, v3_no_trace and v3
  policy+NICE interruptions.
- All local; no Git/GPU/API.


## 2026-12-15 EXP002 final integration A-E

A (no-trace):
- Old root reproduced sample rows at
  `payload.work.observations[].observation.rows[].rows[].sample_id`.
- `project_nice_distribution` now projects cached and recomputed distributions
  through one aggregate-only whitelist; no internal rows/IDs/paths. `sessions.py`
  validation uses aggregate fields.
- Lexec work/cards/tools/native results no longer expose node IDs/exclusion
  examples; both search groups receive identical aggregate distributions.
- `runs/check_exp002_no_trace.py` -> `runs/no-trace-check16.log`, exit 0,
  scanning 3 models x (48 Leval + 30 Lexec + 16 Lopt), 12 revisions each,
  structural sentinels, trace/no-trace aggregate schema, and trace `sample_path`.

B (snapshot-driven selection):
- Added `load_s0_snapshot`, `load_s0_spec`; runtime wraps full-pool
  `SnapshotView` only after validating the locked `MetricSnapshot`, preserving
  quality exposure filtering. V0 continues S0; V1/search merge actual refresh
  records into the previous snapshot and retain prior metric sources.
- `runs/check_snapshot_selection.py` exit 0 proves NLL operator chooses A/B on
  M0 and C/D on M1 and rejects tamper.
- `runs/check_s0_production_selection.py` exit 0 proves production
  `fixed_execution -> prepare_selection -> execute_program` selects the top-6
  by locked S0 NLL for both v0 and v1.

C (Lopt shared init):
- `prepare_shared` accepts the actual Lopt policy record and separates policy
  focus from program-resolved focus; request identity includes policy.
- `runs/check_lopt_shared_init.py` exit 0: existing initial dev -> ServerPolicy
  round_policy -> initial_program creates P0 (parent_id=null), publishes once,
  second init makes no role call, and a different valid program is rejected.

D (server interfaces):
- `summarize` reads/validates benchmark receipts (model/protocol/data/hash/
  completion), reports per-benchmark deltas and missing/invalid separately;
  local runs are `missing`, never dev substituted as final.
- Preflight requires plan/site approval for non-test formal bundles.
- Fault matrix `runs/check_exp002_faults.py` -> `runs/repair-faults18.log`,
  exit 0, 8 scenarios (v0 five, v1 new-process resume, v3_no_trace and v3
  policy+NICE). Full/LoRA regressions: `runs/repair-compat-full7.log`,
  `runs/repair-compat-lora10.log`, exit 0 with 12 revisions.

E (final matrix):
- `runs/repair-ablation-check20.log` exit 0, root
  `runs/e2a-12150001-ff4537`; 12 CLI/production-function runs, same
  first-attempt batch per model, 12 revisions/search branch (3 changes),
  fixed branches zero, plan/shared identities bound, resume all skipped.
- Table `evidence-table.md`; source binding `source-binding.json`
  (combined `cfab2f109ff6534bcd515477734ce97dd92e1eae57c742c7a21b5ad39fdfcfb8`).


## 2026-12-15 EXP002 final F closure

- F1: removed the duplicate stale runtime snapshot wrap. `_RefreshView` now
  carries the runner's authoritative snapshot into the actual execution context
  using a full-pool `SnapshotView`; v0 keeps S0, v1/v3 round 2/3 build and
  persist mixed snapshots. `V3Runner` state now stores `snapshot_history` and
  `metric_snapshot_hash`; resume restores the verified snapshot and refuses a
  missing/tampered history instead of falling back to S0.
  - `runs/check_s0_production_selection.py` -> `runs/s0-production-selection15.log`,
    exit 0, runs all four variants for three rounds and verifies each round's
    actual NLL operator selection against that round's stored snapshot values
    (not only round 1).
  - `runs/check_snapshot_selection.py` -> `runs/snapshot-selection-check5.log`
    (M0 A/B vs M1 C/D and tamper rejection).
- F2: `shared-init` CLI now supports bootstrap-bundle/site coordination through
  the existing `ServerV3BundleRuntime` initial dev -> `ServerPolicy.round_policy`
  -> `initial_program`; cache/request-identity is checked under the shared lock
  before the Lopt factory runs. Policy focus and program focus are separate and
  V3Runner uses program focus for fixed v1 and Lopt policy focus for search
  round 1.
  - `runs/check_cli_lopt_shared.py` -> `runs/cli-lopt-shared-final.log`, exit 0;
    first CLI made 2 Lopt role calls, second CLI made 0 new calls.
  - `runs/check_lopt_shared_init.py` -> `runs/lopt-shared-init7.log`, exit 0,
    including a distinct policy-focus vs program-focus package.
  - Final matrix shared package: all 12 states have
    `shared_init.p0.focus_source=lopt_policy` and non-empty policy record.
- F3: fault matrix expanded to 20 scenarios (four variants x breakpoints plus
  search policy/NICE): `runs/check_exp002_faults.py` ->
  `runs/repair-faults21.log`, exit 0; v1 new-process resume also preserves the
  snapshot-history prefix.
- Full/ablation structural equivalence: `runs/check_v3_equivalence.py` -> exit 0
  (same 3x5 attempts, 12 revisions, selection rule, stage order, revision
  chain, after-training, first program nodes; inputs/model identities remain
  separately bound).
- Final matrix: `runs/e2a-12151415-3c99c9`, `runs/repair-ablation-check22.log`,
  exit 0. No-trace: `runs/no-trace-check17.log` exit 0. CLI preflight/run/summary:
  `runs/cli-preflight-final7.log`, `runs/cli-run-final7.log`,
  `runs/cli-summary-final7.log`, exit 0. Source binding combined:
  `dcc8a3056f0b7c7f666fb877ea0b5b62514cecb457b247607d5cec0e93f5817b`.


Final F re-run evidence (current code): `runs/s0-production-selection15.log`
(four variants x three rounds actual NLL values), `runs/cli-lopt-shared-final.log`,
`runs/lopt-shared-init7.log`, `runs/repair-faults21.log` (20 scenarios),
`runs/v3-equivalence-check3.log`, `runs/repair-compat-full8.log`,
`runs/repair-compat-lora11.log`, `runs/no-trace-check17.log`,
`runs/repair-ablation-check22.log`. Matrix22 source hashes match current
production files; source-binding combined
`dcc8a3056f0b7c7f666fb877ea0b5b62514cecb457b247607d5cec0e93f5817b`.


## 2026-12-15 EXP002 G closure (identity, same-input, faults, CLI handoff)

- G1 shared initialization identity:
  - `prepare_shared` now binds actual M0 file fingerprint, tokenizer/template
    content hashes, dev/train split + row content hashes, protocol, refresh
    limits, and bootstrap semantic identity; output directory is not part of
    the request identity.  Production bootstrap identity binds model path
    fingerprint, bootstrap tokenizer/dev/bindings content, role model identity,
    role endpoint hash (no credentials stored), effective prompt files and
    tool/schema versions, and the loaded site module identity.
  - Lopt factory now validates actual M0, runtime rows/pool hash, skills, seed,
    dev task IDs and the actual initial-dev receipt before returning P0.
  - `runs/check_shared_identity.py` -> `runs/shared-identity3.log`, exit 0,
    root `runs/e2g1-210432-218c28` (weight/prompt/protocol/dev change rejection,
    cache-hit factory calls 0).
  - `runs/check_shared_identity_production.py` ->
    `runs/shared-identity-production6.log`, exit 0, root
    `runs/e2g1p-12152106-7dce3f`: first Lopt calls 2, same request still 2;
    same-path prompt change, role-model change, dev change, model/bootstrap
    swap, site-module mismatch, formal --program, formal test-profile bootstrap
    and missing approval all rejected before new role requests.
- G2 Full vs ablation V3 same-input numeric equivalence:
  - `runs/check_v3_same_input.py` -> `runs/v3-same-input15.log`, exit 0,
    root `runs/e2g-12152113-14026b`.
  - Both paths use the same tiny M0 bytes, rows/dev split, tokenizer, scripted
    role responses, read-only Adam/checkpoint setup, seed and NLLSelect
    operator; the first-round Lopt program was frozen as shared P0.
  - 3 rounds / 15 reports / 12 revisions each; sample-score max abs error 0.0;
    operator NLL read-value max abs error 0.0 (after aligning synthetic S0
    scoring precision with the tiny site bfloat16); ordered IDs, program nodes,
    best attempt/score, model updates, checkpoint states and consumption all
    match.  NLL selection changed in all three rounds by refreshed values.
  - Reported non-algorithm provenance differences: shared S0 uses snapshot
    source vs Full live refresh, selection program_hash binds policy/context
    (15), round-1 S0 ModelRef alias differs (6 selected rows), focus_source
    label differs in round 1 (replan vs lopt_policy); Full live focus view
    starts at 84 if.a rows versus shared full-pool SnapshotView 180 rows before
    identical SkillSelect/NLL outputs (10 attempt rows).  No discrete
    selection/score/model difference.  Negative-control mutation of one read
    score makes the comparator fail.
- G3 fault matrix:
  - `runs/check_exp002_faults.py` -> `runs/repair-faults28.log`, exit 0,
    root `runs/e2f-12151932-e30478`: 24 cells (v0/v1 each 5, v3_no_trace/v3
    each 7).  Required coverage includes train_step, before_dev, before_commit
    and after_two_rounds for all four groups, plus independent policy/nice for
    both search groups; train_end retained as extra.
  - Every cell has an independent directory, fault env cleared, new-process
    resume PID, recovery point/stages, before/after ledgers, raw snapshot
    hashes, semantic snapshot hashes, checkpoint files/state hashes, and
    consumption orders; all cells match their continuous per-variant baseline
    on selections, model before/after, semantic snapshots, costs and checkpoint
    model states.  Raw snapshot/batch IDs differ only for refreshed rounds
    because evidence score directories are random.
  - Moving the AFTER_NICE injection to the persisted-attempt boundary made
    new-process resume skip the completed NICE attempt instead of recomputing
    a selection flow with new random evidence paths.
- G4 docs and CLI:
  - `docs/HANDOFF_EXP002_ABLATIONS_ZH.md` section 9 now gives empty-directory
    steps for per-model bootstrap bundles, site approval, formal shared-init,
    bundle generation, preflight, first run, resume and benchmark/summary.
  - `runs/check_exp002_cli_roundtrip.py` -> `runs/cli-roundtrip4.log`, exit 0,
    root `runs/e2g4-12152107-a65291`: first CLI run four `completed`, second
    resume four `already_complete`, state mtimes unchanged, benchmark
    `missing`; formal path without bootstrap rejected.  This is local
    scripted-HTTP/CPU only; real three-model/tokenizer/checker/Adam/grader/GPU
    remains server work.
- Final G matrix rerun after all code changes:
  - `runs/check_exp002_ablations.py` -> `runs/repair-ablation-check24.log`,
    exit 0, root `runs/e2a-12152032-f2b5a1`, 12 branches; source hashes match
    current files; source-binding combined
    `56d5a4e3650c02a14d99086ddf50a3c71ba688df97a80a01140505d1cba0856d`.
  - Final CLI preflight/run/summary on this root:
    `runs/cli-preflight-g1.log`, `runs/cli-run-g1.log`,
    `runs/cli-summary-g1.log` exit 0.
  - Revalidated: `s0-production-selection16.log`, `shared-identity3.log`,
    `shared-identity-production6.log`, `cli-roundtrip4.log`,
    `v3-same-input15.log`, `cli-lopt-shared4.log`,
    `v3-equivalence-check4.log` all exit 0.


## 2026-12-15 GIP+SC baseline and G2/G3 targeted review

- Added sole new static baseline `gip_sc` (display GIP+SC), paper Algorithm 1/Eq.9/
  ?5.1/Appendix C.2: row-L2 unit X, initial SC g=X@(X.T@1) including self,
  lambda=1, reference w=g/greedy w_j^2 update; production equivalent residual
  r=sum X, full global chunk scan s=argmax_unselected |X@r|, stable ID tie,
  r-= (X_s.r)X_s, no N*N production allocation, exact K IDs, no clipping/refit.
  Files: `src/self_curate/baselines/gip_sc/{inputs,greedy,encoder,vectors,selector,consumer}.py`,
  registry/config/CLI integration (`gip-freeze-encoder`, `gip-vector-preflight`,
  `gip-vectors`, `select --method gip_sc --vector-manifest`), configs updated.
  Formal docs: `docs/baselines/GIP_SC_ZH.md`, README/deviations/EXP002 list.
- Local GIP acceptance: `runs/check_gip_sc.py` -> `runs/gip-sc-check11.log`, exit 0,
  root `runs/e2g-s-12152243-3e06d1`; source-binding combined
  `fd005ad2d67a0e0191e6e30e193ab1813ca5cbe238801f460befcdf50d065071`.
  - Dense oracle vs production across chunk sizes 1/2/3/4/20: 7 cases, max
    initial error 0.0, residual error 6.11e-16, gain error 6.66e-16, 3 cases where
    static top-K differs from greedy; K invalid/zero-residual/tie cases covered.
  - Tiny synthetic ModernBERT fast tokenizer: extraction rows30, encoder_loads1,
    forward_batches9; repeated same request cache hit encoder_loads0/forward_batches0/
    rows_encoded0; selection greedy first run1, cache hit0 (complete unchanged).
  - Same-path prompt/multi-turn IF preserved, math answer default excluded with
    separate `math_question_solution_v1` cache; max_length reject stats; explicit
    `length_weighted_v1` independent identity; partial shard resume encoded 23/30.
  - Rejections: cross-domain, same-length changed text, tampered vector bytes,
    model/template/precision/max_length/config change, unresolved identity,
    formal synthetic, wrong selection artifact identity, wrong order job.
  - Three models qwen35_4b/llama31_8b/mistral7b consumed one selection artifact
    in identical ordered IDs with independent outputs; target tokenizer/
    supervision rechecked via encode_example; too-short max_length rejected;
    cross-render pool canonical identity accepted.
  - Memory/time probe: N=100000,d=768,K=3,float32 memmap 307,200,000 B, peak RSS
    386,478,080 B, elapsed 5.01s; N=2000,d=64,K=200 (full 10%) peak 38,924,288 B,
    elapsed 0.536s; K=10000 only estimate (7.68e11 component MACs, ~4.6h linear
    extrapolation, NOT measured). Production no N? allocation.
  - Regressions: `runs/reg-check_baseline_short_contract.log`,
    `runs/reg-check_baseline_short_numeric.log`, `runs/reg-check_artifact_job.log`,
    `runs/reg-check_exp002_alignment.log` exit 0; Length/Superfiltering/config/
    reuse gates pass in check_gip_sc.
- G2 targeted review/fix: Full V3 now builds an explicit mixed snapshot on every
  non-v0 search round too (same full legal candidate set retained, previous
  model cells preserved for unrefreshed non-focus skills), instead of only
  delegating to focus-scoped RefreshResult view. New regression program starts
  with NLLSelect over all eligible (no initial SkillSelect), cross-skill visible
  and read, then SkillSelect/SampleSelect; `runs/check_g2_visibility.py` ->
  `runs/g2-visibility-check5.log`, exit 0, root `runs/e2g2v-12152308-999bc9`:
  visible IDs, NLL inputs/outputs, ordered training IDs, candidate scores and
  snapshot read values match; mixed snapshot has >=2 model hashes in rounds 2/3;
  `runs/v3-same-input16.log` exit 0 after fix.
- G3 targeted review/fix: added real crash window
  `SELF_CURATE_FAULT_NICE_BEFORE_COMMIT`: after NICE result/evidence written and
  before attempt appended to v3-state.json, persist hash-bound pending attempt;
  new-process resume validates header/model/exposure/round/attempt/pending hash/
  all evidence file hashes/flow identity/batch order, restores snapshot/history,
  commits attempt without recomputing NICE rollout/scoring. Tampered pending
  (incl. self-consistent hash), tampered evidence and truncated pending all fail
  closed without state mutation. `runs/check_nice_before_commit_recovery.py` ->
  `runs/nice-before-commit-check1.log`, exit 0, root
  `runs/e2g3n-12152316-dde1ac`: v3 and v3_no_trace both recover, original
  flow/nice-analysis bytes/mtime unchanged, round2 snapshot restored, selections/
  model updates/best attempts equal continuous baseline. Original 24-cell fault
  matrix retained and rerun separately.
- Final matrix (post GIP/G2/G3 source): `runs/check_exp002_ablations.py` ->
  `runs/repair-ablation-check25.log`, exit 0, root `runs/e2a-12152327-e30f72`;
  CLI preflight/run/summary `runs/cli-preflight-g2.log`, `runs/cli-run-g2.log`,
  `runs/cli-summary-g2.log` exit 0; source-binding combined
  `978a9ea3f01481a5855542692b40afc6adebaa45dfef75b4541e7af78444dba0`.
  Real ModernBERT-Base weights/tokenizer freeze, target GPU SFT, checkers/Adam/
  graders/benchmarks and site approval remain server-only; no external API/Git/GPU
  used locally.


- Final retained 24-cell fault matrix after GIP/G2/G3 changes:
  `runs/check_exp002_faults.py` -> `runs/repair-faults29.log`, exit 0,
  root `runs/e2f-12152327-a97e1b` (24 cells, all baseline comparisons pass,
  fault env cleared, PID/recovery/ledger/snapshot/checkpoint records intact).

## 2026-12-16 GIP+SC production review (NICE/synthetic/binding/cache/timing)

- NICE production windows: `runs/check_nice_production_recovery.py` ->
  `runs/nice-production-recovery.log`, exit 0, root
  `runs/e2np-12160126-667469`.  No-fault v3/v3_no_trace baselines persisted all
  15 valid NICE attempts with operation/publication + per-attempt commit markers;
  v0 produced none.  Both variants recovered non-first attempt 2 in round 2 from
  three windows (after NICE publication before Leval/Lopt, before attempt commit,
  after state commit before pending cleanup); tampered evidence rejected,
  original NICE/mtime/operation/publication and persisted evidence preserved,
  resumed selections/models/best-attempts match continuous baselines.
- GIP production review: `runs/check_gip_sc_production_review.py` ->
  `runs/gip-sc-production-review.log`, exit 0, root
  `runs/e2gpr-12160144-39f71e`.
  Synthetic: lock/vector/selection identity/receipt/complete/metadata/cache hit/
  plan/job all true; missing/conflicting markers and formal synthetic refused.
  Binding: trusted receipt/plan positive for three independent target models;
  swapped K/lambda, self-consistent reorder, non-GIP, wrong model, no trusted
  expectation all refused; canonical cross-render pool accepted.
  Tokenizer/training: real tokenizer content/template/special-token/supervision
  fingerprints differ independently per model; single/multi-turn IF,
  system/user/history masks, final assistant payload+EOS, overlength reject and
  supervision-policy fingerprint change verified; model asset mutation
  invalidates prior verification.
  Jobs/plans: integration.build_plan propagates synthetic/binding; three
  independent jobs written serially and verified in parallel preflight with equal
  hashes; single-job CLI works.
  Cache: two-process fresh run one compute/one cache hit; partial finalize with
  zero greedy preserves complete hash; interrupted selection publication recovers;
  modified steps/metrics, truncated complete and complete-before-selection refuse;
  cache hit encoder=0/greedy=0.
  Timing (same resident N=100000,d=768 vectors): scan K=3/32/128 =
  0.706s/7.170s/27.171s; initialization 0.336s; vector write 1.616s/read 0.124s;
  K=10000 only slope estimate ~2118s total, measured=false.
- GIP original algorithm acceptance after changes: `runs/check_gip_sc.py` ->
  `runs/gip-sc-check-production.log`, exit 0, root
  `runs/e2g-s-12160146-2c8fb8`.
- Regression after changes: G2 `runs/g2-visibility-production.log` exit 0 root
  `runs/e2g2v-12160147-3154db`; same-input
  `runs/v3-same-input-production.log` exit 0 root `runs/e2g-12160150-0e4a5e`;
  G3 `runs/nice-before-commit-production.log` exit 0 root
  `runs/e2g3n-12160153-aa0a23`; 12-branch ablation
  `runs/repair-ablation-check-production.log` exit 0 root
  `runs/e2a-12160200-fa4294`; short contract/numeric, artifact job and alignment
  logs `runs/reg-check_*production.log` exit 0.
- Retained 24-cell fault matrix after production review changes:
  `runs/check_exp002_faults.py` -> `runs/repair-faults-production.log`, exit 0,
  root `runs/e2f-12160209-9dc10c` (24 cells, all continuous-baseline comparisons
  pass; fault env cleared; PID/recovery/ledger/snapshot/checkpoint records intact).
  Extra closure regression `runs/check_v1_production_closure.py` ->
  `runs/v1-production-closure-production.log`, exit 0.
- Old-evidence defects verified read-only without modifying old directories:
  `runs/e2g-s-12152243-3e06d1` has invalid public receipt hash (artifacts added
  after `receipt_hash` computation) and selection complete metadata
  `synthetic=false` conflicting with vector/identity/encoder synthetic=true;
  new code rejects both old artifacts.
- Real ModernBERT weights/tokenizer/40-hex freeze, GPU SFT, official checker/
  Adam/grader/benchmark and site approval remain server-only.  No GPU, external
  API, Git operation or old evidence directory modification was used locally.

## 2026-12-16 GIP+SC training gate and V1 mixed snapshot regression

### GIP+SC plan-anchored training gate

- Gap reproduced before fix: old evidence `runs/e2gpr-12160144-39f71e/jobs-serial/*.json`
  (orig / delete target_model_verification / synthetic=false / target_model=other)
  passed public `verify_training_job`, and deleting selection_artifact returned None.
  New gate rejects all five variants read-only (`old_jobs_checked=3`, no old dir edits).
- Production path: new `baselines/gip_sc/training_gate.py` with
  `verify_gip_training_job`, `verify_gip_training_job_standalone`,
  `enforce_plan_job_gate`, `plan_context_for`; `selection_artifact.verify_training_job`
  routes declared/plan-identified GIP job to the standalone gate and preserves
  ordinary no-artifact behavior; `consumer` verifies target/tokenizer/data with
  trusted binding/receipt/plan anchors and no recursion. `integration.build_plan`
  takes explicit `target_specs` (model_path/tokenizer_path/base_job/training/formal/
  supervision/max_length), emits verified GIP jobs and plan-level `gip_targets`/
  `gip_jobs`/formal markers; `training.build_job` materializes GIP rows to sibling
  `*-gip-training-data.jsonl`; `training.ordinary.train` direct entry gates before
  CUDA. Serial and parallel ordinary workers gate before trainer and before reuse/
  retired receipts; results use `.get('method')` so deleting method cannot crash
  into ordinary path. GIP-only cross-render consumption validates canonical pool
  identity/per-ID canonical content/order; other methods keep strict
  `pool.fingerprint`.
- Supervision: `training/supervision.py` adds `build_expected_example`/
  `validate_encoded_example`; `encode_example` reuses them. Row-level checks compare
  labels/input_ids at the production template's final assistant end position and
  legal EOS/tail padding; body EOS, missing tail, supervised user/system/history
  assistant, last-only historical assistant and empty-answer-only terminator are
  rejected; default policy is `assistant-payload-and-template-eos-v2`; preflight
  max_length/policy cannot diverge from training.
- Final local CPU evidence: `runs/check_gip_training_gate.py` ->
  `runs/final-check_gip_training_gate.log` exit 0, root
  `runs/e2gate-12161614-4c5f78`. Three-target tiny synthetic serial and parallel
  plans each reach a countable CPU trainer once per model (resume 0), same ordered
  IDs `coding-004,coding-023,coding-010`, 11 supervised/10 payload tokens per row,
  independent tokenizer/template/supervision/verification fingerprints;
  `training.build_job` positives each trainer_calls=1; llama31_8b cross-render
  positive; non-GIP ordinary positive serial/parallel trainer_calls=1 and non-GIP
  cross-render rejected. 17 negative categories (including old five, delete
  method+binding/artifact/target verification, wrong model asset/template/length/
  policy, cross-model verification swap, formal synthetic runtime/build, data
  SHA/content tamper, self-consistent re-signed data content and artifact reorder)
  all rejected in serial and parallel with trainer_calls=0/0; incomplete-restart
  tamper rejected on revalidation with restart trainer_calls=0; direct training
  entry rejected before CUDA; all six strict supervision negatives rejected.
- Related regressions final logs exit 0: `runs/final-check_gip_sc_production_review.log`
  root `runs/e2gpr-12161614-153b4e`; `runs/final-check_gip_sc.log` root
  `runs/e2g-s-12161614-ed41a9`; `runs/final-check_artifact_job.log`;
  `runs/final-check_baseline_short_contract.log`; `runs/final-check_baseline_short_numeric.log`;
  `runs/final-check_v3_same_input.log` root `runs/e2g-12161546-110907`;
  `runs/final-check_g2_visibility.log` root `runs/e2g2v-12161546-5312aa`;
  `runs/final-check_s0_production_selection.log` root `runs/e2b2-12161554-d48b71`;
  `runs/final-check_exp002_alignment.log`; `runs/final-check_exp002_cli_roundtrip.log`
  root `runs/e2g4-12161620-3f8dae`; `runs/final-check_v1_production_closure.log`;
  `runs/final-check_nice_production_recovery.log` root `runs/e2np-12161554-a60ba9`;
  ordinary CLI preflight/summary on final 12-branch root:
  `runs/final-ordinary-cli-preflight.log` (`ready`, 12 checks) and
  `runs/final-ordinary-cli-summary.log` (dev macro all 1.0, benchmark missing).

### EXP002 V1 mixed snapshot regression

- Before fix reproduction `runs/repro_v1_snapshot_before.py` ->
  `runs/v1-snapshot-before-fix.log` exit 1, root `runs/e2v1repro-12161249-a0b242`:
  all three families V1 had `snapshot_history=[1]` while metrics_source was
  `s0/refreshed/refreshed`. After fix same script -> `runs/v1-snapshot-after-draft.log`
  exit 0, root `runs/e2v1repro-12161254-e98d7f`, snapshot_history `[1,2,3]`.
- Production fix: `v3_experiment.py` builds/persists per-sample/per-metric mixed
  MetricSnapshot on fixed V1 rounds 2/3 over full locked pool; round `snapshot_history`
  `[1]` for V0 and `[1,2,3]` for refreshing variants; metric_versions projected from
  persisted snapshot cells; `validate_snapshot_history_state` used by V3 load and
  `exp002_ablation.execute` completed-state shortcut so missing/tampered/truncated or
  wrong-S0 history is rejected even when complete=true; `_RefreshView.focused_context`
  with snapshot exposes full-pool SnapshotView so refresh scope cannot shrink P0 legal
  pool; `SELF_CURATE_FAULT_AFTER_SNAPSHOT` added for persisted-snapshot crash window;
  `v3_production.py` candidate_sft inner_factory initializes NICE report/distribution
  defaults so local three-skill search probes run.
- Final local CPU evidence: `runs/check_v1_snapshot_regression.py` ->
  `runs/final-check_v1_snapshot_regression.log` exit 0, root
  `runs/e2v1snap-12161710-6e440d`. 3-skill fixture 270 rows / 210 train, K=21,
  quotas [7,7,7]. V0 continuous stays S0 all three rounds with snapshot rounds [1];
  V1 continuous has snapshot rounds [1,2,3], 210-row mapping, round2 two model
  sources and round3 three model sources, mixed metric_versions. Recovery after
  round2 (`after_two_rounds`, pre rounds [1,2]) and after round3 snapshot persisted
  (`after_snapshot_persisted`, pre rounds [1,2,3] with only 2 completed rounds) resume
  in a new process and match continuous semantic snapshots, metric versions,
  selections/training order, exposure, model before/after and cost receipt hashes;
  persisted snapshot hashes preserved. Incomplete-state and completed-state tampering
  (value checksum, missing history, bad round identity, missing snapshot hash, old
  truncated [1] history) all rejected; valid complete state returns already_complete.
  Old defect evidence `runs/e2a-12160200-fa4294` read-only still shows [1] and is
  rejected by new validation for all three families.
- 12-branch ablation final: `runs/check_exp002_ablations.py` ->
  `runs/final-check_exp002_ablations.log` exit 0, root `runs/e2a-12161711-922b6d`.
  All 12 branches complete with expected attempt counts; every V0 branch snapshot
  rounds [1] and every V1/V3_no_trace/V3 branch [1,2,3]; snapshot hash/round/program/
  exposure/full-pool coverage, model source, metric_versions and operator-read cells
  validated per round. Local 3-skill refresh fixture (270 rows, 210 train, K=21,
  quotas [7,7,7]) independently recomputes NLL and entropy rankings/orders; round2
  retains unrefreshed P0 rows and round3 mixes M0/M1/M2 and selects 5 unrefreshed
  rows; refreshed-only order differs, round3 wrong S0 order differs, flow NLL node
  reference_hash/feature keys/spec cells match the frozen snapshot, and entropy
  rankings differ from NLL.
- 24-cell fault matrix final: `runs/check_exp002_faults.py` ->
  `runs/final-check_exp002_faults.log` exit 0, root `runs/e2f-12161711-3dba77`
  (4 variants x required breakpoints + policy/NICE extras; new-process resume
  preserves snapshot hashes and matches continuous semantic snapshots, selections,
  models, costs and checkpoint model states; fault env cleared).

Local CPU/tiny synthetic only. Real ModernBERT-Base weights/tokenizer/40-hex commit
freeze, real GPU FSDP2 SFT, official checker/Adam/grader/benchmarks, site approval and
K=10000 measured timing remain server work; K=10000 is still slope-only with
measured=false. No GPU, container, external API, Git operation or old evidence
modification was used locally.

## 2026-12-16 EXP002 formal ablation and baseline preparation

- Added `configs/ordinary/exp002_formal.json` (single formal scope config;
  datasets=null, selection_fraction=null, subset_epochs=null, approved=false,
  synthetic=false) and `src/self_curate/experiments/ordinary/exp002_formal.py`
  with `preview`/`inventory`/`plan`/`validate`/`execute`/`summary`; historical
  experiment-one and baseline configs/entries were not modified.
- Implemented: Decimal explicit-unit fraction parsing and exact quota plan;
  dataset registry/per-pool overrides and denominator exclusions; model alias
  normalization; experiment-one training contract diff; initial-job dedupe;
  strict reuse-receipt verification with missing/non_comparable reporting;
  baseline job/readiness/blocker generation for eight methods; four-ablation
  expansion via existing exp002_ablation with shared init count once per
  model/dataset/pool/seed and isolated variant/LR directories; shared selection
  keys/scopes (including GIP cross-model+LR single encode/select); UDS online
  budget (no static exact-K, no second SFT); result-table skeleton with explicit
  missing values; formal execution dispatch reusing baseline selectors/Mock or
  ServerBackend/exp002_ablation with branch/GPU leases; GIP generic bypass refusal;
  source_code_hash binding in frozen plans; external API config/budget/env-name
  preparation without calls or secrets.
- New server handoff: `docs/HANDOFF_EXP002_FORMAL_ZH.md` (preparation version)
  with pending user/server fields, single-config workflow, asset/model links and
  revisions, HF_TOKEN/API env names, shared init/execution/resume/summary commands,
  resource reuse and cleanup/isolation rules, and missing server validations.
- Local CPU acceptance (synthetic only): `runs/check_exp002_formal_prep.py` ->
  `runs/formal-prep-check-final.log` exit 0, root
  `runs/e2formal-12161920-2cfd0e`: empty preview/inventory and zero-output formal
  refusal; non-divisible K (N=21, 20% -> K=4, quotas [1,1,2]) one-model plan with
  four variants + eight methods; three-model two-LR plan 72 jobs / 3 Initial /
  3 shared init / 18 selection records (shared across LR as scoped) / unique dirs;
  alias `llama31_8b -> llama8b`; fraction 20%->40% K 4->8 and subset_epochs 1->2
  changed plan/training epochs; per-dataset fraction override and K<3 rejection;
  Length training through formal scheduler for both LRs sharing one frozen
  manifest/data order, actual trainer params verified, resume already_complete
  without extra trainer calls; blocked GIP job trainer calls 0 while ready Length
  still trains; UDS online budget/effective update 32/single online branch/resume;
  V3 formal-scheduler branch via existing ablation fixture completed 3 rounds/
  15 attempts and resumed already_complete; summary explicit missing/statuses;
  old exp003 expansion 102 branches and old baseline CLI status still exit 0.
- CLI smoke `runs/formal-cli-smoke.log` exit 0: empty preview/inventory/plan
  refusal with no output dir, synthetic plan/validate/execute/summary. Baseline
  short contract/numeric regressions and doc encoding exit 0
  (`runs/formal-reg-check_baseline_short_contract.log`,
  `runs/formal-reg-check_baseline_short_numeric.log`; compileall exit 0).
- Remaining: user must confirm datasets/fractions/subset_epochs/approval/model+
  method subsets/external API capabilities; server must provide real model/data/
  benchmark/checker/grader assets, ModernBERT/GPT-2/warmup/gradient/scoring Adam
  bindings, GPU/FSDP2/vLLM/service-switch/lock validation and official runs.
  No real experiment was launched; no Git/GPU/download/API operation was used.
## 2026-12-16 EXP002 formal execution-chain repair (local synthetic)

- Repaired `src/self_curate/experiments/ordinary/exp002_formal.py`: isolated
  per-job ablation bundle paths and `materialize-bundle` / validation from frozen
  job+shared package; validation checks model/legal N/K/quotas/LR/subset_epochs/
  global32/supervision/topology/devices and rejects swap/missing before trainer;
  synthetic V0/V1/V3 execute records actual epochs/LR/exposure through CPU trainer,
  formal path reuses `exp002_ablation` and resolves/checks final checkpoint.
- Added `execute-initial` and pre-training Initial dependency gate: formal receipts
  bind plan/protocol/model/result hashes; missing/expired/tampered/formal-synthetic
  negatives (7 cases) rejected with trainer/evaluator 0 calls; reuse and completed
  Initial not re-evaluated; synthetic missing-Initial CLI `execute` exit 1.
- Final evaluation uses `sampling_metrics.evaluate` for static/UDS/ablation with
  math independent greedy+8 draws checked (9 components; pass@1/greedy/pass@8/
  avg@8); injected benchmark failure leaves training_complete/evaluation_incomplete
  and resume only fills missing benchmark (1 new eval, 0 retrains). Branch receipts
  split training/evaluation status and keep final benchmark invisible to roles.
- `execute_plan` writes unique per-invocation result files (no overwritten
  `execution-summary.json`); `summarize` rebuilds from branch receipts/states,
  separates training/evaluation status, outputs per-benchmark Initial/Final/delta,
  cost with `missing` not zero, comparability, tamper detection and computed
  `formal_run` (false for all synthetic runs).
- Baseline selection uses blocked legal subpool (N=29 raw -> K raw 7 vs legal N=26
  -> frozen K=6), concurrent two-LR same selection_key executes selector CLI once,
  excludes dev IDs, and raw-pool job binding is rejected. GIP has dedicated formal
  dispatch through existing target job builder/independent plan gate/common
  trainer: tiny imported selection reached CPU trainer once with exact IDs/anchor/
  verification; tampered receipt, missing target tokenizer and missing encoder
  assets blocked (0 trainer calls); generic bypass rejected. Boolean `assets=true`
  does not clear blockers; missing vector/features manifests or AutoSelection/
  Claude dedicated entries report explicit errors; UDS receives online `uds`
  params and resume does not retrain.
- Acceptance: `python runs/check_exp002_formal_execution.py` exit 0, root
  `runs/e2exec-12162134-866bc7`, log `runs/check_exp002_formal_execution.log`
  (all synthetic local CPU). Updated `docs/HANDOFF_EXP002_FORMAL_ZH.md` commands/
  interface status and `docs/decisions.md`. Real ModernBERT/weights/data/benchmarks/
  graders/GPU FSDP2/vLLM/API capability and user datasets/fraction/subset_epochs/
  approval remain server/user pending; no real run, Git, download or paid API used.
## 2026-12-16 EXP002 final dispatch three targeted fixes (local synthetic)

- Formal ablation dispatch removed the state-presence synthetic rounded
  simulation; both formal/synthetic CPU integration call existing
  `exp002_ablation.execute` -> `ServerV3BundleRuntime`/`V3Runner`; formal tasks
  forbid mock backend. Final model recovery verifies `v3-state`, round stage/cost
  receipts and `round-3/full` fingerprint, restores `ServerBackend.evaluate`
  fields, and rejects corrupt/wrong models before evaluation.
- Acceptance `python runs/check_exp002_dispatch_final.py` exit 0; root
  `runs/e2d-12162319-755811`; item logs `item1_recovery.log`,
  `item2_framework.log`, `item3_gip_lock.log`.
  - Item1: tiny V3 Final failure, role server stopped, new-process resume ran
    only missing `ifbench` (1 evaluator call, 0 trainer), V3 state/role/round/
    scoring unchanged; corrupt checkpoint rejected with 0 eval; ServerBackend
    verify_model check passed (`item1_server_eval_fields.json`).
  - Item2: one tiny model, 20% fraction, 2 epochs, M=4: V1 two LRs real
    v3-state 3 snapshots, K=36 quota [12,12,12], LR 5e-6/1e-5 consumed with 2
    epochs; V3 one LR 15 attempts/12 revisions, per-round best manifest equals
    trainer order, first batch differs from pool first K.
  - Item3: GIP cold start empty selection_dir with tiny frozen vectors: two LR
    threads through formal entry real GIP CLI, greedy called once, both branches
    completed with same ordered IDs, 0 half-publish rejections; import still
    validates and tamper rejected with 0 trainer calls.
- Updated `docs/decisions.md` and necessary startup notes in
  `docs/HANDOFF_EXP002_FORMAL_ZH.md`. Real user/server fields and assets remain
  pending; no Git/GPU/network/download/paid API used.
## 2026-12-17 EXP002 formal Final production checkpoint contract (local CPU)

- Fixed `src/self_curate/experiments/ordinary/exp002_formal.py` to consume
  production `BackendTrainer`/`build_training_stages` layout: exact
  `round-N/training/checkpoint-<step>` checkpoint and checkpoint-local
  `training-cost.json`, retained full production model fields, checked
  batch/stage/v3-state manifests, cost SHA, authorized paths,
  base/parent/current chain, and called real `ServerBackend.verify_model`.
  Explicit `weights_hash` semantics are separate from composite production
  identity; explicit synthetic tiny layout remains supported only under
  synthetic plans.
- New focused contract check `runs/check_exp002_checkpoint_contract.py` exit 0,
  root `runs/e2c-12170024-9f4e6c`, log
  `runs/e2c-12170024-9f4e6c/checkpoint_contract.log` and
  `runs/check_exp002_checkpoint_contract.log`: real BackendTrainer +
  build_training_stages created 3 rounds of checkpoint-1/2 with cost only under
  each checkpoint; old layout paths (round-N/training-cost.json, round-3/full,
  trainer-consumption.json) were absent, reproducing previous failure
  condition. First Final succeeded for livecodebench then injected ifbench
  failure returned incomplete; resume evaluated only ifbench (1 eval, trainer 0);
  completed reuse evaluated/trained 0; parent/cost/weight tampering each gave
  0 evaluator/0 trainer calls; production final model preserved identity/base/
  parent/full_checkpoint/training_cost and real verify_model passed; explicit
  weights_hash conflict rejected. Legacy explicit synthetic tiny branch was
  rechecked read-only against preserved `runs/e2d-12162319-755811` and still
  matches the previous receipt identity.
- Updated `docs/decisions.md` and startup notes in
  `docs/HANDOFF_EXP002_FORMAL_ZH.md`. No Git/GPU/download/paid service; no old
  evidence was modified.
## 2026-12-18 EXP003 framework LoRA lab24 single-GPU profile (local CPU)

- Added explicit `configs/ordinary/exp003_framework_lora_lab24.json` and
  `exp003_six_run` optional `lora_lab24` profile for Qwen3-4B single-GPU 24GB
  (old 48GB/full entries and default six entries unchanged): original revision,
  BF16 frozen base, PEFT r8/alpha16, micro1×accum32, max_length2048, explicit
  gradient checkpointing, unchanged roles/NICE M=1/32K/10% quota/dev=20 and IF
  benchmarks; no quantization/shortening/M/fixture/scoring skip.
- Added `framework_lab24.py` startup/stage manager and wired it into
  `site_builder`/`framework_production_site`/`backend`/`peft_store`/
  `torch_backend`/`v3_production`: explicit UUID/BF16/NVML/port/32K capacity
  checks, one owned vLLM service receiving max_num_seqs=1/utilization/32K flags,
  serial stage release, adapter reload fingerprint verification, CPU/read-only
  Adam/gradient/projection settings, NVML stage peak/release receipts and
  explicit failure stage/memory/adjustment reporting; only owned service is
  stopped. Trainer gradient_checkpointing forwarding and adapter path registry
  for current-model refresh/NICE verified by contract checks.
- Added `scripts/ordinary/framework_lora_lab24.sh`,
  `scripts/ordinary/framework_lora_lab24_probe.py` and
  `docs/HANDOFF_FRAMEWORK_LORA_LAB24_ZH.md` with conda/tmux/SSH setup, fixed
  asset reuse/download, bindings/role/checker/Adam commands, single-GPU probe
  and resume variables. Probe includes preflight, owned service long-context
  tool roundtrip, adapter reload and real 2048 LoRA step; real NICE module/
  Adam asset is an explicit server dependency.
- Local CPU acceptance `python runs/check_lab24_framework.py` exit 0 (synthetic
  config/bundle/CLI/lifecycle simulation only; real 24GB/vLLM/NICE not run).
  No Git/GPU/download/API or old evidence changes.
## 2026-12-18 framework short-test observability (local CPU)

- Added output-only `experiments/ordinary/observability.py` (`RunObserver`,
  `ProgressTask`, role trace, heartbeat, TTY dynamic vs plain non-TTY rendering,
  timestamped control-free `progress.log`, actual-speed stage/overall ETA and
  “估算中” until enough completions) and hooks in `v3_experiment` /
  `v3_production` / `agents.runtime` / `smol_client` / `signals.service` /
  `framework_nice` / `framework_adapters` / `framework_production_site` /
  `evaluation` / `grade` / `training.ordinary` / `backend` for startup, total
  outer/inner stage, role activity, refresh, NICE rollout/sample/scoring,
  training steps, dev/benchmark per-question work, inner/round summaries and
  resume counts. Existing selection/scoring/training/recovery/cost behavior
  unchanged.
- Added `runs/check_framework_observability.py` and ran it on local CPU: PASS
  (exit 0; TTY dynamic progress, redirected control-free log, heartbeat,
  role/inner/round summaries, resume completed/skipped/remaining). No Git/GPU/
  model/download/API or old evidence changes; existing real-server checks
  remain server-only.
- Observability failures now degrade to no progress display with at most one
  `[观测降级]` diagnostic; protection only covers display/progress callbacks and
  independent `progress.log`, not core training/scoring/state/cost/evidence
  writes. Updated `runs/check_server_v3_harness.py` to current
  `skill_conditioned_v1`: normal 32K/2048 composition PASS with full stages and
  15 attempts; separate 8K/1024 negative case rejected before HTTP as expected
  with no repair call or training, recorded `compatible_pass=false` (not a
  compatibility pass). Latest log `runs/check_server_v3_harness_v2.log`,
  summary `runs/server-v3-harness/check-summary.json`; targeted safety check
  `runs/targeted-observability-check-1218204916/results.json` PASS.


## 2026-12-18 EXP003 framework LoRA dual4090 two-GPU profile (local CPU)

- Added explicit `configs/ordinary/exp003_framework_lora_dual4090.json`
  (`profile=framework_lora_dual4090`, six-run key `lora_dual4090`) and
  `framework_dual4090.py` / `dual_worker.py`; old lab24/48GB/full entries and
  default six entries unchanged. Resources gpus=2/24GB but training remains
  world_size=1, micro1, accum32, global32, max_length=2048, gradient
  checkpointing, frozen BF16 base, PEFT r8/alpha16, NICE M=1, 32K context,
  10% quota, 3 rounds x 5 attempts and dev=20. Config/preflight negatives reject
  quantization, shortened context/length, M/geometry/round changes, duplicate
  UUID and same ports.
- Wired dual profile through `exp003_bundle`, `framework_prepare`, `site_builder`
  and `exp003_six_run`; `--role-gpu-uuid`/`--compute-gpu-uuid` are required and
  written to new bundle hardware. Dual preflight checks UUID pair, BF16 model,
  ports, tool parser/templates, dev rows, modules/checker/scoring assets and
  bindings; no fixture fallback.
- `Dual4090StageManager` owns two explicit physical cards, separate kernel
  leases/ports/directories, parent CUDA-free environment and owned service
  lifecycles. Role card runs only shared role vLLM; compute card runs serial
  refresh/NICE/training/dev/benchmark in isolated children with exactly one
  `CUDA_VISIBLE_DEVICES` UUID and child `cuda:0` mapping. Effective defaults
  passed/printed: max_num_seqs=1, max_model_len=32768,
  gpu_memory_utilization=0.75, max_num_batched_tokens=2048, chunked prefill,
  qwen3_xml, max_lora_rank=16, ports 8101/8102, output reserve 2048/margin64.
- Service identity checks cover served ModelRef, base/adapter file fingerprints
  and endpoint capacity; adapter switches wait for owned in-flight requests and
  verify post-switch adapter bytes; role service is not switched by
  candidate/NICE/dev/new training until the accepted ModelRef role call. Dev
  uses explicit optional endpoint/model_id routing to the compute service.
  Resume reconstructs service from state current_model without retraining.
  Stage overlap rejected; vLLM stop/NVML release verified before next stage;
  OOM diagnostics both cards + CPU memory + state path saved, with at most one
  logged capacity retry (`capacity-retry.json`) and no auto-restart. `gpu-cost.json`
  accounts each card lease/residency once with explicit basis and missing USD.
- Added launcher `scripts/ordinary/framework_lora_dual4090.sh` (env/prepare/
  plan/probe/initial/run/resume/final/logs), server probe
  `scripts/ordinary/framework_lora_dual4090_probe.py` (preflight, role-service,
  compute-dev, train-step, nice-contract, optional nice-score with real
  request/batch, two-card-handoff), benchmark runner
  `scripts/ordinary/framework_lora_dual4090_bench.py` and Chinese manual
  `docs/HANDOFF_FRAMEWORK_LORA_DUAL4090_ZH.md` using rsi/LAB24_ENV=CONDA_PREFIX,
  quoted `/data/fqzhou/self-curate qz`, asset reuse and single-line tmux
  run/resume commands.
- Local CPU/fake-device acceptance `PYTHONPATH="src;runs" python
  runs/check_dual4090_framework.py` PASS (exit 0; latest root
  `runs/dual4090-check-1218225250/results.json`, log
  `runs/check_dual4090_framework_latest.log`): config/bundle/plan/preflight,
  two-card routing/ports/dirs, serial stages, refresh/NICE compute workers,
  role persistence, adapter switching/base unchanged, benchmark compute stage,
  duplicate/wrong-device rejection, one-shot capacity retry, state recovery
  with 0 trainer calls, observability kept out of role payloads, lease release
  and per-card gpu_hours. Existing tiny three-round five-attempt regression
  `FRAMEWORK_PROFILE=lora FRAMEWORK_FAMILY=qwen3 python
  runs/check_framework_composition.py` completed PASS (15 attempts, 3 rounds,
  quota 18). Existing single-card lab24 CPU regression
  `python runs/check_lab24_framework.py` also PASS exit 0 (log
  `runs/check_lab24_regression.log`), preserving old profile semantics. Real
  4090 GPU/vLLM/NICE/server asset probe remains pending
  and is not claimed by CPU results.


## 2026-12-18 dual4090 child device/Ray/monitor audit (local CPU)

- Added `device_env.py` and wired explicit child env into dual vLLM/training
  paths, `backend.ServerBackend` train/serve/evaluate, dual_worker, dual
  probe/bench and lab24 probe; graders explicitly empty CUDA/NVIDIA visibility
  and no GPU mounts. Child env sets exact CUDA_VISIBLE_DEVICES before module/
  torch/vLLM import, strips shared Ray address/cluster/job vars, and isolates
  `RAY_TMPDIR`; project has no Ray usage.
- NVML sampler/manager/probe query only the task's two assigned UUIDs, record
  monitored/queried UUIDs, observed pids, monitor thread stop state and
  actual NVML process-to-GPU mapping; owned process-group termination and
  card-idle cleanup verified on normal/error paths; probe receipt fails on
  foreign/other-card process placement.
- Extended `runs/check_dual4090_framework.py` (PASS exit 0, latest root
  `runs/dual4090-check-1218225250/results.json`, log
  `runs/check_dual4090_framework_latest.log`) with third fake GPU never queried,
  Ray env sanitization in child/worker, monitor thread stopped, service receipt
  process mapping and probe mapping helper foreign-process rejection.
  `runs/check_lab24_framework.py` rerun PASS exit 0
  (`runs/check_lab24_regression.log`). No real GPU/Ray/vLLM run performed.
Dual4090 CPU bootstrap added. Synthetic pool with stub benchmark generator checked twice for exclusions and repeatability. Real model, checker, Adam, bindings and GPU execution remain unverified.
Dual4090 Multi-IF now reads all turn content fields for exclusion and distinguishes empty parses from ID collisions.
Dual4090 Multi-IF nested kwargs fixture passed 896/909, 13 excluded, malformed entries rejected and mock grader received dictionaries. Real CSV pending server check.

### 2026-12-18 lab dev180
Opt in with FRAMEWORK_IF_CHECKER_MODULE=self_curate.experiments.ordinary.if_dev180 only for the lab format smoke. Run python -m self_curate.experiments.ordinary.if_dev180 lab24 to verify the split. check(task, answer) binds ID and user prompt, returns passed and failed_rules. Partial surface rules only, including heuristic language, segmentation and inferred lowercase for the chess task. No semantic grading, official benchmark use or formal reward validation. CPU replay matched 180 tasks, rejected 180 empty answers and accepted 101 supplied responses. Server and Adam remain unverified.

Lab only, 2026-12-18. With rsi active and ROLE_GPU_UUID and COMPUTE_GPU_UUID set, run python scripts/ordinary/check_dual4090_all.py from the project. See lab24/dual4090/audit-*/summary.json. Only supply a trusted local NICE_PROBE_INPUT pickle. Uses isolated probe outputs and the dev180 proxy by default. No formal run. CPU missing-input propagation tested, hardware pending.

Dual4090 lab diagnostics. When formal assets are absent but hardware checks pass, check_dual4090_all.py runs isolated hardware-only train-step (one disposable update on an admitted training row), role-service, compute-dev and two-card-handoff. Rechecks both devices and ports before each probe. No dev answer in generation input. See audit-*/hardware and hardware-*.log. A blocked formal preflight still exits nonzero. CPU mocked dispatch tested only.

2026-12-19 Dual4090 lab only. The audit and shell launcher default VLLM_USE_FLASHINFER_SAMPLER=0 because nvcc rejected --compress-mode=size in FlashInfer sampling JIT. Explicit 1 opts back in. Record sampler choice for reproducibility. Real GPU verification pending.

Dual4090 audit --services-only checks three hardware services only. Each checks its own ports with bounded wait and Linux SO_REUSEADDR. Exit zero in this mode covers only these three probes. Windows socket check passed. Linux GPU pending.

2026-12-19 Dual4090 original Qwen3-4B uses hermes and non-thinking probe messages. python scripts/ordinary/check_dual4090_all.py --role-only checks automatic lookup, arguments and nonce return only. Mocked HTTP checks passed. GPU validation pending.

Dual4090 role probe wraps the full dev prompt as inert JSON. First request uses auto, second disables further tools and requires a stopped exact random echo after stripping whitespace. CPU mocked positive and four negative cases passed. GPU pending.

Dual4090 role-only update. Separate longest fitting dev generation (role-dev-generation.json, capacity only) from standalone auto lookup and exact nonce echo (role-lookup.json). Both required. No combined long-context tool-use claim. Mock checks only.

Dual4090 role-lookup.json separates tool_result_seen from exact_echo. The latter remains mandatory. reply_shape masks the random value. CPU mocked checks only.

2026-12-19 [xiao 双 4090 续接记录](DUAL4090_RESUME_ZH.md)｜单步训练、计算卡推理、双卡交接分别通过。工具返回包含随机值，精确回显仍待 v4 复测。正式 preflight 被阻断。


## 2026-12-19 dual4090 first-server bootstrap and real leaf modules

Added the single resumable entry `scripts/ordinary/framework_lora_dual4090_bootstrap.py`
(backed by `experiments/ordinary/framework_dual4090_bootstrap.py`; shell
`framework_lora_dual4090.sh bootstrap` forwards to it).  It diagnoses missing
assets with concrete resolution commands, prepares frozen benchmark tasks,
excluded IDs/dev rows, initial A0 adapter, scoring Adam, provisional bindings,
bundle and plan, runs isolated two-card probes in fresh per-attempt directories,
verifies real probe receipts, publishes a hash-bound framework smoke receipt,
updates bindings, verifies the real `ServerBackend` gate, and runs a strict
non-provisional final preflight.  Each completed step has a SHA256 receipt in
ignored `lab24/dual4090/bootstrap-receipts/`; failures preserve their probe/log
directories and state; reruns skip verified steps.  No placeholder site module,
empty checker or fake score is generated.

Project-owned real leaves: `framework_if_checker.py` reuses frozen dev180
prompt rules for dev tasks (`official=false`, bound to ID+prompt) and can
delegate official benchmark rows only when the pinned grader root is supplied;
final benchmarks still use the grader container.  `framework_site_identity.py`
implements a real HTTP `/v1/models` endpoint/model/LoRA identity probe (no
structural-only fallback).  `framework_nice_evaluator.py` builds a real NICE
evaluator over the exact selected BatchManifest and current accepted LoRA
adapter using `NICEProductionProvider`/`framework_nice`, valid `if_dev180`
checker, real rollout/backward, streaming `nice_projection.project` into
8192/seed42 sketches (no full-vector accumulation), immutable named Adam,
complete cache identities and actual usage accounting.  The evaluator resolves
matching scoring assets by canonical accepted model hash/adapter hash and
rejects old-adapter/mismatched assets.

Scoring Adam source is explicit: the initial engineering A0 has no optimizer
history, so `framework_scoring_adam.py` performs real frozen-weight moment
calibration at fixed A0 (admitted training pool only, seed42 deterministic
subset, 600 records x 4 epochs, micro1/accum32/global32, max_length 2048,
BF16 forward/FP32 loss, gradient checkpointing) updating only FP32 named
Adam moments without any weight update.  It verifies base/adapter/parameter
bytes unchanged, publishes `nice-named-adam-v1` and
`framework-scoring-adam-asset-v1` bound to accepted A0 composite
`ModelRef.model_hash` and adapter fingerprint.  This does not alter initial
weights or protocol and never uses zero moments.

Framework bindings/smoke circularity is split: provisional bindings and bundle
preflight report `pending_before_formal`; real probe verification writes the
framework smoke receipt and updates canonical bindings (archiving provisional),
then `ServerBackend`/strict preflight accept only the verified receipt;
server smoke never authorizes a framework profile.  `probe nice-contract` and
`nice-score` now accept the full scoring manifest and default evaluator module;
bootstrap auto-generates a real selected-row/dev NICE probe input instead of
requiring a user pickle.  Preflight smoke requirement is profile-aware and
`allow-provisional-bindings` exists only for probe bootstrap.

Local CPU evidence: `runs/check_dual4090_bootstrap.py` PASS 16 checks (log
`runs/check_dual4090_bootstrap_latest.log`, results under ignored
`runs/bootstrap-check-*/results.json`): tiny native Qwen3 real-autograd scoring
Adam calibration (weights unchanged, tamper rejected), real NICE evaluator
(20 dev tasks, comparable, read-only, cache hits, mismatch rejected), bindings
smoke cycle/gate, plan and CLI check diagnostics.  Existing
`runs/check_dual4090_framework.py` PASS (log updated) and
`runs/check_lab24_framework.py` PASS; framework composition qwen3/lora PASS
(15 attempts/3 rounds/M=1).  Real Qwen3-4B weights, 4090 cards, vLLM, official
grader image, Docker containers, CUDA/FSDP and real probes remain server-only
validation; CPU results do not claim GPU/VRAM acceptance.

2026-12-19 xiao 用户回报 `audit-3_oiyktw` 的 hardware-role-service PASS。四项硬件探针分别通过，正式 preflight 未通过。继续见 [双卡续接记录](DUAL4090_RESUME_ZH.md)。

### 2026-12-19 xiao 双卡 IF 本地判分选项

仅本地双卡短测可显式设置 `export DUAL4090_IF_GRADER=local_python`。在已激活 rsi 的项目根目录执行 `python -m self_curate.experiments.ordinary.lab_if_grader check`。三仓库应在 lab24/assets/graders/{ifbench,multi_if,ifscale}，使用手册锁定的提交。检查会读取冻结题单并分别用第一题和诊断文本调用判分器，日志在 lab24/dual4090/logs/local-grade-*.log。不会生成正式分数。判断 IFScale 完整性时检查 src/inputs/pruned_rules.csv。保持该变量贯穿 bindings、Initial、Final。默认 Docker 模式不变。
本地模式仅支持三个可信 IF 源，使用独立 CPU Python 进程，环境变量白名单、临时 HOME、不可见 GPU，无容器级网络或文件隔离。不要用于代码评测。容器一致性及服务器判分仍待验证。

Dual4090 local IF grader supports DUAL4090_GRADER_PYTHON pointing to a dedicated Python venv with system site packages, and NLTK_DATA pointing to lab24/nltk_data. IFBench imports the nested package from a disposable copy to keep the checkout clean. Mocked CPU import tested. Server pending.

2026-12-19 xiao 已完成 scoring-adam、bindings、bundle、plan，三个 IF 本地样题通过。首次 preflight-a1 因启动器日志占用空目录而阻断。两级 preflight 启动日志现与输出目录同级，CPU 子进程已验证空目录与旧日志保留。上传 framework_dual4090_bootstrap.py 后在原 screen 执行 python scripts/ordinary/framework_lora_dual4090_bootstrap.py resume --root "$LAB24_ROOT" --steps probes，等待服务器验证。

Dual4090 bootstrap and shell launcher preserve existing proxy exclusions and bypass local vLLM endpoints. Server direct health 200 vs proxied 502. Allow the old health timeout to clean up before resume --steps probes. Local urllib bypass test passed.

2026-12-19 双 4090 启动修复。framework_prepare 在写入前验证 DedupSelect mode=exact。服务器 V3 仅在完整旧模板匹配时将 key=content_hash 在内存中转换，冻结文件保持原样。CPU 已复现缺 mode、多 key，并验证新旧程序 recipe_hash 一致、输入未变、改名或改 seed 的旧模板被拒。服务器主链待重试。

2026-12-19 双 4090 自有服务在 serve 前显式设置 port_base，避免新建计算后端默认监听 8000 而容量检查访问 8102。缺省属性回归修复前断言失败，修复后 runs/dual4090-check-1219165955 CPU/fake 通过。xiao 实机待恢复验证。

2026-12-19 Lopt round_policy 的 final_answer 发送前绑定五字段 schema、技能目录和反馈 ID。局限写入 rationale。原预算内最多允许一次无效方针后纠正，保留失败步骤，不从散文推断技能。Smol 1.26.0 本地脚本化 HTTP 验证先错后对及连续两错均只发两次请求，实机待验。

2026-12-19 Lopt 方针允许首轮全技能探索或选择子集。后续仅依据当前模型报告、可用数据和预算重新决定覆盖范围。技能覆盖不要求均分配额。未变更开发集与恢复协议。

2026-12-19 双卡短测的九个模型交互阶段在 Smol final_answer 上声明对应对象结构，Leval 采用交互 call/final。每个角色请求在已有步数和预算内最多纠正一次格式，保留阶段业务校验。CPU 本地 HTTP 组合 runs/fix-8e927f8-lora-qwen3-composition 完成 3×5。测试配置默认宽松回退，专项恢复用例显式启用生产严格模式，验证开发集与方针复用，见 runs/fix-stage-resume.log。服务器 Qwen 输出仍待实测。

2026-12-19 framework_lora_dual4090 信号刷新按冻结池记录数和 stats.context_tokens 总和设累计上限，显式 max_refresh_records、max_refresh_context_tokens 可收紧。Agent 单请求预算保持独立。CPU 合成 29612 条验证旧两道预算拒绝、新计划 ready、显式收紧仍拒绝。未运行服务器推理。

2026-12-19 双卡计算子进程非零退出时主日志显示阶段、退出码、有限长度错误摘要和 worker.log 路径。CPU 模拟有回执和无回执均通过。服务器 7 分 36 秒刷新失败原因待查。

2026-12-19 xiao 计算卡刷新 OOM。仅双卡 LoRA 刷新启用批内单一冻结模型，禁用生成 KV 缓存。逐次检查张量版本，发布前再次核对完整权重哈希，异常释放并清空该服务 token 缓存。逐条原始证据标注批次哈希校验模式。CPU 小型 Qwen3 PEFT 8 条对比单次加载和逐样本加载，按计算版本核验 NLL/entropy 一致，权重变更拒绝。真实显存待验证。

## 双 4090 信号刷新（可选）

在两张已绑定的卡均可用时，启动前导出 `DUAL4090_REFRESH_GPUS=2`。默认 1。仅用于默认刷新服务且未另设全池硬上限的双卡配置。按 token 负载分片，暂时停止本作业角色服务，两个单 UUID 子进程各加载冻结模型，按输入顺序合并并保留各自的成本回执。下次角色请求按需重启服务。单个样本仍须适合单卡。CUDA 冻结批次在设备上分块做全词表 FP64 统计，浮点归约可能有末位差异。子进程传输时重建成本事件索引，指标来源按当前模型匹配。不要在运行中覆盖源码或跨已提交轮次切换信号实现。两条 [refresh] GPU= 日志分别列出 PID 和 worker.log，进度为各分片独立计数。仅本地 CPU 子进程验证，实际显存及速度待服务器确认。

2026-12-20  NICE 验证失败时保留提供方异常和不可比原因，避免误报开发集报告缺失。CPU 构造缺失技能用例通过。服务器首轮失败原因待读取原始报告，未变更评分及恢复门禁。

2026-12-20 双4090按轮数目配额打包。旧 2048 × 1.9 监督 token 上限会截短整批，执行时改用配额与序列长度推导的宽窗口，在 NICE 前校验精确条数和主技能标签覆盖。首轮首尝试若存在已明确不可比的短批，可用 DUAL4090_RETRY_SHORT_OPERATION 指定原 operation_hash 配合原分片数 resume。校验刷新产物后复用，旧证据保留在原目录，重试写入 attempt-01-quota-retry。不可比报告不参与选优。CPU 验收，真实服务器恢复待测。

## 2026-12-20 双 4090 并行选项

仅用于 framework_lora_dual4090。旧单卡训练探针只证明单卡能跑，以下并行扩展需要现场验收。已有进程运行期间请保持源码不变。首次外层训练尚未创建训练请求时可启用，后续恢复沿用完全相同的开关和卡序。

```bash
export DUAL4090_REFRESH_GPUS=2
export DUAL4090_NICE_GPUS=2
export DUAL4090_TRAIN_GPUS=2
```

各项默认 1。并行阶段开始前释放本作业的角色服务，下一次角色调用再加载。角色和 Dev/benchmark 服务仍独立单卡。启动日志记录各阶段 GPU 数，startup-receipt.json 记录 UUID。两卡都须已获分配且可独占使用。

- NICE 使用内置 LoRA M=1 评分器。按任务缓存键分配唯一写入者，样本按 manifest 奇偶位置分片。两子进程完成后在计算卡按原序只读归并，缺失或损坏即失败。新梯度与命中次数取分片计数之和，阶段总耗时看管理器回执。worker.log 的 [NICE] shard=0/1 记录进度。
- 外层训练采用 torchrun 两个 DDP rank，共同可见两张授权卡，按 LOCAL_RANK 选择设备。冻结基座，每卡一份模型。micro1 × 2 × 16 = global32。按 manifest 顺序交错读取，取代旧训练器的按长度分组。按全局更新的实际监督 token 数归一化。奇数末尾补一个零损失同步位置，不计曝光。987 条单 epoch 应为 31 次更新，末次 27 条。检查 training-recipe.json、checkpoint 内 training-cost.json、两个 rank 的 RNG 文件以及恢复。训练身份包含新拓扑，单卡旧训练请求或断点禁止换拓扑继续。
- 本地仅验证 CPU Gloo 梯度与模拟 NICE 缓存分片。需实测双 4090 NCCL、BF16、峰值显存、服务切换及训练恢复。

2026-12-20 双卡 LoRA 已有任务可设置 DUAL4090_SERIAL_UUID 为原角色卡完整 UUID，使用 framework_lora_dual4090.sh resume。串行切换角色、评测、刷新、NICE 和单卡训练，脚本将三项 GPU 数设为 1。保留原计划，禁止此模式重建或运行双卡探针。仅通过 CPU 模拟设备检查，真实单卡峰值和恢复待验。

2026-12-20 单卡首轮已发布 NICE 恢复。保留 DUAL4090_RETRY_SHORT_OPERATION，设置 DUAL4090_RESUME_LEVAL_BATCH 为已发布的首轮 quota-retry 批次 ID 后执行 resume。保留原报告、工具消耗，验证原预算前缀和发布哈希，缺失时阻断。CPU 校验刷新缓存后从 Leval 重新读证据。leval-report.json 的 skill_feedback 按技能内非零最大值均值升序，以批次等权均值比较。每技能取最低四分之一向上取整，分数并列按 ID。完整追踪写 leval-skill-paths.json，记录节点参数、输出位置与 Lexec 决策，位置不代表指标排名。证据不全只报告已核实聚合结果，no_trace 不输出路径。CPU 结构、旧回执、模拟设备检查通过，真实服务器恢复待验证。


## 2026-12-20 框架短测与正式消融共用规则

已同步 Full 与 LoRA 的刷新、配额、技能覆盖检查和进度任务清理，隔离正式训练池与开发集。CPU 定向检查覆盖共享初始化、技能反馈、Leval 恢复、Lopt 协议、观测与大池预算。正式多卡 Full、真实评分和整轮消融尚未验收。


## 2026-12-20 框架决策与恢复复核

修正 Lopt 重试与内层编号混用、工具白名单、技能引用及 no_change 校验。补齐外层训练后 dev 和复盘恢复。Full 更新权重指纹，LoRA 更新 adapter 指纹，保留父链。CPU 合成检查覆盖三轮模型引用、开发集内容变更和恢复。真实服务器三轮尚未验收。


## 2026-12-20 分技能执行与程序溯源

补齐技能分支合法性、逐次算子输入分段、逐样本路径、低分组程序检索、重叠样本归属及固定组执行记录。合成双技能用例覆盖相同样本跨分支通过、合并去重、最终配额、低分归因及篡改拒绝。四变体 S0 集成受本机 smolagents 缺失阻断。


## 2026-12-20 相邻修订反馈

累计统计各路径有效数、均值及低分率。Lopt 变更需用 skill:* 引用覆盖受影响分支。CPU 案例覆盖并列阈值、份额转移、真实修订校验函数、跨轮拒绝、无溯源及篡改拒绝。未跑真实 GPU 或完整模型交互。

## 2026-12-21 角色交互与分技能策略

策略请求在本轮证据注册后生成。候选量按未曝光记录的技能并集检查，仍需执行后核验配额。Leval 保留关键成功观察的原始调用号，长路径可精简重复字段但保留每步结果。Lopt 区分尝试号和修订重试号。若同次调用的初稿只缺 change_summary 和 hypothesis，允许模型在原纠错预算中补交这两个字符串。保留初稿及补交记录，合并后重验完整答案。禁止代填、跨调用拼接和自动 no_change。旧单链程序无法据此转换为分技能实验。CPU 用例 runs/check_review_wire.py 覆盖九技能示例，真实模型仍待验证。

## 2026-12-21 Serial role preload
The single-GPU launcher defaults DUAL4090_PRELOAD_ROLE to 1. Site attachment starts the existing owned role service after startup validation. Role requests reuse this service. Existing serial stage entry stops it before compute work. Set DUAL4090_PRELOAD_ROLE=0 to disable. CPU checks passed for serial-only activation, disabled mode, and startup failure cleanup. Real GPU service and stage transitions remain server acceptance work. Residency does not reserve the device against other users.
## 2026-12-21 Prompt and evidence alignment review
Lopt must read operator parameter schemas before unfamiliar edits. metric_score_profile is explicitly a per-skill NICE summary and cannot establish NLL/entropy correlations. Leval uses available aggregates and reports missing optional fields without unnecessary tool reads. The coordinator owns final BudgetPack. CPU checks check_review_wire.py, check_review20.py and check_lopt_protocol.py passed. No real Qwen3-4B prompt reliability acceptance was performed.


## 2026-12-21 ??????????? CPU synthetic?

????? wiring ??????strategy-intent-v1?change-intent-v1?branch_summary?framework-skill-feedback-v1?framework-bidirectional-trace-v2?scope-bound finding ??? interactive call/final wire schema?test_profile ??????? strict??????????????

100 ???????????????????????/????? 60 ? TRAIN-source dev??? tiny Qwen3 ??? + LoRA + ?? V3 runtime/HTTP scripted strict server ?????????? attempt 1..5 ?? revision hash?next_program?scope/manifest/flow/finding/change_intent????? range/ranking/share?best attempt ? [2,1,1] ????????????????? best?v3 ??? runs\strict-chain-20261221-153441-51f4f43
un?276 ??? HTTP ?????? view ??? runs\strict-chain-20261221-155000-bacba93????????exit 0??v3_no_trace ??? runs\strict-chain-20261221-154030-5551fc3_no_trace
un?261 ?????????? runs\strict-chain-20261221-155357-77b5773_no_trace?exit 0???? audit ???? finding?????/??/??/revision comparison ??????????????????????????? refresh view ???????????? refresh ??????????runtime ?????

???? runs\check_strict_chain_negative.py 49 ??????? runs\strict-negative-52a15f2e???/??/??/???/??/??/Leval ??/?? best ?????????? HTTP ?????/????/??/???? runs\check_strict_wire.py?runs\strict-wire-bc3688db?? runs\check_strict_wire_extra.py?runs\strict-wire-extra-47cd71e1????v0/v1 ?????? runs\check_fixed_v0v1_strict.py?runsixed-paths-20261221-153243-3feb02????runs\check_review_paths.py?runs\check_dec20_skill_feedback.py?runs\check_agent_stages.py ???? runs/check_review_wire.py ???? strategy_intent ?? payload????????????? check_revision_feedback ????/? scope ?????????????

?????????????????3 ? 15 ???3 ???????????? 276 ???????????????/??/??????
- NICE ???/Leval/Lopt ??runs\strict-recovery-20261221-161036-0250c6\after_publish?results.json exit 0?publication/nice/scoring ?????round1 Leval=4?policy/initial=1??
- Leval ?/Lopt ??runs\strict-recovery-20261221-162716-c936d5\after_leval?results.json exit 0?round1 Leval 4?4 ????revision ??????
- attempt ????runs\strict-recovery-20261221-162716-d6309a\before_commit?results.json exit 0?pending ???round1 Leval=4?policy/initial=1?publication/nice/scoring ????
- attempt ????runs\strict-recovery-20261221-162716-4cbfbd\after_state?results.json exit 0???? attempt ???pending ???round1 Leval 4?4?publication/nice/scoring ????
- ?????/dev ??runs\strict-recovery-20261221-161036-2dd71c\before_dev?results.json exit 0?training-resume/training-cost ???nice/scoring ?????dev ???????????
?????????????????? JSON ????pending committed ??????TinyLoraSite ?? adapter_hash ???Server ???????? refresh view/?????????? Server ?? SELF_CURATE_FAULT_AFTER_LEVAL ?????????????before_commit/after_state ?? results.json ? scenario ??????????????? nice-operation.json??????????????????????????????????????????? results ???????????? Qwen3-4B?GPU?NICE ?????vLLM ??? benchmark ???

## 2026-12-21 有界分步角色交互
新增 agents/guided_steps.py，以 SELF_CURATE_GUIDED_STEPS=1 显式启用，协议绑定 guided-read-decide-v1。Smol 每步收敛工具权限、原生参数和上下文；证据验真后推进，决策仍走原校验器。只读步骤原子持久化并在恢复时重新核验证据。设计及限制见 docs/GUIDED_ROLE_STEPS_ZH.md。真实服务 named tool_choice、目标 tokenizer、正式 rollout/checker 与模型能力仍待服务器验收。
## 2026-12-21 分步交互 CPU 验收
100 条训练池的 LoRA、Full、no_trace 三轮编排通过，各 15 attempts / 12 revisions，完成态恢复无角色模型调用。补充不同 NLL/entropy 分支、多标签重叠和开发任务来源绑定，最终用例 32 条多标签训练数据、38 个独立开发样本，核验 105 个算子节点。21 类反例、坏 JSON/错工具/漏字段的真实 HTTP 链纠正、只读步骤新 Python 进程恢复均通过。产物 runs/guided-acceptance-70057f03。旧 check_revision_feedback.py 的末尾用例缺当前 finding scope 而失败，已用本轮实际持久化的 12 份修订复验并拒绝 12 份错误 feedback。描述性 above/below 标签采用 1e-12 绝对舍入容差，原始评分及 best 选择未改，另对 15 份真实发布报告复验。所有证据为 synthetic CPU；目标模型、tokenizer、vLLM、正式评分资产与 grader 未验。

## 2026-12-21 Guided READ/DECIDE completion, source binding and recheck

- Added `runs/check_guided_steps_protocol.py` (16 real local HTTP/Smol/tool/validator cases): bad JSON, wrong tool/request, early final, missing final field, tool failure block, multiple tool_calls interception, bounded pagination merge, pre-HTTP context overflow with estimate receipt, extra operator read limits, Leval missing-evidence READ, save/audit rollback, mutated saved evidence, identity/protocol/policy rejection and out-of-process restore. Final pass root `runs/guided-protocol-6edbe32f`; log `runs/guided_protocol_final.log` exit 0. Earlier failed attempts kept in `runs/guided_protocol_acceptance*.log` (fixed duplicate audit keyword, test expectation, request ordering).
- Added three-skill final fixture/support `runs/guided_steps_final_support.py` and `runs/check_guided_steps_final.py`: 100 synthetic training rows + 60 isolated dev rows (20/skill), overlap, missing-metric, long-length and exact-duplicate exclusions, real range/ranking/share revisions and donor citations, non-last best, v3 and v3_no_trace, actual HTTP fault correction, NICE `task_sources` binding, flow v2/findings/best/training/after_training and no-trace projection scan. Existing completed run `runs/guided-steps-final-20261221-192915-ea3d0b` (v3 + v3_no_trace) was revalidated in a fresh root `runs/guided-steps-final-20261221-200959-9b5a6b` (`runs/guided_final_recheck.log` exit 0); v3 pass later failed only on an overly strict all-rounds-non-last assertion in `runs/guided_final_acceptance8.log`; intermediate failed local runs `guided_final_acceptance*.log` preserve fixture/prototype fixes (position-zero missing metric, wrong server handler, missing env flag, attempt3 node targeting, flaky overlap assertion/infeasible small-quota share case on a later rerun). `runs/guided_final_acceptance9.log` records the small-quota `PACKING_CONSTRAINTS` infeasibility from seeded-priority/ranked branch overlap; final scripted share revision and fixture keep deterministic coverage in the validated run, and shortage rejection is covered in protocol checks.
- Added `runs/check_nice_source_binding.py` (6 cases) to verify formal producer rejects missing source_data_id / duplicate source per skill, formal evaluator binds row ID, and real report consumer rejects missing/tampered `task_sources`; pass root `runs/nice-source-binding-c3c4c185`.
- Re-ran minimal baselines after changes: `runs/guided_negative_final.log` exit 0 (21 negative cases root `runs/guided-negative-2f3ef3aa`), `runs/prompt_tool_rehearsal_final.log` exit 0 (17 cases root `runs/prompt-tool-rehearsal-14dc5857`), `runs/guided_persisted_revisions_final.log` exit 0 (12 persisted revisions/12 wrong-feedback rejections). Existing strict-chain evidence and old roots untouched; old unified SkillSelect short test remains incompatible and not migrated.
- Delivery root `runs/guided-steps-delivery-20261221-a06579b0` (fill actual name) carries delivery.json, issue-closure table, wire examples and server minimum file list. All results are synthetic local CPU; real Qwen3-4B, target tokenizer, GPU/containers, vLLM named tool_choice, scoring assets and official grader remain unverified.

## 2026-12-21 Guided followup acceptance and read-only recheck

- Updated guided representation to `guided-step-v3`: pending-plan reconstruction with receipts, step identity binding tool/full request/current scope, fresh-process dynamic continuation, verified observation reuse via registered refs/scopes/sample IDs/exact query binding, `same_result_as_call` provenance, strict producer-schema validators (finite/count/rate/NICE cosine range/structured metric cells/complete operator catalog definitions and constraints), coordinator-owned `allowed_actions` and `remaining_operator_lookups` across prompt/wire/schema/scheduler, and pre-HTTP structured `INVALID_EVIDENCE` missing/invalid requirements. No selection, quota, training, NICE, best or no_trace permission rule changed.
- Extended `runs/check_guided_steps_protocol.py` with 7 followup cases (23 total): dynamic `representative_samples -> sample_path` plan and empty-path block, fixed two-read plans and dynamic fresh-process restore, stale/wrong-ref/empty-scope/same_result/query-substitution reuse negatives, 50+ validator negatives plus real EvidenceToolbox producer positives and legal no-parameter operator, HTTP READ/DECIDE-supplement/budget-exhausted wire states, missing-vs-embedded structured pre-call refusals, targeted commit-window fault injection with real RoleRuntime usage/recovery/tamper checks, and a real LevalSession + LiveToolbox + EvidenceToolbox + GuidedSteps + LoptEvidenceRunner integration (trace dynamic READ -> sample_path -> validated report -> changed revision consumer; separate no_trace blocked/aggregate path). Final pass root `runs/guided-protocol-331241ea`, log `runs/guided_followup_protocol_final.log` exit 0.
- Added `runs/check_guided_followup_recheck.py` read-only recheck of prior `runs/guided-steps-final-20261221-192915-ea3d0b` v3/v3_no_trace products. Pass root `runs/guided-followup-recheck-20261221-214342-0a9f8f` (`runs/guided_followup_recheck.log` exit 0): 15 reports/flows per mode, 12 revisions/mode, best attempts/orders `[1,1,2]`/`[2,2,5]`, 3 cache identities, cost rows, 344/329 old v2 wires and 3-round state; full file-tree hashes unchanged before/after, old v2 checkpoints rejected and not migrated. All evidence remains synthetic local CPU; real Qwen3-4B, target tokenizer, GPU/containers, vLLM named tool_choice, formal scoring assets and grader remain server-unverified.

## 2026-12-21 Guided role real-server acceptance entry and model-profile contract

- Added `src/self_curate/experiments/ordinary/model_profiles.py`, `configs/ordinary/model_profiles.json`, `configs/ordinary/guided_acceptance.json`, `guided_acceptance_proxy.py`, `guided_acceptance_evidence.py`, `guided_role_acceptance.py` and `scripts/ordinary/guided_role_acceptance.py`: explicit Qwen3-4B/Llama-3.1-8B-Instruct/Mistral-7B-Instruct-v0.3 parser/template/non-thinking/final vLLM launch validation; corrected active Qwen `qwen3_xml` leftovers to `hermes` (historical run evidence untouched); explicit-profile/family required for real `SmolSharedRoleClient`; removed generic parser/family fallbacks from backend/evaluation/site/v3 paths. No real model, GPU, vLLM or HTTP server was started locally.
- Acceptance entry starts its own single-GPU vLLM on the user-supplied GPU UUID (only that UUID queried; own process group terminated; transparent recording proxy), reuses existing server model/tokenizer/frozen evidence and existing guided runtime/tools/validators, and runs six bounded real-model minimal cases with raw request/response/tool/token/timing evidence and service-protocol vs output-format vs policy-content failure classification; old server runs and legacy guided-step-v2 checkpoints are inspected/rejected read-only; output is fresh/independent. Separate post-acceptance short-test resume plan is documented in `docs/POST_ACCEPTANCE_SHORT_TEST_RESUME_ZH.md` and not auto-started.
- Targeted local CPU check `runs/check_guided_role_acceptance.py` passed 13 synthetic/fake-tokenizer checks (config/profile/launch/env negatives, config consistency, old-run read-only + v2 reject + output isolation, frozen synthetic evidence load/identity, GuidedSteps operator supplement view, no_trace blocking, failure classification); final pass root `runs/guided-role-acceptance-check-20261221-231550-ffc415/results.json`, log `runs/guided_role_acceptance_check_final.log`, delivery root `runs/guided-acceptance-delivery-20261221-231330-e4cfe1/`. This is not real-server acceptance; real Qwen3-4B/Llama/Mistral weights/tokenizers, exact token counts, vLLM named tool_choice/parallel_tool_calls=false, GPU/NVML, evidence layout/model hash matching, real model decisions, official graders and scoring assets remain server-unverified.

## 2026-12-22 Guided exhaustive contract audit and P0 A–F fixes

- Reproduced all six handoff P0 issues before changes in `runs/guided-exhaustive-contract-20261221-235123-e2fbea/pre-fix-repro-results.json`: real `ChatTemplateTokenizer`/`TokenAccount` TypeError/ContextBudgetExceeded; impossible schema omission correction instruction; marker-only fake tokenizer acceptance; missing per-dispatch budget (two HTTP with bound=1); proxy env-proxy leak + duplicate seq under concurrency + hardcoded 600s timeout; `finish_reason=length/content_filter`/bool-as-int usage/multiple choices accepted.
- Fixed and verified 24 local checks in `runs/guided-exhaustive-contract-20261221-235123-e2fbea/run_checks.py` (results.json, run_checks.log): A native/renderer separation + full-template tool counting non-exact receipts; B natural correction/not_exercised/exit-code distinction and schema-valid business-invalid negatives; C behavioral template probes across three profiles; D `agents/dispatch_budget.py` atomic per-dispatch gate, 0/1/N/N-1/concurrent/deadline/unknown usage/refusal before HTTP/SDK retry disable/recovery zero chat; E loopback-direct proxy, deadline, atomic seq, write failure preserving response, in-flight stop unknown cost, identity probe direct; F layered response classification matrix and truncation/content_filter rejection in real case finalization; plus profile/config/launch/site_builder/backend/evaluation/formal/framework negatives and three-model request/proxy/context/parse paths.
- Retained `runs/check_guided_steps_protocol.py` re-run after changes passed 23/23 (`runs/guided-protocol-9d54c411/results.json`); read-only prior synthetic run v3/v3_no_trace checks (15 reports, best attempts/orders, 344/329 wires) pass and legacy guided-step-v2 checkpoint rejected; full 12-stage current guided wires captured in `wire-examples.json`; 16 modified/new source files compile.
- Boundaries: Qwen-family local tokenizer asset used; Llama/Mistral local tokenizers are synthetic HF template fixtures (no user real assets available); real model weights, tokenizer template provenance/equivalence, GPU/NVML, vLLM named tool_choice/parallel_tool_calls=false, official grader and scoring assets remain server-only. Default acceptance config stays Qwen3-4B-first; Llama/Mistral need profile-matched serving config copies (mismatch rejected at config load).

## 2026-12-22 Audit3 response validation, dispatch window, recovery gate and after_training measured fixes

- Reproduced pre-fix counterexamples in `runs/audit3-fix-20261222-131642-f44202/prefix-reproduction.json`: all 36 profile x scenario x READ/DECIDE anomaly cases (length/content_filter/multi/usage/conflicting double choice) committed COMMITTED guided state and were reused; after_training measured wrong/missing/extra/unauthorized top-field variants all committed; log window at reserve t0/deadline1/send t2 still made HTTP1 completed; log exception leaked in_flight; old recovery gate blocked exhausted-request zero-dispatch recovery as timeout (`prefix-recovery-gate.json`).
- Implemented shared `agents/response_validation.py` used by production `SmolSharedRoleClient.send_once` and acceptance `RecordingProxy`; raw SDK response validated before tool/commit with layered classification and provider validation receipt bound to accepted response (`response_sha256` matches proxy raw response). Invalid usage stays unknown; anomalies make 1 HTTP, 0 real role tool calls, no COMMITTED state, retain rejection audit and proxy classification equality; valid control commits and fresh-process recovery makes 0 HTTP. GuidedSteps rejects legacy/missing-receipt checkpoints read-only; all 15 old audit3 states rejected with 0 HTTP/0 tool/unchanged bytes; old audit root tree unchanged.
- Fixed `after_training.measured` authority binding: exact four fields from `work.deterministic_comparison`, reject wrong/missing/extra/unauthorized in direct stage/guided/production `_after_training_review`; bounded repair wrong then valid uses HTTP2, commits only second valid response with matching receipt; saved report keeps code comparison as `content.measured` and model answer as `raw_review`; legacy saved report returned read-only.
- Fixed dispatch logging/deadline window in `dispatch_budget.py`/`smol_client.py` (actual-send deadline check, cancelled_not_sent release, optional ApiBudget append-only cancellation, single timeout/unknown settlement) and recovery gate (`zero_dispatch_recovery_gate` wall-time only; exhausted budget runtime recovery 0 new HTTP). Local post-fix check script `post_fix_checks.py` passed 36 matrix + 36 fresh-process jobs + P1/measured/review/old-record suites (`post-fix-results.json`, `post_fix_checks.log`); final delivery details in same root. All synthetic local CPU; real Qwen/Llama/Mistral weights/tokenizers/templates, vLLM named tool_choice, GPU/NVML and official grader remain server-only.
- Regression boundary: historical `runs/check_guided_steps_protocol.py` stops at scenario 1 under the new shared pre-execution validation because its scripted wrong forced-tool response is rejected as `ProviderResponseRejected(service_protocol_failure)` before GuidedSteps correction (old script not modified; `retained_protocol_check.log`). This supersedes the old wrong-tool/early-final scripted correction expectation; the new 36-case matrix, 36 fresh-process jobs, measured/dispatch/recovery/old-record suites and 9-file compile check pass.

## 2026-12-22 Audit3 independent recovery binding and bounded schema correction

- Fixed committed-state recovery binding: `GuidedSteps._restore` now checks state identity/decision/receipt against independent persistent `events.jsonl` dispatch/response/provider_response_validated/guided_decision_complete records before READ replay, retaining legacy/missing-receipt rejection. Tests in `runs/audit3-independent-fix-20261222-141115-e79bf5/check_recovery_binding.py` (results `recovery-binding-results.json`) pass 3 provided independent profiles + 16 fresh cases: modified rehashed states reject with 0 HTTP/0 tool; un-rehashed corruption is a distinct hash error; original provided states recover 0 HTTP; single-field receipt replacement, missing receipt/events/event kinds, cross-task legal receipt swap, two-response repair mismatch, self-consistent decision replacement reject; no-proxy/no-dispatch-budget entry (dispatch_id null) and legal new-process recovery pass with 0 new HTTP. `prefix-recovery-binding.json` records the pre-fix shape-only acceptance gap. Trust boundary excludes simultaneous rewrite of state and all event logs.
- Added bounded schema correction in `response_validation.py`/`smol_client.py`: structured schema error details; only unique allowed/forced tool with outer-valid protocol and missing-required/type-mismatch gets one targeted correction in the existing stage budget via outer Smol loop with field path/expected/actual/allowed actions; schema unchanged, no wrong tool execution/READ rerun/nested retry; rejection audit and cost retained and commit binds only new valid response. Strict fatal rejections remain for wrong forced tool/early final/multiple tool calls/truncation/content_filter. `check_small_model_correction.py` (`small-model-correction-results.json`) passes 15 strict rejection cases across 3 profiles, 12 schema corrections across 3 profiles (missing/type DECIDE and READ; 2-3 HTTP, tool count 0/1), 5 boundaries (completed READ preserved, continuous errors bounded to 2 HTTP/no commit, insufficient budget, no_trace correction), 3 acceptance-proxy initial/final-state tests, and three-profile wire schema check (`answer` object, READ `request` string).
- Restored full original 23-case protocol coverage in new copy `check_guided_steps_protocol_new.py` (scenario 1 split: bad JSON only in copy; wrong forced tool/early final now independent strict rejection cases): `runs/guided-protocol-9557a2a7/results.json` PASS 23/23 including original scenarios 2,2b,3,4 skipped by tail5; helper final_call fixed to object answer. Compile log 4/4 changed files. All synthetic local CPU; real model capability/tokenizer templates/GPU/vLLM/grader remain server-only.

## 2026-12-22 full-chain local CPU audit/fix root `runs/rfc-a8ec9a/`

- Executed `runs/review-full-chain-1222/order.py` (confirmed `outer_train` overwrote trainer `training_order`), then fixed both `v3_production.outer_train` methods, `v3_experiment.py` `consumed` fallback and saved-state/stage validation, `BackendTrainer`, `LocalTinyBackend`, `MockBackend`, `ServerBackend`/`training/ordinary.py` per-epoch/rank consumption logging, and `exp002_formal` committed-stage consumption/cost checks. Added `training_consumption.py` (`training-consumption-v1`) accepting legal shuffle/rank partition/inert padding and rejecting empty/missing/duplicate/foreign/same-set-different-order/batch/order/access/cost/model mismatch before model registration/acceptance/publication; added evaluated-pending-commit reconciliation and `program_hash`/cost/model chain validation.
- Tightened guided acceptance event verification to the ordered same-request chain and added persistent same-step correction checkpoint (`guided-state/<role>/<state>.correction.json`); new-process recovery tests confirm first-error interruption allows only one correction, exhausted recovery dispatches zero, clean terminal failure clears state for later explicit attempts, and tampered correction state refuses reset. Copied review.py still passes all three profiles (bad1/bad2 2 HTTP, good 1 HTTP, reversed order/missing rejected, identity extra not evidence).
- Fixed generated-bundle config profile validation (`config.model` runtime key + `config.model_metadata`) in `model_profiles.py`/`site_builder.py`; built 100-candidate/3-skill/60-dev fixture with quota `[3,3,4]`, shared M0/S0/P0 package and representative production four-ablation 3-round runs; added decision/data/operator matrix, three-profile wire and stage replay, NICE boundary, launch/authority/baseline reuse, fault injection and low-score evidence chain scripts. All synthetic local CPU; real model/tokenizer/GPU/vLLM/official grader remain explicit server-side boundaries.
- Additional independent fixes during final full-chain verification: strict `analysis/sample_flow.verify_flow` linkage/tamper validation (input order, parent outputs, record references, params hash, complete metric cells, exclusions, final packing order; MixAllocate overlap row schema); deterministic selection of the latest completed refresh output per round during V3 saved-evidence reconstruction while still validating all refresh checksums; `exp002_formal._execute_ablation_job` reloads `v3-state.json` after runtime completion; synthetic site trainer honors frozen training epochs/LR/world_size config and emits independent epoch/rank consumption evidence. Two further resume-only bugs found by fault injection were fixed: `_sync_current` restores the accepted model development report on `evaluated_pending_commit` commit, and restored persisted mixed snapshots bypass refresh/rescoring while reconstructing exact saved refresh records and signal specs. Final source version rerun completed: `runs/rfc-a8ec9a/fe/results.json` PASS, `fc` four-variant 3-round production run PASS, completed resume + `audit_fullchain_artifacts.py` 12/12, independent regression suite 11/11, fault matrix `ft/results.json` 12/12 (new-process interruption vs continuous semantic/order/model/cost/checkpoint/request-count comparison), plus final delivery report assembled in `runs/rfc-a8ec9a/REPORT_ZH.md`/`results.json`. All synthetic CPU; no research algorithm/scoring/quota/budget/prompt change.

## 2026-12-22 knowledge_forms_v1 本地 CPU 交付

- 实现并接入 `knowledge_forms_v1` 运行时资源、动态知识卡/表单、严格编译器、只读技能分布摘要、多子步身份/事件/纠错/恢复、三模型与 LoRA/formal/acceptance 显式配置及共享构造器；旧协议/旧配置保持可复现。
- 本地 CPU 证据根 `runs/tg1222/`：核心协议/负例（`core-results.json`）、三 profile×三领域 wire/卡片/上下文矩阵（`wire-matrix-results.json`）、九技能完整 actual HTTP 初始程序与预算前拒绝（`nine-skill-results.json`）、缺参考组 actual wire（`missing-ref-results.json`）、模型选择差分/原生-表单等价（`differential-results.json`）、生产可见快照分布摘要与生产注册（`prod-summary-results.json`）、代表 profile 100 训练+60 dev 四变体三轮生产编排（`fc/results.json` 与 `fullchain-audit-results.json`）、V3/no_trace 权限对比（`no-trace-results.json`）、故障注入与恢复（`fault-results.json` 与 `fault-prod-results.json`）、EXP002 formal 合成执行（`fe-results.json`）、低分技能证据链（`low-score-evidence-chain.json`）以及交付报告/上传清单/命令/脱敏 wire/原始-编译示例。全部为本地合成/脚本化证据；真实模型能力、真实 tokenizer 模板等价性、vLLM/GPU/FSDP2/LoRA、官方 grader 与正式评分资产仍为服务器边界。

## 2026-12-23 最终整链修复与独立本地验收（runs/tgfinal）

- 新根 `runs/tgfinal/` 完成独立复现与修复：`repro_before` 保留 A1（仅 M0 资产拒 M1/M2）、B4（branch_equal=true）、B5（旧全并列/空建议）等反例；旧 `runs/tg1222` 与 `runs/codex-tg-review-1222` 只读未改。
- 新检查结果（全部 synthetic/local CPU，独立字段见 `runs/tgfinal/results.json`）：summaries: {"scoring-assets-results.json": {"passed": true, "passed_cases": 19, "cases": 19}, "packaging-results.json": {"passed": true, "passed_cases": 13, "cases": 13}, "info-flow-results.json": {"passed": true, "passed_cases": 14, "cases": 14}, "nine-skill-results.json": {"passed": true, "passed_cases": 6, "cases": 6}, "revision-pressure-results.json": {"passed": true, "passed_cases": 8, "cases": 8}, "nice-controlled-results.json": {"passed": true, "passed_cases": 7, "cases": 7}, "entrypoints-results.json": {"passed": true, "passed_cases": 5, "cases": 5}, "leval-examples-results.json": {"passed": true, "passed_cases": 2, "cases": 2}, "fault-results.json": {"passed": true, "passed_cases": 15, "cases": 15}, "full-contract-results.json": {"passed": true, "passed_cases": 8, "cases": 8}, "three-round-results.json": {"passed": true, "passed_cases": 7, "cases": 7}, "recovery-results.json": {"passed": true, "passed_cases": 19, "cases": 19}}
- 代表模型 `qwen3_4b` 四变体三轮 `fc/results.json` PASS：v3/v3_no_trace 各 15 attempts/12 revisions、focus all→subset→swapped subset、每轮分数非退化且含局部并列、Leval 非空建议/假设、低分样本 `low-score-evidence-chain.json` 完整（train-004 score -0.29098 → Lopt sample_method revision → 下一/最终 trained manifest）；v0/v1 固定策略 3 attempts。全变体 Full 站点 M=4 当前模型评分校准（weights_unchanged=true, optimizer_step_called=false）与角色响应日志一致。
- 故障恢复 `recovery-results.json` 通过 M1 后 snapshot=2、NICE_AFTER_PUBLISH=2:1、AFTER_LEVAL=2:1、BEFORE_COMMIT=2、BEFORE_DEV=3、完成态恢复：最终语义/checkpoint/cost/scoring 等于基线，已发布 NICE/Leval 证据不变，无重复 train/nice/dev 存储事件，完成态 0 HTTP/0 写入；首个恢复运行发现并修复了跨轮混合快照恢复未同步 refresh adapter 记录的缺陷（失败归档 `failures/recovery_stale_refresh_before_fix`），随后发现并修复新进程内层恢复重复 dev 评估的缺陷（`_saved_inner_dev_report` 复用已校验 ability_dev，失败归档 `failures/recovery_duplicate_inner_dev_before_fix`）；`fault-results.json` 15/15 覆盖 guided 子步/共享/父提交窗口。
- 打包 `packaging-results.json` 13/13：离线 wheel `self_curate-0.17.0-py3-none-any.whl` 包含 `teacher_prompts.en.json` 且与源码字节一致，干净 Python 3.12 venv 项目外/子进程导入一致；修复了检查脚本中 probe 参数测试的 SyntaxError 误判并改为真实解析到缺 b.json。旧回归 core 66/66、wire matrix 50/50、formal 9/9、production summary 10/10 复跑通过。
- 交付：`runs/tgfinal/REPORT_ZH.md`、`results.json`、可执行 `check_*.py` 与 `build_delivery.py`、机器结果、`failures/` + `failure-archive.json`、`key-wires-before-after.json`/`KEY_WIRES_BEFORE_AFTER.md`、`upload-manifest.json`、`source-locations.json`。本地不宣称服务器就绪；真实模型/tokenizer/vLLM/GPU/FSDP2/真实站点与评分资产仍需服务器验收。

## 2026-12-23 tgfinal2 P0 cross-round scoring calibration closure (local CPU)

- Added explicit executable opt-in configs `configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_lab24_scoring_calibration.json` and `..._lora_dual4090_scoring_calibration.json` (protocol `frozen_weight_adam_moment_calibration_v1`, version `framework-scoring-adam-calibration-v1`, records/seed/epochs and exact cost policy). Default knowledge-forms configs remain disabled; external verified import remains supported. `framework_prepare` freezes config/pool/lengths/benchmark-exclusions/tokenizer/template/plan/quota/cost into a binding embedded in bundle and validated by site_builder/preflight; launchers keep `LAB24_CONFIG`/`DUAL4090_CONFIG` env overrides and bootstrap `--config`.
- Unattended preflight validates supply mode/runner before round 1 without requiring future model hashes; manual mode emits exact expected-ref, adapter, breakpoint, import and resume commands (import command executed and verified locally). Runtime records `supply-precheck.json`.
- Lab24 serial and dual4090 coordinators now run accepted-model calibration only through managed stage children reusing `framework_scoring_adam.worker_main`; parent calibration is forbidden. Child env uses a credential-free allowlist with exactly one authorized GPU UUID (dual parent stays CUDA-hidden; Full keeps separate site contract). PID/device/env whitelist/cleanup/returned asset/cost and single-cost journal are verified; no silent CPU fallback.
- Calibration journal/cost/attempt bind model/adapter/plan/config/result/worker; `incurred_unknown` is never zero; fresh-process recovery covers result->cost->entry->pointer windows with exactly one attributable recorded cost, repairs missing second pointer, and rejects partial/wrong-model/wrong-plan tamper. All fault/negative evidence preserved under `runs/tgfinal2/`.
- Verification (local CPU/fake hardware/tiny model only; no Git/download/GPU/containers/real training): P0 26/26; all 12 tgfinal groups rerun fresh in `runs/tgfinal2/` (19/13/14/6/8/7/5/2/15/8/7/19); representative four-variant 3-round fc rerun and independently audited; nine-skill 180-dev/987-pool (frozen 10% quota [32,32,34]) three-round chain plus literal 987-quota/180-candidate form, low-score traceback, missing-skill incomparable coverage, extra operator READ + correction, non-last best; three-model request budgets computed with real local Qwen-family tokenizer asset vs synthetic Llama/Mistral HF fixtures (server template equivalence/provenance false); old runs read-only. Real server/model/GPU acceptance remains unexecuted.
- Fixed production guided inner-revision `operator_catalog` supplemental READ scope mismatch by passing the server output-path `scope_run` into `LoptEvidenceRunner` from `ServerV3BundleRuntime`; standalone default remains the flow `run_id`. Verified only by the fresh local CPU nine-skill chain after this change; real server remains unexecuted.


## 2026-12-24 Prompt/evidence review fixes local acceptance (`runs/prompt-review-1224-final/`)

- Implemented prompt resource/template rendering and identity binding (`guided-prompt-contract-v2`, new resource hashes; old checkpoint explicit refusal), alias-driven Leval/branch/revision/allocation cards/examples/schemas/compile/correction, no placeholder or hash copy, single outer action rule with synced lookup/final_answer tool contracts, dynamic examples/examples-validated-before-dispatch, revision donor/recipient and historical-best comparison, Leval per-skill cards + representative-sample/path validation + no_trace physical removal, Lexec projection metadata + overlap note, freshness classification, exact bounded correction text and tool-contract hashes.
- Local CPU checks (all passed): old 147 request mapping from saved program artifacts via current runtime (76 real/reconstructed, 71 explicit simulated supplements for old lexec projection metadata/correction metadata; 0 old P0 wire flags; 3 model-profile normalization checks all ok; stage budgets/margins recorded), evidence differential checks (score/path/donor/refresh/best/previous swap + negative old refs/placeholders/contradictions), offline reuse of 10 saved reports/30 skill rows/386 findings/88 routes/ledger and tiny multi-branch overlap/dedup/global exclusion/tie/path/no_trace/recovery fixtures, and one scripted loopback-HTTP 3-round small-pool run (R1 all skills, R2 subset & non-last best with revision, R3 switched model/refused old checkpoint, stop without extra revision; NLL/Entropy membership/order effect reaches training-order consumption; no_trace comparison and no legacy v0/v1 payload markers).
- Boundaries: synthetic/local only; no real model/GPU/API/full-pool rerun/NICE recomputation/training/download/Git. Old scale9 root remains read-only; existing configs retain old resource_sha256 and must bind the new resource hash in new server bundles before preflight. Server incremental/full file hashes and preflight commands are in the delivery report; real tokenizer vLLM/GPU/FSDP2/LoRA/official-grader validation remains open.


### 2026-12-24 Guided acceptance

GPU0 acceptance 1Yuw6kGm failed before completion. Local fix checked with scripted 24-row HTTP loopback at 32768/2048, 10 provider cases, same/cross-run reference checks and oversized-message rejection. Real server rerun pending.


### 2026-12-24 Guided tool arguments

GPU0 follow-up local CPU only. Imported LEVAL_STAGES, tested four synthetic form commits, eight invalid argument cases and a scripted double-encoded HTTP loopback. Server rerun pending.


### 2026-12-24 GPU0 guided acceptance

Read current_step and legacy guided_step consistently. Show the final_answer wrapper. Leval acceptance uses coordinator READs and final-only decisions. Only the GPU0 smoke explicitly enables GUIDED_ACCEPT_LEGACY_INITIAL_DESIGN=1 for incompatible legacy branch layouts. This requires a validated live policy and tests initial design, leaving inner revision unverified. Frozen NICE remains read-only. Local scripted CPU loopback passed. Server rerun pending.


GPU0 3s2bShHy follow-up (2026-12-24). Mandatory form READ pins the coordinator request string. A wrapped single forced READ missing request can use the existing correction budget. Compact intermediate Leval acceptance reports omit skill, cap observations and defer recommendations. Final evidence and truncation checks remain mandatory. Form tool identity changed, use a fresh smoke directory. CPU fixtures only.

GPU0 8T8nsvd7 follow-up. Guided forms mandatory READ uses coordinator-bound-empty-v1. Only a validated single named empty call is adapted on a private SDK copy to the bound request. Supplement and decision arguments remain explicit. Keep raw receipts, normalize verified wrapped arguments for diagnostics and count continuation pages separately. Use fresh form state.


### 2026-12-24 Guided strategy evidence

Round policy, initial design and revision hide compiler examples on the wire. The new strategy projection requires fresh guided state. Policy and initial branches cite supporting aliases when available. Explicit highest/lowest pass-rate phrases are checked against eligible counts. Initial branch score choices require positive valid counts in the selected skill, metric and scope. Partial coverage requires explicit exclusion. No score data is fabricated. Local CPU scripted checks under runs/strategy-audit24 used synthetic distributions and the previous eight choices. GPU0 acceptance still lacks a real score snapshot.

GPU0 74A4jK8O follow-up. Catalog attempts now include rejected queries and block further dispatch when exhausted. Allocation keeps exact shares and exposes the numeric deficit in correction expected fields. Local CPU targeted negative checks passed. The original server catalog rejection needs its persisted tool error before another GPU run.

2026-12-24 allocation-only tool permissions. GPU0 events show all nine branch decisions committed before allocation repeatedly queried operator_catalog. Allocation now exposes final_answer only and execute independently rejects catalog access. Local nine-skill check preserved nine accepted branches across sum=0.9 rejection and sum=1 correction. Tool contract identity versioned; fresh smoke required. Server result pending.


### 2026-12-24 relative-integer-weights-v1

New guided initial allocation wire requires token_weights rows with skill and integer weight in [1,1000]. Explicit conversion share=weight/sum(weights), followed by original share bounds and packing checks. No clipping or equalization. Raw weights persist as raw_answer; normalized shares and compiled program persist separately. Legacy token_shares remain strict on direct compiler paths. Identity changed; use fresh smoke state. Local nine-skill commit and three-round scripted HTTP passed under runs/weights24. Real-model validation pending.

GPU0 new framework preparation. prepare_gpu0_framework.sh creates an independent smoke root, bindings and config with current prompt hash. Bootstrap state and asset seal follow smoke_root, preserving default paths. Explicit serial UUID must match both roles. Preparation executes bindings/bundle/plan and read-only check, with no GPU probes or training. Local path/UUID checks passed; real server preparation pending.

GPU0 prepare launcher fix. Removed literal plus tokens accidentally inserted in shell command continuations. Both bootstrap invocations are single lines. Tokenized argument and embedded Python checks passed; actual server preparation pending.

GPU0 exLbqWRK generation fix. Shared device-pair validation now accepts same UUID only with matching explicit DUAL4090_SERIAL_UUID; mismatches and implicit same-card pairs reject. Local targeted checks passed. Existing isolated preparation may resume. Server preflight gates stay active.

Serial probes: same-card own role/compute mappings allowed; foreign checks retained. Single GPU handoff verifies role-release-compute-release-role with a distinct serial schema consumed by bootstrap. Local synthetic helper checks passed; real server service switching pending. run_gpu0_framework resumes probes before check and run.

GPU0 startup environment isolation: dedicated launcher removes inherited Leval-only recovery, short-operation replay, fault injection and old bundle/state/probe overrides. It selects resume only when the new run has its own v3-state.json; append run logs. Static launcher ordering and state selection checked. No server process was touched locally.

Pagination accounting correction. ProblemTracker counts validated cursor continuations under the initial logical query. Continuation requires identical role/stage/tool/base query and a successful predecessor's exact next_cursor. Cached successful pages replay before logical budget charging. Existing pagination row/hash/reference and page-count checks remain. CPU 2 prerequisite plus 8-page and altered-query/recovery checks passed. Server root cause confirmation pending updated error.

Policy reason repair: show deterministic pass-rate extremes and exact counts in correction, preserve unsupported-rank rejection. Policy checkpoint key now versions observed-counts-v2 to retain the old exhausted record while starting a new reason-protocol attempt. Dev/refresh/cache identities unchanged. CPU true/false ranking and prompt rendering checks passed.


### 2026-12-24 ???????????

?????? round_policy.selection ???? skills????????????????????????????????????????? round_policy.intent????????? skill?intent?refs?reason?????????????????????????????????????????????????????????????????????? intents ?????

?? round_policy ???????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

?????? selection-then-single-intents-v1?????????????????????????????????????? dev?????????????????????????????????? 13 ?????????? 24 ??????

????? runs/policy-split24???????????????????????????????? HTTP ??????34 ???/??????????????????????????????????????????????????? HTTP?????? synthetic????????????

Guided policy/initial-program wall-time budgeting. Multi-form role calls previously shared a fixed 180s wall deadline. Allocate 60s per required serial decision/read plus existing optional catalog slots, bounded by 900s (or the explicitly larger original budget). Nine-skill policy gets 780s and initial program 780s. This does not add retries or alter model request/context/token caps. Non-guided and single revision behavior unchanged. Local arithmetic, bound and source-compile checks passed; server timing pending. Persisted accepted substeps remain resumable.

Optional catalog failures reject the result without blocking mandatory evidence or valid form submission. Failed attempts consume lookup budget; wire removes lookup when exhausted. Complete canonical definitions remain on the card. Mandatory failures remain blocking. Original tool error details retained. CPU injected stage-budget rejection and final-only continuation passed; exact server error awaits updated diagnostics.

Catalog wire contract now uses native operator_names array, matching lookup instructions. After shared response validation and raw receipt publication, SDK copy wraps only the checked catalog request for existing deterministic tool execution. Initial/revision state key versions the wire change; prior decisions remain retained, these roles may regenerate. Policy and compute caches retain their identities. CPU schema/SDK/negative checks passed; real model pending.

Schema repair coverage: single correctly named calls with additional properties, invalid enums and schema bounds can use the existing limited correction loop. They remain unaccepted and cannot be committed until valid. Wrong forced tool, multiple calls, truncation/content filter remain fatal. Catalog examples describe executable operators; guided form schema owns allowable model fields, fixed seed remains code-owned. CPU three-round HTTP run injected seed into every branch first response and passed; response classification matrix also passed. Server validation pending.

Branch contract review. Optional seed echo must exactly match frozen seed and integer type; compiler removes the validated echo from operator model parameters and retains raw model answers. Different seed remains rejected. Unknown property diagnostics now name undeclared keys before long allowed-key lists. Initial/revision wire identity versioned. Local per-operator seed matrix and three-round HTTP loopback with extra-key injection passed. Real model remains unverified.

Final guided-chain review evidence: runs/final-chain-audit24/REPORT.md and results.json. Catalog attempt persistence and per-problem exhaustion-before-cursor checks corrected. Three-round scripted HTTP, policy negative cases and nine-skill recovery checked. Launch/probe/training/NICE source review is distinguished from execution. No real GPU, training or new NICE numerical computation performed in this review.

Production role proxy account forwarding fix. _DualRoleClientProxy previously shadowed token_account/tool_budget assignments made through ReplayClient.inner, leaving the real Smol client unconfigured. Forward per-stage context/tool accounts and runtime options to underlying client. Local proxy+replay identity test and three-round HTTP loopback using real proxy nesting passed with fake service lifecycle only. No real GPU executed. Existing generated policies and compute artifacts preserved.

Downstream audit evidence: runs/downstream-audit24/results.json and REPORT.md. Actual three-role proxy/replay forwarding and three-round scripted HTTP passed. Production sample cache-key identity positives/negatives checked. Existing compatible assets preserved. Active profile lacks opt-in accepted-model scoring calibration; round-2 supply remains an explicit site configuration gap. Real training and gradients not executed.

Terminal logging: selection errors publish complete error receipts, exceptions show bounded causal messages and receipt path. run_gpu0_framework tees full raw output before compact_console bounds long terminal lines. Progress lines unchanged. Local huge-ID-line and source compile checks passed.
# 2026-12-24 Length-last quota fallback and infeasibility feedback

Implemented the user's optional-length rule in the deterministic executor, production context, form guidance and trace header. Failed length filtering falls back to unchanged pre-length candidates; genuine shortages enter Lopt feasibility replanning within the existing attempt budget. Failed selection traces/program/context/cost receipts and revision decisions persist. No-trace feedback is sanitized. Runner restoration now accepts rejected attempts in a blocked round and validates their receipt hashes.

Local evidence lives under `runs/length-policy24/`: targeted filtering/flow/context checks, scripted HTTP feasibility repair/zero-request restore/tamper/no_trace checks, and retained three-round small-pool loopback. No GPU, weights, training, real NICE or official graders executed. Existing server assets are not deleted or rebuilt; upload runtime changes then resume the same root.

# 2026-12-24 Assistant signal context recovery repair

Server stopped at round 1 attempt 2: NLLSelect requested assistant/skill=null but restored execution context had no matching SignalSpec. The previous discovery pattern missed real sharded refresh paths. Fixed bounded plan discovery, per-lane round restoration, cross-shard identity consistency and SignalSpec recovery from verified plan publications. Form/compiler choices are constrained by explicit registered scope/skill pairs where supplied, propagated through framework policy/feasibility/flow/revision work. Error diagnostics now list registered scopes.

Synthetic local checks under runs/signal-scope24 cover reproduction of the old glob miss, both-shard restoration, assistant NLL execution, byte-preserving new-runtime restore, scope/compiler restrictions, tampered-publication rejection, and three rounds of fresh-runtime restore with entropy selection against changing mock model identities. No real GPU/model/NICE/official grader executed. Resume the existing server root after uploading changes; do not rerun asset preparation.

# 2026-12-24 Actual single-worker recovery route verified

Follow-up server failure still requested valid assistant/skill=null. Fixed the extra refresh directory introduced by the actual single-worker factory, which the previous sharded-layout checks did not cover. Added safe typed-record registry restoration for new selection contexts and pre-Lexec scope validation. Existing NICE publications are handled before enrichment.

Evidence under runs/signal-registry-route24: 10 record-only runner restoration/identity/negative/publication-preservation checks; 8 actual proxy-worker-production-factory-to-runner checks with mocked CPU model/store leaves, including first live LengthSelect then restored NLL/Entropy, zero additional restoration forward calls and unchanged asset bytes. Retained length checks passed 9/9. No real GPU, actual model inference, NICE or training executed. Incremental runtime upload is v3_production.py only.

# 2026-12-25 Leval coordinator-envelope budget repair

Reproduced the reported mandatory-role-context failure with the actual Replay -> GPU-role proxy -> Smol wrapping: large 180-dev Leval work was estimated at 188172 mandatory tokens, HTTP=0. Repaired budget-owner propagation and centralized guard checks. Formal Leval/Lopt guard binding is now checked before the NICE operation starts.

Local results under runs/context-proxy25: 19 matrix checks passed, covering direct/replay/proxy/nested clients, 9 skills/180 dev/987 sample provenance, no_trace, completed/new-client and pre-fix small-form zero-HTTP recovery, true wire overflow refusal, missing/weak account refusal and early guard checks. Coordinator size 651417 characters; largest actual model card 28072 characters in this synthetic fixture. These are character sizes, not a real-tokenizer guarantee. Three-round scripted HTTP policy/program/revision regression with large coordinator-only payloads passed. Models/services are local synthetic HTTP; no real GPU or NICE rerun.

# 2026-12-25 Leval actual-wire overflow repair

Server receipt showed leval_distribution message_tokens=43930, total_tokens=46042, context_limit=32768, findings=211. Added deterministic explicit role evidence views at real LevalSession and LoptEvidenceRunner producer boundaries. Distribution view retains all authorized aggregate statistics and defers routes; trace/revision views expose pinned low examples plus representative branch/route counts. Original 211-finding authority remains intact. Budget guard stays enabled.

Evidence under runs/leval-wire25 uses 987 normalized overlapping-skill synthetic rows, 180 synthetic task IDs, real operator execution/flow/feedback production, and a 211-entry identity-checked catalog. The additional stress-count cells are exact observed zero branch counts computed from the complete scored membership table, not filled missing scores. Local checks cover all five stage views, immutable originals, no_trace, real Session/Runner producer handoffs, actual scripted HTTP READ/DECIDE overflows/fits, completed recovery with zero HTTP, following Lopt revision, permissions and projection tamper rejection. Final HTTP maximum is 24332 estimated tokens, not a real target-tokenizer guarantee. Real GPU/NICE/training were not executed or repeated.

# 2026-12-25 Persisted-flow root-order repair

Reproduced the server's post-NICE diagnostic failure using shuffled synthetic record storage: QualityGate produced sorted root inputs while verify_flow expected raw view order. The server's supplied 21-node check independently showed correct root and parent-concatenation ordering throughout its saved flow.

Fixed canonical root verification and added production checks before NICE and during publication recovery. Local evidence in runs/flow-order25: 23 checks passed across shuffled/live/JSON restoration, strict structural negatives, three restored signal rounds, nine skills/987 rows, and the exact 21-node NLL/deferred-Length/MixAllocate/BudgetPack topology. Two modified source files parsed successfully. Existing saved flow and manifest bytes remained unchanged. Mixed-topology scoring uses explicitly synthetic CPU signals; no real GPU, gradients, NICE or training executed. Continue the existing server root; no reprepare or published-NICE recomputation is needed for this repair.
# 2026-12-25 Lopt post-READ overflow and revision-summary repair

Server diagnostics pinpointed inner_revision DECIDE at 177694 total tokens against a 32768 context limit. Reproduced the missing production-field coverage locally: including a real-shaped retained-best object with 987 training IDs and raw score rows expanded the old card to 156140 characters even with short fixture IDs. The previous HTTP test omitted round_best and therefore missed this path.

Added aggregate-only best context, a shared bounded round_best tool projection, verified same-round revision memory, explicit teacher review order and deterministic context-refusal retry stopping. The existing compare() output and saved Leval report/publication contracts are unchanged. Completed historical attempts remain skipped; a new Lopt work identity contains the added memory. The fifth/max attempt still returns before proposing another revision.

Local checks and preserved pre-fix/fixture-failure logs are under runs/lopt-wire25. Evidence separates fifteen three-round/five-attempt card cases, real LoptEvidenceRunner producer checks, scripted loopback Smol READ/pagination/DECIDE, valid program revision, zero-request completed recovery, no_trace, source binding negatives, and genuine small-budget refusal. Token counts use chars_div_3 estimates; these checks do not establish target-tokenizer or real-model behavior. No GPU, NICE, gradient extraction, dev generation or training executed.
# 2026-12-25 Autonomous revision-history budget fallback

Added oldest-first, one-entry-at-a-time H1 eviction to the actual TokenAccount/fit_messages path and synchronized the effective visible card/hash with Smol wire auditing. Current facts, latest R1 feedback, aggregate best, action constraints and schema remain intact. Original artifacts/history are not truncated or rewritten. The legacy referenced-history path now also removes one oldest item per recount, rather than all older items in one step.

Temporary synthetic CPU checks under runs/lopt-wire25 cover forced removal of one/two/three oldest summaries, no removal when fitting, protection of the newest summary when R1 is absent, genuine mandatory-overflow refusal and immutable inputs. Actual scripted Smol HTTP additionally exercises automatic eviction with exactly one READ and one DECIDE dispatch, matching effective-card/wire/receipt hashes and zero-HTTP completed recovery. The model is not asked to repair context size and no extra model request is spent fitting it. Counts remain local chars_div_3 estimates, not real server-tokenizer validation.
# 2026-12-25 Baseline upstream comparison and robustness fixes

Read pinned upstream UDS/Superfiltering/LESS/NICE/AutoSelection sources and transformers v5.22.0 Trainer. Fixed UDS `_save_checkpoint` to forward only arguments accepted by the actual parent (5.22 has no metrics parameter) and LESS warmup similarly; added UDS `manifest_index` access recording plus non-model key popping; added UDS torch tensor SVD/FastJL path using the exact numpy-seeded masks (avoids full logits CPU float64 SVD), with CPU torch/numpy parity checks. Fixed Superfiltering per-row invalid handling (`over_proxy_window`/`empty_target_span`/`empty_answer`/`non_finite`) to match upstream catch-per-record intent instead of aborting the run. Fixed NICE rejection denominator (retained count, not strictly-positive count) and sign-check recomputation to accumulate raw gradients before projection/normalization as in the collector/upstream. Selection identity now binds manifest/row tokenizer/template hashes, method dependencies, feature manifests, Claude prompt/features and AutoSelection features/materialization. LESS/NICE adapters validate consistent dev groups/widths; native training failure diagnostics include bounded log tails. Evidence: runs/baseline-fix-1225/REPORT_ZH.md and check_baseline_fixes.py (all 7 groups pass) plus listed existing baseline CPU checks; no GPU/API/training executed. Legacy selection identities made with empty tokenizer/template fields must be republished before cross-model/tokenizer reuse.
# 2026-12-25 Inner-revision contract redesign

Reproduced the reported old flat-schema confusion (answer.skill=token_shares). New guided inner_revision always has two bounded substeps: choose one current action, then submit only that action's parameters. Native schema, compiler, teacher field guide, correction prompt, durable state, finalization and parent validator use the same confirmed target. Allocation transfers preserve the original admissible final-share space and original checks; no silent normalization or default strategy. Added effective-policy bounds, bounded explanations and explicit transfer units.

History is now a fixed lightweight phenomenon/revision record, derived from measured deltas and actual program differences, not copied model stories. Added program-diff consistency checks. While testing, found and repaired a real split-authority bug: the compiler read findings but the parent support check could read an empty observations mirror. Both now use one finding-owned support index, and contradictory mirrors fail before model dispatch. Bounded correction exhaustion and coordinator-precondition failures cannot reset through outer Lopt retries.

Local CPU/scripted HTTP evidence and retained failures are under runs/revision-forms25. Checks cover all currently displayed actions, all editable operator families, three profile wire paths, observed bad-field/enum repairs, transfer bounds/support/conservation, source-index negatives, light history across three rounds/five attempts, optional catalog lookup, no_trace, actual-wire oldest-history eviction, minimum dispatch bounds, accepted-choice recovery and zero-HTTP new-process parent commit after a final-substep fault. No GPU, real model, gradient/NICE recomputation, dev generation, training, official grader or benchmark executed. Exact counts/source hashes and upload files are in the delivery results/manifest.
# 2026-12-25 Follow-up server rejection remains under diagnosis

The supplied server stack ends at bounded correction exhaustion and does not include the original rejected field. Added bounded nested backend diagnostics to LoptRevisionBlocked; local CPU nested-message/empty-attempt checks passed. The actual server root cause is not yet established; existing role events are required, without a GPU rerun. No claim that this diagnostic change fixes the unknown rejection.

# 2026-12-25 Observed no-op interval correction

Read the supplied server events: latest failure is repeated NOOP_EDIT for interval [0,3]. Added explicit change-action teaching and parameter-level old-value diagnostic. Targeted scripted HTTP reproduction rejects [0,3], accepts the model's subsequent different range with the same confirmed target in four total requests, and completes recovery with zero HTTP (four assertions passed). First test fixture accidentally used a null old interval; that fixture failure remains in noop-followup.log, corrected reproduction is noop-followup-final.log. No real GPU/model or NICE executed; earlier 134 checks were not rerun for this follow-up.

# 2026-12-25 Leval missing-field follow-up

Inspected the supplied server stack and local Leval schema/example/correction path. The report schema and example included hypotheses, but intermediate teaching said keep it empty without an explicit presence checklist, and corrections lacked a full report skeleton. Added shared required-field teaching and full-answer repair guidance across four Leval stages. Actual local scripted HTTP injected missing observations/hypotheses/unresolved/recommended_changes in the four respective stages; each repaired in one correction, all four completed states recovered with zero HTTP, and following Lopt completed. Retained harness 10 assertions passed with 14 total requests; estimated request totals remained below 32768. Evidence: runs/revision-forms25/leval-missing-fields-v2/results.json and leval-missing-fields.log. No actual server log files were accessed, and no real model/GPU/NICE ran. Earlier 134 baseline checks were not rerun for this follow-up.

# 2026-12-25 First-round training entry and focused future rounds

Server user output confirms R1 attempt5 completed NICE/Leval, selected 987 rows and updated best, then training was refused before native launch because approved=false. Added explicit run-scoped authorization without mutating the frozen config, plus strict never-started recovery for a prelaunch in_progress marker. CPU checks 13/13 under runs/training-approval25/check.py pass (no model/GPU/child trainer). Initial synthetic fixture omitted mandatory LoRA metadata; fixed fixture to include rank/alpha/targets before passing, not a runtime fallback.

Checked future policy path and found prompts plus non-strict fallback could select all skills again. Per new user instruction, rounds2/3 now require a nonempty proper subset of multi-skill catalogs; schema/teacher/compiler/parent/fallback agree. Focus checks 11/11 pass, covering R1 unchanged, later rejection, valid subset and single-skill exception. Dev metrics and shared multi-label rows retain their original semantics. Real LoRA/optimizer resume/dev/calibration after acceptance are still not executed locally; do not report these CPU checks as real-training success.

# 2026-12-26 Native logging_steps server failure

Actual server failure: first native LoRA round1 launch raised KeyError logging_steps in TrainingArguments construction. Repaired producer/consumer argument contract, logging default without frozen-identity edits, AdamW enum translation and early real-library constructor checks. Fixed a further observed source-level issue: single-LoRA sampler could reorder the exact best manifest; sequential sampler plus durable order contract now enforced.

Added explicit proof-bound retry for this exact pre-Trainer crash, preserving all existing selected/NICE/gradient/dev/tokenization/cache/log artifacts. It rejects live processes, any training-start/consumption/step/checkpoint evidence, altered job/data/log identities and reusing consumed proofs. No deletion/reset or silent native restart.

CPU evidence under runs/native-entry26: final native-entry/recovery checks cover five real config producers with synthetic assets, real installed transformers5.5.0 TrainingArguments constructors (single/pair argument protocols on CPU, not distributed execution), sampler behavior/order binding, actual recovery CLI and ServerBackend preparation, known-failure retry/negative proofs. Retained approval checks rerun with complete native-config fixtures. Earlier 134 role checks were not rerun. No GPU, model weights, optimizer training, NICE or grader executed. Intermediate fixture failures (stale resource hash copied into generated fixture; Windows exited-process handle classification) are retained; final evidence/manifest provides exact counts.

# 2026-12-26 Completed training identity mismatch

User server log confirms R1 trained31/31 steps, then rejected the returned model hash at outer_train. Reproduced the distinct historical checkpoint digest and canonical ModelRef hash using real backend/V1/V3 contracts. Fixed receipt producer, typed model verification, adapter/checkpoint registration and native PEFT checkpoint consumption. Retained strict V3 model guard and original legacy checkpoint semantics. Completed native training is reused through existing complete.json/job/cost/consumption checks; no pre-Trainer retry should be invoked for this completed round.

Final CPU evidence: runs/model-handoff26/check.py, results.json, final-check.log. 76 assertions pass across LoRA and Full3-round handoffs; six new OS processes independently restore completed training with Popen forbidden. Exact checkpoint bytes, cost receipts and historical manifest order remain unchanged. Real PEFT numerical/model leaves are explicit synthetic stubs; metadata/store loading and loss-hook configuration execute real local code. Reject parent/wrapper identity conflicts, modified checkpoint bytes, job completion mismatch and native PEFT parameter mismatch; initial custom metadata and untyped legacy paths retained. No GPU, real model, optimizer training, dev generation or NICE executed locally. Earlier native-entry/role matrices are not claimed rerun.


2026-12-26 Dual4090 refresh recovery. Worker refresh may reuse a completed matching publication across rounds after plan, model, history, computation and artifact validation. Explicit first-round reuse remains mandatory when requested. Idle service cleanup skips redundant after-stage/close waits. Stage release still requires free GPU and memory, records blocked PID/free memory in failure evidence and preserves the primary exception. Local runs/release26/check.py uses simulated NVML and a stub publication loader. Server GPU and cache bytes unverified.

2026-12-26 GPU0 existing-state launcher defaults DUAL4090_AUTO_MEMORY=1 only for serial resume after bootstrap. Set 0 for exclusive mode. Only identifiable other-UID compute PIDs may coexist. Minimum 13 GiB free at admission, vLLM fraction capped by free minus 1.5 GiB over total, prefill capped at 512/1024 below 16/20 GiB. CUDA child allocator reserves 1 GiB margin from available VRAM. No guarantee of peak fit or live resizing. Context, training geometry and experiment identities unchanged. runs/adaptive26/check.py and runs/release26/check.py use synthetic CPU mocks only.
2026-12-26 GPU0 serial adaptive resume defers initial adapter preload. Runtime context now capped below frozen 32768 using observed Qwen3-4B KV cost 4.5 GiB per 32K and 8.9 GiB estimated non-KV budget. Service validation and role token accounting use the effective ceiling. No mandatory request truncation. Local mocked runs/startup26/kv.py and check.py passed, real vLLM fit pending.
2026-12-26 ServerPolicy reopens only cited policy inputs from the production artifact registry before saved decision validation. Check run/round/model/stage/kind/role/path/content and derived artifact ID. No model dispatch for completed policy+program. Synthetic CPU runs/policy26/check.py reproduced the old failure and passed three rounds plus 24 rejection cases. Server artifacts not accessed.
2026-12-26 Existing dual4090 NICE runs may explicitly opt in via DUAL4090_CALIBRATE_RUN equal to the absolute BUNDLE_DIR/run for this invocation. No change to frozen bundle or initial supply precheck. Check accepted scoring asset before later skill policies and again at NICE. Existing verified assets/imports first. Missing assets require exact M0 calibration data and configuration hashes, 600 rows x 4 epochs, original exclusions and schedule, explicit per-model opt-in record, managed worker and existing cost journal. Use original adapter for PEFT bootstrap and register the accepted native reference for frozen scoring. See runs/scoring26/REPORT.md for CPU-only evidence.


### 2026-12-26 NICE 评分前恢复与后续轮方针

本地 CPU 验证 R2/R3 评分前断点单次恢复和拒绝路径、九技能表单、三轮冻结方针复用、独立评分资产 19 项。九技能优先 1 至 4 项，去重配额不足可扩充，仍禁止全选。未操作服务器。


### 2026-12-26 单卡断点换卡

用 bash scripts/ordinary/resume_gpu.sh 卡号或完整UUID 原运行根目录 续跑已准备的单卡任务。保留冻结配置，DUAL4090_DEVICE_RUN 将 DUAL4090_RESUME_UUID 限定到已有 v3-state.json 的运行目录。入口仅续跑，启用自适应显存与本次运行的评分资产校准，启动回执记录原卡和运行卡。本地模拟与 Bash 语法检查通过，未在服务器执行。


### 2026-12-27 评分前旧断点与轨迹恢复

缺 Adam 的已核实旧断点直接加载原 flow，逐项校验上下文、程序、批次、节点输出和训练顺序，不再重复发布。跨轮已排除记录仅从初始池及已校验的旧刷新分片匹配原始记录哈希。身份不符拒绝评分。本地 CPU 模拟第二、三轮以及轨迹篡改拒绝通过，服务器现场未复跑。


### 2026-12-27 Leval 证据范围

leval-finding-bound-v2 由程序按 evidence_alias 解析 finding 和适用技能。启用 finding_catalog_required 的 observation 仅含 evidence_alias 和 conclusion，缺证据时 observations 为空并写明 unresolved。Leval 新表单独立绑定状态，旧失败记录保留，NICE 发布和模型缓存身份不变。CPU 脚本化回环四阶段 F1 误填纠错及恢复通过，未运行服务器。


### 2026-12-27 证据请求预算

Leval 与 inner_revision 的 DECIDE 超限时先移除最早可选历史，再合并重复定义和共同字段，必要时同构行改用列名和数组。保留证据别名、数值、工具结果和原生 schema，重算实际卡片哈希和请求预算，超限仍阻断。CPU 回环 12288 估算预算通过，未验证服务器实际 tokenizer。

### 2026-12-27 Dual4090 角色时限
回放未命中后，代理将 30 秒的 Leval 调用调整为 180 秒，leval_trace 与 Lopt inner_revision 调整为 300 秒。其他时限保持原值。保留回放键与派发上限。CPU 回环及超时后上下文上限恢复检查通过，未验证服务器延迟。

### 2026-12-27 修订卡片超限处理
inner_revision 在列压缩后仍超限时，按节点复用重复参数，去除不可引用的比较样例及路径，进一步表格化技能和动作，最后可移除不可引用的技能比较明细。保留可引用事实、修订对比、原生工具模式和输出预算。每次重新计数，仍超限就阻断。

修订卡无 finding 时仍可压缩。相同节点存在冲突参数时保留各项原值。极限压力下可移除非节点参数表单中的 D_SUMMARY 分位明细并保留覆盖率，节点编辑参数始终保留对应分位。Qwen 本地模板回环 10 项通过，18432 上限下通过请求最大 17597，服务器模板等价性未验。

### 2026-12-27 LengthSelect 修订纠错
含 LengthSelect 的 inner_revision 使用 changed-bound-v1 提示与表单状态键。未提交的旧表单留存，重新选择动作并填写参数。长度区间示例按当前生效字段生成，重复旧值定位至 answer.interval，保留原纠错上限。CPU 脚本回环验证 [7,12] 拒绝、[7,13] 提交及完成态零 HTTP，未验证真实模型。

### Leval 截断恢复
仅 guided forms Leval 在 finish_reason=length 且用量有效、尚有派发和纠错额度时丢弃输出并以短提示重新生成一次，复用已有 READ。保留截断费用与拒绝事件。连续截断停止。CPU 脚本 HTTP 回环覆盖 4 个 DECIDE、3 个 READ 和连续截断，真实模型待验。

### 第三轮 NICE 审查与共享显存
需 finding 目录的 NICE Leval 在精确回放未命中后采用 bounded_leval_report v1。中间审查仅允许程序安排的读取和至多一条观察，末步最多三条观察、一条假设、一条建议及两个缺口。完整证据由程序保留。单卡自适应启动与本地阶段每五秒复查不足的显存，DUAL4090_MEMORY_WAIT_SECONDS 默认 1800 秒，释放检查与下阶段容量分离。运行中仅监测，重新启动服务时调整容量。已用 CPU HTTP 和模拟 NVML 验证，未在服务器执行。


## 2026-12-28 Focus28

scripts/ordinary/focus28.sh new ??? GPU0 ?????resume ???????????bench ???????????M0 ??????????????????????????????????????? IFBench?MultiIF?IFScale???????????????????????????

focus28-linked ?? CPU ??? HTTP ? 32768 ? 18432 ???? Leval ???? Lopt ?????????????????????????????????????????????

18,432 ??????? HTTP ???Leval ?????? 4 ???????? 13,932 tokens????????????


Focus28 turnover gate compares unique batch members against earlier complete selections within the frozen round. Below 10 percent new members is rejected before NICE and returned through bounded Lexec-to-Lopt feasibility repair. Order-only changes count as zero. Node differences are evidence of output effects, with causal limitations when inputs change or length filtering is deferred. Historical diagnostics and failed executions use scoped receipts and bounded role summaries. Local CPU verification only.


2026-12-28 EXP002 site handoff and bound CPU/API labeling entry added. Three models, LR5e-6; Coding/IF10% one epoch; old Numina10% two epochs. Completed Random/Full reused, Claude deferred, ablation/dynamic scope pending. See HANDOFF_EXP002_20261228_ZH.md and EXP002_LABELING_LAB_ZH.md. No remote/API/GPU execution performed.

2026-12-28 Optional LengthSelect ranges accept null and normalize [null,null] to inactive. All-inactive operator, reversed, boolean and negative bounds remain rejected. CPU targeted checks passed. No server execution.

2026-12-29 Shared repair-facts-v1 added for schema and form-semantic correction. See CORRECTION_GUIDANCE_ZH.md. CPU checks only; automatic replanning state transition remains pending.

2026-12-29 Known Lopt NOOP_EDIT correction exhaustion now persists an inner-search stop and retains evaluated historical-best selection. Other failures remain fatal. Wrapper CPU checks and compilation passed; full restart/server validation pending.

2026-12-29 EXP002 AutoSelection controller explicitly uses OpenCode Go deepseek-v4.1-flash; budgeted production client supports stable session and disabled thinking. Historical Qwen3-4B SAE source recovered; revision/hook and other-model assets remain unverified. No API/GPU/download execution.

## 2026-12-29 EXP002 baseline delivery (CPU contracts and evidence)

Materialized new versioned EXP002 configs (three models, LR5e-6, Coding/IF 1 epoch, Math 2 epochs, 7 active baselines, Claude deferred, ablation/dynamic deferred); added per-dataset epochs support and exact legal-pool quota checks. Wired formal AutoSelection orchestration to the dedicated `run-autoselection` controller/broker CLI with strict receipt/artifact/feature/model/pool/order validation, explicit reduced-no-SAE labelling, missing-asset isolation, and bounded persisted local-policy stop. Unified OpenCode Go API authority across config resolver, official three agents and controller adapter with shared budget ledger, stable session, thinking disabled, 429 Retry-After shared wait, unknown disconnect blocking and pre-dispatch budget refusal. Added SAE identity/producer/consumer validation (commit/weights SHA/model/revision/layer/hook/dims/architecture/normalization/target-vector identity, no cross-model substitution or synthetic formal features).

New delivery evidence under `runs/baseline-review29/`: config matrix 63 jobs (3x3x7), non-divisible exact-K pools, negative config/asset/duplicate-ID cases; loopback API simulation with raw request captures/usage/ledgers; SAE synthetic producer->MONA->official `mona_filter` consumption and negative gates; AutoSelection command contract, strict import, training/evaluation/resume and policy-stop; cross-process fault-injection recovery (selection->train, train->partial eval->summary, completed zero-work, tampered state rejection, AutoSelection candidate state commit/resume); independent raw-artifact verifier `independent_results.json` all 5 groups passed. Real site pools/receipts, real controller capability call, real per-model SAE weights/hook acceptance, GPU/FSDP2/vLLM/grader execution and research results remain server-side pending and are explicitly not claimed.


2026-12-29 EXP002 model adaptation follow-up: Length uses each target model native tokenizer, with independent per-model selection keys (no cross-model subset reuse). Agent bundle materialization rejects missing guided profiles and mismatched hf/revision/family; non-guided non-Qwen requires explicit config. Existing Qwen-only Dual4090 guard is retained. Public SAE trees/configs inspected; Goodfire config.yaml is metadata rather than architecture, Mistral normalization/hook and Qwen single-layer file paths documented. See EXP002_MODEL_ADAPTATION_20261229_ZH.md. CPU config/static checks in runs/model-adaptation29/checks.json only; no real tokenizer/model/GPU/SAE execution. Previous delivery manifests do not cover these updates.


2026-12-29 Remaining IF labeling can explicitly use DeepSeek official deepseek-flash with thinking disabled and 32 workers (supported range 1..64). --reuse-from validates old pool/taxonomy/context identities and imports only valid original-provider receipts without rewriting provenance; new responses use a separate output binding. Origin-specific progress/token accounting added. See EXP002_IF_DEEPSEEK_ZH.md. Synthetic CPU resume check passed; no real API/server execution.

## 2026-12-29/30 EXP002 8xH200 readiness delivery (CPU/synthetic only)

Completed local preparation in `runs/exp002-h200-readiness29/`: baseline consumers/matrix (63 jobs, fixed cfg_method ordering, producer-identity keys for dataset-scoped Superfiltering/GIP, shared-once Superfiltering CLI hit, Length chain, LESS/NICE numpy consumers, UDS online exposure, GIP/AutoSelection gates); merged Coding8/IF6 label consumer (`exp002_merged_labels.py`, legacy rejection, same-version skill prompt table/dev plan, IF task-only exclusion, `LABEL_CONSUMER_MATRIX.json`); asset reuse DAG; resume performance `RecoveryIoCache`/`StageHeartbeat` integrated in v3_production/v3_experiment with before/after counts/wall (physical read 497→365, bytes ~27.3→9.3MB, parses 489→364 on same synthetic input) and search-feedback/fatal classification; H200 orchestrator (`h200_orchestrator.py`, 2x4/1x8 CPU simulations, explicit UUID lease/ports/DAG/queue/cancel/orphan/short-test rules, `H200_SCHEDULER_PLAN.json`); new-OS-process combination recovery; independent raw verification 7/7 groups (`independent_results.json`); `EXP002_REQUIREMENTS_MATRIX.json`, `FRAMEWORK_ABLATION_ALIGNMENT.json`, `REPORT_ZH.md`, `HANDOFF_SERVER_CODEX_ZH.md`, `LORA_RESUME_ZH.md`, and separate minimal `upload_manifest_h200`/`upload_manifest_lora` + SHA256. All checks CPU/synthetic/loopback; no real GPU/model/tokenizer/SAE/API/formal experiment claim; real site probe/short-test/assets/GPU/API pending. Old configs and prior evidence preserved; old 17/40/67 manifests superseded.

## 2026-12-29 EXP002 three-model adaptation delivery (local CPU/loopback only)

Completed the model-adaptation follow-up under `runs/model-adaptation-review29/`: (1) Length end-to-end identity with explicit per-model tokenizer/template/pool/row binding, `--length-asset`, per-model selection identity, materialization/training order/consumption receipts, missing-asset isolation and tamper/cross-model/character-length/order negatives; (2) three-model agent configs and explicit startup/bundle-route entry (`framework_three_model.py`; `framework_dual4090` stays Qwen-only), no Qwen fallback, single-tool-call/no-thinking-kwargs per model, Mistral 9-char native ID pairing, strict message normalization, field-level correction guidance and cross-process recovery identity; (3) framework/ablation alignment audit fixing ablation outer-round epochs to `framework_epochs_per_round=1` while static Math SFT remains 2, synthetic 12-job plan showing only variant switches differ, final benchmarks hidden from selection/roles, ablation/dynamic scope still deferred; (4) API policy separated into `configs/ordinary/api_services.json`, OpenCode Go marked outdated unapproved candidate with shared-429/coding-agent/training-terms notes, unapproved usage blocked pre-HTTP, no auto provider switch, budget ledger independent; (5) SAE asset matrix separating historical link/config/real-load/real-feature status, no fabricated weight SHA, network revalidation failed locally, distinct loader semantics (Qwen TopK, Goodfire L0 disclosure, Mistral JumpReLU). `run_all_checks.py` all rc=0; independent raw-artifact verification 7/7 groups passed (`independent_results.json`); cross-process recovery preserved selection/training order and refused tampered state with zero work. New upload manifest/SHA-256, layered `results.json`, matrices, report and server Codex handoff produced. All checks CPU/fake-tokenizer/MockBackend/loopback/synthetic only; no real tokenizer/model/GPU/vLLM/SAE/API/training/evaluation or research result claimed. Old `runs/baseline-review29/` evidence verified unchanged; old manifest no longer covers modified repo files.

2026-12-29 IF empty-constraint task annotation: added prepare_if_empty_tasks.py and docs/EXP002_IF_EMPTY_TASKS_ZH.md. Validated original receipts select empty constraints into a separately bound task-type archive; original constraints remain unchanged. No training/selection consumer enabled. Preparation is CPU-only; real API annotation requires the server execution command.


Local synthetic CPU verification for IF empty-task preparation passed: empty selection, current-to-prior receipt fallback, missing/invalid exclusion, existing-output refusal and tampered-context rejection; evidence runs/if-empty-task-8gqtvgyb/checks.json. No real API/server annotation executed. User clarified these are ordinary corresponding task skill labels; exclude those new skills when training later, rather than treating empty labels as intrinsically bad data.


2026-12-29 User-authorized small-category merge delivered as opt-in exp002-coding8-if6-v1, configs/ordinary/exp002_merged_skills_v1.json. New exporter reconstructs source-bound original receipts, maps/deduplicates skills, retains originals/review/empty/exclusions, publishes checksum manifest and ZIP with measured bytes. Optional IF task archive remains a separate task_* dimension with training/selection disabled. Legacy taxonomy and global skills configs retain original meanings. Interface docs/EXP002_MERGED_LABEL_BUNDLE_ZH.md. Synthetic CPU checks passed: runs/if-empty-task-ceowvtvr/merged-checks.json and runs/if-empty-task-8nmg3upb/supplemental-checks.json; no API/server export or formal label conversion claimed.



2026-12-29 User requests a unified DS work order covering EXP002 baselines, framework/ablation, restore performance and an 8xH200 execution site. See HANDOFF_DS_EXP002_H200_20261229_ZH.md. Preserve research recipes and global batch32; compare verified 2x4 and 1x8 topologies via site measurements, schedule independent DAG jobs with exclusive UUID/port leases, reuse identity-matched assets once. New Coding8/IF6 label consumer integration included. Ablation scope, dynamic design and controller API approval remain explicit pending items; no GPU/API execution authorized by this documentation delivery. Old LoRA resume patch and H200 full-SFT release require separate manifests.


2026-12-30 DS incremental work order: HANDOFF_DS_EXP002_EXECUTION_CLOSURE_20261230_ZH.md targets real H200 subprocess execution (current orchestration CLI plan/simulate is not proof of an executor), baseline asset producer-to-consumer closure, experiment design locks, budget/comparability/benchmark protocol audits, merged-label and agent linkage, and identity-bound reuse. Existing CPU evidence remains read-only. New evidence runs/exp002-execution-closure30/. No live GPU/API or research configuration change performed; running LoRA must not be hot-overwritten.


## 2026-12-30 待当前 LoRA 运行完成后处理：恢复小文件校验

用户明确要求：当前运行先跑完，之后再改；不热覆盖运行中的恢复模块，不为诊断重启。
现场进程 PID48340 的 fd11 正在读取 UpjRs97f/run/refresh/refresh/.../scoring/fwd-23555/result.json；此前 saved_evidence 心跳约28分钟仍 done=0/None。结合源码，历史 refresh 检查会遍历校验发布目录文件，逐 attempt 计数在此后才设置。此证据说明采样时在读历史前向结果，不能将目录编号23555当作完成量，也不能据此宣称重新执行了GPU前向。
待办：逐文件完成量/总量/字节/当前路径；测量并消除重复遍历；流式哈希和有界I/O并发；核查RecoveryIoCache是否不必要缓存全部校验文件内容；保持完整性检查不削弱。检查GPU租约实际持有时段，将可独立CPU恢复检查移至租约之前。需要大规模小文件夹具与真实站点前后测量，不把心跳存活当成性能改善。当前仅记待办，未修改运行源码。


2026-12-30 User requested immediate reuse of completed results after device-switch authorization failure. See LORA_DEVICE_RESUME_FIX_20261230_ZH.md: scoped serial-training device bindings retain original authorization and per-round request hashes, route physical execution separately, and preflight verifies all other config fields unchanged. resume_gpu defaults to consumed refresh audit (plan/result/records checksums); unused per-sample scoring archive audit is explicitly deferred, full remains opt-in. CPU synthetic CLI/proxy/backend and negative checks passed in runs/training-device-fix30/. No real GPU/server execution. Earlier instruction to defer unrelated performance work remains in force; GPU lease front-loading is not implemented by this patch.

2026-12-30 EXP002 execution-closure30 local work completed: new real-subprocess H200 executor CLI (`h200_executor.py`) verified with synthetic CPU workers (parallel 2x4 lane overlap/env/port isolation, shared asset once, state write lease, second scheduler refused, cancel owned subtree, worker/scheduler crash recovery with PID+birth, completed-state zero work, tampered completed evidence zero new work); baseline producer→consumer CPU control-flow checks for Length/Superfiltering/GIP-SC/LESS/NICE/UDS/SAE-MONA with explicit synthetic backends (formal synthetic rejection tested); new design lock freeze for 20261230 configs (`EXPERIMENT_DESIGN_LOCK.json` etc.; real pools/labels pending_site), 63-row method matrix, three-budget separation, 33-row benchmark protocol matrix with Qwen AIME pass@1 / others pass@8 / HMMT paper exclusion, raw-count pass@k and missing-domain negatives, reuse audit; merged Coding8/IF6 consumer→formal/framework dev-plan linkage + eligibility/IF task-only/dev dedup + round guidance/prior diagnostics/receipts; optional unapproved DeepSeek official API loopback profile/ledger compatibility while Go stays blocked; separate LoRA incremental manifest/compatibility check. Deliverables under `runs/exp002-execution-closure30/` with independent raw verification and upload manifest; no real GPU/API/formal experiment executed, no research results claimed.

2026-12-30 EXP002 release fixes completed locally in `runs/exp002-release-fixes30/`: DeepSeek official profile corrected to current documented `deepseek-flash` (V4.1-Flash-1214) with explicit request-body `thinking.type=disabled` verified on budgeted controller/OpenAI-SDK client/three-agent loopback paths, reasoning/cache/miss tokens and pricing source recorded separately, missing reasoning kept null, response model separated from requested model; history blacklist removed; unapproved/budget gates retained; Go untouched. Revalidated latest LoRA device-authorization separation (GPU0 auth/GPU6 old request/GPU2 execution, original bytes unchanged) and consumed-vs-full refresh audit (consumed 3 files vs full 15; unused archive tamper not checked by consumed, full rejects). Minimal deployment-directory closure built from declared server baseline + package: old 8-file LoRA package fails at ServerPolicy round-2 on missing `exp002_agent_linkage`; 8+supplement, with-deps 10 and refreshed complete/incremental H200/LoRA manifests pass; refreshed design locks and four manifests with SHA lists generated. No real API/GPU, no old evidence overwritten, no hot overwrite of running LoRA.


2026-12-30 Closure30 delivery intake: recomputed all 119 source hashes and manifest hash 24c93e4804d663180b3666ff4d17fb39aa31ab9959f0d357fe03397749f7f11d, all matched; did not rerun reported eight suites. Follow-up HANDOFF_DS_RELEASE_FIXES_20261230_ZH.md identifies stale DeepSeek non-thinking-by-model-name assumption (current official docs use deepseek-flash plus explicit thinking.disabled) and minimal package dependency closure. Original 8-file device patch omitted exp002_agent_linkage.py dependency; separate two-file supplement and complete ten-file snapshot published under runs/training-device-fix30 without modifying old artifacts. No API/GPU run.


2026-12-30 User confirmed formal ablation/full framework training follows domain epochs (Coding/IF1, Math2); lab LoRA frozen recipe stays unchanged. Ablation scope Qwen3-4B + Coding. Dynamic value design explicitly confirmed Qwen/Coding, delta NLL M3-M2, four fixed groups each5%, same subsets trained independently from M2 and M3 (8 branches). New opt-in protocol configs and _framework_epochs dataset policy added; CPU resolver/scope checks only in runs/exp002-protocol-update30/config_checks.json. UDS online k/candidate ratio is configurable; requested10% global/tail/restore budget assigned to DS, not yet implemented. Returned runtime5 ordinary package audit found0 NICE rows among435 metrics and0 NICE receipts among85 completed trainings; this is not proof NICE never ran elsewhere. Detailed implementation/verification work order HANDOFF_DS_EXP002_ABLATION_UDS_DYNAMIC_20261230_ZH.md. Old reported manifests do not cover current exp002_formal.py change; do not hot-upload to active LoRA.


2026-12-30 EXP002 protocol-update30 local delivery completed under `runs/exp002-protocol-update30/`:
- Epoch consumers: `framework_epoch_policy=dataset_epochs` validated/propagated through formal plan (9 full-framework jobs at 1/2/1 epochs), standalone bundle generator, ablation plan entries/preflight (4 Qwen/Coding jobs), bundle epoch policy, BackendTrainer training spec, H200 graph/reuse and summary; legacy `legacy_per_round` Math ablation stays 1; bad policy/revision/scalar/epoch rejected. Framework v3 vs ablation v3 path-independent identity match removes duplicate launch (H200 3 branch tasks + 1 reuse task).
- UDS: explicit global selected-count gate with K=floor(N*0.10)/pass, candidate group 10 selected 1, Math two passes, deterministic no-duplicate/no-omission candidate shards, DDP rank caps/tail/sentinel, per-rank queue+budget checkpoint restore in a new OS process, tamper rejection, chunked scoring/forward equivalence; N=199 K=19 two-pass selected 38/38 boundary0 unique union32, selection rate 9.55% not 100%; new-OS-process synthetic formal plan UDS path N=36 K=3 exact. Explicitly engineering adaptation relative to upstream UDS; real GPU/token/cost/resume numerical validation pending site.
- Dynamic value: versioned 8-branch module/CLI/H200 DAG with parent identity guard, pool exclusion/history receipts, delta validation, 4 groups/rules/overlap/ties/threshold warnings, 8 branches same manifests per group, 8 new-OS-process synthetic CPU completions, parent read-only verified, completed resume zero backend calls, partial resume train0/eval3, tamper/mismatch/identical-parent rejection; design frozen not pending, site parents/pool/scores/GPU pending.
- NICE audit: returned package only ordinary (435 metrics/results, 85 receipts, 102 plan branches; NICE=0; SHA256SUMS 858/858); added read-only senior query/export handoff and statuses 1-6; no rerun and no inference that NICE never ran elsewhere.
- Refreshed design locks for primary/knowledge-forms/framework-v2/ablation-v2 (confirmed pending removed; HMMT historical check and site pending retained), requirements matrix, H200 scheduler plan/handoff, complete+incremental H200/LoRA manifests with SHA and manifest index. Old packages/evidence preserved; no real GPU/API/container/weights/formal results; running LoRA not hot-overwritten.


2026-12-30 User prioritizes preserving an expensive H200 allocation across recoverable task failures. New DS P0 work order HANDOFF_DS_JOB_RESILIENCE_20261230_ZH.md requires launch-readiness, supervisor/scheduler/worker failure isolation, durable bounded in-allocation retries and fault drills. Source inspection found dynamic production worker and exp002_dynamic._load_backend still unconditionally reject non-synthetic execution; real site adapter integration remains a code gap, not only an asset gap. Current executor failed-task requeue is primarily on resume and final failed status can exit parent CLI nonzero. No runtime code change or real GPU/API run in this task; existing reported synthetic success is not a guarantee of allocation survival.


2026-12-30 User clarification supersedes allocation-survival objective: cluster errors may terminate jobs and require requeue. Focus on baseline true execution readiness, prelaunch checks and complete checkpoint/asset/partial-eval recovery after requeue. HANDOFF_DS_BASELINE_RESUME_FINAL_20261230_ZH.md is current DS work order; it replaces mandatory resident supervisor/same-parent-PID requirements in HANDOFF_DS_JOB_RESILIENCE_20261230_ZH.md. No runtime code/GPU/API changes performed. Real dynamic backend adapter gap remains explicitly identified; baseline reliability has priority.


2026-12-30 User requires a standalone EXP002 server-Codex handoff in EXP001 delivery style, including exact use of the two Coding/IF merged-label ZIPs. HANDOFF_DS_SERVER_DELIVERY_DOC_20261230_ZH.md specifies self-contained authoritative parameters, safe ZIP/domain/manifest verification and identity-bound import into existing frozen pools, asset reuse, H200 launch/smoke/resume, result return, and separate code overlay if server lacks runtime changes. DS must exercise document commands in an isolated synthetic deployment and not require reader to traverse development audit history. No real ZIP names/hashes or site paths invented; no runtime change/GPU/API execution.


2026-12-30 EXP002 baseline-resume-final30 local delivery completed under `runs/exp002-baseline-resume-final30/` (CPU/synthetic/loopback only; no real GPU/API/container/weights):
- Seven baseline chains + launch-check (63 site combinations all site-pending but code_gaps/config_errors empty; synthetic fixture prepared six methods, AutoSelection blocked approval/capability); formal plan/CLI/producer/selection/training/eval/summary verified.
- New-OS-process acceptance: selection publish interruption/score-part reuse; LESS/NICE per-sample gradient partial reuse; AutoSelection state/budget/ledger resume; checkpoint before-first/after-first/mid-accumulation fallback/quarantine/restart/tamper/device-history/topology-reject/completed-zero-work; UDS cross-pass multirank tail queue+budget restore (38/38, boundary 0); sampling draw, grader task, branch benchmark partial resume; summary/receipt tamper; fault matrix OOM/401/429/service-exit/grader/IO/integrity.
- Dynamic route: CPU injected backend factory + h200 selected-plan branch/summary route verified; fixed h200 dynamic select `out` overwrite and summary unselected plan bugs.
- Deliverables: REPORT_ZH/results/commands/independent_results + matrices + LAUNCH_CHECK + FAULT_RECOVERY_RESULTS + site minimal smoke/resume guide + latest H200/LoRA complete/incremental manifests and SHA lists. All real site assets/GPU/API/UDS/dynamic/NICE-inventory remain pending_site.


2026-12-30 EXP002 final delivery v3: user requested no new Initial/Random/Full execution and final-M3-only benchmark evaluation for ablation/full framework. Added opt-in exp002_release_{baseline,framework,ablation}_20261230_v3 configs; reuse_only Initial refuses missing receipts before backend startup, ablation benchmark_policy propagates into generated plan and final-only summary; legacy defaults unchanged. Formal _execute_ablation_job already evaluates verified final model after V3 completion. Math native-map-v1 compact source-bound mapping recovered from returned final-data:43125 IDs/6 observed skills/3782442 bytes; old model-specific lengths removed, explicit apply script validates ID/content/source, no raw conversations included. Authoritative server handoff HANDOFF_EXP002_H200_SERVER_ZH.md includes assets reuse/new labels/SAE/probe-resume/full-SFT/dynamic protocol. OpenCode paid Models catalog200 but one minimal inference402; no inference success or AutoSelection ready claim. Secret in ignored configs/local only, excluded from code/label packages; no GPU/formal training executed. Release evidence/manifests under runs/exp002-final-delivery30.


2026-12-30 API retest and Git delivery correction: user explicitly requires repository-delivered credentials and full source via GitHub. Credential stored once at configs/ordinary/exp002_controller_credentials.env (plaintext; keep repository private), no commit/push performed. Paid OpenCode endpoint402 explicitly says empty balance; Go endpoint200 stop, reasoning0. Actual project build_controller + BudgetedController + ApiBudget path also200/JSON/reasoning0, ledger persisted. Active release configs explicitly select Go controller-only scope, not batch labeling/distillation; no automatic provider switch. Math compact labels copied to nonignored configs/ordinary/exp002_assets for normal Git delivery; handoff updated. Prior paid-only blocked statement superseded.


2026-12-30 user final scope correction: public GitHub repository acknowledged (plaintext credential exposure explicitly documented). Baseline/full-framework reproduction may inspect locked upstream source and fix implementation bugs; unresolved bugs or design incompatibility may be skipped per job with preserved evidence/costs, never redesign a method or block independent jobs. Coding and IF exclude unrelated/failed/missing/task-only labels, but 10% quota is anchored to original frozen100k:K10000, rounds3333/3333/3334, not 10% of remaining eligible rows. Added opt-in selection_reference_count with separate reference_N/eligible_N and shortage refusal; UDS receives explicit K when original-pool quota applies. Math and legacy configs retain meanings.
