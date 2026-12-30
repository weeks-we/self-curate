> Latest training/evaluation protocol: [3 epochs, save and evaluate every epoch checkpoint](THREE_EPOCH_PROTOCOL_ZH.md). 18 training branches, 54 epoch checkpoints, 228 benchmark results; all prior 1-epoch/final-only estimates are superseded. Remaining hyperparameters are unapproved.

> Latest TACO split policy: development tasks come from train only, 50 per skill; test is reserved exclusively for final evaluation. Historical test-as-development instructions below are superseded.

> Latest math source: NuminaMath-1.5, hierarchical source/problem_type proportional sample of 50,000. See [current sampling protocol](MATH50K_STRATIFIED_ZH.md). The earlier external20k/enrichment description below is superseded.

> Current update: see [EXP001 update](EXP001_UPDATE_20261120_ZH.md). It supersedes the earlier math pool, random ratios, and development split timing below. Random now includes 30% and 50% (21 branches / 18 SFT / 84 evaluations). Math uses the fixed 20k question pool but needs reference-solution enrichment. Development splits are published AFTER EXP001; they are not independent validation for already exposed EXP001 checkpoints. Hyperparameters remain unapproved.

# 当前决策

2026-11-20，用户授权普通任务迁移，取代旧 SWE 交互轨迹实验配置与交接。

- 模型：Qwen3.5-9B 为主，Qwen3.5-4B、Llama-3.1-8B-Instruct 扩展；关闭 thinking。未引入所谓 Qwen3.5-8B。
- 第一池：TACO、NuminaMath-1.5、Tulu-3 Personas IF；利用真实原生标签，不自动付费 teacher。
- harness：smolagents ToolCallingAgent；RoleRuntime/三个角色协议保留，业务 prompt 单独配置。
- EXP001：三领域，各 initial/full/random5/random10/random20；12 次独立训练，不通过 agent/NICE，不按测试分数选权重。
- EXP002/003/004 各自保留独立阶段边界；未来统一域内比例待确认，不伪造 baseline/控制学习实现。
- HF 当前版本采用 FSDP2 原生参数；LoRA 目标补充 Qwen3.5 线性注意力投影。batch/LR/长度等仅草案，正式启动前确认并实测。
- 工作站联网准备、集群离线计算；正式代码判分要求隔离 CPU 容器。集群 Docker 调用能力尚需核实。
- 数据、权重、缓存、生成结果、私人会议文档不提交 Git；用户自行 commit/push。

已有 M1/P0/P1、operators/signals/inner/outer 通用接口继续保留。旧 SWE 运行代码作为未激活兼容实现暂留，旧配置/方案从当前树清除；备份在忽略的 runs 中，不能作为执行入口。

2026-11-20：取消Random50，统一3epoch；新增原生checkpoint训练曝光/有效输入token/监督token/墙钟计量，8rank求和并绑定恢复。测评单列生成与CPU判分计量；自动输出summary/training_costs/scores_wide/REPORT。NICE重做指导书是忽略的个人交接，使用用户确认Qwen3.5-9B，不修改邻居NICE代码。

2026-11-21：benchmark只测最终epoch3，保存3份训练成本，EXP001为72结果，B短训12结果。官方审计修正IFBench loose主分、Multi-IF逐轮四指标均值、BCB调用完整官方evaluate并使用冻结本地题单。训练保留global32、启用fused AdamW/8对齐/固定global吞吐预检与FSDP2少重分片；真实GPU与容器待服务器验证。

2026-11-21新增用户授权：NICE并入EXP001，20×4/3000/top-bottom1000、两档共享LR、1epoch、42/84/125保存。参考旧NICE r16/alpha32/batch8；通用SFT仍r32/alpha64/global32/3epoch。新增真实HF回放/独立GPU梯度、官方TACO沙箱适配、四分支全链路及环境梯度probe凭据。A执行完整实验，B仅环境/短训和NICE梯度检查。主LR草案1e-5/2e-5统一配置，未批准。

2026-11-21最终配置核查：[当前配置与待填项](CONFIGURATION_AUDIT_20261121_ZH.md)。修正roadmap Random30/NICE、NICE进度协议元数据和配置一致性校验；当前仍为未批准草案，真实容量/镜像/凭据由B/A验收。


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

## 2026-11-22 Baseline subsystem (user-requested reproduction)

User asked for reproducible baselines inside this framework, git-trackable, with
no commit/push by the agent. Ours is untouched: `src/self_curate/baselines/` is a
separate consumer of a frozen pool and of the receipt format.

- Track A (fixed subset): Full, Random-static, Length, Max-NLL (extension),
  Superfiltering, LESS, NICE, AutoSelection-K, Random recipe, ClaudeCode.
- Track B (online): UDS, Random-dynamic, fixed-policy-refresh, frozen-controller.
- Upstream commits pinned in `docs/baselines/upstream.lock.json`; transfers and
  renames in `docs/baselines/deviations.md`; AutoSelection call graph recorded
  with unverified branches left unverified.
- Invariants enforced in code: pool checksum before scoring, pool IDs only,
  exact-K or `infeasible_quota`, ID tie-break, missing resource = refusal,
  synthetic backends refused when `approved`, append-only ledger, `complete.json`
  written last.
- Only CPU arithmetic/state acceptance was run (35/35). No GPU, container, SAE,
  paid API or real benchmark result; no method is `experiment_completed`.

## 2026-11-23 Baseline gap closure

Second pass closed the interface-only and unaccounted items: upstream lock now
pins git blob shas for 27 upstream files; LESS weights use the verified
epoch-average-LR rule with an explicit normalization switch; added canonical
export, evaluation protocol over existing checkers, M0-lineage train job
verification, cold/warm/final cost views, SAE identity validation, agent
workspace materialization, UDS effective-batch and logits capacity preflight;
ledger gained an exclusive writer lock and cache-hit accounting. CPU checks
36->48. Blockers unchanged; no GPU/container/API claim.

## 2026-11-23 Cluster/offline adaptation

User will hand the work to a cluster with poor network. Baselines are now
offline-first: a CPU image and the existing GPU image (both base-digest pinned),
asset preparation with commit-sha + tree hashes, a deployment bundle verified by
hash, an offline guard that refuses network-dependent commands, and
`cluster/` scripts for save/load/select/train with `--network none`. Receipt
costs no longer include wall-clock fields, so replay hashes are stable. CPU
checks 48->53. Image building and multi-node execution remain to be validated on
the executing site.

## 2026-11-23 Full/Random reused

User confirmed Full and Random-static were already run. They are recorded under
`experiment.reused_results` (source EXP001) and excluded from `methods.enabled`;
the matrix marks them `reused` rather than dropping them, and the B-track token
reference points at the existing Random-10% receipt. Code adapters remain for
deliberate reruns only. Baseline rerun scope is now: Base, Length,
Superfiltering, LESS, NICE, UDS, Random-dynamic, AutoSelection-K, Random-recipe
(+ controls), on three models x three domains.

## 2026-11-24 GPU-runnable collectors

Baselines now produce selections on the cluster rather than only consuming
prepared feature files: LESS warmup/Adam-direction features, NICE TACO rollouts
and reward gradients, UDS trainer hook, AutoSelection features without SAE, and a
plan converter that feeds the existing train/evaluate pipeline. Added
`gpu-preflight`, `warmup-less`, `collect-less`, `features`, `make-subpool`,
`make-plan`, and a cluster runbook. CPU checks 53->62. Real GPU/FSDP2 numerics
and wall times remain to be measured on the executing site; no GPU result is
claimed.


## 2026-11-24 当前运行与baseline交付对齐

用户确认EXP001正在服务器运行，保留现场冻结快照和原run；本地模板approved=false不代表服务器未启动。文档入口统一到docs/README.md，baseline当前阻断与交付见baselines/HANDOFF_LOCAL_SERVER_ZH.md。本次修正LESS导入、checkpoint结果键及baseline逐epoch测评声明；不将历史CPU记录作为当前验收。UDS恢复/padding/预算、LESS开发隔离、计划契约和集群启动仍待闭合，不得仅因缺GPU而认定代码已准备完成。

## 2026-11-24 Blocker closure

UDS now persists/restores selector state and response-token budget and uses the
padding mask; LESS uses an isolated dev/warmup/candidate split; make-plan reuses
an approved ordinary trainer config and passed an end-to-end mock execution;
cluster launch delegates to the ordinary backend; Full/Random reuse requires
verified receipts. Remaining work is on-site GPU/FSDP2/vLLM/container acceptance
and the unvalidated AutoSelection controller/SAE and Claude paths.

## 2026-11-24 Review fixes

Fixed the four reviewed issues: question/family-isolated splits (sibling rows
cannot leave dev), the real `ordinary run` entry in cluster scripts, per-rank UDS
selector state, and sample-ID propagation into the UDS selector. Added static and
CPU checks for each. Public code changes (workflow label switch, ordinary UDS
branch/sample_id) are recorded as review-required, not "framework untouched".

## 2026-11-24 UDS chain fixes

GPU mask conversion, compute_loss positional-argument handling, and token-budget
stopping vs epoch publication are fixed. UDS now saves at token-progress
fractions, writes per-rank state, and is evaluated via progress-NN nodes. Public
changes: workflow label switch, training/ordinary UDS branch/sample_id,
parallel_run UDS node branch. CPU checks 72/72.

## 2026-11-25 UDS training-chain closure

UDS checkpoint nodes now survive the backend into evaluation; budget completion is
strict (incomplete_budget, no retirement), stop occurs at accumulation boundaries
with recorded overrun, loss uses selected tokens, and update-batch identity is
enforced. Combination mock covers reached/insufficient plus failure/resume/tamper/
interrupted-cleanup. 81/81 CPU checks; ordinary smoke blocked by missing smolagents.
Public changes in workflow/parallel_run/backend/reporting/ordinary are listed for
review.

## 2026-11-25 Accumulation/all-rank fixes

Fixed the accumulation boundary (sync_gradients/microbatch counter, accum>1 test)
and all-rank state validation (step/budget/spent/identity). Added plan-time UDS
budget/update-batch gates, LESS dev sibling/family checks, and checkpoint content
hashing in the feature cache key. 83/83 CPU checks; ordinary smoke remains blocked
by missing smolagents. No GPU/container claims.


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


## 2026-11-30 ? Ordinary SFT assistant EOS supervision
User authorized correcting ordinary SFT to supervise the template-provided assistant EOS, and a Coding-only Qwen3.5-9B Random5 rerun at LR5e-6/1e-5, three epochs each, all epochs evaluated. Shared M1 payload masks remain payload-only; the training-specific policy is `assistant-payload-and-template-eos-v2`. Native job/cache identities bind the new policy and reject legacy resume. No EOS is appended; exact native EOS offsets are required. Existing EXP001 configs/plans/evidence remain unchanged; the new dedicated driver reads the old selection and uses independent output directories, no retirement. All six checkpoints retained. Handoff: docs/HANDOFF_CODING_EOT_RETRAIN_ZH.md. No new Initial/Math/IF/NICE or 32768 evaluation requested.


## 2026-12-01 EXP001 Qwen3-4B rerun

User confirmed original Qwen3-4B non-thinking full SFT, LR5e-6/1e-5, AdamW weight_decay0.01, global32, complete input8192, seed42 and original per-method epochs including Random5. New explicit configs/sources/handoff preserve legacy profiles. Remove HumanEval+/MATH500/IFEval; add HMMT Feb2026 (MathArena33) and IFScale local single-attempt adaptation, no LCB Pro. All11 Initial before SFT; every epoch evaluated; final native checkpoint retained after verified intermediate cleanup. Ordinary independent single-GPU lanes (micro4 accum8; measured alternative2x16), original simplified NICE warmup/subset geometry preserved. New versioned seals/source-bindings avoid replacing old metadata. IFScale upstream coherence judge/retry is NOT reproduced; official prompt/rules plus deterministic keyword score only, no paid API. Environment is a derived-image recipe, real build/tokenizer/GPU acceptance remains server work. See docs/HANDOFF_EXP001_QWEN3_4B_ZH.md. No experiment/Git mutation executed.


## 2026-12-01 Qwen3-4B audit corrections

User authorized direct fixes after the read-only audit. New rerun defaults now explicitly allocate six domain/LR groups over [1,1,2,2,1,1] GPUs; this is not a measured throughput claim. Global32/epochs/LRs/seed/input cap and benchmark protocol are unchanged. New source registry freezes all eleven benchmark denominators and rejects missing expected counts; Multi-IF validates all three user turns and corresponding constraint structures, saving exclusions. Retain HF CallbackHandler optimizer injection and fail on missing/empty actual groups. NICE adds model/data/config-bound named FP32 Adam state metadata, strict deterministic projection mode (CUDA repeat still pending), phase attempt allocated-GPU-time receipts and final-cumulative-only training cost aggregation. Failed/unknown worker attempts remain evidence; unknown running attempts block rather than fabricate cost. Derived GPU/grader image targets validate their own required modules. Legacy configs/runs untouched. See HANDOFF_EXP001_QWEN3_4B_ZH.md and EXP001_QWEN3_4B_AUDIT_FIXES_ZH.md for interfaces and final CPU evidence.


## 2026-12-01 Qwen3-4B交付收尾

正式EXP001 NICE强制20题×20rollout；warmup数据/config预期hash传到worker使用点并核验。完成态必须匹配完整选集、四分支、12节点和48评测keys及completion计数。成本CSV增加increment/cumulative GPU小时；权威汇总仍只取每分支最终累计。吞吐预检覆盖单/双卡global32。handoff增加明确启动核对及旧NICE不可用新格式直接恢复的边界。未启动真实训练、GPU、容器或API；未提交Git。实际本轮检查记录另附，不继承历史通过结论。


## 2026-12-02 加载阶段资产/依赖补齐

用户要求新模型/benchmark加载时核对全部保留资产和原环境。download继续遍历固定lock全来源，新增HF文件/权重分片完整性检查；脏/缺失/错误revision的旧git资产不覆盖，使用revision独立副本。新增preparation-check CLI发布来源URL/缺项及目标环境模块/Transformers检查，失败exit1；不能替代seal/import/GPU smoke。EvalPlus支持--key mbpp_plus在新目录恢复缺失缓存。handoff新增完整检查、补下载、依赖修复、官方HF入口及离线边界。未实际下载模型/数据，未启动GPU/容器，未提交Git。


## 2026-12-02 最终checkpoint按两LR择优存档

用户确认普通按同领域/方法最后epoch各benchmark主指标等权宏平均保留一个LR；NICE按最后节点high_mean-low_mean最大保留同LR配对，不含诊断。平分较小LR；阶段完整测完后择优清理，所有结果保留，selection/retirement回执先持久化，恢复不重训。最后15普通+2子集权重，warmup独立。新增checkpoint_selection生产模块，旧配置不启用。Initial仍先完成11项。未运行真实GPU/容器，未提交Git；本地实际检查证据另列。

## 2026-12-02 EXP002 local production interfaces

LESS/NICE feature consumption is now v2-only: the manifest must carry the frozen pool and ordered IDs, complete model/tokenizer/template/mask/reduction/precision/optimizer/projection identity, checkpoint content hashes, feature checksums/shape/dtype, dev task identity, and explicit checkpoint weight rule. Formal NICE additionally requires a non-synthetic passed sign-check receipt plus MC=20; pending receipts remain blocked. AutoSelection API calls reserve and settle against one ledger; missing usage/timeout is unknown and blocks further calls, never zero-cost. Candidate SFT reuses the same keyed directory/checkpoint on resume and requires a real training-cost receipt. V0 is the fixed-program/no-refresh variant of the V1 loop; V1 has an `exp002` bundle entry; V3 is an orchestration contract over the existing inner search/outer training adapters with exact best BatchManifest and explicit acceptance. Local CPU/mock evidence only; real API/model/GPU/container acceptance remains server work.


## 2026-12-02 EXP002 API and V3 production decisions

API user input is limited to `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`. AutoSelection defaults to the official OpenAI endpoint and exact `gpt-4o-mini-2024-07-18`; its $10/two-million-input/two-hundred-thousand-output/300-call cap is a project protection cap, not a paper parameter. Claude defaults to exact `claude-sonnet-4-5-20250929`; its $20/one-million-input/one-hundred-thousand-output/50-turn/100-read cap is a project choice, not an original-paper setting. Endpoint/model overrides are explicit; missing keys or unavailable exact models are hard refusals. Cache usage is billed separately and missing usage is unknown, never zero.

Warmup metadata is the producer's checkpoint/LR receipt; collectors do not accept a manually invented equal-weight list. NICE formal selection requires a receipt produced by recomputing gradients, not a user-written `passed` string; the consumer checks features identity, checkpoint hashes, per-checkpoint task files, numeric errors, sign convention and implementation hash. Synthetic receipts remain rejected.

V3 is assembled in source from the existing Lopt/InnerSearch/BackendTrainer/acceptance paths and persists attempts; resume reuses completed attempts and runs only missing ones. The local tiny bundle is explicitly synthetic. Real Lopt clients, validators, GPU training and real model assets remain server work.

## 2026-12-02 Coding baseline short-test scope

User requested selection-only Length/Superfiltering/LESS/NICE, continuous UDS two epochs, two complete AutoSelection candidate evaluations, and bounded Claude selection; no final subset SFT or full EXP001. Added docs/BASELINE_SHORT_TEST_ZH.md and a non-launching preparation entry. Qwen3-4B and pinned local GPT-2 supplement verified existing coding assets. Shared LESS/NICE LoRA warmup is an explicitly common protocol: four real epoch checkpoints, observed LR averages, checkpoint hashes; dev gradients remain method-specific. NICE MC20 is unchanged; generation concurrency defaults to one, uses the target chat template, and retains sampled termination IDs. UDS selected batch and AutoSelection ordinary batch have separate resolved profiles. All short-test checkpoints remain on the executing site. Full/Random reuse is outside this task.

Warmup checkpoint collection reloads the base per adapter; method/cache identities cannot be inferred from a checkpoint name. AutoSelection producer feature wrappers are unpacked with pool and value checksums; the previous key-only features_id is stale. Candidate ordinary configuration is distinct from baseline configuration. Claude zero-evaluation mode uses a bounded file workspace, not an unconnected sample/evaluation broker. Local checks do not assert GPU/API or full paper reproduction.


## 2026-12-02 AutoSelection evaluated artifacts and feature identity

The authority for an AutoSelection selection is the persisted evaluated
materialization, not a re-executed recipe. Materializations bind ordered IDs,
content checksums, pool fingerprint, recipe identity and selection hash; candidate
SFT/dev evaluation/search history/final publication all consume it. Finalization
cannot call the executor, and resume must validate the saved artifact or fail.

The supported AutoSelection feature contract is v2 with native score, MONA
per-task and SAE sparse-vector structures. The adaptation layer owns the explicit
upstream metadata paths; AST action-object branching is a declared migration
approximation, not an upstream-equivalent feature. Formal approved runs require
the versioned manifest and system-held model/tokenizer/template identities; bare
dictionaries are test-only.

Feature requirements are checked per current input row. Missing features block
the operator and are never silently dropped. Short-test preparation verifies the
Qwen3-4B tokenizer/template identity on every pool row; old/mixed/missing pools
must be re-tokenized, while original download assets are reusable.


2026-12-02: User requested lower baseline API limits. AutoSelection max_cost_usd=1 per search; Claude Code max_cost_usd=hard_budget_usd=5 per selection, in both baseline configs. Token/call limits unchanged. No API calls or existing run-ledger changes. Both configs loaded successfully in local validation.


2026-12-02: Claude Code selection now uses the explicit official model ID claude-sonnet-5-5 (Sonnet 5.5), per user request. Standard USD/MTok pricing: input 2, output 10, cache read 0.10, cache write 5m 2.50 / 1h 4 (official Claude pricing). Per-selection cap remains USD 5. No real API invocation; server must verify CLI/model access and record actual model/usage before selection. Existing generated configs/environment overrides require updating.


2026-12-02: Added explicit OpenCode Go short-test transport (DeepSeek V4.1 Flash controller; Claude Code / Haiku 5.5). Only OPENCODE_API_KEY is needed for newly generated short-test configs; formal GPT-4o-mini/Sonnet 5.5 configs unchanged. Authenticated model catalog validates availability/prices before inference; missing metadata blocks. Stable session headers, scoped Claude subprocess auth, token/call/USD caps retained. Go cost estimates are not cash-charge evidence. Localhost HTTP and mocked CLI validation only; no external inference or credentials used. See BASELINE_SHORT_TEST_ZH.md.


2026-12-02: User-authorized live Go connectivity passed: model catalog and tiny DeepSeek/Haiku requests HTTP 200, both OK; usage reported billing_source=go and cost=0. Evidence: runs/go-connectivity-20261202-112440/results.json. Actual responses required conservative catalog multiplier reservation and nested usage.opencode preservation; adapters corrected. No selection/training or Claude CLI run.


## 2026-12-06 EXP002 tri-role evidence contract

The deterministic executor owns sample-flow facts; agents may only query bounded, role-whitelisted tools. Flows bind run/branch/round/attempt, execution/program/context/snapshot, base/reference model, tokenizer/template, budget/quality and final BatchManifest; per-sample metric cells retain their actual model/spec/provenance. Published traces and reports are checksummed and resumed by validation, never by resampling or overwriting evidence.

Lexec returns structured diagnostics and may request recomputation only through an authorized service/budget. Leval investigates validity, denominator/change, output failures, actual exposure, screening path and evidence gaps; it reports hypotheses and unresolved questions and never turns correlation into causality. NICE excluded-sample influence is explicitly not claimed unless computed. Lopt must cite a report before revising a complete ProgramSpec; V0/V1 remain frozen with no round policy or accept/rollback. Every role keeps an independent history and task state; tool catalog and operation manual are versioned. Server V3 preflight refuses missing assets and never falls back to local_tiny.

2026-12-06 final evidence acceptance: role manuals, tool catalog identity, task states, flow/report checksums, dry-run separate identity, and server V3 preflight are now wired; local checks are recorded in runs/evidence-final-checks5.log and runs/evidence-verify-short4.log. Real role clients/models/GPU/API remain site acceptance.


## 2026-12-06 EXP002 server V3, unified manuals, interactive investigation, context budget

Server V3 is split into a non-executing `preflight_server_v3_bundle` and a
`run_server_v3_bundle` that consumes an explicit site factory after preflight.
The site supplies assets and service bindings (backend, trainer, dev evaluator,
role client, refresh, acceptance); the core Lopt -> Lexec -> BatchManifest ->
candidate evaluation -> Leval -> Lopt revision -> outer train/acceptance flow
remains in the project. Missing site/assets are grouped and refused; no
`local_tiny` fallback is selected by the production path. A `test_profile` is
explicit, recorded and synthetic.

Role templates, operation manuals and protocols are composed by one path for
both `default_prompts()` and `load_prompts()`; the system prompt actually sent
contains the manual, and prompt identity includes the manual revision/content
hash. `configs/ordinary/prompts/prompts.lock.json` freezes the files.

Formal V3 investigation uses `LexecSession` inside the real execution loop and
`LevalSession` over bounded role tools. Agents choose tools/observations; code
owns permissions, budgets, state and fact/citation validation. The deterministic
`investigate()` remains a tool/test baseline, not the formal autonomous path.
`LoptEvidenceRunner` consumes a validated report through the Lopt
`inner_revision` task and validates a complete child ProgramSpec, parent,
citations, hypothesis, expected flow change and approved metric. Rule-based
revision is only an explicit test double; strict server policy stops on invalid
evidence revisions. The context packer covers system/manual/protocol, tool
definitions, task state, history and output reserve, reduces in a fixed order,
and re-binds the tokenizer/counter/policy on restore.

Local evidence: `runs/server-v3-harness25.log` exercises the real
SmolSharedRoleClient/ToolCallingAgent over a scripted local HTTP endpoint,
including manual identity, Lexec/Leval tool round trips, evidence revision,
resume and interruption recovery. `runs/tri-role-evidence27.log`,
`runs/v3-evidence19.log`, `runs/server-final-checks4.log` (33/33) and
`runs/server-verify-short4.log` (12/12) are CPU/mock/synthetic only.


## 2026-12-06 request/tool/mode contract

A model request may only be sent after `TokenAccount.check` has counted the
actual messages (including the harness/role/manual/protocol system prompt and
all tool calls/observations), actual tool schemas, the actual `max_tokens`, and
the recorded margin. A real chat tokenizer/template is used when supplied;
otherwise the receipt explicitly says `chars_div_3` and `exact=false`. Output
reserve must equal the client `max_tokens`; a mismatch is refused. Tool results
are bounded at the shared `LiveToolbox` entry and the full result is stored with
a query reference.

One persistent `ToolBudget` ledger covers native ToolCallingAgent calls and
session-driven calls. Quota is reserved before execution, consumed by failures,
shared across node/session/total scopes, replayed by request hash after restart,
and never reset by resume. `final_answer` is recorded separately and does not
consume the data-query quota. `request_recompute` is a side effect with its own
dedupe and service/budget authorization.

Formal server bundles reject any explicit proxy/fixture/local/mock/tiny/synthetic
site declaration. `test_profile=true` is the only path that permits them, and
its preflight/report/run-profile/artifacts are marked synthetic. Formal dev
results must explicitly deny synthetic output; test-profile results must
explicitly declare it. The run profile is persisted and checked on resume, so a
test run cannot be resumed as a formal run.

Evidence: `runs/budget-tools-modes7.log`, `runs/native-tool-budget6.log`,
`runs/context-harness4.log`, `runs/server-budget8.log`,
`runs/final-budget4.log` (34/34), `runs/verify-budget4.log` (13/13). CPU/mock/
synthetic only; no real model/GPU/API/container.


2026-12-07: Fixed UDS _save_checkpoint override to match the pinned Trainer two-argument API (model, trial). Parent checkpoint save completes before per-rank selector state publication. CPU explicit-stub contract check runs/check_uds_save_signature.py passed, including internal save TypeError propagation without retry or state publication; check_uds_geometry.py and git diff --check passed. Local base interpreter lacks transformers; real HF checkpoint serialization and multi-rank FSDP2 restore remain server acceptance.



## 2026-12-07 side-effect operation identity and count exactness

Side-effect tools carry a stable operation ID generated at first reservation and
persisted with the normalized request/hash/scope/identity. Recovery queries the
service receipt before any retry: completed records are verified and replayed;
running records stay on the same operation; only service-confirmed
`not_executed` may resubmit the same ID; unknown, failed-confirmed and legacy
records without an ID are blocked, not regenerated. New authorization requires
`new_operation=True`. Failed-before-execution, failed-confirmed and unknown are
distinct ledger states; consumed quota and recompute authorization survive
resume. Legacy callables without query/idempotency are allowed one new
submission and are blocked on uncertainty.

Token accounting records method, value and exactness separately for messages,
tool schemas and protocol overhead. Chat-template success can make messages
exact, but char-estimated tool schemas keep overall `exact=false`. Tokenizer
failure is controlled by explicit `fallback=error|estimate`; fallback receipts
carry a sanitized reason and `fallback_used=true`. Restore keeps the same
strategy and identity.

Evidence: `runs/side-effect-recovery9.log`, `runs/budget-tools-modes10.log`,
`runs/native-side-effect-final.log`, `runs/context-side-effect-final.log`,
`runs/server-side-effect-final.log`, `runs/final-side-effect3.log` (35/35).


## 2026-12-10 EXP003 independent next-experiment profile

Added independent `exp003_*` configs and `preparation/subpool.py`; old
EXP001/EXP002 configs and receipts are unchanged. Sub-pool preparation uses
pinned source revisions, streaming input, stable question/content/family identity,
benchmark isolation, deterministic dev holdout/largest-remainder sampling,
three-tokenizer common 8192 admission, atomic publication and resume identity.
The new profile is `approved=false`; formal dev size remains pending.

Framework-internal NICE is implemented as an estimator over the exact
BatchManifest (`experiments/ordinary/framework_nice.py`), reusing fixed 20
tasks/20 rollouts, SUM/20 target, MEAN candidate, read-only named Adam,
CountSketch8192 and per-sample max. It does not create candidate pools,
High/Low groups, warmup, extra LRs or optimizer steps. Missing scoring
checkpoint/Adam is an explicit preflight block. The separate Llama old-Coding
NICE control remains `exp003_llama_coding_nice_control.json` and is not the
framework-internal NICE protocol.

V3 now carries per-attempt next programs from the latest Leval report, records
the best attempt's exact program hash, executes round_policy before evidence
revision, and uses an explicit acceptance wrapper that synchronizes accepted
model identities. Engineering smoke defaults to `inner_mode=nice` and
`accept_completed` only in its own profile; research acceptance remains
unchanged.


## 2026-12-11 DS review repair

Framework-internal NICE target is reward-weighted raw SUM-NLL / fixed 20; only
the candidate direction receives the read-only named Adam transform. All-zero
targets are explicitly non-comparable. NICE is an inner ValidationProvider,
and dev evaluations cannot replace the NICE rank. Real named-Adam receipts use
nice_optimizer.verify; synthetic CPU assets are marked as such.

Supervision policy last_assistant_only_v1 is versioned and uses
TokenizedConversation.message_spans. Sub-pool families are multi-valued,
isolated across train/dev/benchmark, and include complete IF history context.
Publication binds request identity, input SHAs, seed/dev policy and all output
checksums; resume rejects any change/tamper. These repairs are local only;
real data/model/Adam/grader assets remain external.

## 2026-12-11 named Adam, stages, and isolation receipts

Framework NICE accepts the canonical named Adam state from the shared
nice_optimizer verifier; named parameters are flattened in sorted-name order
for the target/candidate vectors and the before/after byte/array comparison.
The receipt must bind file SHA, model identity, named shape/dtype, coordinates
and step; synthetic assets stay explicitly marked.

V3 round recovery is a four-stage durable state machine. A saved evaluation
decision is reused, so a crash before commit cannot repeat training,
development evaluation, exposure accounting or billing. EXP003 plan
consumption is mock-only until real branch assets and a server backend are
bound; the mock receipt is always synthetic. Sub-pool publication binds the
benchmark and isolation question/family SHAs in addition to input SHAs.

## 2026-12-11 initial program and focused inner context

The initial Lopt program is generated once through the initial_program task
and validated as a complete parent_id=null ProgramSpec; an executor-written
program is only a fallback for explicit local tests. Development reports must
provide real per-skill denominators; an overall value is never copied to every
skill. Inner selection consumes the refresh result's focused context rather
than rebuilding an unfiltered static view. Real accepted-model round reports
remain the executing site's responsibility and are not replaced by the last
inner surrogate.

## 2026-12-11 U1-U6 and LoRA startup decisions

Named Adam coordinates are explicit ordered parameter lists; 2-D Linear and
LoRA A/B moments flatten only after receipt shape/order/step validation. NICE
batch rank stays the sample-max mean; domain skill values are explanatory
zero-weight fields, and missing skill coverage is an explicit failure. The
framework LoRA profile is engineering-only: base frozen, r8/alpha16, micro1,
world1, adapter-only optimizer state and ModelRef parameterization=lora.
EvalPlus MBPP+ raw rows are referenced by pinned cache path/SHA/index; the
native tests are not rewritten or reduced.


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

Generator and site share one required-field validation and normalize role
endpoint/model/family/identity fields. LoRA algorithm settings are separated
from orchestration keys; Qwen3-4B causal-LM modules replace the Qwen3.5
multimodal language path for this profile. Base fingerprint and adapter hash
remain distinct. NICE main rank is the batch surrogate with zero-weight
explanatory skills allowed to be missing. Old Tulu IF engineering admission
may explicitly use one real tokenizer; no char-test fallback. First matching
LoRA named Adam remains an asset decision, not a silent warmup.

## 2026-12-11 Framework smoke profile isolation

Framework smoke receipts are scoped to a restricted single-GPU LoRA backend
profile and cannot authorize ordinary full/FSDP execution. Composite model
identity is always derived from canonical ModelRef; base bytes and adapter hash
are separate. Scoring assets persist a receipt JSON and bind manifest identity,
named-state SHA, coordinates, order and step; callers must supply the expected
composite reference. Initial program/report state is durable, not a runtime
boolean.


## 2026-12-12 Skill-conditioned framework protocol

New profile values: LoRA M=1, full M=4; 2048/8192 training input; 3 rounds and 5
inner attempts; one round_policy then one round initial_program (parent_id=null)
per outer round; only the current round's structured history enters prompts.
NICE aggregation is skill_conditioned_v1: per-skill sample-max mean, then
equal-weight macro over the frozen policy skills; missing/all-zero skills and
out-of-policy samples are explicit failures, never zero-filled. The 10% quota
K=floor(0.10*N), [q,q,K-2q] is frozen from the real pool; production never keeps
[2,2,2]. Cache identity includes model, M, task list, skills, Adam, reward and
checker. The legacy one-program-per-run and M=2/M=20 values are historical only.


## 2026-12-12 Framework stage cards/artifacts/history

Production V3 now injects short stage cards instead of whole-role manuals:
round_policy, initial_program, four Lexec stages, five Leval stages,
after-training and HISTORY_RECORD. Artifacts are ref-addressed with stable
IDs, SHA, scope and role grants; all large reads are paginated with bound
cursors and never string-truncated. NICE raw/distribution artifacts are
published before Leval. Stage history is per role and per outer round; facts
are code-owned, explanations are model-filled, cross-round history is excluded.
subset_lower_tail_v1 is implemented but approved=false and separate from the
legacy skill macro objective.


## 2026-12-12 External API proxy audit

Added an explicit `external_proxy_test` engineering profile: real API role
calls through the existing Smol/V3 workflow, with synthetic training, NICE and
dev services. It never masquerades as Qwen/Llama/Mistral target weights and does
not relax formal identity gates. The live audit fixed stage-system injection,
interactive Leval/Tool schema mismatch, sample_path structure, round_best,
round_history role/round binding, cursor paging and length/operator catalogs.
The paid run was stopped when local agent token usage exceeded the provisional
input cap; provider cost/usage beyond the probe is unknown, not zero.


## 2026-12-12 API usage accounting correction

The 8,636,390 figure is the sum of reported prompt tokens over 998 model steps,
not 181?48k and not a provider invoice. The 181 role sessions expanded to 998
usage-bearing steps and 1,244 tool calls; 197 serialized steps lack usage and
are unknown. Median step input is 7,626 tokens, max 26,328. The overhead is the
agent loop resending system/task card/work/history/tool observations, not a
duplicated ledger sum. A shared persistent ApiBudget now reserves input+maximum
output before each HTTP call and settles provider usage afterwards; missing
usage blocks further spending.


## 2026-12-12 Lopt guide/NICE feedback repair

NICE validation now exposes explicit unique task counts, per-task M, expected
and actual total rollouts, normalization divisor, reward/direction/missing
counts and a field guide; training exposure returns not_applicable before outer
training rather than an empty ok row. metric_score_profile summarizes only
selected evaluated samples by skill with denominators, tail/negative rates and
change versus the round best. ProblemTracker adds persisted replay, two-attempt
exhaustion for unavailable results, per-problem/stage logical limits and
schema-field rejection so changing detail/include cannot bypass a loop limit.
The Lopt revision card now explicitly permits record allocation/ranges/optional
filter disablement while keeping main skills, total quota, hard input limit and
scoring protocol fixed.


## 2026-12-12 API usage extractor and blocked propagation

For smolagents 1.26.0, OpenAI usage lives in ChatMessage.token_usage and
ChatMessage.raw.usage, not response.usage. The adapter now extracts both,
records usage_source/response_id, keeps unknown token/cost null, and reserves
against the full message+tool-schema payload before HTTP. Budget refusal is a
separate blocked_budget/blocked_usage_unresolved outcome that persists state and
does not enter JSON repair, model retry or inner program diagnosis.


## 2026-12-12 Verified closeout budget/stage repair

smolagents 1.26.0 usage is extracted from ChatMessage.raw/provider usage then
ChatMessage.token_usage; unknown token/cost are null and idempotent settlement
prevents double charging. Full HTTP messages and tool schemas are reserved
before send. Budget refusal now persists blocked_budget/blocked_usage_unresolved
and does not consume inner selection attempts. Leval has explicit persisted stage
completion and stable global observation indices; ProblemTracker charges logical
quota before replay.


## 2026-12-12 Verified local closeout

Leval now has explicit stage completion and a >8 observation citation test
proving the ninth request is cited with its original index/params. The server
runtime calls an after_training Leval stage after synthetic outer training and
persists a marked synthetic report. V3 records best_verification: maximum valid
score, saved manifest batch, and trainer-consumed order must agree. No paid API
call was made; the old unknown call remains under user-confirmed reconciliation.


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

Stage calls use structured current-round work and indexed observations without replaying raw request history. Preserve full audit evidence separately. The dev_summary_v5 review compares skill outcomes, denominators, task flips and failures. Only explicit paged exposure reads return training IDs.

## 2026-12-13 上下文预检和超限处理

每次阶段组装看角色输出目录 events.jsonl 中的 context_pack。每次 HTTP 前（含工具返回后）按 request_id 对照子目录 events.jsonl 和 context/*.jsonl、各尝试的 context-exec.jsonl、context-search.jsonl。先查 initial_total、total_tokens、context_limit、output_reserve、margin_tokens、trimmed、exact。相同 call_id 的多行是同一请求的逐次试装，不能按行计费。dispatch 表示开始调用，response 表示已收到响应，transport_error 时不能推断服务端未执行，blocked_before_http 表示没有发送。估算值与 provider_input_tokens 分开汇报。

保留任务、硬约束、当前程序、最新结果、核心评测和证据索引。空间不足时优先移除通用说明、节点预览、旧轮内历史细节、可重新查询的旧明细，必要时移除已完整结束的较早只读工具交互。历史与证据原件独立保存。核心信息仍放不下时保留失败记录，检查窗口、模板及工具返回大小，不允许截断训练数据或降低配额。

## 2026-12-13 IF 框架标签和外层 batch

framework_if_pool 按旧 IF 发布的 ID、内容 SHA 和原生技能重建 29,960 条记录，压缩映射不包含问答或历史长度。具体长度按模型重算。框架 LoRA 1 卡与 Full 4/8 卡均为 global 32，micro 1，累积分别 32/8/4，筛选配额独立。普通实验一配置保持原值。CPU 核验标签索引及 training_spec，真实数据重建和多卡执行待现场验收。

## 2026-12-13 独立框架手册和全参卡数

exp003_six_run plan --full-gpus 4 或 8 固定单个全参作业的 world size 和 global 32。双四卡用各自独立的计划、目录、GPU 和服务。已有计划不得覆盖。CPU 测试覆盖 9 个模型与拓扑组合及错配拒绝，新实验一当前源码的 102 分支 mock 矩阵验证通过。并行吞吐及现场服务仍待 GPU 验证。


## 2026-12-14 EXP002 four ablations

Added `exp002-ablation-plan-v1` with only v0/v1/v3_no_trace/v3. All variants use
the same V3 bundle/runtime; variant selects frozen P0 and single execution for
v0/v1, no NICE, and v0 skips refresh while v1 refreshes rounds 2/3. Search
variants keep 5 attempts and NICE. v3_no_trace keeps backend flow/audit but
removes trace tools and the trace Leval stage. Best verification records
maximum valid score, saved batch, and consumed training order. No V2/baseline/
EXP001 changes.


## 2026-12-14 EXP002 ablation repair: shared init, fixed execution, no-trace

The four ablations now consume one shared M0/S0/P0 package per model/profile.
`ablation_shared` publishes under an exclusive lock, writes to a temporary
directory, atomically renames it, writes a completion marker and binds the
manifest to M0 content fingerprint, S0 snapshot/records hash, P0 program/policy
hash, dev identity, pool hashes, seed and logical identity. Existing packages
are validated and reused, never regenerated; tampered, incomplete or locked
packages are rejected. Bundles carry the consumer block and preflight rejects a
variant/model/profile/manifest mismatch before the first training step.

Fixed groups use an explicit `fixed_execution` path: no Lopt revision, no role
team, no NICE, no candidate validator, no Lexec/Leval. The frozen program is
materialized deterministically once per round; `selection_rule=fixed_program`
and `best_score=null`. v0 pins M0/S0 and never invokes the refresh service; v1
refreshes rounds 2/3 and records per-sample `s0/refreshed` metric versions,
retaining unrefreshed samples (refresh is not a whitelist).

Leval success is now one strict predicate: valid structure, actual success
status, reference identity, required evidence fields; unavailable,
not_applicable, empty and failed envelopes never advance. `sample_path` is the
only trace-completing tool; `representative_samples` only locates an ID.
`stage_completion` is derived from real observations and recomputed before
hashing. Legacy no-scoring investigations remain explicit. No-trace tool
whitelists remove path/node/sample/exposure/history/round-best tools from all
roles, after-training facts are aggregate-only, and history/recovery keep only
the training-order hash. Fault injection covers training-step, training-end,
pre-dev, pre-commit, two-round restart, policy and NICE interruptions.


## 2026-12-14 EXP002 ablation shared first round

For ablation bundles with a shared package, round 1 of v3 and v3_no_trace uses
the shared P0 program and S0 context before any Lopt replanning; v0 stays on
S0 for all rounds and v1 refreshes only rounds 2/3. This makes the four groups'
first ordered batch identical per model while preserving the existing
three-policy/three-program composition path for non-shared Full/LoRA runs.


## 2026-12-14 EXP002 Lopt revision and no-trace projection decisions

The Lopt evidence revision is a production call, not a fallback: unexpected
exceptions propagate, and only a validated model `no_change` may reuse the
parent program. The next inner attempt must consume the validated revision
hash; fixed groups execute zero revisions. No-trace projection is enforced at
the work object, task card, tool whitelist, native result and recovery
surfaces, while aggregate round feedback remains. Shared initialization binds
the complete request identity, and v1 metric provenance is per metric and
retains previous model sources rather than a scalar current/s0 label.


## 2026-12-15 EXP002 snapshot and no-trace projection decisions

NICE distribution role envelopes are aggregate-only in both cached and
recomputed paths; raw sample rows remain audit-only and are reached in full
mode only through the trace stage and real `sample_path`. The selection context
for ablation bundles is built by validating and wrapping a full-pool
`SnapshotView`; v0 stays on S0, v1/v3 merge only successfully refreshed records
into the prior snapshot, and quality exclusion happens after snapshot
validation. Shared P0 can be published from the existing Lopt policy record,
with policy focus and program focus recorded separately. Benchmark summary
receipts must bind model/data/benchmark/protocol/hash/completion; absence is
reported as missing, never replaced by dev.


## 2026-12-15 EXP002 F snapshot handoff and CLI bootstrap

The runner-created `MetricSnapshot` is the single authority for each round's
selection context; it is passed explicitly through `refresh.snapshot` and
validated full-pool `SnapshotView` before eligibility filtering. S0 frozen
snapshots may use model-mismatch allowance only because they are separately
bound by the shared M0/S0 manifest; refreshed snapshots require the current
model identity. `shared-init` can be driven end-to-end from the CLI using a
bootstrap bundle/site, with base request identity cache/lock before Lopt runs
and separate Lopt policy focus versus frozen program focus. Twenty fault
scenarios and a structural Full/ablation V3 comparison are part of local
acceptance; real GPU/site assets remain server work.


## 2026-12-15 EXP002 G identity, equivalence, and fault semantics

Shared initialization request identity binds actual M0 bytes, tokenizer and
prompt/template contents, dev/train rows, protocol, effective tool versions,
role model identity and bootstrap semantics; output directories and credentials
are excluded/non-stored.  The bootstrap runtime must prove the same M0, pool,
skills, seed, dev task list and initial-dev receipt before Lopt P0 is returned.
Formal shared-init forbids direct --program and test-profile bootstrap and
checks approvals before calling services.  The synthetic tiny S0 scorer uses
the same bfloat16 precision as the tiny site so Full-vs-ablation numeric
comparison isolates algorithm/selection behavior; the observed remaining
differences are provenance aliases (snapshot/live source, policy/context
selection identity, focus_source label) with zero numeric/selection/model
differences.  Fault after NICE is injected at the persisted-attempt boundary so
new-process resume does not recompute a selection flow with new random evidence
paths; raw snapshot/batch IDs bind random evidence paths while semantic
snapshot hashes, selections, models, costs and checkpoints are compared against
continuous baselines.  Real GPU/model/tokenizer/checker/Adam/grader/site
approval remain server-only validation.


## 2026-12-15 GIP+SC baseline and G2/G3 review decisions

GIP+SC is a single added static Track-A baseline using paper Algorithm 1 Eq.9/?5.1
with SC n=1 lambda=1; production uses residual r=sum X and full-chunk global max
argmax |X@r| with canonical ID tie and exact K, never N?N Gram or top-score sort
or clipping. Fixed target-independent text adapters and masked mean ModernBERT
vectors are separately identified; math answer is excluded by default (explicit
optional scheme includes it); multi-turn IF preserves all allowed history once.
Vector cache binds canonical pool/input/encoder content fingerprints/shard hashes
and excludes K/target model; selector recomputes expected identity from actual
PoolView/config, formal refuses synthetic, sharded atomic resume/cache hit avoids
encoder load and greedy recompute. One immutable selection artifact is consumed
by three target models via existing selection_job/verify_training_job plus
per-target encode_example trainability/length/supervision checks; render-only
pool differences use canonical identity without weakening generic pool checks.
G2 targeted review found the real focus-view shrink (Full 84 vs shared 180) and
fixed it minimally by building the same mixed full-pool snapshot for non-shared
V3 search rounds while keeping refresh set (focus) distinct from legal candidate
set; non-SkillSelect NLL/cross-skill regression now matches. G3 added the real
NICE-result-written attempt-uncommitted crash window with hash-bound pending
recovery before commit; prior 24-cell AFTER_NICE matrix remains. Real
ModernBERT weights/tokenizer/graders/GPU assets remain server-only.

## 2026-12-16 GIP+SC production review decisions

GIP+SC math remains paper Algorithm 1/Eq.9/§5.1 lambda=1: row-sum residual
initialization, full global chunk scan |X@r|, canonical ID tie, exact K, never
N×N Gram allocation or static top-score ranking. Production review added:
- NICE normal-path persistence for every valid NICE attempt (fault env only
  interrupts, never gates), operation/publication journal before Leval/Lopt,
  full hashed evidence/role/ledger/pending validation, preserve operation/
  publication and per-attempt commit receipts; non-NICE excluded.
- Explicit synthetic boolean derived from encoder lock/vector manifest/
  vector_identity/encoder/complete and propagated through selection identity,
  public receipt, outer complete, selection metadata, cache hit, consumer and
  training plans/jobs; missing/conflicting markers and formal synthetic refused.
- Control-side frozen selection_binding/receipt/plan pins identity hash, ordered
  and set ID hashes, method/K, domain/canonical pool, vector identity/manifest,
  algorithm/lambda/tie-break/numeric policy, profile and synthetic. Consumers
  never self-verify from the checked artifact; swapped K/lambda, reordered
  self-consistent hashes, non-GIP, wrong model and missing trusted input refuse.
- Target tokenizer_sha256 is a real composite of tokenizer content files/backend
  serialization, chat template/renderer identity, special tokens/ids, supervision
  policy/version and max_length, bound to target model assets; per-model
  encode_example checks cover system/user/history masks, final assistant EOS
  and overlength refusal. New gip-target-job/gip-target-jobs CLI supports
  trusted receipt/plan, serial/parallel independent jobs and preflight-only.
- Selection publication order steps -> selection artifact -> outer complete under
  a cross-process lock; cache hits validate complete/selection/steps/receipt
  file sets/checksums/interrefs and config/pool/vector expected identity;
  modified/truncated/legacy half-complete caches refuse; partial finalize without
  outer complete preserves complete hash with zero greedy recomputation.
- K=3/32/128 resident-vector timing separates initialization, scan, encoding and
  file I/O; K=10000 is slope extrapolation only (measured=false).

## 2026-12-16 GIP+SC training gate and V1 mixed snapshot decisions

GIP+SC math is unchanged (paper Algorithm 1/Eq.9/?5.1, lambda=1, full-chunk
global scan |X@r|, canonical ID tie, no N?N Gram). The production gap was at
selection-to-training admission: public verify_training_job previously returned
selected IDs for old GIP jobs even after target verification/synthetic fields
were altered and returned None when selection_artifact was deleted. The fix
splits base selection validation from final training admission and introduces
gip_sc/training_gate.py as the single final gate used by public verify_training_job,
training.build_job/verify_job, serial/parallel ordinary workflow before trainer and
before reuse/retired receipts, and the direct training entry before any model/GPU
access. GIP identity comes from the frozen plan's method/job records (including
plan-level gip_jobs/gip_targets markers), not mutable job self-reporting; deleting
method/binding/artifact/target verification cannot fall through to an ordinary
branch, while native artifact-free ordinary jobs retain their old path.

Every final check independently rebuilds expectations from the frozen plan,
trusted receipt binding/identity and actual site assets: plan/config hash, target
model and tokenizer paths/content, template, max_length, supervision policy,
pool and target_pool_path, materialized data file SHA and ordered content, K/ids,
identity/binding, verification_hash, training anchor and plan anchor, synthetic
and formal markers at every layer, and backend asset fingerprints. Missing,
conflicting, swapped, self-consistent re-signed data/artifact or formal-synthetic
chains are rejected. GIP-only cross-render handling validates canonical pool
identity and per-ID canonical content/order; all other methods keep strict
pool.fingerprint comparison and never silently replace overlong rows.
integration.build_plan requires explicit target_specs (model_path/tokenizer_path)
and produces verified jobs plus plan anchors; training.build_job materializes the
actual selected rows to sibling *-gip-training-data.jsonl. Strict per-row
supervision now reuses build_expected_example/validate_encoded_example from the
production template/collator logic, checking labels/input_ids at the final
assistant end position and allowed EOS/tail padding, rejecting body EOS, missing
tail marker, wrong role/history supervision, last-only historical assistants and
empty answers; explicit preflight max_length/policy cannot diverge from training.

V1 mixed metric snapshots: rounds 2/3 now build and persist per-sample/per-metric
MetricSnapshot mapping over the full locked pool (refreshed records use the
current accepted model; unrefreshed records retain prior M0/M1 cells; V0 stays
S0). snapshot_history records [1] for V0 and [1,2,3] for refreshing variants;
metric_versions is projected from the persisted snapshot cells rather than signal
tuple ordering. _RefreshView.focused_context returns the full-pool SnapshotView
when a MetricSnapshot is attached, so refresh eligibility never shrinks the P0
legal pool; recovery after round 2 and after round-3 snapshot persistence inherits
unrefreshed cells, and both busy resume and completed-state shortcuts validate
snapshot history/hash/round continuity/S0 equality, rejecting tampered, missing
or old truncated states even when complete=true.
V3 candidate_sft inner_factory also initializes NICE report/distribution defaults
so local three-skill refresh probes execute. Real ModernBERT weights/tokenizer/
40-hex freeze, GPU FSDP2 SFT, official checker/Adam/grader/benchmarks and site
approval remain server-only; K=10000 remains measured=false slope estimate.

## 2026-12-16 EXP002 formal ablation/baseline preparation

Formal EXP002 scope is owned by the single opt-in config
`configs/ordinary/exp002_formal.json` (schema `ordinary-exp002-formal-v1`)
and the new local-CPU-safe coordinator `experiments/ordinary/exp002_formal.py`.
Historical EXP001/EXP002/EXP003 entries remain unchanged.  User decisions
`datasets`, `selection_fraction`, `subset_epochs`, and `approved` are explicit
null/false placeholders: preview/inventory work with them, formal plan and
execution reject them with the missing field list and never inherit IF/Coding/10%
/short-test/default test pools.  Fractions require an explicit unit/object (also
accepting bare exact fraction strings/numbers inside (0,1]) and are parsed with
Decimal, computing K=floor(N*fraction), q=K//3, quotas=[q,q,K-2q]; K<3 rejects.
Datasets are registered individually with reserved source_revision/split/
pool_receipt/label_mapping/dev/checker/benchmark interfaces, per-pool pool or
pool_by_model overrides, and per-pool fraction overrides.  The denominator uses
the frozen training pool after dev/final-test/quality/common-training exclusions;
same-pool models share legal ID/content/order identity, while different pools are
kept separate and differences reported.  Missing model metadata/pools appear as
explicit blocked matrix entries instead of silent omission.

Models reuse the latest experiment-one three checkpoints/revisions/templates/
parsers; `llama31_8b` normalizes to `llama8b` at the boundary with weight
identity checks required in server bindings.  The formal training contract copies
full-parameter/FP32-master/BF16-forward/global32/max8192/seed42/WD0.01/warmup0.03/
cosine/Adam0.9/0.999/eps1e-8/clip1 and native-tail assistant supervision from
experiment one, and emits a diff table.  `subset_epochs` is an explicit pending
user choice: 1 gives framework 3 rounds x 1 epoch/round and static K x 1 epoch; 2
changes both to 2 epochs per round / static K x 2; both are never auto-run.
Framework rounds keep fresh optimizer/scheduler/warmup per round and retained tail
batches; UDS/warmup/candidate-SFT protocols are separate.  Initial eval jobs dedupe
by model+benchmark+protocol and schedule only missing supplements; experiment-one
reuse receipts are strictly checked or marked missing/non_comparable; Random
supplements are optional plans never auto-launched.  Base references Initial and
Ours references V3; no duplicate Initial/Ours jobs.

The plan expands one model x four variants and eight baseline methods (per LR),
three models x two LRs with shared counts and isolated directories, flexible 4/8
GPU topology options, shared selection keys/scopes, one shared ablation package
per model/dataset/pool/seed reused across variants/LRs, shared LESS/NICE warmup
and candidate-gradient resource entries with full identity requirements, explicit
per-method readiness/blockers (superfiltering/LESS/NICE/GIP/AutoSelection/Claude)
and external-service config/budget/env-name lists without calls or secrets.  The
result table keeps missing values explicit and distinguishes prepared/blocked/
synthetic-verified/formal-not-run states.  Existing exp002_ablation and baseline
select/trainer paths are reused; formal static execution consumes the frozen ordered
manifest without LR re-selection, GIP must pass the existing GIP training gate,
ablation delegates to exp002_ablation/V3Runner/ServerV3BundleRuntime, and GPU/
branch leases use existing server primitives.  Sync server handoff is
`docs/HANDOFF_EXP002_FORMAL_ZH.md` (preparation version).  Real datasets/fractions,
epoch choice, approval, model/tokenizer/ModernBERT/GPT-2/warmup/gradient/Adam/
grader assets, GPU/FSDP2/vLLM service validation, and external API capability
checks remain user/server items; no formal experiment was started.
## 2026-12-16 EXP002 formal execution-chain fix

`exp002_formal` now consumes frozen per-job ablation bundles (isolated by
dataset/pool/model/variant/LR/plan identity); bundle/shared/legal-pool/quota/
training/topology/device validation rejects swaps, missing bundles and mismatches
before any trainer call. Synthetic V0/V1/V3 acceptance runs through the actual
CPU trainer contract with frozen epochs/LR/global32/supervision/quota exposure;
formal runtime still delegates to existing `exp002_ablation` and checks
v3-state/snapshot history/final checkpoint fingerprint before final evaluation.

Formal Initial receipts are independent (`execute-initial`), bind plan/protocol/
model/result hashes and sampling components, and are gated before any selection
or trainer in `execute`. Reuse/completed receipts are not re-evaluated; missing/
expired/tampered/formal-synthetic negatives return failed with zero trainer or
evaluator calls. Final benchmarks always use existing `sampling_metrics.evaluate`
(independent greedy + repeated sampling where configured); failure leaves state
as training-complete/evaluation-incomplete and resume fills only missing
benchmarks. Branch receipts record final model identity/path and keep final data
invisible to roles. `execute` publishes unique per-invocation result files under
`runs/execution-results/` and never a shared overwritten `execution-summary.json`;
`summarize` rebuilds per-benchmark Initial/Final/delta, split training/evaluation
states, cost with explicit missing and comparability from on-disk receipts.

Baseline selection consumes the frozen legal subpool, uses a blocking lock so a
shared `selection_key` is selected once across concurrent LRs, validates receipt
hash/order/IDs/pool before training, and rejects raw-pool binding. GIP has a
dedicated dispatch through existing selection artifact, `baselines.training.build_job`,
`enforce_plan_job_gate`, `verify_training_job`, and common trainer/evaluation;
the generic static executor still refuses bypass. AutoSelection/Claude/LESS/NICE
never treat boolean `assets=true` as resources: missing features/vector manifests
or dedicated CLI/broker assets block explicitly, while a completed identity-matched
immutable selection can be imported. UDS carries online `uds` parameters into
training. Datasets/fraction/subset_epochs/approval and all real server assets
remain pending; local evidence is synthetic only.
## 2026-12-16 EXP002 final dispatch targeted fixes

Formal ablation dispatch never chooses a synthetic/manual-selection branch by
state presence; both formal and synthetic CPU integration call existing
`exp002_ablation.execute` (V3Runner/ServerV3BundleRuntime, roles, NICE). Formal
tasks forbid the mock backend. After training, the last model is recovered from
verified `v3-state`/round stages/cost receipts and `round-<N>/full` checkpoint
fingerprint with all `ServerBackend.evaluate` fields; recovery after Final
failure skips V3/NICE/role/training work and only fills missing benchmark
components; corrupt checkpoints are rejected before evaluation. GIP cold-start
selection keeps publication locking solely inside existing GIP CLI
(`_selection_process_lock`); formal entry waits/cache-hits/validates the
complete marker instead of holding a reentrant outer lock, while other methods
retain their outer exclusive lock and validate only inside it. Non-default
selection fraction/LR/epochs flow through the frozen bundle into the tiny
framework adapter used only for local tests; old evidence is untouched.
## 2026-12-17 EXP002 final checkpoint/cost compatibility

Formal ablation Final consumption now resolves checkpoints and per-round costs
from verified committed `v3-state`/`v3-stage.trained` production records:
`round-N/training/checkpoint-<step>` is taken exactly from
`trained.model_ref.base_path`, verified under its authorized round directory,
paired with `training-cost.json` under that checkpoint, batch manifest
hash/order, cost SHA against stage/v3-state, and base/parent/current identity
chain. The real production model fields are preserved unchanged and verified
through existing `ServerBackend.verify_model`; production identity is never
replaced by checkpoint_fingerprint or an initial ModelRef digest. An explicitly
defined `weights_hash` is handled separately from the composite identity
(base identities vs actual checkpoint fingerprint). The prior tiny synthetic
layout remains supported only for explicit synthetic plans; production layout
has no guessed directories, checkpoint scans, or copied files. Initial Final,
missing-benchmark recovery and completed reuse all call the same resolver.

## 2026-12-18 EXP003 framework LoRA lab24 single-GPU profile

Added the explicit opt-in `exp003_framework_lora_lab24.json`
(`profile=framework_lora_lab24`, six-run key `lora_lab24`) while preserving the
existing 48GB LoRA and full-parameter entries and the default six-entry plan.
It keeps Qwen3-4B original revision, BF16 frozen base with PEFT r8/alpha16,
micro1×accum32 global32, training max_length 2048, explicit gradient
checkpointing, all three roles/NICE M=1/32K agent context/10% quota/20 per-skill
dev and the three IF benchmarks; quantization, shortened contexts, M changes,
fixtures and skipped scoring are rejected. Bundles propagate `serving` and
`low_memory` settings from the config.

The new `framework_lab24` runtime validates one explicit GPU UUID, BF16 model
config/no quantization, free/total NVML memory, port availability, 32K serving
capacity and longest request plus output reserve. It owns one vLLM service,
passes `max_num_seqs=1`, configurable utilization and `max_model_len=32768` to
the actual role/dev service, serializes role/dev/refresh/NICE/train stages,
releases only the job's owned service and records NVML peaks/process/release
receipts. Runtime service switching validates the adapter fingerprint after
reload; PeftModelStore can reload trainer-registered adapters through a shared
refresh store; LoRA engineering acceptance preserves adapter identity instead
of rewriting it as full. Failures report failed stage, observed memory/process
state and allowed adjustments without truncating context or changing M.
Startup helper, probe script and server handoff are in
`scripts/ordinary/framework_lora_lab24.sh`,
`scripts/ordinary/framework_lora_lab24_probe.py` and
`docs/HANDOFF_FRAMEWORK_LORA_LAB24_ZH.md`; real 24GB fit, real vLLM/NICE assets
and server dependency resolution remain server-only validation.

## 2026-12-18 framework short-test observability output

Added output-only `observability.py` and hooks for the existing framework short
test without changing selection, scoring, training, recovery or cost logic.
Startup reports model/profile/GPU/data count/total and three-round quotas/dev
size/NICE rollouts/result directory. Total progress reports outer round, inner
attempt and current stage; TTY output uses dynamic bars while `progress.log`
keeps timestamped plain stage events and periodic summaries with no control
characters; redirected/non-TTY output uses promptly flushed plain progress
lines. Signal refresh, NICE rollout/per-sample scoring/sample gradients,
training steps, dev/benchmark per-question generation and grading use actual
completion-speed progress/ETA (insufficient observations show “估算中”) with
stage and overall ETA separated. Role activity reports task, tool names, call
counts, input/output tokens, elapsed time and success/failure without logging
prompts or thoughts. Inner completion prints effective sample count, NICE
distribution summary, score, current best and best-update flag; outer round
completion prints trained count, dev change and existing cost receipt. Long
silences emit periodic heartbeat stage/wait lines; resume reports
completed/skipped/remaining rounds/attempts and skipped cached work. Optional
NICE rollout/sample callables may accept a `progress(n)` keyword to advance the
active progress task incrementally. Local CPU check
`python runs/check_framework_observability.py` exit 0 covers TTY dynamic output,
redirected/control-free logs and resume counters; no GPU/model/API was run.
Output failures degrade to no progress display and at most one `[观测降级]`
diagnostic (progress.log or stderr fallback); exception protection is limited to
display/progress callbacks and the independent progress.log, never training,
scoring, state, cost or evidence writes. The server V3 harness now uses the
current `skill_conditioned_v1` protocol with 32K/2048 for the normal full-stage
composition and keeps a separate 8K/1024 expected-rejection negative case (blocked
before HTTP, no repair call or training; recorded `compatible_pass=false`, not a
compatibility pass).


## 2026-12-18 EXP003 framework LoRA dual4090 two-GPU profile

Added explicit opt-in `exp003_framework_lora_dual4090.json`
(`profile=framework_lora_dual4090`, six-run key `lora_dual4090`), preserving
the original single-card lab24, 48GB LoRA, full-parameter entries and default
six-entry plan. Resources are two exclusive 24GB cards while training remains
world_size=1/micro1/accum32/global32 with frozen BF16 Qwen3-4B, PEFT
r8/alpha16, max_length 2048 and gradient checkpointing. Protocol remains full
three-role skill-conditioned v1, NICE M=1, 32K context/output reserve, 10%
quota, 3 rounds x 5 attempts, 20 per-skill dev, accept_completed and all three
IF Initial/Final benchmarks.

The dual profile is wired through bundle generation, prepare/preflight,
site_builder, ServerBackend training/evaluation GPU selection, six-run plan and
V3 execution. `hardware.role_gpu_uuid`/`compute_gpu_uuid` must be explicit and
distinct; the role card hosts only the shared three-role Qwen vLLM service and
the compute card runs refresh, NICE, outer LoRA training, dev and benchmark
inference serially. Default effective service parameters are bfloat16 vLLM,
max_num_seqs=1, max_model_len=32768, gpu_memory_utilization=0.75,
max_num_batched_tokens=2048, chunked prefill, tool_parser=qwen3_xml,
max_lora_rank=16, role port 8101 and compute port 8102. The coordinator keeps
CUDA uninitialized and CUDA_VISIBLE_DEVICES empty; every vLLM/training/torch
child receives exactly one assigned physical UUID, so cuda:0 in the child maps
its own card. NVML device names/total memory, UUIDs, separate kernel leases,
ports and directories are recorded; services only stop owned processes.

Role and compute services verify served ModelRef identity, adapter path/file
fingerprint, frozen base fingerprint and end-point capacity; adapter switches
happen in place only when an accepted ModelRef is requested, wait for owned
in-flight requests, and refresh identity checks. Training refreshes/commits
completely before the role switch; candidate/NICE/dev stages do not switch the
role model. Resume reconstructs services from authoritative state current_model
and does not retrain completed work. Dev uses an explicit optional endpoint/
model_id route to the compute-card service; benchmark evaluation runs on the
compute card in an independent output directory and never enters role context.

Refresh and NICE run in compute-card child processes with explicit device env
and recorded Torch/NVML/CPU peaks; vLLM NVML reserved memory is not treated as
Torch allocated memory. Stage serialization rejects overlap, releases only
owned services, confirms NVML release before the next stage, and on startup OOM
allows at most one logged capacity retry (lowering only gpu_memory_utilization
by 0.05 or halving max_num_batched_tokens, never max_num_seqs/max_model_len/
protocol/data/scoring); subsequent failure is explicit blocked. Failure
receipts record both cards, persisted state path and allowed adjustments; core
evidence write failures raise. `gpu-cost.json` records per-card lease/residency
seconds each once as gpu_hours with explicit basis and monetary_cost=null
missing, avoiding training-card-only or duplicate accounting.

Added `scripts/ordinary/framework_lora_dual4090.sh`,
`scripts/ordinary/framework_lora_dual4090_probe.py`,
`scripts/ordinary/framework_lora_dual4090_bench.py`,
`docs/HANDOFF_FRAMEWORK_LORA_DUAL4090_ZH.md` and local CPU/fake-device check
`runs/check_dual4090_framework.py`. Real two-card 4090 VRAM/vLLM/probe, real
NICE scoring assets/modules, bindings seals and server dependencies remain
server-only acceptance; local CPU passing is not claimed as GPU validation.


## 2026-12-18 dual4090 child device/Ray/monitor isolation

Added plain-stdlib `device_env.py`: every vLLM service, training launcher,
dual_worker refresh/NICE/Torch child, probe child and benchmark process gets
its explicit single/assigned `CUDA_VISIBLE_DEVICES` before Python/torch/vLLM
imports, with shared Ray connection variables stripped and an isolated
`RAY_TMPDIR` so no child can attach to a host-wide Ray instance seeing other
GPUs. The project contains no Ray code; child isolation is enforced ahead of
any external module import. Coordinator/bench/probe/site-build paths set an
empty CUDA visibility before CUDA-capable imports; CPU grader Docker
containers explicitly receive empty CUDA/NVIDIA visibility env and no GPU.

NVML monitoring in the dual runtime/probes queries only the two assigned
UUIDs; stage/startup receipts record monitored/queried UUIDs, observed pids,
monitor thread stop state and both-card NVML before/after. Exceptions and
service failures terminate only owned process groups, verify NVML release and
monitor thread stop, release leases and record cleanup. Probe receipts now
record actual process-to-GPU-UUID mappings (`in_owned_process_group`,
`all_processes_owned`, `foreign_pids`, before/after-stop mappings) and fail on
foreign processes on either assigned card; CPU/fake-device check extended to
verify third-card non-query, Ray env sanitization, monitor thread stop, service
receipt process mapping and probe mapping helper behavior. Real server probe
still required.
Dual4090 bootstrap separates offline benchmark exclusion and CPU A0 preparation from GPU smoke certification. Only verified scoring states may enter NICE.
Dual4090 opts into Multi-IF revision, source row and record identity. Keep original first-turn question hashes for isolation.
Multi-IF preparation and grading share multi_if_constraints for nested JSON kwargs. Preserve original CSV rows and locked denominators.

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

技能条件框架的 Full 和 LoRA 共享按轮样本配额和按池刷新预算。角色上下文、训练单条长度与整池 token 分开计量。正式刷新沿用运行时登记的模型仓库。固定组不引入 NICE 或修订，无溯源搜索组只接收聚合反馈。


## 2026-12-20 框架决策与恢复复核

技能条件搜索以代码计算的逐技能 NICE 统计和开发集差异为准。角色解释需要有效证据，缺少路径时只反馈可核验的统计和缺口。no_trace 同时限制卡片、实际工具和训练后复盘。相同筛选配方不能申报为有效改动。


## 2026-12-20 分技能执行与程序溯源

正式 skill_conditioned_v1 每个主技能单独从 eligible_pool 建立 SkillSelect 分支。分支可以使用相同或不同的后续算子。多分支由 MixAllocate 合并，重叠先按优先级确定唯一来源，再按已取监督 token / 目标份额从小到大交错出队，BudgetPack 执行最终约束。禁止把低 NICE 评分所属技能直接解释为样本入选来源。


## 2026-12-20 相邻修订反馈

分技能统计只对有效非零分数计算。按第 ceil(n/4) 个值确定低分阈值，纳入所有并列项。路径低分率分母为该路径在该技能中的有效样本数。前后比较固定上次阈值。观察差异不构成因果证明。

## 2026-12-21 角色交互与分技能策略

策略请求在本轮证据注册后生成。候选量按未曝光记录的技能并集检查，仍需执行后核验配额。Leval 保留关键成功观察的原始调用号，长路径可精简重复字段但保留每步结果。Lopt 区分尝试号和修订重试号。若同次调用的初稿只缺 change_summary 和 hypothesis，允许模型在原纠错预算中补交这两个字符串。保留初稿及补交记录，合并后重验完整答案。禁止代填、跨调用拼接和自动 no_change。旧单链程序无法据此转换为分技能实验。CPU 用例 runs/check_review_wire.py 覆盖九技能示例，真实模型仍待验证。

## 2026-12-21 Serial role preload
The single-GPU launcher defaults DUAL4090_PRELOAD_ROLE to 1. Site attachment starts the existing owned role service after startup validation. Role requests reuse this service. Existing serial stage entry stops it before compute work. Set DUAL4090_PRELOAD_ROLE=0 to disable. CPU checks passed for serial-only activation, disabled mode, and startup failure cleanup. Real GPU service and stage transitions remain server acceptance work. Residency does not reserve the device against other users.
## 2026-12-21 Prompt and evidence alignment review
Lopt must read operator parameter schemas before unfamiliar edits. metric_score_profile is explicitly a per-skill NICE summary and cannot establish NLL/entropy correlations. Leval uses available aggregates and reports missing optional fields without unnecessary tool reads. The coordinator owns final BudgetPack. CPU checks check_review_wire.py, check_review20.py and check_lopt_protocol.py passed. No real Qwen3-4B prompt reliability acceptance was performed.


## 2026-12-21 ??????????????????

?? skill_conditioned_v1 ????? framework-stage-prompt-v2?strategy-intent-v1?change-intent-v1?framework-skill-feedback-v1?framework-bidirectional-trace-v2?round_policy ???????? skill/intent/evidence_refs??? operator_preferences/hypothesis??evidence_adjustment ????????????initial_program ???? policy_hash?????? ProgramSpec ??????? branch_summary????????????????MixAllocate ????/share keys ?????????inner_revision ? change_intent ?????????????? diff????????? seed/priority ??????? unverified=true????????????? NLL/entropy ??????? diff ?????????? strict ? test_profile/synthetic ???test_profile ?????????????????????????

sample_flow v2 ???????????????????? run/round/attempt/execution/program/model/snapshot/?????????????????load/verify ???????????? QualityGate ????????????? manifest ???finding ? scope_hash ? statement ???? evidence_id?Leval/Lopt ????? scope ?? aggregate finding ?????????????? observations???/? scope finding????????????????????????????? audit ???? provenance?no_trace ??????????????????history????revision comparison?????????????? finding????? ID?????????????????

?????? NICE publication/operation/hash?attempt pending/commit ???best manifest/training_order?Leval session/audit ???????????? refresh ????????????? flow/manifest ????????? best ??? selection??? SELF_CURATE_FAULT_AFTER_LEVAL?legacy ??? observations ????? legacy ??????????????????????????????????? CPU synthetic tiny Qwen3/LoRA ? scripted HTTP ????? Qwen3-4B?GPU?vLLM??? grader ??????????

## 2026-12-21 有界分步角色交互
新增 agents/guided_steps.py，以 SELF_CURATE_GUIDED_STEPS=1 显式启用，协议绑定 guided-read-decide-v1。Smol 每步收敛工具权限、原生参数和上下文；证据验真后推进，决策仍走原校验器。只读步骤原子持久化并在恢复时重新核验证据。设计及限制见 docs/GUIDED_ROLE_STEPS_ZH.md。真实服务 named tool_choice、目标 tokenizer、正式 rollout/checker 与模型能力仍待服务器验收。
## 2026-12-21 分步交互 CPU 验收
100 条训练池的 LoRA、Full、no_trace 三轮编排通过，各 15 attempts / 12 revisions，完成态恢复无角色模型调用。补充不同 NLL/entropy 分支、多标签重叠和开发任务来源绑定，最终用例 32 条多标签训练数据、38 个独立开发样本，核验 105 个算子节点。21 类反例、坏 JSON/错工具/漏字段的真实 HTTP 链纠正、只读步骤新 Python 进程恢复均通过。产物 runs/guided-acceptance-70057f03。旧 check_revision_feedback.py 的末尾用例缺当前 finding scope 而失败，已用本轮实际持久化的 12 份修订复验并拒绝 12 份错误 feedback。描述性 above/below 标签采用 1e-12 绝对舍入容差，原始评分及 best 选择未改，另对 15 份真实发布报告复验。所有证据为 synthetic CPU；目标模型、tokenizer、vLLM、正式评分资产与 grader 未验。

## 2026-12-21 Guided READ/DECIDE completion and NICE source binding

Extended the existing guided prototype rather than adding a framework. Added explicit NEED_READ/READY_TO_DECIDE/BLOCKED/COMMITTED state, typed result/scope validation, configurable/bounded operator-supplement reads, required-cursor/query/scope-bound aggregation pagination, concise READ wire, complete identity (role/stage/scope/canonical model/prompt contract/policy/tools), restore replay with read-only evidence verification, and atomic save/audit rollback. Leval missing mandatory evidence gets an explicit READ before DECIDE; existing Leval/Lexec prepared facts are reused without reopening the whole tool surface. `operator_catalog` gains optional `limit` in its described request schema. `TokenAccount` receipts explicitly mark estimate/estimator and preserve exact=false when char/3 is used.

NICE skill-conditioned targets bind frozen dev `source_data_id` through `source_data_id` -> `task_sources` in provider/evaluator and validate mapping against `if_dev_rows` in the server consumer; test fixtures use actual frozen dev rows instead of generated pseudo IDs. No training/NICE formula, quota or policy algorithm was relaxed for small quotas; infeasible proposals are rejected by existing validators and get a next-step correction in guided interaction. Local CPU protocol/final acceptance passes; real target tokenizer/vLLM named tool_choice/GPU/grader remain unverified.

## 2026-12-21 Guided followup: pending plan, verified reuse, strict schemas and commit recovery

Guided schema advances from `guided-step-v2` to `guided-step-v3` under the same `guided-read-decide-v1` protocol; old v2 checkpoints are rejected rather than migrated or rewritten. The coordinator now rebuilds pending plans from current work/scope plus completed receipts, so dynamic Leval plans cannot skip `sample_path` after `representative_samples`; fixed plans remain once-only and fresh-process restore continues the next required READ without model calls. Reused observations are re-proven via registered input refs/scopes, response scope, sample IDs and exact request matching; caller proof is ignored, stale/wrong refs or same-tool different queries are rejected, and `same_result_as_call` resolves only verified same-tool same-request sources.

Producer-schema validation now checks every field: non-bool nonnegative counts, denominators/rates, finite cosine NICE scores in [-1, 1], NICE distribution/per-skill/bins, structured metric cells with missing/null semantics, complete operator definitions/constraints/examples (legal empty params accepted), and finite rejection of NaN/Inf. Required stage facts are satisfied only by validated embedded facts or valid bound refs; missing/empty/identity-invalid/invalid-ref cases fail before model HTTP with `INVALID_EVIDENCE` details `{stage, missing, invalid}`, with no fallback from an invalid ref to embedded summaries. Prompt, `allowed_actions`, `remaining_operator_lookups`, filtered tool schemas and scheduler permit/exhaustion states are generated from one coordinator decision.

`guided-step-v3` commit persists the full validated decision and hash; a targeted outer-result-persistence fault confirms recovery returns the exact decision with zero model/tool calls, preserves the failed call's real token usage once, stays idempotent in completed state, and rejects tampered/rehashed invalid answers. No selection/quota/training/NICE/best/no_trace rule changed. Read-only recheck confirmed prior v3/v3_no_trace reports, best manifests/orders, cache/cost evidence and three-round outputs unchanged; local evidence remains synthetic CPU only, with real Qwen3-4B weights, target tokenizer, GPU/containers, vLLM named tool_choice, scoring assets and official grader unverified.

## 2026-12-21 Guided real-server minimal acceptance and explicit model profiles

- Added frozen explicit profiles for `qwen3_4b` (family qwen3, parser `hermes`, request `chat_template_kwargs.enable_thinking=false`), `llama8b` (llama3/`llama3_json`, native non-thinking, no Qwen flags) and `mistral7b` (mistral/`mistral`, native non-thinking with assistant trim). Config/tokenizer markers, non-thinking render difference, model-dir model_type/dtype/non-quantization, final vLLM args and single-UUID child env are validated; missing/mismatched values are refused. Active stale `qwen3_xml` definitions were corrected to `hermes` without rewriting historical run evidence; real `SmolSharedRoleClient` calls require explicit profile/family (no `qwen3_5` default) and generic parser/family fallbacks in backend/evaluation/site builder were removed.
- Added one-command real-server entry `scripts/ordinary/guided_role_acceptance.py` with `configs/ordinary/guided_acceptance.json`: owns one vLLM service on the user-specified single GPU UUID, forwards all real requests through a transparent recording proxy, reuses existing model/tokenizer/frozen evidence and existing GuidedSteps/SmolSharedRoleClient/RoleRuntime/EvidenceToolbox/LiveToolbox/LevalSession/validators; no dev re-evaluation, gradients, training or full search, and no scripted HTTP path. Six minimal real-model cases (READ exact evidence -> DECIDE, legal DECIDE operator supplement, Leval representative sample -> sample_path -> per-skill feedback, one error correction, no_trace permissions, completed-step recovery), bounded calls/timeouts, actual requests/tool calls/tokens/timing and service-protocol/output-format/policy-content failure classification plus preserved evidence. Old server runs/guided-step-v2 checkpoints are read-only inspected/rejected, output must be fresh/independent; old state never deleted/migrated/overwritten. Separate post-acceptance short-test resume plan is not auto-started. Local CPU check only; real model/tokenizer/vLLM/GPU/grader remain unverified.

## 2026-12-22 Guided-role exhaustive contract P0 A–F closure

- **Tokenizer/request counting**: proven that `ChatTemplateTokenizer` supervision renderer cannot satisfy `TokenAccount` native counting (TypeError on `add_special_tokens`/missing `apply_chat_template`); fixed acceptance to use a distinct `RequestTemplateTokenizer` native wrapper with profile request kwargs (Qwen3 false only), count the complete template including tools in one call, record `tools_included_in_template`, `server_template_equivalent=false`, `exact=false`; rejected supervision renderer and explicit estimate fallback. Three-model request/proxy/context/parse path verified with existing Qwen-family local tokenizer asset and synthetic local HF Llama/Mistral tokenizer fixtures.
- **Template protocol validation**: `validate_tokenizer_profile` now performs behavioral probes for tool schema rendering, tool call/result association, non-ASCII, generation prompt, Qwen3 closed-think non-thinking direction, Llama3 native headers/JSON arguments and Mistral native tool blocks, 9-char alphanumeric call IDs, call/result pairing and assistant trim; marker-only/reversed-thinking/unpaired fakes rejected. Provenance from declared HF revision remains unverified.
- **Error correction semantics**: removed the schema-contradictory omission request from `error_correction`; real case observes natural validator rejections plus correction, or records `not_exercised` with suite status `incomplete_not_exercised`/exit code 3 (blocked 2, failed 1, interrupted 130). Format negatives are boundary-tested separately; schema-valid business-invalid correction is exercised with explicit scripted transport substitutes in local checks.
- **Dispatch budget/proxy/response boundary**: added `agents/dispatch_budget.py`; every chat dispatch reserves atomically before HTTP with timeout `min(global,case,request)` and tracks refused/unknown usage; SDK hidden retries disabled; non-model identity/health probes counted separately; recovery adds zero chat dispatches. `RecordingProxy` explicitly bypasses env proxies for program loopback, bounds upstream waits by deadline, allocates unique `seq` at request start, records persistence failures without altering real responses, and marks in-flight-at-stop cost unknown. `classify_response_payload` distinguishes transport/service/schema/tool_call/truncated/content (`finish_reason=length` no longer silently accepted; content_filter distinct); `_finalize_case` rejects classification-failing chat responses. `site_builder`/`v3_production`/`backend`/`evaluation` profile/family/parser propagation fixes and structured lexec stage schemas/validators completed.
- **Verification and limits**: local CPU delivery root `runs/guided-exhaustive-contract-20261221-235123-e2fbea/` (24 checks + retained protocol 23 cases + read-only prior 15-attempt/15-report checks per mode + full 12-stage guided wires); old synthetic runs preserved (tree hash `bcf1024c...`) and legacy v2 rejected read-only. No real Llama/Mistral tokenizer assets or target model weights/GPU/vLLM/grader were available or run; real-server template equivalence, provenance, named tool_choice behavior and GPU/NVML cleanup remain server-only.

## 2026-12-22 audit3 guided response validation, dispatch window, recovery gate and measured binding

- Shared `agents/response_validation.py` now owns layered provider-response classification (transport/service/schema/tool_call/truncated/content) used by both `SmolSharedRoleClient.send_once` on the raw SDK response before tool execution/commit and `RecordingProxy` for acceptance evidence; `classify_failure` maps `ProviderResponseRejected`/rejected events to the same categories. `finish_reason=length` is truncated and rejected, `content_filter` distinct, non-singleton/conflicting choices and invalid/inconsistent usage protocol failures; invalid usage stays unknown not zero. Rejections retain audit events, real dispatch/fee records, no role tool execution and no COMMITTED state. Accepted guided commits store `provider_validation` receipt `provider-response-validation-v1` with `response_sha256` equal to the acceptance proxy raw response hash; valid recovery and after_training bounded repair only commit a new valid provider response.
- Legacy guided checkpoints lacking `identity_fields.provider_response_validation` or committed checkpoints missing/invalid provider receipt are rejected read-only (no reuse/migration/rewrite); old 15 audit3 states including previously mis-committed anomalies were copied and rejected with zero HTTP/tool and bytes unchanged. Old saved after_training reports remain historical read-only; code `deterministic_comparison`/`content.measured` is authority, model `raw_review` opinion. New `after_training` measured must exactly match four fields of `work.deterministic_comparison` with no missing/extra/unauthorized fields in stage/guided/production validators; provider schema also rejects unauthorized top-level fields.
- `DispatchBudget.mark_dispatched` rechecks deadline at actual send after logging and releases expired reservations as `cancelled_not_sent` (counted=false); log failure cancels dispatch reservation and optional `ApiBudget` unsent reservation via append-only `cancelled` rows; post-send timeout settles once as unknown without duplicate billing. `guided_role_acceptance.zero_dispatch_recovery_gate` gates completed-step recovery on wall clock only; exhausted request budget with remaining wall time and completed decision recovers with zero chat dispatch, true wall timeout reports timeout. Evidence root `runs/audit3-fix-20261222-131642-f44202/`; synthetic CPU only, real tokenizer/template/vLLM/GPU/grader still server-only.

## 2026-12-22 Audit3 independent recovery binding and bounded schema correction

- `GuidedSteps._restore` now validates committed checkpoints against independent persistent runtime acceptance events (events.jsonl) before replaying READ verification: task identity, guided_request, actual dispatch/response chain with request_id and optional dispatch_id equality, provider_response_validated fields (request_id/dispatch_id/response_sha256/finish_reason/usage_known), and guided_decision_complete (decision_hash/response_sha256/COMMITTED). State-only receipt edits plus outer hash rewrite are rejected with zero HTTP/tool calls; missing events, wrong request/response/decision binding, cross-task legal receipt swap, two-response repair mismatch, self-consistent decision replacement and missing evidence are rejected read-only. Normal no-proxy/no-dispatch_budget entries (dispatch_id null), legal new-process recovery and write/audit rollback compatibility are preserved; no NICE recomputation. Trust boundary explicitly covers independent persisted events, not an attacker rewriting state and all event logs together.
- Shared response validation exposes structured schema path/expected/actual/rule. Only a single allowed/forced tool call with otherwise valid outer protocol and a `required_missing` or `type_mismatch` argument error gets one bounded correction attempt inside the existing stage rejected-policy budget through the normal outer Smol loop (no nested retry); `guided_step.correction` reports field path, expected type, actual value and current allowed_actions. Schemas are not loosened, policies not auto-filled, completed READs not rerun, and wrong tools never execute. Bad responses retain provider_response_rejected audit and real dispatch/token cost; successful correction commits only the new valid response receipt. Wrong forced tool, early final, multiple native calls, truncation and content_filter remain fatal protocol rejections.
- Acceptance proxy keeps the first error classification (`ok=false`) and `_finalize_case` distinguishes initial vs final state via recovered/fatal lists and status; only recovered schema first-error followed by valid final state can stay passed, fatal/continuous errors still fail, and observed anomalies are never erased. Local evidence root `runs/audit3-independent-fix-20261222-141115-e79bf5/`: new protocol copy 23/23, recovery binding 3 independent profiles +16 cases, correction suite 15 strict +12 schema corrections +5 boundaries +3 acceptance cases, compile 4/4. All synthetic CPU; real model capability/tokenizer templates/GPU/vLLM/grader remain server-only.
- 2026-12-22 full-chain review: strict per-request guided acceptance event chain in one log (`guided_request < dispatch < response < provider_response_validated < guided_decision_complete`) with duplicate/conflict/field binding; old decision events without identity stay compatible. Same-step bounded correction state persists across abrupt interruption (rejected_count/max/remaining/status/pending correction + content hash), restored on new-process same-step recovery, exhausted auto-recovery dispatches zero, clean terminal failure clears state so explicit new attempts are not permanently locked; tampered correction checkpoints refuse reset.
- Training consumption evidence is independent, produced from actual trainer/loader epoch/rank access, and validated at `outer_train`, V3Runner first-run/`trained_pending_evaluation`/committed resume and EXP002 formal committed stages before acceptance or promotion. Canonical manifest order must match exactly; legal sampler shuffle, distributed rank partition and inert padding accepted; missing/empty/duplicate/foreign/same-set-different-order/cross-batch/access-replacement/cost/model mismatch rejected. Saved V3 state validates best manifest, model chain, stage identity, trained receipt and cost; evaluated-pending-commit crash windows reconcile to committed only after verification. `config.model_metadata` profile validation fix covers generated bundle runtime model keys.
- Local full-chain evidence root `runs/rfc-a8ec9a/` (synthetic CPU; real models/tokenizers/GPU/vLLM/graders remain server boundaries): representative four-ablation 3-round production orchestration, three-profile stage replay, operator/decision/data matrix, NICE boundaries, fault matrix, training-order counterexamples, correction/event-chain tests, low-score sample evidence chain and delivery report.
- 2026-12-22 full-chain independent findings: `analysis/sample_flow.verify_flow` now verifies flow identity, unique node IDs, parent-order input linkage, input/output record hashes, params hashes, complete metric cells, exclusion references and final BudgetPack=manifest selection order; MixAllocate overlap rows remain `[data_id, winner, loser]` and are checked against node inputs. V3 saved-refresh validation keeps checksum-checking every published refresh output but resolves duplicate completed outputs for the same round to the most recently published output (matching runtime resume). `exp002_formal._execute_ablation_job` reloads and validates `v3-state.json` after the framework runtime completes before context/receipt validation. Local acceptance only; real-model/server validation remains separate.
- 2026-12-22 resume recovery hardening from fault matrix: after reloading a saved `evaluated_pending_commit` and committing an accepted model, runtime `_sync_current` restores the accepted model's development report from validated after-training artifacts so subsequent policy/skill_report/acceptance reports match the new model hash (fixes stale `policy.last_report`); when resuming a round whose mixed snapshot was already persisted (`AFTER_SNAPSHOT` or `_recover_inner_after_nice`), the runner restores the saved snapshot and its saved refresh records/signal specs directly without invoking the refresh service, re-scoring, regenerating refresh outputs, changing snapshot spec identities, or breaking flow record identities. Verified by new-process fault cells (12/12) and continuous semantic equality.

## 2026-12-22 knowledge_forms_v1 知识引导与结构化表单（新协议 opt-in）

- 新增 `knowledge_forms_v1` 运行时资源（`src/self_curate/resources/teacher_prompts.en.json`，校验版本/字段/哈希，`src` 不依赖 `runs`）及新协议 `guided-knowledge-forms-v1`（wire/state schema `guided-form-step-v1`/`guided-form-state-v1`）。旧 `guided-read-decide-v1`/`guided-step-v3` 语义、状态和配置保持原样；新协议必须显式配置块或 `SELF_CURATE_GUIDED_FORMS=1`，声明新协议但未启用时 fail-closed，不因缺少 `SELF_CURATE_GUIDED_STEPS` 退回旧逻辑。
- 动态知识卡按固定 7 段顺序装配（角色/当前决策、领域与技能、已验证事实、指导与限制、合法选项、答案形状与动态最短合法示例、唯一原生调用）；READ 仅当前工具/授权 ref/序列化 request/读什么，DECIDE 才给当前表单；领域别名与 25 技能释义来自真实注册表显式映射，未知/错配/合成技能无显式 fixture 映射拒绝；指标卡按真实 SignalSpec 合同，joint 仅同 scope 同时观测时出现；no_trace 全面裁剪轨迹工具/提示/预演。
- 新增受检只读 `skill_distribution_summary`（复用内存视图/快照，无额外推理/持久索引/每请求全池重扫）：绑定 data_id/snapshot/SignalSpec/model/scope，区分 assistant/skill_evidence，多技能分母重叠，N/valid/missing/stale/source/unit、P10/P25/P50/P75/P90/P95/P99、ties/小样本/全缺失规则，分页超限派发前拒绝。
- 表单编译器：`round_policy`、`initial_program`（逐技能 branch + 多分支 allocation；单分支无 MixAllocate；稳定 ID/固定 seed/真实 reference_group/MixAllocate/BudgetPack；份额 [0.01,0.99] 合计 1 不归一化）、`inner_revision`（delta 节点/技能/原始单位值、donor/recipient share、no_change 精确父程序、diff/引用/预算反验、第五次不修订）、`after_training`（程序持有 measured 四字段）。严格拒绝额外字段/重复键/bool 数字/NaN/Inf/越权或不可见引用/错单位/越界/no-op；合并后走原 ProgramSpec/skill_branches/配额/覆盖校验及预算内 dry-run（no_trace 禁用）。
- 多子步会话独立持久化原始响应/已验子决定/父编译结果/最终接受回执；子步身份绑定 run/model/round/attempt/role/skill/parent/decision/card/form/evidence/snapshot/前序决定；事件链严格 `guided_request < dispatch < response < provider_response_validated < form_subdecision_complete` 与 `form_parent_compiled < guided_decision_complete`；恢复重放 READ 哈希并独立校验事件，已完成零 HTTP，部分完成不重做，纠错额度跨子步持久化，父提交窗口缺失/错序拒绝静默复用。
- 生产/验收共用 `agents/ordinary.py` 构造器；新增三模型 full 配置、Qwen 单/双卡 LoRA 配置、EXP002 formal opt-in 配置（approved=false/subset_epochs=null 不变）与 guided acceptance v2 配置；使用说明 `docs/KNOWLEDGE_FORMS_ZH.md`。本地 CPU 证据根 `runs/tg1222/`；真实模型/tokenizer 模板/vLLM/GPU/grader 仍未验证。
- 生产 `ServerV3BundleRuntime`/`V3Runner` 同步当前可见已绑定快照：策略早于刷新时只用共享 S0 或上一轮已发布快照并显式标 stale，不偷跑刷新；`skill_distribution_summary` 支持对冻结快照的当前合法子集聚合（保留原 snapshot hash、绑定当前合法 pool hash、旧 model/round/spec 单元格保持 stale，当前模型/轮实际产出的 computation identity 可查），修复了此前只读基础记录导致生产摘要 all_missing 的问题。`prod-summary-results.json` 10/10 验证 S0 可见值、stale 标注、混合快照 fresh/stale、子集绑定与生产 bundle 注册。

## 2026-12-23 最终整链集成修复与本地 CPU 验收（runs/tgfinal）

- **评分资产供给门禁（A1）**：新增 `experiments/ordinary/framework_scoring_assets.py`，只从已验证的初始/已接受 scoring 资产或显式 opt-in 的冻结权重校准发布不可变 `by-model/` 资产（完整标记、坐标/身份/step/成本校验）；不自动隐式校准、不伪造初始矩、不重算 M0、不把训练 optimizer 当评分状态。`framework_nice_evaluator` 只解析匹配当前模型/适配器的资产并拒绝错模型、错标、重签、篡改/混合状态；`v3_production` 在 M1/M2 被接受后、下一轮首个 NICE 前校验/恢复资产，缺失时以 `ScoringAssetGateError` 阻断；最后一轮不准备下一轮资产，已发布资产不重复计费，两分支并发按模型隔离。单卡/双卡入口与 CLI 显式导入走同一校验路径。
- **Full 与 LoRA 分离（A2）**：新增 `experiments/ordinary/framework_full_contract.py` 外部合同 `framework-full-nice-v1`（模块声明/入口签名/结果校验）；`framework_nice_evaluator` 保持 LoRA M=1，Full 选择和校准均显式拒绝；`preflight_server_v3_bundle` 与 `site_builder` 对 Full 拒绝内置 LoRA 模块并要求外部 Full 模块。最小 CPU Full 站点经生产装配验证 M=4 任务、当前 checkpoint 评分资产/校准、缓存/费用和角色/dev/NICE/训练父模型同步；不将本地假站点写成真实站点就绪。
- **安装包与入口（A3）**：`pyproject.toml` 的 package-data 包含 `resources/*.json`；离线 wheel 与源码、干净 Python 3.12 venv 项目外/子进程导入同一教学资源；shell/launcher/bootstrap/六轮/formal/acceptance 统一 guided 配置传递且环境变量单独 opt-in 对 bundle generation fail-closed；实际 argparse 解析交付命令与 probe 子命令参数。
- **决策信息流（B4/B5/B6）**：policy 经验证意图/理由/假设/授权引用/当轮能力/候选约束注入 branch 与 allocation；Leval 输出使用 `report` 键并由真实 `LevalSession` 验证推进，报告事实/不可引用意见/低分组摘要/修订比较分离并用短别名，意见不自动执行；no_trace 裁剪路径/ID/历史/纠错/预览；教学卡按阶段/算子/指标选择性注入（branch/allocation/lexec 当前算子/revision/Leval 有效分布与 NICE），joint 仅同身份同位置配对依据存在时解释，否则条件性教学。
- **上下文压力（C7/C8）**：紧凑别名/程序侧完整映射/分页与按需补读，不静默截断、不删除弱技能、不改上下文上限/配额；九技能初始与 revision、高重叠长文本、987/180 记录结构、vLLM list/string 归一化、16K 拒绝/32K 可行边界用真实协议和实际 wire 覆盖；`SELF_CURATE_API_LEDGER` 默认 6 步与九技能需要冲突在派发前拒绝。
- **非退化与闭环（D9/D10/D11）**：保留旧全并列证据为失败对照；新增可控多维目标/样本向量与真实 NICE 聚合/审计/校准站点路径，独立重算分母/组别/宏平均/严格低分组/负分分布/并列规则；代表模型四变体三轮覆盖 all→subset→swapped subset、真实修订、低分样本到最终 trained manifest、配对 no_trace 无泄漏且 V3 获得可用轨迹；新进程故障恢复覆盖 M1 后、R2 资产发布、混合快照、NICE 发布→Leval、修订/提交窗口、R3 训练→dev 前与完成态零 HTTP/写入，保持历史最佳 manifest 与独立 trainer 消费、无重复训练/评分/rollout/曝光/费用；恢复混合快照时 `V3Runner._restored_snapshot_refresh` 同步 refresh adapter 的已合并记录/版本，修复跨轮恢复丢失上一轮冻结单元格的问题（首个失败恢复运行归档在 `runs/tgfinal/failures/recovery_stale_refresh_before_fix`）；新进程恢复同轮 NICE 内层尝试时 `_saved_inner_dev_report` 复用同模型/轮次已校验的 ability_dev 报告，避免重复 dev 评估费用（失败归档 `recovery_duplicate_inner_dev_before_fix`）。
- **边界**：仅本地 CPU synthetic/回环 HTTP；真实 Qwen3-4B/Llama/Mistral 权重与 tokenizer 模板等价性、vLLM named tool_choice、GPU/FSDP2/LoRA/真实 optimizer resume、真实 Full 站点 evaluator/服务重载、真实 scoring Adam/奖励/官方 grader 与研究收益仍未验。交付总报告 `runs/tgfinal/REPORT_ZH.md`、机器结果/脚本/失败归档/关键 wire 前后对照/上传清单/源位置均在 `runs/tgfinal/`；旧 `runs/tg1222` 只读未改。

## 2026-12-23 tgfinal2 P0 cross-round scoring calibration closure (local CPU)

- Added explicit executable opt-in configs `configs/ordinary/exp003_knowledge_forms_qwen3_4b_lora_lab24_scoring_calibration.json` and `..._lora_dual4090_scoring_calibration.json` (protocol `frozen_weight_adam_moment_calibration_v1`, version `framework-scoring-adam-calibration-v1`, records/seed/epochs and exact cost policy). Default knowledge-forms configs remain disabled; external verified import remains supported. `framework_prepare` freezes config/pool/lengths/benchmark-exclusions/tokenizer/template/plan/quota/cost into a binding embedded in bundle and validated by site_builder/preflight; launchers keep `LAB24_CONFIG`/`DUAL4090_CONFIG` env overrides and bootstrap `--config`.
- Unattended preflight validates supply mode/runner before round 1 without requiring future model hashes; manual mode emits exact expected-ref, adapter, breakpoint, import and resume commands (import command executed and verified locally). Runtime records `supply-precheck.json`.
- Lab24 serial and dual4090 coordinators now run accepted-model calibration only through managed stage children reusing `framework_scoring_adam.worker_main`; parent calibration is forbidden. Child env uses a credential-free allowlist with exactly one authorized GPU UUID (dual parent stays CUDA-hidden; Full keeps separate site contract). PID/device/env whitelist/cleanup/returned asset/cost and single-cost journal are verified; no silent CPU fallback.
- Calibration journal/cost/attempt bind model/adapter/plan/config/result/worker; `incurred_unknown` is never zero; fresh-process recovery covers result->cost->entry->pointer windows with exactly one attributable recorded cost, repairs missing second pointer, and rejects partial/wrong-model/wrong-plan tamper. All fault/negative evidence preserved under `runs/tgfinal2/`.
- Verification (local CPU/fake hardware/tiny model only; no Git/download/GPU/containers/real training): P0 26/26; all 12 tgfinal groups rerun fresh in `runs/tgfinal2/` (19/13/14/6/8/7/5/2/15/8/7/19); representative four-variant 3-round fc rerun and independently audited; nine-skill 180-dev/987-pool (frozen 10% quota [32,32,34]) three-round chain plus literal 987-quota/180-candidate form, low-score traceback, missing-skill incomparable coverage, extra operator READ + correction, non-last best; three-model request budgets computed with real local Qwen-family tokenizer asset vs synthetic Llama/Mistral HF fixtures (server template equivalence/provenance false); old runs read-only. Real server/model/GPU acceptance remains unexecuted.
- Server V3 production inner-revision Lopt work scope now aligns its `run` binding with the attempt toolbox scope (`scope_run=str(output)`) for the formal server path; standalone `LoptEvidenceRunner` retains the flow `run_id` default. This fixes the `operator_catalog` supplemental READ scope mismatch (`operator_catalog response scope mismatch: run`) in production guided inner revisions; `guided_role_acceptance` already bound both sides to the case directory.


## 2026-12-24 Prompt/runtime review fixes (knowledge_forms_v1 contract v2)

- Replaced the versioned English teacher prompt resource with exact short paragraphs per role/stage/state and validated templates (`guided-prompt-contract-v2`, resource file sha256 `c60b396aa0f4b8543d916bbc82364ba65e52c454f229dae0e2a69bfca585ad03`); prompt/template/projection/alias/tool-contract identity is part of form and checkpoint identity. Old compatible-looking checkpoints are refused explicitly; old reports/artifacts stay historical-readable only.
- Single short-alias table drives facts, examples, schema enums, compilation, correction and replay; long evidence hashes are never asked from the model. Pseudo-parameters/string placeholders removed; one outer action rule per turn; lookup and final_answer contracts are mutually exclusive; examples are validated against real schemas and compiler pre-dispatch.
- Restored dynamic per-target examples: minimal sufficient refs for revisions, field-choice tables instead of default NLL ascending, readable allocation shares (no binary-tail float), donor+recipient support for share edits, R1 vs R2 comparison labels and retained historical best. Leval cards/paths are program-derived per skill, facts vs opinions labeled, representative samples validated per skill/sample, and no_trace physically removes trace data.
- Lexec preview metadata is explicit (`preview/sample_rule/shown/total/has_more`) and structural overlap is not treated as quality failure. Skill distribution exposes derived freshness separately from availability; historical-only stale data is neither missing nor fresh; wrong model/round sources are rejected.
- Verification is local CPU/scripted loopback only in `runs/prompt-review-1224-final/`; no research algorithm, policy space, budgets, approvals, scoring or historical evidence changed. Real tokenizer/server preflight and research effect remain unverified server work.


### 2026-12-24 Guided acceptance

For guided Smol stages with a matching or stricter TokenAccount, count each rendered card before dispatch. The coordinator envelope is not a model request. Preserve the registered Leval run identity until presentation.


### 2026-12-24 Guided tool arguments

Keep original provider receipts when adapting one extra JSON layer for execution. Stop further dispatch on internal form check NameError, AttributeError or AssertionError.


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
# 2026-12-24 Optional length filtering and feasibility revision

User authorized `last_skip_if_infeasible_v1` for the skill-conditioned server workflow. LengthSelect records its original position as deferred/pass-through; its constraints are evaluated on each final candidate's owning branch ancestry after other operators, immediately before BudgetPack. If the length-filtered batch violates frozen packing constraints, discard the optional length filtering effect and pack the original candidate order. Record applied/skipped, counts, violated constraints and whether feasibility was restored in the final trace. This does not relax quality/exposure exclusions, quotas, branch shares or backend sequence safety checks. Strict legacy contexts retain their previous serialization and identities.

The new context policy is identity-bound. Count-quota shortages are infeasible under this policy with quota-token-fair packing. Non-length infeasibility is not a NICE score: retain the complete selection/program/context/cost receipt and ask Lopt for a validated feasibility replan under the frozen skill policy/model/seed. It consumes an existing inner attempt, with no gradient, SFT, exposure or synthetic score. Final attempts do not generate an unused revision. Saved revisions are identity/hash/content checked and reused without a new model request; failed-attempt receipts are checked during runner restoration. no_trace model feedback excludes node routes and branch-identity diagnostics.

Existing compatible datasets, model/adapter assets, scoring assets, dev/refresh and gradient caches are preserved. A selection evaluated under another context policy is not relabeled as a new-policy selection. New local checks are synthetic CPU / scripted loopback HTTP, not real model/GPU acceptance.

# 2026-12-24 Restore sharded signal registrations

The server failure requested valid assistant scope with skill=null. Bounded refresh discovery now covers both model/publication and shard-N/refresh/model/publication layouts. Restore all completed shard lanes for each round, verify every publication checksum, select the latest publication per lane, and require identical model/spec/computation/history/focus/branch/backend/ontology identities across lanes. Reconstruct SignalContext from the same selected, verified plans as the restored records. Never substitute a new scope or rescore to hide a missing registration.

New framework form work and flow headers expose system-owned registered_signal_scopes. Score-operator choices must intersect observed metric availability with registered scope/skill pairs. Summary cells alone do not grant execution capability. Existing completed artifacts remain read-only; no source data, model weights, scoring assets or gradient caches are rebuilt by this fix. Local evidence under runs/signal-scope24 uses synthetic CPU signal backends, not GPUs or real model scoring.

# 2026-12-24 Single-worker signal registry recovery follow-up

The previous sharded-path repair missed the single-worker producer composition: _DualRefreshProxy supplies run/refresh as worker output, then framework_production_site.build_refresh appends refresh/model/publication. Discover refresh/refresh/model/publication as well as ordinary and sharded layouts. This was reproduced through the real proxy, worker entry and production refresh factory with explicit synthetic CPU model/store leaves, not merely a manually arranged directory fixture.

For new selections only, an empty registry may additionally be recovered from current-model typed SignalRecords with matching data/content/tokenization bindings and, when present, exact visible snapshot spec/model/definition bindings. Ambiguous producer specs are rejected; foreign models and absent typed specs do not create registrations. Existing nonempty contexts are untouched. Published NICE recovery exits before this enrichment so saved scoring contexts are not relabeled. Requested score scopes are checked before new Lexec calls.

# 2026-12-25 Guided request-budget ownership across wrappers

RoleRuntime previously unwrapped only one client layer. ReplayClient -> _DualRoleClientProxy -> SmolSharedRoleClient therefore failed the guarded-client isinstance test and incorrectly applied a single-request context cap to the entire coordinator work envelope. A large Leval dev/evidence payload reproduced the server's mandatory-context exception before HTTP.

Smol now exposes a read-only wire_budget_owner capability; Replay preserves it, and the existing role proxy forwards it to the same sender. Runtime still requires a real SmolSharedRoleClient plus TokenAccount whose limit/reserve/margin are at least as strict as ContextPolicy. Only then is coordinator work retained outside the request budget; every actual READ/DECIDE request continues through fit_messages/TokenAccount with tools and output reserve. Missing/incompatible accounts do not gain bypass permission; true wire overflow remains blocked before HTTP. Formal production search setup also requires this guard before NICE begins, and checks it on publication recovery without rewriting published evidence.

Prompt resources, work contracts, grading and scoring semantics remain unchanged. Old completed form restoration was checked with zero new HTTP. CPU scripted HTTP evidence is under runs/context-proxy25; no GPU/model/NICE/training executed. Existing NICE publication recovery remains authoritative and must never silently recompute an incomplete/uncertain operation.

# 2026-12-25 Stage-specific bounded evidence views

The server reached NICE publication recovery, then rejected the real leval_distribution request at 46042 tokens (32768 limit). Coordinator work contained 211 findings, 99669 serialized characters. Budget-owner propagation alone did not bound the actual evidence card.

LevalSession and LoptEvidenceRunner now create an explicit role-evidence-view-v1 for large catalogs (more than 64 findings or 24000 serialized characters). Preserve every authorized aggregate finding and every skill's numeric feedback. Validity/distribution views defer trace detail to trace stages. Trace/evidence/revision views retain bound lowest examples and the largest supported count per finding type/skill. Full original catalogs, sample paths, scoring results and citation authority remain in coordinator/artifact records. Views carry source/visible hashes, counts and completeness; they never expand visible_finding_ids or silently equate unshown detail with zero. Permission-restricted aggregate sets do not claim complete statistics. Existing small work remains unchanged.

The actual role input has a new work identity when projected; old partial/completed role artifacts are not overwritten or silently relabeled. No teacher-resource hash or scoring/selection/training configuration changes. Already published NICE and gradient/dev/refresh assets continue through the existing checked recovery path. Actual wire limits remain enforced. Context receipts now identify the guided current_step stage.

# 2026-12-25 Canonical root order in persisted sample flows

QualityGate executes the root pool in sorted data-ID order. Flow verification now uses that same canonical root order, independently of storage/shard restoration order. Downstream inputs must still exactly concatenate the recorded parent outputs; arbitrary reordering is rejected. Only the entry eligible_pool/QualityGate may consume pool. Record proofs, metric cells, exclusions, parameters, manifest and exact training order remain checked.

Production verifies newly built flows before publication/NICE and restored published flows before post-NICE analysis. Existing published flows and batch manifests are not rewritten. Verification memoizes record/metric proofs within one call and reuses membership sets, avoiding repeated per-row construction without changing validation semantics.
# 2026-12-25 Bounded Lopt revision memory and best context

The reported Lopt READ used 806 tokens but its following DECIDE required 175582 input tokens. The revision form copied the entire retained-best object, including training order and per-sample distribution rows. Replace this with the shared aggregate-best-v1 projection; round_best evidence-tool output uses the same projection and retains raw data in its internal audit. Preserve attempt, official batch surrogate, objective, training count and available per-skill aggregates. Never change the best-selection criterion or historical manifest.

Production now assembles chronological same-round committed revision summaries, binding link hashes, parent program/batch, measurement scope and successor. The latest prediction-versus-measurement is R1; older summaries are H1; the retained best is R2. Teacher guidance requires reviewing prior changes and predictions against measured skill/macro deltas before choosing the next bounded edit. Missing measurements remain unavailable; predictions/opinions are not facts, and H1/R1/R2 cannot replace current finding citations. Different-round/model measurements are not carried forward as current evidence. No-trace retains permitted aggregate memory without sample/node paths or trace-derived free-text predictions.

Large opinion catalogs use an explicitly incomplete first-opinion-per-supported-skill/category view; full reports stay coordinator-side. Distribution context uses labeled numeric tables without dropping cells. Revision form identity binds the aggregate-revision-memory-v1 context and actual fact/guidance content. The bundled prompt resource hash is unchanged. Existing published NICE/dev/flow/cache assets remain authoritative and are not regenerated for this repair. An actual ContextBudgetExceeded stops identical Lopt outer retries after recording the first failure; the wire guard remains enabled.
# 2026-12-25 Autonomous oldest-history eviction before dispatch

Per the user's explicit instruction, fixed-size summaries are followed by actual-wire budget adaptation. fit_messages removes one oldest optional H1 revision summary per failed count and recounts the full request, including tools and reserved output. Protect the latest R1, current numeric findings, R2 aggregates, legal choices and answer schema. If R1 has no previous-attempt anchor, protect the newest available H1 summary. Legacy referenced work.history likewise loses one oldest entry at a time before teacher guidance. Existing read-only exchange removal keeps complete tool-call/result groups.

Eviction changes only a local presentation copy; full history and publication assets remain unchanged. history_retention identifies omitted attempts; context receipts retain removed-row hashes and before/after token totals. The fitted visible card gets a new card_hash, and Smol records that actual card/messages/retention in guided wire rather than the original untrimmed card. Form/source identities still bind the complete authoritative input. Adaptive fitting performs no additional model requests or token billing. If mandatory context still cannot fit after optional history is exhausted, the request is refused before dispatch and identical outer retries stop.
# 2026-12-25 Baseline robustness/upstream alignment fixes

- UDS/LESS checkpoint save callbacks forward only arguments accepted by the actual HF Trainer parent (transformers v5.22 `_save_checkpoint(model, trial)` has no metrics parameter); real parent errors propagate unchanged.
- UDS candidate rows record `manifest_index` consumption evidence and non-model batch keys are removed before compute_loss. UDS tensor selection uses torch SVD/FastJL with the same seeded masks; numpy path remains for explicit CPU/synthetic use. Token-budget mid-epoch consumption validation remains a known limitation for later work.
- Superfiltering records per-sample invalid score rows instead of aborting the whole selection; upstream `< threshold`/descending/top-K semantics remain. NICE rejection denominator is retained-rollout count and sign-check recomputation accumulates raw gradients before a single projection/normalization, matching upstream/collector.
- Selection identity binds tokenizer/template hashes from manifest or row `length_tokenization`, plus method dependencies (scorer/proxy, feature manifest, warmup checkpoints/weights, Claude task/features, AutoSelection features/materialization). Mixed templates fail closed. Old artifacts with empty tokenizer/template identity are legacy and require republication for reuse.
- LESS upstream example hyperparameters (LoRA dropout 0.1, LR 2e-5, max length 2048, seed 0, accum32, warmup_ratio 0.03) are not silently adopted; current short-test values remain approved protocol deviations.
# 2026-12-25 Two-step bounded Lopt revisions and lightweight history

The server's inner_revision repeatedly put token_shares in answer.skill. The public revision schema mixed every edit family with mostly optional fields, and outer retries could reopen an exhausted inner correction budget. Replace the public form with revision_choice followed by revision_parameters. Choice selects one finite, current-parent-bound action ID; parameters exposes only that action's required fields. The coordinator owns edit/skill/node/parent/seed/wiring fields. KEEP remains an explicit model decision with a separate short reason; it is never an automatic fallback after invalid output.

Allocation uses explicit donor/recipient/amount transfers. Code computes net shares without renormalization and checks positive amounts, distinct skills, unique pairs, acyclic plans, effective fixed-policy share bounds, current evidence for every affected branch, and the original complete-program validator. Any allocation has an acyclic net representation with at most skill_count-1 transfers. Numeric/program validation and acceptance semantics remain unchanged. Node details are focused to the confirmed skill, with an explicit evidence-view declaration and unchanged full coordinator authority. Field guides explain units, ranges and ownership before each call.

Historical role cards now contain only previous_attempt, phenomenon and revision. Phenomena come from checked measurements; revisions come from bound before/after program differences. Do not place model-written change_summary/hypothesis/expected-flow paragraphs in history. Full original reports and predictions remain in immutable audit artifacts. Latest feedback stays R1, older optional summaries H1, retained-best aggregates R2. Existing oldest-first actual-wire history eviction remains active.

Revision citation/support validation now uses one finding-owned revision_evidence_index in both form and parent validation. Missing redundant observations can be derived from findings; an explicitly contradictory/orphan/duplicated support index is rejected before HTTP. This closes a reproduced case where a legitimate findings-only/no-trace answer passed the form but could never pass the parent validator. Exhausted correction and coordinator-precondition failures stop identical outer retries; no invalid program is promoted or silently changed to KEEP. Both accepted substeps are durable and restore through their independent provider receipts. New work declares action-choice-then-bound-parameters-v1; old experiment/NICE/cache assets are not migrated or rewritten.
# 2026-12-25 Lopt terminal rejection diagnostics

LoptRevisionBlocked preserves its structured attempts and includes a bounded nested backend message in its terminal exception. Generic Role backend call failed wrappers no longer hide the actual correction rejection. This changes diagnostics only; no correction budget reset, asset recomputation or strategy fallback is introduced.

# 2026-12-25 Non-noop revision teaching and precise repair

Server evidence showed two identical NLL interval submissions [0,3], not the prior skill/token_shares confusion. Keep rejecting no-op revisions, but report the controlled field and exact old value rather than a generic answer object. Parameter-stage teaching distinguishes old parameters from new values and explanations from actual changes. Revision presentation contract v2 changes the form identity so exhausted older presentation state is not silently reused. No strategy is auto-selected and no correction budget is increased.

# 2026-12-25 Leval required-array repair contract

The server rejected a missing report.hypotheses array. All Leval prompts now explicitly distinguish empty arrays from omitted keys, enumerate the five required report fields and define their types. Corrections request a complete corrected answer, preserve valid citations and forbid inventing hypotheses merely to fill a list. The report-field presentation identity changes to explicit-required-arrays-v2; report schemas, numerical semantics and retry budgets remain unchanged.

# 2026-12-25 Scoped training authorization and later-round focus

The first server round completed all five inner attempts before the frozen approved=false training config reached ServerBackend. Explicit authorize_framework_training.py --approve writes a run-bound/config-hash-bound authorization, using the persisted effective trainer invocation. It does not edit frozen configs or grant Full/other-profile authorization. training_spec resolves approval from that receipt for the dual4090 profile only. Existing approved=true semantics remain. The receipt remains operator authorization, not evidence of successful training.

A round in_progress marker can precede any native launch. Only the scoped dual4090 recovery with an exact frozen invocation, no training-job.json and no nonempty native training directory may return not_started. Any launch marker or partial output retains strict checkpoint recovery; no deletion or silent restart. v1 input/order/row/model checks still precede backend calls.

User requires rounds 2/3 to focus instead of repeating all-skill coverage. For multi-skill catalogs, new policy selection schemas cap selected count below catalog size, teacher explicitly uses accepted-model feedback, and both guided compilation and production policy validation reject all-skill selection. Non-strict fallback cannot silently restore full coverage. Existing R1 policy and NICE assets remain unchanged. One-skill catalogs are exempt; multi-label samples may incidentally carry other labels. Fixed quota feasibility remains mandatory and no subset is chosen by code.

# 2026-12-26 Native training arguments and pre-Trainer recovery

The server's first LoRA training launch failed at cfg['logging_steps'] while constructing TrainingArguments, before Trainer existed. Native argument projection now defines logging default1 without inserting fields into old job/config identities, resolves the internal AdamW family alias adamw to adamw_torch, and validates required native keys/types/geometry in the parent spec builder. The actual HF TrainingArguments constructor executes in the child before dataset/tokenizer/weight work. New bundles explicitly declare logging_steps; old frozen bundles are not regenerated.

Also found single-rank LoRA inherited group_by_length sampling despite exact manifest-order requirements. LoRA now uses sequential manifest positions in both TrainingArguments and the actual sampler override. Rank0 binds a data-order hash/length contract after validating native job identity. Previously started LoRA checkpoints without that proof are refused, never relabeled; Full sampling remains unchanged.

recover_framework_pretrain.py supports only the observed logging_steps pre-Trainer failure: validate the exact native/launch job identities, selected data hash, scoped immutable failure log and attempt hash, exited process, no completion/checkpoint/state/consumption or training-start events. It publishes a one-use proof, preserves all files including Arrow/tokenizer caches and failed costs/logs, and performs no GPU work. Backend revalidates it before returning pretrainer_failed, then consumes it just before dispatch. Consumed proofs return to ordinary strict checkpoint recovery; they do not authorize another fresh start. No configuration/hyperparameter/best-manifest mutation.

# 2026-12-26 Canonical trained ModelRef handoff

Server round1 completed all31 steps and native completion/consumption before V3 rejected Trainer model_hash versus parsed ModelRef. Backend's historical checkpoint digest (root/parent/files) and canonical ModelRef digest (base/revision/tokenizer/parameterization/adapter) are different identities. BackendTrainer now derives the child ModelRef from the pinned parent plus actual checkpoint fingerprint and returns its model_hash consistently in receipt/wrapper fields. Historical checkpoint digest remains checkpoint_identity provenance; native checkpoint/complete/cost/job bytes are not migrated or rewritten. Real typed parent wrapper mismatches are rejected before materialization/training.

ServerBackend.verify_model verifies canonical typed records against actual base/adapter/checkpoint bytes, pinned binding root and wrapper fields. Its untyped ordinary/legacy branch retains original meaning. This also fixes later-round parent verification/resume. V3 keeps the strict ModelRef guard and registers child canonical/artifact keys to the adapter/checkpoint path, never the frozen LoRA base path.

Native Trainer adapters do not contain the custom self-curate-lora.json used by private PEFT branches. PeftModelStore may read this format only through an explicitly registered reference: exact adapter fingerprint, frozen approved native job, completion job hash and checkpoint membership, training-data hash, frozen parent ModelRef, unchanged native PEFT settings/targets and independent consumption proof are required. No custom metadata is fabricated inside old checkpoints. Original custom adapter metadata remains required and checked on that format's path. Registered fingerprint never overrides the requested ModelRef adapter_hash.


2026-12-26 Dual4090 refresh recovery. Worker refresh may reuse a completed matching publication across rounds after plan, model, history, computation and artifact validation. Explicit first-round reuse remains mandatory when requested. Idle service cleanup skips redundant after-stage/close waits. Stage release still requires free GPU and memory, records blocked PID/free memory in failure evidence and preserves the primary exception. Local runs/release26/check.py uses simulated NVML and a stub publication loader. Server GPU and cache bytes unverified.

2026-12-26 GPU0 existing-state launcher defaults DUAL4090_AUTO_MEMORY=1 only for serial resume after bootstrap. Set 0 for exclusive mode. Only identifiable other-UID compute PIDs may coexist. Minimum 13 GiB free at admission, vLLM fraction capped by free minus 1.5 GiB over total, prefill capped at 512/1024 below 16/20 GiB. CUDA child allocator reserves 1 GiB margin from available VRAM. No guarantee of peak fit or live resizing. Context, training geometry and experiment identities unchanged. runs/adaptive26/check.py and runs/release26/check.py use synthetic CPU mocks only.
2026-12-26 GPU0 serial adaptive resume defers initial adapter preload. Runtime context now capped below frozen 32768 using observed Qwen3-4B KV cost 4.5 GiB per 32K and 8.9 GiB estimated non-KV budget. Service validation and role token accounting use the effective ceiling. No mandatory request truncation. Local mocked runs/startup26/kv.py and check.py passed, real vLLM fit pending.
2026-12-26 ServerPolicy reopens only cited policy inputs from the production artifact registry before saved decision validation. Check run/round/model/stage/kind/role/path/content and derived artifact ID. No model dispatch for completed policy+program. Synthetic CPU runs/policy26/check.py reproduced the old failure and passed three rounds plus 24 rejection cases. Server artifacts not accessed.
2026-12-26 Existing dual4090 NICE runs may explicitly opt in via DUAL4090_CALIBRATE_RUN equal to the absolute BUNDLE_DIR/run for this invocation. No change to frozen bundle or initial supply precheck. Check accepted scoring asset before later skill policies and again at NICE. Existing verified assets/imports first. Missing assets require exact M0 calibration data and configuration hashes, 600 rows x 4 epochs, original exclusions and schedule, explicit per-model opt-in record, managed worker and existing cost journal. Use original adapter for PEFT bootstrap and register the accepted native reference for frozen scoring. See runs/scoring26/REPORT.md for CPU-only evidence.


### 2026-12-26 NICE 评分前恢复与后续轮方针

NICE 在 Adam 资产核验和搜索对象构造后、首次评分前写进行中记录。仅对经核实的历史评分前缺资产断点提供一次恢复。后续轮按可改善空间选技能，下降不构成选择条件。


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

????????????????????????????????????????????????????????????????????????????????????????????? NLL ? entropy???????????

????????????????????????? 5 ?????????????????????????????????????????????????

Leval ? Lopt ????????????????????????????????????????????????????????????


Focus28 turnover gate compares unique batch members against earlier complete selections within the frozen round. Below 10 percent new members is rejected before NICE and returned through bounded Lexec-to-Lopt feasibility repair. Order-only changes count as zero. Node differences are evidence of output effects, with causal limitations when inputs change or length filtering is deferred. Historical diagnostics and failed executions use scoped receipts and bounded role summaries. Local CPU verification only.


2026-12-28 EXP002 site handoff and bound CPU/API labeling entry added. Three models, LR5e-6; Coding/IF10% one epoch; old Numina10% two epochs. Completed Random/Full reused, Claude deferred, ablation/dynamic scope pending. See HANDOFF_EXP002_20261228_ZH.md and EXP002_LABELING_LAB_ZH.md. No remote/API/GPU execution performed.

2026-12-28 Optional LengthSelect ranges accept null and normalize [null,null] to inactive. All-inactive operator, reversed, boolean and negative bounds remain rejected. CPU targeted checks passed. No server execution.

2026-12-29 Shared repair-facts-v1 added for schema and form-semantic correction. See CORRECTION_GUIDANCE_ZH.md. CPU checks only; automatic replanning state transition remains pending.

2026-12-29 Known Lopt NOOP_EDIT correction exhaustion now persists an inner-search stop and retains evaluated historical-best selection. Other failures remain fatal. Wrapper CPU checks and compilation passed; full restart/server validation pending.

2026-12-29 EXP002 AutoSelection controller explicitly uses OpenCode Go deepseek-v4.1-flash; budgeted production client supports stable session and disabled thinking. Historical Qwen3-4B SAE source recovered; revision/hook and other-model assets remain unverified. No API/GPU/download execution.

## 2026-12-29 EXP002 baseline orchestration, config materialization, API authority and SAE contracts

- Materialized new configs `configs/ordinary/exp002_formal_20261228_three_models{,_knowledge_forms}.json` (old configs untouched): models Qwen3-4B/Llama-3.1-8B-Instruct/Mistral-7B-Instruct-v0.3; LR only 5e-6; Coding OpenCodeInstruct 10% 1 epoch, Math old NuminaMath-1.5 10% 2 epochs, IF UltraIF 10% 1 epoch; 7 active baselines (Claude deferred; ablation/dynamic deferred). `exp002_formal` now supports per-dataset epochs (global subset_epochs fallback) and records exact floor K/three-round quotas from the frozen legal pool after dev/test/quality/common exclusions.
- AutoSelection formal orchestration: `_ensure_selection` routes prepared jobs to the dedicated `run-autoselection` CLI (upstream MCTS + three official agents + candidate-SFT broker), never generic `select --mock`; published `baseline-selection-v1` receipt/selected_ids/artifact are strictly imported and validated (model, pool, quota, order, feature identity, seed/budget, synthetic marker). Missing assets block only that method; explicit reduced no-SAE operator mode is labelled and cannot be called full original AutoSelection. Local policy failure/truncation is persisted as `search-stop.json`/`search-stop` state and reuses historical best without automatic retry; identity/evidence/asset tampering blocks.
- API authority unified in `api_config`/`agents_factory`/CLI: OpenCode Go exact `deepseek-v4.1-flash`, stable session, thinking disabled, shared budget; stale env overrides ignored; 429 Retry-After shared wait, disconnected unknown rows block, finish_reason/usage/model stored, budget rejected before HTTP. Loopback API simulation and independent raw-request audit passed; real capability request pending.
- SAE: expanded identity/validation/producer/consumer contract (`sae.py`) locks repo commit, weights SHA, model/revision, layer/hook, dims, architecture/top-k, normalization, target-vector hash and producer receipt; rejects cross-model/revision/layer/hash substitution, synthetic fixture in formal manifests, missing rows and out-of-range indices. Synthetic CPU producer->MONA->official consumer path passed; real weights for all three models are not downloaded locally, so weights SHA/hook/release acceptance remains server asset work and AutoSelection full-SAE combinations stay blocked until accepted.
- Local CPU contract/cross-process recovery/independent verification evidence and reports are under `runs/baseline-review29/`; no real GPU/FSDP2/vLLM/grader/API/training or research result is claimed.


2026-12-29 EXP002 model adaptation follow-up: Length uses each target model native tokenizer, with independent per-model selection keys (no cross-model subset reuse). Agent bundle materialization rejects missing guided profiles and mismatched hf/revision/family; non-guided non-Qwen requires explicit config. Existing Qwen-only Dual4090 guard is retained. Public SAE trees/configs inspected; Goodfire config.yaml is metadata rather than architecture, Mistral normalization/hook and Qwen single-layer file paths documented. See EXP002_MODEL_ADAPTATION_20261229_ZH.md. CPU config/static checks in runs/model-adaptation29/checks.json only; no real tokenizer/model/GPU/SAE execution. Previous delivery manifests do not cover these updates.


2026-12-29 Remaining IF labeling can explicitly use DeepSeek official deepseek-flash with thinking disabled and 32 workers (supported range 1..64). --reuse-from validates old pool/taxonomy/context identities and imports only valid original-provider receipts without rewriting provenance; new responses use a separate output binding. Origin-specific progress/token accounting added. See EXP002_IF_DEEPSEEK_ZH.md. Synthetic CPU resume check passed; no real API/server execution.

## 2026-12-29/30 EXP002 8xH200 readiness follow-up (local CPU only)

- Baseline: fixed `_build_baseline_config` cfg_method ordering bug; dataset-scoped Superfiltering/GIP-SC selection keys now include producer identity; 3x3x7 synthetic plan (63 jobs) and consumer checks documented in `BASELINE_MATRIX.json`; verified Superfiltering shared-once CLI hit across 3 models, Length synthetic consumption chain/cross-model reject, LESS/NICE pure-numpy consumers/no optimizer step, UDS online no-static-exact-K, GIP missing-vector gate, AutoSelection dedicated upstream command/policy block.
- Merged labels: new `exp002_merged_labels.py` explicit `exp002-coding8-if6-v1` consumer (manifest/file hashes, version/catalog/source taxonomy, ID/content/source/context join, original→merged mapping dedup, needs_review/empty/exclusions, IF task-only default excluded from training+selection, versioned skill prompt table/dev plan/audit/manifest); `labels_apply` rejects merged bundle; `framework_prepare` validates single label version/catalog. `LABEL_CONSUMER_MATRIX.json` + synthetic positive/negative evidence.
- Resume: `resume_perf.py` in-process RecoveryIoCache (no persistent index; new process re-verifies; explicit verify_unchanged), integrated into v3_production/v3_experiment state/refresh/flow/evidence reads; StageHeartbeat immediate start + ~30s real heartbeat + exception cleanup; `RESUME_PERFORMANCE.json` before/after same synthetic input counts/wall/consistency and search-feedback classification (NOOP/exhaustion/infeasible/turnover bounded; identity/evidence fatal; no-feasible-best explicit stop).
- H200: `h200_orchestrator.py` site-probe validation (no assumed H200 specs/throughput), 2x4 and 1x8 layouts, global32 geometry, explicit UUID leases/ports/process ownership, DAG queue/shared-asset single producer/queue/cancel/orphan boundary, short-test layout selection + verified OOM fallback; `H200_SCHEDULER_PLAN.json` and CPU simulations.
- New process combination recovery (selection publish→crash before train→partial eval→complete→zero-work→tamper refuse) and independent raw verification passed/recorded under `runs/exp002-h200-readiness29/`. Server handoff `HANDOFF_SERVER_CODEX_ZH.md`, `LORA_RESUME_ZH.md`, separate minimal upload manifests/SHA256 for H200 formal and old LoRA resume. No real GPU/API/weights/formal experiment executed; old configs/evidence preserved; prior 17/40/67 manifests superseded.

## 2026-12-29 EXP002 model adaptation implementation follow-up (CPU contracts only)

- Length end-to-end identity implemented: new `length-asset-v1`/`length-binding-v1` (`baselines/length_identity.py`) binds model key/HF model_id/revision/family/field, tokenizer files/tokenizer/template hashes, pool+rows/row/content hashes and per-sample `answer_tokens`; explicit `--length-asset` CLI; synthetic assets blocked in formal; per-model selection keys with `length_identity_hash`; selection/receipt/materialization/`length-consumption.json`/training order/branch receipt/state all bound; missing asset blocks only that model combination, cross-model/tamper/character-length/order negatives rejected. Only synthetic tokenizer fixtures and MockBackend were run; real tokenizer/length assets remain site work.
- Three-model agent adaptation: new explicit configs `exp002_agent_{qwen3_4b,llama8b,mistral7b}.json`, `guided_acceptance_knowledge_forms_{...}.json`, and new `exp003` dual4090 config; old configs preserved. `framework_three_model.py` supplies per-model validation/startup plan/bundle route check (explicit `execute=True` only); `framework_dual4090` remains a Qwen-only guard, not a three-model launcher. SmolClient no silent Qwen fallback, non-Qwen no thinking kwargs, unconditional `parallel_tool_calls=false`, Mistral 9-char native IDs uniqueness and call/result pairing, strict rejection of incomplete/unknown tool calls, array arguments and multimodal content. Correction errors include forbidden value, legal/required fields, modifiable scope and immutable fields from current form schema; finite correction exhaustion stops branch and preserves evaluated historical best. Recovery keys include model_profile/model_family/card schema. Fake tokenizer/loopback evidence only; real vLLM/Llama JSON array/Mistral ID behavior pending site.
- Framework/ablation audit: ablation outer-round jobs now use `framework_epochs_per_round` (default 1) instead of dataset subset epochs (Math=2); static baseline SFT keeps Coding/IF 1, Math 2. Synthetic three-domain plan verifies 12 ablation jobs share model/pool/quota/training/role protocol/history/eval paths and differ only in explicit variant switches; final benchmark hidden from selection and role context. Ablation/dynamic scope remains deferred pending user; not claimed aligned/started.
- API policy separated: `configs/ordinary/api_services.json` is the authority; OpenCode Go is an unapproved outdated candidate (`approved_for_use=false`) with latest support notes (429 shared workspace/model request limit; Go for coding agents not scripted batch; training/distillation terms separate). Formal/baseline templates reference policy, drop active provider fields, ignore legacy fields, never auto-switch providers; unapproved use blocked before directory/HTTP; `ApiBudget` ledger remains independent. Loopback checks only; no paid/provider call. `docs/API_CONFIG_ZH.md` updated to supersede the earlier unified-Go wording.
- SAE source audit: `sae_asset_matrix.json` separates historical link observation, config match, real load and real feature acceptance; weight SHA-256 not locked; fresh local network revalidation failed (timeout), no weights downloaded. Qwen TopK k16 layer22 with unproven hook/normalization/author revision; Goodfire Instruct layer19 L0≈91 not fixed top_k, config.yaml is wandb metadata, removed features disclosed; Mistral JumpReLU layer22 with expected_average_only_in/prepend_bos=true/center_writing_weights=false, license/author unverified, never TopK loader. Synthetic identity contracts passed; real loaders/state_dict/hooks/features/MONA pending site.
- Evidence/delivery under `runs/model-adaptation-review29/` (`REPORT_ZH.md`, layered `results.json`, `model_agent_matrix.json`, `sae_asset_matrix.json`, `framework_ablation_alignment.json`, independent raw verification 7/7, server handoff, upload manifest + SHA-256). Old `runs/baseline-review29/` evidence remains unchanged; old upload manifest is superseded for repo files changed here.

2026-12-29 IF empty-constraint task annotation: added prepare_if_empty_tasks.py and docs/EXP002_IF_EMPTY_TASKS_ZH.md. Validated original receipts select empty constraints into a separately bound task-type archive; original constraints remain unchanged. No training/selection consumer enabled. Preparation is CPU-only; real API annotation requires the server execution command.


Local synthetic CPU verification for IF empty-task preparation passed: empty selection, current-to-prior receipt fallback, missing/invalid exclusion, existing-output refusal and tampered-context rejection; evidence runs/if-empty-task-8gqtvgyb/checks.json. No real API/server annotation executed. User clarified these are ordinary corresponding task skill labels; exclude those new skills when training later, rather than treating empty labels as intrinsically bad data.


2026-12-29 User-authorized small-category merge delivered as opt-in exp002-coding8-if6-v1, configs/ordinary/exp002_merged_skills_v1.json. New exporter reconstructs source-bound original receipts, maps/deduplicates skills, retains originals/review/empty/exclusions, publishes checksum manifest and ZIP with measured bytes. Optional IF task archive remains a separate task_* dimension with training/selection disabled. Legacy taxonomy and global skills configs retain original meanings. Interface docs/EXP002_MERGED_LABEL_BUNDLE_ZH.md. Synthetic CPU checks passed: runs/if-empty-task-ceowvtvr/merged-checks.json and runs/if-empty-task-8nmg3upb/supplemental-checks.json; no API/server export or formal label conversion claimed.



2026-12-29 User requests a unified DS work order covering EXP002 baselines, framework/ablation, restore performance and an 8xH200 execution site. See HANDOFF_DS_EXP002_H200_20261229_ZH.md. Preserve research recipes and global batch32; compare verified 2x4 and 1x8 topologies via site measurements, schedule independent DAG jobs with exclusive UUID/port leases, reuse identity-matched assets once. New Coding8/IF6 label consumer integration included. Ablation scope, dynamic design and controller API approval remain explicit pending items; no GPU/API execution authorized by this documentation delivery. Old LoRA resume patch and H200 full-SFT release require separate manifests.


2026-12-30 DS incremental work order: HANDOFF_DS_EXP002_EXECUTION_CLOSURE_20261230_ZH.md targets real H200 subprocess execution (current orchestration CLI plan/simulate is not proof of an executor), baseline asset producer-to-consumer closure, experiment design locks, budget/comparability/benchmark protocol audits, merged-label and agent linkage, and identity-bound reuse. Existing CPU evidence remains read-only. New evidence runs/exp002-execution-closure30/. No live GPU/API or research configuration change performed; running LoRA must not be hot-overwritten.


2026-12-30 User requested immediate reuse of completed results after device-switch authorization failure. See LORA_DEVICE_RESUME_FIX_20261230_ZH.md: scoped serial-training device bindings retain original authorization and per-round request hashes, route physical execution separately, and preflight verifies all other config fields unchanged. resume_gpu defaults to consumed refresh audit (plan/result/records checksums); unused per-sample scoring archive audit is explicitly deferred, full remains opt-in. CPU synthetic CLI/proxy/backend and negative checks passed in runs/training-device-fix30/. No real GPU/server execution. Earlier instruction to defer unrelated performance work remains in force; GPU lease front-loading is not implemented by this patch.

2026-12-30 EXP002 execution-closure30 local delivery: added real-OS-subprocess durable H200 executor (`h200_executor.py`, single-writer lease, lane UUID/CUDA_VISIBLE_DEVICES/port/runtime/bindings dirs, PID+birth journal, cancel owned subtree, completed-state zero work, tamper refusal), active merged-label configs `exp002_formal_20261230_three_models{,_knowledge_forms}.json` (old configs unchanged), `exp002_label_linkage.py` integration in formal/framework with eligibility filtering and dev-plan linkage, `exp002_design.py` design-lock/comparability/protocol/reuse/pass@k export, `exp002_producers.py` Length asset CLI, `sae_loader.py` architecture-aware loaders/features/MONA, `exp002_agent_linkage.py` round guidance/history/receipt integration in `v3_production.py`, optional unapproved `deepseek_official` API profile with thinking-off model ID and cache-token ledger compatibility, and `framework_prepare.py` merged-only changes. Evidence in `runs/exp002-execution-closure30/`; main protocol: Qwen AIME table pass@1, Llama/Mistral pass@8, HMMT Feb2026 formal protocol retained but paper table excluded, Math 2K vs framework K exposure kept as research pending. No real GPU/API/formal experiment executed; LoRA-running modules not hot-overwritten (separate `LORA_INCREMENTAL_MANIFEST.json` + compatibility check).

2026-12-30 EXP002 release fixes: DeepSeek official optional profile updated to documented current model `deepseek-flash` (V4.1-Flash-1214) and explicit request-body `thinking.type=disabled` on controller, budgeted LLM client and three-agent paths; model-name blacklist removed, response model/reasoning tokens/cache hit-miss tokens/pricing source separated in ledger, unapproved status and budget contracts retained, Go unchanged/unapproved. Refreshed H200/LoRA complete+incremental manifests in `runs/exp002-release-fixes30/`; minimal deployment-directory closure verifies old 8-file LoRA package fails without `exp002_agent_linkage`, 8+supplement and with-deps 10 and new manifests pass ServerPolicy round-2 capability/initial-program path; latest device authorization separation and consumed/full refresh audit scope revalidated on CPU synthetic fixtures (GPU0 auth / GPU6 old request / GPU2 execution, original bytes unchanged; consumed only verifies consumed published files, full explicitly audits all archives). Old 119-file H200 manifest retained but superseded; no real API/GPU, no hot overwrite of running LoRA.


2026-12-30 User confirmed formal ablation/full framework training follows domain epochs (Coding/IF1, Math2); lab LoRA frozen recipe stays unchanged. Ablation scope Qwen3-4B + Coding. Dynamic value design explicitly confirmed Qwen/Coding, delta NLL M3-M2, four fixed groups each5%, same subsets trained independently from M2 and M3 (8 branches). New opt-in protocol configs and _framework_epochs dataset policy added; CPU resolver/scope checks only in runs/exp002-protocol-update30/config_checks.json. UDS online k/candidate ratio is configurable; requested10% global/tail/restore budget assigned to DS, not yet implemented. Returned runtime5 ordinary package audit found0 NICE rows among435 metrics and0 NICE receipts among85 completed trainings; this is not proof NICE never ran elsewhere. Detailed implementation/verification work order HANDOFF_DS_EXP002_ABLATION_UDS_DYNAMIC_20261230_ZH.md. Old reported manifests do not cover current exp002_formal.py change; do not hot-upload to active LoRA.


### 2026-12-30 EXP002 protocol update30: epoch consumers, UDS 10% count budget, dynamic 8 branches

- Formal/ablation dataset-epoch policy (`framework_epoch_policy=dataset_epochs`, protocol revision `exp002-domain-epochs-20261230-v2`) now validated and propagated through formal plan, standalone bundle generator (`epoch_policy` from config), ablation plan entries/preflight, `_validate_ablation_bundle`, BackendTrainer training spec, summary and design locks. Coding/IF train 1 epoch per selected round batch, Math 2 epochs; three-round unique selection remains K=10%N split q,q,K-2q; Math cumulative exposures 2K, Coding/IF K; legacy `legacy_per_round` configs and old LoRA bundle/state meanings stay unchanged. Invalid policy/revision/scalar override/epoch values reject. Qwen/Coding framework v3 and ablation v3 now share a path-independent `framework_identity`; identity match is marked for reuse/no duplicate launch and verified source receipt is required.
- UDS: added versioned explicit global selected-count controller `baselines/uds/budget.py` (K=floor(N*rate), configurable rate/K, strict rate/K rejection, deterministic per-pass candidate shards without duplicate/omission, rank cap allocation with DDP tail/inert sentinel handling, per-rank checkpoint state including queue/budget counters and coverage, tamper rejection, chunked scoring/forward equivalence, output exposures/tokens/extra-forward/cost pointer/stop reason). Formal UDS plans now use candidate group 10 / selected 1 (template 2-of-2 is not 10% and is overridden), Math 2 passes, global selected count gate, token accounting recorded not gating. Explicitly an engineering adaptation relative to upstream UDS; online utility/diversity/queue preserved. Real UDSTrainer and synthetic MockBackend consumer both wired; actual GPU/token/cost/resume numerical acceptance remains site work.
- Dynamic value: new `exp002_dynamic.py` freezes confirmed Qwen3-4B+Coding design (same formal run actual accepted M2/M3 full-SFT parents read-only, common unseen eligible TRAIN pool with exposure-history verification, ?=assistant-token-mean NLL(M3)-NLL(M2), K=floor(0.05N), mutual-exclusive nll_down/nll_up/stable + independent random(seed42) with overlap/Jaccard, 4x2=8 independent fresh-optimizer branches with same manifest/order per group, no chaining/promotion, final benchmark isolated, recovery zero duplicate, tamper/identical-parent rejection) with plan/select/run-branch/summary CLI and H200 DAG adapter (parents -> select -> 8 parallel branches -> summary). Reuses ordinary backend training/evaluation interface. Site assets/parents/pool/scores/GPU remain pending_site; confirmed design is not marked pending.
- NICE returned package read-only audit: 435 metrics/results rows and 85 training receipts and frozen plan 102 branches are ordinary only; NICE rows/receipts/branches=0; SHA256SUMS 858/858 verified; package absence does not prove NICE never ran elsewhere. Added senior read-only inventory/export handoff with statuses 1-6 and identity-compatibility rule; no rerun/no historical rewrite.
- New local CPU/synthetic evidence lives under `runs/exp002-protocol-update30/` with refreshed design locks (confirmed research pending removed; HMMT historical check and real site pending retained), requirements matrix, H200 scheduler plan/execution handoff, separate complete/incremental H200/LoRA manifests + SHA. No real GPU/API/container/weight/formal research execution; running LoRA must not be hot-overwritten.


2026-12-30 User prioritizes preserving an expensive H200 allocation across recoverable task failures. New DS P0 work order HANDOFF_DS_JOB_RESILIENCE_20261230_ZH.md requires launch-readiness, supervisor/scheduler/worker failure isolation, durable bounded in-allocation retries and fault drills. Source inspection found dynamic production worker and exp002_dynamic._load_backend still unconditionally reject non-synthetic execution; real site adapter integration remains a code gap, not only an asset gap. Current executor failed-task requeue is primarily on resume and final failed status can exit parent CLI nonzero. No runtime code change or real GPU/API run in this task; existing reported synthetic success is not a guarantee of allocation survival.


2026-12-30 User clarification supersedes allocation-survival objective: cluster errors may terminate jobs and require requeue. Focus on baseline true execution readiness, prelaunch checks and complete checkpoint/asset/partial-eval recovery after requeue. HANDOFF_DS_BASELINE_RESUME_FINAL_20261230_ZH.md is current DS work order; it replaces mandatory resident supervisor/same-parent-PID requirements in HANDOFF_DS_JOB_RESILIENCE_20261230_ZH.md. No runtime code/GPU/API changes performed. Real dynamic backend adapter gap remains explicitly identified; baseline reliability has priority.


2026-12-30 User requires a standalone EXP002 server-Codex handoff in EXP001 delivery style, including exact use of the two Coding/IF merged-label ZIPs. HANDOFF_DS_SERVER_DELIVERY_DOC_20261230_ZH.md specifies self-contained authoritative parameters, safe ZIP/domain/manifest verification and identity-bound import into existing frozen pools, asset reuse, H200 launch/smoke/resume, result return, and separate code overlay if server lacks runtime changes. DS must exercise document commands in an isolated synthetic deployment and not require reader to traverse development audit history. No real ZIP names/hashes or site paths invented; no runtime change/GPU/API execution.


### 2026-12-30 EXP002 baseline-resume-final30: real baseline chains, launch-check, full-stage resume, dynamic backend routing

- Seven baselines: added CPU-only launch-check (`experiments/ordinary/baseline_launch_check.py`) with per-method code/entry/dependency/runtime/bindings/assets/approval/path checks; site gates (`site_asset_missing`/`approval_pending`/`runtime_missing`) remain distinct from code/config/dependency/path errors. Length/Superfiltering/LESS/NICE/GIP-SC/UDS pass formal CLI/producer/selection/online-hook/MockBackend training/eval/summary in explicit synthetic CPU fixtures; AutoSelection real API remains approval/capability pending while loopback search state/budget/ledger resume is tested.
- Asset/selection resume: selection publication requires `complete.json` checksum/identity; partial attempts preserved; Superfiltering per-sample score-part cache, LESS/NICE content-identity per-sample gradient partial cache (target features separated; NICE no optimizer.step), AutoSelection persistent search-state/log/ledger with `--resume` (budget/k identity checked).
- Training/checkpoint resume: `experiments/ordinary/checkpoint_manifest.py` adds checkpoint manifest (model/adapter/optimizer/scheduler/RNG/global step/epoch/sampler/cost/UDS per-rank states, file hashes), validation, newest-corrupt fallback to older valid checkpoint with quarantine/preservation, explicit initial restart when no valid checkpoint, science identity separated from GPU UUID/device history, same-world/topology device change allowed, world/topology/data/manifest tamper refused, resume receipt/history, retry counts not reset. Checkpoints saved only at optimizer update boundaries; uncommitted microsteps replay/not claimed restored. Configurable checkpoint interval validated.
- Eval/summary resume: sampling pass@k partial draws cached by fixed seed/temperature identity; grader task/shard/benchmark partial reuse with failures preserved and no complete average until all parts complete; branch eval partial benchmark error retained and only missing benchmark resumes; completed state zero work; tampered saved result/receipt refused.
- Dynamic experiments: `exp002_dynamic.build_backend_from_runtime` supports explicit runtime/bindings/ServerBackend construction (missing runtime explicit error; synthetic plan cannot build real backend); `h200_executor` dynamic select writes selected-plan, branch consumes selected-plan and real backend builder, summary consumes selected-plan (fixed selected-select `out` overwrite and summary unselected-plan bugs).
- Added fault classifier `baseline_faults.py` (OOM/401/429/service_exit/grader/io/integrity; preserve artifacts; retry/budget not reset). New local evidence/delivery lives under `runs/exp002-baseline-resume-final30/`; old run evidence retained read-only; no real GPU/API/container/weights run. LoRA-compatible shared changes are incremental and `do_not_hot_overwrite=true`.


2026-12-30 EXP002 final delivery v3: user requested no new Initial/Random/Full execution and final-M3-only benchmark evaluation for ablation/full framework. Added opt-in exp002_release_{baseline,framework,ablation}_20261230_v3 configs; reuse_only Initial refuses missing receipts before backend startup, ablation benchmark_policy propagates into generated plan and final-only summary; legacy defaults unchanged. Formal _execute_ablation_job already evaluates verified final model after V3 completion. Math native-map-v1 compact source-bound mapping recovered from returned final-data:43125 IDs/6 observed skills/3782442 bytes; old model-specific lengths removed, explicit apply script validates ID/content/source, no raw conversations included. Authoritative server handoff HANDOFF_EXP002_H200_SERVER_ZH.md includes assets reuse/new labels/SAE/probe-resume/full-SFT/dynamic protocol. OpenCode paid Models catalog200 but one minimal inference402; no inference success or AutoSelection ready claim. Secret in ignored configs/local only, excluded from code/label packages; no GPU/formal training executed. Release evidence/manifests under runs/exp002-final-delivery30.


2026-12-30 API retest and Git delivery correction: user explicitly requires repository-delivered credentials and full source via GitHub. Credential stored once at configs/ordinary/exp002_controller_credentials.env (plaintext; keep repository private), no commit/push performed. Paid OpenCode endpoint402 explicitly says empty balance; Go endpoint200 stop, reasoning0. Actual project build_controller + BudgetedController + ApiBudget path also200/JSON/reasoning0, ledger persisted. Active release configs explicitly select Go controller-only scope, not batch labeling/distillation; no automatic provider switch. Math compact labels copied to nonignored configs/ordinary/exp002_assets for normal Git delivery; handoff updated. Prior paid-only blocked statement superseded.


2026-12-30 user final scope correction: public GitHub repository acknowledged (plaintext credential exposure explicitly documented). Baseline/full-framework reproduction may inspect locked upstream source and fix implementation bugs; unresolved bugs or design incompatibility may be skipped per job with preserved evidence/costs, never redesign a method or block independent jobs. Coding and IF exclude unrelated/failed/missing/task-only labels, but 10% quota is anchored to original frozen100k:K10000, rounds3333/3333/3334, not 10% of remaining eligible rows. Added opt-in selection_reference_count with separate reference_N/eligible_N and shortage refusal; UDS receives explicit K when original-pool quota applies. Math and legacy configs retain meanings.
