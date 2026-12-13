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
