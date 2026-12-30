# DS P0：实验故障不得轻易终止整机作业、丢失排队资源

> 用户随后澄清：不要求常驻 allocation supervisor。当前执行任务以 [baseline 与集群重排恢复最终 handoff](HANDOFF_DS_BASELINE_RESUME_FINAL_20261230_ZH.md) 为准。本文件保留历史设计背景；父作业常驻、父PID保持和同allocation自动重启不再是验收要求。

用户最新要求：正式实验启动后，单个算法/服务/训练分支出错不能导致8×H200父作业退出，因为退出后要重新排队。本轮直接实现和验收；不得声称可以防止断电、集群强制回收或所有硬件故障。严禁通过吞异常、假成功、无限重复训练、无限持卡或抹掉费用实现“不会down”。

遵守AGENTS.md，先读最近设计/进度与 runs/exp002-protocol-update30/ 的报告、实际代码与交付。本轮没有真实GPU/API，全部检查为真实OS子进程+合成CPU/loopback，保留旧证据，不Git操作、不热覆盖LoRA。

## 1. 已实查的两个P0缺口（不能再仅写pending_site掩盖缺实现）

### 1.1 动态真实运行入口仍是明确抛错

当前 h200_executor._formal_worker 的 dynamic_branch：allow_synthetic=False 时 backend=None，直接 raise ExecutionError('Real dynamic branch execution requires site backend integration')。
当前 exp002_dynamic._load_backend：非synthetic直接 raise DynamicError('real_backend_requires_site_bindings', ...)；CLI run-branch没有真实runtime/bindings适配。

这不是缺权重才能测的情况，而是代码入口未接通：真实M2/M3就绪后启动必然失败。请实现明确的ServerBackend/runtime/bindings注入，使用真实父checkpoint的ModelRef、data manifest、完整训练配置和验证/评测路径；读取selected-plan发布产物而非未选plan；实际branch输出能被summary消费。不要给用户留“到站点自行写集成”的缺口。

CPU合同使用注入的synthetic后台测试真实路由分支（明确标注），但生产接口不得退回MockBackend或默认synthetic。检查create-plan/select/run-branch/summary和H200 worker两条路径，不只函数直接调用。

### 1.2 工作者失败与父调度器退出

当前h200_executor对子进程失败设置failed；max_attempts重排代码主要在resume加载路径中。循环完成/失败终态后CLI可能return1；未分类异常经过finally会终止所有自有运行中子进程。需要验证实际行为并修复：同一父作业内有界重试，而不是父进程退掉后让用户重新提交。

## 2. 作业分层与失败域

- 外层allocation supervisor持有已分配资源，工作调度器/服务/分支作为可替换子进程。远程断线/日志管道关闭不应杀父作业。主服务/worker异常不能直接sys.exit父allocation。
- 子进程故障、格式错误、NOOP/不可行搜索、可恢复API/服务错误属于最小相应失败域。分支局部blocked/failed和dependent blocked与全实验状态分开，其他独立任务继续运行。
- 非法模型身份、损坏checkpoint/selection、数值NaN且不可恢复等不得当暂时网络错误无限重试；隔离对应分支、保留证据、告警。若共享根资产损坏，依赖组暂停且其他无关组继续。父作业进入可观察的paused/needs_action，仅在明确终止策略/时间预算达到后退出，不假称completed。
- 计划/全局配置无法加载、根运行锁冲突等在申请昂贵GPU前失败，不是进入死循环。全部成功可正常completed退出；用户cancel与集群SIGTERM遵从平台约定，先checkpoint/flush，不能拦截后无限占卡。

每个错误都持久化 machine-readable error_class、task/stage、retryable、attempt、cause、latest_checkpoint、next_action、retry_after、cost及预算。最终结果允许completed_with_failures，不能把部分失败写成completed并算全表平均。

## 3. 按故障类型处理

1. Lopt/Lexec/Leval：具体字段/禁值/合法范围的有限纠错；重复或无效策略由程序反馈。耗尽保留真正已评估可行最佳继续后续合法阶段；无可行候选只停止该搜索/分支。不得用随机或旧checkpoint结果冒充新成功。
2. 429/5xx/断线：尊重Retry-After+抖动和共享限流；不重置原预算。已发请求用量未知保留unknown并按原对账合同处理，不能盲目重发造成无界重复费用。401/402隔离API依赖分支并继续不依赖API的任务。
3. vLLM启动/端口/服务进程：明确自有PID+birth+UUID；有限重启并验证实际模型，清理本任务子树，不kill其他用户。稳定端点路由不同parent/reference必须有身份确认。
4. GPU OOM：回收自有服务、恢复已验证技术容量配置；micro/accum调节保持global32、token/mask/epoch/顺序合同。改变设备/拓扑前检查checkpoint允许范围；不支持时隔离，不能重写训练身份掩盖。
5. 训练进程崩溃：优先加载已提交完整checkpoint（optimizer/scheduler/RNG/sampler/UDS queue+预算），不重跑完成epoch；未提交部分回滚损失照实计费。原生训练已部分执行的跨GPU恢复不能偷用仅修复prelaunch授权的设备补丁。
6. grader/评测：每benchmark/shard保存回执，重试缺失部分，不重复已完成训练或已验证评测；部分官方grader错误不能让整个8卡作业退出。
7. 存储：原子写/完整发布标记、ENOSPC/短时I/O/文件句柄异常分开；不删除父模型/证据来腾空间。临时不可用暂停，权限/根数据损坏隔离；恢复按完整内容身份消费。
8. 超时/无进度：父进程存活心跳与真正训练/评分进度区分，记录阶段/step/文件/bytes/耗时。依据明示阶段超时和预算处理，不把耗时长就一律kill，也不无限等。

同一父作业内的retry计数在journal持久化，新worker/新scheduler恢复不重置。多次失败触发熔断，不立即全局退出；同一任务不能多进程同时恢复。暂停/等待有预算和时间上限、明确告警与续接方法，不无界持有整机资源。

## 4. 排队前的launch-readiness门禁

提供单条CPU-only命令验证所有拟启动的方法/模型/域/动态分支的真实适配器可解析，不存在生产路径NotImplemented/必抛错/缺runtime/bindings字段。列出每个生产器/消费者/动态选后plan、模型/池/labels/dev/checker/API授权状态和阻断范围。

执行站在分配8卡之前完成能做的CPU资产校验、配置锁和发布检查；进机后只做确需真实GPU的容量/数值/工具调用smoke，再正式跑。不能等M2/M3训练完几小时才发现dynamic worker根本不支持真实backend。可独立方法不被某个SAE/API缺失全局阻断。

消融/full v3去重、UDS10%预算与epoch、四组5%×两父8分支全部按已确认设计。新增supervisor不能绕过selection/report/训练授权/费用门禁。

## 5. 不重新排队的运行与运维交付

给师兄8×H200 allocation内的单一入口及参数：startup/readiness、run、resume-in-place、status、pause、retry-task、cancel。命令必须实际可执行，不只函数示意。

明确supervisor与scheduler/worker的退出码语义：worker非零不结束allocation；scheduler异常由supervisor在原allocation内按journal有界恢复；unknown/paused保留状态与告警；success和显式cancel才走约定正常收尾。集群包装脚本不能set-e把一个子分支非零直接变成allocation退出。

使用站点提供的资源分配，不擅自创建新DLC/Slurm作业、自动重新排队、扩大GPU/预算或改run目录。SIGTERM/临近walltime按平台剩余时间提交checkpoint并报告不可避免的排队边界。screen/nohup仅解决SSH断连，不冒充调度器/硬件容灾。

## 6. 必须执行的故障演练

新证据放 runs/exp002-job-resilience30/。用真实OS子进程与合成CPU worker/loopback，至少覆盖：
- 两lane工作时一worker抛错/退出/假成功回执缺失，另一lane不被终止；父allocation supervisor PID保持不变。
- 同一父作业内重试成功，不需要手工退出重提；重试次数跨scheduler重启不重置。
- scheduler被kill后supervisor在同一作业内恢复，孤儿仅按PID+birth清理，已完成任务零重跑。
- 动态真实adapter使用注入后台贯通CLI/H200 worker；8分支父模型/manifest/fresh optimizer不串用，无生产必抛错占位。
- 429→成功、API401/余额不足、grader一项失败、服务启动失败、OOM模拟、I/O短故障/ENOSPC、损坏证据，各自正确分类和隔离。
- 训练checkpoint提交前后、UDS epoch尾部/预算/队列、选择发布前后、评测部分完成后的恢复，实际调用计数不重复。
- pause/等待状态有日志与预算，不忙等、不假成功；超出时间/预算按策略收尾；用户cancel仅清自有进程。
- Ctrl+C/集群SIGTERM不损坏已提交证据；进度/错误通知本身异常不会遮盖原始失败；BrokenPipe日志消费者退出不结束主作业。
- 根身份变化/篡改仍拒绝，不以“健壮性”为由忽略。

独立核验原始PID时间线、实际进程存活、spawn次数、journal/state/checkpoint和费用回执，不能只信passed。报告软件故障容错范围与真实站点待验收，不承诺永不失败。

## 7. 交付

REPORT_ZH.md、results.json、commands.json、independent_results.json、FAULT_MATRIX.json、LAUNCH_READINESS.json、RECOVERY_POLICY.json、父作业/子任务状态与退出码表、原始故障日志与同一allocation恢复证据、真实站点启动/维护handoff、最新完整/增量H200清单和SHA。若动LoRA共享源码另列兼容/增量，不要求立即覆盖运行中的LoRA。

先完成此P0再把正式启动包称为ready。不能用“合成跑了8分支”掩盖真实adapter仍必抛错；不能用“可resume”代替“父作业内自动恢复、不丢排队资源”。
