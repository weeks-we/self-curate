# EXP001 Qwen3-4B 审计修复与 DS 复审入口

本轮在现有未提交修改上直接修复审计问题。未暂存、提交、推送、合并；未改旧三份EXP001正式配置、旧运行数据或权重。临时检查和安装的CPU依赖均位于忽略的 `runs/qwen3-rerun-review/`。

## 修复矩阵

| 项目 | 当前实现 | 复审重点 |
|---|---|---|
| optimizer recipe | `training/ordinary.py::Logging.on_train_begin` 保留真实HF CallbackHandler注入，optimizer/groups缺失即失败 | 原报告“不传optimizer”根因不成立；固定v5.22.0 CallbackHandler.call_event会注入。检查实际分组，不另造Trainer生命周期 |
| 11项benchmark分母 | 新sources registry全部expected_count + require_expected_count；prepare缺失/偏差拒绝 | LCB1055、MBPP+378、BCB1140、AIME25/26各30、Olympiad674、GSM-Plus10552、IFBench300、Multi-IF896、HMMT33、IFScale250；不能放宽门禁凑通过 |
| Multi-IF | 三轮prompt/role/content、instruction list、kwargs、数量与结构校验 | 缺第一/第二轮也保存raw/exclusion原因，仍要求英文909/完整896/排除13 |
| NICE Adam | 新 `nice_optimizer.py`；warmup生成schema receipt，worker重新核验 | named keys/shape/FP32 dtype/step、文件hash、model/data/config绑定；与实际参数名/shape逐一匹配；旧receipt不自动迁移 |
| NICE成本 | 新 `nice_cost.py`；worker成功/失败attempt、warmup、rollout、gradient及CPU判分回执 | training_costs.csv新增辅助阶段；cost-summary.json只取每个子集最后累计checkpoint成本；complete绑定summary hash，resume检查篡改 |
| 失败attempt | launcher启动前保存running，finally落成功/失败和分配卡时 | SIGKILL留下未知running时拒绝继续，先对账；不能删除失败成本或编造价格；GPU hours不是利用率 |
| GPU布局 | 新profile顶层6 lanes、widths=[1,1,2,2,1,1]；layout回执含UUID/几何/端口hash | 保持global32、组内方法顺序；拒绝无效嵌套alternative。当前分配不代表性能最优，现场短测后冻结 |
| 镜像依赖 | environment按GPU/grader划分required modules，Docker各target实际import验证 | 缺包在新派生镜像修，不污染旧镜像；真实构建/digest仍是服务器验收 |
| CountSketch | 严格确定性模式 + worker启动前CUBLAS配置；继续在GPU算坐标/归约 | 不支持确定性内核即失败。CPU重复通过不代表CUDA逐位一致；现场重复评分并比较最终选集 |
| 低风险整理 | unique_examples取实际selection.count并校验；服务名统一served_name，旧qwen9b兼容 | 不改变新模型显式别名或旧profile含义 |

来源证据：MBPP+/BCB/AIME25/AIME26/IFBench为固定revision的数据卡，Olympiad为固定parquet footer（674）。LCB沿用此前EXP001已确认1055分母；本地重新下载其大文件中断，没有宣称取得完整新资产。真实服务器必须用完整资产通过prepare门禁。HMMT33/IFScale250已有固定来源实际prepare检查，其余真实资产完整验收仍在执行地点。

## 本地检查与边界

最终统一命令：`python runs/qwen3-rerun-review/run_postfix.py`。

最终统一记录：`runs/qwen3-rerun-review/final-audit-20261201-120918/results.json`，逐项日志在同目录。

- targeted：Multi-IF公开prepare/exclusion、缺分母拒绝、Adam身份/篡改、生产recipe callback+固定上游call_event、确定性开关/CPU重复、成本避免重复累计、真实launcher路径的显式CPU process/GPU shims、实际layout校验。
- contracts：固定HMMT33/IFScale250公开prepare、实际TrainingArguments表达式、单/双rank RNG与缺失拒绝、JSON解析。
- ordinary mock：Initial门禁→30分支/60节点/231评测组→报告及resume。
- NICE mock：4分支/12节点/48评测组，辅助成本行、完成后resume、成本summary篡改拒绝。
- legacy smoke：原12 benchmark retained smoke，50项，真实smolagents ToolCallingAgent调用本机假HTTP；所有数据和模型结果synthetic，无外部模型API。
- compileall、diff whitespace、旧三份配置无差异。

此前缺包、HTTP依赖缺失、回环请求代理502的失败日志保留，不覆盖。最终检查使用runs/cpu-deps隔离依赖和仅用于本机假HTTP的NO_PROXY，未改全局Python环境。

未验收：真实Qwen tokenizer/labels、FP32 Adam实际训练、FSDP2多rank保存/恢复、CUDA确定性/吞吐、vLLM、官方容器判分、真实NICE warmup/400rollout/3000候选梯度。没有下载目标权重、启动GPU或容器、调用付费API。不能把CPU通过写成生产验收完成。

## 给DS的复审指令

先读AGENTS、现行handoff、本页和最终results.json，再审查当前全部相关源码/配置/未跟踪文件。先审查和报告，不直接修改或操作Git。逐项复核上述修复，特别检查：NICE warmup成本是否确实被算入、累计checkpoint成本是否重复相加、成本/Adam回执恢复和篡改拒绝、strict deterministic CUDA是否仍有未声明风险、六组layout和global32、Multi-IF完整三轮与11项分母、旧profile回归。重跑必要CPU检查，失败项保留并报告。不得把mock/AST/CPU shims当成HF/GPU真机证据；不得沿用原报告错误的callback根因。按严重度返回文件行号、触发条件、影响、复现证据和服务器待验收边界。


2026-12-01最终收尾检查：`runs/qwen3-rerun-review/final-audit-20261201-125137/results.json`，targeted、contracts、ordinary mock、NICE mock、legacy smoke、compileall、diff-check、旧三配置无差异共8个命令全部退出0。NICE mock新增完整分支/评测/选集/节点缺失拒绝、错误completion计数、MC=10拒绝及实际worker核验语句的数据/config错误绑定拒绝。ordinary mock 30分支/60节点/231组；NICE 4分支/12节点/48组；旧ordinary smoke 50项通过。本地CPU与synthetic/mock结果，不代表GPU/真实模型/容器已验收。首次新增检查的Python包上下文错误日志保留，最终重跑已通过。未启动正式实验或提交Git。
