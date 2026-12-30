# EXP002：给师兄 8×H200 服务器 Codex 的唯一执行交接

更新：2026-12-30，release v3。接收者直接阅读本文件，盘点服务器既有 EXP001 资产，完成现场配置、短测、正式运行和结果回传。无需阅读聊天或历史开发 handoff。不要 Git 提交/推送，不覆盖旧实验，不在运行中热换源码。

## 已批准范围与唯一配置

本次是**全参数 SFT（包含 embeddings/lm_head）**，不是实验室 LoRA 测试。所有新训练 LR=5e-6、seed42、global batch32、max_length8192、WD0.01，其余按三个模型对应的 EXP001 配方。研究配方不随显存变化；4/8 卡仅改变微批/累积，分别 micro1×accum8/4。

| 阶段 | 权威配置 | 范围 |
|---|---|---|
| Baseline | configs/ordinary/exp002_release_baseline_20261230_v3.json | 三模型×三领域×七方法，共63组合 |
| 消融 | configs/ordinary/exp002_release_ablation_20261230_v3.json | Qwen3-4B / Coding，v0、v1、v3_no_trace、v3 |
| 完整框架 | configs/ordinary/exp002_release_framework_20261230_v3.json | 三模型×三领域，v3，共9组 |

模型为原始 Qwen/Qwen3-4B、meta-llama/Llama-3.1-8B-Instruct、mistralai/Mistral-7B-Instruct-v0.3。严格使用配置 model_registry 的 revision、tokenizer 和模板。三角色使用对应目标模型，不能全部替换成 Qwen 或远端 API；只有 AutoSelection baseline 的 controller 使用 API。

| 领域 | 原始训练来源/冻结池 | 选择 | 每个所选批次 epoch |
|---|---|---|---|
| Coding | OpenCodeInstruct，EXP001 冻结的100k池 | 固定10,000条 | 1 |
| Math | 旧 NuminaMath-1.5，EXP001 已准入43125条，禁止换 OpenMath | 合法池10% | 2 |
| IF | UltraIF，EXP001 冻结的100k池 | 固定10,000条 | 1 |

源码配置中的 runs/exp002-assets-* 是现场路径模板，不能当作资产已存在。先映射到实际文件并冻结新的现场配置。本次最新确认：Coding/IF以各自原始冻结100000条为配额分母，K=10000，release dataset_registry.selection_reference_count=100000。标签无关、标注失败、missing/review、IF任务补标但无约束等可按consumer规则排除；dev/test/质量/家族隔离仍执行，但这些排除只减少可选候选数eligible_N，不缩小10000配额。报告原始reference_N=100000、各项排除、eligible_N和K=10000。框架三轮固定3333/3333/3334；不是每轮10000。若最终有效候选不足10000，明确skipped_insufficient_eligible_data，不能补回无关/失败数据或静默降低K。先核验原100k index及其身份，不得重新抽样。Math沿旧数据既有口径，本条不把Math改成100k。Math总训练曝光2K，其余K。UDS为每pass在线全局K预算，Math两pass，另报唯一union，不能冒充静态选集。

**本次 Initial、Random、Full 一律不新增执行。** 只读取可核验旧回执；不兼容或缺少的结果标missing/non_comparable，不静默补跑。release配置 initial_policy=reuse_only；缺Initial回执的对应依赖会明确阻断，应先查找服务器原结果并导入，而不是执行补测。

**消融和完整框架只评测三轮结束后最终checkpoint（M3）的benchmark。** 每轮开发集诊断、模型能力刷新、NICE和训练回执仍保留。保留M2/M3供动态实验；不使用benchmark选checkpoint，不删除尚需的中间模型。正式入口exp002_formal在完整框架状态完成后，取已验证final_model再调用_finalize_branch。独立消融计划也传递benchmark_policy=final_only，不再为完整汇总要求新Initial评测。

顺序：七baseline → Qwen/Coding消融 → 九组完整框架 → 动态验证。身份完全一致的Qwen/Coding v3消融与完整框架只执行一次，后一计划用前一branch receipt复用；必须核对framework_identity，不按方法名猜测。

## 接收文件与本地证据边界

主交付方式为从用户GitHub仓库拉取完整代码，进入新的checkout后阅读本文件；不需要下载runs目录。Git交付清单为configs/ordinary/exp002_assets/github-delivery-manifest.json，逐项校验文件bytes/SHA。exp002-h200-release30.zip仅为可选离线备份，不是Git交付前提。两个另发的Coding8/IF6标签ZIP是标签资产，不是源码或原始数据；从任意上传目录读取即可。Math轻量标签已包含于代码交付包的configs/ordinary/exp002_assets/，无需再向用户索取。

本地已完成CPU/synthetic/loopback/新OS进程恢复检查，见runs/exp002-baseline-resume-final30；这不是现场GPU验收或真实baseline分数。新release的少量行为变化另有runs/exp002-final-delivery30/release-checks.json。旧manifest不再代表修改后的文件，使用当前Git交付清单；runs下历史CPU证据不属于启动依赖。用户明确要求凭据随Git仓库交付，本次凭据仅在configs/ordinary/exp002_controller_credentials.env单文件中；不复制到其他源码、日志或报告。用户确认仓库为public；明文密钥随仓库公开，任何人均可读取并使用其额度。此前私有仓库假设不成立。

## 现场资产复用：先盘点，再补缺

只读扫描EXP001实际根目录，导出SITE_ASSET_INVENTORY.json，逐项记path/revision/SHA/消费者/验收状态：

1. 三模型原始权重、各自tokenizer/template、已锁定Python环境/镜像；基座不要重新下载。Llama基座的历史访问资格与下述SAE是否公开是两件事。
2. 三领域原冻结池、index、canonical records、源revision、质量/家族排除回执。新Coding/IF标签必须回连原100k ID池，不重新抽样。旧Math沿原43125条，不能按原计划50k造缺失行。
3. EXP001 Initial/Random/Full结果、模型/数据/训练/评测成本与身份回执。只复用实际可比结果；CSV成绩本身不等于可验证执行回执。框架用的TRAIN开发集仍须准备。
4. 原benchmark数据、题单、版本、grader、容器与协议。Coding：LiveCodeBench/MBPP+/BigCodeBench；Math：AIME25/AIME26/Olympiad/GSM-Plus/HMMT Feb2026；IF：IFBench/MultiIF/IFScale。HMMT保留正式协议但不进入论文主表。Qwen AIME主表pass@1；Llama/Mistral AIME pass@8，按配置原始draw和成功计数重算，不能把pass@1代为pass@8。缺分时AVG为missing，不对剩余项重归一化。
5. GPT-2 Superfiltering scorer固定revision与评分模板；相同池/评分身份只生成一次，三个目标模型共享。Length必须各自tokenizer评分，不跨模型复用排序。GIP-SC的ModernBERT/vectors按完整身份复用。
6. LESS/NICE的warmup、Adam、投影/精度/参数坐标/损失规范、候选梯度与目标任务/checker。底层完全同身份才共享原始候选梯度；NICE奖励目标与LESS Adam特征不能互换。NICE不optimizer.step，不用最终benchmark作为优化目标；正式M=20，不沿用实验室M=1。现有返回ordinary包没有NICE结果不等于服务器没执行，先只读查NICE/warmup回执，不自动重跑旧实验一。
7. 每个方法缺什么只阻断该方法，独立已就绪任务仍可运行。禁止fixture替代真实资产。

## 两个新标签ZIP与Math映射

保留原ZIP只读、记录外部SHA；安全解压到新prep子目录，拒绝绝对路径、..和覆盖。ZIP可能有一个顶层文件夹，按内部manifest的domain寻找bundle根目录，不凭文件名猜。核验内部文件集合/bytes/SHA、merge config/source taxonomy、版本exp002-coding8-if6-v1；Coding8类/IF6类，IF task_*是独立归档维度。

```bash
export PYTHONPATH="$PWD/src"
# 以下变量由现场inventory确定，均须为实际路径；不要照抄占位路径运行。
python -m self_curate.experiments.ordinary.exp002_merged_labels consume \
  --bundle "$CODING_LABEL_BUNDLE" --index "$CODING_INDEX" --records "$CODING_RECORDS" \
  --domain coding --output "$PREP/labels/coding" --dev-per-skill 20 --seed 42
python -m self_curate.experiments.ordinary.exp002_merged_labels consume \
  --bundle "$IF_LABEL_BUNDLE" --index "$IF_INDEX" --records "$IF_RECORDS" \
  --domain if --output "$PREP/labels/if" --dev-per-skill 20 --seed 42
python scripts/ordinary/apply_exp002_math_labels.py \
  --mapping configs/ordinary/exp002_assets/math-native-labels-v1.jsonl.gz \
  --manifest configs/ordinary/exp002_assets/math-native-manifest.json \
  --records "$MATH_CANONICAL_RECORDS" --output "$PREP/math-with-native-labels.jsonl"
```

Math包43125个唯一ID，压缩3782442bytes，SHA=d15cd48cdb728832fd79ea1cc118b6ca0dd036dfa7faf26277477fa79ad50ae5，来自师兄返回final-data的native-map-v1。实际42603条有原生标签、522条missing，出现6类；保留missing并按既定defer-unmapped规则延后，不造标签，不将43125自动当作最终合法N。缺失或未出现技能的开发集供给不足须报告。严格以id+content_hash+source连接；canonical输入需是原准入池，不拿HF原始行直接冒充规范记录。脚本只引入标签，旧长度不导入；新的长度/梯度仍按各模型重算。输出不得覆盖旧池。

将consumer的pool.jsonl、skill-catalog.json、dev-plan.json、prompt技能表、manifest/audit实际写入dataset registry/runtime；不能导入完仍读旧标签。needs_review/empty/无法标注/task-only均按已有consumer资格规则保留审计，标签资格不等于质量pass。开发集只来自TRAIN，按ID和家族去重，技能短缺如实报告。

## 三个SAE：只下指定文件，完成兼容验收

公开仓库页面可访问，未见申请访问门禁；本机HF直连探针因网络失败，未下载真实权重。现场先匿名token=False下载，不能把“公开链接”写成“已加载可用”。记录revision、文件SHA、license、loader、基座身份、hook层、归一化、BOS/token mask，跑真实小批feature/MONA smoke后才发布正式资产。

| 模型 | 仓库与commit | 文件 |
|---|---|---|
| Qwen | https://huggingface.co/gzxiong/sae-qwen3-4b ，8dafc417af1938d98a6ec79826d0ea0953300a8c | layers.22/cfg.json、layers.22/sae.safetensors；只下第22层，约1.68GB |
| Llama | https://huggingface.co/Goodfire/Llama-3.1-8B-Instruct-SAE-l19 ，f6775a221e47b44233af4bac2c7b65189265519a | README.md、config.yaml、Llama-3.1-8B-Instruct-SAE-l19.pth；约2.15GB |
| Mistral | https://huggingface.co/lmxxf/mistral-7b-v03-sae-layer22 ，4de8e6dfab93b7495e49989565d31659cc4c23e6 | cfg.json、sae_weights.safetensors；约537MB |

Qwen TopK k16/d_in2560/d_sae81920；Goodfire L0≈91不是固定top_k91，config.yaml不是完整架构声明；Mistral JumpReLU/d_in4096/d_sae16384/blocks.22.hook_resid_post，expected_average_only_in、prepend_bos=true、center_writing_weights=false，不能用TopK loader。作者未声明的基座revision/hook等仍需现场验证，不能因为名称匹配就认可。Mistral未声明license需要记录；禁止跨模型SAE或静默reduced-no-SAE冒充完整AutoSelection。

下载示例（在资产准备节点执行，非计算任务中临时联网）：

```bash
python - <<'PY'
import os
from huggingface_hub import snapshot_download
base=os.environ['ASSETS']
items=[('gzxiong/sae-qwen3-4b','8dafc417af1938d98a6ec79826d0ea0953300a8c',['layers.22/cfg.json','layers.22/sae.safetensors'],'qwen'),
('Goodfire/Llama-3.1-8B-Instruct-SAE-l19','f6775a221e47b44233af4bac2c7b65189265519a',['README.md','config.yaml','Llama-3.1-8B-Instruct-SAE-l19.pth'],'llama'),
('lmxxf/mistral-7b-v03-sae-layer22','4de8e6dfab93b7495e49989565d31659cc4c23e6',['cfg.json','sae_weights.safetensors'],'mistral')]
for repo,rev,files,name in items:
    snapshot_download(repo_id=repo,revision=rev,allow_patterns=files,token=False,
                      local_dir=os.path.join(base,'sae',name))
PY
```

## AutoSelection API：Go真实推理与正式预算客户端均已验证

本次明确使用OpenCode Go：base_url=https://opencode.ai/inference/go/openai/v1，model=deepseek-v4.1-flash，thinking.type=disabled，profile=opencode_go。按量接口/inference/openai/v1返回402，正文明确为账户balance为空；不能将Go订阅额度当按量余额，不调用按量接口或自动切换供应商。

2026-12-30实际验证：直接Go请求HTTP200、finish_reason=stop、完整JSON、reasoning_tokens=0；随后使用项目正式build_controller→BudgetedController→ApiBudget账本路径再次得到HTTP200、完整JSON、reasoning_tokens=0。两次成功均返回billing_source=go、cost=0。证据已随Git交付于configs/ordinary/exp002_assets/的api-retest.json、real-controller-capability.json、real-controller-probe-ledger.jsonl。现场assets.json的controller_api_verified.receipt填为real-controller-capability.json的实际绝对路径，并绑定当前Go接口/model与验收身份；不再保留旧paid402 capability gate。此结论证明API和正式controller可调用，不代表真实SAE/MONA/search/GPU评测已完成。

用户已明确授权此controller用途和仓库交付凭据。服务器拉取完整仓库后直接加载，不再索要密钥：

```bash
set +x
set -a
source configs/ordinary/exp002_controller_credentials.env
set +a
```

用户确认public仓库，凭据为明文且随Git公开；不要把环境变量或密钥打印到日志/结果包。本次授权仅AutoSelection controller选择程序，不授权批量标注或蒸馏；purpose_scope=autoselection_controller_only。保持稳定session、关闭thinking、共享预算账本；429有界退避，断网unknown费用保留。不能用更换key/session绕过共享限流，不能重置搜索预算。

现有每搜索max_calls300、input2M、output0.2M、max_cost_usd1；九组保护预算总计$9。这是预算保护和计价口径，不是Go额外现金账单。当前实测从Go订阅额度扣除，cash cost返回0；不承诺整个搜索额度足够。若改用按量且用户另行选择，官网当前Flash每百万token输入$0.12/输出$0.48，按上述token上限无缓存估算九组$3.024；原价$0.30/$1.20时$7.56。GPU搜索评估成本另报。价格来源 https://opencode.ai/docs/console/models/ 。

## 复现故障：可修实现bug，不改算法设计，允许跳过

适用于七baseline、四消融、九组完整框架及其依赖。复现有问题时，先查看本地实际调用链，再按锁定upstream/source reference查官方源码与论文；记录repo/commit/文件/差异。可以修字段/路径/导入、模板适配、设备路由、实现与既定公式不一致、恢复/发布等实现bug，保留修改前错误和修复摘要，重跑最小验证后恢复，不重复已经完成的工作。

如果需要改目标函数、奖励/损失定义、排序方向、方法算子/搜索机制、UDS选择原则、训练配方或benchmark协议才能跑通，这是设计/方法变化，本次不做。不能用简化替代算法冒充原baseline，不能静默关闭SAE/NICE或改成random。实现bug也若无法可靠解决，保存产物/费用/错误后跳过对应模型×领域×方法或框架分支即可，继续独立已就绪任务。无需为此让用户重新确认工程问题。

每项写status=skipped、reason分类（implementation_unresolved/design_incompatibility/asset_unavailable/insufficient_eligible_data）、错误日志、源码参照、已尝试修复、已完成阶段、可复用产物、成本及依赖影响。因源任务缺M2/M3等导致下游无法运行，写skipped_dependency并指向原原因；其他任务不能一起停掉。汇总如实标partial/missing，不假装全完成、不补零、不对缺项重归一化平均分。

框架内个别无效策略跳过即可，有合法历史最佳就用精确已评估manifest；全轮无可行批次才跳过该框架分支。数据资格筛除应在冻结池/manifest前完成，按ID保留排除理由。训练开始后不能为了绕过报错偷偷删manifest中的样本；需修实现或标该任务跳过。标签失败数据可排除不等于benchmark失败题可删除：评测失败保留missing/错误，不美化分数。

## 8×H200启动与恢复

服务器Codex先集中定义PROJECT、ASSETS、PREP、RUN_ROOT、LABEL_UPLOAD；填写真实runtime.json/bindings.json/assets.json/历史reuse_receipts，禁止把模板路径伪当ready。runtime/bindings采用现有正式接口，不另造backend。通过baseline_launch_check列出逐方法缺口；按实际8卡probe比较两条4卡lane和一条8卡lane的短测吞吐/显存，再冻结layout_decision。不要继承实验一六lane或实验室单4090。

代码入口（先--help核对现场版本）：

```bash
python -m self_curate.experiments.ordinary.baseline_launch_check \
  --config "$SITE_BASELINE_CONFIG" --runtime "$RUNTIME" --bindings "$BINDINGS" \
  --assets-json "$ASSET_MANIFEST" --out "$PREP/launch-check.json"
python -m self_curate.experiments.ordinary.exp002_formal plan \
  --config "$SITE_BASELINE_CONFIG" --assets-json "$ASSET_MANIFEST" \
  --out "$RUN_ROOT/baselines" --approved
python -m self_curate.experiments.ordinary.exp002_formal validate --plan "$BASELINE_PLAN"
python -m self_curate.experiments.ordinary.h200_executor run \
  --plan "$BASELINE_PLAN" --layout-decision "$LAYOUT_DECISION" \
  --run-root "$RUN_ROOT/baseline-executor" --runtime "$RUNTIME" --bindings "$BINDINGS"
# 重排后同一个计划/目录/拓扑，替换run为resume；不重新plan、不删state。
python -m self_curate.experiments.ordinary.h200_executor resume \
  --plan "$BASELINE_PLAN" --layout-decision "$LAYOUT_DECISION" \
  --run-root "$RUN_ROOT/baseline-executor" --runtime "$RUNTIME" --bindings "$BINDINGS"
python -m self_curate.experiments.ordinary.exp002_formal summary --plan "$BASELINE_PLAN" --out "$RUN_ROOT/baseline-summary.json"
```

消融和完整框架用各自现场配置调用同一formal plan/validate/executor/summary流程。计划包含bundle/shared初始化、角色协议与版本身份；不得绕过materialize-bundle接手写fixture。CPU launch-check与真实资产smoke不能互相替代。正式之前每个模型/方法最小真实producer→selection→一次optimizer update→完整checkpoint→新进程恢复→grader smoke在隔离短测目录完成；短测成功即复用，避免重复全面扫描无关小文件。工程调整由现场Codex直接处理，不能擅改研究参数。

训练checkpoint按optimizer update边界保存模型+optimizer+scheduler+RNG+sampler，UDS每rank预算/queue一并保存。重排后只从最新完整合法checkpoint恢复；半写回退旧合法checkpoint并保留损坏证据，首个checkpoint前中断才显式从initial重启。GPU UUID变化记录device_history；world/topology改变不能冒充精确resume。选择complete marker、评分/梯度/rollout分片复用；训练完成仅补缺benchmark/draw/grader task；完成态零新增训练/评测/API。不要删除state来绕过身份报错。有限策略纠错失败可跳过候选并保留历史可行最佳，完整性/证据错误不能吞掉。

## 动态价值验证与回传

Qwen/Coding正式同run的M2/M3均保留。delta=NLL(M3)−NLL(M2)，同一冻结TRAIN池上的下降/上升/稳定/随机四组各5%，同组manifest从M2、M3分别fresh optimizer训练1epoch，共8分支；不链式训练、不晋升父模型。先按exp002_dynamic真实CLI/父回执/信号发布要求冻结plan，再用相同H200执行器；无真实信号或父模型不能用synthetic代替。M2作为动态父模型的参考评测属于动态阶段，不扩大为框架每轮benchmark。

回传轻量ZIP：逐模型/域/方法状态、配置/plan/hash、N/K/实际曝光与选中manifest身份、M0/M1/M2/M3、所有最终benchmark原始计数/协议/平均分、训练和API成本、失败/重试/恢复回执索引、保留checkpoint及资产路径、NICE只读inventory、标签导入审计、环境/代码manifest。不回传权重/完整原始API响应/凭据。缺失与不可比写清，不补零。集群抢占无法保证不退出，但重排必须复用已完成产物，不从头重训。
