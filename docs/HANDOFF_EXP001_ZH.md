# 第一次实验：环境准备、Initial、Full／Random与coding NICE交接

本文件是EXP001唯一完整执行交接。先读AGENTS.md、configs/ordinary/exp001.json、exp001_nice.json、sources.json及[参数／环境总表](EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md)。所有准备从本运行地点独立完成；不依赖另一个人的机器、路径、镜像或验收凭据。不要进入邻近旧NICE项目，不替用户Git提交／推送。

**唯一正式顺序：工作站准备全部环境和资产 → 本机轻量预检 → 基础模型Initial跑全部12个benchmark并通过生成／判分／完整性校验 → 三领域Full／Random的训练与逐epoch测评 → coding NICE → 汇总及结果打包。** Initial有任何基础设施错误、漏题、空判分或校验失败，禁止启动正式SFT；真实零分是合法测评结果，不设偷偷挑题或换模型的分数门槛。

## 1. 目录、版本与日志编号

示例根目录为/shared/self-curate；以下Linux命令从冻结的项目根执行。模型、数据、镜像、缓存和运行输出不进Git。源码固定commit／补丁hash，运行中不能在同一目录pull；升级代码后新建计划，不修改旧快照。

工作站准备日志使用prep/<UTC时间-短ID>/。运行控制目录使用runs/<UTC时间-短ID>/，其plan子目录用于冻结计划，程序结果自动落在plan/results/<UTC时间-短ID>/；mock会单独用mock-results，绝不混入研究结果。编号示例20261109-175329-fhsdfhd，程序实际使用10位十六进制随机唯一ID，并另存真正SHA256内容校验值。文件内时间明确为UTC。

```bash
SC_ROOT=/shared/self-curate
SC_PREP_ID=$(date -u +%Y%m%d-%H%M%S)-$(python -c 'import secrets; print(secrets.token_hex(5))')
mkdir -p "$SC_ROOT/assets/raw" "$SC_ROOT/runs" "$SC_ROOT/prep/$SC_PREP_ID"
```

准备阶段每条下载／构建／导出命令均用/usr/bin/time -v -o PREP/步骤.time.txt包裹，并将stdout/stderr存到同目录步骤.log。保留开始结束时间、下载字节及镜像／文件清单；不要把API key、HF token或整个环境变量dump进日志。

## 2. 联网工作站：镜像、Python环境和全部外部资源

构建prepare、gpu、grader三个target，以及独立BigCodeBench判分镜像：

```bash
docker build --target prepare -t self-curate-exp001:prepare -f docker/Dockerfile .
docker build --target gpu -t self-curate-exp001:gpu -f docker/Dockerfile .
docker build --target grader -t self-curate-exp001:grader -f docker/Dockerfile .
docker build -t self-curate-exp001:bcb-grader -f docker/Dockerfile.bigcodebench .
```

基础镜像digest见environment-lock.json；构建后还必须保存实际项目镜像ID/digest、pip check、pip freeze和包导入结果，不能用base digest冒充最终镜像。gpu镜像要含与其Torch/CUDA匹配的causal-conv1d和FLA，编译／下载在工作站完成；若无匹配wheel，工作站容器需要同版CUDA开发工具链。目标为H200，检查编译产物覆盖sm90；不得到集群pip install补包。硬件相关的首轮Triton JIT／kernel预热可以在离线GPU预检发生，它不应访问外网。

普通任务的三个筛选角色使用smolagents ToolCallingAgent；EXP001的Full／Random和普通benchmark直接训练／生成，不走Claude Code。代码测试用无网络受限CPU沙箱，不能把任意生成代码放在宿主机执行。

在prepare环境中执行CLI；容器的默认entrypoint是本项目CLI，进入shell须显式--entrypoint bash。给工作站和计算节点挂载相同的绝对资产路径。Llama模型需要已有HF授权，授权失败不得换模型假装完成。

```bash
python -m self_curate.experiments.ordinary lock --output /shared/self-curate/assets/source-lock.json
python -m self_curate.experiments.ordinary download --lock /shared/self-curate/assets/source-lock.json --storage /shared/self-curate/assets --include-models
python -m self_curate.experiments.ordinary evalplus-cache --storage /shared/self-curate/assets --bindings /shared/self-curate/assets/source-bindings.json
python -m self_curate.experiments.ordinary benchmarks --lock /shared/self-curate/assets/source-lock.json --bindings /shared/self-curate/assets/source-bindings.json --output /shared/self-curate/assets/benchmarks
```

下载三个完整模型，但本次只训练／测评Qwen3.5-9B；三域训练来源和12个benchmark的HF地址、revision、split、文件白名单均在sources.json。另备锁定官方checker、EvalPlus完整增强测试release、NLTK等语言资源。不能只验证HF页面可打开；逐个检查原始文件／权重分片及导出题单checksum。GSM-Plus应10552条唯一记录ID、10551题面哈希；Multi-IF英文909中保留896完整三轮，另存13条排除原记录和原因。发布分母不符立即停止。

## 3. 工作站：三域数据准备及数学50k

```bash
python -m self_curate.experiments.ordinary export --lock /shared/self-curate/assets/source-lock.json --bindings /shared/self-curate/assets/source-bindings.json --key taco_train --output /shared/self-curate/assets/raw/taco-train.jsonl
python -m self_curate.experiments.ordinary export --lock /shared/self-curate/assets/source-lock.json --bindings /shared/self-curate/assets/source-bindings.json --key numina --output /shared/self-curate/assets/raw/numina-full.jsonl
python -m self_curate.experiments.ordinary export --lock /shared/self-curate/assets/source-lock.json --bindings /shared/self-curate/assets/source-bindings.json --key personas_if --output /shared/self-curate/assets/raw/personas-if.jsonl
python -m self_curate.experiments.ordinary sample-math --raw /shared/self-curate/assets/raw/numina-full.jsonl --output /shared/self-curate/assets/math50k --count 50000 --seed 42
```

注意sample-math的output是**目录**，实际输出math50k/sample.jsonl及其.source.json；不是名叫numina-50k.jsonl的目录。按source配额→各source内部problem_type同比例，整数余数补齐50000，抽样后再准入。保留原始字段、分层统计和ID/hash。

用真实固定9B tokenizer准备三池，完整输入8192、超长整条排除、不截断；模板／题面不监督，只监督答案。给prepare传全部冻结benchmark的question_hash用于隔离。**从benchmarks/manifest.json枚举path，不要用*.jsonl通配：排除清单不是任务题单。** 以下为可执行薄控制示例：

```python
import json, subprocess, sys
from pathlib import Path
root=Path('/shared/self-curate/assets')
sources=json.loads((root/'source-bindings.json').read_text())
bench=json.loads((root/'benchmarks/manifest.json').read_text())['benchmarks']
blocked=[part for v in bench.values() for part in ('--blocked',v['path'])]
raw={'coding':root/'raw/taco-train.jsonl','math':root/'math50k/sample.jsonl','if':root/'raw/personas-if.jsonl'}
for domain,file in raw.items():
    subprocess.run([sys.executable,'-m','self_curate.experiments.ordinary','prepare','--domain',domain,'--raw',str(file),'--output',str(root/'pools'/domain),'--tokenizer',sources['paths']['qwen9b'],'--max-length','8192',*blocked],check=True)
(root.parent/'pools.json').write_text(json.dumps({d:str((root/'pools'/d).resolve()) for d in raw},indent=2))
```

准入后的数学池可能少于50k，记录排除前长度分布和各原因。原生Coding8／数学7／IF10技能不变；少量未映射保留训练但不补付费teacher。证明题可训练，禁止当自动判分开发题；TACO test不用于开发集。

准备完成后seal：

```bash
python -m self_curate.experiments.ordinary seal --storage /shared/self-curate/assets --lock /shared/self-curate/assets/source-lock.json --bindings /shared/self-curate/assets/source-bindings.json
```

## 4. 部署到离线GPU节点与轻量环境预检

工作站通过docker save/load或公司镜像仓库传输已构建镜像及完整资产，迁移后复核checksum；集群不联网下载模型／数据／包。CPU判分需要实际可用的Docker daemon／公司CPU容器作业能力，只有docker命令不够；需要平台适配时先实现并验收，不跳过沙箱。

用server-bindings命令（--help核对参数）建立本站绑定，参数包括lock、source-bindings、benchmark manifest、storage、project、run-root、真实grader镜像digest。设置grader_images.bigcodebench，填写8个独占H200 UUID及真实挂载。检查宿主驱动兼容CUDA、NVML可读、主机RAM、CPU和checkpoint磁盘空间。所有GPU会话由授权UUID限定。

环境预检只做小样本／少量步数：加载、最长8192反向、FSDP2原生保存／恢复对照、vLLM完整权重加载、12个checker的正确／错误／超时控制。它不是正式Full／Random训练。通过真实证据生成本站server_smoke_receipt，绑定asset_seal_hash、grader_image和checksum；不得手填passed伪造验收。

NICE的轻量反向probe也属于环境验收，而非正式NICE实验：20题／3000候选prepare后执行gradient-smoke，只用2题×1次、最多64token和8候选反向；不做正式warmup／排名／SFT／benchmark：

```bash
python -m self_curate.experiments.ordinary.nice_experiment prepare --config configs/ordinary/exp001.json --pool /shared/self-curate/assets/pools/coding --output /shared/self-curate/runs/nice-preflight-plan
python -m self_curate.experiments.ordinary.nice_experiment gradient-smoke --plan /shared/self-curate/runs/nice-preflight-plan/plan.json --bindings /shared/self-curate/server-bindings.json --output /shared/self-curate/runs/nice-gradient-preflight
```

该命令写身份绑定的nice_gradient_smoke_receipt；还需确认warmup的named Adam读取与单卡全梯度容量。预检通过后将正式模板复制到本次runs/<时间-ID>/runtime-config.json，仅填本站UUID／绑定及approved=true，再用该配置冻结新正式plan；不要把机器路径或运行状态提交Git；代码或配方改变须重做相关凭据。

## 5. 正式运行：Initial → Full／Random → coding NICE

先生成实际时间-ID，mkdir控制目录并复制runtime-config.json，再把ACTUAL_UTC_TIME_ID替换成该编号。plan --output指向尚不存在的plan子目录；不要指向已存runtime-config.json的父目录。所有外部资产固定地址见[资产清单](EXP001_ASSET_INVENTORY_ZH.md)。

```bash
python -m self_curate.experiments.ordinary plan --config /shared/self-curate/runs/ACTUAL_UTC_TIME_ID/runtime-config.json --pools /shared/self-curate/pools.json --output /shared/self-curate/runs/ACTUAL_UTC_TIME_ID/plan
python -m self_curate.experiments.ordinary run --plan /shared/self-curate/runs/ACTUAL_UTC_TIME_ID/plan/plan.json --bindings /shared/self-curate/server-bindings.json
# 同一源码、配置、资产、run身份中断后：
python -m self_curate.experiments.ordinary run --plan /shared/self-curate/runs/ACTUAL_UTC_TIME_ID/plan/plan.json --bindings /shared/self-curate/server-bindings.json --resume
```

1. **Initial第一**：原始固定Qwen3.5-9B，在代码4／数学5／IF3共12个benchmark各测一次。8个单卡vLLM副本，基础模型跨benchmark复用；生成用GPU，官方代码执行／数学等价／IF约束检查用CPU。CPU判分可与后续benchmark生成重叠。全部结果及分母通过后才写initial-complete.json；失败／漏题禁止正式SFT。不能用低分换题或选超参。
2. **Full／Random**：各领域、各LR从原始基座独立训练。LR5e-6/1e-5；Full1epoch、Random5%3epoch、Random10/20/30%2epoch。顺序为每组Random10→20→30→5→Full。每个保存epoch均测对应领域benchmark，所有epoch分数／成本都汇报。每分支全部判分校验后停止该路服务并清理权重；失败不删，保留结果／checksum／trainer_state／成本。没有重复final大权重副本。
3. **NICE最后，仅coding**：20个TACO train任务，与3000候选隔离；600候选独立warmup4epoch、LR5e-6，只用最后一个评分checkpoint及只读Adam状态。20题×20rollout=400；每题奖励加权sequence-SUM梯度/20，候选答案token-MEAN梯度，20子任务余弦取max；8192维CountSketch仍是显式近似。高低各1000，两个LR，四独立全参SFT分支各1epoch、global8；42/84/125步三个节点均测原20题诊断及代码4bench。原20题不作独立泛化结论；正式实验不重复单独启动第二遍NICE。

常规252组benchmark、60个训练节点；NICE另48组benchmark＋12组诊断、12节点，外加warmup成本。不能按benchmark选择最好epoch后隐藏其他节点。

## 6. GPU资源、日志与恢复验收

| 阶段 | GPU安排 |
|---|---|
| Initial | 8卡×单卡副本，TP1，64序列/副本，最多512在途；模型服务跨12bench复用 |
| 常规SFT | 两路各4卡FSDP2；每卡micro2×累积4，global32；FP32 master/Adam、BF16前向 |
| 常规节点测评 | 同一路4卡生成，另一4卡可训练／生成；完整checkpoint重新加载 |
| NICE warmup | 8卡FSDP2，micro1×累积4，global32 |
| NICE rollout／梯度 | 全8卡独立样本分片；不跨样本平均梯度，不optimizer.step |
| NICE子集SFT／测评 | 两路各4卡；micro1×累积2，global8 |
| 官方CPU判分 | 最多2个并行容器，每个8CPU/48GB，与GPU生成重叠 |

不要让同一GPU同时跑训练和90%显存的vLLM。物理micro2/4/8吞吐预检保持global32，统一冻结后再正式跑；不得运行中自动调LR／epoch／预算。所有benchmark输出与上下文按benchmark_budgets，不擅自压缩。CPU尾部判分、checkpoint IO、数据加载和两路尾差可能使GPU等待，不能只凭占了8卡就称100%利用。

GPU每5秒写gpu-utilization-<时间-ID>.csv，含8个UUID的利用率、显存、内存控制器忙碌率和功耗；run-session-<时间-ID>.json汇总本次attempt墙钟、采样均值／峰值／低利用率比例。NVML启动失败会阻止正式运行；中途采样失败明确记录，不能伪造完整监测。采样utilization不是FLOPS效率，功耗也不自动换算人民币。

训练、vLLM、判分日志放在对应分支／benchmark的logs/<时间-ID>/；训练父进程用同一session ID传给全部rank，逐rank事件日志也记录该ID。统计实际输入／监督token、样本曝光、更新步、累计与增量墙钟；推理记录输入／输出token、请求耗时，CPU判分另计时。恢复未持久化的丢失工作不能当作零成本。初始测评也是实际GPU推理开销，必须进入结果表。

恢复沿用原run，不覆盖旧日志，每次启动生成新session。训练恢复原生全权重、optimizer、scheduler、匹配rank的RNG及global_step；只有权重不能算续训。未完整保存的checkpoint移开保留证据，从最近完整节点恢复。测评核验已完成逐题／判分缓存后复用，Initial部分完成先补齐Initial；已清理的完成分支验证receipt后跳过，不重新训练。清理中断可续做；warmup参考保留，供NICE评分恢复。新源码不能强改旧source_code_hash来续跑。若硬杀控制进程但旧torchrun/vLLM仍占卡，GPU占用守卫会拒绝新启动；先确认并结束该run所属的旧进程，禁止kill所有GPU作业。

预检至少验证：Initial故障时训练调用数为0；中途训练中断后恢复；测评不重复已完成题；清理中断可恢复；最终结果ZIP保留日志和全部epoch表，排除权重／optimizer／大缓存。正式GPU容量、native多卡恢复和Docker判分必须在本站真实验收，CPU mock不算通过。

## 7. 标签整理、结果与打包交付

正式run在NICE之后**自动**逐域导出标签并汇报，无需靠人工记得再启动一次。标签本身在工作站prepare时按原生字段映射；末尾统一冻结和发布，绝不自动调用付费teacher：

| 输出 | 内容 |
|---|---|
| data-labels/<领域>/labels.jsonl | 每条样本ID、source/content/question hash、原生技能及版本、原生标签、缺标状态、answer/prompt/完整长度及tokenizer身份 |
| data-labels/<领域>/distribution.json | 技能数量／占比、多标签比例、未映射ID、长度分位数、开发题可用量和缺额 |
| data-labels/<领域>/publication.json | 原始池checksum、计划身份、每个发布文件checksum、发布状态 |
| label-summary.json、LABEL_REPORT.md | 三领域统一汇总表，可直接发回检查 |
| development.jsonl、future-training.jsonl、manifest.json | 技能覆盖足够时发布的每技能50题未来开发集及其余训练集 |

数学proof排除自动开发；未映射先不补标、保留训练。probability/style等零覆盖导致不足时，仍完整保存标签／分布，明确标记labels_saved_development_coverage_pending，不虚构标签／重复凑题，也不冒称开发集齐全。EXP001 Full可能见过未来开发题，因此未来独立验证需从原始基座重启并隔离。标签发布中断保留pending证据，恢复时校验或重新原子发布；已发布文件被改动会阻止恢复／打包。后续人工／teacher补标应走新的版本目录，不回写冻结资产。

```bash
python -m self_curate.experiments.ordinary bundle --run ACTUAL_RESULTS_RUN --output /shared/self-curate/runs/exp001-ACTUAL_UTC_TIME_ID-results.zip
```

ACTUAL_RESULTS_RUN以run实际输出为准。主表为summary.csv、scores_wide.csv、training_costs.csv、REPORT.md，NICE子目录独立汇总；保留Initial gate、frozen-plan、逐题输出／判分、GPU采样、所有session／rank日志和清理凭据。结果包不带权重／optimizer／Arrow缓存；已完成分支权重按协议删除，原始资产和warmup参考留服务器。

另附EXP001_REPORT.md：准备／预检／Initial／三域各方法各LR各epoch／NICE／标签分布／恢复及清理逐项标记完成、失败或未执行，列真实耗时／token／曝光及磁盘／GPU峰值。外部服务和GPU价格未提供时货币成本留空，不编造金额。
