# GIP+SC（静态 baseline，内部名 `gip_sc`）

日期 2026-12-15。论文：*GIP: Aligning the Query Space*（EMNLP 2026），
https://aclanthology.org/2026.emnlp-main.1814/ ，本地 PDF 核对 Algorithm 1、
式 (9)、§5.1 与附录 C.2。仓库只新增这一项，不新增 MA/ADG/NAIT/RICo/V2。

## 1. 论文算法与本仓库实现

论文 SC（self-compression）为单个评分通道：候选向量矩阵 `X`（N×d，逐行 L2
单位化），初始分数 `g = X @ (X.T @ ones(N))`，包含自身项；SFT 取 `lambda=1`。
参考形式 `w=g`，每步在未选集合最大化 `w[j]^2`，选中 `s` 后对未选 `j` 更新
`w[j] -= (X[j]·X[s]) * w[s]`。必须保留带符号系数，禁止先按初始分排序、负值截 0、
正交重拟合、逐步归一化、随机补足或隐式近似。

对单通道 SC，等价残差为 `r = sum_i X[i]`，每步全局扫描所有未选块选
`argmax_unselected |X @ r|`（并列取最小规范 `data_id`），随后
`r -= lambda * (X[s]·r) * X[s]`。完整扫描保证跨块全局最优，禁止每块独立选 K；
生产不分配 N×N Gram。复杂度：O(NdK) 时间、O(Nd + N) 主存（分片 mmap 读取）；
N=100000、d=768 的 FP32 原向量约 293 MiB（FP64 约 586 MiB，本实现只存 FP32 向量、
以 FP64 维护残差/扫描累加）。K=10000 有约 7.68e11 次向量分量乘加，低成本优势主要
来自三模型共享；不承诺秒级。

- 数值策略：`float32_vectors_sequential_float64_residual_chunk_global_scan_v1`；
  初始残差按规范有序 ID 顺序逐行 float64 累加；块大小变化不改变残差累加顺序；
  全零剩余残差时按最小 ID 确定性完成；
  每步 trace 记录 rank、ID、signed residual、squared gain、initial SC、residual norm²。
- 初始 SC 存入公共 `ScoreTable` 作为报告/溯源；最终名单只取 greedy 有序 ID，
  下游不得按初始分重新排序。
- 位置：`src/self_curate/baselines/gip_sc/{inputs,encoder,vectors,greedy,selector,consumer,binding,training_gate}.py`，
  registry `gip_sc`，CLI 子命令 `gip-freeze-encoder`、`gip-vector-preflight`、
  `gip-vectors`、`select --method gip_sc --vector-manifest ...`、
  `gip-target-job`、`gip-target-jobs`。

## 2. 文本适配与论文未规定项（本地工程选择）

默认输入方案 `paper_v1`，固定文本序列化 `gip_sc_fixed_role_text_v1`，与目标训练
模型无关，不套目标模型 chat template，不读 final benchmark/目标技能标签。所有
消息按 canonical `messages` 只使用一次（多轮 IF 完整保留允许历史角色和最终回答，
不重复拼接）；`PoolView` 已支持交替 user/assistant 多轮消息并保留完整 `messages`。

| 域 | 默认文本适配 | 答案是否进入 encoder | 说明 |
|---|---|---|---|
| IF | `history:`（仅已有允许历史）→ `instruction:` 最终 user → `response:` 最终 assistant | 是 | 对应 Alpaca instruction/context/response；canonical 中没有独立 context，历史消息作为 context，不重复追加 |
| Coding | `history:`（如有）→ `instruction_and_context:` canonical user（题面+starter 上下文）→ `reference_solution:` 最终 assistant | 是 | 项目适配，不是论文 MMLU/代码任务原样；不重复拼接 starter |
| Math | `instruction:` 最终 user 问题文本（canonical ordinary prompt） | **默认否** | 论文只写“GSM8K uses the question as the instruction”，未明确答案；默认方案排除答案，另提供独立 `math_question_solution_v1` 包含答案，独立身份与缓存 |

其他工程选择：ModernBERT eval + `torch.inference_mode()`；`last_hidden_state`
在 `attention_mask` 有效位置（含 tokenizer 默认 special tokens）均值池化后逐行
L2 归一化；向量存 FP32；不使用论文预训练部分 512 token 作为 SFT 截断上限。
默认 `max_length` 使用 encoder/tokenizer 实际支持上限（正式 ModernBERT-base
配置为实际 `max_position_embeddings`）；超长默认报首个 ID/长度/统计并阻断，不静默截断；
显式 `--chunking length_weighted_v1` 才启用分块长度加权（内容 token 分块、逐块池化
后按 token 数加权再 L2），独立身份与缓存，不自动切换。空文本、重复 ID、无效 mask、
零范数、NaN/Inf、异常维度/缺失行拒绝。

**与统一 SFT 协议的差别**：论文直接比较的是特定微调配方（如 LoRA/自定义预算），
本仓库 GIP+SC 只产生静态选集，随后走项目统一 Full-parameter SFT 协议（M0 原始
Checkpoint、目标模型自有 tokenizer/长度/监督检查）；不改变目标模型训练协议。
`gip_sc` 是 Track A 静态 baseline，目标比例由公共 config `data.selection_ratio`
（EXP002 默认 0.1，公共取整规则得 K），不写死 10%；可显式改 K，不同 K 只复用向量，
各自发布独立选集。

## 3. 资源准备与冻结（准备端；运行端离线）

论文本地模型：https://huggingface.co/answerdotai/ModernBERT-base 。
仓库不伪造 revision。准备机（允许网络）执行：

```bash
# 在联网准备端解析真实 commit 并下载、写内容指纹；运行端 local_files_only
python -m self_curate.baselines gip-freeze-encoder \
  --repo answerdotai/ModernBERT-base --revision main \
  --output /assets/modernbert-base --download
# /assets/modernbert-base/encoder-lock.json 保存解析出的实际 40-hex commit、
# weights/config/tokenizer 内容树 fingerprint 与 max_position_embeddings。
```

正式路径缺 40-hex commit 或权重/tokenizer/config 内容指纹不一致时阻断；
运行过程 `local_files_only=True`，不联网、不需要评审模型/开发集/梯度/warmup/API。
取得资产后把 `configs/baselines/exp-baselines.json` 的 `methods.gip_sc.encoder`
字段（revision、weights/tokenizer/config/tree sha、hidden_size 等）和
`max_length` 填为实际冻结值；未填的 null 是正式阻断项，不是默认值。
本地 CPU 只用显式 synthetic tiny ModernBERT 验证链路，不能作为正式结果。

## 4. 离线预检、向量提取、筛选与缓存

```bash
# 1) 预检：不写向量，检查 tokenizer 长度与身份
python -m self_curate.baselines gip-vector-preflight \
  --pool /data/pools/if --encoder-model /assets/modernbert-base \
  --encoder-lock /assets/modernbert-base/encoder-lock.json \
  --input-view paper_v1 --chunking reject_over_length --max-length 8192

# 2) 向量提取（CPU 默认 device=cpu；可 --device cuda；local_files_only）
python -m self_curate.baselines gip-vectors \
  --pool /data/pools/if --encoder-model /assets/modernbert-base \
  --encoder-lock /assets/modernbert-base/encoder-lock.json \
  --out /data/gip/vectors/if --device cpu --batch-size 32 \
  --input-view paper_v1 --chunking reject_over_length --max-length 8192
# 中断后用 --resume；完整缓存再次调用是 cache hit（不加载 encoder、不重算）

# 3) CPU 静态选择（独立方法和 config 已写入 configs/baselines/）
python -m self_curate.baselines select \
  --config /data/configs/exp-baselines-resolved.json \
  --pool /data/pools/if --method gip_sc \
  --vector-manifest /data/gip/vectors/if --out /data/gip/selection/if
# 同一请求同一 --out 再跑返回 cache_hit=true, encoder_loads=0, greedy_executions=0;
# 不同 K 换 --out 与 data.selection_ratio，复用同一 vector manifest。
```

向量 manifest 绑定 domain、canonical pool identity（保留 source pool fingerprint
与目标 tokenizer 信息但不让目标 tokenizer 决定向量身份）、规范有序 ID、逐条
content/实际输入哈希、输入方案/模板版本、encoder revision 与权重/tokenizer/config/
tree 内容指纹、长度规则、pooling、精度、维度、分片文件 SHA/清单、生产实现哈希、
显式 synthetic 布尔标记；不包含 K 或目标模型。读向量时从实际 PoolView/config 独立推导预期
身份，禁止自报自验：跨域、改文本、改向量字节、同尺寸内容改变、改模型/template/
精度、改顺序或篡改分片均拒绝；正式路径拒绝 synthetic。`synthetic` 必须在 lock/
vector manifest/vector_identity/encoder_identity/complete 全部显式存在且一致；
缺失或冲突拒绝，不能把 synthetic 改成 false 来证明正式正例。向量输出分片、先写部分
计划、校验后原子替换；中断目录没有 `complete.json` 不可当成功缓存，`--resume` 只
跳过已有校验分片。选集 artifact 身份额外绑定 vector identity、算法版本、lambda、
K、tie-break、numeric policy、有序 ID/集合哈希与 synthetic，并写入公共
`selection_receipt.json`（含冻结 `selection_binding`）、外层 `complete.json`
（含 `synthetic`、逐文件 `file_sha256`、selection 互引）及 selection artifact
complete/metadata。选集发布顺序是 steps → selection artifact → 外层 complete；
同一输出使用跨进程锁，缓存命中核对 complete/selection/steps/receipt 文件集合、
校验和、互引及当前 pool/config/vector 预期；缺失、替换、截断、步骤篡改或旧的
“外层 complete 先于 selection”半成品均拒绝，只有外层 complete 缺失但其余
已发布且校验通过时才零 greedy 补写 complete。合法缓存重用为
`cache_hit=true, encoder_loads=0, greedy_executions=0`。

## 5. 三模型共享选集与训练消费

同域、同规范池与输入、同 encoder/算法配置、同 K 时只生成一次向量和一次选集；
Qwen3-4B、Llama-3.1-8B-Instruct、Mistral-7B-Instruct-v0.3 三份训练 job 通过现有
`selection_job` / `verify_training_job` 消费同一不可变 artifact。目标模型仍独立
核验可训练性、tokenization、长度和 response-only 监督（使用项目 `encode_example`
逐模型检查；不合格明确阻断，不替换/截短）；训练输出目录、优化器/模型回执独立。
若目标池只是不同渲染（同 canonical 内容）可用 `gip_sc.consumer.verify_target_training_job`
核验 canonical 身份后消费；不删除通用 pool 校验字段。控制端必须先冻结
`selection_receipt.json`、`selection_binding`（钉住 identity_hash、有序 ID hash、
selected-set hash、method、K、domain、canonical pool identity、vector identity/
manifest hash、算法/lambda/tie-break/numeric policy、profile、synthetic）或训练
plan/job 中的同一 binding；consumer 禁止从待验 artifact 读取 expected 或调用
`verify_selection_reuse(identity, identity)`。同池不同 K/lambda、重排选集并重算
自洽 hash、非 GIP、错误模型、缺失/冲突 synthetic 与未提供可信 expected 均拒绝。
正式消费 `formal=True` 拒绝 synthetic；本地 tiny 只验证 synthetic 全链及拒绝矩阵。

目标 tokenizer 指纹 `tokenizer_sha256` 由真实 tokenizer 内容（backend 序列化与
tokenizer 文件 SHA）、chat template/renderer identity、special tokens/ids 与监督
策略版本（`last_assistant_only_v1` 或 `assistant-payload-and-template-eos-v2`）
共同派生，并绑定目标 job model 名称/模型资产指纹与 max_length；逐模型独立加载
渲染，不使用 `name_or_path` 冒充 tokenizer 指纹。监督检查实测单/多轮 IF、
system/user/history 全 mask、最终 assistant payload + 尾部 EOS 保留、超长拒绝。

```python
from self_curate.baselines.gip_sc.consumer import verify_target_training_job
job = verify_target_training_job(
    base_job, artifact_path=selection_artifact, pool=pool_view,
    target_model="qwen3_4b", tokenizer_path=target_tokenizer_dir, max_length=8192,
    trusted_receipt=selection_dir / "selection_receipt.json",  # or trusted_plan / expected_identity
    formal=False,  # formal=True rejects any synthetic marker
)
# 内部用可信 expected/binding 调 selection_job + verify_training_job，
# 并复用项目 encode_example 做逐模型 renderability/length/supervision 核验。
```

`gip-target-job`/`gip-target-jobs` 可从同一冻结 receipt/plan 生成三份独立目标
job（`--workers 1` 串行或 `--workers >1` 并行；`--preflight-only` 只验证不写）；
`integration.build_plan` 把同样的合成标记、identity/binding 写入 plan 与每个 job。

成本/复用记录：向量 manifest 记录 rows、有效 token 数、encoder forward batches、
编码耗时/峰值 RSS；选集记录 greedy steps、向量 cache 命中、encoder load 0；同一
选集被三模型消费不重复记三份向量/筛选费用；本地 CPU 无 GPU 计量为 unavailable；
不声明 N=100000 K=10000 已实测（只做小 K 实测和线性估算）。

## 6. 故障定位与本地验收命令

- 本地端到端（CPU tiny ModernBERT synthetic、数值 oracle、CLI、缓存、三模型、内存）：
  `python runs/check_gip_sc.py`；日志 `runs/gip-sc-check*.log`。
  内存探针 `python runs/gip_sc_memory_probe.py <out> large|small`。
- 2026-12-16 生产复核套件：
  `python runs/check_gip_sc_production_review.py`（synthetic 全链/反例、独立
  binding、三模型 tokenizer/监督、串并行 `gip-target-jobs`、缓存双进程/恢复/
  篡改拒绝、K=3/32/128 常驻向量耗时拆分）；
  `python runs/gip_sc_k_timing_probe.py <out> 100000 768`（固定场景实测 K=3/32/128，
  K=10000 仅斜率外推且明确 `measured=false`）。
  NICE 生产窗口复核：`python runs/check_nice_production_recovery.py`（无注入正常
  路径所有有效 NICE attempts 持久化 + v3/v3_no_trace 非首 attempt 三窗口恢复）。
- 既有回归：`runs/check_baseline_short_contract.py`、`runs/check_baseline_short_numeric.py`、
  `runs/check_artifact_job.py`，以及 G 轮检查脚本（见 progress/decisions）。
- 常见故障：`blocked_resource`（缺 encoder lock/模型/正式身份/synthetic 被正式拒绝），
  `stale_cache`（池/文本/模型/模板/精度/有序 ID/配置变化），`invalid_pool`（超长/
  空文本/无效监督），`infeasible_quota`（K>N 或目标模型不合格），`integrity`（分片/
  manifest/pending/evidence 篡改）。所有拒绝不回退其他方法、不生成替代选集。

## 7. 交付服务器 Codex 可执行 prompt

```text
在联网准备机执行：
python -m self_curate.baselines gip-freeze-encoder --repo answerdotai/ModernBERT-base --revision main --output /assets/modernbert-base --download
核对 /assets/modernbert-base/encoder-lock.json 的 repo_id/revision(40-hex)/weights_sha256/tokenizer_sha256/config_sha256；
把 configs/baselines/exp-baselines.json 的 methods.gip_sc.encoder 与 max_length 填为该 lock 实际值（不要编造 revision），
补全 models/training/budget/approvals 后保存 resolved config。此时仍未批准自动启动。
在目标服务器（离线变量开启、local_files_only、无外部 API）依次：
python -m self_curate.baselines gip-vector-preflight --pool <domain-pool> --encoder-model /assets/modernbert-base --encoder-lock /assets/modernbert-base/encoder-lock.json --input-view paper_v1 --max-length 8192
python -m self_curate.baselines gip-vectors --pool <domain-pool> --encoder-model /assets/modernbert-base --encoder-lock /assets/modernbert-base/encoder-lock.json --out <vectors-dir> --device <cpu|cuda> --batch-size 32 --max-length 8192
python -m self_curate.baselines select --config <resolved-config> --pool <domain-pool> --method gip_sc --vector-manifest <vectors-dir> --out <selection-dir>
用可信 receipt/plan 生成并核验三份独立目标 job（同一不可变 selection artifact，各自 tokenizer/长度/模型资产/监督指纹与独立输出目录）：
python -m self_curate.baselines gip-target-jobs --artifact <selection-dir>/selection --pool <domain-pool> --targets <targets.json> --trusted-receipt <selection-dir>/selection_receipt.json --workers 3 --preflight-only
python -m self_curate.baselines gip-target-jobs --artifact <selection-dir>/selection --pool <domain-pool> --targets <targets.json> --trusted-receipt <selection-dir>/selection_receipt.json --workers 1 --out-dir <jobs-dir>
# targets.json 每项含 target_model/tokenizer/base_job/out；formal 模式以 --formal 拒绝任何 synthetic。
再通过现有 selection_binding/selection_job/verify_training_job 和统一 SFT 训练/benchmark 流程提交。报告实际 revision、向量/选集 hash/identity binding、encoder forward 次数、greedy 次数、缓存命中、peak RSS、每模型 tokenizer_sha256/template/special tokens/监督指纹与任何拒绝；不要把 synthetic tiny/脚本 HTTP 当真实结果，不操作 Git，不改 EXP001。
```


## 8. 2026-12-16 生产复核增补（NICE 恢复、synthetic、独立预期、缓存、K 扫描）

本轮在不改 GIP+SC 数学算法（全量全局扫描、顺序残差、lambda=1、无 NxN 分配）
的前提下完成：

1. NICE 正常路径状态机：所有有效 NICE attempt 无条件先落盘
   `pending-nice-attempt.json`（覆盖完整 flow/role/ledger/evidence 文件集及 SHA、
   model/header/exposure/snapshot history），再落盘 attempt，再清 pending；保留
   `nice-operation.json`/`nice-publication.json` 作为证据。故障环境变量只触发
   中断，不再决定是否写或写哪些内容。NICE 发布后、Leval/Lopt 之前也持久化
   operation/publication（含 frozen context identity、batch/program/model/flow/
   evidence file SHAs、NICE report/distribution）；恢复校验后直接继续
   Leval/Lopt，不重算 NICE rollout/scoring，不重复计费；pending 校验覆盖非首
   attempt、state 已提交而 pending 未清理窗口、证据/评分/角色调用/账本/文件 SHA/
   模型/批次/历史；非 NICE v0 不产生任何 pending/operation 文件。
2. synthetic 从 lock/vector_identity/encoder/complete 统一派生并校验显式 bool：
   向量 manifest/complete/formal 拒绝、选集 identity/scorer/extra、公共
   `selection_receipt.json`、外层 `complete.json`、selection complete metadata、
   cache hit、consumer、`integration.build_plan` 与每个训练 job 全链一致；缺标记
   或冲突拒绝，正式消费拒绝 synthetic，禁止翻转 synthetic=false 证明正例。
3. 独立预期复用：新增 `gip_sc/binding.py`；控制端 frozen receipt/plan/expected
   identity 钉住 identity_hash、有序 ID hash、selected-set hash、method/K、域/
   canonical pool、vector identity/manifest hash、算法/lambda/tie-break/numeric
   policy、profile、synthetic。consumer 去除自验（禁止从待验 artifact 取 expected
   或 `verify_selection_reuse(identity, identity)`），拒绝同池不同 K/lambda 互换、
   同 K 改序重算自洽 hash、非 GIP、错误模型、swap/缺失 binding；canonical 跨渲染
   目标池仍允许消费。真实 tokenizer 指纹由 tokenizer 内容/模板/special tokens/
   监督版本/模型资产与 max_length 派生，逐模型独立渲染；单/多轮 IF、system/user/
   assistant 历史 mask、最终 assistant EOS 监督、超长拒绝均实测。新增
   `gip-target-job`/`gip-target-jobs` CLI（串行/并行/预检，独立三份 job）。
4. 选集缓存：发布顺序 steps → selection artifact → 外层 complete；跨进程锁；
   cache hit 校验 complete hash/files 逐文件 SHA、run manifest/artifact 互引、
   receipt hash/synthetic/binding、selection artifact identity 实际预期、steps
   完整性/顺序/哈希、selection 与公开 receipt/complete 互引；修改 steps/metrics、
   截断 complete、缺失 selection 或旧“complete 先于 selection”半成品拒绝；仅缺
   外层 complete 但其余已校验时零 greedy 补写且保留原 complete hash；双进程并发
   一算一命中；中断 selection 发布重跑恢复正常。
5. 常驻向量 K 耗时（同一常驻矩阵，N=100000、d=768、chunk_rows=2048）：
   scan K=3/32/128 分别 0.706s / 7.170s / 27.171s（每步 0.235/0.224/0.212s），
   初始化 residual+scores 合计 0.336s，向量数组写入 1.616s、读取 0.124s，
   编码/步骤写文件随 K 另列；用实测 K=3→128 增量斜率外推 K=10000 总耗时约
   2118s（`k10000_estimate_not_measured.measured=false`，绝不冒充实测）。
   本轮另保留旧 mmap probe 作为固定场景；新探针分开初始化/扫描/编码/IO。

本地证据（均 synthetic CPU，仅本地验收）：
- `runs/check_gip_sc_production_review.py` -> `runs/gip-sc-production-review.log`，
  exit 0，root `runs/e2gpr-12160144-39f71e`。
- `runs/check_nice_production_recovery.py` -> `runs/nice-production-recovery.log`，
  exit 0，root `runs/e2np-12160126-667469`（v3 + v3_no_trace 三窗口 × 非首 attempt；
  无注入基线 15 attempts 全部保留 operation/publication 与 per-attempt commit
  marker；v0 排除）。
- `runs/check_gip_sc.py` -> `runs/gip-sc-check-production.log`，exit 0，root
  `runs/e2g-s-12160146-2c8fb8`（算法 oracle、CLI、缓存、三模型、内存回归）。
- 旧 24 格故障矩阵回归：`runs/check_exp002_faults.py` ->
  `runs/repair-faults-production.log`，exit 0，root `runs/e2f-12160209-9dc10c`；
  旧证据只读核对：`runs/e2g-s-12152243-3e06d1` 的旧 receipt hash 无效且
  selection complete metadata.synthetic=false 与 vector/identity synthetic=true
  冲突，新代码均拒绝，旧目录未改动。

真实 ModernBERT-Base 权重/tokenizer/40-hex commit 冻结、真实 GPU 目标 SFT、
官方 checker/Adam/grader/benchmark 与站点审批仍为服务器项；本轮未使用 GPU、
外部 API/Git 或修改 EXP001/旧证据目录。

## 9. 2026-12-16 训练入口终验增补（GIP+SC training gate）

在不改变第 1 节数学算法（全量全局扫描、顺序残差、lambda=1、无 N×N Gram）
的前提下，补齐 GIP 选区到真实训练器之间的独立终验。旧证据
`runs/e2gpr-12160144-39f71e/jobs-serial/*.json` 的四个反例（原样、删
`target_model_verification`、顶层 `synthetic=false`、`target_model=other`）在
修复前公共 `verify_training_job` 均返回成功选集，删除 `selection_artifact`
返回 `None`；本轮新门禁对五个变体均拒绝，且不修改旧目录。

### 9.1 公共接口与独立期望

- `selection_artifact.verify_training_job` 保留普通无 artifact 任务原行为；对
  声明或由计划锚定为 `gip_sc` 的 job 转入独立 `gip_sc.training_gate` 终验，
  不再只做旧版表层字段检查。`consumer.verify_target_training_job` 与
  `verify_training_job` 分层，避免互相递归。
- `gip_sc/training_gate.py`：`verify_gip_training_job` 是带冻结计划锚点的最终
  门禁；`verify_gip_training_job_standalone` 用于公开校验/直接训练入口；
  `enforce_plan_job_gate` 是串行/并行 worker 与 resume/复用/retired 回执前的
  统一入口；`plan_context_for` 绑定计划 config hash、`gip_targets[model]` 及其
  hash、`job_id`、method、plan synthetic。`training.ordinary.train` 直接入口在
  接触 CUDA/模型前走 standalone gate。
- GIP 身份从冻结计划的方法/job 记录识别（`plan.gip_jobs`、计划 job 的
  `method`/binding/identity），不信任待验 job 自报。job 删除 `method`、
  `selection_binding`、`selection_artifact`、`target_model_verification` 或
  删除整个 artifact 字段，也不能落入普通分支；计划里的普通 initial job 和
  原生无 artifact 任务仍保持原路径。
- `integration.build_plan` 新增 `target_specs`（每目标至少
  `model_path`/`tokenizer_path`，可带 `base_job`/`training`/`formal`/
  `supervision_policy`/`max_length`）；为 GIP 生成经核验的 job，并在计划写
  `gip_targets`、`gip_jobs`（含 binding/identity/verification/anchor hash、
  synthetic/formal）和计划级 `formal = not synthetic`。物化消费使用 control-side
  receipt 中的冻结 binding/identity，并校验 receipt 的 outer `complete.json`
  与全部文件 SHA，禁止从待验 artifact 派生期望。
- `training.build_job` 的 GIP 路径物化实际有序数据到独立
  `*-gip-training-data.jsonl` 并返回已核验 job（含 `verification_hash`、
  `gip_training_anchor`、`data_sha256`、`target_pool_path` 等），不再写只含
  ID 的 `selected_ids.jsonl` 伪数据。`verify_job` 走统一 GIP 门禁。CLI
  `emit-train-job` 与 `gip-target-job(s)` 增加 target/plan 参数；GIP 未显式传
  `max_length` 时从 base job 的 `training` 推导并与计划配置一致。
- 串行/并行调度在真正调用 trainer 之前、以及 `already_complete`/复用/retired
  回执之前执行统一 gate；未完成作业重启必须重新验证当前计划、资产和数据，
  失败时 trainer 调用为 0。`workflow.py`/`parallel_run.py`/评测阶段按
  `job.get("method")` 过滤，不因删字段抛 KeyError。

### 9.2 终验内容

- 从冻结计划、可信 receipt/binding 与站点实际资产独立重建期望：计划 hash、
  `gip_targets` 模型/ tokenizer 路径与 hash、实际模型配置/权重指纹、实际
  tokenizer backend/内容、chat template/renderer、`max_length`、监督策略、
  计划/分支训练配置一致性、目标模型别名、pool 及 `target_pool_path`、数据
  文件 SHA 与实际逐行有序内容、K/count/ids、selection identity/binding、
  `verification_hash`、training anchor 与计划 marker、`synthetic`/`formal`
  各层一致、站点 backend 资产配置/模型 hash。缺失、冲突、跨模型交换、
  自洽重签后的数据内容/artifact 重排、错误长度/模板/模型资产/策略均拒绝；
  正式路径拒绝任何 synthetic 标记或被翻成 false 的合成链。
- 监督逐行校验：`training/supervision.py` 新增 `build_expected_example` 与
  `validate_encoded_example`，`encode_example` 复用同一生产模板逻辑。按最终
  assistant 结束位置与合法结束 token 序列核对实际训练的 `labels` 与
  `input_ids`；允许尾标后的模板换行和 padding；拒绝正文 EOS、漏尾标、
  错误监督 user/system/历史 assistant、`last_assistant_only_v1` 下 supervised
  历史 assistant，以及空答案只剩终止符。默认策略统一为
  `training_config` 的 `assistant-payload-and-template-eos-v2`；预检显式
  `max_length`/策略不得与训练配置分叉。
- 跨渲染仅 GIP 放宽：按锁定源池 canonical pool identity、逐 ID canonical
  内容与实际有序内容校验；其他方法仍保留严格 `pool.fingerprint` 比较，不得
  静默替换超长行。非 GIP 普通正例仍可训练（1 次 trainer 调用），非 GIP
  跨渲染被拒绝。
- 交付/验收证据（本地 CPU tiny synthetic，仅本地验收）：
  - `python runs/check_gip_training_gate.py` -> `runs/final-check_gip_training_gate.log`，
    exit 0，root `runs/e2gate-12161614-4c5f78`。三目标正例在串行和并行
    调度各到达真实可计数 CPU trainer 各 1 次、resume 0 次、同选集
    `coding-004,coding-023,coding-010`、逐样本 11 supervised/10 payload tokens、
    三个独立 tokenizer/template/supervision/verification 指纹；`training.build_job`
    三模型正例各 1 次 trainer；llama31_8b 跨渲染 pool 完整计划到训练正例；
    非 GIP 普通正例串并行各 1 次 trainer。17 类负例（含旧证据 5 变体、
    方法/binding/artifact/target 核验删除、错误模型资产/模板/长度/策略、
    跨模型核验交换、formal synthetic 运行时与 build、数据 SHA/内容篡改、
    自洽重签数据内容、自洽重签 artifact 重排）在串并行均拒绝且 trainer
    0 次；未完成重启篡改数据后复验拒绝且重试 trainer 0 次；直接训练入口
    在 CUDA 前拒绝；严格监督反例（漏尾标、正文 EOS、user/system/历史
    assistant 被监督、last-only 历史 assistant、空答案仅终止符）全部拒绝。
  - 回归：`runs/check_gip_sc_production_review.py` -> `runs/final-check_gip_sc_production_review.log`
    exit 0 root `runs/e2gpr-12161614-153b4e`；`runs/check_gip_sc.py` ->
    `runs/final-check_gip_sc.log` exit 0 root `runs/e2g-s-12161614-ed41a9`；
    `runs/check_artifact_job.py`、`runs/check_baseline_short_contract.py`、
    `runs/check_baseline_short_numeric.py`、`runs/check_v3_same_input.py`、
    `runs/check_g2_visibility.py`、`runs/check_exp002_alignment.py`、
    `runs/check_exp002_cli_roundtrip.py`、`runs/check_v1_production_closure.py`、
    `runs/check_nice_production_recovery.py` 对应 `runs/final-check_*.log`
    均 exit 0；普通 12 分支与 24 故障矩阵结论见 `docs/progress.md`。
  - 真实 ModernBERT-Base 权重/tokenizer/40-hex commit 冻结、真实 GPU 目标
    FSDP2 SFT、官方 checker/Adam/grader/benchmark 与站点审批仍是服务器项；
    K=10000 仍只做斜率估算且 `measured=false`；本地未使用 GPU、外部 API、
    Git 或付费服务。
