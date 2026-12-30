# EXP002 正式消融与 baseline 启动交接（准备版）

状态：**准备版（尚未确定用户参数，尚未批准，不启动真实实验）**。  
本文件是服务器启动总入口；只做正式准备、配置解析和现有框架调用编排。本地 CPU 验收已完成的最小范围见第 9 节；真实模型、GPU/FSDP2、官方 grader/容器、环境与站点审批仍为服务器待验收项。

相关专用文档（沿用，不重复实现，不改旧配置/旧结果）：

- 最新实验一（内部编号 exp003，用户称最新实验一）：[HANDOFF_DATA_MODEL_EXTENSION_ZH.md](HANDOFF_DATA_MODEL_EXTENSION_ZH.md)、[exp003_three_models.json](../configs/ordinary/exp003_three_models.json)、[exp003_runtime.example.json](../configs/ordinary/exp003_runtime.example.json)
- 四组消融与 Full smoke 协议：[HANDOFF_EXP002_ABLATIONS_ZH.md](HANDOFF_EXP002_ABLATIONS_ZH.md)、[HANDOFF_FRAMEWORK_FULL_SMOKE_ZH.md](HANDOFF_FRAMEWORK_FULL_SMOKE_ZH.md)
- baseline 体系：[baselines/README.md](baselines/README.md)、[baselines/GIP_SC_ZH.md](baselines/GIP_SC_ZH.md)、[BASELINE_SHORT_TEST_ZH.md](BASELINE_SHORT_TEST_ZH.md)（仅借鉴准备/校验/调度/故障经验；短测的 9B/Coding、5%、200 选 10、测试 API 和替身均不进入正式计划）
- 公共契约：[p0_interfaces.md](p0_interfaces.md)、[p1_handoff_interfaces.md](p1_handoff_interfaces.md)

## 1. 开头必须确认的待填写项

正式配置文件只有一个范围入口：

`configs/ordinary/exp002_formal.json`（schema `ordinary-exp002-formal-v1`）。

当前保持未定，**null 不是 0、10% 或默认值**：

| 字段 | 当前值 | 用户/服务器填写要求 |
|---|---|---|
| `datasets` | `null` | 必须选择登记的数据集名称/对象列表；禁止默认 IF/Coding 或测试池 |
| `dataset_registry` | `{}` | 按第 2 节格式登记每个冻结数据池；多个数据集独立冻结、独立比较，禁止默认混池 |
| `selection_fraction` | `null` | 显式单位与高精度解析；范围 `(0,1]`。推荐 `{"value":"0.10","unit":"fraction"}` 或 `{"value":"10","unit":"percent"}`；`ratio` 仅作为 `fraction` 兼容别名；不接受 `"10%"` 含糊字符串 |
| 各数据集 `selection_fraction` | 可覆盖 | 可配置各池单独比例；缺省回退全局 `selection_fraction`，两者都空则正式 plan 拒绝 |
| `subset_epochs` | `null` | 用户确认 `1` 或 `2`（配置支持正整数，正式建议 1/2）；不改算法、不自动跑两套。`1` 对应“静态方法同 K 训练 1 epoch；框架三轮每轮对本轮新数据 1 epoch”；`2` 对应静态 K 训练 2 epoch、四消融每轮 2 epoch |
| `approved` | `false` | 仅在数据集、比例、epoch、外部资产、站点资源、审批全部落实后由服务器显式改 true；`approved=true && synthetic=true` 拒绝 |
| `synthetic` | `false` | 本地 tiny/CPU 测试必须显式 true；正式计划拒绝 synthetic/preview pool，tiny 不能伪装正式 |
| `models` | `["qwen3_4b","llama8b","mistral7b"]` | 可缩小范围；`model_aliases` 中 `llama31_8b -> llama8b` 在边界显式归一，服务器绑定仍须核对 canonical repo/revision/model_hash |
| `baseline_methods` | 8 项 | `length, superfiltering, less, nice, gip_sc, uds, autoselection_k, claude_code_fixed_pool`，可缩小；`base` 引用 Initial、`ours` 引用 V3，不生成重复 Ours 或重复 Initial |
| `ablation_variants` | 四组 | `v0, v1, v3_no_trace, v3`；Ours = V3 同分支 |
| `learning_rates` | `[5e-6, 1e-5]` | 主比较按两档分别报告；可显式指定子集；禁止按最终 benchmark 选择 LR |
| `external_services` | 见配置文件 | 仅准备配置、预算、调用上限、凭据环境变量名清单；不调用、不写入密钥；模型能力未核实项标 `unverified_pending_server_check`，`approved_for_call=false`；不得用短测订阅替代正式模型 |
| `reuse_receipts` | 初始/full/random 空 | 填入只读实验一回执后由计划逐项核验模型、池、K/实际 ID、seed、训练参数、epoch、评测和判分版本；不匹配标 `non_comparable`，缺失标 `missing`，不自动补跑 |

`subset_epochs` 的两种合法解释必须保持分开；正式批准时只选定一个值，不自动生成两套矩阵。

## 2. 数据集登记与新数据源适配

`dataset_registry` 每个条目预留现有接口字段：

```json
{
  "域名": {
    "domain": "coding|math|if|...",
    "pool": "/absolute/frozen/pool-dir",
    "pool_by_model": {"llama8b": "/optional/模型专属池"},
    "source_revision": "...",
    "split": "train",
    "pool_receipt": "/path/receipt.json",
    "label_mapping": {"version": "...", "path": "..."},
    "dev": {"path": "..."},
    "checker": {"domain": "...", "version": "..."},
    "benchmarks": ["..."],
    "selection_fraction": {"value": "0.10", "unit": "fraction"},
    "synthetic": false
  }
}
```

- `pool` 目录必须包含 `pool.jsonl` 和 `manifest.json`；`manifest.json` 必须带 `pool_sha256`。最终分母 `N` 取扣除 `dev_ids`、`final_test_ids`/`test_ids`、`quality_excluded_ids`、`common_training_excluded_ids`/`not_admitted_ids` 或 manifest 显式 `training_pool_ids` 后的冻结训练池；记录分母、取整规则 `floor_then_head_remainder`、`K=floor(N*fraction)`、`q=K//3`、三轮配额 `[q,q,K-2q]`。`K<3` 提前拒绝并报告原因。
- 相同冻结池的三模型共用合法 ID、逐 ID 内容与实际顺序由 manifest/content/order hash 校验；若 `pool_by_model` 给出不同池则按池分开处理并报告 `pool_differences`；缺模型池时保留 `model_dataset_matrix` 的 blocked 原因，不静默删项。
- 预留字段目前缺失会在计划中记录 `adaptation_gaps`；用户之后给新数据源时还需实现/提供的适配项：冻结 source revision + split + checksum receipt、domain/dev/checker/label mapping 契约、质量与共同训练准入生成最终 `training_pool_ids`、领域 benchmark 题目文件/协议/预算，以及 Length 所需的逐模型 tokenizer answer length（若使用 Length）。
- 计划同时输出 `training_contract` 与 `training_diff`：与 `exp003_three_models.json`/`exp003_runtime.example.json` 对比，训练固定要求包括全参含 embeddings/lm_head、FP32 主参数与状态、BF16 前向、global 32、max_length 8192、seed 42、WD 0.01、warmup_ratio 0.03、cosine、Adam betas 0.9/0.999、eps 1e-8、clip 1.0、监督策略 `last_assistant_only_v1`（实际生产模板最终 assistant 正文 + 原生结束序列，user/system/历史 assistant/pad 不监督，拒绝截断/空答案/漏尾标；生产 `encode_example` 与 `build_expected_example` 已核对）。
- 外层协议说明：现有完整框架 3 轮、每轮对本轮新数据训练，共 K 个唯一 ID；`subset_epochs` 控制每轮/静态 K 的 epoch 数。每轮使用新的 optimizer/scheduler，warmup 按该轮总优化步数的 0.03 计算，尾批保留（`dataloader_drop_last=False`）；静态 baseline 从 M0 一次训练冻结 K 条 `subset_epochs` epoch。UDS 在线边选边训，不写静态 exact-K、不追加二次 SFT；选择 warmup/候选 SFT 成本单列。

## 3. 模型与外部资产

模型沿用最新实验一（`models` 默认三项，可缩小；别名在边界显式归一）：

| 模型 key | HF 链接 | 固定 revision | family / parser |
|---|---|---|---|
| `qwen3_4b` | https://huggingface.co/Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` | `qwen3` / `qwen3_xml` / non-thinking |
| `llama8b`（别名 `llama31_8b`） | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct | `0e9e39f249a16976918f6564b8830bc894c89659` | `llama3` / `llama3_json` / non-thinking |
| `mistral7b` | https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` | `mistral` / `mistral` / non-thinking |

其他外部 HF/数据集/benchmark/checker 版本与链接见 `docs/HANDOFF_DATA_MODEL_EXTENSION_ZH.md` 与 `configs/ordinary/sources_next.json`/`sources_qwen3_4b.json`；GIP 编码器与 baseline 专用资产见第 5 节及 `GIP_SC_ZH.md`。需要 `HF_TOKEN` 仅用于 Llama 等受限资产下载；令牌只通过执行端环境变量私下注入，不写入配置、bindings、日志、镜像或证据。

外部 API 两项（只准备，不调用）：

- `autoselection_k`：外部 API 用 DeepSeek，模型标识 `deepseek-flash`（当前服务版本 `DeepSeek-V4.1-Flash-1214`，无别名）；端点 `https://api.deepseek.com`；`controller_protocol=openai_chat_completions`；OpenAI-compatible 密钥变量 `OPENAI_API_KEY`（填 DeepSeek key）、可选 `OPENAI_BASE_URL`、`AUTOSELECTION_CONTROLLER_MODEL`、`LLM_MODEL`、`THINKING_MODEL`；预算上限 `max_cost_usd=1`、`max_input_tokens=2000000`、`max_output_tokens=200000`、`max_calls=300`，账本按 DeepSeek Flash 高峰价保守计；服务能力/上游锁/候选 broker/SAE 未核实项必须待在计划 blockers 中；不用 Qwen SAE 代替其他模型，不套旧短测 M4/高低分控制。
- `claude_code_fixed_pool`：`claude-sonnet-5-5`（项目选择非论文默认）；`claude` CLI、`ANTHROPIC_API_KEY`；预算 `hard_budget_usd=5`、`max_turns=50`、`max_reads=100`、`max_input_tokens=1000000`、`max_output_tokens=100000`、每数据集一次搜索；`cli_version`、服务能力、全池分块/合并/恢复与证据能力未核实前 blockers 阻断，禁止沿用 200 条小池结果。

`less/nice` 额外依赖共享 warmup checkpoint/optimizer state、候选训练/开发梯度与（NICE）rollout/奖励判分执行器；`superfiltering` 依赖冻结 GPT-2 proxy 路径/revision、条件阈值与直接损失掩码/覆盖率报告；`gip_sc` 依赖 ModernBERT-base 真实 40-hex commit 与权重/tokenizer/config/tree SHA；`v3_no_trace`/`v3` 依赖绑定模型与坐标的真实 scoring Adam 资产。缺失只阻断相关方法/分支，不阻断无关分支。

## 4. 单配置准备与离线预检命令

所有命令在服务器 checkout 根目录执行并先固定当前源码；设置 `PROJECT`、`PYTHONPATH="$PROJECT/src"`，确认 `python -c "import self_curate; print(self_curate.__file__)"` 指向本次 checkout。旧实验一/旧 baseline 目录与证据只读，不在原目录续写。

```bash
export PROJECT=/absolute/path/to/current/self-curate
export PYTHONPATH="$PROJECT/src"
export HF_HUB_OFFLINE=1
python -c "import self_curate; print(self_curate.__file__)"
```

### 4.1 环境与资源盘点（CPU，无副作用；空配置也允许）

```bash
python -m self_curate.experiments.ordinary.exp002_formal preview \
  --config "$PROJECT/configs/ordinary/exp002_formal.json"
python -m self_curate.experiments.ordinary.exp002_formal inventory \
  --config "$PROJECT/configs/ordinary/exp002_formal.json" \
  --bindings "$PREP/server-bindings.json" \
  --out "$PREP/inventory"
```

`preview` 输出未展开预览、未定字段与配置差异表；`inventory` 只报告 Python 模块/可执行文件/凭据环境变量“是否存在”的布尔值（不读取或写入值）、checkpoint/benchmark/dataset 路径与 metadata 存在性及可独立启动方法列表，不下载、不调用 API。`--bindings` 缺省时只报告本地环境。

服务器依赖准备沿用最新实验一和 Full smoke 文档：

- 现有 checkout 安装 `pip install '.[server,ordinary]'`（或由准备端构建镜像）；记录 Python/包版本/`environment-lock.json`/镜像 digest；GPU 镜像按执行端现有流程验收 FSDP2（`torch`、`transformers`、`accelerate`、`datasets`、`vLLM`、`trak`、`safetensors` 等）。
- 先只读核验已有资产；相同 HF revision、原始分片、benchmark、checker、环境/镜像 digest 可验证复用；短测产物只在正式合同完全一致且通过正式准入时复用；缺项才下载或补建到新目录，不覆盖旧资产。tokenizer/模板/长度/分词缓存按目标模型与正式配置重新核对。
- GIP 编码器需在联网准备机按 `GIP_SC_ZH.md` 冻结实际 commit/权重/tokenizer/config/tree 指纹；运行端 `local_files_only`；不编造 revision。官方 grader 容器按实验一文档锁 digest 并挂载离线资产。

### 4.2 冻结唯一正式配置

只更新 `configs/ordinary/exp002_formal.json`（或服务器可复制的单一副本，例如 `$PREP/experiment.approved.json`）：`datasets`、`dataset_registry`、`selection_fraction`（可按池覆盖）、`subset_epochs`、`learning_rates` 子集（如需要）、`models`/`baseline_methods`/`ablation_variants` 子集，以及资产完成后由审批流程写入 `approved=true`（`synthetic` 保持 false）。比例建议使用精确对象形式：

```json
"selection_fraction": {"value": "0.10", "unit": "fraction"}
```

生成只读冻结计划（会拒绝缺失/未定字段，不把 null 当 0/10%；正式计划默认 `approved=false` 为待审批/审核计划；`--approved` 需配置本身允许且所有字段已解析）：

```bash
python -m self_curate.experiments.ordinary.exp002_formal plan \
  --config "$PREP/experiment.resolved.json" \
  --out "$RUN/plan"
python -m self_curate.experiments.ordinary.exp002_formal validate \
  --plan "$RUN/plan/plan.json"
```

计划输出（不可覆盖，冻结 `plan_hash`）：

- `plan.json`：配置 hash、源码 hash 说明、数据集分母/K/三轮配额、模型归一/别名、`model_dataset_matrix`、`initial_jobs`（按模型+协议去重，仅缺失补测）、`jobs`（静态 baseline、UDS online、四消融分支）、`selection_records`、`shared_inits`、`shared_baseline_resources`、`ablation_plans`、`references`（base→Initial、ours→V3）、`dependency_table`、`result_table`、`method_readiness`、`ready_methods`/`blocked_methods`、空结果表状态字段、外部服务预算配置、训练差异表、`adaptation_gaps`、清理与隔离策略。
- 计划先把扣除 dev/test/quality/common-training 后的合法池写到 `legal-pools/<hash>/`，所有 job / selection command 绑定该合法池（`source_pool` 只作来源记录）；分母 N/K 来自合法池。
- 四消融作业的 `bundles_root`、`bundle_dir`、`bundle_path`、`run_dir`、`ablation_output` 均按数据/池/模型/变体/LR/计划身份隔离；24 项三模型×四变体×两 LR 的 `(bundles_root, ablation_entry_key)` 和路径全部唯一，禁止两个作业共用 bundle 目录。
- `dependency-table.json`、`results-table.json`、每个 baseline 的 adapted `baseline-configs/...json`。
- 四消融在 `ab/<dataset-pool-hash>/<lr>/plan.json` 复用现有 `exp002_ablation` 展开；每模型/数据集/池/seed 生成一个共享包（M0、S0、initial dev、首轮 Lopt policy→P0、focus 共享一次，跨四变体与两 LR 复用），各变体×LR 目录独立；Ours 仅引用 V3，不生成第五个 Ours；base 仅引用 Initial，不重复 Initial 作业。
- 结果表每行含模型、数据集、比例、方法、LR、每 benchmark 的 Initial/Final/差值（初始 `missing`）、成本（`missing`/not_run）、状态、证据路径；状态区分 `prepared_not_run`/`prepared_synthetic`/`synthetic_verified`/`blocked`，不伪造正式结果。

### 4.3 配置切换快速验证（真实资产就绪前也可做）

- 空配置 `preview` 成功、`inventory` 成功；对空配置执行 `plan` 返回非零且不产生输出目录；`execute` 缺审批/缺字段在启动前拒绝。
- 建议先在计划中检查 `training_diff` 无研究参数差异（除 `subset_epochs` 待定）和 `ready_methods`/`blocked_methods`；缺失资源只阻断对应方法，可独立启动的 baseline 列表在 `independent_startable_baselines`。

### 4.4 消融 bundle 物化/校验与 Initial 独立执行命令

本地 synthetic 验收可以从冻结 job 物化独立 bundle（服务器正式运行应使用审批后的站点 bundle 并先校验，不接受 synthetic）：

```bash
# 仅本地 synthetic：用现有 make_bundle/shared_init 生成器从冻结 job 物化；已存在则只做校验
python -m self_curate.experiments.ordinary.exp002_formal materialize-bundle \
  --plan "$RUN/plan/plan.json" --job-id "<ablation-job-id>" \
  --assets "$PREP/local-ablation-assets.json"
# 正式执行前可先用同一入口校验已准备好的 bundle（会核对冻结路径、variant/LR/epochs/
# global32/监督策略/合法池 N/K/配额/shared package/拓扑与租约设备；缺失或错配拒绝）

# Initial 独立执行/补测：只补缺失；合法复用或已完成回执不重复评测
python -m self_curate.experiments.ordinary.exp002_formal execute-initial \
  --plan "$RUN/plan/plan.json" --runtime "$RUN/runtime-<lane>.json" \
  --bindings "$PREP/server-bindings.json"
# 本研究本地 synthetic 才加 --allow-synthetic；正式计划禁止 synthetic 回执/结果
```

`execute-initial` 会核验复用回执的模型/池/K/seed/协议/结果哈希；`execute` 在进入训练或选择器前对所有已选且无 blockers 的分支执行同一 Initial 依赖门禁。missing、协议过期、模型不符、回执或结果被篡改、正式计划里出现 synthetic 标记均拒绝且 trainer/evaluator 调用次数为 0。Initial/最终回执均不提供给角色；最终 benchmark 采用现有 `sampling_metrics.evaluate`，数学 benchmark 在 `sampling_metrics` 确认时必须记录独立 greedy 与 8 次独立采样并输出 pass@8/avg@8/greedy pass@1 聚合。

## 5. 正式 baseline 逐项接通与共享策略

计划中的每项静态方法都生成 actual jobs（每目标模型×LR 一个训练分支）和就绪状态；静态选集按方法标准共享（Length 按目标 model、超滤/GIP/Claude按数据池、LESS/NICE 按模型跨 LR、AutoSelection 按模型+LR、UDS 在线作业每模型/LR 独立）。固定选集发布后由公共全参 SFT 直接消费，训练时禁止重采样或按 LR 重选；每个 LR 从同一 M0 独立开始。共享选集/共享初始化/warmup 成本只记一次，分支训练成本分别记，总成本为共享+增量求和，缺失保持 missing。

方法落地约定：

| 方法 | 正式计划与执行约定 |
|---|---|
| Length | 使用当前目标 tokenizer 的真实回答 token 长度；相同规则/池才跨任务复用；单模型多 LR 共享选集 |
| Superfiltering | 使用正式冻结 GPT-2 proxy 与配置的 `ifd_threshold`/`prompt_template`/`direct_span_policy`，保留直接损失掩码与覆盖率报告；计划 blockers 明示 proxy/coverage 缺项 |
| LESS / NICE | 共享合法的 warmup/checkpoint/候选梯度资源（见 `shared_baseline_resources`）；坐标/参数范围/loss/投影/optimizer/数据/checkpoint 全身份一致；目标梯度/奖励/排名分离；NICE 按自身正式设置（模板中 MC=20 等）而非框架 M4 或旧实验一高低分；子集 SFT 从 M0 重置 |
| GIP+SC | ?? SC??? ModernBERT-base ?? commit/?? SHA???????????????????????????? LR ???? `selection_key`/artifact????????? `gip_sc.training_gate` / `gip-target-jobs` ??????????????????????? synthetic?? selection_dir ??????????? `select --method gip_sc` CLI ?????????????? CLI??????????? cache-hit ???? complete ???????????????? selection ? |
| UDS | 在线边选边训一次；`online_budget` 记录 candidate rows、每步选量、累计曝光/唯一覆盖、tokens、stop_protocol（模板 `upstream_epochs`，`token_budget_gate=false`，token 记录不设门禁）、updates；不写成静态 exact-K，不追加二次 SFT；成本单列 |
| AutoSelection-K | 现有上游锁/最大 15 次评价/控制器预算；候选 SFT 每次从相同 M0 独立训练并真评价，发布实际评价过的最佳选集；正式最终 SFT 从 M0 起；候选成本单列；SAE/MONA 按需，禁止跨模型资产替代 |
| Claude Code | 正式全池筛选接口、精确 K、`claude` CLI 与预算预检；全池分块/合并/恢复/证据能力未核实前阻断，禁止沿用 200 条小池结果；每数据集一次搜索 |
| base / ours | `base` 仅引用 Initial（M0 评测），不生成重复 Initial 作业；`ours` 仅引用 V3 分支，不生成第五个 Ours |

服务器执行静态选集准备时，使用计划生成的 `baseline-configs/...json` 与既有 `self_curate.baselines select` 入口（GIP/LESS/NICE/AutoSelection 按其专用 CLI 与缓存/特征参数；`claude` 与 AutoSelection 外部 API 在确认能力/预算/凭据后才允许真实调用；本地只看准备配置不调用）。将选集发布到计划 `selection_records[...].selection_dir`（或 `gip-target-jobs` 所需的 artifact 目录），再由正式执行入口消费冻结选集。缺资源方法的命令返回阻断时不影响其他已就绪分支。

## 6. 共享初始化、资源映射与 GPU 调度

1. **GPU 资源与拓扑**：4×80GB 默认单组 FSDP2 micro1×accum8（global32）；8×80GB 可用整组 micro1×accum4，或两个独立 4 卡 lane（各自 global32、独立 runtime/端口/输出/GPU lease，不能共用同一目录/状态）。不固定集群拓扑；每分支独占授权 GPU UUID，训练前停止推理服务确认 UUID 空闲，训练后重启当前 checkpoint 服务并核验模型身份；同一卡不得同时训练和推理。runtime 模板字段复用 `configs/ordinary/exp003_runtime.example.json`（填实际 `hardware.gpu_uuids`、world/micro/accum 乘积 32，评测 replicas/端口按授权卡匹配）。
2. **共享初始化**：对计划 `shared_inits` 每个条目，使用其 ablation plan 与 `shared_root` 调用既有 `exp002_ablation shared-init`，正式模式必须具备批准的 plan/bundle/site approval、bootstrap P0/initial dev 和绑定模型资产（禁止 `--test-profile`/fixture/synthetic）；每个共享包只发布一次，四变体和两支 LR 只读复用。命令形如：

```bash
python -m self_curate.experiments.ordinary.exp002_ablation shared-init \
  --plan "$RUN/plan/ab/<dataset-pool>/<lr>/plan.json" \
  --root "$RUN/plan/ab/<dataset-pool>/s" \
  --records "$PREP/<dataset>/records.jsonl" \
  --skills <skill> [--skills <skill> ...] \
  --bootstrap-bundle "$PREP/bootstrap-<model>.json" \
  --bootstrap-output "$PREP/bootstrap-out"
```

（具体 `shared_root`/ablation plan 路径以 `plan.json` 的 `shared_inits` 与 `jobs[...].ablation_plan` 为准；每个模型/数据集/池/seed 共享一次，跨四变体、两 LR 不重复；上传的 bundle 放在计划 `bundles_root/<entry-key>/bundle/bundle.json`，由现有 server bundle 工具生成，内容包括模型/tokenizer/site/scoring Adam 等绑定。）

3. **执行与恢复**：先执行 `execute-initial`，再使用正式冻结计划的具体分支命令（先带 `--job` 小步验收，再按模型/方法/数据集分批；所有分支在同一冻结 `plan_hash` 下）：

```bash
python -m self_curate.experiments.ordinary.exp002_formal execute \
  --plan "$RUN/plan/plan.json" \
  --bindings "$PREP/server-bindings.json" \
  --runtime "$RUN/runtime-<lane>.json" \
  --job "<job_id>"
# 恢复：加 --resume；已完成分支验证状态/数据/回执后直接跳过，不重复训练或重选；
# 评测中途失败 resume 只补缺失 benchmark，不重训、不重评已有 benchmark
python -m self_curate.experiments.ordinary.exp002_formal execute \
  --plan "$RUN/plan/plan.json" \
  --bindings "$PREP/server-bindings.json" \
  --runtime "$RUN/runtime-<lane>.json" --resume
```

- 章节 `--job` 可重复选择；`--models/--methods/--datasets` 过滤只选择已分配分支，不改变计划；运行目录、状态、成本回执、曝光/history/缓存各自独立，共享只读。真实后端执行会使用 GPU lease、branch lock，并复用现有 `ServerBackend`/`exp002_ablation`/`V3Runner`/`ServerV3BundleRuntime`/`training.ordinary`；四消融分支先按 4.4 校验实际 bundle、合法池、shared 包、训练配置和资源，再走现有 `exp002_ablation`（正式）/CPU trainer（本地 synthetic 接线），并验证实际 state/最终模型/评测回执。
- GIP 分支走专用分派：复用已有 GIP 选集/`baseline_config` → `baselines.training.build_job` 目标 job builder → `gip_sc.training_gate.enforce_plan_job_gate` 独立计划门禁 + `verify_training_job` → 公共 trainer/评测；通用静态执行器仍拒绝绕过。缺 vector/encoder/target model/tokenizer 资产或选集/回执被篡改时在 trainer 前阻断（trainer 0 次）。
- 静态/AutoSelection/Claude/LESS/NICE 选集：若计划目录已有完整且通过身份/哈希/合法池校验的选集产物（GIP 含 immutable artifact/binding；AutoSelection/Claude 为已完成不可变选集），可直接导入消费，即使生成阶段资产 blockers 仍存在；否则通用选择器显式缺 `--vector-manifest`/`--features-manifest`/专用 broker/Claude CLI，不以 `assets=true` 代替。同一 `selection_key` 两 LR 并发首次选择使用跨进程阻塞锁，选择命令只执行一次，等待者不读半成品。
- 执行结果按调用写入 `runs/execution-results/<timestamp>-<hash>.json`，不再互相覆盖唯一 `execution-summary.json`；`summary` 从各分支 receipt/state 和 Initial receipt 重建。
- 正式执行前置门禁：所有字段已解析、`approved=true`、无 `synthetic`、Initial 评测已按模型/协议冻结/核验（缺失只补测）、共享包/资产/模型/tokenizer/监督/模板/max_length/策略/数据 manifest 校验通过。SFT 完成后按现有 Full 协议对最终 checkpoint 做最终 benchmark；每轮外层更新后的 dev/接受按 `accept_completed`，不因提升与否决定接续；最终题目与成绩绝不进入选择/角色上下文/调参，receipt 写明 `final_benchmark_visible_to_roles=false`。
- 断点恢复沿用现有完整 checkpoint/optimizer/scheduler/RNG/step/成本校验；不完整节点不静默重跑。清理只允许在消费全部结束、评估和成本回执完整核验且 runtime 明确启用本分支 checkpoint retirement 时，按现有 `checkpoint_lifecycle` 规则只清理本分支 checkpoint；绝不删除共享 M0/S0/P0、选集、warmup/梯度缓存、数据/题单/旧证据/基座。

## 7. 汇总导出与结果表

```bash
python -m self_curate.experiments.ordinary.exp002_formal summary \
  --plan "$RUN/plan/plan.json" \
  --out "$RUN/summary"
```

输出 `summary.json`/`result-table.json`。固定列：模型、数据集、比例、方法、LR、每 benchmark 的 `initial`/`final`/`delta`，成本（`wall_seconds`、`gpu_hours`、`api_usage`、shared/incremental/total）、`training_status`/`evaluation_status` 分开、可比性 `comparability`/`comparability_problems`、证据路径。所有缺失保持 `missing`（成本缺失不填 0，缺 benchmark 不填 0），不合比较回执写入原因；被篡改的 branch receipt hash/身份会标 `tampered`，不会静默当完成。`formal_run` 仅当计划正式审批且所有发布的分支回执均非 synthetic/`formal=true`/完整时为 true；本地 synthetic 永远 false。状态严格区分未跑/prepared、blocked、合成验证、训练完成评测未完成、tampered、正式完成需真实 benchmark 回执；禁止用本地 synthetic/计划展开冒充正式结果。

## 8. 本地 CPU 最小验收（已执行，仅 synthetic）

最新执行链返修验收（2026-12-16，仅本地 CPU/tiny fixture/显式 synthetic；真实资产/GPU 未用）：

- `python runs/check_exp002_formal_execution.py` → exit 0，root `runs/e2exec-12162134-866bc7`，日志 `runs/check_exp002_formal_execution.log`，结果 `runs/e2exec-12162134-866bc7/results.json`。
- 选集/合法池：原始 N=29（25% 原 K 会为 7），扣除 3 条 dev 后合法 N=26、冻结 K=6（配额三轮/静态）；Tags 两个 LR 作业共享同一 `selection_key` 并发首次执行，基线的 `select` CLI 实际调用 1 次，两作业均完成；selected IDs 排除被排除记录；把 raw 池传给作业被拒绝；`execution-results` 产生两个独立结果文件且无固定 `execution-summary.json`。
- `assets=true` 不是资源：仅传布尔 `--assets-json` 时 GIP/LESS/NICE/superfiltering/AutoSelection/Claude 全部保持 blockers；直接调用选择入口分别明确报缺 `--vector-manifest`、`--features-manifest`、专用 broker/Claude 选集；合法导入预置 GIP immutable selection 可执行。
- 消融：单模型 V0/V1 两 LR（20% 非默认比例，2 epoch）物化 6 个独立 bundle（路径全唯一）；CPU trainer 记录到 4×3 轮、每轮 12 条互不重复、每作业唯一曝光 36=K、epochs=2、LR 按 job 正确、global32/world4/监督策略正确；resume 额外 trainer 调用 0；V3 非默认 `nice_rollouts=6` 接线 3 轮/2 epoch/5e-6；LR/变体 bundle 交换均被拒绝；缺 bundle 分支 blocked 且 trainer 0。三模型四变体两 LR 24 项仅计划/路径绑定：24 唯一 `bundle_path`、`(bundles_root,entry_key)`、`run_dir`，3 个共享初始化包。
- Initial→Final：数学 AIME25 Initial 实际 9 个 component（独立 greedy + 8 抽样），metrics 含 `pass@1/greedy_pass@1/pass@8/avg@8`，合法复用额外评测 0；注入一个最终 benchmark 失败后首个分支状态为 `training_complete_evaluation_incomplete`，resume 只补缺失 livecodebench（新增评测 1 次、retrain 0 次），summary 给出 initial/final/delta（如 livecodebench acc delta 0.4、AIME 指标 delta），成本缺失保持 `missing` 非 0；UDS 训练收到在线 `uds` 参数（queue_size=1024/projection_dim1=128/alpha=0.0015/effective_update_batch=32）且 resume 不重训。
- 正式（非 synthetic、approved=true）Initial 门禁负例 7 类：missing、协议过期、错模型、回执 hash 篡改、结果字节篡改、正式计划中 synthetic 标记、base model identity 不符；全部在 trainer/evaluator 前拒绝，trainer/evaluator 调用 0，结果为 failed。合成计划缺 Initial 经 CLI `execute` 返回 exit 1。
- GIP 正式分派：从旧只读 tiny fixture 复制 selection/model/tokenizer 到新根，`execute_plan` 走 GIP 目标 job builder/独立计划门禁/公共 trainer，实际到 CPU trainer 1 次，method=gip_sc、ids 与 receipt 完全一致 `["coding-004","coding-023","coding-010"]`、具备 `gip_training_anchor` 与 `target_model_verification_hash`，LR=5e-6/epoch=1；篡改 receipt、删 target tokenizer、缺 encoder assets 均在 trainer 前阻断/blocked（0 次）；通用静态执行器绕过仍拒绝。
- Summary：synthetic `formal_run=false`；消融/静态行区分训练完成与评测完成；篡改 branch receipt 标 `tampered`，恢复后重新核验为 `synthetic_verified`；无固定 `execution-summary.json`。
- 旧准备验收（历史记录，非本次重跑）：`runs/check_exp002_formal_prep.py` exit 0 root `runs/e2formal-12161920-2cfd0e`、`runs/formal-cli-smoke.log` exit 0、旧 baseline short contract/numeric 与 doc encoding exit 0、`compileall` exit 0（该旧脚本的造作 fixture/未过 Initial gate 的执行路径已被本次新脚本取代）。

### 2026-12-16 ?????????????? synthetic?

- `python runs/check_exp002_dispatch_final.py` exit 0???? `runs/e2d-12162319-755811`????? `item1_recovery.log`/`item2_framework.log`/`item3_gip_lock.log`??? `results.json`?`item1_server_eval_fields.json`??
- ??????? tiny V3?M=4?20% ??????2 epoch?K=36/?? 12?Final ?????????? HTTP???????? `ifbench` 1 ????trainer 0 ???V3 state/??/??/stage ??????? checkpoint ???? failed ? evaluator 0 ??
- ??????V1 ? LR ?? `v3-state`??????? 12?LR 5e-6/1e-5 ? 2 epoch ???? V3 ? LR?15 attempts/12 revisions??? best manifest ? trainer order ?????????? K??`exp002_ablation.execute -> ServerV3BundleRuntime/V3Runner` ? tiny site/??? HTTP?
- GIP ????tiny ???? + ? selection_dir?? LR ?????????? GIP CLI?greedy 1 ??????? `["coding-004","coding-023","coding-010"]`?0 ?????????????????????

## 9. 服务器缺项与可调度状态

**当前状态区分（2026-12-16 本地 synthetic 验收后）**

- 可直接调度（前提：服务器资产/审批/Initial 通过）：静态 Length/UDS、消融在冻结且经校验的正式 bundle/shared 包就绪后；GIP 在具备批准的非 synthetic immutable selection artifact/binding + 真实 target model/tokenizer + 编码器资产时；Initial 独立补测与 resume/汇总命令。
- 需先导入产物：AutoSelection、Claude Code（已有身份匹配的不可变 completed selection 目录才可被通用静态执行器消费）；LESS/NICE（冻结 `--features-manifest`/受检选集回执）；GIP 也可先导入已完成 GIP selection 目录到计划 `selection_dir`；实验一 Initial/Full/Random 复用回执仍需按协议核对后填入 `reuse_receipts`。
- 仍缺接口/资产（服务器待办）：真实模型权重/tokenizer、真实数据池/benchmark/官方 grader 镜像与容器、ModernBERT-base 真实 40-hex commit 与权重/tokenizer/config/tree SHA、GPT-2 proxy、warmup checkpoint/optimizer state、候选/开发梯度特征、NICE rollouts/奖励执行器、scoring Adam、AutoSelection/Claude 外部服务与预算/能力核验、真实 GPU/FSDP2/vLLM worker lease/service switch 验收；正式 `approved` 及 datasets/fraction/subset_epochs 用户参数仍待定。本地未执行真实模型/GPU/官方 benchmark，旧证据根只读未改。

**待用户确认**

1. 正式数据集与每个数据集的冻结路径/领域/source revision/split/pool receipt/标签映射/dev/checker/benchmark；不默认继承 IF/Coding/测试池。
2. `selection_fraction`（全局或按池覆盖，明确单位/高精度）及是否只做选定比例；不默认 10%。
3. `subset_epochs` 选 1 还是 2；是否保持两档 LR 均运行（不得按最终 benchmark 选 LR）。
4. 是否使用全部三模型与八种 baseline/四消融，或显式缩小子集。
5. 是否接受实验一 Initial/Full/Random 回执作为可比参照；不匹配的 Random 是否按可选补跑计划单独申请。
6. 外部 API 服务能力、模型/CLI 版本、预算与凭据环境；SAE/MONA 是否必需；全池 Claude 分块/合并/恢复能力是否核实。
7. GPU 拓扑/授权 UUID/runtime 映射、是否启用分支 checkpoint 清理；正式 `approved` 由谁审批。

**服务器待补/待验收**

- 真实模型权重与 tokenizer 快照（三模型固定 revision + Llama 访问权限），真实数据池/receipt/label mapping/dev/checker、benchmark 文件和官方判分镜像 digest；
- ModernBERT-base 真实 commit/权重/tokenizer/config/tree SHA 冻结（GIP），GPT-2 proxy、warmup checkpoint/optimizer state、候选/开发梯度特征、NICE rollouts/奖励执行器、真实绑定模型与坐标的 scoring Adam；
- vLLM/FSDP2 全参训练/评测服务切换、NVML/GPU 隔离、4/8 卡拓扑与多 worker 端口/lease、实际 checkpoint 恢复和官方 grader 容器验收；
- AutoSelection/Claude 的外部服务能力核验、预算账本与真实（非 mock）产物；所有合成/tiny 证据不得当作正式效果结果；
- 文档状态在数据集、比例、epoch 和资产确定后按上述流程更新为正式批准版本；算法不需要再改。


## 2026-12-20 框架短测与正式消融共用规则

新正式计划请使用新共享目录，保留旧证据。旧包缺少 dev.file_hash 时不能直接用于正式执行。ablation_bundle_assets 提供真实 bindings、tokenizer、role_model_id、role_identity_check、role_endpoint、按运行顺序排列的 gpu_uuids。builtin_if 还需要 if_generator_module、if_checker_module 和非空 if_dev_usage JSON 文件。搜索组另需真实 scoring_assets 和支持 Full 的 nice_evaluator_module。生成草稿不代表站点批准。核验训练池仅含共享 train.jsonl 的内容，首次运行前检查设备、当前模型刷新和真实 NICE。


## 2026-12-20 框架决策与恢复复核

正式启动前核验有效训练配置 approved、实际评测模块和随模型更新的 scoring Adam。首轮后核对 post-training-dev/evaluation.json、接受判定、下一轮 model_ref 和对应快照。无溯源组禁止通过训练复盘获取样本路径。旧运行如嵌套引用仍指向 M0，请先核验历史 checkpoint，勿直接改写状态。


## 2026-12-20 分技能执行与程序溯源

正式新计划使用独立技能分支和 quota-token-fair-v1 分配。主技能集合、共享 P0、MixAllocate 和实际选入分支必须一致。不同策略版本不可并表为同一协议。检查 fixed-execution/round-N/flow 和搜索尝试的 flow 目录。旧协议合并技能的 P0 或不同预算哈希不得直接恢复到新协议。


## 2026-12-20 相邻修订反馈

正式搜索组第 2 至 5 次尝试检查 skill_feedback.revision_comparison，结合 n_before、n_after、均分和固定阈值低分率解读。检查份额转移双方证据。不同尝试的评分变化仅作观察，不用于改写原有最优选择规则。
