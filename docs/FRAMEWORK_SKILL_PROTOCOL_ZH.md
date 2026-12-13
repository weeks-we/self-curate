# 技能定向框架协议（skill_conditioned_v1）实施说明

日期 2026-12-12。本文件描述框架真实试运行的新协议接线；它覆盖此前双 profile
交接中冲突的预算、NICE M、初始化和 history 参数。旧 15/3/6 与 M=2/M=20 仅作为
历史证据，不代表新协议通过。

## 1. Profile 与资源

| 项目 | LoRA | Full |
|---|---|---|
| 模型 | Qwen3-4B / Llama-3.1-8B-Instruct / Mistral-7B-Instruct-v0.3 | 同左 |
| 参数 | LoRA r8/alpha16/dropout0/bias none，base frozen | 全参，含 embedding/lm_head |
| 训练输入 | 2048 | 8192 |
| 默认资源 | 单卡 48GB | 4×80GB，可 8×80GB |
| NICE M | 1 | 4 |
| 外层 | 3 轮，每轮最多 5 次内层 | 同左 |
| 训练 | 每轮 1 epoch，LR 5e-6/seed42（沿用工程设定） | 同左 |
| 接受 | `accept_completed`，合法训练完成即接受 | 同左 |

两版使用同一完整英文 prompt、角色手册、工具 schema 和结构化轮内 history；
简单版不得使用简化 prompt。prompt 中文审阅稿见
`docs/FRAMEWORK_SKILL_PROMPT_ZH.md`，不得接入生产请求。

## 2. 10% 固定初始池

训练池先做去重、完整输入准入、开发题与 benchmark 隔离，大小 N；
K=floor(0.10*N)，配额 `[q,q,K-2q]`，q=K//3。N/K/取整规则和 ID 清单在
`framework_skill_protocol.freeze_training_pool` 中冻结，不允许按剩余池重算。
每轮只从未进入真实参数更新的数据中选；训练精确消费历史最好且已评价的
manifest/training_order。

小 N 只允许在显式 synthetic tiny 检查中出现，并且仍走同一 10% 逻辑；
生产 bundle 不得保留硬编码 `[2,2,2]`。`framework_prepare` 从真实池和真实
长度文件写入配额。

## 3. 每轮顺序

每轮：

1. 清空上轮角色入模 history 范围，加载本轮结构化 history 和系统状态。
2. `Lopt round_policy`：读取当前接受模型的全技能报告，输出本轮
   `main_skills`、方针和理由。
3. 受控刷新，构建本轮指标视图、长度/覆盖统计。
4. `Lopt initial_program`：生成本轮完整 ProgramSpec，`parent_id=null`，
   绑定 round/policy；每轮只生成一次并持久化。
5. `Lexec` → 精确 manifest → 技能定向 NICE → `Leval` → `Lopt inner_revision`，
   最多 5 次；第 5 次后不再生成第 6 个程序。
6. 最好已评价可行 manifest → 真实外层训练 → 全技能 dev → `accept_completed`
   → 模型/服务同步。
7. 第三轮后最终 benchmark。

恢复时先读持久化 `round-protocol-state.json`：已有 policy 就复用，不再调用；
已有 initial_program 就复用之，不重复 policy/program/dev/训练。

## 4. 技能定向 NICE

- 每轮冻结技能集合 S，每技能 20 道开发题，每题 M 次；LoRA M=1，full M=4。
- target：reward 加权生成 token SUM-NLL/M，无 Adam。
- 候选：监督回答 MEAN-NLL → 只读 named Adam → CountSketch 8192/seed42 → cosine。
- 聚合 `skill_conditioned_v1`：样本 i 对其标签与 S 交集中的技能分别取
  “该技能 20 题 cosine 最大值”；每技能对样本取均值；再对 S 等权 macro。
- 多标签样本可进入多个技能分项，报告 membership 和唯一样本数。
- 某技能无选中样本/无开发覆盖/全零目标 → 显式 incomparable，不补 0、
  不悄悄删权重。
- 选集含完全不属于 S 的样本 → 按 ID 拒绝。

缓存身份包含 model/adapter/坐标/Adam/data/tokenization/loss/projection/
precision/M/题单/reward/checker；跨模型或跨 M 失效。同一外层的 target
基元可复用，候选梯度只为实际选中样本计算。

## 5. 结构化 history

条目字段固定：`round/attempt/role/situation/action/result/impact/limitations/
next_attention/evidence_refs`。数字由代码填写，模型解释不能覆盖数值。
三个角色只读取当前 outer_round 的 history；跨轮旧对话不入模，但原始记录留档。
超限拒绝，不静默截断；工具输出有界分页，完整原件留文件。

## 6. 上下文

本地只用 `ceil(chars/3)` 估算，不是三家真实 tokenizer。默认 agent 上下文上限
32768，显式压力档 8k/16k/32k；超限预请求拒绝。真实 Qwen3/Llama/Mistral
tokenizer 计数仍单列为服务器门禁。详见
`docs/FRAMEWORK_SKILL_PROMPT_ZH.md` 第 5 节和
`runs/context-budget-check/report.json`。

## 7. 生产入口

- 单 bundle 准备：
  `python -m self_curate.experiments.ordinary.framework_prepare ...`
- 六 run 计划：
  `python -m self_curate.experiments.ordinary.exp003_six_run plan ...`
- 六 run 执行/恢复：
  `python -m self_curate.experiments.ordinary.exp003_six_run run ...`
- 单 run 执行（V3 server bundle）：
  `python -m self_curate.experiments.ordinary exp002 --bundle ... --mode v3 ...`
- 预检：`preflight_server_v3_bundle` 由 `exp002`/`exp003_six_run` 自动调用。

生产 adapter 必须由本仓库提供；执行端不另写核心模块。

## 8. 本地证据与缺口

本地 tiny 证据（synthetic，不代表真实三模型）：
`runs/fw-skill-lora-qwen.log`、`runs/fw-skill-full-qwen.log`、
`runs/fw-skill-faults-lora-qwen.log`、`runs/fw-skill-faults-full-qwen.log`、
`runs/six-run-skill-protocol.log`、`runs/skill-protocol-check.log`、
`runs/nice-m-check.log`、`runs/three-family2.log`、`runs/if-labels-check.log`、
`runs/context-budget.log`。最终以实际退出码和日志为准。

未执行/未验收：三家真实权重和 tokenizer、真实 chat template/EOS/tool parser、
真实首轮 scoring Adam、vLLM/GPU/显存/NVML、官方 grader、真实 IF 池重建、
真实上下文 token 计数。不得用 tiny 词表或字符估算冒充这些结果。


## 9. 阶段任务卡、artifact 与轮内 history（2026-12-12 扩展）

生产路径现使用固定 stage registry（`agents/stage_protocol.py`）：短 system +
当前阶段英文任务卡 + 结构化 work + 当前阶段工具。`round_policy` 不读取上轮
role history；`initial_program` 读取本轮 policy；`inner_revision` 读取本轮
结构化事件。NICE 的完整机器结果和文字分布先登记为 artifact，再调用 Leval。

Agent 不再接收绝对路径；`agents/stage_artifacts.py` 登记 artifact_id/kind/
schema/SHA/scope/roles，工具按 ref 返回 `total/rows/next_cursor/has_more/
result_hash`。cursor 绑定 ref/query/scope/total，错 cursor 拒绝；大结果不截
JSON 字符串，只分页或返回 `RESULT_TOO_LARGE`。final benchmark 在独立权限域，
三角色不可列出/读取。`agents/stage_history.py` 按 role+round 保存事件，
事实字段由代码封装，模型只填解释字段，跨轮不入模。

`analysis/evidence.py` 新增 `subset_lower_tail_v1` 分布：Q=0.5*mean+
0.5*lowest_quartile_mean，tail=ceil(n*0.25)，std ddof=0，bins [-1,1] 宽 0.1，
NaN/Inf 拒绝，incomparable 不补 0；默认 `approved=false`，生产主分与旧
skill macro 只能有一个显式 objective。详见
`docs/FRAMEWORK_AGENT_STAGES_ZH.md`。
