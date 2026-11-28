# 数据审计

本包**不重建**数据池。它读取 `self_curate.preparation.ordinary` 发布的
`ordinary-example-v1` 目录，并在任何打分前校验 `manifest.pool_sha256` 与
`pool.jsonl` 的实际哈希。

## 池契约（读取时强制）

| 字段 | 要求 |
|---|---|
| `id` | 非空、全池唯一；由 `<domain>-<question_hash>` 生成，不随行序变化 |
| `messages` | 恰好一个 user + 一个 assistant；多轮/工具轨迹不在本轮范围 |
| `messages[1].content` | 非空；baseline 从不改写答案 |
| `source.split` | 只允许 train（或缺失）；final test 不得进入池 |
| `question_hash` | 一题一行；同题多答案不得拆到两个 split |
| `answer_tokens`/`prompt_tokens`/`length` | Length baseline 与预算需要；缺失时显式拒绝 |
| `metadata.tokenizer_hash` | 进入池指纹，换 tokenizer 即换指纹 |

池指纹 = `pool_sha256 + domain + [(id, content_hash)] + tokenizer_hash +
length_tokenization`。选择 receipt 绑定该指纹；换了池或 tokenizer，旧 receipt 不能复用。

## Split

- `train_pool`：池本身。
- `selection_dev`：`development_split(pool, per_skill, seed)` 从 **train** 按技能分组
  抽取；多标签题可出现在多个组，但执行时只算一次；不足时报告 `shortages`，不复制
  题目凑数。
- `accept_dev`：留给主框架的接受/回退；本包不读。
- `final_test`：**不在池内**，也不挂在任何 selector、搜索器或 agent 工作目录。

`selection_dev` 一旦参与反复选择，它仍是开发集，不是无偏测试；最终测试只评一次
（或按预注册 seed 协议），且不把最好测试值回传。

## TACO / Numina / Tulu 的迁移要点（实现约束）

- TACO：一题一条确定性参考答案（`min(solutions, key=digest)`），因此
  `problem_group_id == question_hash`；`solutions/tests` 若是 JSON 字符串已由
  preparation 解析，本包不再按字符串迭代。图片题被 preparation 拒绝。
- Numina：训练池可含证明题；证明题 `evaluation_eligible=false`，不能进自动判分开发集。
  本包不把 NICE 开发集私自换成“只有数值题”，也不因方法难处理而删类别。
- Tulu-IF：原生约束标签是 taxonomy ID，不等于 checker kwargs。可验证覆盖率必须由
  grader 侧报告；本包只搬运，不宣称覆盖。

## 去重与污染

- 池内去重由 preparation 完成（`question_hash` 唯一）。本包的
  `semantic_dedup` 是 AutoSelection 的**算子**，不是数据清洗，不改变池。
- Numina 可能含公开 benchmark 同源题；未完成去重前，MATH-500 等结果必须标
  “未通过数据完整性验收”。
- benchmark 是否锁定由 `approvals.benchmarks_locked` 控制；为 false 时
  `production_gate(action="final_test")` 拒绝，避免提前填表。

## 本轮实际数据

- 仓库内**没有**提交任何数据集。
- CPU 检查使用显式 synthetic pool（`runs/baselines-cpu-check-20261122/pool`），
  其 manifest 带 `synthetic_fixture: true`；不可作为研究结果。
- 真实池的检查命令已在 `reproduce.md` 给出，需要在数据所在机器执行。
