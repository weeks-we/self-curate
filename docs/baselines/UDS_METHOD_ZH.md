# UDS：Utility-Diversity Aware Online Batch Selection

论文：*Utility-Diversity Aware Online Batch Selection for LLM Supervised Fine-tuning*，
Heming Zou, Yixiu Mao, Yun Qu, Qi Wang, Xiangyang Ji，ICML 2026（arXiv:2510.16882）。
本文件解释方法，不替代论文；实现细节以锁定仓库
`gfyddha/UDS@ca7fd019…` 为准。

## 1. 它解决什么问题

普通 SFT 在每个 batch 上对全部样本反传。在线选数方法试图在训练过程中动态挑“更有用”的样本，
但已有方法常见三个问题：

1. 只看 utility（如 loss/uncertainty），忽略样本内与样本间的多样性；
2. 依赖外部 reference model 或 validation set；
3. 额外反传或额外训练，导致比全量训练更慢。

UDS 的目标是：**只用当前模型的一次 no-grad 前向，就在线选出一个 batch 子集，并兼顾 utility 与
多样性；不需要 reference model、验证集或额外反传。**

## 2. 核心评分

对一个候选 microbatch 的每条样本 \(i\)，当前模型前向得到 logits 矩阵

\[
Z_i \in \mathbb{R}^{T \times V}
\]

其中 \(T\) 是序列长度、\(V\) 是词表大小。

### 2.1 Utility + 样本内多样性：核范数

\[
u_i = \|Z_i\|_* = \sum_j \sigma_j(Z_i)
\]

即 logits 矩阵的核范数（全部奇异值之和）。论文用这个量同时刻画：

- **utility**：logits 整体幅度/置信结构；
- **样本内多样性**：奇异值谱的展开程度（矩阵的“有效秩”）。

它不需要标签、loss 或额外反传。

### 2.2 样本间多样性：低维投影 + 历史队列

直接把 \(T\times V\) 的 logits 与历史样本比较太贵，UDS 用 FastJL 把它压到低维：

- 词表维：乘随机 ±1 掩码 → 实数 FFT → 取 \(r_2\) 个随机频率 → 缩放；
- 时间维：乘随机 ±1 掩码 → 实数 FFT → 取 \(r_1\) 个随机频率 → 缩放；
- 得到 \(z_i \in \mathbb{R}^{r_1 \times r_2}\)（展平）。

维护一个 FIFO 队列 \(Q\)（默认 1024），只存**历史上被选中**样本的投影表示。样本间多样性：

\[
d_i = \frac{1}{|Q|}\sum_{q\in Q}\|z_i-q\|_2
\]

队列为空时 \(d_i=0\)。

### 2.3 总分与选择

\[
s_i = u_i + \alpha\, d_i
\]

每个候选 microbatch 取 \(s_i\) 最大的 \(k\) 条；只把这些选中样本做 loss/backward，并把它们的
投影表示写入队列。\(\alpha\) 控制“有用”与“不要和已选样本太像”的权衡。

## 3. 训练循环（与静态 10% 的根本区别）

```text
for each candidate microbatch B:
    logits = model(B)                    # no_grad，一次前向
    u = nuclear_norm(logits)             # 每条样本
    z = FastJL(logits)                   # 低维投影
    d = mean_distance(z, queue)          # 与历史选中样本
    score = u + alpha * d
    select top-k
    loss = model(selected).loss          # 只有选中样本反传
    optimizer.step()
    queue.push(z[selected])              # 只写选中样本
```

因此：

- 选样是**每一步**根据当前模型重新做的，不是先离线选一个固定子集再训练；
- 数据覆盖会随训练变化；最终可能接触远超 K 个唯一 ID；
- 候选前向是额外成本（约为全 batch 的一次前向），但没有额外反传或外部模型；
- 队列和投影随机状态必须随 checkpoint 保存/恢复，否则选样轨迹改变。

## 4. 预算：为什么不能写“最终 10%”

静态方法的 K×epochs 决定了一个明确的回答 token 总量。UDS 每一步都在换数据，不能用“最终唯一
ID 数 = 10%”来约束。可比的预算口径是**累计进入 loss 的监督回答 token 数**：

1. 先用同模型、同领域的 Random-static K×epochs 实测回答 token 总量 T；
2. UDS 训练到累计监督回答 token 接近 T 时停止；
3. 完整保留最后一次更新（允许最后一个 microbatch 有界超额），记录超额；
4. 报告实际唯一 ID 覆盖、重复曝光、optimizer steps，而不是宣称固定 10% 子集。

具体用 Ours 单轮还是三轮总预算生成 T，仍待用户确认；不能自行定稿。

## 5. 工程风险（本项目已处理/待现场验证）

| 风险 | 处理 |
|---|---|
| logits \(B\times T\times V\) 显存 | `uds/planning.py` 先估算容量并拒绝超预算；H200 上 B=10/L=4096/V≈248k 约 19GiB |
| padding | 评分前把 padding 位置显式置零；mask 先转 CPU |
| vocab 嵌套 | 要求显式真实 vocab，并与 logits 末维校验 |
| 队列/随机状态恢复 | 每 rank 保存 `uds-state-rank<rank>.json`；缺任一 rank 拒绝评测与清理 |
| `k_base` 与更新 batch | `world×k×accum` 必须等于配置 global batch；tail batch 记录 |
| 长序列 SVD | 超 `max_seq_len` 显式拒绝；不做未验证的近似 |
| 预算停止 | 只在梯度累积边界停；记录 overrun 和最后一个 optimizer step |

## 6. 与其它方法的关系

- **不是** Length、loss、entropy 或 MaxNLL 排序：它用 logits 谱和队列多样性。
- **不是** LESS/NICE：不需要开发集或参考梯度，也不需要外部 reference。
- **不是** Random-dynamic：随机控制组不读模型分数；UDS 每一步读当前 logits。
- 与 Ours 的区别：UDS 是固定评分规则的在线 baseline，不做策略/程序搜索，也没有内外层。

## 7. 本仓库实现

- `src/self_curate/baselines/uds/scoring.py`：核范数、FastJL、组合分数；
- `queue.py`：FIFO 队列、平均距离、resume state；
- `trainer_adapter.py`：`UDSSelector`、mask、tail、state；
- `trainer.py`：`UDSTrainer`、候选 no_grad、选中反传、预算边界、每 rank state；
- `planning.py`：有效更新 batch 与 logits 显存预检；
- CPU 检查覆盖核范数、投影补零不变、队列环绕、resume、选中-only 梯度、累积边界。
