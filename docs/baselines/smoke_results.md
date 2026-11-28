# CPU 验收记录（2026-11-22）

本文件只记录**实际执行过**的命令、环境、退出码与产物路径。没有运行的项明确写“未运行”。

## 环境

| 项 | 值 |
|---|---|
| OS | Windows（本机工作站） |
| Python | 3.12.4（Anaconda） |
| numpy | 1.26.4 |
| torch | 2.5.1+cpu |
| transformers | **未安装** |
| GPU / Docker | 无 / 未使用 |
| 网络 | 仅用于读取锁定 commit 的公开源码（`raw.githubusercontent.com`） |

## 执行

```powershell
$env:PYTHONPATH="D:\py project\self-curate\src"
python runs\baselines-cpu-check-20261122\check.py
```

退出码 `0`，`83/83` 通过。脚本与全部产物在 **被忽略**的
`runs/baselines-cpu-check-20261122/`（`results.json`、`run58.log`、各方法输出）。
按项目约定，开发自测不放进源码树。

### 通过项（按边界分组）

数据/配额（10）

1. 池哈希、ID 唯一、`source.split=train` 与 synthetic 标记
2. 被篡改的 `pool.jsonl` 被拒绝（`invalid_pool`）
3. 换 tokenizer 身份后池指纹改变，同输入指纹稳定
4. `floor(0.1N)`、`N=39→3`、太小→`infeasible_quota`、比例越界→`invalid_config`
5. Random-static 同 seed 同结果、不同 seed 不同、与输入顺序无关
6. Length 按真实回答 token 降序、ID 破平、无 token 长度时拒绝字符回退
7. Full 选整池，且拒绝 K 形状的预算
8. 开发集按技能分组、多标签不重复执行、题量不足报告 shortage
9. quota adapter：池外 ID 拒绝、<K 不可行、重复去除
10. 池指纹/回执绑定（见第 27 项）

Superfiltering（2）

11. IFD 公式精确（Lc=2, Lu=1 → e）、阈值严格小于、token 数不一致/NaN 判 invalid
12. 合成 scorer 下 K 稳定、阈值过严→不可行、token 不匹配全部 invalid

LESS（4）

13. Adam 方向与上游公式逐项一致，且**不等于** bias-corrected 版本
14. 投影确定、行 L2 归一、零行保持零
15. 注入“正确行”后 top-1 命中；checkpoint 权重归一；组均值→最大值与手算一致
16. 缺 optimizer state 拒绝；行数与池不一致报 `stale_cache`

NICE（3）

17. vanilla 权重 = reward×回答 token；`do_normalize=True` 时只乘 reward；无额外负号
18. rejection/hard/top-k/fallback/正样本除法的使用条数与数值正确
19. 全零 reward 目标被拒绝（`blocked_resource`）

UDS（5）

20. 核范数等于手工 SVD 奇异值之和
21. FastJL 对右侧补零不变，输出维度 `dim2×dim1`
22. 队列 FIFO 环绕、空队列距离为 0、resume 形状/身份校验
23. `alpha=0` 时仅按 utility 排序；队列只写选中表示；`k_base>batch` 拒绝
24. 超长序列显式拒绝，不静默截断

预算/发布/配置（6）

25. TokenStopper 只允许一个有界超额的 microbatch；StepStopper 独立
26. Ledger 追加写、重启不清零、非法 stage/负计数拒绝
27. `complete.json` 最后写；重复发布拒绝；回执被篡改时校验失败
28. 未解析字段阻断生产；approved 时 synthetic scorer 被拒；未锁 benchmark 时 `final_test` 拒绝
29. 开发集分组与 shortage（实现层检查）
30. 矩阵/计划全部 `pending`、`launch=manual`

AutoSelection / 控制 / Claude / CLI（6）

31. 搜索预算不超、exact-K、无效候选单列、无 controller 时阻断
32. Random recipe 同预算、exact-K
33. Claude broker：池外 ID 拒绝、<K 不可行、读取预算、重复评估拒绝、finalize 冻结
34. Claude launcher：无 CLI/无凭据时拒绝（本机未安装）
35. CLI 端到端：`full/random_static/length/superfiltering/autoselection_k/random_recipe`
    全部退出 0 并生成完整回执；在线模拟按**选中**回答 token 记账
36. 同一输入重放得到**相同** `receipt_hash`

第二轮补齐项（12）

37. canonical：导出/校验、verifier 覆盖（1 materialized / N−1 not_materialized）、拒绝覆盖、拒绝多模态字段
38. evaluation：既有 checker 可用性注册；无 checker 拒绝；passed/wrong/unsupported 分开计，
    分母排除 unsupported
39. training：M0 lineage、64-hex 校验、job 篡改拒绝、数据变更拒绝、缺 hash 拒绝
40. costs：冷成本保留共享阶段全价、热成本按摊销、final_test 单列、失败行计数
41. ledger：独占写者、require_lock、cache_hit 计数、锁释放
42. SAE：缺失/模型不匹配/校验和不符/外部无来源全部拒绝；合法身份通过
43. Claude workspace：目录布局、答案不入索引、拒绝非空目录、拒绝可见 final_test、任务文本守卫
44. UDS 规划：`world×k×accum` 有效 batch、非等长拒绝、B=10/L=4096/V=248320 ≈18.945 GiB 容量估计与超限拒绝
45. LESS 权重：官方“epoch 平均学习率”规则归一化、显式权重优先、缺 rates 拒绝、receipt 记录规则
46. UDS 重放：同 logits/queue 同 seed 选中序列一致；resume 后下一步一致
47. LESS 参数布局：offset 与拼接切片一致
48. CLI：`doctor` / `costs` / `canonicalize` 端到端退出 0

集群/离线适配（5）

49. 离线守卫：`SELF_CURATE_OFFLINE=1` 时 `lock` 返回 2；HF 离线变量被设置
50. deployment bundle：init/verify 哈希、篡改拒绝、缺离线 env 拒绝、`require_offline=False` 只读校验
51. assets manifest：整树哈希校验；`revision=main` 被拒绝（必须是 commit sha）
52. Dockerfile：CPU/GPU 基础镜像 digest 与 `environment-lock.json` 一致；两镜像都带离线环境变量与 baselines 配置
53. 配置：`runtime.offline` 必须显式布尔；`runtime.launch=auto` 被拒绝

GPU 采集器与接线（9）

54. GPU CountSketch：同 seed 确定、不同 seed 不同、桶/符号固定
55. LESS 梯度：Adam 公式与手算一致；缺 optimizer state 拒绝
56. LESS collector：小模型 40 样本写特征矩阵，行归一，缓存回读对齐
57. NICE 权重：vanilla/rejection/hard/top-k/fallback 的保留与标量正确
58. NICE collector：小模型写 dev 行，投影后归一
59. UDS：候选 logits 选 k 行、只对选中行求 loss（核心函数）
60. AutoSelection 特征：ngram 熵、AST proxy、ID-keyed manifest
61. integration：选集按 ID join 回记录、生成 ordinary plan（3 Initial + 2 LR job），
    `source_code_hash`/`plan_hash` 正确，未 approved 拒绝
62. `gpu-preflight`：无 CUDA/缺模型时退出码 2

阻断项闭合（4）

63. splits：dev/warmup/candidate 三份 ID 互斥，候选池不含 dev/warmup，split 与池指纹绑定
64. UDS mask：显式掩码与手工置零结果一致；mask 形状不符拒绝
65. reuse：合法回执通过；缺回执/seed 不符拒绝
66. plan 全链路 mock：Initial 3 + 分支 1 → 4 次评测、逐 epoch、checkpoint 清理、标签发布跳过

复核修正（3）

67. 同题兄弟记录：六条同 `question_hash` 不同 ID 的池中，兄弟只进入 dev，不进入 warmup/candidate
68. CLI 入口：脚本/文档必须写 `ordinary run`，`ordinary execute` 被静态检查拒绝
69. UDS：选中 ID 回传到 trace；每 rank state 路径不同；`training.ordinary` 的 `sample_id` 接线存在

UDS 训练链复核（3）

70. mask：tensor mask 先转 CPU，再与手工置零结果一致
71. 训练步骤：位置参数 `num_items_in_batch=8` 只作为关键字传入，`return_outputs=False`，正常反传
72. 动态节点：`checkpoint-*` → `progress-01/02`，进度 0.5/1.0，评测标签按节点生成

UDS 训练链闭合（9）

73. 后端阶段：`build_training_stages` 保留 `node/token_progress/spent/token_budget` 到模型
74. 组合 mock：CLI plan → 训练 → 两个 progress 节点评测 → 清理；预算不足时 `incomplete_budget` 且保留 checkpoint
75. 故障：缺 rank 状态/缺训练成本/不完整 retire 均拒绝，checkpoint 不被删除
76. 恢复：已完成 progress 节点在 resume 时跳过，不重复训练
77. 缓存身份：checkpoint/Adam/reward/projection/长度变化拒绝旧特征
78. 交付接口：7 个命令存在；`run_train.sh` 的计划/绑定挂载路径一致；Trainer 钩子存在
79. 数值：只有选中行产生梯度，与手算一致
80. 部分评测失败：异常向上传播，checkpoint 保留且无 retirement 授权
81. 结果篡改被拒绝；清理中断后再次调用可完成删除

边界与多 rank（2）

82. 梯度累积：accumulation=4、预算在首个 microbatch 达到，只在第 4 个 microbatch（一次完整更新）停止；spent=4 个 microbatch
83. 动态节点：按 world_size 校验全部 rank 状态；缺 rank/step 或预算/身份不一致拒绝；LESS dev 同题兄弟拒绝，checkpoint 内容哈希进入缓存键

## CLI 实际输出（合成池，40 行）

```
python -m self_curate.baselines select ... --method random_static
=> selected 4, complete_hash 已写；receipt hash 两次重放一致
python -m self_curate.baselines select ... --method full
=> selected 40（quota 例外写入 receipt）
python -m self_curate.baselines simulate-online --method uds --steps 3 --batch 10 --token-budget 60
=> 合成 logits，按 budget 提前停止；metrics.synthetic=true
python -m self_curate.baselines matrix ...
=> 357 行（13 个启用方法 × 3 模型 × 3 领域 × 3 seed = 351 pending
   + Full/Random-static 复用 EXP001 的 6 行 reused）
```

## 这是合成证据

- 池：脚本生成，`manifest.synthetic_fixture = true`，不是 TACO/Numina/Tulu。
- IFD scorer：`SyntheticScorer`（哈希派生），不是 GPT-2。
- UDS：合成 logits（vocab 64、seq 16），不是目标模型前向。
- AutoSelection/Claude：`MockEvaluator` / `MockEstimator`，不是真实候选 SFT。
- 因此本记录**不能**用于任何方法优劣、效率或“已在 Qwen3.5 跑通”的结论。

## 集群包演练（本机，合成 tar）

```text
deploy --init --root runs/.../bundle-demo --repo . \
  --images-json bundle-demo-images.json --assets-json bundle-demo-assets.json
=> bundle_id 0915fbbe…7896, files=5, images=1, assets=1

SELF_CURATE_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  deploy --verify --root runs/.../bundle-demo
=> status=verified, exit 0

SELF_CURATE_OFFLINE=1 lock --out ...
=> blocked_resource: refresh_upstream_lock, exit 2
```

这里 `images/cpu.tar` 是占位字节，不是真实 `docker save` 产物；真实镜像构建/载入
仍待工作站执行。演练只证明：清单哈希、离线环境门与拒绝路径是通的。

## 未运行（明确）

- 目标权重加载、真实 tokenizer 评分（本机没有权重；transformers 未安装）。
- GPU 训练、FSDP2 保存/恢复、vLLM、官方判分容器。
- 真实 TACO 代码执行、数学/IF 判分。
- SAE 训练、MONA 特征。
- 任何付费 API / Claude CLI 真实运行。
- 真实池上的 `select`（无数据进入仓库）。

## 上游阅读（本次实际打开）

`code_ifd/{data_analysis,put_analysis_to_data,select_data}.py`；
`less/data_selection/{collect_grad_reps,matching,get_info}.py`；
`less/scripts/{data_selection/matching.sh,get_info/grad/get_train_lora_grads.sh}`；
`run/unnormalized_grad/matching.sh`（确认权重=epoch 平均学习率）；
`nice/data_selection/{collect_grad_reps,matching_nice}.py`；
`UDSamplingTrainer.py`；
`examples/recipes/operator_catalog.yaml`、`src/recipe_sandbox/search/budgeted_search.py`。

`upstream.lock.json` 为 v2：用 GitHub tree API 在锁定 commit 上记录每个文件的
**git blob sha（sha1 对象 id）** 与大小，27 个路径全部命中；未 vendor 代码。
`sha256_persisted=false`，逐文件内容哈希可用 `lock --fetch-content` 补。
git blob sha 与 sha256 不是同一种哈希，不能互相替代。
