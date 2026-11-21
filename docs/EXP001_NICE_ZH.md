# EXP001 内的 NICE：单 checkpoint 变体

配置：configs/ordinary/exp001_nice.json；代码：nice_experiment.py、nice_warmup.py、nice_worker.py、nice_projection.py。正式模型Qwen3.5-9B，非thinking。它是独立预实验，不替代泛化benchmark。

## 数据与训练

从TACO train固定抽20题；排除同ID、同题面、显式同来源后抽3000候选。20题的参考解先过锁定官方TACO checker，不按模型成绩换题。高／低各1000条，中间不训练；共享LR5e-6/1e-5、全参SFT各1epoch、global8，4卡×micro1×累积2。四分支均从**原始基座**开始，互不串联。

## warmup与评分

默认启用独立warmup：3000候选的20%=600条、seed42、4epoch、LR5e-6、8卡×micro1×累积4=global32。只保留最后一个完整native checkpoint作为固定评分参考，并保存其Adam状态。它不更新三个角色的共享target，也不成为四个子集训练分支的起点。warmup不是3%调度热身，两者不同；3%仅控制每段SFT最开始的LR爬升。

每道开发题视作一个子任务。对同一固定参考生成M次，官方判分得到0/1 reward。目标为 reward × grad(生成token NLL之和)/M；失败为零，仍保留所有20题。候选为监督答案token平均NLL梯度。Adam方向使用warmup的m/v，按作者实现：(β1 m+(1−β1)g)/sqrt(β2 v+(1−β2)g²+ε)，ε在根号内，不做bias correction；读取状态不更新m/v，评分不调用optimizer.step。分别单位化各题目标方向，候选得分取20个余弦中的**最大值**，对应原文按子任务聚合，非旧版20题平均。

原文通常累加4个warmup checkpoint；本项目固定只用最后一个，是明确的single-checkpoint变体。当前8192维CountSketch是流式工程近似，**不是原文TRAK Rademacher投影的完全复现**；GPU分块投影避免将每个9B梯度完整搬CPU。候选与目标使用相同坐标、seed42，保存模型、tokenizer、数据、参数坐标、Adam状态与投影身份。原始SGD余弦另存诊断。全部目标为零则停止，不伪造排序。

原文MC样本：一般任务每题20，HumanEval每题500；参考[论文](https://proceedings.mlr.press/v267/wang25bm.html)、[作者代码](https://github.com/JTWang2000/NICE)。本次TACO已按用户确认冻结每题20次，共400次，不自动增减；rollout_count_confirmed=true。环境梯度probe仍为2题×1次。采样temperature1.2、top_p.95、top_k50，最大4096输出、context16384；保存实际token ID并精确回放。新增20次相较旧4次增加采样预算，不能据此承诺排名必然更准或SFT必然提升。

## 节点、恢复与清理

每分支global8、1000条，125次更新；42/84/125步保存，分别测原20题greedy诊断及四个代码benchmark，合计12节点／60结果。原20题不是独立泛化集，不用于benchmark选权重。分支全部结果与成本落盘校验后删除其完整checkpoint，留下结果、checksum、trainer_state、成本与清理receipt；失败则保留。warmup参考仍保留以支持评分重启，不随子集分支删除。

环境probe仅2题×1个最多64token rollout和8候选反向，单位reward仅测数值通路，不做NICE warmup、排名、SFT或测评。正式运行前本站验收全参单卡评分容量、FSDP2 warmup最后节点／named optimizer载入、参考权重冻结和native断点恢复。
