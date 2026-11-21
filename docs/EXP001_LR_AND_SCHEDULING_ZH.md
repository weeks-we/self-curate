# 实验一：学习率依据、全epoch报告与训练测评调度

2026-11-21追加核查。本轮两档正式配方更新为**5e-6、1e-5**，用于EXP001及其NICE子集全参SFT；不自动传给未来实验。NICE独立warmup仍5e-6。所有epoch逐行报告，最后epoch的is_primary只是标识，不删除前面节点或只取最好分数。

## 一手来源核对

| 来源／训练对象 | 数据及训练性质 | 公开学习率 | 对本项目的参考与限制 |
|---|---|---:|---|
| [Tülu-3作者8B配方](https://github.com/allenai/open-instruct/blob/main/docs/tulu3.md) | Llama3.1-8B base→混合指令全参SFT，含IF来源；2epoch/global128 | 5e-6 | 8B全参训练的直接经验，非已经post-trained的Qwen；其损失归一化与数据混合不同 |
| [NuminaMath-7B-CoT作者卡](https://huggingface.co/AI-MO/NuminaMath-7B-CoT) | DeepSeek-Math-7B-base→NuminaMath-CoT大池 | 2e-5 | 数学来源接近；不是Numina1.5抽样50k，也不是Qwen9B。卡中epoch有3／4两段冲突，不拿它冻结本项目epoch |
| [TACO官方训练示例](https://github.com/FlagOpen/TACO#finetuning-with-taco) | CodeLlama-7B base，全参train示例，2epoch/global256 | 5e-5 | 是我们的代码数据集，但base模型和batch差异大；不能据此说全参一律只能≤1e-5，也不能直接照搬给post-trained Qwen |
| [Zephyr-7B全参配方](https://github.com/huggingface/alignment-handbook/blob/main/recipes/zephyr-7b-beta/sft/config_full.yaml) | Mistral7B base→UltraChat200k，1epoch | 2e-5 | 说明相同量级模型存在更高LR的全参SFT，数据／起点不同 |
| [OpenR1-Distill-7B当前配方](https://github.com/huggingface/open-r1/blob/main/recipes/OpenR1-Distill-7B/sft/config_distill.yaml) | Qwen2.5-Math-7B RoPE300k→Mixture-of-Thoughts，长推理蒸馏，5epoch | 4e-5 | 属于长推理、较长训练；与本轮nonthinking短答案目标不同，不作为直接首选 |
| [KodCode论文§4.1、表5](https://aclanthology.org/2025.findings-acl.365.pdf) | Qwen2.5-Coder-32B-Instruct→KodCode SFT；global128，cosine | 1e-5 | 已post-trained模型进一步代码SFT的证据，但32B非9B。文中7B另做RL，不误写成该SFT模型；使用的4个代码benchmark与本项目方向接近 |
| [Qwen3.5-9B全参训练作者案例](https://huggingface.co/zhiyuanhucs/qwen3.5-9b-bc-sft-delta-force#training-recipe) | 同一post-trained Qwen9B，4×H200，Megatron-SWIFT，多模态游戏动作 | 5e-6 | 模型和卡型相同、任务不同；社区作者模型卡，证据等级低于论文／机构标准复现。卡中有TP／batch描述，不能当FSDP2吞吐标杆 |

结论：没有找到“Qwen3.5-9B＋TACO／Numina1.5分层50k／Tulu单池，关闭thinking、全参”这一组合的统一公认最优LR。上轮1e-6是保守经验位；补充证据后选择5e-6作为较温和档、1e-5作为更强更新档。小子集的总更新步数少，因此也要观察欠拟合，不能只担心学习率高。两档都完整报告，不能按最终benchmark挑一档冒充预设最优。

损失按sample mean或有效监督token mean、有效batch、epoch、答案长度、底座是否已post-train都会影响合适LR。这里不把参数量相近等同于配方可以直接迁移。主实验global32、NICE子集global8保留；无需因8张卡而机械线性扩大LR。NICE评分warmup的m/v来自其独立5e-6训练，不从任何高／低子集模型取得。

## 报告范围

Full报告epoch1；Random5报告epoch1/2/3；Random10/20/30报告epoch1/2。两档LR都报告。summary.csv和scores_wide.csv保存每节点分数，training_costs.csv保存累计及增量token／曝光／时间；is_primary不作为过滤条件。不同方法的epoch不同，本轮不是等计算量试验。

Initial在任何正式训练前进入免训阶段：基础模型在各领域对应benchmark各测一次，合计12组；不按LR再测一次，也不漏进最终报告。NICE原20题诊断另算，不能代替12个Initial benchmark。

## 为什么暂不把Random10/20/30全部训完再测

| 项目 | 每分支训练→测评→清理（当前） | 三个比例训练完→集中测评 |
|---|---|---|
| 这3个比例的训练次数／epoch | 3次独立SFT／6节点 | 相同 |
| 需加载的测评checkpoint | 6个完整节点 | 仍为6个，并不能共享一份不同权重 |
| 训练起点／进程 | 每个分支重新从基础模型启动 | 同样需要，不能串联训练 |
| 单lane待测native节点峰值 | 通常2个 | 可达6个 |
| 两lane粗略native暂存 | 约432GB | 约1296GB |

暂存估算按9B×(4字节FP32权重＋8字节Adam两状态)≈108GB/节点，仅为十进制近似，未含视觉参数差异、额外缓冲、日志、warmup及原始资产。Random5的3节点可能成为当前流程的更高峰值。磁盘请以服务器实际文件为准。

当前训练与vLLM都在独立进程，逐分支和集中测评均需加载这些权重；“减少训练／推理阶段交替”不等于消除这些进程启动和权重读取。集中测评可能受益于特定平台调度／文件缓存，但没有真实测量不能宣称更快。当前采用两路4GPU、CPU判分并行；CPU判分若是瓶颈，同lane可能等待，不能承诺8卡始终满载。

A预检应分别记录：训练有效监督tokens/s、checkpoint保存秒数、vLLM冷启动／权重读取秒数、生成tokens/s、CPU判分秒数、GPU空闲与磁盘峰值。再决定是否值得提供集中测评调度；不在正式运行中自动改配方。当前不新增一套未经实测的复杂scheduler。

## NICE：现在固定的流程

TACO train抽20任务，排除同ID／题面／显式同来源后取3000候选。候选中20%=600条独立warmup4epoch；只用最后一份固定参数和它的Adam m/v。20任务×20rollout=400次，官方checker给0/1奖励，准确回放实际生成token；每题目标为奖励加权sequence-SUM梯度／20，候选为答案token-MEAN梯度。候选先以只读warmup m/v作Adam方向变换，再与20个单题目标方向分别算cosine，取max排名，高低各1000。评分不step，warmup后参数也不在内层改变。

四份子集分支（高低×两LR）从原始基座全参训练1epoch，global8，42/84/125更新保存；每节点测原20题诊断＋4代码benchmark。仍是single-checkpoint＋CountSketch近似，不是原文多checkpoint／Rademacher投影的完全复现。20次比旧4次多5倍采样预算，可降低抽样噪声但不保证训练收益；候选数仍3000，环境梯度probe仍2×1＋8候选。


2026-11-22：Initial顺序以用户新要求为准，使用8卡并且在正式SFT之前完成；完整coding NICE在所有普通基线训练／测评之后。自动末尾标签发布、时间-ID日志、GPU监测及原生恢复见唯一HANDOFF。
