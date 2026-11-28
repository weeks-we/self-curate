# 模型/依赖兼容性

本文件只写**已核对**与**必测**，不把“能 import”当作“能在目标模型跑通”。

## 目标模型（身份必须 resolve，禁止按短名猜）

| 别名 | 真实 ID/revision | Base/Instruct | 状态 |
|---|---|---|---|
| `qwen35_9b` | `null`（配置待填） | 待填 | 未加载 |
| `qwen35_4b` | `null` | 待填 | 未加载 |
| `llama31_8b` | `null` | 待填 | 未加载 |

已知结构风险（来自交接文档，本轮未在真实权重上验证）：

- Qwen3.5 的官方配置含 `Qwen3_5ForConditionalGeneration`、嵌套 `text_config`、
  linear/full attention 混合层与大词表。`model.config.vocab_size` 可能不存在，
  UDS 因此要求**显式传入** vocab，并与 logits 末维校验。
- 混合层不保证都有 `q_proj/k_proj/v_proj/o_proj`；LoRA 目标必须按实际模块解析并
  写入 `trainable-parameters.json`。所有 baseline 的最终训练必须用同一份清单。
- 视觉模块不参与本任务训练；不得把 LoRA 误挂到视觉塔。
- `AutoModelForCausalLM` 与 `AutoModelForImageTextToText` 的适用性按 revision 实测，
  不能一处写死。

## 训练后端

- 本包**不实现**新的训练循环。`emit-train-job` 生成与既有
  `experiments.ordinary` 流程同构的 job；实际训练仍由服务器上已验收的
  FSDP2/full-parameter 后端执行。
- 评分（Superfiltering IFD）逐样本 `batch_size=1`、无 padding，因此不受 padding
  掩码影响；`TorchCausalLMScorer` 要求 `local_files_only=True`，不会联网下载代理模型。
- 参考 `native_reference` 配置里的 LoRA r128/alpha512/LR2e-5/4epoch 只用于对照实现，
  不是本项目的公共 SFT 配置。

## 依赖

| 依赖 | 用途 | 本机状态 |
|---|---|---|
| Python 3.12 | 运行 | 3.12.4 |
| `numpy` | LESS/NICE/UDS/AutoSelection 数值核心 | 1.26.4（已用） |
| `torch` | 梯度特征、logits、真实训练 | 2.5.1+cpu（仅 CPU 检查） |
| `transformers` | `TorchCausalLMScorer` 与训练 | **未安装**（本地 CPU 检查用 synthetic scorer） |
| `PyYAML` | 无（配置统一 JSON） | 6.0.1 存在但未使用 |
| `claude` CLI | 真实 agent | 未安装/未探测 |
| SAE 资产 | MONA/semdedup | 无 |

`pyproject.toml` 新增可选依赖组 `baselines = ["numpy>=1.24"]`；torch/transformers
继续由 `training` / `server` 组提供。

## 必测（服务器，且只有在授权后才执行）

1. 目标权重下三条数据完成 tokenize → forward → loss → backward → step → save/load，
   数值有限，监督位置与 `answer_tokens` 一致。
2. IFD：固定短样本上 `TorchCausalLMScorer` 与上游 batch_size=1 实现逐条一致
   （容差按 dtype 记录）。
3. LESS/NICE：LoRA 参数展平顺序、optimizer state 名称→偏移、投影矩阵在 train/val
   完全一致；缺失 state 时必须报错而不是降级。
4. UDS：`svdvals` 在 bf16/fp32 + 设备上的支持；长序列 `(B,L,V)` 峰值显存；多卡
   `gradient_accumulation_steps` 不重复除。
5. 训练/评测容器：代码判分、数学判分、IF 检查器的真实执行（本机没有 Docker）。
6. Claude CLI：`--version`、`--help`、返回 JSON 的真实 model 字段与成本字段。

## 已知不可宣称

- 本机没有下载任何目标权重；任何“已在 Qwen3.5 上跑通”的说法都不成立。
- 本机没有 GPU/容器/真实判分，所以 `smoke_passed` 只覆盖 CPU 数值与状态边界。
