> 当前全参配方：LR5e-6/1e-5，Full1／Random5%3／Random10/20/30%2epoch；逐epoch测评，完成分支清理权重。详见docs/EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md。

# Self-Curate

普通任务上的反馈驱动数据筛选框架。当前主模型 Qwen3.5-9B，扩展模型 Qwen3.5-4B、Llama-3.1-8B-Instruct；thinking 关闭。

当前唯一实验方案：[普通任务选型与路线](docs/ORDINARY_EXPERIMENTS_ZH.md)。先做三领域免训、全量及 Random 5%/10%/20%/30% 基线，详见 [EXP001](docs/EXP001_ORDINARY_ZH.md)；服务器 agent 从 [HANDOFF](docs/HANDOFF.md) 开始。

```bash
python -m pip install -e '.[ordinary]'
python -m self_curate.experiments.ordinary smoke --output runs/ordinary-smoke-new
```

该验收不用 GPU、目标权重或付费 API。正式配置为 `configs/ordinary/exp001.json`，全参配置已更新、NICE rollout已确认20次、真实服务器验收未通过，默认禁止正式执行。来源 SHA 在 `configs/ordinary/sources.json`。

数据原生标签接入 M1，三个角色使用 smolagents ToolCallingAgent；普通 benchmark 直接生成后由官方 checker 判分。工作站准备下载与镜像，集群断网训练/推理。旧 SWE 实验配置、交接及设计文档已退出，通用模块契约保留。

源码、配置进入 Git；数据、权重、缓存、运行结果和个人会议材料不进入 Git。项目结构见 [阅读顺序](docs/CODE_READING_TUTORIAL_ZH.md)。
