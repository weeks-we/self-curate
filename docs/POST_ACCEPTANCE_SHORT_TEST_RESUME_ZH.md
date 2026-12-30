# 验收通过后的完整短测续跑计划（仅计划，不自动启动）

本页与 `docs/GUIDED_ROLE_ACCEPTANCE_ZH.md` 独立；验收命令本身**不会**启动短测、训练、
NICE、dev 重评、梯度或搜索。只有在下面的前置检查全部满足后，由操作人手动选择并执行
既有短测入口。

## 1. 前置条件（缺一不续跑）

1. 验收命令退出码为 `0` 且 `$GUIDED_ACCEPT_OUTPUT/result.json` 中
   `passed=true`、六个用例全部 `passed=true`、`old_runs_unchanged=true`、
   `frozen_read_hashes_unchanged=true`、`service_stop.cleanup_verified=true`。
   保留完整验收目录，不要覆盖或删除。
2. 核对验收服务已退出且用户指定的原 GPU UUID 空闲；确认没有验收遗留端口或自有
   进程组。不要终止不属于本次运行的其他进程。
3. 阅读原短测交接/配置与现场结果：`configs/ordinary/exp003_framework_lora_dual4090.json`
   （或现场既定短测 profile）、`docs/HANDOFF_FRAMEWORK_LORA_DUAL4090_ZH.md`、
   `docs/DUAL4090_RESUME_ZH.md`；复用已验证的 smoke/bindings/初始 adapter/
   scoring Adam 与冻结数据，不重新下载模型、不重算环境、不重建已有冻结 bundle。
4. 核对原短测运行目录当前状态（只读）：
   - `v3-state.json` 若 `complete=true` 且既有评测/产物校验通过，则只核验和归档，
     不重复训练或重复评分；
   - 若有未完成阶段，核对 state/schema/checkpoint、冻结证据、GPU UUID 所有权和
     原 `framework smoke` 收据；保持原 run 目录、原拓扑与原 GPU UUID，不覆盖旧的
     日志、结果、失败现场或旧 `guided-step-v2` 状态；
   - 新 guided 代码为 `guided-step-v3`；旧 `guided-step-v2` 检查点只能按旧协议保留
     为历史证据，不迁移、不改写、不用于新 guided 恢复。
5. 确认当前源码/配置与验收时一致（特别是 `model_profiles.py`、`smol_client.py`、
   `guided_steps.py`、`v3_production.py`；不要在运行中替换源码）。

## 2. 手动续跑顺序（不自动执行）

在已激活既有 `rsi`/项目环境、导出与验收相同的服务器资产变量与原双卡 UUID 后：

```bash
# 仅检查资产/配置/收据/设备，不启动正式短测
python scripts/ordinary/framework_lora_dual4090_bootstrap.py check \
  --root "$LAB24_ROOT" --config "$PWD/configs/ordinary/exp003_framework_lora_dual4090.json"

# 若原短测尚未运行或中断，按既有手册在原 JOB_ROOT/运行目录执行一次恢复；
# 不要改换拓扑、模型、GPU UUID 或覆盖旧输出：
# bash scripts/ordinary/framework_lora_dual4090.sh resume
```

执行前由操作人确认使用哪一条既有短测命令（例如原 `framework_lora_dual4090.sh
initial/run/resume/final` 或现场既有完整短测入口），并保留原日志/结果。若现场
短测为上一轮 `lab24`/其他运行目录，则按其原交接使用对应 `resume` 入口，不混用
本轮验收输出目录作为训练 run。

## 3. 续跑后的最小核验

- 第一站先做只读预检/设备空闲检查；失败即保留现场并停止，不自动重试或换卡。
- 恢复后核对原 state/结果文件未被覆盖，新产物归属同一 run/session 记录；
  已完成训练/评测的 stage 不重复执行、不重复记账。
- 运行日志、成本/usage 回执、失败现场与 checkpoint 保留在原位置；仅在所有
  branch 评测/收据验证完成后的既有清理规则下处理旧 checkpoint，保留策略以当前
  项目配置为准。
- 真实 GPU/显存、vLLM 工具调用、NICE、官方 grader 与真实模型结果仍以服务器实际
  回执为准；本地 CPU 检查不等价于这些验收。
