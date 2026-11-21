# 实验交接入口

唯一完整执行交接：[第一次实验HANDOFF](HANDOFF_EXP001_ZH.md)。

顺序固定为：工作站准备环境／镜像／模型／数据／benchmark → 轻量环境验收 → **原始基础模型Initial测全部12个benchmark** → 三领域Full／Random训练与逐epoch测评 → **coding NICE最后** → 汇总与打包。Initial未全部通过不得启动正式训练。

参数及来源见[总表](EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md)，NICE方法见[说明](EXP001_NICE_ZH.md)。LR5e-6/1e-5；Full1、Random5%3、Random10/20/30%2epoch，所有epoch均报告；NICE20题×20rollout。日志和结果均归属UTC时间-ID，断点恢复保留原run并新增session。测评生成使用GPU，规则／沙箱判分使用CPU。已取消独立的B交接。

资产URL/revision和镜像清单见[准备清单](EXP001_ASSET_INVENTORY_ZH.md)，本地验收与服务器边界见[验收记录](CONFIGURATION_AUDIT_20261121_ZH.md)。实验末尾自动保存data-labels/、label-summary.json、LABEL_REPORT.md，缺标／开发覆盖不足明确报告。
