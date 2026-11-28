> 2026-11-25当前范围：移除Random-dynamic、Fixed-policy-refresh、Frozen-controller的baseline运行任务。Full/Random不重跑，仅核对EXP001回执作为参照；保留历史适配代码不代表仍在待跑范围。V0/V1/V3属于Ours消融，仅9B coding。在线baseline保留UDS。历史说明不覆盖本条。

# Baseline本地交付与服务器验收

更新：2026-11-24。用户确认EXP001已在服务器运行；baseline交付师兄，使用独立目录和冻结快照，不能覆盖正在运行的实验。这里没有目标GPU，不下载权重、不启动Docker或付费服务。

## 阅读顺序

本文件 → reproduce.md（CPU与产物接口）→ cluster_deployment.md（离线资产）→ cluster_runbook.md（待验收命令模板）。upstream.lock.json、paper_repo_alignment.md、deviations.md是方法身份依据。gap_audit.md和smoke_results.md保留历史证据，不代表当前代码验收。

## 本次修订

修正LESS warmup指向公共renderer的相对导入；修正collect-less使用完整checkpoint路径返回键而CLI按basename读取的问题；baseline计划声明测评所有epoch。未改公共ordinary训练入口、EXP001配置、已有运行数据或权重。

## 运行阻断与师兄需先确认的事项

- UDS：真实训练钩子尚未持久化/恢复selector队列，评分未传padding mask，也未接入回答token预算停止。不是只有GPU smoke待测；修复并通过CPU及现场恢复检查之前不要启动正式UDS。simulate-online通过不能替代真实Trainer验收。
- LESS：collect-less的dev由同一个pool抽取，不能把该pool直接作为正式候选池而声称开发集隔离。需先固定按题分组且按ID/题面/来源隔离的selection_dev、候选池、warmup池，再对齐采集入口。当前示例不是已验收的数据切分协议。
- NICE：EXP001的coding NICE与新增baseline NICE是两个入口。不得直接把LESS warmup复用配方称为EXP001 NICE；warmup比例、checkpoint、Adam、投影、归一化、奖励与聚合必须逐项核对并记deviation。不能重复运行EXP001来填baseline表。
- make-plan：需要进一步逐字段对齐ordinary ServerBackend的模型、训练、runtime、benchmark与绑定契约；写出plan不等于可执行验收。所有epoch配置已修正，但实际逐epoch生成、判分和清理须完整mock及服务器验收。
- cluster/run_train.sh：挂载路径、checkpoint路径与实际torchrun/FSDP2启动尚未闭合，不作为生产启动脚本。优先使用经验证的普通实验后端；先核对实际容器内绝对路径，不能只设WORLD_SIZE就当作多卡启动。
- Full/Random复用：用户当前确认EXP001正在运行。reused只是计划声明；必须等对应节点结果和成本回执齐全，并核对seed、模型、训练方式、epoch、预算；协议不一致时作为独立参照，不能冒充相同预算baseline。
- AutoSelection/Claude：真实控制器、SAE适用性、外部broker与隔离需要独立验收；mock结果不填正式表。

## 师兄运行顺序

1. 在独立工作目录固定源码/配置hash；冻结模型、训练与开发池、checker和镜像身份。
2. 先跑CPU检查与显式mock，再做最小真实GPU smoke；不要直接铺开矩阵。
3. 验证输入/监督mask、梯度数值、实际更新batch、token预算、checkpoint恢复和逐题结果重用。
4. 所有节点结果及成本齐全后才清理该分支checkpoint；保留日志、状态摘要及checksum，不删除基座和warmup参考。
5. 正式结果与失败分别记录。价格未提供则金额留空。

本次检查证据写入忽略的runs/doc-baseline-alignment-20261124/。若证据未生成或检查失败，不能声称通过。没有GPU/FSDP2/vLLM/官方容器验收结论。
## 本轮实际检查结果

使用D:/Anaconda/python.exe（Python3.12.4、torch2.5.1+cpu）。baseline CLI help、status、doctor均已执行；doctor明确报告模板缺正式模型/预算等字段。五项针对性CPU检查通过：baseline全部Python语法、文档涉及子命令、LESS公共renderer导入、三epoch测评声明、UDS纯子集helper。检查日志在runs/doc-baseline-alignment-20261124/。

保留的ordinary smoke已尝试执行，在角色检查处因缺smolagents依赖失败；不能报告完整smoke通过。未安装依赖或联网下载，未执行服务器preflight/GPU/FSDP2/vLLM/Docker。git diff --check通过；检查目录已确认被忽略。以上不证明完整baseline训练链已可运行，仍按本文件阻断项交接。