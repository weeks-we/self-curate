# 实验一放行与交付清单

- 唯一完整交接：HANDOFF_EXP001_ZH.md；原A文件已改名，B交接已删除。
- 工作站：三模型、三域数据、12bench及官方checker／增强测试／语言资源、Python包与prepare/gpu/grader/BCB镜像，固定HF URL/revision和最终镜像digest，全部在工作站下载／构建／seal。
- 本站预检：8个授权H200 UUID、主机RAM／磁盘、CUDA驱动、NVML、容器判分与native FSDP2保存／恢复、NICE轻量梯度probe。不能伪造passed。
- 正式顺序：Initial全12bench（8卡推理）全部通过 → Full／Random（两路4卡）逐epoch训练测评并清理完成分支 → coding NICE最后 → 自动标签／分布报告 → 完整打包。
- 超参：全参，5e-6/1e-5；Full1epoch、Random5%3、Random10/20/30%2；所有epoch汇报。普通global32，NICE子集global8；NICE20题×20rollout，3000候选，高低各1000。
- 结果／日志：run与attempt都用UTC时间-短ID；训练输入／监督token、曝光、时间，推理输入／输出token，CPU判分时间，8卡GPU利用率／显存／功耗CSV；断点恢复不覆盖旧日志。
- 标签：逐条ID/内容/来源/技能/原生标签/版本/长度/tokenizer身份；每域labels.jsonl、distribution.json、publication.json及LABEL_REPORT.md。缺标／开发覆盖不足明确记录，不付费补标／不复制凑题。
- 恢复：相同冻结源码／配置／资产；原生optimizer/scheduler/RNG/global_step，测评缓存校验，清理续做，标签原子发布；旧GPU进程未退出则拒绝启动。
- 所有真实权重、容量、容器及最终项目镜像必须服务器验收；CPU mock只证明控制逻辑，不证明真实性能。
