# EXP001当前验收记录（2026-11-22更新）

当前唯一完整交接为HANDOFF_EXP001_ZH.md，旧A交接改名、B交接删除；HANDOFF.md仅为入口。工作站准备全部固定来源／镜像／依赖；正式顺序Initial12bench全通过→Full/Random逐epoch训练测评→coding NICE→自动标签快照和报告。Initial使用8卡基础模型服务；常规训练两路各4卡；NICE20题×20rollout。

## 本地实际执行

- 保留CPU smoke：50项通过，包括Initial硬门、一次性12bench、全部epoch报告、中断恢复、完成后幂等、ToolCallingAgent角色隔离。全部显式synthetic。
- 两LR完整组合mock：24项通过，常规33分支／60节点／252组benchmark，加NICE4子集分支／12节点／60组测评、独立warmup，核验400条rollout与奖励/20、max子任务聚合、选择隔离、恢复及篡改拒绝。
- 最终契约专项通过：Initial故障训练数为0；恢复后继续；逐ID标签／版本／长度保存；每技能50题合成正例发布与proof排除；标签恢复幂等与篡改拒绝；ZIP保留逐rank日志／标签并排除权重、optimizer和Arrow；时间-ID与8UUID的模拟NVML采样；占卡／孤儿作业拒绝；固定HF URL/revision及基础镜像digest的静态一致性；交接文件清理。
- 数值与清理回归8项通过；另验证全参builder的FP32 master/Adam、BF16评分、原生named Adam导出/mmap、全模型引用及篡改拒绝。均为小张量／fixture，不是目标模型或真实FSDP2 GPU验收。
- Python模块已通过实际导入及相关入口执行；git diff --check通过。没有运行不存在的pytest目录，也没有把模拟GPU数值当成实测。

## 仍须工作站／服务器真实验收

完整模型分片／数据／增强测试下载、项目Docker镜像构建及离线启动、官方沙箱判分、全参FSDP2容量／断点恢复、单卡NICE全梯度及warmup Adam状态、真实NVML利用率／显存／功耗与吞吐。静态来源锁和CPU验收不能代替这些证据。NVML测量可发现CPU判分、checkpoint IO、数据加载和两路尾差造成的GPU等待；不能仅凭使用8卡声称100%利用率。

末尾原生标签自动发布，未映射按既定政策保留待标。开发题覆盖不足时保存完整分布和缺额，status明确为labels_saved_development_coverage_pending，不伪造开发集。恢复使用同一冻结run，新增时间-ID session，旧日志与不完整发布证据均保留。
