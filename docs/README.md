# 当前项目与阅读顺序

截至2026-11-24，用户确认 EXP001 已在服务器运行。这里记录运行阶段，不表示本地已验收服务器结果，也不表示全部分支完成。

正在运行的实验继续使用服务器已冻结的源码、配置、资产和原run。不要将本次文档及baseline修订覆盖到正在运行的目录；不要修改旧plan的source_code_hash以续跑。

1. [研究架构与当前边界](data_centric_rsi_architecture.md)：Ours的内层选数程序搜索、外层训练与反馈。
2. [EXP001唯一完整交接](HANDOFF_EXP001_ZH.md)：Initial、Full/Random、coding NICE、逐epoch测评、恢复、清理和结果打包。
3. 正式参数：`configs/ordinary/exp001.json`、`exp001_nice.json`、`sources.json`。本地模板保持approved=false；服务器使用其已批准的冻结配置。
4. [Baseline交接入口](baselines/README.md)：本地CPU检查、代码交付、师兄现场GPU验收与运行。
5. [决策](decisions.md)、[进展](progress.md)：历史记录，不以历史测试替代当前版本验收。
6. [代码阅读](CODE_READING_TUTORIAL_ZH.md)和M1/P0/P1等接口文档：按模块查阅。

EXP001不是Ours完整自改进闭环的研究验证。Baseline也不替代Ours。原始研究假设、算法实现、本地CPU证据和服务器正式结果分别记录。

旧参数说明仅供追溯；遇到冲突，采用用户最新确认和当前正式配置，不能用历史“统一3epoch”“仅最终epoch”覆盖逐方法epoch与逐epoch报告。

后续阶段（2026-11-25）：原实验二/三合并为EXP002，原实验四改为EXP003。需求、实现盘点与待办见[后续实验交接](HANDOFF_EXP002_EXP003_ZH.md)。此变更不替换EXP001正在运行的冻结方案。
