# 实验一：三领域全参基线与 NICE 验证

当前执行文档：[完整交接](HANDOFF_EXP001_ZH.md)、[参数和来源总表](EXP001_QWEN35_9B_RECIPE_AND_ENV_ZH.md)、[NICE](EXP001_NICE_ZH.md)。以configs/ordinary/exp001.json和exp001_nice.json为准，旧LoRA和统一3epoch规则已替换。

Qwen3.5-9B，thinking关闭，coding/math/IF分别独立。Initial只测一次；Full用1epoch，Random5%用3epoch，Random10/20/30%用2epoch；两档LR5e-6/1e-5，所有分支全参训练。每epoch都测对应领域benchmark，主报告用该方法最后epoch，禁止按benchmark选checkpoint。

同领域同LR顺序Random10→20→30→5→Full，每分支训完、所有测评和成本通过校验后清理权重再进入下一分支；日志、结果和checkpoint身份保留。两路4卡，常规global32，NICE global8。具体恢复、暂存磁盘、全参服务重载见参数总表。

常规33分支／30次SFT／60节点／252 benchmark组。NICE另4次子集SFT／12节点／48 benchmark组＋12诊断，并有单独warmup成本。数据：TACO train、NuminaMath1.5按source→problem_type分层50k、Tulu Personas IF。维持原生8/7/10技能，未映射先不补标；最后发布标签分布、每技能50题未来开发集，记录EXP001曝光，不把已训练题当本轮独立验证。

当前本地只能CPU验收；本站准备模型／数据／判分环境。正式approved仍为false，GPU UUID与实际路径需本站填写，NICE rollout已确认每题20次，共400次。


当前补充：所有已保存epoch均进入分数／成本表，不能只报告is_primary节点；Initial在任何正式SFT前，在12个对应benchmark各测一次；全部通过才训练，coding NICE最后。学习率已更新5e-6/1e-5，NICE已确认20rollouts/题（400总数）；调度保留逐分支完成即清理，详见[证据与效率说明](EXP001_LR_AND_SCHEDULING_ZH.md)。
