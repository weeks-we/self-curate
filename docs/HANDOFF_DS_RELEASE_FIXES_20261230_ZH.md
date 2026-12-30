# DS 最后增量：API 型号与交付依赖修正

接续 runs/exp002-execution-closure30/，不覆盖旧证据，不运行真实API/GPU，不做Git操作。本轮不重做119文件的大报告，仅修复以下实查缺口并重新验收受影响路径。

## 1. 官方 DeepSeek 非思考请求不能只依靠旧型号名

2026-12-30已读取官方文档：
- https://api-docs.deepseek.com/quick_start/pricing/ 当前推荐型号deepseek-flash，对应V4.1-Flash-1214。
- https://api-docs.deepseek.com/guides/thinking_mode/ 明确thinking默认开启，Chat Completions关闭参数为thinking.type=disabled（OpenAI SDK放extra_body）。

当前api_services.json中deepseek_official使用deepseek-chat、thinking_mode=non_thinking_model_id、thinking_request_field=null；这没有证明新官方端点会关闭thinking。不要断言deepseek-chat必然失效，也不要仅因返回200认定不思考。

修正候选profile和真实budgeted/controller/三agent路径，使用当前明确型号deepseek-flash且实际HTTP请求含thinking:{type:disabled}；服务配置、response实际model、usage/reasoning token、cache token和定价来源分开记录。缺省关闭思考不靠字符串reasoner黑名单。保留未批准状态与预算合同，不在本轮付费探针。loopback检查必须改为当前官方请求形状并加负例，禁止默默掉回旧默认服务。原来已经成功的IF标注脚本不要改或重跑。

## 2. 交付依赖闭包必须以最近补丁为基线

主会话新增runs/training-device-fix30/的设备授权分离与consumed refresh恢复补丁，保留这些行为，不覆盖回旧serial config全哈希授权或全归档回扫。该目录的原8文件清单已核对仍匹配当前文件，但原8文件包漏掉v3_production新增的exp002_agent_linkage.py依赖；主会话已另生成只读依赖补充包，不能再用旧20文件清单做唯一兼容基线。

核对所有交付包自身的实际import闭包，而非开发机完整checkout上能import即算通过。构造只含已声明服务器基线+本次补丁的临时目录，实际走到ServerPolicy第二轮能力建议/初始程序路径；不允许因开发机全仓已有模块掩盖缺失。更新H200与LoRA分别的完整/增量清单，说明前置快照；发布当前哈希且保留旧包，禁止热覆盖正在运行的进程。

设备补丁CPU证据在runs/training-device-fix30/results.json。本轮重验GPU0授权、GPU6旧请求、GPU2实际执行的配置分离，原授权/请求字节不变；真实checkpoint中途换卡不在该补丁承诺范围。consumed审计只核验实际消费发布资产，归档全审计显式full，不能在报告里声称所有归档都已验证。

## 交付

新增证据放runs/exp002-release-fixes30/：简短报告、raw loopback、最小目录依赖检查、CPU兼容结果、当前manifest与SHA。不重复捏造真实模型/API/GPU验收；旧119文件清单在修改后失效，生成新的清单。其余站点准备继续沿上一轮handoff。
