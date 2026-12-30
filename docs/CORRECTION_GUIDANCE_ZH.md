# 统一纠错引导

模型的局部校验失败由程序形成 repair-facts-v1。记录字段、错误类别、合法要求、安全数值原值、下一步动作及无法修复时的边界。结构化 schema 错误和表单语义错误共享该结构。表单渲染优先展示它，持久化继续使用原有任务与纠错身份。

数值策略字段使用白名单，保留有限数值和短数值区间，避免旧值被泛化成 array。任意文本、路径、seed和样本载荷不会通过此通道暴露。NOOP_EDIT 明确列出禁填值和数值等价规则；空范围、反向区间、证据不支持、缺技能意图有独立指令。程序不自动生成新的策略阈值。

本次没有修改已接受表单 schema，也没有自动重置耗尽预算。局部失败退回动作选择、累计禁填历史与本轮已评估最佳回退仍需单独实现及验证，不能把当前引导修复报告为整套自治恢复已完成。当前 CPU 检查覆盖数值原值传递、敏感值边界和渲染，未执行 GPU。

Known-NOOP recovery now ends the remaining inner search after NICE/Leval, persists search_stop in the attempt record and revision-search-stop.json, includes the evaluated candidate in ordinary historical-best selection before breaking, and leaves training acceptance unchanged. Other Lopt failures propagate. CPU checks exercised the wrapper and failure categories, not full process restart or a real model. Action-step replanning and comprehensive recovery regression remain unverified.

2026-12-29 model-adaptation follow-up: model-facing correction errors now also state the concrete forbidden value, `LEGAL FIELDS` (allowed + required), `MODIFIABLE SCOPE`, and `IMMUTABLE` fields, distinguishing program facts from model suggestions. Guided repair fields derive from the current form schema (`current_form_schema()`); no accepted form schema version was rewritten. Cross-process guided state keys include `model_profile`/`model_family`, and truncation/finited correction exhaustion continues to stop the branch while preserving the evaluated historical best. CPU loopback checks only (`runs/model-adaptation-review29/`); no real model/vLLM execution.
