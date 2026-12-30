# 剩余 IF 切换 DeepSeek 官方 API

2026-12-29 用户授权只完成剩余 IF，关闭 thinking、提高并发。入口仍为 scripts/ordinary/label_exp002_parallel.py，增加 --provider deepseek、--reuse-from；workers 上限64，建议32起步。默认官方端点 https://api.deepseek.com/chat/completions，型号 deepseek-flash；仅从 DEEPSEEK_API_KEY 取密钥，拒绝把该 provider 密钥发送到非官方主机，不发送 OpenCode session。

新输出目录 if-deepseek-flash，旧 if-compact-parallel 只读。旧输出必须先停止且无 active.lock；如进程异常遗留锁，核对锁内 PID 确认已退出后才可归档锁文件。原 pool、taxonomy、context policy、thinking、输出预算必须相同；逐记录核对 ID/content/source/context/binding。仅复用 finish_reason=stop 且标签 schema 合法的旧响应，空标签和 needs_review 也是有效结果。旧失败/截断由新服务重新请求。旧标签保留原 binding、actual_model 和 receipt hash，不伪装成新模型结果。最终映射可包含两来源，交付须披露。

日志 origins 区分 prior_provider、local_cache、new_response；resume-progress.json 分来源统计 tokens。历史 token 不等于新费用；中断后保存成功但未消费的响应在下一次恢复计入 local_cache。summary 的 tokens 是合并历史总量，不是本次 DeepSeek 账单。网络不确定重试可能产生重复计费，仍保留 transport-attempts。余额不足等非429错误阻断；DeepSeek429遵循 Retry-After，缺省30至45秒抖动，不使用 Go 的6600秒额度窗口。

官方资料：
- https://api-docs.deepseek.com/quick_start/pricing/ ：当前 deepseek-flash 为 Flash 型号，价格区分缓存和峰谷，非思考默认需显式设置。
- https://api-docs.deepseek.com/guides/thinking_mode/ ：thinking.type=disabled。
- https://api-docs.deepseek.com/quick_start/rate_limit/ ：账号并发限制，不承诺实际吞吐。

已执行合成 CPU 检查：runs/ds-if-w3qebjf0/checks.json，32 workers、旧标签复用、一次新请求、恢复零新请求、原绑定不变。没有真实 API、GPU、服务器进程操作或凭据落盘。服务器上传更新后的单个 parallel 脚本后执行；label_exp002_pool.py 为服务器已有依赖。
