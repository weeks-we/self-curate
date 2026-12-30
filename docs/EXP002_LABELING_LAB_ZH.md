# 实验室服务器标注操作

文件 scripts/ordinary/label_exp002_pool.py 与 configs/ordinary/exp002_label_taxonomy.json 上传对应位置。仅CPU与API，不占GPU。新Coding与IF各10类。Math复用旧标签，不使用OpenMath九类。IF task_intent独立于技能，普通问答可无显式约束。技能标签不是质量验证。

先收师兄完整池索引和同版适配器，推荐直接收canonical-records.jsonl.gz，字段id/content_hash/source/messages。source必须与索引完整身份对象相同，messages含历史与最终监督回答。若自己重建必须用相同适配器验证池哈希，不能仅复制content_hash。API输入保留历史和问题，排除最终参考回答，超过60000字符会在调用前阻断，不截断。

在项目根设置OPENCODE_API_KEY环境变量。分别将DOMAIN换成coding和if执行
python scripts/ordinary/label_exp002_pool.py --domain DOMAIN --index labels-input/DOMAIN/pool-index.jsonl.gz --records labels-input/DOMAIN/canonical-records.jsonl.gz --output lab24/labels-exp002/DOMAIN

上一步只校验。加 --execute --max-calls 1000 才调用API。先1000条复核边界、空标签与review，之后同命令续跑，只新增未完成请求。扩大规模可显式增大max-calls。

默认沿用DS试验deepseek-v4.1-flash与OpenCode Go endpoint，可用--model/--endpoint指定。服务当前可用性未实测。单样本单请求，不能沿用DS批量试验的时间/价格估计。保存实际返回model、usage及原始响应，未知usage不补零。无自动网络重试。

.pending代表上次请求状态不确定，先核对服务端与本地证据，不能直接删除后重发。格式错误或截断保留原响应并停止，复核后在独立输出目录显式重试。needs_review样本不可当作已验收。

完成后返回binding.json、labels.jsonl.gz、summary.json及taxonomy配置与哈希；原始单条响应保留备查。summary.complete必须true，人工复核review并报告未解决量。师兄按ID、内容哈希、源锁严格导入。暂不启动API调用，等待真实索引。
