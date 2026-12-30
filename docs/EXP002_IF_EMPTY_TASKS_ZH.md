# IF 空约束样本补充任务类型标注

2026-12-29 用户要求空标签样本也标注，暂不用于训练或筛选。补标是独立任务类型维度，不把普通问答伪装为显式 IF 约束，也不据此宣称其会损害 IF 能力。

入口 `scripts/ordinary/prepare_if_empty_tasks.py` 读取完整池及原始逐样本响应，验证 pool/content/source/context/binding/taxonomy，选出有效 `skills=[]` 的记录，包括原 needs_review=true 的空标签。无有效原标签的样本写入 exclusions.json，不视为空标签。当前和可选旧 provider 都须停机；当前有效响应优先，再查旧 provider。无需依赖可能被中断覆盖的 summary 或合并标签。

输出为全新独立目录：子集 index/records、原标注溯源、专用 taxonomy、exclusions、manifest。manifest 明确 archive_only、enabled_for_training=false、enabled_for_selection=false，并绑定输入、原 receipts/provenance 与新 taxonomy 哈希。没有训练或筛选消费者接入此目录；这些标记不替代未来消费者的显式授权校验。准备成功以 manifest.json 最后发布为标志；已有目录拒绝覆盖。

任务类别：事实问答、解释建议、编程、数学、摘要、写作编辑、翻译、抽取分类、创作角色扮演、规划分析、其他。通常一个主类，独立多任务最多两个；不确定可空并 needs_review=true，不能强行填 other。原约束标注保持不变，最终参考回答不进入 API 输入。

服务器准备命令（输入路径按现场实际目录替换）：

```bash
python scripts/ordinary/prepare_if_empty_tasks.py \
  --index labels-input/if/pool-index.jsonl.gz \
  --records labels-input/if/canonical-records.jsonl.gz \
  --labels-dir lab24/labels-exp002/if-deepseek-flash \
  --prior-label-dir lab24/labels-exp002/if-compact-parallel \
  --output lab24/labels-exp002/if-empty-task-archive-v1
```

准备过程每1000条打印扫描进度，不联网。准备结束打印完整 DeepSeek 补标命令；执行该命令才调用 API，需 DEEPSEEK_API_KEY。复用现有 parallel 标注器的非思考、512输出token、32并发参数、响应身份绑定、原始回执和用量记录。默认全局每分钟60个请求起始，32 workers 不代表每秒32请求；需要加速时在服务配额允许范围显式设置 --requests-per-minute。不使用 --reuse-from 导入原约束响应，因为新任务 taxonomy 和子集绑定不同。

补标重启也会重新扫描缓存并重写部分汇总；查看 origins 区分 local_cache 与 new_response，不能把部分 summary 当成全部原始响应覆盖情况。补标后的结果仅归档，本次不合并入正式技能 mapping，不更新实验训练输入。
