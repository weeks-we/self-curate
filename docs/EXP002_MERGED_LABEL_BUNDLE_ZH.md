# Coding8 / IF6 标签交付接口

2026-12-29 用户要求合并小类、起新名字并提供师兄可用的小体积文件。配置 `configs/ordinary/exp002_merged_skills_v1.json` 是新映射权威；不覆盖历史 taxonomy 或 `skills.json`，避免旧响应失去恢复绑定。新包版本 `exp002-coding8-if6-v1`，下游必须显式采用该版本技能定义。

Coding：web_network_api/databases_sql/systems_concurrency 合为 systems_services（系统与服务编程），其余7类保留，共8类。

IF：lexical/case_punctuation 合为 textual_constraints（字词与书写约束）；format/composition/boundary 合为 response_structure（回答结构）；language/style 合为 language_style（语言与表达风格）；required_content、length、context_reference 保留，共6类。多标签按 ID 映射后去重，计数不能直接加总。任务类型补标 task_* 是独立维度，不合并进这6类；之后训练和筛选默认排除这些仅有任务技能的原空约束数据。

导出脚本 `scripts/ordinary/export_merged_label_bundle.py` 只读原始逐样本响应，验证原池、上下文、taxonomy、binding 与内容/来源，不依赖可能部分覆盖的 summary 或 labels。当前有效响应优先，否则尝试显式传入的 prior provider；缺失/无效写 exclusions，不伪造成功。每1000条打印进度。现存输出拒绝覆盖；manifest 最后生成，随后生成 ZIP。原标签、needs_review、空标签、模型/回执溯源保留。全部为 CPU，不调用 API。

核心输入参数：--domain coding|if、--index 原索引、--records 原canonical记录、--labels-dir 原响应目录、可选 --prior-label-dir、--output 新包目录。可选 --task-archive 指向 prepare_if_empty_tasks 生成的目录，严格验证子集、来源与补标绑定，另附 if-task-labels.jsonl.gz、taxonomy、binding、summary、exclusions；不覆盖约束标签，训练和筛选标记均为 false。

交付给师兄每域一个 ZIP 即可：

- labels.jsonl.gz：ID/content_hash/source/context_hash 绑定的新版 skills、original_skills、review/status、版本、模型/回执/转换配置哈希。
- skills.json：本域最终技能表和中文定义；merge-config.json：旧新映射；source-taxonomy.json、source-bindings.json：来源身份。
- summary.json：按唯一 ID 计算的合并后分布、空标签、复核、排除；exclusions.json：没有有效标注的记录。
- README.txt 与 manifest.json：消费契约、源池身份、完整性、各文件实际字节数和 SHA256。ZIP 自身 SHA256 和大小由命令末尾打印。
- 可选 if-task-* 文件：空约束补充任务技能，独立维度，训练时明确排除；task_annotation_complete 独立于原约束覆盖状态。

这些小包不含原始对话、参考回答、数据集或所有 API 响应。若师兄已有完全相同的原池，ZIP 足够对齐；如果没有原池，还必须另给对应数据集/索引及源锁。技能标签不是质量通过证明；needs_review/empty/exclusions 不应静默当作通过。training_eligible 仅标注层门槛，不代替数据质量、拆分隔离与训练授权。旧 labels_apply 固定 legacy 技能表和字段，不能直接消费本包；师兄适配器需显式采用本包 schema/skills/version 并严格按 ID/content/source/context 校验，不得按行号拼接。

不能根据100k样本数准确推断压缩体积：ID、来源结构、标签重叠及溯源长度均影响大小。导出后每个文件和 ZIP 的实际 bytes/MiB 会打印；以现场实测为准。未运行现场导出前，不声明精确大小或正式数据已转换。
