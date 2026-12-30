# 2026-12-19｜xiao 双 4090 短测续接

截至 15:47，用户贴回的 xiao 服务器 `lab24/formal-probes-v4.log` 显示 8 项探针均已通过或复核，verify-smoke 和 final-preflight 均完成。NICE 评分前后回执间隔 14 分 23 秒。继续用原 screen 的 4、5 号卡，bootstrap check 返回 ready_for_formal=True 后执行 `bash scripts/ordinary/framework_lora_dual4090.sh initial`。Initial、三轮训练和 Final 尚无完成证据。下文早期排障记录仅供回查。

## 下一步

仅同步最新 src/self_curate、scripts/ordinary 和双卡配置到 xiao，保留 lab24。按双卡手册第 0 节恢复环境。先运行以下命令，check 在未正式就绪时返回 1，关注具体缺项。

```bash
python scripts/ordinary/framework_lora_dual4090_bootstrap.py run --root "$PWD/lab24" --steps inputs,adapter
python scripts/ordinary/framework_lora_dual4090_bootstrap.py check --root "$PWD/lab24"
```

新入口自带身份校验、NICE evaluator 和探针输入生成。核对 grader 路径、镜像和计算卡后再按手册准备 scoring-adam 与 bindings。注意 cpu 步骤组包含真实 GPU 冻结权重校准，默认 600 条 × 4 epoch。该校准不更新 A0。不要将分散的硬件记录直接签为正式 smoke。

## 历史角色复测步骤（已通过，无需单独重跑）

1. 在本地 VS Code 用 SFTP 向 xiao 单独上传 `scripts/ordinary/framework_lora_dual4090_probe.py`。最新版本含 `exact_echo`、`reply_shape` 和 12 位十六进制指令。上传与服务器复测均待确认。避免同步覆盖服务器的 `lab24/`。
2. 在服务器执行 `screen -ls`，用 `screen -r 会话ID` 恢复原会话。确认仍获分配物理 4、5 卡且空闲，核对 UUID。若原会话已结束，可在 rsi 环境下新建 screen 后再执行下方命令。

```bash
cd "/data/fqzhou/self-curate qz"
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate rsi
export LAB24_ENV="$CONDA_PREFIX" PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export SMOKE_ROOT="$PWD/lab24" DUAL4090_SMOKE_ROOT="$PWD/lab24/dual4090"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5
export ROLE_GPU_UUID=GPU-628d882e-777a-6109-455b-2d359bc8ca92
export COMPUTE_GPU_UUID=GPU-a3c15c3a-fe39-f9bb-759d-c9a2bcad42c3
export ROLE_PORT=8101 COMPUTE_PORT=8102
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export FRAMEWORK_IF_CHECKER_MODULE=self_curate.experiments.ordinary.if_dev180
nvidia-smi -i 4,5 --query-gpu=index,uuid,memory.used,memory.total --format=csv
grep -n exact_echo scripts/ordinary/framework_lora_dual4090_probe.py
```

确认版本和卡号后只复测角色，不重复单步训练。

```bash
set -o pipefail
python -u scripts/ordinary/check_dual4090_all.py --role-only 2>&1 | tee "lab24/dual4090/check-role-v4-$(date +%Y%m%d-%H%M%S).log"
```

查看本次打印的 audit 目录下 `hardware/role-lookup.json`、`hardware/role-dev-generation.json`、`hardware-role-service.log`、`diagnostics.txt`。要求 `hardware-role-service PASS` 且工具参数正确、正常停止、无重复调用、`tool_result_seen=true` 和 `exact_echo=true`。若仍失败，先读 `stage` 与 `reply_shape`，区分模板标记和模型额外文本。保留失败回执，不用包含随机值代替精确回显。此模式退出码只代表角色探针。

## 现有证据与边界

- 原版 Qwen3-4B，revision `1cfa9a7208912126459214e8b04321603b3df60c`。rsi、依赖、NVML、CPU bootstrap 已通过。A0 已生成，adapter hash 为 `d475b1ebea715064eec59a18e51f7dbf11eb244c10a16245374bb41ca589a85b`。不要重新初始化。
- 旧 IF 29960，长度上限 2048，超长 169，开发集 9 技能各 20 题，其中 1 条与超长重合，合法训练池 29612，三轮各 987 条。IFBench 300、Multi-IF 896、IFScale 250 已准备，尚无正式成绩。dev180 PASS 只验证题面绑定和空答拒绝。当前 checker 是短测格式代理，参考回答通过 101/180。
- 服务器证据根 `lab24/dual4090/`。早期 `audit-o2kmgl5h` 训练 OOM、FlashInfer 编译报错。调整训练模式、梯度检查点和 BF16，禁用 FlashInfer sampler 后，`audit-uje9pul_` 真实单步训练通过。该步不发布评分 Adam。
- `audit-_y5hqmlz` 计算卡推理与双卡交接通过。后续双卡解析器由 qwen3_xml 改为 hermes，关闭思考。各次成功证据来自不同版本。未验证两个不同 adapter 的真实切换，也未证明 32K 长上下文下的完整三角色链路。
- `audit-curppqyv` 已调用工具但返回截断，`audit-wriqabb6` 首次未调用。拆开开发题和独立工具调用后，`audit-mzkn8037` 返回 53 字符，包含 12 位随机值、正常停止、无重复调用，严格格式失败。最新本地修改通过 5 个模拟用例，服务器 v4 待跑。

## 历史阻断清单（新 bootstrap 已提供自动准备入口）

按现有双卡 handoff 核对 `lab24/bindings-qwen3_4b.json` 的真实 smoke 证据、`ROLE_IDENTITY_CHECK` 与运行时 manager 接线、`FRAMEWORK_NICE_MODULE` 的实际 evaluator、与当前 A0 匹配的只读 named Adam 文档及 `lab24/scoring/lora-qwen3_4b/asset.json`。首轮 Adam 来源尚未确定，不能用零矩或其他模型状态填充。单独的 nice-score 探针还需可信本地 `NICE_PROBE_INPUT`。不伪造审批或回执。

待上述依赖具备，再按 [双卡启动手册](HANDOFF_FRAMEWORK_LORA_DUAL4090_ZH.md) 在最终配置上执行完整 preflight 和探针，随后 Initial → run（3 轮 × 5 次，LoRA M=1）→ Final。保留原 audit 目录。

## 2026-12-19 bootstrap 补齐说明

首次服务器启动现在由
`scripts/ordinary/framework_lora_dual4090_bootstrap.py` 统一处理：
`check` 打印每项缺项及可复制解决命令；`run --steps cpu` 准备题单/排除 ID/
A0 adapter/scoring Adam/provisional bindings/bundle/plan；`run --steps all`
或 `resume` 顺序运行真实双卡探针、真实 NICE scoring probe、smoke 验证和严格
final preflight。项目已提供真实 identity/IF checker/NICE 模块，scoring Adam
由冻结权重真实 Adam 矩校准生成并绑定 A0，不再要求用户自写模块或提供
`NICE_PROBE_INPUT` pickle。完整命令和生成的资产/回执路径见双卡启动手册第 0 节；
官方 grader 根目录与 `GRADER_IMAGE` 仍是服务器资产条件，缺失时 `check` 会给出
具体解决命令。本文上方早期设备/探针记录保留为历史证据；真实 GPU/探针验收仍以
服务器实际回执为准。

### 2026-12-19 xiao 双卡 IF 本地判分选项

仅本地双卡短测可显式设置 `export DUAL4090_IF_GRADER=local_python`。在已激活 rsi 的项目根目录执行 `python -m self_curate.experiments.ordinary.lab_if_grader check`。三仓库应在 lab24/assets/graders/{ifbench,multi_if,ifscale}，使用手册锁定的提交。检查会读取冻结题单并分别用第一题和诊断文本调用判分器，日志在 lab24/dual4090/logs/local-grade-*.log。不会生成正式分数。判断 IFScale 完整性时检查 src/inputs/pruned_rules.csv。保持该变量贯穿 bindings、Initial、Final。默认 Docker 模式不变。
本地模式仅支持三个可信 IF 源，使用独立 CPU Python 进程，环境变量白名单、临时 HOME、不可见 GPU，无容器级网络或文件隔离。不要用于代码评测。容器一致性及服务器判分仍待验证。

2026-12-19 xiao 已完成 scoring-adam、bindings、bundle、plan，三个 IF 本地样题通过。首次 preflight-a1 因启动器日志占用空目录而阻断。两级 preflight 启动日志现与输出目录同级，CPU 子进程已验证空目录与旧日志保留。上传 framework_dual4090_bootstrap.py 后在原 screen 执行 python scripts/ordinary/framework_lora_dual4090_bootstrap.py resume --root "$LAB24_ROOT" --steps probes，等待服务器验证。
