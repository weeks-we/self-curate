# 集群部署（离线优先）

目标：**联网工作站完成所有下载/构建，集群只计算。** 集群上不 pip install、不拉模型、
不访问 API。`SELF_CURATE_OFFLINE=1` 是默认值；依赖网络的操作会被代码拒绝。

本文件是给执行人（师兄）的操作单。所有路径用环境变量传入，不写死用户名或挂载点。

## 0. 需要准备的东西

| 类别 | 内容 | 谁产生 |
|---|---|---|
| 镜像 | `self-curate-baselines-cpu:<tag>`、`self-curate-gpu:<tag>` | 工作站 `cluster/build_images.sh` |
| 基础镜像 | vLLM / python-slim / BCB（digest 已锁在 `configs/ordinary/environment-lock.json`） | 已锁定 |
| 模型权重 | Qwen3.5-9B（主）、Qwen3.5-4B、Llama3.1-8B；**GPT-2 代理**（Superfiltering） | 工作站 `assets --prepare` |
| 数据池 | `ordinary-example-v1` 池目录（`pool.jsonl` + `manifest.json`） | 既有 preparation 流程 |
| 判分资源 | TACO/HumanEval+/MBPP+/BCB/MATH/IFEval 等官方 runner 与容器 | 既有 benchmark 流程 |
| 配置 | `configs/baselines/exp-baselines.json`（或 approved 的 resolved 版本） | 仓库 |
| 锁定 | `docs/baselines/upstream.lock.json`（git blob sha） | 仓库 |

**不需要**：Claude CLI（离线不可用，mock 分支除外）、SAE 资产（MONA 分支保持关闭）、
任何 PyPI 在线访问。

## 1. 工作站（有网）

```bash
export TAG=20261123
export OUT=/data/selfcurate-bundle
export ASSETS=/data/selfcurate-assets
mkdir -p "$OUT" "$ASSETS"

# 1.1 准备代理模型（GPT-2）；目标模型若已由主流程准备，加 --entry 复用同一目录
python -m self_curate.baselines assets --prepare \
  --root "$ASSETS" --manifest "$ASSETS/assets.json"
# 只准备 GPT-2 时上面的默认项即可；要加目标模型：
#   --entry qwen9b=Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a

# 1.2 构建并保存镜像（linux/amd64）
sh cluster/build_images.sh

# 1.3 生成 bundle 清单（对代码/配置/文档/资产做 hash）
ASSETS_JSON="$ASSETS/assets.json" sh cluster/make_bundle.sh

# 1.4 在同一台机器先自检一次（模拟离线变量）
SELF_CURATE_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m self_curate.baselines deploy --verify --root "$OUT"
```

`assets --prepare` 会解析 **commit sha**（拒绝 branch/tag），下载后记录每个文件的
sha256 与整树 hash。重新准备同名资产目录会被拒绝，避免“悄悄换权重”。

## 2. 传输

```bash
tar -C /data -cf selfcurate-bundle.tar selfcurate-bundle selfcurate-assets
sha256sum selfcurate-bundle.tar > selfcurate-bundle.tar.sha256
```

集群侧先核对 `sha256sum -c`，再解包。bundle 内**不含**权重时，资产目录要单独传，
并保持 `assets.json` 里的绝对路径可解析；否则把它们拷进 `$OUT/assets/` 后重新 `deploy --init`。

## 3. 集群（离线）

```bash
export BUNDLE=/data/selfcurate-bundle
export POOL=/data/pools/coding      # prepared pool directory
export OUT=/data/runs
export CPU_TAG=self-curate-baselines-cpu:20261123
export GPU_TAG=self-curate-gpu:20261123

sh cluster/load_images.sh                       # docker load
python -m self_curate.baselines deploy --verify --root "$BUNDLE"
python -m self_curate.baselines doctor --config configs/baselines/exp-baselines.json --bundle "$BUNDLE"
```

期望 `deploy --verify` 输出 `status=verified`；`doctor` 显示 `offline=true`，
`transformers` 在 CPU 容器里应为 `missing`（正常，IFD 用 GPU 镜像），
`claude_cli=null`（离线不可用）。

### 静态选择（CPU，无网络）

```bash
BUNDLE=$BUNDLE POOL=$POOL OUT=$OUT METHOD=random_static CPU_TAG=$CPU_TAG \
  sh cluster/run_select.sh
```

`superfiltering` 需要 torch/transformers，请用 GPU 镜像（把 `CPU_TAG` 换成 `GPU_TAG` 并加
`--gpus 1`），或在 CPU 镜像里加 torch CPU 轮子后重建。

### 训练

```bash
BUNDLE=$BUNDLE PLAN_DIR=$OUT/plans BINDINGS=/data/bindings.json OUT=$OUT \
GPU_TAG=$GPU_TAG MODEL_DIR=/models ASSET_DIR=/assets \
  sh cluster/run_train.sh
```

`run_train.sh` 只做挂载并调用既有 `self_curate.experiments.ordinary run`；
torchrun/FSDP2/恢复/判分都由该后端负责。计划由
`python -m self_curate.baselines make-plan ... --trainer-config <approved exp001.json>`
生成；`--trainer-config` 未 approved 会被拒绝。多节点未验证，不提供 `WORLD_SIZE` 手工启动。

### Slurm（模板）

`cluster/slurm/select.sbatch`、`cluster/slurm/train.sbatch` 只是模板：
- 分区/账户/`--gpus` 语法按公司集群改；
- 单节点 8 卡是本项目已验证的形态，**多节点未验证**；
- 计算节点没有 docker daemon 时用 `USE_APPTAINER=1` 分支（同样离线）。

## 4. 网络隔离是怎么强制的

| 层 | 手段 |
|---|---|
| 进程 | `SELF_CURATE_OFFLINE=1`；`baselines lock`、`assets --prepare`、Claude CLI 直接拒绝 |
| HF | `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；`local_files_only=True` |
| 容器 | `--network none`（单节点；多节点如需 NCCL 用 host 网络并自行验收） |
| 资产 | 绝对路径 + tree hash + commit sha；`deploy --verify` 不通过就不跑 |
| 镜像 | `docker save` tar 的 sha256 + 载入后 `docker image inspect` 的 digest |

## 5. 已知边界

1. 镜像**没有在本机构建**（本机无 Docker）；`docker/Dockerfile*` 与脚本是待执行交付物。
2. `cluster/build_images.sh` 假设工作站有 `docker`、`python3`、`sha256sum`（Linux/macOS）。
3. 多节点 FSDP2、Slurm-NCCL、Apptainer 网络参数均未验证；第一次上集群必须留一次
   单节点 8 卡 smoke 记录。
4. Bundle 的 tree hash 对大模型目录会读一遍全部文件；第一次在 workstation 上耗时属正常。
5. `assets --prepare` 需要 Hugging Face 凭据时由调用者用标准环境变量提供，脚本不读取/写日志。
