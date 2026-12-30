# EXP002 四组消融启动交接

日期 2026-12-14。仅 v0、v1、v3_no_trace、v3；不改变 EXP001/baseline/数据模型扩展，
不引入 V2，不另造训练器或 harness。

## 1. 协议

| variant | policy/initial | metrics | 每轮执行 | NICE | trace |
|---|---|---|---|---|---|
| v0 | 冻结首轮 P0 | 永久 S0 | 1 次 | 关 | 关 |
| v1 | 冻结 P0 | 第 2/3 轮按冻结技能刷新 | 1 次 | 关 | 关 |
| v3_no_trace | 首轮共享，后续重规划 | 本轮方针刷新 | 最多 5 次 | 开 | 关 |
| v3 | 与 Full 完整框架一致 | 同上 | 最多 5 次 | 开 | 开 |

正式解释仅：

- V1−V0：指标刷新效应；
- V3−V3_no_trace：轨迹反馈效应；
- V3_no_trace−V1：动态重规划与内层搜索的联合效应，不能拆成独立搜索收益。

## 2. 入口

```bash
python -m self_curate.experiments.ordinary.exp002_ablation plan \
  --models qwen3_4b --variants v0 --variants v1 --variants v3_no_trace --variants v3 \
  --root /data/exp002-ablation
python -m self_curate.experiments.ordinary.exp002_ablation validate \
  --plan /data/exp002-ablation/plan.json
python -m self_curate.experiments.ordinary.exp002_ablation run \
  --plan /data/exp002-ablation/plan.json \
  --bundle-root /data/exp002-ablation --resume
```

默认 plan 只展开，不训练；真实运行仍要求 bundle/plan approved 和服务器资产。
每模型四分支；三模型共 12 分支。v0/v1 分支必须由同一共享初始化包生成
P0/S0；服务器需校验 `protocol_hash`、`variant_hash`、模型/池/配置身份。

## 3. 资产与数据

- 复用原 Full IF 方案：Qwen3-4B、Llama-3.1-8B-Instruct、
  Mistral-7B-Instruct-v0.3；固定 revision。
- 去重、长度准入、dev/benchmark 隔离后按唯一 ID 计算 N；
  K=floor(0.10*N)，[q,q,K-2q]，K<3 预检拒绝。
- 每可用技能 20 道固定开发题；style 仍 `coverage_pending`。
- initial benchmark、M0 dev、S0 四组共享；P0 dry-run 后冻结，不读 NICE/未来轮。
- 首轮四组 attempt 1 的 ordered IDs/content 必须相同；分支写缓存、曝光、
  history、checkpoint 独立。

## 4. 训练

- 全参含 embedding/lm_head；max 8192；LR 5e-6；seed 42；global 32；
- 4×80GB：FSDP2 micro1×accum8×4；8×80GB：两组独立四卡或单组
  micro1×accum4×8；
- 每轮 1 epoch，跨轮重建 optimizer，轮内恢复 optimizer/scheduler/RNG/
  step/data_position；
- NICE scoring Adam 只读且身份匹配，缺失只阻断搜索分支，固定组不要求；
- 训练 mask 保持 assistant/结束符监督；记录 tail 与有效 token。

## 5. 服务与隔离

每 branch 独立端口、rank、临时目录、ledger、exposure、history 和 checkpoint。
模型同步后再建 refresh；禁止复用旧服务/缓存。v0 不调用 refresh；v1 第2/3轮刷新；
v3_no_trace 仍保留后台 flow/节点/排除/样本路径，但角色工具白名单去掉
sample_path/node/exclusion/representative/nice_sample_scores，Leval 阶段为
validity→distribution→evidence；v3 保留完整 trace。

## 6. 验收与导出

本地 CPU 入口：`runs/check_exp002_ablations.py`，三 family×四 variant，12 项；
检查 v0/v1 3 次固定批次/0 NICE/0 revision、程序跨轮不变，搜索组 15 attempts/
3 SFT、M=4、best 验证和 after_training。结果表逐模型/variant 列出 initial、
final、每轮 dev、训练条数/supervised tokens、GPU-hour(unavailable)、墙钟、
角色 tokens、NICE 次数、失败/恢复和共享成本。

真实 GPU/正式模型/官方 grader/真实评分 Adam 单列服务器门禁，本地 CPU 不能
替代。


## 7. ?? CPU ?????

`exp002_ablation plan/validate/run` ????plan ????`run` ?????
variant?v0/v1 ???? P0??????candidate_sft?v0 ? refresh adapter
? `skip_refresh`?v1 ?2/3????v3_no_trace ? Leval ???
validity?distribution?evidence?trace ?????v3 ??????
`best_verification` ?????????manifest ????????
after_training ? synthetic outer ????? Leval ????????
?????`runs/check_exp002_ablations.py`?`runs/check_framework_composition.py`?
????/GPU/checker/Adam ????


## 8. Formal local CLI (2026-12-14 repair)

```bash
python -m self_curate.experiments.ordinary.exp002_ablation plan --root runs/e2a-plan
python -m self_curate.experiments.ordinary.exp002_ablation validate --plan runs/e2a-plan/plan.json
python -m self_curate.experiments.ordinary.exp002_ablation shared-init   --plan runs/e2a-plan/plan.json --root runs/e2a-shared   --records <all-rows.jsonl> --bootstrap-bundle <bootstrap-bundle-pattern>   --bootstrap-output runs/e2a-bootstrap   --skills if.a --skills if.b --test-profile
python -m self_curate.experiments.ordinary.exp002_ablation preflight   --plan runs/e2a-plan/plan.json --bundle-root runs/e2a-plan   --shared-root runs/e2a-shared --out runs/e2a-orchestration
python -m self_curate.experiments.ordinary.exp002_ablation run   --plan runs/e2a-plan/plan.json --bundle-root runs/e2a-plan   --shared-root runs/e2a-shared --out runs/e2a-orchestration
python -m self_curate.experiments.ordinary.exp002_ablation resume ...
python -m self_curate.experiments.ordinary.exp002_ablation summary ...
```

`run` always preflights. It rejects a wrong variant/model/profile, a changed
shared manifest, a changed bundle hash, a tampered S0/P0/M0, a live lock, and an
incomplete state without `resume`. One shared package per model/profile is
published once and consumed by all four variants. Local CPU checks are
`runs/check_ablation_shared.py`, `runs/check_leval_observation.py`,
`runs/check_v1_metric_versions.py`, `runs/check_exp002_no_trace.py`,
`runs/check_exp002_faults.py` and `runs/check_exp002_ablations.py`. Real
GPU/model/tokenizer/checker/Adam/grader acceptance remains server-only.


### 2026-12-14 local acceptance evidence

`runs/repair-ablation-check13.log` exit 0 (root
`runs/e2a-12142042-9042a2`) on the final bound source. The root contains
`results.json`, `evidence-table.md`, `source-binding.json`, the formal
CLI `preflight`/`run`/`summary` receipts, and per-run states/receipts.
`runs/no-trace-check6.log` and `runs/repair-faults12.log` exit 0. Historical
runs and the legacy audit (`runs/legacy-stage-audit.log`) are unchanged.


### 2026-12-14 addendum-3 closure

- Lopt revision signature/callers fixed; exception fallback removed; every
  search branch now has 12 real revision tasks and verifies next-attempt
  consumption. Evidence: `runs/check_lopt_revision.py` exit 0
  (`runs/lopt-revision-check7.log`), Full/LoRA `runs/repair-compat-full6.log`
  and `runs/repair-compat-lora9.log` exit 0 with 12 revisions each.
- No-trace Lexec HTTP work now carries only counts; native tool results and
  task cards are whitelisted. Evidence: `runs/no-trace-check11.log` exit 0.
- Shared request identity, production tokenizer/device path, S0 value loading
  and swap/seed rejection: `runs/ablation-shared-check8.log` exit 0.
- Final matrix `runs/e2a-12142236-693496` (`runs/repair-ablation-check17.log`
  exit 0): 12 branches, first-attempt batch equal across variants, 12 revisions
  per search branch, fixed branches zero, plan/shared identities bound.
- Fault matrix `runs/repair-faults17.log` exit 0, 8 scenarios including v1
  new-process resume and v3/v3_no_trace policy+NICE interruptions.


### 2026-12-15 final integration evidence

- No-trace structural scan + aggregate projection: `runs/no-trace-check16.log`.
- Snapshot operator: `runs/snapshot-selection-check5.log`; production S0
  selection: `runs/s0-production-selection8.log`.
- Lopt-generated shared P0: `runs/lopt-shared-init6.log`.
- Benchmark receipt validation: `runs/benchmark-summary-check2.log`.
- Final matrix: `runs/e2a-12150001-ff4537`, `runs/repair-ablation-check20.log`.
- Faults: `runs/repair-faults18.log`; Full/LoRA:
  `runs/repair-compat-full7.log`, `runs/repair-compat-lora10.log`.


## 9. 2026-12-15 G??????????? CLI ??

?????????`<...>` ?????????????????????? CPU
?????????? `test_profile=False`??? `--program` ?????
test-profile bootstrap ??????

### 9.1 ?? bootstrap bundle???????

1. ??????? M0?HF ????tokenizer?? chat_template/?????
   ? data pool??? `all-rows.jsonl`???? dev ??? P0 ?????
2. ?????? bundle ???????????????? bootstrap?
   ```bash
   python -m self_curate.experiments.ordinary.exp003_bundle make      --config <formal-config.json> --output <root>/bootstrap/qwen3_4b      --pool <pool-dir> --program <p0-program.json>      --bindings <bindings.json> --site-module <generated-site-module.py>      --model-path <qwen3-4b-m0> --tokenizer <qwen3-tokenizer>      --role-endpoint <approved-endpoint> --role-model-id <served-model-id>      --role-identity-check <module:function>      --skill if.a --skill if.b --if-dev-rows <if-dev.jsonl>      --if-dev-usage <if-usage.json> --scoring-adam-receipt <adam-receipt>      --scoring-adam-identity <adam-identity> --scoring-coordinates <coordinates>
   ```
   ? llama8b?mistral7b ??????????? M0/tokenizer/?????
   ???????? bootstrap ?????????
3. ????????? bundle ?? `approved=true`?`site_approval=<????>`?
   `run_initial_dev=true`?`test_profile/proxy_test/fixture/tiny` ??????? false?
   `site_module` ????????????????????shared-init ??
   ????????? `build_site`?

### 9.2 ?????? shared-init

```bash
export EXP002_ROOT=<new-empty-root>
python -m self_curate.experiments.ordinary.exp002_ablation plan   --models qwen3_4b --models llama8b --models mistral7b   --variants v0 --variants v1 --variants v3_no_trace --variants v3   --root "$EXP002_ROOT/plan"
python -m self_curate.experiments.ordinary.exp002_ablation shared-init   --plan "$EXP002_ROOT/plan/plan.json" --root "$EXP002_ROOT/shared"   --records "$EXP002_ROOT/all-rows.jsonl"   --skills if.a --skills if.b   --bootstrap-bundle "$EXP002_ROOT/bootstrap/{model}/bundle.json"   --bootstrap-output "$EXP002_ROOT/bootstrap-output"   --models-json "$EXP002_ROOT/models.json"
```

`models.json` ?? `{"qwen3_4b": "<m0>", "llama8b": "<m0>", "mistral7b": "<m0>"}`?
??? tokenizer ? bootstrap bundle ???CLI ? `--tokenizer` ??? bundle
????shared-init ???? Lopt ??????? M0 ???pool/dev????
seed?tokenizer/template?prompt/tool ????????bootstrap ?????
??????????????? Lopt ?????????????????

### 9.3 ???? bundle???????????

???????? P0/S0/M0/pool ???? bundle??? plan ? bundle-root
????? `build_ablation_bundle`/?? bundle ?????????? CLI?

```bash
python -m self_curate.experiments.ordinary.exp002_ablation preflight   --plan "$EXP002_ROOT/plan/plan.json" --bundle-root "$EXP002_ROOT/plan"   --shared-root "$EXP002_ROOT/shared" --out "$EXP002_ROOT/orchestration"
python -m self_curate.experiments.ordinary.exp002_ablation run   --plan "$EXP002_ROOT/plan/plan.json" --bundle-root "$EXP002_ROOT/plan"   --shared-root "$EXP002_ROOT/shared" --out "$EXP002_ROOT/orchestration"
python -m self_curate.experiments.ordinary.exp002_ablation resume   --plan "$EXP002_ROOT/plan/plan.json" --bundle-root "$EXP002_ROOT/plan"   --shared-root "$EXP002_ROOT/shared" --out "$EXP002_ROOT/orchestration"
```

`run` ??? preflight??? `run` ??????? `resume` ????????
?? `already_complete`?? state ????????? GPU/model/tokenizer/
checker/Adam/grader ?????????????????? HTTP ???

### 9.4 benchmark ???

?????????????? `benchmark-initial.json` ?
`benchmark-final.json`?`exp002-benchmark-receipt-v1`?complete=true?
??/hash/protocol/data ???????

```bash
python -m self_curate.experiments.ordinary.exp002_ablation summary   --plan "$EXP002_ROOT/plan/plan.json" --bundle-root "$EXP002_ROOT/plan"   --shared-root "$EXP002_ROOT/shared" --out "$EXP002_ROOT/orchestration"
```

???? benchmark ??? summary ??? `missing`???? `not_evaluated`?
??? dev ?? final??????? tiny/?? HTTP ????????????

### 9.5 ?? CPU CLI ??

`runs/check_exp002_cli_roundtrip.py` ??????? CLI ?????
plan ? shared-init ? ?? bundle ? preflight ? ?? run ? resume ? summary?
?? run ???? `completed`??? resume ???? `already_complete` ?
state mtime ???benchmark ???? `missing`??????? bootstrap
?????????????????????? HTTP/CPU ????????
????tokenizer?checker?Adam?grader ? GPU ????


### 9.6 2026-12-15 G ????

- G1: `runs/shared-identity3.log` (exit 0, `runs/e2g1-210432-218c28`),
  `runs/shared-identity-production6.log` (exit 0,
  `runs/e2g1p-12152106-7dce3f`).
- G2: `runs/v3-same-input15.log` (exit 0,
  `runs/e2g-12152113-14026b`): per-sample max error 0.0, NLL operator read
  max error 0.0, 12 revisions each, selections changed across all 3 rounds;
  provenance-only differences (snapshot/live, policy/context selection hash,
  focus_source label, round-1 S0 ModelRef alias) are recorded in results.json.
- G3: `runs/repair-faults28.log` (exit 0,
  `runs/e2f-12151932-e30478`): 24 cells including required 4x4 breakpoints
  plus independent policy/NICE cells for search variants; every new-process
  resume matches its continuous baseline on semantic snapshots, selections,
  model updates, costs and checkpoint model states.
- G4: `runs/cli-roundtrip4.log` (exit 0, `runs/e2g4-12152107-a65291`):
  first CLI run all completed, second resume all already_complete, state
  mtimes unchanged, benchmark missing, formal missing-bootstrap rejected.
- Final matrix: `runs/e2a-12152032-f2b5a1`, `runs/repair-ablation-check24.log`
  (exit 0); source-binding combined
  `56d5a4e3650c02a14d99086ddf50a3c71ba688df97a80a01140505d1cba0856d`.
  Final CLI preflight/run/summary logs: `runs/cli-preflight-g1.log`,
  `runs/cli-run-g1.log`, `runs/cli-summary-g1.log` (exit 0).
