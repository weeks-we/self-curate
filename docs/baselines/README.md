> 2026-11-25当前范围：移除Random-dynamic、Fixed-policy-refresh、Frozen-controller的baseline运行任务。Full/Random不重跑，仅核对EXP001回执作为参照；保留历史适配代码不代表仍在待跑范围。V0/V1/V3属于Ours消融，仅9B coding。在线baseline保留UDS。历史说明不覆盖本条。

# 当前交付状态（2026-11-24）

EXP001正在服务器运行；baseline本地没有GPU，仅准备代码和CPU证据，交师兄独立验收运行。先读[本地与服务器交接](HANDOFF_LOCAL_SERVER_ZH.md)。下文历史implemented/CPU-checked状态不代表本次修订验收；reused只是复用意图，必须核对真实receipt和训练协议。

# Baseline subsystem (baselines/)

Reproducible data-selection baselines over the **frozen** EXP001 candidate pools.
The subsystem turns a pool manifest into a selection receipt; it does not own a
trainer, an evaluator, a benchmark matrix or a GPU launcher.

- Code: `src/self_curate/baselines/`
- Configs: `configs/baselines/`
- Entry points: `python -m self_curate.baselines <command>` and `scripts/baselines/*.py`
- GIP+SC details/commands/server prompt: [GIP_SC_ZH.md](GIP_SC_ZH.md)
- Audit/reports: this directory
- Data, weights, caches, run outputs: never tracked (`runs/` is ignored)

## Two tracks, one receipt format

| Track | Methods | Output |
|---|---|---|
| A: fixed subset | base, length, max-NLL, Superfiltering, LESS, NICE, AutoSelection-K, ClaudeCode | exactly K unique IDs, then one common SFT from M0 |
| B: online | UDS | per-update selection; epoch stop by default; token accounting recorded |

Full and Random-static are **reused from EXP001** (`experiment.reused_results`) and
are not rerun here; they still appear in the matrix with `status=reused` and
`source=EXP001`, so the table cannot silently drop them. EXP001 receipts must be
verified for model/data/seed/training-protocol identity before citing; models not
covered by EXP001 are reported as `not_run`, never filled in.

`selection_mode`, `ids`, `counts`, `costs` and `deviations` are always recorded;
static and online results must not be merged into one "10%" column. Search budgets
are **method-specific** and cite the original paper or locked implementation:
see [SEARCH_BUDGETS_ZH.md](SEARCH_BUDGETS_ZH.md). There is no shared "3" or "15".
LESS/NICE/UDS item-by-item alignment: [ORIGINAL_ALIGNMENT_ZH.md](ORIGINAL_ALIGNMENT_ZH.md).

Removed from the EXP002 run scope on 2026-11-25: Random-recipe, Random-dynamic,
Fixed-policy-refresh, Frozen-controller. Random-recipe's standalone implementation
was deleted; the other adapters stay in the tree as history. None of them is a
pending run.

## Status of this implementation

`implemented` means code + config + a CPU-checked core. `blocked` means a real
resource is missing (weights, SAE, API, container). No method here is
`experiment_completed`.

| Method | Status | Search budget / basis | What blocks a formal run |
|---|---|---|---|
| length | implemented | none (single ranking pass); target tokenizer, ID tie-break | server model/pool/LR/tokenizer |
| gip_sc (GIP+SC) | implemented (local CPU/tiny verified; formal ModernBERT pending server freeze) | static GIP residual greedy K; ModernBERT-Base vectors cached; paper Algorithm 1 Eq.9 lambda=1 | real ModernBERT-Base frozen commit/weights/tokenizer, resolved formal config, server training assets; final plan-anchored training gate documented in `GIP_SC_ZH.md` §9 |
| full, random-static | **reused (EXP001)** | no search | attach and verify the existing receipt; not rerun |
| superfiltering | implemented (GPU scorer) | local fixed GPT-2 124M revision; `sample_num=int(52002*sample_rate)`, threshold 1; reject over-context | local GPT-2 weights/tokenizer at pinned revision; GPU not required |
| less | implemented (GPU collector) | warmup 5% × 4 epochs, all checkpoints, trak 8192, train adam / dev sgd | trak/fast_jl, warmup adapter + optimizer state; real 9B numerics |
| nice | implemented (GPU collector, TACO) | coding MC=500 (codex branch), math/IF MC=20 (adapted); all warmup checkpoints, trak 8192 | rollouts + checker root; numeric reference; real 9B numerics |
| uds | implemented (trainer hook) | queue 1024, projection 128/8, alpha 1.5e-3, k per global batch; epoch stop | FSDP2 candidate-forward memory + resume smoke |
| autoselection-k | implemented (upstream MCTS adapter) | upstream `MAX_EVALUATIONS=15`; B=3/5 only as a separately named curve | real controller endpoint, SAE/MONA assets, candidate SFT/dev broker |
| claude-code-fixed-pool | blocked | no paper budget; mandatory hard USD budget + token caps; one selection per dataset (model-independent) | CLI, credentials, OS-level workspace isolation; user must set model, billing path and caps |
| ours | not implemented here | 3 outer rounds; V0/V1 no inner search, V3 ≤5 attempts | belongs to the main framework, untouched |

## Immediate commands (safe, CPU only)

```bash
python -m self_curate.baselines status
python -m self_curate.baselines doctor --config configs/baselines/exp-baselines.json
python -m self_curate.baselines audit  --pool <pool-dir> --json
python -m self_curate.baselines canonicalize --pool <pool-dir> --out runs/baselines/canonical
python -m self_curate.baselines plan   --config configs/baselines/exp-baselines.json --pool <pool-dir> --out runs/baselines/plan
python -m self_curate.baselines select --config <resolved-config> --pool <pool-dir> --method random_static --out runs/baselines/random-static
python -m self_curate.baselines costs  --ledger runs/baselines/random-static/budget_ledger.jsonl
python -m self_curate.baselines matrix --config configs/baselines/exp-baselines.json --out runs/baselines/matrix
# GIP+SC: freeze ModernBERT on preparation host, then offline preflight/vectors/select
python -m self_curate.baselines gip-vector-preflight --pool <pool-dir> --encoder-model <local-encoder> --encoder-lock <encoder-lock.json>
python -m self_curate.baselines gip-vectors --pool <pool-dir> --encoder-model <local-encoder> --encoder-lock <encoder-lock.json> --out <vectors-dir> --device cpu
python -m self_curate.baselines select --config <resolved-config> --pool <pool-dir> --method gip_sc --vector-manifest <vectors-dir> --out <selection-dir>
```

`select` refuses unresolved production fields; `--dry-run` behaviour is the
default for an unapproved config (it prints the blocking list and still writes a
receipt marked with the pending items, if the method itself is runnable).

## Blockers and the next executable command

| Blocker | Effect | Next command on the machine that has it |
|---|---|---|
| Target weights / tokenizer | no real IFD, no training | `python -m self_curate.baselines audit --pool <real-pool>` then `select --method superfiltering` with `scorer.kind=torch` |
| Warmup checkpoints + optimizer state | LESS/NICE cannot compute features | run warmup, then `select --method less --features-manifest <built manifest>` |
| GPU / FSDP2 | no training, no UDS integration | `emit-train-job --initial-model-hash <m0>` under an approved config |
| Verifier containers | no real rewards | `python -m self_curate.baselines doctor` lists which existing checker module to inject into `evaluation.evaluate` |
| SAE (MONA) | AutoSelection MONA operators stay closed | provide `SAEIdentity` (model/layer/dims/sha256); `autoselection/sae.py` validates it |
| Controller endpoint | AutoSelection cannot search for real | set `controller_model_id`; mock proposer is only for flow tests |
| Claude CLI + credentials | no real agent run | `doctor` reports `claude_cli`; then `materialize` a workspace and launch with recorded model ID |
| `upstream.lock.json` sha256 | only git blob identity pinned | `python -m self_curate.baselines lock --out docs/baselines/upstream.lock.json --fetch-content` |

## Offline cluster (company server)

Everything is prepared on a networked workstation, then verified offline:

```bash
# workstation, with network
python -m self_curate.baselines assets --prepare --root /data/assets --manifest /data/assets/assets.json
TAG=20261123 OUT=/data/bundle sh cluster/build_images.sh
ASSETS_JSON=/data/assets/assets.json TAG=20261123 OUT=/data/bundle sh cluster/make_bundle.sh

# cluster, air-gapped
sh cluster/load_images.sh
python -m self_curate.baselines deploy --verify --root /data/bundle
```

- `SELF_CURATE_OFFLINE=1` is the default in both images; `lock`, `assets --prepare`
  and the Claude CLI refuse to run.
- Two images are needed: `self-curate-baselines-cpu` (selection/audit, numpy only)
  and `self-curate-gpu` (common SFT, IFD proxy, UDS). Grader images are the
  project's existing ones. All bases are pinned in
  `configs/ordinary/environment-lock.json`.
- Full procedure: `docs/baselines/cluster_deployment.md`.
- GPU collectors and exact cluster commands: `docs/baselines/cluster_runbook.md`.
- Blocker-by-blocker closure of the local/server handoff: `docs/baselines/BLOCKER_CLOSURE_20261124.md`.

## Guarantees enforced in code

- Pool checksum is verified before any score is computed.
- IDs are pool IDs, never row positions; joins never use file order.
- Exactly K unique in-pool IDs, or `infeasible_quota`; no random backfill.
- Ties break on `sample_id`, so replays are byte-identical.
- A missing cache/optimizer state/SAE/credential is a refusal, never a zero.
- Synthetic scorers/features/evaluators carry `synthetic: true` and are refused
  when `approvals.approved` is true.
- Ledgers are append-only; a restart never resets spend.
- `complete.json` is written last; a partial run directory is visibly partial.
