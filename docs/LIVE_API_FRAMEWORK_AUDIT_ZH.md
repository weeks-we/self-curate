# Live API × harness/workflow audit (2026-12-12)

## 1. Provider and actual calls

| item | value |
|---|---|
| provider | OpenCode Go (`opencode_go`) |
| endpoint | `https://opencode.ai/inference/go/openai/v1` |
| requested / returned model | `deepseek-v4.1-flash` / `deepseek-v4.1-flash` |
| first probe | HTTP 200, finish=`tool_calls`, one `read_report` tool call |
| probe usage | input 323, output 87 (reasoning 44), list cost 0.00010065, allowance 0.00006039 |
| role sessions (`usage.json`) | 181 |
| model steps with reported usage | 998 |
| total serialized agent steps | 1195 (197 without usage, unknown not zero) |
| tool calls | 1244 |
| reported input tokens | 8,636,390?998 ???? 8,654???? 7,626?p90 14,302?p95 15,629?p99 20,630?max 26,328? |
| reported output tokens | 251,940???? 150?max 2,048? |
| key handling | loaded from ignored `.env`; grep of all audit files found 0 occurrences of the key |
| retry policy | SDK retries disabled; role timeout raised explicitly for live calls |

8,636,390 is the sum of the **per-model-step prompt token counters** over 998
steps, not 181 ? 48k and not a provider invoice. The median step is 7,626 input
tokens and the maximum is 26,328. The repetition comes from the agent loop:
each tool step resends system + task card + work + history + prior tool
observations; 181 role sessions expanded to 998 reported model steps and 1,244
tool calls. The exact provider-billed usage is only known for the probe; the
197 steps without usage are unknown, not zero. Paid calls were stopped when the
provisional input cap was exceeded; no further live calls were made. The
remaining provider budget is unknown/over the provisional cap.

## 2. Global persistent API budget

`SmolSharedRoleClient` now creates a shared `ApiBudget` from
`SELF_CURATE_API_LEDGER` (plus call/input/output/USD caps and prices). Every
model step reserves `estimated_input + max_output` **before** the HTTP call and
settles the provider usage after it; missing usage is `unknown` and blocks the
next reservation. Tool loops, role steps, and format-repair model calls share
the same ledger. `runs/check_api_budget.log` verifies exact-cap acceptance,
next-call refusal before send, restart persistence, unknown-usage blocking and
in-flight output reservation. No more paid calls were made in this round.

## 3. Production fixes made in this round

| # | problem | fix and file | counterexample / log |
|---|---|---|---|
| 1 | policy `length_distribution` was the budget object; `operator_catalog` only listed names | `v3_production._length_summary` (L1870) computes input/answer token stats per current records; `_operator_catalog` (L1905) supplies params/enums/defaults/examples; wired in `_policy_runtime` (L1968) | live policy request now contains real length stats; CPU `runs/live-api-cpu-stage-check3.log` |
| 2 | `sample_path` paginated a dict and returned key names | `analysis/evidence.py` L758-780 preserves `{data_id,path,final,flow_id}`; missing/null/unknown `data_id` returns explicit error | CPU `check_agent_stages`; live Leval `sample_path` calls |
| 3 | `round_best` returned the current NICE report | runtime `round_best` state (L1678/L2257) stores the best evaluated program/batch/objective/distribution per round; missing best returns `NO_EVALUATED_BEST_FOR_ROUND`; artifact registered | `analysis/evidence.py`; live request stage data |
| 4 | `round_history` allowed arbitrary role/round | `analysis/evidence.py` L850-864 binds to calling role and current round; cross-role/round returns `ROLE_SCOPE_DENIED`/`ROUND_SCOPE_DENIED` | CPU `check_agent_stages` |
| 5 | cursor strings treated as int offsets; 10000-row silent slices; representative used integer cursor | artifact/tool cursors are bound opaque tokens; node reads use paging; representative uses `_page` cursor; oversized stage result returns `RESULT_TOO_LARGE` instead of string truncation | CPU `check_agent_stages`; live Leval page reads |
| 6 | trace exporter showed `model=None` and `next_hash=None` | trace model now taken from request/result identity; revision history is written after revision with actual `next_hash` (`v3_production`); trace regenerated in `runs/live-api-framework-audit/TRACE.md` | CPU composition + live trace |
| 7 | Leval interactive card/schema did not match validator; stage-system override absent | `LevalSession` supplies `task_card_id` and interactive `call/final` card; `RoleRuntime` uses the stage system prompt when `task_card_id` is present; Leval accepts stage-shaped textual reports and preserves extra fields under `stage_report`; Lexec accepts `investigate` consistently | live Leval outputs now use `action=final` with `report`; CPU `check_agent_stages` |

Additional fixes found by the live run:

- OpenCode Go requires `x-opencode-session`; added for opencode endpoints in
  `smol_client.py` via the OpenAI client, not a secret in logs.
- External proxy profile uses `model_family=deepseek`; `site_builder` preflight
  accepts it explicitly without widening Qwen/Llama/Mistral formal gates.
- Partial-flow `sample_path`/`diagnose_shortfall`/`verify_flow` no longer crash
  on `final_batch=None` or `node_samples.records`.
- `group_stats` accepts `skill` as `skills`.

## 4. Real model trajectory

`runs/live-api-framework-audit/TRACE.md` contains the actual request/result
traces for the latest external-proxy run, including the probe, policy request,
Lexec interactions, Leval requests/results, tool calls, artifacts and history.
The run is marked **partial**: it did not complete the 3×5 main chain because
the provisional API input cap was exceeded and paid calls were stopped.

The model did:

- call `skill_report`/`pool_summary`/length/operator tools in policy/initial;
- read actual Lexec node counts and exclusion reasons;
- choose `continue` for normal nodes;
- detect duplicate content/shortfall and refuse unsafe execution in an early
  synthetic-data variant;
- return a stage-shaped Leval report with validity/distribution/coverage
  observations and explicit missing-data limitations.

The model did not complete a full 3-attempt inner + 3-round outer chain under
this budget. Claims about DeepSeek model quality, real target weights/LoRA,
real NICE, GPU or final benchmarks are not made.

## 5. Existing-receipt stage audit (no new paid calls)

Across all 181 live role sessions (including failed reruns):

| stage | requests | results present | failures |
|---|---:|---:|---:|
| lopt_round_policy | 29 | 21 | 8 |
| lopt_initial_program | 29 | 18 | 11 |
| lopt_inner_revision | 18 | 16 | 2 |
| lexec_interactive | 86 | 74 | 12 |
| leval_interactive | 19 | 16 | 3 |

Failure classes observed: `AgentGenerationError` 16, `RuntimeError` 11
(exhausted steps/shortfall), `ToolBudgetExceeded` 6, `JSONDecodeError` 3.
Tool calls observed: `pool_summary` 163, `skill_report` 106, `metric_coverage`
97, `node_summary` 81, `exclusion_reasons` 80, `length_distribution` 61,
`round_history` 60, `dry_run_program` 56, `operator_catalog` 55, `nice_validity`
23, `sample_path` 14, etc. These counts are across repeated failed runs and are
not independent successes.

The real model did read the stage inputs and tools, but the complete 3?5 chain
is not present. Missing interactions are: a successful full inner 3-attempt
candidate loop, synthetic trainer?after-dev?after_training, three completed
outer rounds, and a final best manifest.

## 6. Robustness matrix

| case | CPU | real API |
|---|---|---|
| missing/null/unknown sample_id | verified | observed explicit error path |
| wrong role/round history | verified | n/a |
| wrong cursor/query/scope | verified | observed on tool reads |
| final benchmark ref / path traversal | verified | n/a |
| large multi-page result / no string truncation | verified | observed page/cursor reads |
| oversized stage result | verified (`RESULT_TOO_LARGE`) | not separately forced |
| normal quota shortfall → diagnosis/revision | verified CPU (`blocked_no_feasible_batch`, shortfall path) | model produced shortfall diagnosis/refusal in synthetic variant |
| context preflight before call and after tool | verified CPU | observed one explicit refusal at 64k/32k |
| malformed JSON / invalid ProgramSpec | verified CPU | observed `JSONDecodeError`; retry/repair remaining bounded |
| HTTP timeout/429/5xx | CPU/contract tests only | observed one timeout; bounded retry policy not fully exercised |
| unauthorized tool name | server allowlist | not separately forced |
| restore artifact/history/best/cost | CPU stage/recovery checks | not reached |

## 7. Local CPU re-checks

- `runs/api-budget-check.log`: exit 0, persistent pre-send budget boundaries.
- `runs/live-api-cpu-stage-check3.log`: exit 0, stage cards, artifact/page/cursor,
  history isolation, NICE distribution, tool errors, blocked round.
- `runs/live-api-cpu-composition3.log`: exit 0, Qwen3 LoRA fake-role
  composition, 15 attempts/3 rounds after the live fixes.
- `runs/final-stage-layer3.log`: earlier 42/42 regression after the stage layer;
  the latest live-audit edits are covered by the two checks above.
- `runs/live-api-probe.log`: real API probe, HTTP 200, tool call, usage present.

## 8. Remaining gaps

- The paid workflow stopped at the provisional token cap before a complete
  3-round × 5-attempt main chain and before synthetic training/NICE/dev
  handoff completion. No research result is claimed.
- Exact provider usage/cost for all 181 role requests is unknown; only the probe
  has provider usage. Missing usage is not recorded as zero.
- Real three-family tokenizers, target weights, official checkers, GPU/vLLM/
  FSDP2/NVML and final benchmarks remain server assets.
- The external proxy profile is an engineering test; it does not prove that the
  API model is Qwen3/Llama/Mistral or that local training happened.
- Bounded JSON repair (max 2) and full HTTP retry/backoff matrix are not fully
  demonstrated against the live provider.


## 9. 60-call / 150k-input / 12k-output ????

After the offline fixes, a fresh live run used a new ledger with the stricter
60-call, 150k-input, 12k-output caps. It stopped correctly: the first model call
settled `unknown` because no usage was returned, so the next reservation was
refused before HTTP; the run ended with `budget_exhausted: Unresolved unknown
API call exists`. Only 3 role request artifacts exist in this attempted run.
This is a valid hard-stop, not a completed feedback loop. The earlier 998-step
audit remains the usage source; no new provider cost is inferred.

The live workflow still did not reach a complete policy?initial?NICE?Leval?
revision?best?synthetic outer loop. Remaining offline gaps are recorded above.


## 10. API budget adapter repair (latest priority)

- Actual SDK: `smolagents 1.26.0`. `OpenAIModel.generate` returns
  `ChatMessage` with `token_usage` and the raw provider response in `.raw`;
  it has no `.usage` attribute. The previous adapter therefore settled
  `unknown` despite available usage.
- `smol_client.extract_smol_usage` (L17) prefers `response.raw.usage`, then
  `response.token_usage`, preserves provider extensions, response/model/
  finish_reason/id and marks `usage_source`.
- Every Smol HTTP model call reserves from the full message + full tool
  schemas/descriptions payload and max output before `super().generate`;
  settlement uses the extractor. `ApiBudget.settle` now records null for
  unknown token/cost values, `token_complete`, `cost_complete`,
  `usage_source`, `response_id` and the original reservation fields; unknown
  never becomes zero.
- `V3BudgetBlocked` distinguishes `blocked_budget`/`blocked_usage_unresolved`
  from selection-program failures. It persists the blocked state, stops
  retries/JSON repair/inner attempts, and does not train or accept.
- `ProblemTracker` is persisted per run: identical good requests replay without
  a service call; unavailable/not_applicable is exhausted after 2 attempts;
  per-problem/stage logical caps apply; unsupported `detail/include` fields are
  rejected by schema before dispatch.
- NICE validity now exposes unique task count, M, expected/actual rollouts,
  normalization divisor and field guide. `metric_score_profile` reports
  selected evaluated samples per skill with counts, quantiles, lower tail,
  negative share and change versus round best.

Local Smol + real local HTTP handler evidence:
`runs/smol-api-budget-check3.log` exit 0. It performs a real
`SmolSharedRoleClient/ToolCallingAgent` HTTP call to a local
OpenAI-compatible handler, settles 10/2 tokens with response id, then refuses
the next call before the handler request count increases. Raw/SDK-only/none/
null usage extractor cases also pass. Core ledger boundaries:
`runs/api-budget-check2.log` exit 0.

Old ledger: `20261212-144257-workflow` has reserved?unknown rows with no
provider usage in the saved response. They remain unknown and block further
spending; no completed row or zero cost was invented. The 998/197/181 audit is
unchanged. No new paid API call was made for this offline repair.

`runs/lopt-repair-cpu-stage2.log` exit 0 covers tracker/schema/budget-block
propagation; `runs/lopt-repair-cpu-composition.log` exit 0 covers the Qwen3
LoRA normal path after the changes.
