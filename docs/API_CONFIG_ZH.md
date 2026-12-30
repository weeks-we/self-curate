# API configuration and startup preflight (EXP002)

Only two secrets are user-supplied. Everything else is a project choice in
`configs/baselines/exp-baselines.json` and is visible/auditable there.

```powershell
Copy-Item .env.example .env
# edit only these two lines
# OPENAI_API_KEY=...
# ANTHROPIC_API_KEY=...
```

`.env` is ignored by Git. Logs print only key presence, never values.

## AutoSelection

- Endpoint default: `https://api.openai.com/v1`
- Exact model: `gpt-4o-mini-2024-07-18` (Action, Feedback, Selection)
- Search: `MAX_EVALUATIONS=15`, `N_LHS_SEEDS=3`, `STAGNATION_PATIENCE=4`
- Protection cap (per search, not a paper parameter): `$1`, 2,000,000 input
  tokens, 200,000 output tokens, 300 API attempts
- Prices recorded in config: `$0.15/1M` input, `$0.60/1M` output,
  `$0.075/1M` cache read, `$0` cache write; source
  `https://openai.com/api/pricing/`, verified `2026-12-02`.
- Every official agent call reserves and settles against one ledger. Missing
  usage/timeout is `unknown` and blocks further spending; it is never zero.

Overrides are explicit and optional:

```powershell
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:AUTOSELECTION_CONTROLLER_MODEL = "gpt-4o-mini-2024-07-18"
```

## Claude Code

This is a project choice, not an original-paper default.

- Exact model: `claude-sonnet-5-5`
- One fixed-pool selection per domain; the selection is model-independent and
  reused by every student model. No candidate-SFT feedback loop.
- Protection cap (per domain, per search): `$5`, 1,000,000 input tokens,
  100,000 output tokens, 50 turns, 100 sample-read tool calls, 0 full candidate
  evaluations, 1 selection.
- Prices recorded in config: `$2/1M` input, `$10/1M` output, `$0.10/1M` cache
  read, `$2.50/1M` 5-minute cache write, `$4/1M` 1-hour cache write; source
  `https://platform.claude.com/docs/en/about-claude/pricing`, verified
  `2026-12-02`.

## Preflight

```powershell
$env:PYTHONPATH="D:\py project\self-curate\src"
python -m self_curate.baselines api-preflight `
  --config configs/baselines/exp-baselines.json `
  --require-keys --check-cli
```

Exit `0` means the non-secret values are complete and both keys are present.
Exit `2` lists only missing field names / key names and CLI status. It never
prints a secret. A missing CLI or unavailable exact model is a hard refusal; the
model is never silently swapped.

## Formal entries

```powershell
# AutoSelection (upstream MCTS, official three agents, budgeted)
python -m self_curate.baselines run-autoselection `
  --config configs/baselines/exp-baselines.json `
  --pool <pool-dir> --features <features.json> `
  --broker-module <candidate-broker-module> --out <run-dir>

# Claude Code fixed-pool selection (real CLI required)
python -m self_curate.baselines run-claude-selection `
  --config configs/baselines/exp-baselines.json `
  --pool <pool-dir> --out <run-dir> --forbidden <final-test-path>
```

The AutoSelection default engine is the locked upstream MCTS loop. The
simplified controller is only an explicit alternative (`--engine simplified`).


Go short tests use only OPENCODE_API_KEY and the generated short-test configs; see BASELINE_SHORT_TEST_ZH.md. Formal GPT-4o-mini / Claude Code Sonnet 5.5 defaults stay unchanged. Go provider catalog rates are estimates of metered usage, not evidence of extra cash charges; disable Extra Usage in the Console for subscription-only operation.

## 2026-12-29 EXP002 API service policy separated from algorithm config (candidate only, NOT approved)

The previous "unified OpenCode Go authority" text described the earlier candidate choice and is **outdated**. It must not be read as a confirmed formal service. The current authority is the standalone policy file `configs/ordinary/api_services.json`:

- `opencode_go` (`https://opencode.ai/inference/go/openai/v1`, exact model `deepseek-v4.1-flash`) is recorded as `status=outdated_candidate_terms_not_confirmed`, `approved_for_use=false`. Its terms review records the latest customer-support notes: HTTP 429 is a request-rate limit shared by workspace and model; Go is intended for coding agents, not scripted batch annotation; using model outputs for training or distillation has separate prohibition/terms language. It is not treated as a confirmed formal service.
- `configs/baselines/exp-baselines{,-native}.json` and `configs/ordinary/exp002_formal_20261228_three_models{,_knowledge_forms}.json` no longer embed provider endpoint/model as active authority; they reference `api_policy_file`/`api_service_profile` and keep the earlier provider only under `historical_candidate` for audit. Legacy `controller_model_id`/`controller_base_url` fields are ignored when the policy profile resolves; an unknown profile raises a hard refusal with **no automatic provider switch or fallback**.
- `api_config.resolve_service_profile`/`assert_usage_approved` gate every AutoSelection directory/paid call path before any HTTP request or auto-selection directory is created. Unapproved profiles are blocked with the specific missing confirmations. `preflight` reports the unapproved status. IF labeling has its own separate DeepSeek path documented in `EXP002_IF_DEEPSEEK_ZH.md`; this policy does not approve it either.
- The shared `ApiBudget` ledger remains the only call/usage/cost gate and is independent of provider selection. The policy lists execution-site items still to confirm: exact purpose/environment, batch annotation permission, training/distillation permission, execution site, key owner, spending cap, contact and an approval receipt. Secrets are environment names only (`OPENCODE_API_KEY`, with task-environment `OPENAI_API_KEY` alias), never stored or printed.
- Previously verified loopback behavior is retained as contract evidence only: stable `x-opencode-session`/`User-Agent`, top-level `thinking: disabled`, pre-HTTP budget refusal, 429 `Retry-After` shared wait gate, unknown/disconnected rows blocking further spending, truncated replies charged and recorded, bounded local policy stop preserving historical best, catalog/list_cost/allowance separated from `cash_charge_usd=None`. No real provider capability, terms approval or paid call has been made; see `runs/model-adaptation-review29/evidence/api_separation/` and the older read-only `runs/baseline-review29/`. Claude Code remains deferred and is not required by preflight when absent from enabled methods.

## 2026-12-30 DeepSeek official optional profile correction (unapproved; loopback only)

Official docs read 2026-12-30 report the current recommended model `deepseek-flash` (V4.1-Flash-1214) and state that thinking defaults to enabled; Chat Completions must disable it explicitly with request-body `thinking: {"type": "disabled"}` (OpenAI SDK `extra_body`). A model name or HTTP 200 alone is not evidence that thinking was disabled.

- `configs/ordinary/api_services.json` `profiles.deepseek_official` is corrected to `model_id=deepseek-flash`, `documented_model_variant=V4.1-Flash-1214`, `thinking_mode=request_body_field`, `thinking_request_field=thinking`, `thinking_request_value={"type":"disabled"}`, `thinking_default_without_override=enabled`, with pricing/docs source URLs recorded. The old model-name/reasoner blacklist is removed; the client explicitly sends the request field for controller, budgeted LLM client and three-agent paths. Profile remains `approved_for_use=false` with pending usage confirmation; Go remains unapproved; no provider fallback/switch exists.
- Ledger rows separately record requested model (`model`/`requested_model`), actual `response_model`, `api_input_tokens`, `api_output_tokens`, `api_reasoning_tokens`/`reasoning_tokens_present`, `api_cache_read_tokens`, `api_cache_miss_tokens`, `pricing_source`, `cash_charge_usd=null` and `cost_basis`; missing reasoning tokens remain null, not zero; response reasoning_content presence is recorded separately. Budget gates/reservations, 429 wait, truncation charged and unknown-usage reconciliation are unchanged.
- Local loopback evidence is in `runs/exp002-release-fixes30/evidence/api_deepseek/` (raw requests/ledgers, no real API/key/host); it is not a real provider capability, pricing or terms approval claim. IF labeling scripts are untouched and were not rerun.
