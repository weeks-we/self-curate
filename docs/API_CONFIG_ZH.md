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
