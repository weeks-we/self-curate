# EXP002 V3 local bundle (assembly and recovery)

The production entry is versioned:

```powershell
$env:PYTHONPATH="D:\py project\self-curate\src"
python -m self_curate.experiments.ordinary exp002 --bundle <v3-bundle.json> --mode v3 --output <run-dir>
```

A V3 bundle (`schema=exp002-v3-bundle-v1`, `execution=local_tiny`) contains the
frozen pool, initial program, skill catalog, config, protocol (`round_budgets`,
`inner_mode`, `acceptance_policy`, `epoch_policy`, `dev_count`,
`improvement_threshold`) and the local tiny model path. The source assembly in
`experiments/ordinary/v3_production.py` uses the existing Lopt proposal,
`InnerSearch`, `BackendTrainer` and deterministic acceptance paths. It does not
ask an executor to write a Python factory.

`v3-state.json` persists the current model, exposed IDs, completed rounds and
every inner attempt. On resume, attempts already in the state are reused; only
missing attempts run; duplicate `(round, attempt)` records are rejected. The best
candidate is the historical highest-scoring valid attempt, not the last attempt,
and its exact saved `BatchManifest.training_order` is consumed by outer training.

The local bundle is a CPU/tiny synthetic acceptance path. Real Lopt clients,
validators, NICE/candidate-SFT assets, GPU training and real model checkpoints
must be supplied by the server site; they are not represented as paper results.
