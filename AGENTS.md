# Self-Curate project instructions

Read `docs/self_curate_codex_blueprint.md`, `docs/decisions.md`, and
`docs/progress.md` before changing behavior. This is an independent project;
do not import neighboring projects or inherit their experiment configuration.

## Scope and architecture

- Implement the milestone requested by the user; distinguish M1 data work from P0/P1 milestones.
- Freeze the shared roles and reference ModelRef in inner search. Per the user's 2026-11-06 extension, optional candidate-SFT validation may train isolated branches from that fixed reference; never promote them or chain candidates. NICE only differentiates, without optimizer steps. Shared roles keep separate memories.
- Use deterministic code for filtering, numerical evaluation, and acceptance.
- Train the exact historically best evaluated manifest; never resample it at training time.
- Compute missing sample gradients only after selecting data, and bind caches to complete identities.
- Keep final test data outside optimization and agent context.
- Preserve rejected attempts, exposure history, evidence, and costs.
- Read `docs/p0_interfaces.md` before implementing workflow consumers. Reuse the versioned task/report/round contracts and validate handoffs with `validate_workflow(bundle, view)`.
- Declared mock contract records are not executed search/training events. Keep P0 validation distinct from the P2 state machine and later real backends.
- For P1-to-workflow handoffs, reuse `prepare_selection`/`prepare_to_directory`; read `docs/p1_handoff_interfaces.md`. Keep downstream outputs empty until they execute.
- Bind workflow consumption to system-owned expected model/objective/context values. Distinguish original-snapshot selection replay from consuming a fixed batch after feature enrichment.
- When consuming a historical best selection, pin `expected_batch_id` from the system's saved BatchManifest. A self-consistent alternative batch or training order is not the original selection.

## M1 contracts

- Preserve user/system/tool context; supervise only assistant payload token positions.
- Token positions are global half-open offsets bound to tokenizer and template hashes.
- Never fill missing annotations/signals with zero. Union overlapping spans before counting.
- A Teacher-only judgment cannot establish quality pass.
- Reject unsupported multimodal input or schema fields explicitly; never silently drop them.
- Keep scoring, gradient, candidate-SFT, and accepted-SFT histories distinct.
- Do not truncate complete trajectories to fit budgets. Record explicit exclusion reasons.
- A precomputed tokenizer declaration is not proof of source authenticity.
- Use ID-keyed, version-scoped in-memory metric views for operators; do not introduce persistent operator indexes without a new request.
- Batch columns must preserve requested ID order, label missing cells, and carry matching content/feature versions.
- External label envelopes bind data ID, content, source, and tokenization; never join labels by row position.
- Store sample gradient references with full model/data/coordinate/loss/projection/precision/optimizer identities; do not calculate gradients in M1.
- Keep usage transitions lossless; terminal training decisions cannot be reversed.

## Implementation and delivery

- Keep data logic separate from model/GPU backends. No model or machine path is hard-coded.
- No GPU/model downloads/real containers unless the user authorizes that later milestone.
- Mark fixture artifacts as synthetic; never silently fall back from real to fixture.
- Use content hashes, strict schemas, immutable records, and complete publication markers.
- The user requested a runtime-only tree on 2026-11-09. Development tests/demos are archived outside source; do not recreate them without a request. Validate runtime changes with temporary CPU checks, the retained EXP001 dry-run, and server preflight/smoke. Keep check scripts and outputs under ignored runs/. Never report removed tests as executed.
- Update decisions, interfaces, and progress when public behavior changes.
- Do not commit datasets, weights, caches, credentials, or generated run outputs.
- Do not commit, push, or merge on the user's behalf.
- Report only checks actually run; separate local acceptance from real-model/research validation.

## Current ordinary-task experiment (2026-11-21 full-SFT redesign)

EXP001 authority: configs/ordinary/exp001.json, exp001_nice.json and docs/HANDOFF.md.
No imports or configuration inheritance from the neighboring NICE repository.
Qwen3.5-9B non-thinking, full-parameter SFT including embeddings/lm_head; no PEFT adapter.
Shared LR5e-6/1e-5. Full1 epoch, Random5%3, Random10/20/30%2; evaluate every epoch.
Per domain/LR order Random10,20,30,05,Full. Two disjoint 4-GPU FSDP2 lanes,
ordinary micro2 x accumulation4 => global32; NICE micro1 x accumulation2 => global8.
After ALL branch evaluations/cost receipts are verified, stop its service and retire
only that branch checkpoint directories. Preserve result/cost/state/hash receipts.
Incomplete evaluations never permit deletion. Initial base assets must never be deleted.
Completed retired branches resume by validating receipts, never silently retraining.

NICE:20 TACO TRAIN tasks,3000 disjoint candidates,low/high1000,two LR,one epoch,
native progress steps42/84/125. Auxiliary warmup20%of candidates,4epochs,8GPUs/global32,
last checkpoint only, immutable named Adam state. Subset training resets original base.
Per-task reward-weighted sequence-SUM target /M, candidate token-MEAN gradient,
max across task cosines. CountSketch8192 is explicit approximation to original Rademacher.
Scoring never optimizer.step. User confirmed20 rollouts/task (400 total); formal receipt gates remain.
Initial completes on all12 benchmarks BEFORE any formal SFT; coding NICE runs AFTER all ordinary branches. Report EVERY saved epoch.
Paper normally20,HumanEval500; user confirmed20. Environment probe does not warmup/train/evaluate.

Ordinary33 branches/30SFT/60nodes/252benchmark groups; NICE4subsetSFT/12nodes/
48benchmark+12diagnostic, plus separate warmup cost. Do not choose weights by benchmark.
GSM-Plus10552 record IDs share10551 question hashes; MultiIF896 complete English
three-turn sessions,13 excluded with raw records/reasons. Rebuild source locks/manifests.
Keep native coding8/math7/IF10 skill definitions; defer unmapped without paid teacher.
Math Numina1.5 source->problem_type proportional50k,seed42; proof SFT allowed,
auto-eval proofs excluded. Future50-per-skill development uses TRAIN only afterEXP001.
One experiment handoff; all assets/images/receipts are prepared and accepted on the executing site. LocalCPU only.
Real full-SFT/FSDP2/optimizer-resume/vLLM/official-container acceptance remains server work.


## 2026-12-01 active EXP001 rerun override

For the NEW rerun, use docs/HANDOFF_EXP001_QWEN3_4B_ZH.md and configs/ordinary/exp001_qwen3_4b{,_nice}.json, sources_qwen3_4b.json. Original Qwen3-4B non-thinking; WD0.01; original LR/seed/epochs/global32/max8192; ordinary explicit six-lane [1,1,2,2,1,1] layout (single-GPU and two-GPU FSDP2, global32; benchmark layout before approval); final checkpoint retained. Eleven benchmarks: remove HumanEval+/MATH500/IFEval, add HMMT Feb2026 and explicitly adapted IFScale (no external coherence judge/retry), no LCB Pro. Legacy 9B configs/runs retain their original meaning and must not be overwritten. Only this explicit profile opts into the rerun.


2026-12-02 NEW Qwen3-4B rerun retention override: ordinary final epoch checkpoints are paired by domain/method across LRs; keep the higher equal-benchmark-primary macro mean (tie lower LR). NICE keep the same-LR high/low final pair with largest signed high-minus-low mean gap over formal coding benchmarks, excluding diagnostic. Preserve all results and publish selection/retirement receipts; initial evaluation still completes before SFT. Final 15 ordinary + 2 NICE subset checkpoints, plus separate warmup. This is storage selection only, not a change to all-node reporting or legacy runs.
