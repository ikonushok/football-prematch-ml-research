# AGENTS.md

Project: `football-prematch-ml-research`

This file is the project-specific contract for Codex. The project builds a
reproducible pre-match model for four football count expectations under strict
point-in-time and frozen-model constraints.

## Working Rules

1. Start with `agents/context_router.md` and load only the context required by
   the current task.
2. Use `agents/prematch_workflow.md` for schema audit, implementation,
   experiments, final notebook packaging, and documentation synchronization.
3. Use `agents/temporal_leakage_reviewer.md` whenever a change touches data
   joins, chronological features, preprocessing, event feeds, validation
   splits, state updates, or external data.
4. Use `agents/validation_reviewer.md` before claiming that tests, an
   experiment, the final notebook, or the submission contract passed.
5. Fill `agents/task_spec_short.md` in chat or the task description before
   non-trivial multi-file work.
6. Keep work local to this project. Do not use Git, modify remote repositories,
   or publish artifacts unless the user explicitly requests it.
7. Report the result first. Then state the next concrete step and why it is
   useful, distinguishing authorized work from a recommendation.

## Source-of-Truth Order

When sources conflict, use this precedence:

1. the user's current request and explicit constraints;
2. original employer files once present: `README_RU.md`, `take_home.ipynb`, and
   the five employer Parquet files;
3. `docs/test_assignment.md` for the currently known task contract;
4. `docs/code_organization.md`, `docs/validation_protocol.md`,
   `docs/leakage_audit.md`, and `docs/data_dictionary.md` for implementation
   and validation rules;
5. `docs/roadmap.md`, `literature/research_hypotheses.md`, and
   `experiments/experiment_log.csv` for planned work and experiment status;
6. literature reviews and reference repositories as research evidence only.

`README.md` is navigation and status, not proof that code or experiments pass.
If the original employer files contradict the current reconstructed
documentation, preserve the originals and update the derived documentation.

## Project Contracts

### Deliverables

- Predict `home_goals`, `away_goals`, `home_corners`, and `away_corners` for
  every spring `core_matches.match_id`.
- Produce `predictions_spring.parquet` with exactly those four prediction
  columns plus `match_id`, one row per core match, with finite nonnegative
  numeric predictions and the original `match_id` dtype.
- Keep three notebooks: data audit `notebooks/data_audit_v2.ipynb`, immutable employer baseline
  `notebooks/take_home.ipynb` and final orchestration notebook
  `notebooks/final_solution_v2.ipynb`.
- Keep reusable logic in `src/`, reproducible experiment runners in the
  canonical `scripts/` directory, checks in `tests/`, configurations in
  `configs/`, registered evidence in `experiments/`, and final artifacts in
  `outputs/`.
- Maintain `requirements.txt`; include external-data retrieval code only if
  external data is actually used.
- The final notebook must execute top-to-bottom without manual edits, write the
  prediction file in its last cell, use no mandatory network access, and fit
  within 6 hours wall time, 16 CPU cores, and 64 GB RAM.
- The final short report must say what was done, what worked, what did not, and
  why. Do not report unexecuted results as measured results.

### Temporal and Modeling Invariants

- For a match at kickoff `t`, every feature must depend only on information
  with availability time strictly earlier than `t`.
- Predict all matches sharing a kickoff before updating state with any result
  from that kickoff group.
- Freeze estimator, preprocessing, vocabularies, thresholds, and ensemble
  weights throughout each evaluation interval. Only deterministic feature
  state may update after a match becomes available.
- Fit preprocessing, event vocabulary/mapping, and hyperparameters only on the
  training portion of each temporal fold.
- Treat `core_matches` as evaluation membership and a subset of
  `open_matches`; deduplicate the canonical match table by `match_id`.
- Use event codes from completed prior matches only. Do not invent their
  semantics or infer them from unrelated public datasets.
- Keep spring 2026 employer data out of model selection.

## Current Project State and Stop Conditions

- Employer files are present locally; saved EDA confirms the physical schema and
  hashes (see docs/source_inventory.md). EDA and E000 have been completed.
  Availability remains unverified: do not claim leakage safety or use ambiguous
  sources until their temporal contract and tests are established.
- Bookmaker odds are prohibited in any form. December holdout metrics must stay
  isolated until model selection is locked.
- Do not inspect, execute, or validate datasets inside
  `literature/reference_repositories/`; they are third-party references, not
  employer data.
- Preserve `take_home.ipynb` byte-for-byte unless the user explicitly
  authorizes a separate derived copy. Record baseline fixes as new experiment
  work rather than silently editing the original.
- Do not add research notebooks. The final solution notebook is created only
  after the roadmap checks through E031 have been completed and the model has been selected.
- Use `scripts/` as the canonical directory for reproducible experiment
  runners. Do not create an alternative runner directory.
- Do not add dependencies, external APIs, or mandatory network calls without a
  demonstrated need and a reproducible fallback.

## Code, Knowledge and Artifacts

- Inspect existing modules, callers, entrypoints, configs, and the canonical
  document before adding a file. State why a new file is needed.
- Put each durable fact in one maintained destination and link to it elsewhere.
  Keep dated audit history separate from current instructions.
- Register every executed experiment in `experiments/experiment_log.csv` and
  keep its reproducibility artifacts under `experiments/results/`. Run
  `python scripts/update_metrics_summary.py` after every experiment registration,
  including failed or rejected runs. Empty metric
  fields mean not run, never zero.
- Keep the unified table sorted by descending gain versus the current leader, missing scores last.
  Preserve paired gain versus the incumbent at launch. Register baseline_id as
  experiment.variant, winner and bootstrap[winner][0].score for automatic refresh.
  Before each predictive experiment freeze the current best comparable development
  model as control per docs/roadmap_v2.md. Update the leader in the summary on
  any paired score below 1. Report uncertainty separately from leader selection.
- Do not hand-copy experimental metrics into documentation before the run is
  registered and its output inspected.
- Before completion, check imports/callers, command entrypoints, paths,
  notebook execution order, documentation links, and artifact lifecycle.
- Do not create a standalone completion report unless it is a requested
  deliverable or required to reproduce an experiment.

## Model and Permissions

- Inherit the current runtime model and reasoning settings. This pack does not
  select a model or authorize delegation.
- Model choice never expands filesystem, network, data, Git, or publication
  permissions. Preserve the user's explicit constraints.
- If delegation is explicitly requested later, verify available models and
  permissions from current runtime evidence; do not infer availability from a
  plan name or public catalog.

## Forbidden Changes

- Do not broaden the task or clean unrelated files.
- Do not use future match outcomes, same-match events, full-dataset
  preprocessing, or hidden spring labels.
- Do not refit inside an evaluation loop.
- Do not copy model or feature logic between notebooks, runners, and `src/`.
- Do not run third-party repositories or treat reported third-party metrics as
  reproduced evidence.
- Do not claim runtime, metric, leakage, or submission readiness without
  inspected command output and artifacts.
- Do not add more agents unless a recurring workflow has distinct context,
  checklist, trigger, and stop rule.

## Validation

Current validation level: L0. A completion response may claim a higher level
only from checks and evidence inspected in that task; the level is not inherited
as a permanent property of the pack.

Validation levels:

- L0: static files and obvious contradictions;
- L1: one realistic task routed through the pack;
- L2: cross-file agent-pack consistency;
- L3: the pack applied to one real project case with inspected output;
- L4: regression across materially different projects;
- L5: release, installation, and red-team evidence.

Every completion claim must list files inspected, commands actually run,
achieved validation level, missing evidence, and residual risk.
