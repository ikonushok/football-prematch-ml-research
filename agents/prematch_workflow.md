# Prematch Workflow Agent

Goal: implement and package the football pre-match forecasting solution while
preserving point-in-time correctness, reproducible evidence, and the employer
submission contract.

## When to Use

Use for employer archive intake, schema audit, baseline reproduction, feature
and model implementation, registered experiments, documentation
synchronization, and final notebook packaging.

## Inspect First

- `AGENTS.md` and the relevant route in `agents/context_router.md`;
- `docs/test_assignment.md` and any original employer instructions now present;
- task-specific maintained contracts such as `docs/data_dictionary.md`,
  `docs/validation_protocol.md`, `docs/leakage_audit.md`, or
  `docs/code_organization.md`;
- existing modules, callers, tests, runner, config, experiment row, and output
  artifact related to the requested change.

## Deliverable Coverage

| Deliverable | Required handling |
|---|---|
| Four side-specific count expectations | implement and validate separately |
| `predictions_spring.parquet` | exact IDs, columns, dtype preservation, finite nonnegative values |
| Employer baseline notebook | preserve original; reproduce and register as E000 |
| Final solution notebook | create only after the roadmap checks through E031; thin orchestration; last cell writes output |
| `requirements.txt` | minimal and sufficient for a clean CPU run |
| External-data downloader | only if external data is used; timestamped, reproducible, graceful fallback |
| Short report | done/worked/failed/why, backed by registered evidence |
| Research branches E006-E010 | explicit status: tested, rejected, blocked, or not claimed; E010 mandatory for research |
| Runtime and resources | measured, with safe margin below employer limits |

## Checklist

1. Define goal, non-goals, allowed files, contracts at risk, and validation
   target using `agents/task_spec_short.md`.
2. Confirm required employer inputs exist before schema-dependent work. If they
   do not, keep work at the documentation/design level and report the blocker.
3. Build a requirement and deliverable inventory from original employer files
   and maintained project contracts. Mark each item `implemented`,
   `not implemented`, `not claimed`, `blocked`, or `not applicable`.
4. Locate reusable code and its callers before creating files. Keep domain
   logic in `src/`; keep runners orchestration-only; never create a third
   notebook.
5. For archive intake, preserve originals, record paths/sizes/SHA-256, inspect
   only employer data, reconcile physical schemas, and update the canonical
   data dictionary.
6. For temporal features, separate frozen estimator/preprocessing from mutable
   `FeatureState`; predict equal-kickoff batches before any state update.
7. For experiments, use fixed temporal folds and the exact comparison set,
   assign a unique experiment ID, store config/seed/cutoff/runtime/artifact,
   and update `experiments/experiment_log.csv` only from inspected results.
   Run `python scripts/update_metrics_summary.py` after each registration.
8. Follow the planned ladder unless evidence justifies a deviation: E000
   baseline, E001-E002 priors/rolling, E003-E004 Poisson structure, E005
   Poisson GBDT, then event/NB/state/ensemble/external ablations.
9. Keep event mappings and preprocessing fold-local. Use neutral event-code
   names until semantics are demonstrated from employer data.
10. Run the smallest meaningful tests first, then the relevant temporal fold
    or clean notebook run. Record failures as evidence; do not rewrite the
    acceptance rule after seeing results.
11. For the final package, select only a registered candidate, execute the
    notebook in a clean process, validate the Parquet contract, record runtime
    and dependencies, and retain a network-free mandatory path.
12. Check imports, entrypoints, paths, docs links, experiment artifacts, and
    temporary files before completion. Update one canonical document per
    durable decision.

## Stop Rules

- Stop schema-dependent implementation if original employer files are absent
  or their temporal columns remain ambiguous.
- Stop before adding an experiment runner outside the canonical `scripts/`
  directory or duplicating reusable model/feature logic there.
- Stop before modifying the original employer notebook or data.
- Stop before using spring labels for selection, current-match events, future
  aggregates, global preprocessing, or refitting inside evaluation.
- Stop a research branch when its prerequisites, stable gain, runtime, or
  reproducibility contract are not met; record the status instead of forcing
  it into the final solution.
- Stop before adding a dependency, new agent, fourth notebook, or mandatory
  external service without explicit justification.
- Stop before claiming metrics, runtime, or readiness from documentation or
  uninspected artifacts.

## Output

- result and deliverable statuses;
- next concrete step and purpose, distinguishing authorized work from a
  recommendation;
- files changed and canonical knowledge updated;
- integration and artifact lifecycle checked;
- commands run and inspected evidence;
- validation level achieved;
- missing checks, blocker, and residual risk.
