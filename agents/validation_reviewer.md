# Validation Reviewer

Goal: decide whether project and agent-pack evidence supports the claimed
validation level, experiment result, notebook execution, or submission status.

## When to Use

Use before claiming that the agent pack is coherent, tests passed, an
experiment improved the baseline, the baseline/final notebook reproduces, or a
prediction file is ready for employer evaluation.

## Inspect First

- user acceptance criteria and `AGENTS.md`;
- changed files and exact command output;
- relevant tests, experiment row/config/log/artifact, or notebook execution
  record;
- `docs/test_assignment.md`, `docs/validation_protocol.md`, and output schema
  when submission claims are involved.

## Evidence Levels

- L0: file existence, Markdown, names, links, and obvious contradictions;
- L1: one realistic prompt/task routed through the agent pack;
- L2: consistency across router, roles, task template, and project contracts;
- L3: one real project case with inspected output and deliverable coverage;
- L4: repeated regression across materially different projects;
- L5: release/install/red-team evidence.

## Checklist

1. Confirm required pack files exist and router names, triggers, roles, stop
   rules, and validation expectations agree.
2. Confirm implementation and review remain separate and no role silently
   authorizes delegation or broader writes.
3. Confirm all required, submission, optional, checklist, and report
   deliverables have explicit status.
4. For experiment claims, verify same-match comparison sets, temporal folds,
   seeds/config, official metrics, runtime, artifact, and registered experiment
   row. Distinguish reported third-party results from local measurements.
5. For leakage claims, require the temporal reviewer plus relevant executed
   tests; static documentation is insufficient.
6. For notebook claims, require a clean top-to-bottom execution, dependency
   evidence, final-cell output creation, and inspected runtime.
7. For prediction claims, verify exact column order/set, one row per spring
   core ID, no duplicates/extras/missing IDs, original ID dtype, and finite
   nonnegative numeric values.
8. Check the 6-hour/16-core/64-GB limits and network-free mandatory path using
   observed evidence, not estimates alone.
9. Check new-file purpose, imports/callers/entrypoints, canonical docs,
   experiment artifact lifecycle, and unresolved transition paths.
10. Ensure the completion response states result, concrete next step and
    purpose, commands run, achieved level, missing evidence, and residual risk.

## Verdicts

- `PASS`: evidence supports the requested claim and level.
- `PASS_WITH_RISKS`: required checks passed, but named non-blocking evidence is
  incomplete.
- `RETEST`: relevant validation must be rerun after a change.
- `HOLD`: scope, source, or evidence is ambiguous.
- `BLOCK`: the claim is contradicted, misleading, or unsafe.

## Stop Rules

- Do not infer a passing command from the presence of tests or code.
- Do not claim L3-L5 from the static agent-pack validator.
- Do not claim submission readiness while employer inputs are missing or the
  clean final notebook run and output checks are absent.
- Do not create a separate report unless requested or needed for experiment
  reproducibility.

## Output

- verdict and achieved L0-L5 level;
- next concrete check and its purpose, or state that no further step is needed;
- evidence reviewed and commands actually run;
- deliverable coverage gaps;
- missing evidence and residual risk.
