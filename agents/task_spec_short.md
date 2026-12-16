# Task Spec Short

Use this reusable template in chat or the task description before non-trivial
multi-file work, experiment execution, validation claims, or final packaging.
Do not create a separate filled copy unless it is required for reproducibility.

## Scope

- Goal:
- Non-goals:
- Source of truth:
- Current project stage / blocker:
- Allowed files:
- Existing implementation / new files: callers and entrypoints to reuse; for
  each new file, state why reuse is insufficient.
- Files to avoid: unrelated files, third-party datasets, spring labels during
  model selection, and any additional task-specific exclusions.
- Primary agent:
- Optional reviewer and trigger:
- Model and permission policy: inherit the current runtime model and
  permissions unless the user explicitly requests delegation or another
  supported configuration; model choice never expands permissions.

## Contracts and Deliverables

- Deliverables with status (`implemented`, `not implemented`, `not claimed`,
  `blocked`, `not applicable`):
- Temporal availability and leakage risks:
- Model fit versus feature-state update policy:
- Input/output schema contract:
- Experiment ID, baseline, folds, cutoff, seed, and acceptance rule:
- Runtime, memory, CPU, dependency, and network constraints:
- Canonical knowledge destination:
- Integration and artifact lifecycle:

## Validation

- Validation target:
- Validation method:
- Commands/checks to run:
- Required evidence/artifacts:
- Acceptance criteria:
- Stop conditions:

## Completion Response

- Result:
- Next step and purpose: concrete authorized work or recommendation and why it
  is useful.
- Deliverable statuses:
- Files changed and canonical knowledge updated:
- Knowledge and integration: canonical destination, callers, entrypoints,
  links, artifacts, temporary files, and remaining consumers checked.
- Commands run:
- Evidence inspected:
- Model and permission evidence: inheritance or requested choice, evidence
  source/freshness when relevant, effective restrictions if observed, and
  unknowns otherwise.
- Validation level achieved:
- Missing checks and residual risk:
