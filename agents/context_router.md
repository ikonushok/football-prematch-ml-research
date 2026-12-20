# Context Router

Goal: choose the smallest useful project context, one primary workflow, at most
one triggered reviewer, and a validation path.

## Inputs

Always inspect the user request and `AGENTS.md`. Then use only the relevant row
below. Do not load all literature reviews or third-party repositories by
default. Role files route work; they do not authorize subagent creation.

## Task Modes

- `inspect`: understand current files, data availability, or status;
- `plan`: define scoped work without changing implementation;
- `patch`: edit code, tests, configs, notebooks, or documentation;
- `experiment`: run and register a temporal evaluation;
- `docs-sync`: align maintained documentation with observed evidence;
- `validation`: judge evidence for a claim;
- `submission`: package and clean-run the final notebook and output.

## Routing

| Trigger | Primary context | Primary | Reviewer | Validation |
|---|---|---|---|---|
| Task/requirements/status analysis | `docs/test_assignment.md`, `README.md`, `docs/roadmap.md`, `docs/project_audit.md` | `agents/prematch_workflow.md` | none | static consistency, L0 |
| Employer archive intake or schema audit | original employer files, `docs/data_dictionary.md`, `docs/source_inventory.md` | `agents/prematch_workflow.md` | `agents/temporal_leakage_reviewer.md` | hashes, schema checks, field availability |
| Baseline reproduction | `notebooks/take_home.ipynb`, original README, `docs/validation_protocol.md`, E000 row | `agents/prematch_workflow.md` | `agents/validation_reviewer.md` | clean run, metrics, runtime, artifact |
| Feature, join, preprocessing, event, split, or state change | relevant `src/`, `tests/`, config, `docs/leakage_audit.md` | `agents/prematch_workflow.md` | `agents/temporal_leakage_reviewer.md` | targeted tests plus leakage invariants |
| Model or experiment | relevant `src/`, runner, config, `literature/research_hypotheses.md`, experiment row | `agents/prematch_workflow.md` | `agents/validation_reviewer.md` | same folds, registered evidence, runtime |
| Documentation-only synchronization | changed implementation/evidence and the canonical document | `agents/prematch_workflow.md` | none unless a validation claim changes | links and factual consistency |
| Final notebook or prediction artifact | best experiment evidence, output contract, relevant modules/tests | `agents/prematch_workflow.md` | `agents/validation_reviewer.md` | clean top-to-bottom run and output checks |
| Claim that work passed or is ready | command output, artifacts, logs, changed files | `agents/validation_reviewer.md` | none | assign L0-L5; no inferred passes |

## Files to Avoid by Default

- `literature/reference_repositories/**/data/**` and all third-party datasets;
- all individual literature reviews when one consolidated source is enough;
- `data/spring/` during model selection;
- `notebooks/final_solution_v2.ipynb` before a best experiment is selected;
- `.git/`, unless the user explicitly requests Git work.

## Output

Return:

- task mode and immediate action;
- source-of-truth files to inspect;
- files to avoid and forbidden changes;
- primary role and optional reviewer;
- deliverables and contracts at risk;
- target validation level and exact checks;
- blocker or next step with its purpose.
