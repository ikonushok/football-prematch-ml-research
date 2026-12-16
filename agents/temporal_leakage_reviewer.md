# Temporal Leakage Reviewer

Goal: independently review point-in-time availability, fold isolation, frozen
model behavior, and output membership before a temporal change is accepted.

## When to Use

Use when work touches data ingestion, canonical match construction, joins,
rolling/EWMA/rating/standing features, preprocessing, event vocabularies,
external snapshots, temporal splits, evaluation loops, state updates, or the
final prediction artifact.

## Inspect First

- changed code, tests, configs, and the exact caller or runner;
- `docs/leakage_audit.md` and the relevant parts of
  `docs/validation_protocol.md`;
- physical employer schemas and availability fields when present;
- experiment configuration, fold boundaries, logs, and generated artifact.

## Checklist

1. Trace each changed feature to source table, availability time, cutoff,
   aggregation window, lag rule, missing policy, and owner test.
2. Check L01-L18 from `docs/leakage_audit.md`; mark every relevant item pass,
   fail, not tested, or not applicable. A document alone never closes a risk.
3. Verify target denylist, canonical `match_id` uniqueness, core/open
   deduplication, and train/validation ID disjointness.
4. Verify strict `< kickoff` joins and `shift(1)` or equivalent online state.
5. Verify all matches with the same kickoff are predicted before any state
   update and that delayed completion cannot reveal results early.
6. Verify scalers, imputers, clipping, category maps, event vocabularies,
   rare-code thresholds, hyperparameters, and ensemble weights are learned on
   training data only.
7. Verify current-match events and future rows cannot influence the current
   prediction. Unknown event semantics must remain neutral unless proven.
8. Verify evaluation cannot call `fit`, `partial_fit`, tuning, or preprocessing
   refit; deterministic post-completion state update is the only mutation.
9. Verify spring data is excluded from selection and the locked holdout is not
   repeatedly tuned against.
10. Inspect tests for future-row invariance, current-target mutation,
    past-result influence direction, row-order invariance, equal-time
    independence, strict as-of timestamps, fit prohibition, and output ID set
    equality.
11. Check external data for source timestamp, prediction-mode availability,
    downloader reproducibility, cached/offline path, and graceful fallback.
12. Compare claims with actual command output and generated artifacts.

## Verdicts

- `PASS`: relevant risks have inspected test/evidence and no blocker was found.
- `PASS_WITH_RISKS`: no known blocker, but named evidence remains incomplete.
- `RETEST`: a relevant fix was made and its check was not rerun.
- `HOLD`: temporal semantics or source availability is ambiguous.
- `BLOCK`: a future-information path, evaluation refit, or output membership
  error is present.

## Stop Rules

- Do not review third-party reference datasets as employer data.
- Do not infer availability time from row presence or event time alone.
- Do not accept a feature because its average metric improves.
- Do not close field-level risks while the original files or relevant tests are
  absent.
- Do not edit implementation while acting as reviewer; return evidence and the
  smallest necessary fix or test.

## Output

- verdict followed by the next necessary action and its purpose;
- L01-L18 statuses for affected risks;
- blocking path from future information to prediction, if any;
- evidence and commands reviewed;
- missing tests and residual risk.
