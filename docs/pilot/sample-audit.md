> Public demonstration · Benchmark A, proxy, seed 102. No client data. See [review guide](audit.md) before interpreting the score.

# Model audit report

target event · 600 rows · report schema v1

## Summary

Verdict: issues found. No critical problem was proven, but the findings below weaken the reported performance.

| Severity | Findings |
| --- | --- |
| critical | 0 |
| high | 1 |
| medium | 1 |
| low | 0 |
| info | 0 |

| Metric | Claimed by the owner | Honest re-evaluation | Difference |
| --- | --- | --- | --- |
| accuracy | 0.960 | 0.960 | +0.000 |

The claimed value is the owner's number, shown to be checked, not as evidence.

## 1. HIGH: One feature alone predicts the target: 'signal'

'signal' alone predicts 'event' with roc_auc 0.971. Real signals rarely do; check it is not derived from the outcome. Re-scored without it, the other columns reach 0.5791 roc_auc (all columns: 0.9761).

Column: signal

| Evidence | Value |
| --- | --- |
| metric | roc_auc |
| score | 0.9709 |
| folds | 3 |
| model | decision tree, depth 3 |
| rows | 1000 |
| category | L2 |
| leakage_severity | warn |
| table | train |
| score_with | 0.9761 |
| score_without | 0.5791 |
| score_drop | 0.3970 |

Impact: On its own this column scores 0.971 roc_auc in a depth-3 tree. A single column that predicts this well usually carries the answer itself, which inflates the score.

Reproduce it on your data:

```python
# df: your train table as a pandas DataFrame
from ml.validation.leakage import Context, IdColumnCheck, SingleFeatureCheck
ctx = Context(seed=102)
IdColumnCheck().run(df, 'event', ctx)  # row IDs first, as scan() does
found = [f for f in SingleFeatureCheck().run(df, 'event', ctx) if f.column == 'signal']
assert found, 'not reproduced'
print(found[0].explanation, found[0].evidence)
```

Suggested fix: Find out how the column is made. If it uses the outcome or later data, remove or rebuild it, then re-evaluate.

## 2. MEDIUM: Column name points at the outcome: 'event_history'

'event_history' names 'event', which suggests it is only known after the outcome. Confirm it is available at prediction time.

Column: event_history

| Evidence | Value |
| --- | --- |
| tokens[0] | event |
| tokens[1] | history |
| matched[0] | event |
| category | L2 |
| leakage_severity | warn |
| table | train |

Impact: The column name suggests it is recorded after the outcome. If so, it is not available when the model must predict.

Reproduce it on your data:

```python
# df: your train table as a pandas DataFrame
from ml.validation.leakage import Context, IdColumnCheck, NameTokenCheck
ctx = Context(seed=102)
IdColumnCheck().run(df, 'event', ctx)  # row IDs first, as scan() does
found = [f for f in NameTokenCheck().run(df, 'event', ctx) if f.column == 'event_history']
assert found, 'not reproduced'
print(found[0].explanation, found[0].evidence)
```

Suggested fix: Check when the column is recorded. If it is known only after the outcome, remove it.

## Checks that found nothing

- Copy of the target among the features (leakage.target_copy)
- Feature recorded after the outcome (leakage.post_outcome_features)
- Evaluation rows interleaved in time with training rows (leakage.random_split_time_order)
- Evaluation rows also in the training rows (leakage.train_test_overlap)
- Scaler fitted on train and test together (leakage.preprocessing_fit_on_all)
- Metric misuse (evaluation.metric_misuse)
- Groups where the model fails (slices.discovery)
- Robustness to noise, missing values, unseen categories and extreme values (robustness.perturbation)
- Are the predicted probabilities calibrated? (robustness.calibration)
- Scaled on the whole file (leakage.global_normalisation)
- Duplicated rows (leakage.duplicate_rows)
- Row identifier among the features (leakage.id_column)
- Claimed metric recomputed on the evaluation rows: claim confirmed (evaluation.claimed_metric)
- Has the data drifted since training? (robustness.drift)

## What we did not check

Every selected check ran.

## How to reproduce this audit

Seed 102. The same data, checks and library versions give the same findings.

| Item | Value |
| --- | --- |
| data hash data | aad8f40e78944ab168089efbad294369282d129936a92500035a760e1af2ded3 |
| data hash train | 81875be7208c1a7f77ef287ba4d45b649b68fe96add6314c53ca938ee95d5c30 |
| data hash predictions | aef4a5040d7a262c793bfb0b2ff3579cd41e26f0f58cd078f7b4c7c600056edc |
| check leakage.target_copy | 1 |
| check leakage.single_feature_predictiveness | 2 |
| check leakage.post_outcome_features | 1 |
| check leakage.random_split_time_order | 1 |
| check leakage.train_test_overlap | 1 |
| check leakage.preprocessing_fit_on_all | 1 |
| check evaluation.metric_misuse | 1 |
| check slices.discovery | 1 |
| check robustness.perturbation | 1 |
| check robustness.calibration | 1 |
| check leakage.name_tokens | 1 |
| check leakage.global_normalisation | 1 |
| check leakage.duplicate_rows | 1 |
| check leakage.id_column | 1 |
| check evaluation.claimed_metric | 1 |
| check robustness.drift | 1 |
| library python | 3.13.5 |
| library mlpilot | 0.1.0 |
| library numpy | 2.5.5 |
| library pandas | 3.1.2 |
| library scikit-learn | 1.9.1 |
| library pydantic | 2.14.4 |
| LLM | none used |
