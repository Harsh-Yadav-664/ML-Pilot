# Test an approved repair on later cohorts

Use this Python workflow for binary 0/1 outcomes, numeric model inputs,
strictly ordered cohorts and disjoint groups. It trains a fresh candidate.
There is no upload, serialized model or deployment. The caller must establish
label maturity and point-in-time provenance before accepting the result.

From backend with the development requirements and GitHub CLI, run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    work=$(mktemp -d)
    gh api -H 'Accept: application/vnd.github.raw+json' \
      'repos/php-ai/php-ml-datasets/contents/datasets/bike-sharing-hour.csv?ref=5156d2bf5b59c5ad749ec55d75312740ea643ca9' > "$work/hour.csv"
    python -m scripts.bike_repair "$work/hour.csv" --history
    python -m scripts.bike_repair "$work/hour.csv" --history --approve

Review the proposed removal before the second command. The script verifies
SHA-256. Data adapted from Fanaee-T, [UCI Bike Sharing](https://doi.org/10.24432/C5W894),
CC BY 4.0. This historical mirror has calendar fields without exact dates.
Use source order, consecutive weekday runs as day groups, and month/year
for boundaries. Check transportability separately. Define busy as at least
200 rides in the hour. Casual rides contribute to this outcome, so are
unavailable at the decision point. No estimator sees casual or registered totals.

## Locked policy

Call ml.audit.repair_gate.locked_repair with training and validation frames,
a lazy final loader, target, ordered time, group and a complete before/after
input inventory. Empty approval gives a proposal. Only an exact set of approved
removals triggers fitting. The remaining data must clear timing, target copy,
overlap and pooled scaling checks. The candidate and simpler challenger see
identical training rows and features. Validation calibration is advisory.
The paired ROC AUC delta uses a percentile interval from 500 paired resamples
of validation groups. Require its lower bound ≥ 0 and candidate AUC ≥ the
predeclared floor. Failure leaves the final loader unopened. The passing
candidate stays frozen and is scored once. Keep a cohort ledger outside this
function. A new invocation cannot know whether another analyst used those rows.

## Historical results

Training used 2011, validation January–June 2012 and final July–December
2012. The first calendar-only attempt stopped at overlap because distinct
dates can have identical calendar predictors. Its final score is unavailable.
After observing this, we specified a second input set adding humidity,
temperature and wind speed from 24 earlier observations, dropping the first
24 rows. This assumes earlier measurements were delivered by decision time.
Each prediction may use prior observations but never subsequent ones.
The file is read as one table. Final labels are constructed only at the gate.

| Model | Validation AUC | Fit s | Validation batch s | CPU s |
|---|---:|---:|---:|---:|
| Standardized logistic | .78195 | .101 | .009 | .110 |
| Histogram boosting | .95212 | .332 | .044 | .376 |

The paired 95% interval for improvement was [.1561, .1847]. Day resampling
assumes independent days and may understate serial dependence. The .70 floor
passed. Frozen final ROC AUC was .95115. These are single-host observations
with scikit-learn 1.9.1. The final cohort was unused during comparison.
No claim of improvement over the invalid original model or of future performance.
