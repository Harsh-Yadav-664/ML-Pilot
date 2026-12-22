# Does the subgroup gap repeat?

Run at repository root with the same environment as [audit A](README.md).
Save the original panel at 043f489 and compare by (kind, seed, data hashes).

    export PYTHONPATH=backend OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m benchmarks.audit.run --output /tmp/panel.json
    python -m benchmarks.audit.replication
    python -m benchmarks.audit.holdout

## Decision rule

All existing screen findings remain visible with their original severity in
screen_severity. To keep high severity a subgroup must also pass replication.
Form the same covariate bins without inspecting errors. Rank all eligible
masks using discovery losses alone and freeze the ten smallest one-sided
p-values. On disjoint outcomes require a Bonferroni-adjusted p ≤ .05, positive
lower limit for the unadjusted 95% gap interval and at least 1.25× outside
loss. Full-screen intervals remain selection-biased. This is internal replication,
not a second dataset. Repeating the search under other splits invalidates the
error budget.

Use the later half by time, keeping ties together. Exclude entities seen
earlier and take one observation per new entity. Otherwise split by entity
or row with seed zero. Unknown entity/time or inadequate support prevents
confirmation. Serial dependence, unseen grouping or owner tuning can still
invalidate independence. Welch retains the screen size floor per partition.
For classification retain the original 30 per side on the full screen, then
use exact Fisher with at least two per side within each partition.

## External tasks

Scikit-learn 1.9.1 bundles [Wine](https://doi.org/10.24432/C5PC7J)
(Aeberhard and Forina) and [Breast Cancer Wisconsin Diagnostic](https://doi.org/10.24432/C5DW2B)
(Wolberg et al.), UCI CC BY 4.0. Array digests are checked in replication.py.
These static tasks have no verified clock or group identifiers. Fit a scaled
logistic model on half, predict the rest and compare with a synthetic device
that rotates class predictions on one channel. No health use.

At 9e28df9 a 30-per-side requirement on each half kept all ten planted
findings but downgraded every Wine case (89 evaluation rows). The sparse
exact rule was introduced after seeing seeds 800–804. Seeds 1600–1604
were then run separately. Same source rows recur, so these are sensitivity
checks with dependent estimates. Do not interpret alert counts as field precision.

| Seeds | Cases | Screen high | Confirmed high | Median seconds per audit |
|---|---|---:|---:|---:|
| 800–804 | Wine controls / planted | 0 / 5 | 0 / 5 | .074 |
| 800–804 | Wisconsin controls / planted | 1 / 5 | 1 / 5 | .130 |
| 1600–1604 | Wine controls / planted | 0 / 5 | 0 / 5 | .074 |
| 1600–1604 | Wisconsin controls / planted | 1 / 5 | 0 / 5 | .131 |

## Independent check on original severe controls

For each digit seed, freeze the original filters and apply them to the 197
unused images with newly simulated metadata. Of 33 original high alerts,
31 filters split the new rows. Error was higher inside 26. Six passed
one-sided Fisher at .05/33. Two of the three internally confirmed alerts
passed this stricter external test. Four other externally supported gaps
were downgraded. Therefore a downgrade must still prompt review, especially
on small cohorts. This does not establish which unsupported alerts were false.

## Paired panel results

All 90 input hashes matched. On this host the original and revised runs
both detected 54/60 interventions (threshold 1/6, failing slice 5/6,
others 6/6). Severe control alerts fell from 12/30 to 3/30.
Among matched planted channel findings high severity fell from 3 to 2.
Median seconds per case were .811 and .704 under variable concurrent load.
No speed claim. No provider cost. All six pooled scaling cases were visible
from standardized columns. Arbitrary preprocessing and threshold search
remain unobservable without fit and selection logs.
