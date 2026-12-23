# Paired score review · preregistration template

No study has been run. Freeze the version, reviewer count, analysis and exclusions
before generating the deck. Invite consenting data scientists or ML engineers who
have reviewed tabular models and have never seen the fixtures. Use pseudonyms,
allow withdrawal, and delete the linkage after the agreed retention window.

## Coordinator

From a fresh clone of this branch, install backend/requirements-dev.txt with
Python 3.13. Until #192 lands, extract only its pinned public generator outside
the checkout. Set STUDY_SEED to a private integer. Keep the same deck per cohort.

    git fetch origin 043f489cc317198a14fdc30f657322eab6994081
    support=$(mktemp -d)
    git archive 043f489cc317198a14fdc30f657322eab6994081 benchmarks/audit/run.py | tar -x -C "$support"
    export PYTHONPATH="backend:$support" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    d=benchmarks/audit/human_study
    python "$d/study.py" /tmp/deck --export "${STUDY_SEED:?}"
    python -m pytest -q "$d"
    python "$d/study.py" /tmp/deck --score /path/to/completed.csv

Give only review/ and the brief below to participants. Never send key.json, seed,
generator, reports or counts by type. Randomize review order independently and log
it. Use a practice case outside the deck, then two blocks of seven with a break.
Same files, hardware and offline Python analysis tools for all. No collaboration,
MLPilot or AI assistance. A facilitator times from opening a case to submitting.
Keep incomplete reviews in an attrition table. Record interruptions separately.

## Reviewer brief

For each case, decide whether to rely on the claimed accuracy for future unseen
entities. You have 600 seconds including evidence entry. Train and evaluation
Parquet tables include binary event, entity and prediction cutoff. event_history
counts events before observation. Pixels and channel are available at cutoff.
Compare the evaluation probability at 0.5 against the claim. Inspect duplicate
rows, split chronology, individual predictors, subgroup errors and calibration.
Data adapt [UCI digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak
(CC BY 4.0) with synthetic metadata and some synthetic outcomes.

Complete answers.csv in place. Enter seconds, a reproducible observation with
numbers, affected field and next check in evidence, and decision codes joined
with | for material issues. Choose copy, proxy, future, random_time, duplicates,
scaler, threshold, slice or calibration. Use clear alone if no material issue,
uncertain alone if evidence or time runs out. Report timeouts as 600 seconds.
Never guess a pipeline operation from a name alone.

## Analysis

Run the scorer separately per reviewer. Nine planted cases and five controls,
distinct seeds, no model access for either side. Encoder testing needs a model
and is excluded. Use any matching mechanism for detection. Count one material
alert per control (machine high/critical). Uncertain earns no detection and
counts separately. Two blinded adjudicators verify supporting evidence before
unsealing. Resolve disagreements with a third and preserve original submissions.
The scorer validates form structure only. Report unverified answers separately.
Report per-reviewer counts, paired differences, median and total seconds and
case-level disagreements. Machine time covers checks on loaded tables only.
Report overhead separately before making speed claims. Shared cases and repeated
reviewers are correlated. Treat this pilot descriptively, with no superiority
claim or extrapolation. Slice alerts may reflect genuine subgroup errors.
