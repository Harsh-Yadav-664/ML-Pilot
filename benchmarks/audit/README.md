# Audit A · Can a reviewer trust the submitted score?

From the repository root with Python 3.13 and backend/requirements-dev.txt installed, run

    export PYTHONPATH=backend OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -m pytest -q benchmarks/audit/test_run.py
    python -m benchmarks.audit.run --quick
    python -m benchmarks.audit.run --output /tmp/audit-a.json

JSON includes per-case timing (audit only), claim, hashes, versions, checks, evidence,
unavailable reasons and reproduction snippets. No language model runs. The explicit
16-check panel excludes challenger, refitting and sensitive-group checks. This tests
the Python audit engine with access to the model. Predictions-only reviews have less evidence.

## Design

We adapt [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
by Alpaydin and Kaynak (UCI, CC BY 4.0), using scikit-learn's bundled subset
as public tabular covariates. Sample without replacement, take pixels 12–23 and
predict digit ≥5 for seeds ending in 0,1,5,6. Other seeds use a known logistic
response to two pixels. Added channel, four-row entity blocks, hourly cutoffs and
prior event counts are synthetic. The independent event_history predates every
cutoff despite sharing the label token. No inference about real writers or time trends.

Each seed pairs a logistic control with one intervention per fixture. Use the first
250 groups to fit and last 150 to evaluate. Only disposable negative examples break
protocol. Random time shuffles whole blocks, overlap copies 30 evaluation blocks into
training (also interleaves times), and pooled scaling uses both partitions. Future
record availability encodes outcome. Proxy flips labels with probability .04.
Threshold submits the best of 41 validation accuracies as if held out. It never
changes the deployed classifier. Other interventions copy the target, reverse scores
on channel a, reject unseen categories or compress probabilities toward .5.
No case estimates deployment performance. Multiple symptoms can have one cause.

## Scoring

Count one matching finding per case, any severity, with column attribution where
applicable. Threshold needs threshold evidence and encoder needs an unseen-category
failure. Unavailable checks earn no credit. Count any high/critical finding on
a control once, even where genuine subgroup weakness explains the alert.
That conservative reviewer workload measure is an upper bound on false alarms.
Inspect evidence before rejecting a score. Ask for a fresh, locked split and a
predeclared decision threshold when tuning history is unavailable.

The first complete quick panel (seed 100 per bug, 100–104 controls) detected 9/10
and flagged 2/5. CI locks these as the provisional floor and ceiling. Earlier
development on only the digit task flagged 5/5 controls and omitted adapter
feature metadata. Both tasks remain in the full panel (100–105 per bug, 100–129
controls). Seeds reuse observations and quick overlaps full. These are regression
checks, not independent trials or generalization estimates. Report counts and
between-seed variation instead of binomial confidence bounds.
