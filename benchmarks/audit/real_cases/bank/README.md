# Would this score hold before the phone rings?

Five public project analyses use one historical dataset to quantify the same
post-contact information leak. They deliberately compare availability scenarios.
This is a reproduction of their documented comparisons, not an allegation of
misconduct, five independent datasets or a peer-reviewed replication series.
Each linked snapshot below has MIT code. Implementations here are independent.
Do not execute remote source code.

| Source and pinned analysis | Model | Holdout |
|---|---|---|
| [aghasalim](aghasalim/) | Logistic | Last 20% |
| [weztcy](weztcy/) | Histogram gradient boosting | Last 20% |
| [tahamohmadf19-dev](tahamohmadf19-dev/) | Logistic | Stratified |
| [diskaver-it](diskaver-it/) | Logistic with elapsed-time encoding | Stratified |
| [Jessi-Liu](Jessi-Liu/) | XGBoost | Stratified |

All cases share [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
by Moro, Cortez and Rita ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Use the 45,211-contact bank-full.csv via the pinned public mirror in fetch.sh.
Adaptations include binary outcome encoding and the listed transformations.
Keep derived data and reports local. Only aggregate scores belong in the repository.

## Reproduce

At repository root install backend/requirements-dev.txt. Recorded versions:
Python 3.13.5, scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1,
XGBoost 3.4.1, PyArrow 26.0.1 and Pydantic 2.14.4. The GitHub CLI fetches
only the data. Use the same backend as the recorded run (5fa64be).

    set -eu
    d=benchmarks/audit/real_cases/bank
    work=$(mktemp -d)
    export PYTHONPATH=backend OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    bash "$d/fetch.sh" "$work/bank.csv"
    python -m pytest -q "$d"
    for case in aghasalim weztcy tahamohmadf19-dev diskaver-it Jessi-Liu; do
        python "$d/replay.py" "$case" "$work/bank.csv" "$work/out"
    done
    python "$d/summary.py" "$work/out"

Outputs under each case and variant include train/evaluation Parquet, JSON
audit, CLI log and metrics. Audit receives only the submitted feature table,
labels, probabilities and recomputed ROC AUC. No feature timestamps or model
object. Inspect any leakage finding on duration before calling a hit. A subgroup
or drift alert does not demonstrate post-call availability. A negative control
removes duration before training. It cannot establish absence of other leaks.

Run the comparison only as historical analysis. Stratified splits mix dates
and cannot support forward performance claims. Both chronological splits use
row order, not reconstructed timestamps. Neither design establishes independent
clients. Never use these paired test scores for selecting a model. For a live
decision, obtain field availability records, freeze the pre-contact pipeline
and evaluate once on an untouched later cohort.
