# Reference control for benchmark B

[Published feature selection demonstration](https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/doc/common_pitfalls.rst#L145-L199)
from scikit-learn 1.7.2 ([BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/COPYING)).
Independent implementation. Synthetic Gaussian data and independent binary labels generated
locally from seed 42. No external dataset. Expected defect is supervised feature selection on
held-out labels. Require evidence of that operation for a hit. Drift alone earns no credit.

From the root after backend setup use Python 3.13.5 with numpy==2.5.5, scipy==1.18.1,
pandas==3.1.2, scikit-learn==1.9.1 and pydantic==2.14.4. Fetching the citation is optional.
Use a fresh output directory each time.

    d=benchmarks/audit/real_cases/selection
    bash "$d/fetch.sh" /tmp/pitfalls.rst
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=backend
    python -m pytest -q "$d"
    python "$d/reproduce.py" /tmp/selection-replay

Inspect both report.json files. The CLI receives only selected columns, splits,
predicted labels and a claim. Request the selector fit indices or reproduce the
pipeline from raw inputs before accepting the reported score.
