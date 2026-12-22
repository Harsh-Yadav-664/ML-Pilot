"""Compare the fast path with explicit paired row resampling."""

import numpy as np
import pandas as pd
import pytest

from ml.audit.checks.challenger import RESAMPLES, _gain_interval
from ml.audit.checks.evaluation import CONFIDENCE, Preds, Task, metric_for, value


@pytest.mark.parametrize("rare", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_paired_roc_matches_explicit_seeded_draws(rare, tied):
    gen = np.random.default_rng(110)
    y = np.where(np.arange(100) < (1 if rare else 42), "yes", "no")
    scores = gen.random((2, len(y)))
    if tied:
        scores[0] = np.round(scores[0], 1)
        scores[1] = 0.5
    a, b = (Preds(None, s) for s in scores)
    task = Task.of(pd.Series(y))
    metric = metric_for("auc")
    assert metric is not None
    point = value(metric, y, a, task) - value(metric, y, b, task)
    rng = np.random.default_rng(87)
    deltas = []
    for _ in range(RESAMPLES):
        rows = rng.integers(0, len(y), size=len(y))
        if np.unique(y[rows]).size < 2:
            continue
        deltas.append(
            value(metric, y[rows], a.take(rows), task, fast=True)
            - value(metric, y[rows], b.take(rows), task, fast=True)
        )
    tail = (1 - CONFIDENCE) / 2 * 100
    expected = (point, *np.percentile(deltas, [tail, 100 - tail]))
    assert _gain_interval(metric, y, a, b, task, 87) == expected
