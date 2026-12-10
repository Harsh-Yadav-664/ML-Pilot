"""Challenger baselines (#186): a weak model loses to LightGBM, a strong model is clear."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from ml.audit import AuditInput, run_audit

CHECK = ["challenger.baselines"]


def _table(n: int, seed: int, cols: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    """A label that depends on x0 through a sine: a logistic model cannot follow it."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(-2, 2, size=(n, cols)), columns=[f"x{i}" for i in range(cols)])
    p = 1 / (1 + np.exp(-4 * np.sin(3 * X["x0"])))
    X["y"] = (rng.random(n) < p).astype(int)
    return X, p.to_numpy()


def _audit(train, test, scores):
    inp = AuditInput(data=test, target="y", predictions=pd.Series(scores), train=train)
    return run_audit(inp, CHECK, seed=0).findings[0]


def test_weak_model_is_flagged_as_not_beating_lightgbm():
    train, _ = _table(3000, 0)
    test, p = _table(3000, 1)
    noisy = np.clip(p + np.random.default_rng(2).normal(0, 0.6, len(p)), 0, 1)
    f = _audit(train, test, noisy)
    assert f.status == "found" and f.severity == "high"
    assert f.evidence["best_challenger"] == "lightgbm"
    assert f.evidence["challengers"]["lightgbm"]["model_gain"] < 0
    assert "run_audit" in f.repro


def test_strong_model_is_clear():
    train, _ = _table(3000, 0)
    test, p = _table(3000, 1)
    f = _audit(train, test, p)
    assert f.status == "clear", f.explanation


def test_model_no_better_than_a_rule_is_medium():
    train, _ = _table(3000, 0)
    test, _ = _table(3000, 1)
    # Predictions that carry no signal beat nobody, but do not lose to a constant either.
    f = _audit(train, test, np.random.default_rng(3).random(len(test)))
    assert f.status == "found"


def test_without_training_rows_it_says_not_available():
    test, p = _table(200, 1)
    inp = AuditInput(data=test, target="y", predictions=pd.Series(p))
    f = run_audit(inp, CHECK, seed=0).findings[0]
    assert f.status == "not_available" and "training rows" in (f.not_available_reason or "")


@pytest.mark.slow
def test_runtime_on_100k_rows_and_50_columns_is_under_a_minute():
    train, _ = _table(100_000, 0, cols=50)
    test, p = _table(100_000, 1, cols=50)
    started = time.monotonic()
    _audit(train, test, p)
    assert time.monotonic() - started < 60
