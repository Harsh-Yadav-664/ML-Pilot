"""Robustness, calibration and drift (#188)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ml.audit import AuditInput, run_audit
from ml.audit.adapters import from_model


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    plan = rng.choice(["a", "b", "c"], size=n)
    p = 1 / (1 + np.exp(-(2 * x + (plan == "a"))))
    return pd.DataFrame(
        {"x": x, "z": rng.normal(size=n), "plan": plan, "y": (rng.random(n) < p).astype(int)}
    )


def _run(inp, check):
    return run_audit(inp, [check], seed=0).findings[0]


def test_a_model_that_crashes_on_an_unseen_category_is_reported():
    df = _frame()
    train = pd.get_dummies(df[["x", "z", "plan"]], columns=["plan"])
    cols = list(train.columns)

    class OneHot:
        feature_columns = ("x", "z", "plan")
        has_proba = False

        def __init__(self):
            self.m = LogisticRegression().fit(train.astype(float), df["y"])

        def _x(self, X):
            d = pd.get_dummies(X[["x", "z", "plan"]], columns=["plan"]).reindex(columns=cols)
            if d.isna().any().any():
                raise ValueError("unexpected category or missing value")
            return d.astype(float)

        def predict(self, X):
            return self.m.predict(self._x(X))

    inp = AuditInput(data=df, target="y", model=OneHot())
    f = _run(inp, "robustness.perturbation")
    assert f.status == "found" and f.severity == "medium"
    tests = {t["test"]: t for t in f.evidence["tests"]}
    assert "failure" in tests["unseen_category"]
    assert "unexpected category" in tests["unseen_category"]["failure"]


def test_a_plain_model_that_cannot_take_missing_values_is_reported():
    df = _frame()
    m = LogisticRegression().fit(df[["x", "z"]], df["y"])
    f = _run(from_model(df, "y", m, feature_columns=["x", "z"]), "robustness.perturbation")
    assert f.status == "found" and "missing_values" in f.title


def test_a_model_with_an_imputer_is_clear_under_perturbation():
    df = _frame(2000)
    m = make_pipeline(SimpleImputer(), LogisticRegression()).fit(df[["x", "z"]], df["y"])
    f = _run(from_model(df, "y", m, feature_columns=["x", "z"]), "robustness.perturbation")
    assert f.status == "clear", f.explanation


def test_overconfident_model_is_flagged_and_calibrated_one_is_clear():
    df = _frame(3000)
    true_p = 1 / (1 + np.exp(-(2 * df["x"] + (df["plan"] == "a"))))
    over = AuditInput(
        data=df[["x", "plan", "y"]],
        target="y",
        predictions=pd.Series(np.where(true_p > 0.5, 0.99, 0.01)),
    )
    f = _run(over, "robustness.calibration")
    assert f.status == "found" and f.severity in ("medium", "high")
    assert len(f.evidence["reliability"]) == 10
    ok = AuditInput(
        data=df[["x", "plan", "y"]], target="y", predictions=pd.Series(true_p.to_numpy())
    )
    assert _run(ok, "robustness.calibration").status == "clear"


def test_drift_flags_a_shifted_feature_and_needs_training_rows():
    train, test = _frame(800, 0), _frame(800, 1)
    test["x"] = test["x"] + 3
    f = _run(AuditInput(data=test, target="y", train=train), "robustness.drift")
    assert f.status == "found" and f.column == "x" and f.severity == "high"
    same = _run(AuditInput(data=_frame(800, 1), target="y", train=train), "robustness.drift")
    assert same.status == "clear"
    na = _run(AuditInput(data=test, target="y"), "robustness.drift")
    assert na.status == "not_available"


def test_probabilities_that_turn_into_nan_are_reported():
    df = _frame()

    class NanScore:
        feature_columns = ("x", "z", "plan")
        has_proba = True
        classes_ = np.array([0, 1])

        def predict(self, X):
            return (X["x"] > 0).astype(int).to_numpy()

        def predict_proba(self, X):
            p = np.where(X["plan"].isin(df["plan"].unique()), 0.6, np.nan)
            return np.column_stack([1 - p, p])

    found = _run(AuditInput(data=df, target="y", model=NanScore()), "robustness.perturbation")
    assert found.status == "found"
    assert "NaN" in str(found.evidence)


def test_whole_number_columns_do_not_break_the_audit():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.integers(18, 90, 300), "visits": rng.integers(0, 90, 300)})
    y = (df["age"] + rng.normal(0, 20, 300) > 54).astype(int)
    inp = from_model(df.assign(y=y), "y", LogisticRegression().fit(df, y))
    assert _run(inp, "robustness.perturbation").status in ("found", "clear")
