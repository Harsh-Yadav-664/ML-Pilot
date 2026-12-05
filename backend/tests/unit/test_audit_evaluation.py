"""Honest re-evaluation (#185): the claimed metric is recomputed, never trusted."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ml.audit import AuditInput, ClaimedMetric, run_audit
from ml.audit.adapters import from_model, from_predictions
from ml.audit.checks.evaluation import (
    METRICS,
    RESAMPLES,
    Preds,
    Task,
    bootstrap,
    metric_for,
)
from ml.reports.audit import build_audit_report

EVAL = ["evaluation.honest_split", "evaluation.claimed_metric", "evaluation.metric_misuse"]


def _seasonal(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Time-ordered rows whose label follows a 150-day cycle. A model on the day number can
    interpolate between neighbouring days (random split) but not see the future (time split)."""
    rng = np.random.default_rng(seed)
    day = np.arange(n)
    p = 1 / (1 + np.exp(-4 * np.sin(2 * np.pi * day / 150)))
    return pd.DataFrame(
        {
            "date": pd.Timestamp("2022-01-01") + pd.to_timedelta(day, unit="D"),
            "day": day,
            "noise": rng.normal(size=n),
            "churn": (rng.random(n) < p).astype(int),
        }
    )


def _stationary(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    p = 1 / (1 + np.exp(-(1.5 * x1 - x2)))
    return pd.DataFrame(
        {
            "date": pd.Timestamp("2022-01-01") + pd.to_timedelta(np.arange(n), unit="h"),
            "x1": x1,
            "x2": x2,
            "churn": (rng.random(n) < p).astype(int),
        }
    )


def _by_id(run, check_id):
    return [f for f in run.findings if f.check_id == check_id]


def test_random_split_on_time_ordered_data_is_caught_as_high():
    df = _seasonal()
    train, test = train_test_split(df, test_size=0.3, random_state=0)  # the owner's mistake
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=0)
    model.fit(train[["day", "noise"]], train["churn"])
    claimed = roc_auc_score(test["churn"], model.predict_proba(test[["day", "noise"]])[:, 1])
    assert claimed > 0.8  # the number the owner would report

    inp = from_model(
        test,
        "churn",
        model,
        feature_columns=["day", "noise"],
        train=train,
        time_column="date",
        claimed_metric=ClaimedMetric(name="AUC", value=claimed, split="random 70/30"),
    )
    run = run_audit(inp, EVAL, seed=7)
    (honest,) = _by_id(run, "evaluation.honest_split")
    assert honest.status == "found" and honest.severity in ("high", "critical")
    ev = honest.evidence
    assert ev["split"] == "time" and ev["computed_as"] == "roc_auc" and ev["metric"] == "AUC"
    assert ev["original_value"] == pytest.approx(claimed)
    assert ev["ci_high"] < claimed  # significantly lower: the claim is outside the interval
    assert ev["honest_value"] < claimed - 0.2
    assert ev["bootstrap_method"] == "moving_blocks_by_time"
    assert ev["bootstrap_seed"] == run.seed == 7
    # recomputing on the owner's own (random) test rows reproduces the claim: the split is wrong,
    # not the arithmetic
    (recomputed,) = _by_id(run, "evaluation.claimed_metric")
    assert recomputed.status == "clear"

    exec(  # noqa: S102  (the repro reproduces the finding)
        honest.repro, {"df": test, "model": inp.model, "train_df": train}
    )
    report = build_audit_report(run).doc
    assert report.honest_metric is not None
    assert report.honest_metric.source_check == "evaluation.honest_split"
    assert report.honest_metric.value == pytest.approx(ev["honest_value"])


def test_correctly_evaluated_claim_is_confirmed_with_its_interval():
    df = _stationary()
    train, test = df.iloc[:1400], df.iloc[1400:]  # trained on the past, tested on the future
    model = LogisticRegression().fit(train[["x1", "x2"]], train["churn"])
    claimed = roc_auc_score(test["churn"], model.predict_proba(test[["x1", "x2"]])[:, 1])
    inp = from_model(
        test,
        "churn",
        model,
        feature_columns=["x1", "x2"],
        train=train,
        time_column="date",
        claimed_metric=ClaimedMetric(name="roc_auc", value=claimed),
    )
    run = run_audit(inp, EVAL, seed=0)
    by_id = {f.check_id: f for f in run.findings}
    assert {f.status for f in run.findings} == {"clear"}
    confirmed = by_id["evaluation.claimed_metric"].evidence
    assert confirmed["ci_low"] <= claimed <= confirmed["ci_high"]
    assert confirmed["honest_value"] == pytest.approx(claimed)
    assert 0 < confirmed["ci_high"] - confirmed["ci_low"] < 0.15
    honest = by_id["evaluation.honest_split"].evidence
    assert honest["split"] == "time" and honest["ci_low"] <= claimed <= honest["ci_high"]


def test_bootstrap_is_seeded_recorded_and_repeatable():
    df = _stationary(600)
    pred = pd.Series(1 / (1 + np.exp(-(1.5 * df["x1"] - df["x2"]))), name="p")
    claim = ClaimedMetric(name="auc", value=0.5)

    def evidence(seed):
        inp = AuditInput(data=df, target="churn", predictions=pred, claimed_metric=claim)
        run = run_audit(inp, ["evaluation.claimed_metric"], seed=seed)
        (f,) = run.findings
        assert f.evidence["bootstrap_seed"] == run.seed == seed
        assert f.evidence["bootstrap_resamples"] == RESAMPLES
        return f.evidence

    assert evidence(3) == evidence(3)
    assert evidence(3)["ci_low"] != evidence(4)["ci_low"]


def test_overstated_claim_from_predictions_only():
    df = _stationary(800)
    pred = pd.Series(1 / (1 + np.exp(-(1.5 * df["x1"] - df["x2"]))), name="p")
    true_auc = roc_auc_score(df["churn"], pred)
    table = df.assign(p=pred)
    inp = from_predictions(
        table, "churn", "p", claimed_metric=ClaimedMetric(name="ROC-AUC", value=0.97)
    )
    run = run_audit(inp, EVAL, seed=0)
    by_id = {f.check_id: f for f in run.findings}
    assert by_id["evaluation.honest_split"].status == "not_available"  # no model to retrain
    f = by_id["evaluation.claimed_metric"]
    assert f.status == "found" and f.severity == "high"
    assert f.evidence["honest_value"] == pytest.approx(true_auc)
    assert f.evidence["ci_high"] < 0.97
    assert f.evidence["bootstrap_method"] == "rows"
    exec(f.repro, {"df": inp.data, "pred": inp.predictions})  # noqa: S102


def test_understated_claim_is_low():
    df = _stationary(800)
    pred = pd.Series(1 / (1 + np.exp(-(1.5 * df["x1"] - df["x2"]))))
    inp = AuditInput(
        data=df,
        target="churn",
        predictions=pred,
        claimed_metric=ClaimedMetric(name="auc", value=0.6),
    )
    (f,) = run_audit(inp, ["evaluation.claimed_metric"]).findings
    assert f.status == "found" and f.severity == "low"


def test_time_column_switches_to_block_bootstrap():
    df = _stationary(500)
    pred = pd.Series(1 / (1 + np.exp(-(1.5 * df["x1"] - df["x2"]))))
    inp = AuditInput(
        data=df,
        target="churn",
        predictions=pred,
        time_column="date",
        claimed_metric=ClaimedMetric(name="auc", value=0.5),
    )
    (f,) = run_audit(inp, ["evaluation.claimed_metric"]).findings
    assert f.evidence["bootstrap_method"] == "moving_blocks_by_time"
    assert f.evidence["bootstrap_block_length"] == round(500 ** (1 / 3))


def test_block_bootstrap_is_wider_when_errors_cluster_in_time():
    """Errors that come in runs of neighbouring days make the row bootstrap overconfident."""
    n = 1200
    y = np.tile([0, 1], n // 2)
    wrong = (np.arange(n) // 60) % 4 == 0  # every fourth 60-day stretch is all wrong
    labels = np.where(wrong, 1 - y, y)
    task = Task.of(pd.Series(y))
    acc = METRICS["accuracy"]
    rows = bootstrap(acc, y, Preds(labels), task, seed=0)
    blocks = bootstrap(acc, y, Preds(labels), task, seed=0, time=np.arange(n))
    assert rows.value == blocks.value == pytest.approx(0.75)
    assert (blocks.high - blocks.low) > 1.5 * (rows.high - rows.low)


def test_grouped_split_when_an_id_repeats():
    rng = np.random.default_rng(1)
    ids = np.repeat(np.arange(120), 10)
    effect = rng.normal(size=120)[ids] * 3
    df = pd.DataFrame(
        {
            "customer_id": ids,
            "x": rng.normal(size=ids.size),
            "spend": effect + rng.normal(size=ids.size),
        }
    )
    df["churn"] = (effect + rng.normal(size=ids.size) > 0).astype(int)
    train, test = train_test_split(df, test_size=0.3, random_state=0)
    model = RandomForestClassifier(n_estimators=50, random_state=0)
    model.fit(train[["customer_id", "x"]], train["churn"])
    acc = accuracy_score(test["churn"], model.predict(test[["customer_id", "x"]]))
    inp = from_model(
        test,
        "churn",
        model,
        feature_columns=["customer_id", "x"],
        train=train,
        claimed_metric=ClaimedMetric(name="accuracy", value=acc),
    )
    (f,) = run_audit(inp, ["evaluation.honest_split"]).findings
    assert f.evidence["split"] == "grouped" and f.evidence["group_column"] == "customer_id"
    assert f.status == "found" and f.severity == "high"


def test_stratified_split_and_default_metric_without_a_claim():
    df = _stationary(1000).drop(columns="date")
    train, test = df.iloc[:700], df.iloc[700:]
    model = LogisticRegression().fit(train[["x1", "x2"]], train["churn"])
    inp = from_model(test, "churn", model, feature_columns=["x1", "x2"], train=train)
    (f,) = run_audit(inp, ["evaluation.honest_split"]).findings
    assert f.status == "clear"
    assert f.evidence["split"] == "stratified" and f.evidence["metric"] == "roc_auc"
    assert f.evidence["original_source"] == "the given evaluation rows"


def test_regression_metrics_lower_is_better():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=600)})
    model = LinearRegression().fit(df[["x"]].iloc[:400], df["y"].iloc[:400])
    inp = from_model(
        df.iloc[400:], "y", model, claimed_metric=ClaimedMetric(name="RMSE", value=0.2)
    )
    by_id = {f.check_id: f for f in run_audit(inp, EVAL).findings}
    claimed = by_id["evaluation.claimed_metric"]
    assert claimed.status == "found" and claimed.severity == "high"  # 0.2 is better than true ~1
    assert claimed.evidence["ci_low"] > 0.2


def test_accuracy_on_heavily_imbalanced_data_is_flagged():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.03).astype(int)
    df = pd.DataFrame({"x": rng.normal(size=1000), "fraud": y})
    pred = pd.Series(np.zeros(1000, dtype=int))
    inp = AuditInput(
        data=df,
        target="fraud",
        predictions=pred,
        claimed_metric=ClaimedMetric(name="accuracy", value=float((y == 0).mean())),
    )
    (f,) = run_audit(inp, ["evaluation.metric_misuse"]).findings
    assert f.status == "found" and f.severity == "medium"
    assert f.evidence["majority_share"] > 0.9
    exec(f.repro, {"df": df})  # noqa: S102


def test_claim_measured_on_training_rows_is_flagged():
    df = _seasonal(1200)
    train, test = df.iloc[:900], df.iloc[900:]
    model = RandomForestClassifier(n_estimators=50, random_state=0)
    model.fit(train[["day", "noise"]], train["churn"])
    on_train = roc_auc_score(train["churn"], model.predict_proba(train[["day", "noise"]])[:, 1])
    inp = from_model(
        test,
        "churn",
        model,
        feature_columns=["day", "noise"],
        train=train,
        claimed_metric=ClaimedMetric(name="auc", value=on_train),
    )
    findings = run_audit(inp, ["evaluation.metric_misuse"]).findings
    (f,) = [f for f in findings if "training rows" in f.title]
    assert f.severity == "high"
    assert f.evidence["train_ci_low"] <= on_train <= f.evidence["train_ci_high"]
    assert on_train > f.evidence["measured_ci_high"]


def test_threshold_tuned_on_the_test_rows_is_flagged():
    df = _stationary(1500, seed=3)
    score = pd.Series(1 / (1 + np.exp(-(1.5 * df["x1"] - df["x2"] - 2.5))))  # badly placed 0.5
    cuts = np.unique(np.quantile(score, np.linspace(0, 1, 200)))
    best = max(f1_score(df["churn"], (score >= c).astype(int)) for c in cuts)
    assert best > f1_score(df["churn"], (score >= 0.5).astype(int)) + 0.1
    inp = AuditInput(
        data=df,
        target="churn",
        predictions=score,
        claimed_metric=ClaimedMetric(name="F1", value=best),
    )
    (f,) = run_audit(inp, ["evaluation.metric_misuse"]).findings
    assert f.status == "found" and "threshold" in f.title
    assert f.evidence["best_threshold_value"] == pytest.approx(best)


def test_checks_that_cannot_run_say_why():
    df = _stationary(300)
    pred = pd.Series(np.zeros(300, dtype=int))
    no_claim = run_audit(AuditInput(data=df, target="churn", predictions=pred), EVAL).findings
    assert {f.status for f in no_claim} == {"not_available"}
    odd = AuditInput(
        data=df,
        target="churn",
        predictions=pred,
        claimed_metric=ClaimedMetric(name="gini", value=1),
    )
    (f,) = run_audit(odd, ["evaluation.claimed_metric"]).findings
    assert f.status == "not_available" and "gini" in (f.not_available_reason or "")
    labels_only = AuditInput(
        data=df, target="churn", predictions=pred, claimed_metric=ClaimedMetric(name="auc", value=1)
    )
    (f,) = run_audit(labels_only, ["evaluation.claimed_metric"]).findings
    assert f.status == "not_available"

    class Opaque:  # predicts, cannot be retrained
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    inp = from_model(df, "churn", Opaque(), feature_columns=["x1"])
    (f,) = run_audit(inp, ["evaluation.honest_split"]).findings
    assert f.status == "not_available" and "retrained" in (f.not_available_reason or "")


@pytest.mark.parametrize(
    ("name", "canonical"),
    [("AUC", "roc_auc"), ("roc-auc", "roc_auc"), ("F1 score", "f1"), ("R^2", "r2"), ("x", None)],
)
def test_metric_names(name, canonical):
    metric = metric_for(name)
    assert (metric.name if metric else None) == canonical


@pytest.mark.parametrize("name", [m.name for m in METRICS.values() if m.fast is not None])
def test_fast_bootstrap_metrics_equal_scikit_learn(name):
    rng = np.random.default_rng(5)
    metric = METRICS[name]
    assert metric.fast is not None
    for trial in range(20):
        n = int(rng.integers(5, 60))
        if metric.needs == "values":
            y = rng.normal(size=n)
            got, pos = y + rng.normal(size=n), None
        else:
            y = np.array(["no", "yes"])[np.r_[0, 1, rng.integers(0, 2, n - 2)]]
            score = np.round(rng.random(n), 1)  # ties on purpose
            labels = np.where(rng.random(n) < 0.5, "yes", "no")
            got, pos = (score if metric.needs == "score" else labels), "yes"
        assert metric.fast(y, got, pos) == pytest.approx(metric.fn(y, got, pos)), trial
