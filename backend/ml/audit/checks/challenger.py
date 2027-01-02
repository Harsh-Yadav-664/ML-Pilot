"""Challenger baselines (#186): is the model better than simple alternatives?

Fits four challengers on the owner's training rows and scores them, and the model, on the
evaluation rows: the majority class (or mean), the best single feature, a logistic (or linear)
regression and default LightGBM under a time budget. The gain of the model over a challenger
comes with a 95% paired bootstrap interval (the same resampled rows for both).

- ``high``: a challenger is significantly better than the model.
- ``medium``: the model is not significantly better than the best *simple* challenger
  (majority/mean, single feature, linear model), so it adds little over a rule.
- clear otherwise.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml.audit.checks.evaluation import (
    CONFIDENCE,
    Metric,
    Preds,
    Task,
    _eval_preds,
    _from_model,
    _repro,
    metric_for,
    value,
)
from ml.audit.registry import AuditCheck, register
from ml.audit.types import AuditFinding, AuditInput, Severity
from ml.models.lgbm import LGBMClassifier, LGBMRegressor

RESAMPLES = 300
LIGHTGBM_BUDGET_SECONDS = 30.0
SIMPLE = ("majority", "single_feature", "linear")


@dataclass
class Challenger:
    name: str
    label: str
    preds: Preds


def _features(inp: AuditInput) -> list[str]:
    assert inp.train is not None
    declared = getattr(inp.model, "feature_columns", None)
    skip = {inp.target, inp.id_column, inp.time_column}
    cols = list(declared) if declared else [c for c in inp.data.columns if c not in skip]
    return [
        c
        for c in cols
        if c in inp.train.columns
        and c in inp.data.columns
        and pd.api.types.is_numeric_dtype(inp.train[c])
    ]


def _fit_lightgbm(X: pd.DataFrame, y: pd.Series, task: Task, seed: int, budget: float) -> Any:
    import lightgbm as lgb

    started = time.monotonic()

    def stop_when_late(env: Any) -> None:
        if time.monotonic() - started > budget:
            raise lgb.callback.EarlyStopException(env.iteration, [])

    model: Any = (
        LGBMRegressor(random_state=seed, verbose=-1)
        if task.regression
        else LGBMClassifier(random_state=seed, verbose=-1)
    )
    return model.fit(X, y, callbacks=[stop_when_late])


def _preds(model: Any, X: pd.DataFrame, task: Task) -> Preds:
    return _from_model(model, X, task)


def _challengers(inp: AuditInput, task: Task, feats: list[str], seed: int) -> list[Challenger]:
    assert inp.train is not None
    train = inp.train.dropna(subset=[inp.target])
    X, y = train[feats], train[inp.target]
    Xt = inp.data[feats]
    median = X.median().fillna(0.0)
    Xf, Xtf = X.fillna(median), Xt.fillna(median)
    n = len(Xt)

    if task.regression:
        const = Preds(np.full(n, float(y.mean())))
        best = int(np.nanargmax(np.nan_to_num(f_regression(Xf, y)[0])))
        tree = DecisionTreeRegressor(max_depth=3, random_state=seed)
        linear: Any = make_pipeline(StandardScaler(), LinearRegression())
    else:
        top = y.value_counts().idxmax()
        score = None
        if task.positive is not None:
            score = np.full(n, float((y == task.positive).mean()))
        const = Preds(np.full(n, top), score)
        best = int(np.nanargmax(np.nan_to_num(f_classif(Xf, y)[0])))
        tree = DecisionTreeClassifier(max_depth=3, random_state=seed)
        linear = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)
        )

    one = [feats[best]]
    single = _preds(tree.fit(Xf[one], y), Xtf[one], task)
    return [
        Challenger("majority", "the majority class" if not task.regression else "the mean", const),
        Challenger("single_feature", f"one feature ({feats[best]}) in a small tree", single),
        Challenger("linear", "a linear model", _preds(linear.fit(Xf, y), Xtf, task)),
        Challenger(
            "lightgbm",
            "default LightGBM",
            _preds(_fit_lightgbm(X, y, task, seed, LIGHTGBM_BUDGET_SECONDS), Xt, task),
        ),
    ]


def _auc_bins(y: np.ndarray, score: np.ndarray, positive: Any) -> np.ndarray:
    """One ordered pair of bins per distinct score, negative then positive."""
    _, index = np.unique(score, return_inverse=True)
    return 2 * index + (y == positive)


def _resampled_auc(bins: np.ndarray, rows: np.ndarray) -> float:
    """Count positive-negative pairs in a draw, with half credit for ties."""
    counts = np.bincount(bins[rows], minlength=2 * len(bins)).reshape(-1, 2)
    neg, pos = counts[:, 0], counts[:, 1]
    pairs = int(neg.sum()) * int(pos.sum())
    if not pairs:
        raise ValueError("only one class in these rows")
    return float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / pairs)


def _gain_interval(
    metric: Metric, y: np.ndarray, mine: Preds, other: Preds, task: Task, seed: int
) -> tuple[float, float, float]:
    """(model minus challenger in the metric's good direction, low, high) by paired bootstrap."""
    sign = 1.0 if metric.higher_is_better else -1.0
    point = sign * (value(metric, y, mine, task) - value(metric, y, other, task))
    rng = np.random.default_rng(seed)
    n = len(y)
    bins = None
    if metric.name == "roc_auc" and mine.score is not None and other.score is not None:
        bins = (_auc_bins(y, mine.score, task.positive), _auc_bins(y, other.score, task.positive))
    stats = []
    for _ in range(RESAMPLES):
        rows = rng.integers(0, n, size=n)
        try:
            if bins is not None:
                a = _resampled_auc(bins[0], rows)
                b = _resampled_auc(bins[1], rows)
            else:
                a = value(metric, y[rows], mine.take(rows), task, fast=True)
                b = value(metric, y[rows], other.take(rows), task, fast=True)
        except ValueError:
            continue
        stats.append(sign * (a - b))
    if len(stats) < RESAMPLES / 2:
        raise ValueError("the metric is undefined on most resamples")
    tail = (1 - CONFIDENCE) / 2 * 100
    low, high = np.percentile(stats, [tail, 100 - tail])
    return float(point), float(low), float(high)


@register
class ChallengerCheck(AuditCheck):
    id = "challenger.baselines"
    version = "1"
    title = "Is the model better than simple alternatives?"

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        if inp.predictions is None and inp.model is None:
            return "this check needs predictions or a model, which the audit input does not have"
        if inp.train is None:
            return "this check needs the training rows to fit the challengers, which were not given"
        return None

    def _na(self, reason: str) -> AuditFinding:
        return AuditFinding.not_available(self.id, self.title, reason)

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        task = Task.of(inp.data[inp.target], inp.predictions)
        feats = _features(inp)
        if not feats:
            return [
                self._na(
                    "no numeric feature columns are shared by the training and evaluation rows"
                )
            ]
        mine = _eval_preds(inp, task)
        if mine is None:
            return [self._na("the model's predictions on the evaluation rows are not available")]
        claim = inp.claimed_metric
        name = (
            claim.name
            if claim is not None
            else "r2"
            if task.regression
            else "roc_auc"
            if task.positive is not None and mine.score is not None
            else "accuracy"
        )
        metric = metric_for(name)
        if metric is None or task.why_not(metric) is not None:
            return [self._na(f"the metric {name!r} cannot be computed for this target")]
        if metric.needs == "score" and mine.score is None:
            return [self._na(f"{metric.name} needs probabilities and the predictions have none")]

        y = inp.data[inp.target].to_numpy()
        rows = np.flatnonzero(~pd.isna(y))
        y, mine = y[rows], mine.take(rows)
        inp_rows = inp.data.iloc[rows]
        scored = AuditInput(**{**inp.__dict__, "data": inp_rows})
        try:
            challengers = _challengers(scored, task, feats, seed)
            results = []
            for c in challengers:
                own = value(metric, y, c.preds, task)
                results.append((c, own, _gain_interval(metric, y, mine, c.preds, task, seed)))
            mine_value = value(metric, y, mine, task)
        except ValueError as exc:
            return [self._na(f"{metric.name} cannot be computed: {exc}")]

        table = {
            c.name: {
                "challenger": c.label,
                "value": own,
                "model_gain": gain,
                "gain_low": low,
                "gain_high": high,
            }
            for c, own, (gain, low, high) in results
        }
        evidence: dict[str, Any] = {
            "metric": metric.name,
            "model_value": mine_value,
            "challengers": table,
            "confidence": CONFIDENCE,
            "bootstrap_resamples": RESAMPLES,
            "bootstrap_seed": seed,
            "feature_columns": feats,
        }
        repro = _repro(self.id, inp, seed, model=inp.model is not None, train=True, both=True)

        beaten = [(c, own, g) for c, own, g in results if g[2] < 0]  # gain high < 0
        if beaten:
            c, own, (gain, low, high) = min(beaten, key=lambda r: r[2][0])
            evidence["best_challenger"] = c.name
            return [
                AuditFinding(
                    check_id=self.id,
                    severity="high",
                    title=f"{self.title} No: {c.label} does better",
                    explanation=(
                        f"Trained on the same training rows, {c.label} scores {metric.name} "
                        f"{own:.3f} on the evaluation rows; the model scores {mine_value:.3f}. "
                        f"The model's gain over it is {gain:+.3f} (95% interval {low:+.3f} to "
                        f"{high:+.3f}), so the challenger is clearly better."
                    ),
                    evidence=evidence,
                    repro=repro,
                    status="found",
                )
            ]
        simple = [(c, own, g) for c, own, g in results if c.name in SIMPLE]
        weakest = min(simple, key=lambda r: r[2][1])  # the simple challenger it beats least surely
        c, own, (gain, low, high) = weakest
        evidence["best_challenger"] = c.name
        if low <= 0:
            severity: Severity = "medium"
            return [
                AuditFinding(
                    check_id=self.id,
                    severity=severity,
                    title=f"{self.title} Not clearly better than {c.label}",
                    explanation=(
                        f"{c.label.capitalize()} scores {metric.name} {own:.3f}; the model scores "
                        f"{mine_value:.3f}. The model's gain is {gain:+.3f} (95% interval "
                        f"{low:+.3f} to {high:+.3f}), which includes zero: the model adds little "
                        "over a simple rule."
                    ),
                    evidence=evidence,
                    repro=repro,
                    status="found",
                )
            ]
        return [
            AuditFinding(
                check_id=self.id,
                severity="info",
                title=self.title,
                explanation=(
                    f"The model beats every simple challenger and is not beaten by LightGBM. "
                    f"Its smallest gain, over {c.label}, is {gain:+.3f} (95% interval "
                    f"{low:+.3f} to {high:+.3f})."
                ),
                evidence=evidence,
                status="clear",
            )
        ]
