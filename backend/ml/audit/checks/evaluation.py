"""Honest re-evaluation (#185): does the metric the model owner claims hold up?

Three checks, none of which trusts the claimed number:

- ``evaluation.honest_split`` retrains a copy of a scikit-learn model with the split the data
  calls for (time-based when there is a time column, grouped when an id repeats, stratified
  otherwise; `ml.validation.splits` decides) and scores it on rows it never saw. The gap to the
  claimed score (or, with no claim, to the score on the owner's own test rows) is the finding.
- ``evaluation.claimed_metric`` recomputes the claimed metric on the given evaluation rows.
- ``evaluation.metric_misuse`` flags accuracy on heavily imbalanced data, a claim that matches
  the score on the training rows, and a claim that matches a threshold picked on the test rows.

Every score comes with a 95% percentile bootstrap interval from a fixed seed (the audit's seed,
recorded in the run and in each finding). With a time column the rows are resampled in blocks of
consecutive times (moving-block bootstrap), so neighbouring rows that move together do not make
the interval look tighter than it is. A claim is only called wrong when it lies outside that
interval. The honest value of a finding is ``evidence["honest_value"]`` with
``evidence["metric"]``; the report shows it next to the claim.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from ml.audit.registry import AuditCheck, register
from ml.audit.types import AuditFinding, AuditInput, ClaimedMetric, Severity
from ml.validation.splits import (
    SplitError,
    SplitPlan,
    _is_regression,
    choose_table_split,
    make_table_parts,
    time_values,
)

RESAMPLES = 1000
CONFIDENCE = 0.95
# A claim that beats the interval by this share of the honest value or more is `high`.
HIGH_GAP = 0.05
# Accuracy is misleading when the largest class holds at least this share of the rows.
IMBALANCED = 0.90
MAX_THRESHOLDS = 200


@dataclass
class Preds:
    """A model's output for some rows: predicted labels (or values) and P(positive class)."""

    labels: np.ndarray | None
    score: np.ndarray | None = None

    def take(self, rows: np.ndarray) -> Preds:
        return Preds(
            None if self.labels is None else self.labels[rows],
            None if self.score is None else self.score[rows],
        )


Needs = Literal["labels", "score", "values"]


Score = Callable[[np.ndarray, np.ndarray, Any], float]  # (y_true, labels or score, positive)


@dataclass(frozen=True)
class Metric:
    """A metric: scikit-learn computes the reported value; ``fast`` (numpy, the same number,
    tested against scikit-learn) computes the bootstrap resamples when there is one."""

    name: str
    needs: Needs
    fn: Score
    higher_is_better: bool = True
    binary_only: bool = False
    fast: Score | None = None


def _prf(fn: Callable[..., Any]) -> Score:
    def score(y: np.ndarray, labels: np.ndarray, pos: Any) -> float:
        if pos is None:  # multiclass: weighted, as in ml.metrics.classification
            return float(fn(y, labels, average="weighted", zero_division=0))
        return float(fn(y, labels, pos_label=pos, zero_division=0))

    return score


def _binary_score(fn: Callable[..., Any]) -> Score:
    return lambda y, s, pos: float(fn(y == pos, s))


def _fast_prf(which: str, slow: Score) -> Score:
    """Binary precision, recall or F1 of the positive class (zero when undefined)."""

    def score(y: np.ndarray, labels: np.ndarray, pos: Any) -> float:
        if pos is None:
            return slow(y, labels, pos)
        actual, said = y == pos, labels == pos
        tp = float(np.sum(actual & said))
        denominator = {
            "precision": float(said.sum()),
            "recall": float(actual.sum()),
            "f1": (float(said.sum()) + float(actual.sum())) / 2,
        }[which]
        return tp / denominator if denominator else 0.0

    return score


def _fast_auc(y: np.ndarray, score: np.ndarray, pos: Any) -> float:
    """ROC-AUC as the Mann-Whitney statistic, ties counted half (equal to roc_auc_score)."""
    positive = y == pos
    n_pos = int(positive.sum())
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        raise ValueError("only one class in these rows")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # average rank of tied scores
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _fast_r2(y: np.ndarray, p: np.ndarray, _: Any) -> float:
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0:
        raise ValueError("the target is constant in these rows")
    return 1 - float(np.sum((y - p) ** 2)) / total


def _mse(y: np.ndarray, p: np.ndarray, _: Any) -> float:
    return float(np.mean((y - p) ** 2))


def _brier(y: np.ndarray, s: np.ndarray, pos: Any) -> float:
    if s.min() < 0 or s.max() > 1:
        raise ValueError("the scores are not probabilities between 0 and 1")
    return float(np.mean((s - (y == pos)) ** 2))


PRECISION, RECALL, F1 = _prf(precision_score), _prf(recall_score), _prf(f1_score)
METRICS: dict[str, Metric] = {
    m.name: m
    for m in (
        Metric(
            "accuracy",
            "labels",
            lambda y, p, _: float(accuracy_score(y, p)),
            fast=lambda y, p, _: float(np.mean(y == p)),
        ),
        Metric("balanced_accuracy", "labels", lambda y, p, _: float(balanced_accuracy_score(y, p))),
        Metric("precision", "labels", PRECISION, fast=_fast_prf("precision", PRECISION)),
        Metric("recall", "labels", RECALL, fast=_fast_prf("recall", RECALL)),
        Metric("f1", "labels", F1, fast=_fast_prf("f1", F1)),
        Metric("roc_auc", "score", _binary_score(roc_auc_score), binary_only=True, fast=_fast_auc),
        Metric("pr_auc", "score", _binary_score(average_precision_score), binary_only=True),
        Metric(
            "log_loss",
            "score",
            lambda y, s, pos: float(log_loss(y == pos, s, labels=[False, True])),
            higher_is_better=False,
            binary_only=True,
        ),
        Metric(
            "brier",
            "score",
            _brier,
            higher_is_better=False,
            binary_only=True,
        ),
        Metric("mcc", "labels", lambda y, p, _: float(matthews_corrcoef(y, p))),
        Metric("r2", "values", lambda y, p, _: float(r2_score(y, p)), fast=_fast_r2),
        Metric(
            "rmse",
            "values",
            lambda y, p, _: float(np.sqrt(mean_squared_error(y, p))),
            higher_is_better=False,
            fast=lambda y, p, _: float(np.sqrt(_mse(y, p, _))),
        ),
        Metric(
            "mse",
            "values",
            lambda y, p, _: float(mean_squared_error(y, p)),
            higher_is_better=False,
            fast=_mse,
        ),
        Metric(
            "mae",
            "values",
            lambda y, p, _: float(mean_absolute_error(y, p)),
            higher_is_better=False,
            fast=lambda y, p, _: float(np.mean(np.abs(y - p))),
        ),
    )
}
ALIASES = {
    "acc": "accuracy",
    "accuracy_score": "accuracy",
    "bacc": "balanced_accuracy",
    "auc": "roc_auc",
    "rocauc": "roc_auc",
    "auroc": "roc_auc",
    "roc_auc_score": "roc_auc",
    "auprc": "pr_auc",
    "prauc": "pr_auc",
    "average_precision": "pr_auc",
    "f1_score": "f1",
    "f1score": "f1",
    "precision_score": "precision",
    "recall_score": "recall",
    "brier_score": "brier",
    "brier_score_loss": "brier",
    "matthews_corrcoef": "mcc",
    "logloss": "log_loss",
    "cross_entropy": "log_loss",
    "r^2": "r2",
    "r2_score": "r2",
    "root_mean_squared_error": "rmse",
    "mean_squared_error": "mse",
    "mean_absolute_error": "mae",
}
THRESHOLD_METRICS = {"accuracy", "balanced_accuracy", "precision", "recall", "f1"}


def metric_for(name: str) -> Metric | None:
    """The metric a claimed name means ("AUC", "roc-auc", "F1 score", ...), or None."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    return METRICS.get(ALIASES.get(key, key))


YES_NO = {("yes", "no"), ("y", "n"), ("true", "false"), ("t", "f"), ("positive", "negative")}


def _is_score(predictions: pd.Series, classes: np.ndarray) -> bool:
    """A number that ranks rows (a probability, a logit, a 0-100 score), not a class label."""
    return bool(
        pd.api.types.is_numeric_dtype(predictions)
        and not pd.api.types.is_bool_dtype(predictions)
        and not predictions.isin(classes).all()
    )


@dataclass
class Task:
    """What kind of target this is: the classes (sorted) and the positive class when binary."""

    regression: bool
    classes: np.ndarray
    positive: Any  # classes[-1] for a binary target (1, True, the later label), else None
    guessed: bool = False  # the positive class was read from the scores (see `of`)

    @classmethod
    def of(cls, y: pd.Series, predictions: pd.Series | pd.DataFrame | None = None) -> Task:
        """Text labels such as good/bad do not say which class one score column is about. The
        class it ranks better than chance is taken, and the findings say so (``guessed``)."""
        if _is_regression(y):
            return cls(True, np.array([]), None)
        classes = np.unique(y.dropna().to_numpy())
        if len(classes) != 2:
            return cls(False, classes, None)
        last, first = (str(c).strip().lower() for c in classes[::-1])
        if (first, last) in YES_NO:  # sorted as text, "YES" comes before "no"
            classes = classes[::-1]
        known = pd.api.types.is_numeric_dtype(pd.Series(classes)) or bool(
            {(first, last), (last, first)} & YES_NO
        )
        if known or not isinstance(predictions, pd.Series) or not _is_score(predictions, classes):
            return cls(False, classes, classes[-1])
        rows = (y.notna() & predictions.notna()).to_numpy()
        if _fast_auc(y.to_numpy()[rows], predictions.to_numpy(float)[rows], classes[-1]) < 0.5:
            classes = classes[::-1]
        return cls(False, classes, classes[-1], guessed=True)

    @property
    def direction(self) -> str:
        """A sentence for a finding when the class a score is about had to be read from the data."""
        if not self.guessed:
            return ""
        return (
            f" The score is read as the probability of {str(self.positive)!r}, the class it ranks "
            "better than chance."
        )

    def why_not(self, metric: Metric) -> str | None:
        if self.regression != (metric.needs == "values"):
            kind = "a number" if self.regression else "a class"
            return f"{metric.name} does not apply to this target, which is {kind}"
        if metric.binary_only and self.positive is None:
            return f"{metric.name} is computed here for two-class targets only"
        return None


def value(metric: Metric, y: np.ndarray, preds: Preds, task: Task, *, fast: bool = False) -> float:
    """The metric on these rows; raises ValueError when it is undefined (one class only)."""
    if metric.binary_only and len(np.unique(y)) < 2:
        raise ValueError("only one class in these rows")
    got = preds.score if metric.needs == "score" else preds.labels
    if got is None:
        raise ValueError(f"{metric.name} needs {metric.needs} the predictions do not have")
    fn = metric.fast if fast and metric.fast is not None else metric.fn
    return fn(y, got, task.positive)


@dataclass
class Interval:
    value: float
    low: float
    high: float
    resamples: int
    valid: int
    method: str
    block_length: int | None
    seed: int

    def evidence(self) -> dict[str, Any]:
        return {
            "honest_value": self.value,
            "ci_low": self.low,
            "ci_high": self.high,
            "confidence": CONFIDENCE,
            "bootstrap_seed": self.seed,
            "bootstrap_resamples": self.resamples,
            "bootstrap_valid_resamples": self.valid,
            "bootstrap_method": self.method,
            "bootstrap_block_length": self.block_length,
        }

    def where(self, claim: float, metric: Metric) -> Literal["better", "worse", "inside"]:
        """Where a claimed value lies relative to the interval, in the metric's direction."""
        above, below = claim > self.high, claim < self.low
        if not (above or below):
            return "inside"
        return "better" if above == metric.higher_is_better else "worse"


def bootstrap(
    metric: Metric,
    y: np.ndarray,
    preds: Preds,
    task: Task,
    *,
    seed: int,
    time: np.ndarray | None = None,
) -> Interval:
    """The metric and its 95% percentile bootstrap interval.

    Rows are drawn with replacement; with ``time`` (one value per row) the rows are put in time
    order and drawn in consecutive blocks of about n^(1/3) rows (moving-block bootstrap), which
    keeps the dependence between neighbouring times. Resamples on which the metric is undefined
    (one class only) are skipped and counted. Raises ValueError if the metric is undefined on
    the rows themselves or on most resamples.
    """
    point = value(metric, y, preds, task)
    n = len(y)
    rng = np.random.default_rng(seed)
    order = None if time is None else np.argsort(time, kind="stable")
    block = None if order is None else max(1, round(n ** (1 / 3)))
    stats: list[float] = []
    for _ in range(RESAMPLES):
        if order is None or block is None:
            rows = rng.integers(0, n, size=n)
        else:
            starts = rng.integers(0, n - block + 1, size=-(-n // block))
            rows = order[(starts[:, None] + np.arange(block)).ravel()[:n]]
        try:
            stats.append(value(metric, y[rows], preds.take(rows), task, fast=True))
        except ValueError:
            continue
    if len(stats) < RESAMPLES / 2:
        raise ValueError(f"{metric.name} is undefined on most bootstrap resamples of these rows")
    tail = (1 - CONFIDENCE) / 2 * 100
    low, high = np.percentile(stats, [tail, 100 - tail])
    return Interval(
        value=point,
        low=float(low),
        high=float(high),
        resamples=RESAMPLES,
        valid=len(stats),
        method="rows" if order is None else "moving_blocks_by_time",
        block_length=block,
        seed=seed,
    )


def _from_predictions(predictions: pd.Series | pd.DataFrame, task: Task) -> Preds:
    """Labels and P(positive) from what the owner gave: labels, a probability, or one column of
    probabilities per class (in sorted class order unless the columns are named by class)."""
    if task.regression:
        return Preds(np.asarray(predictions, dtype=float))
    if isinstance(predictions, pd.DataFrame):
        names = [str(c) for c in predictions.columns]
        by_name = sorted(names) == sorted(str(c) for c in task.classes)
        cols = [names.index(str(c)) for c in task.classes] if by_name else None
        proba = predictions.to_numpy(dtype=float)
        if cols is not None:
            proba = proba[:, cols]
        if proba.shape[1] != len(task.classes):
            raise ValueError(
                f"{proba.shape[1]} probability columns for {len(task.classes)} classes"
            )
        labels = task.classes[np.argmax(proba, axis=1)]
        return Preds(labels, proba[:, -1] if task.positive is not None else None)
    values = predictions.to_numpy()
    if task.positive is not None and _is_score(predictions, task.classes):
        score = values.astype(float)
        if not predictions.between(0, 1).all():
            return Preds(None, score)  # it ranks rows, but no cut-off turns it into classes
        return Preds(np.where(score >= 0.5, task.positive, task.classes[0]), score)
    if not pd.Series(values).isin(task.classes).any():
        return Preds(None)  # neither a class of this target nor a usable score
    return Preds(values)


def _from_model(model: Any, X: pd.DataFrame, task: Task) -> Preds:
    """Labels and P(positive) from a model (an adapter or a fitted scikit-learn estimator)."""
    labels = np.asarray(model.predict(X))
    if task.regression or task.positive is None or not _has_proba(model):
        return Preds(labels.astype(float) if task.regression else labels)
    proba = np.asarray(model.predict_proba(X))
    # The columns follow the model's own class order (sorted when it does not say), which is not
    # `task.classes` for YES/no labels, and the model may know classes these rows do not have.
    inner = getattr(model, "model", None)
    found = (getattr(model, "classes_", None), getattr(inner, "classes_", None))
    known = next((c for c in (*found, getattr(model, "classes", None)) if c is not None), None)
    classes = list(np.sort(task.classes) if known is None else known)
    if proba.ndim != 2 or proba.shape[1] != len(classes) or task.positive not in classes:
        return Preds(labels)  # no telling which column is the positive class
    return Preds(labels, proba[:, classes.index(task.positive)])


def _has_proba(model: Any) -> bool:
    flag = getattr(model, "has_proba", None)
    return bool(flag) if flag is not None else callable(getattr(model, "predict_proba", None))


def _eval_preds(inp: AuditInput, task: Task) -> Preds | None:
    """The model's output on the evaluation rows: the given predictions, with the model's
    probabilities added when the predictions are labels only."""
    preds = None if inp.predictions is None else _from_predictions(inp.predictions, task)
    if inp.model is not None and (preds is None or (preds.score is None and not task.regression)):
        from_model = _from_model(inp.model, inp.data.drop(columns=[inp.target]), task)
        if preds is None:
            return from_model
        preds.score = from_model.score
    return preds


def _times(frame: pd.DataFrame, column: str | None) -> np.ndarray | None:
    return None if column is None else time_values(frame[column], column).to_numpy()


def _gap(claim: float, honest: float) -> tuple[float, float]:
    gap = claim - honest
    return gap, abs(gap) / max(abs(honest), 1e-12)


def _repro(
    check_id: str, inp: AuditInput, seed: int, *, model: bool, train: bool, both: bool = False
) -> str:
    """Python that re-runs the check on the user's own tables and prints the evidence. ``both``:
    the check reads the given predictions and the model (labels from one, scores from the other)."""
    with_predictions = inp.predictions is not None and (both or not model)
    claim = inp.claimed_metric
    args = [
        "data=df",
        f"target={inp.target!r}",
        "predictions=pred" if with_predictions else None,
        "model=model" if model else None,
        "train=train_df" if train else None,
        f"time_column={inp.time_column!r}" if inp.time_column else None,
        f"id_column={inp.id_column!r}" if inp.id_column else None,
        (
            f"claimed_metric=ClaimedMetric(name={claim.name!r}, value={claim.value!r})"
            if claim is not None
            else None
        ),
    ]
    given = ["df: your evaluation rows"]
    if with_predictions:
        given.append("pred: the model's predictions for them")
    if model:
        given.append("model: the model adapter (ml.audit.adapters.from_model)")
    if train:
        given.append("train_df: the training rows")
    return "\n".join(
        [
            f"# {'; '.join(given)}",
            "from ml.audit import AuditInput, ClaimedMetric, run_audit",
            f"inp = AuditInput({', '.join(a for a in args if a)})",
            f"run = run_audit(inp, [{check_id!r}], seed={seed})",
            "print(run.findings[0].evidence)",
            "assert run.findings[0].status == 'found', 'not reproduced'",
        ]
    )


class _ClaimCheck(AuditCheck):
    """A check that needs the claimed metric as well."""

    needs_claim: ClassVar[bool] = True

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        reason = super().missing(inp)
        if reason is None and cls.needs_claim and inp.claimed_metric is None:
            return "this check needs the metric the model owner claims, which was not given"
        return reason

    def _metric(self, inp: AuditInput, task: Task, name: str) -> Metric | str:
        metric = metric_for(name)
        if metric is None:
            known = ", ".join(sorted(METRICS))
            return f"the metric {name!r} is not one this check can compute ({known})"
        return task.why_not(metric) or metric


@register
class HonestSplitCheck(_ClaimCheck):
    id = "evaluation.honest_split"
    version = "1"
    title = "Score with an honest split"
    needs_model = True
    needs_claim = False

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        estimator = getattr(inp.model, "model", inp.model)
        features = getattr(inp.model, "feature_columns", None)
        if not (callable(getattr(estimator, "fit", None)) and hasattr(estimator, "get_params")):
            return [self._na("the model cannot be retrained here (only scikit-learn estimators)")]
        if features is None:
            return [self._na("the model adapter does not say which columns are its features")]

        data = inp.data.reset_index(drop=True)
        if inp.train is None:
            pool = data
        else:
            common = [c for c in data.columns if c in inp.train.columns]
            pool = pd.concat([inp.train[common], data[common]], ignore_index=True)
        pool = pool[pool[inp.target].notna()].reset_index(
            drop=True
        )  # unlabelled rows teach nothing
        task = Task.of(pool[inp.target])
        claim = inp.claimed_metric
        name = claim.name if claim is not None else self._default_metric(task, estimator)
        metric = self._metric(inp, task, name)
        if isinstance(metric, str):
            return [self._na(metric)]
        if metric.needs == "score" and not _has_proba(estimator):
            return [self._na(f"{metric.name} needs probabilities and the model has none")]

        try:
            group = inp.id_column if inp.id_column != inp.time_column else None
            choice = choose_table_split(pool, inp.target, time=inp.time_column, group=group)
            parts = make_table_parts(pool, pool[inp.target], choice, SplitPlan(seed=seed))
        except SplitError as exc:
            return [self._na(f"no honest split could be made: {exc}")]
        fit = np.sort(np.concatenate([parts.train, parts.val]))
        test = pool.iloc[parts.test]
        fitted = clone(estimator).fit(pool.iloc[fit][features], pool.iloc[fit][inp.target])
        preds = _from_model(fitted, test[features], task)
        y_test = test[inp.target].to_numpy()
        times = _times(test, choice.time_column) if choice.kind == "time" else None
        try:
            honest = bootstrap(metric, y_test, preds, task, seed=seed, time=times)
        except ValueError as exc:
            return [self._na(f"{metric.name} cannot be computed on the honest test rows: {exc}")]

        if claim is not None:
            original, source, noise = claim.value, "claimed", 0.0
        else:
            given = _eval_preds(inp, task)
            if given is None:
                return [self._na("no claimed metric and no predictions to compare with")]
            try:
                seen = bootstrap(
                    metric,
                    data[inp.target].to_numpy(),
                    given,
                    task,
                    seed=seed,
                    time=_times(data, inp.time_column),
                )
            except ValueError as exc:
                return [self._na(f"{metric.name} cannot be computed on the given rows: {exc}")]
            original, source = seen.value, "the given evaluation rows"
            noise = seen.value - seen.low if metric.higher_is_better else seen.high - seen.value
        gap, relative = _gap(original, honest.value)
        where = honest.where(original, metric)
        # A score measured on these rows is uncertain too; a claim is taken as stated.
        margin = (
            honest.high - honest.value if metric.higher_is_better else honest.value - honest.low
        )
        if where == "better" and abs(gap) <= np.hypot(margin, noise):
            where = "inside"
        evidence = {
            "metric": name,  # as claimed, so the report can put it next to the claim
            "computed_as": metric.name,
            **honest.evidence(),
            "original_value": original,
            "original_source": source,
            "gap": gap,
            "relative_gap": relative,
            "split": choice.kind,
            "split_reason": choice.reason,
            "time_column": choice.time_column,
            "group_column": choice.group_column,
            "fit_rows": len(fit),
            "test_rows": len(parts.test),
        }
        ci = f"{honest.value:.3f} (95% interval {honest.low:.3f} to {honest.high:.3f})"
        split = f"a {choice.kind} split ({len(fit)} rows to fit, {len(parts.test)} to test)"
        if where != "better":
            return [
                AuditFinding(
                    check_id=self.id,
                    severity="info",
                    title=self.title,
                    explanation=(
                        f"Retrained with {split}, the model scores {metric.name} {ci}. The "
                        f"original {original:.3f} ({source}) is not better than that interval."
                    ),
                    evidence=evidence,
                    status="clear",
                )
            ]
        severity: Severity = "high" if relative >= HIGH_GAP else "medium"
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=f"{self.title}: {metric.name} drops from {original:.3f} to {honest.value:.3f}",
                explanation=(
                    f"The original {metric.name} is {original:.3f} ({source}). Retrained the same "
                    f"way with {split}, scored on rows it never saw, the model reaches only {ci}. "
                    f"{choice.reason} The original number is outside the interval, so it "
                    "overstates how the model will do on new rows."
                ),
                evidence=evidence,
                repro=_repro(self.id, inp, seed, model=True, train=inp.train is not None),
                status="found",
            )
        ]

    def _default_metric(self, task: Task, estimator: Any) -> str:
        if task.regression:
            return "r2"
        return "roc_auc" if task.positive is not None and _has_proba(estimator) else "accuracy"

    def _na(self, reason: str) -> AuditFinding:
        return AuditFinding.not_available(self.id, self.title, reason)


@register
class ClaimedMetricCheck(_ClaimCheck):
    id = "evaluation.claimed_metric"
    version = "1"
    title = "Claimed metric recomputed on the evaluation rows"
    needs_predictions = True

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        claim = inp.claimed_metric
        assert claim is not None
        task = Task.of(inp.data[inp.target], inp.predictions)
        metric = self._metric(inp, task, claim.name)
        if isinstance(metric, str):
            return [AuditFinding.not_available(self.id, self.title, metric)]
        preds = _eval_preds(inp, task)
        assert preds is not None
        try:
            got = bootstrap(
                metric,
                inp.data[inp.target].to_numpy(),
                preds,
                task,
                seed=seed,
                time=_times(inp.data, inp.time_column),
            )
        except ValueError as exc:
            reason = f"{metric.name} cannot be computed on the evaluation rows: {exc}"
            return [AuditFinding.not_available(self.id, self.title, reason)]
        gap, relative = _gap(claim.value, got.value)
        evidence = {
            "metric": claim.name,  # as claimed, so the report can put it next to the claim
            "computed_as": metric.name,
            "claimed_value": claim.value,
            **got.evidence(),
            "gap": gap,
            "relative_gap": relative,
            "rows": len(inp.data),
        }
        where = got.where(claim.value, metric)
        ci = f"{got.value:.3f} (95% interval {got.low:.3f} to {got.high:.3f})"
        if where == "inside":
            return [
                AuditFinding(
                    check_id=self.id,
                    severity="info",
                    title=f"{self.title}: claim confirmed",
                    explanation=(
                        f"Recomputed on the {len(inp.data)} evaluation rows, {metric.name} is "
                        f"{ci}. The claimed {claim.value:.3f} is inside the interval.{task.direction}"
                    ),
                    evidence=evidence,
                    status="clear",
                )
            ]
        severity: Severity = (
            "low" if where == "worse" else ("high" if relative >= HIGH_GAP else "medium")
        )
        side = "better" if where == "better" else "worse"
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=f"{self.title}: claimed {claim.value:.3f}, measured {got.value:.3f}",
                explanation=(
                    f"The owner claims {metric.name} {claim.value:.3f}. Recomputed on the "
                    f"{len(inp.data)} evaluation rows it is {ci}, so the claim is {side} than "
                    f"anything these rows support: it was measured on other rows or another way.{task.direction}"
                ),
                evidence=evidence,
                repro=_repro(
                    self.id, inp, seed, model=inp.model is not None, train=False, both=True
                ),
                status="found",
            )
        ]


@register
class MetricMisuseCheck(_ClaimCheck):
    id = "evaluation.metric_misuse"
    version = "1"
    title = "Metric misuse"
    clear_explanation = (
        "The claimed metric fits the data, does not match the score on the training rows and "
        "does not match a threshold picked on the test rows (where these could be checked)."
    )

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        claim = inp.claimed_metric
        assert claim is not None
        task = Task.of(inp.data[inp.target], inp.predictions)
        metric = self._metric(inp, task, claim.name)
        if isinstance(metric, str):
            return [AuditFinding.not_available(self.id, self.title, metric)]
        y = inp.data[inp.target].to_numpy()
        out = [f for f in (self._imbalanced(inp, metric, y, seed),) if f is not None]
        preds = _eval_preds(inp, task)
        if preds is None:
            return out
        try:
            times = _times(inp.data, inp.time_column)
            measured = bootstrap(metric, y, preds, task, seed=seed, time=times)
        except ValueError as exc:
            reason = f"{metric.name} cannot be computed on the evaluation rows: {exc}"
            return out or [AuditFinding.not_available(self.id, self.title, reason)]
        if measured.where(claim.value, metric) != "better":
            return out
        for finding in (
            self._training_rows(inp, metric, task, claim, measured, seed),
            self._tuned_threshold(inp, metric, task, claim, preds, measured, seed),
        ):
            if finding is not None:
                out.append(finding)
        return out

    def _imbalanced(
        self, inp: AuditInput, metric: Metric, y: np.ndarray, seed: int
    ) -> AuditFinding | None:
        if metric.name != "accuracy":
            return None
        majority = float(pd.Series(y).value_counts(normalize=True).iloc[0])
        if majority < IMBALANCED:
            return None
        return AuditFinding(
            check_id=self.id,
            severity="medium",
            title=f"{self.title}: accuracy on imbalanced data",
            explanation=(
                f"The largest class holds {majority:.1%} of the evaluation rows, so a model that "
                f"always predicts it scores {majority:.3f} accuracy without learning anything. "
                "Accuracy says little here: report balanced accuracy, recall of the rare class, "
                "or PR-AUC."
            ),
            evidence={"metric": metric.name, "majority_share": majority, "baseline": majority},
            repro="\n".join(
                [
                    "# df: your evaluation rows",
                    f"print(df[{inp.target!r}].value_counts(normalize=True))",
                    f"share = df[{inp.target!r}].value_counts(normalize=True).iloc[0]",
                    f"assert share >= {IMBALANCED}",
                ]
            ),
            status="found",
        )

    def _training_rows(
        self,
        inp: AuditInput,
        metric: Metric,
        task: Task,
        claim: ClaimedMetric,
        measured: Interval,
        seed: int,
    ) -> AuditFinding | None:
        """The claim beats the evaluation rows but matches the score on the training rows."""
        if inp.model is None or inp.train is None:
            return None
        if metric.needs == "score" and not _has_proba(inp.model):
            return None
        train = inp.train[inp.train[inp.target].notna()]
        train_preds = _from_model(inp.model, train.drop(columns=[inp.target]), task)
        try:
            on_train = bootstrap(
                metric,
                train[inp.target].to_numpy(),
                train_preds,
                task,
                seed=seed,
                time=_times(train, inp.time_column),
            )
        except ValueError:
            return None
        if on_train.where(claim.value, metric) != "inside":
            return None
        return AuditFinding(
            check_id=self.id,
            severity="high",
            title=f"{self.title}: the claim matches the score on the training rows",
            explanation=(
                f"The claimed {metric.name} {claim.value:.3f} is outside the interval on the "
                f"evaluation rows ({measured.low:.3f} to {measured.high:.3f}) but inside the one "
                f"on the training rows ({on_train.low:.3f} to {on_train.high:.3f}). It looks "
                "measured on rows the model learned from, which says nothing about new rows."
            ),
            evidence={
                "metric": metric.name,
                "claimed_value": claim.value,
                "measured_value": measured.value,
                "measured_ci_low": measured.low,
                "measured_ci_high": measured.high,
                "train_value": on_train.value,
                "train_ci_low": on_train.low,
                "train_ci_high": on_train.high,
                "bootstrap_seed": seed,
                "bootstrap_resamples": RESAMPLES,
            },
            repro=_repro(self.id, inp, seed, model=True, train=True),
            status="found",
        )

    def _tuned_threshold(
        self,
        inp: AuditInput,
        metric: Metric,
        task: Task,
        claim: ClaimedMetric,
        preds: Preds,
        measured: Interval,
        seed: int,
    ) -> AuditFinding | None:
        """The claim beats the 0.5 cut-off but matches the best cut-off picked on these rows."""
        if metric.name not in THRESHOLD_METRICS or task.positive is None or preds.score is None:
            return None
        y = inp.data[inp.target].to_numpy()
        cuts = np.unique(np.quantile(preds.score, np.linspace(0, 1, MAX_THRESHOLDS)))
        negative = task.classes[0]
        best_value, best_cut = max(
            (value(metric, y, Preds(np.where(preds.score >= c, task.positive, negative)), task), c)
            for c in cuts
        )
        half_width = (measured.high - measured.low) / 2
        if abs(claim.value - best_value) > half_width:
            return None
        return AuditFinding(
            check_id=self.id,
            severity="medium",
            title=f"{self.title}: threshold picked on the test rows",
            explanation=(
                f"With the usual 0.5 cut-off the model scores {metric.name} {measured.value:.3f} "
                f"(95% interval {measured.low:.3f} to {measured.high:.3f}), below the claimed "
                f"{claim.value:.3f}. The best cut-off chosen on these same rows ({best_cut:.3f}) "
                f"gives {best_value:.3f}, close to the claim. A cut-off tuned on the test rows "
                "makes the score look better than it will be on new rows; pick it on validation "
                "rows instead."
            ),
            evidence={
                "metric": metric.name,
                "claimed_value": claim.value,
                "value_at_0_5": measured.value,
                "best_threshold": float(best_cut),
                "best_threshold_value": best_value,
                "bootstrap_seed": seed,
            },
            repro=_repro(self.id, inp, seed, model=inp.model is not None, train=False, both=True),
            status="found",
        )
