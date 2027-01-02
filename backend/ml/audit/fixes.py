"""Fix loop (#201): audit, fix, retrain, audit again, and show before and after.

A finding names a fix from a fixed menu; nothing here is written by an LLM.

Corrections change what the score means, so they are applied without asking whether the score
goes up:

- ``drop_column``: a column that leaks (a target copy, an input declared late, an identifier...).
- ``deduplicate``: drop exact duplicate rows from the training and the evaluation rows.
- ``drop_overlap``: drop the evaluation rows that are also training rows, or the same entity.
- ``split_by_time``: the same rows and sizes, with the newest ones for evaluation.
- ``refit_preprocessing``: scale a column again, with the training rows' mean and deviation only.

Improvements change the model, so each must win a paired comparison on folds of the *training*
rows before it is kept (the evaluation rows take no part in that choice):

- ``rebalance``: class weights, judged by balanced error.
- ``slice_feature``: tell the model whether a row is in the group it fails on, judged by loss.
- ``recalibrate``: fit the probabilities on folds of the training rows, judged by log loss.

Modes: **auto** applies the safe ones (``Fix.safe``), **guided** those ``approve(fix)`` accepts, and
**manual** none: it returns the code. Dropping a column on its name or its strength alone, or
rows that may be real repeats, is never automatic: a person has to confirm it. The refitted model
is scored on the evaluation rows once, after every decision.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline

from ml.agents.modes import Mode
from ml.audit.adapters import InProcessModel
from ml.audit.checks.evaluation import METRICS, Task, _eval_preds, value
from ml.audit.runner import run_audit
from ml.audit.types import AuditFinding, AuditInput, AuditRun
from ml.reports.audit import ReportFinding
from ml.validation.leakage import overlap_masks, time_ordered_resplit

Kind = Literal[
    "drop_column",
    "deduplicate",
    "drop_overlap",
    "split_by_time",
    "refit_preprocessing",
    "rebalance",
    "slice_feature",
    "recalibrate",
]
IMPROVEMENTS = ("rebalance", "slice_feature", "recalibrate")  # in the order they are tried
NEW_EVALUATION_ROWS = ("deduplicate", "drop_overlap", "split_by_time")
DROP_COLUMN_CHECKS = (
    "leakage.target_copy",
    "leakage.availability",
    "leakage.id_column",
    "leakage.name_tokens",
    "leakage.post_outcome_features",
    "leakage.single_feature_predictiveness",
)
FOLDS = 5
MAX_SLICES = 3
Z = 1.96


class FixError(RuntimeError):
    """A fix could not be applied or the model could not be refitted; the message says why."""


@dataclass(frozen=True)
class Fix:
    kind: Kind
    check_id: str
    description: str
    code: str  # Python that does the same on your own tables
    column: str | None = None
    conditions: tuple[dict[str, Any], ...] = ()  # the group of a slice_feature

    @property
    def safe(self) -> bool:
        """Applied in auto mode: proven by the data or a declaration, or judged on folds."""
        if self.kind == "drop_column":
            return self.check_id in ("leakage.target_copy", "leakage.availability")
        return self.kind in ("split_by_time", "refit_preprocessing", *IMPROVEMENTS)


@dataclass(frozen=True)
class Trial:
    """An improvement's paired comparison on folds of the training rows."""

    fix: Fix
    metric: str
    gain: float  # mean reduction of the loss per row
    ci95: tuple[float, float]

    @property
    def kept(self) -> bool:
        return self.ci95[0] > 0


@dataclass
class FixReport:
    mode: Mode
    before: AuditRun
    proposed: list[Fix]
    applied: list[Fix] = field(default_factory=list)
    trials: list[Trial] = field(default_factory=list)
    skipped: list[tuple[Fix, str]] = field(default_factory=list)  # chosen, but could not be tried
    after: AuditRun | None = None
    model: Any = None  # the refitted estimator
    feature_columns: list[str] = field(default_factory=list)
    metric: str | None = None
    metric_before: float | None = None
    metric_after: float | None = None
    note: str = ""

    @property
    def code(self) -> str:
        """The fixes as one Python snippet (what manual mode shows)."""
        return "\n".join(f.code for f in self.proposed)

    def summary(self) -> str:
        """Before and after, for a terminal."""
        lines = [f"Mode: {self.mode}. {self.note}"]
        for f in self.proposed:
            state = "applied" if f in self.applied else "not applied"
            for t in (t for t in self.trials if t.fix == f):
                state += f": {t.metric} falls by {t.gain:+.4f} a row on training folds"
                state += f" (95% CI {t.ci95[0]:+.4f} to {t.ci95[1]:+.4f})"
            state += "".join(f": {why}" for s, why in self.skipped if s == f)
            lines.append(f"  [{state}] {f.description}")
        if self.after is not None:
            lines.append(
                f"Problems found: {_problems(self.before)} before, {_problems(self.after)} after."
            )
            if self.metric and self.metric_before is not None and self.metric_after is not None:
                lines.append(
                    f"{self.metric}: {self.metric_before:.4f} before, {self.metric_after:.4f} after "
                    "(refitted model, evaluation rows scored once)."
                )
        return "\n".join(lines)

    __str__ = summary

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:  # what a notebook shows
        p.text(self.summary())


def _problems(run: AuditRun) -> int:
    return sum(f.status == "found" and f.severity != "info" for f in run.findings)


def _fix_for(f: AuditFinding | ReportFinding, time_column: str | None) -> Fix | None:
    """The menu fix a proven finding calls for, if there is one."""
    check, col = f.check_id, f.column
    if check in DROP_COLUMN_CHECKS and col:
        code = f"df = df.drop(columns=[{col!r}]); train_df = train_df.drop(columns=[{col!r}])"
        return Fix("drop_column", check, f"Drop {col!r}: {f.title}", code, col)
    if check == "leakage.duplicate_rows":
        code = "df = df.drop_duplicates(); train_df = train_df.drop_duplicates()"
        return Fix("deduplicate", check, "Drop exact duplicate rows", code)
    if check == "leakage.train_test_overlap":
        code = "df = df.merge(train_df, how='left', indicator=True).query(\"_merge == 'left_only'\").drop(columns='_merge')"
        if f.evidence.get("id_column"):
            key = f.evidence["id_column"]
            code = f"df = df[~df[{key!r}].isin(train_df[{key!r}])]"
        return Fix("drop_overlap", check, "Drop evaluation rows the model was trained on", code)
    if check == "leakage.random_split_time_order" and time_column:
        code = (
            f"rows = pd.concat([train_df, df]).sort_values({time_column!r})\n"
            "train_df, df = rows.iloc[:len(train_df)], rows.iloc[len(train_df):]"
        )
        return Fix("split_by_time", check, "Train on the oldest rows, evaluate the newest", code)
    if check == "leakage.preprocessing_fit_on_all" and col:
        code = (
            f"mean, std = train_df[{col!r}].mean(), train_df[{col!r}].std(ddof=0)\n"
            f"for t in (train_df, df): t[{col!r}] = (t[{col!r}] - mean) / std  # and when scoring"
        )
        what = f"Scale {col!r} with the training rows only"
        return Fix("refit_preprocessing", check, what, code, col)
    if check == "evaluation.metric_misuse" and "majority_share" in f.evidence:
        code = "model.set_params(class_weight='balanced').fit(train_df[features], train_df[target])"
        return Fix("rebalance", check, "Weight the classes equally in training", code)
    if check == "slices.discovery" and f.evidence.get("conditions"):
        code = f"df['in_slice'] = {f.evidence['filter']}; train_df['in_slice'] = {f.evidence['filter'].replace('df[', 'train_df[')}"
        what = f"Tell the model when a row is in the group it fails on: {f.evidence['filter']}"
        return Fix("slice_feature", check, what, code, conditions=tuple(f.evidence["conditions"]))
    if check == "robustness.calibration":
        code = (
            "model = CalibratedClassifierCV(model, cv=5).fit(train_df[features], train_df[target])"
        )
        return Fix("recalibrate", check, "Recalibrate the probabilities", code)
    return None


def propose_fixes(
    findings: AuditRun | Iterable[AuditFinding | ReportFinding], time_column: str | None = None
) -> list[Fix]:
    """The menu fixes the audit's proven findings call for, one per column, group or action."""
    if isinstance(findings, AuditRun):
        return propose_fixes(findings.findings, findings.time_column)
    out: list[Fix] = []
    for f in findings:  # most severe groups come first
        # a report keeps only the findings that were found
        found = isinstance(f, ReportFinding) or f.status == "found"
        fix = _fix_for(f, time_column) if found else None
        if (
            fix
            and fix.kind == "slice_feature"
            and sum(o.kind == fix.kind for o in out) >= MAX_SLICES
        ):
            continue
        if fix and not any(
            (o.kind, o.column, o.conditions) == (fix.kind, fix.column, fix.conditions) for o in out
        ):
            out.append(fix)
    return out


# ---- corrections: the tables ------------------------------------------------------------------


def _correct(inp: AuditInput, fixes: Sequence[Fix]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training and evaluation rows with the chosen corrections applied."""
    assert inp.train is not None
    train, data = inp.train, inp.data
    kinds = {f.kind for f in fixes}
    drop = [f.column for f in fixes if f.kind == "drop_column" and f.column]
    if inp.time_column in drop and "split_by_time" in kinds:
        raise FixError(f"the time column {inp.time_column!r} cannot be dropped before the split")
    if "split_by_time" in kinds:
        assert inp.time_column is not None
        train, data = time_ordered_resplit(train, data, inp.time_column)
    train, data = (t.drop(columns=[c for c in drop if c in t.columns]) for t in (train, data))
    for col in (
        f.column for f in fixes if f.kind == "refit_preprocessing" and f.column not in drop
    ):
        mean, std = train[col].mean(), train[col].std(ddof=0) or 1.0
        train, data = (t.assign(**{str(col): (t[col] - mean) / std}) for t in (train, data))
    if "deduplicate" in kinds:
        train, data = train.drop_duplicates(), data.drop_duplicates()
    if "drop_overlap" in kinds:
        ids = inp.id_column if inp.id_column in data.columns else None
        masks = overlap_masks(train, data, inp.target, ids)
        seen = np.zeros(len(data), dtype=bool)
        for key in ("exact", "near_only", "same_id"):
            if key in masks:
                seen |= np.asarray(masks[key])
        data = data[~seen]
    if data.empty or train.empty:
        raise FixError("no rows are left after the fixes")
    return train.reset_index(drop=True), data.reset_index(drop=True)


# ---- improvements: the model ------------------------------------------------------------------


class SliceFlag(TransformerMixin, BaseEstimator):
    """Adds one 0/1 column: is the row in this group (``conditions`` from the slice finding)?"""

    def __init__(self, conditions: tuple[dict[str, Any], ...] = (), name: str = "in_slice") -> None:
        self.conditions = conditions
        self.name = name

    def fit(self, X: pd.DataFrame, y: Any = None) -> SliceFlag:
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        inside = np.ones(len(X), dtype=bool)
        for c in self.conditions:
            col = X[c["column"]]
            if "equals" in c:
                inside &= (col == c["equals"]).to_numpy()
                continue
            if c["low"] is not None:
                inside &= (col >= c["low"]).to_numpy()
            if c["high"] is not None:
                inside &= (col < c["high"]).to_numpy()
        return X.assign(**{self.name: inside.astype(float)})


def _balanced(estimator: Any) -> Any | None:
    """A copy with balanced class weights, or None when the model has no such setting."""
    new = clone(estimator)
    names = [p for p in new.get_params() if p == "class_weight" or p.endswith("__class_weight")]
    return new.set_params(**dict.fromkeys(names, "balanced")) if names else None


def _improved(fix: Fix, estimator: Any, rows: int, number: int) -> Any | None:
    if fix.kind == "rebalance":
        return _balanced(estimator)
    if fix.kind == "slice_feature":
        return make_pipeline(SliceFlag(fix.conditions, f"in_slice_{number}"), clone(estimator))
    if not hasattr(estimator, "predict_proba"):
        return None
    return CalibratedClassifierCV(
        clone(estimator), method="isotonic" if rows >= 5000 else "sigmoid", cv=3
    )


def _row_loss(kind: Kind, task: Task, estimator: Any) -> tuple[str, str]:
    if task.regression:
        return "squared error", "predict"
    if kind == "rebalance":
        return "balanced error", "predict"
    if hasattr(estimator, "predict_proba"):
        return "log loss", "predict_proba"
    return "error", "predict"


def _losses(name: str, out: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    if name == "squared error":
        return (out - y) ** 2
    if name == "log loss":
        picked = out[np.arange(len(y)), np.searchsorted(classes, y)]
        return -np.log(np.clip(picked, 1e-6, 1))
    wrong = (out != y).astype(float)
    if name == "error":
        return wrong
    counts = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(dtype=float)
    return wrong * len(y) / (len(classes) * counts)


def _trial(
    fix: Fix, current: Any, candidate: Any, train: pd.DataFrame, kept: list[str], inp: AuditInput
) -> Trial:
    """Both models on the same folds of the training rows; time-ordered when there is a time."""
    y = train[inp.target].to_numpy()
    task = Task.of(train[inp.target])
    name, method = _row_loss(fix.kind, task, current)
    splits: list[tuple[np.ndarray, np.ndarray]]
    if inp.time_column in train.columns:
        train = train.sort_values(str(inp.time_column), kind="stable")
        y = train[inp.target].to_numpy()
        splits = list(TimeSeriesSplit(FOLDS).split(train))
    elif task.regression:
        splits = list(KFold(FOLDS, shuffle=True, random_state=0).split(train))
    else:
        splits = list(StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(train, y))
    diffs = []
    for fit, held in splits:
        losses = []
        for model in (current, candidate):
            m = clone(model).fit(train[kept].iloc[fit], y[fit])
            out = np.asarray(getattr(m, method)(train[kept].iloc[held]))
            losses.append(_losses(name, out, y[held], np.unique(y[fit])))
        diffs.append(losses[0] - losses[1])
    d = np.concatenate(diffs)
    half = Z * float(d.std(ddof=1)) / np.sqrt(len(d))
    mean = float(d.mean())
    return Trial(fix, name, mean, (mean - half, mean + half))


# ---- the loop ---------------------------------------------------------------------------------


def _metric(inp: AuditInput) -> tuple[str, float] | None:
    task = Task.of(inp.data[inp.target], inp.predictions)
    preds = _eval_preds(inp, task)
    if preds is None:
        return None
    name = (
        "r2"
        if task.regression
        else "roc_auc"
        if task.positive is not None and preds.score is not None
        else "accuracy"
    )
    try:
        return name, value(METRICS[name], inp.data[inp.target].to_numpy(), preds, task)
    except ValueError:
        return None


def fix_and_reaudit(
    inp: AuditInput,
    mode: Mode = "auto",
    *,
    approve: Callable[[Fix], bool] | None = None,
    checks: list[str] | None = None,
    seed: int = 0,
) -> FixReport:
    """Audit ``inp``, apply fixes by ``mode``, refit the model on the fixed training rows, audit
    again. Needs the model (a scikit-learn estimator) and the training rows to refit; without
    them, use ``manual`` mode: the fixes are proposed and not applied."""
    if mode == "guided" and approve is None:
        raise ValueError("guided mode needs an approve function")
    before = run_audit(inp, checks, seed=seed)
    report = FixReport(mode, before, propose_fixes(before))
    first = _metric(inp)
    if first:
        report.metric, report.metric_before = first
    if mode == "manual" or not report.proposed:
        report.note = "No fix applied." if report.proposed else "The audit proposed no fix."
        return report
    chosen = [f for f in report.proposed if (f.safe if mode == "auto" else approve and approve(f))]
    if not chosen:
        report.note = (
            "These suggestions need guided review." if mode == "auto" else "No fix was approved."
        )
        return report

    estimator: Any = getattr(inp.model, "model", None)
    features = getattr(inp.model, "feature_columns", None)
    if inp.train is None or estimator is None or not features or not hasattr(estimator, "fit"):
        raise FixError(
            "refitting needs the training rows and a scikit-learn estimator with known feature columns"
        )
    train, data = _correct(inp, chosen)
    kept = [c for c in features if c in train.columns]
    if not kept:
        raise FixError("no feature is left after the fixes")
    applied = [f for f in chosen if f.kind not in IMPROVEMENTS]
    try:
        current = clone(estimator)
        for kind in IMPROVEMENTS:
            for fix in (f for f in chosen if f.kind == kind):
                if any(c["column"] not in kept for c in fix.conditions):
                    report.skipped.append((fix, "the group uses a column the model does not read"))
                    continue
                candidate = _improved(fix, current, len(train), len(report.trials))
                if candidate is None:
                    report.skipped.append((fix, "this model has no such setting"))
                    continue
                trial = _trial(fix, current, candidate, train, kept, inp)
                report.trials.append(trial)
                if trial.kept:
                    current = candidate
                    applied.append(fix)
        if applied:
            current.fit(train[kept], train[inp.target])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise FixError(f"the model could not be refitted after the fixes: {exc}") from exc
    if not applied:
        report.note = "No improvement won its comparison on the training folds; nothing changed."
        return report
    adapter = InProcessModel(current, kept)
    fixed = replace(
        inp,
        data=data,
        predictions=pd.Series(adapter.predict(data), index=data.index, name="prediction"),
        model=adapter,
        train=train,
        claimed_metric=None,  # the old claim described the old model
        time_column=inp.time_column if inp.time_column in data.columns else None,
        id_column=inp.id_column if inp.id_column in data.columns else None,
        sensitive_columns=tuple(c for c in inp.sensitive_columns if c in data.columns),
        model_inputs=tuple(c for c in inp.model_inputs if c in kept),
        availability=tuple((c, r) for c, r in inp.availability if c in data.columns),
        row_use=None,  # it listed the old rows
    )
    report.applied = applied
    report.model, report.feature_columns = current, kept
    report.after = run_audit(fixed, checks, seed=seed)
    after = _metric(fixed)
    if after:
        report.metric_after = after[1]
    report.note = "Refitted on the fixed training rows; the score is the refitted model on the fixed evaluation rows, computed once."
    changed = [f.kind for f in applied if f.kind in NEW_EVALUATION_ROWS]
    if changed:
        report.note += (
            f" The two scores are not directly comparable: {', '.join(changed)} changed which rows "
            "are evaluated."
        )
    return report
