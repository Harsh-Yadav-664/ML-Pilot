"""Fix loop (#201): audit, fix, retrain, audit again, and show before and after.

A finding names a fix from a fixed menu; nothing here is written by an LLM:

- ``drop_column``: review a suspected leak (target copy, identifier, name token,
  post-outcome column, one column that predicts the label alone).
- ``deduplicate``: drop exact duplicate rows from the training and evaluation rows.

Modes: **auto** only drops confirmed target copies, **guided** applies those ``approve(fix)`` accepts,
**manual** applies nothing and only returns the code. After the fixes, a copy of the user's
scikit-learn estimator is refitted on the fixed training rows only and the audit is run again on
the fixed evaluation rows. The test score of the refitted model is computed once, after all
decisions; the fixes are chosen from the audit's findings, never from that score. Fixes outside
the menu (refit preprocessing inside folds, recalibrate, rebalance, slice features) are not built.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from sklearn.base import clone

from ml.audit.adapters import InProcessModel
from ml.audit.checks.evaluation import METRICS, Task, _eval_preds, value
from ml.audit.runner import run_audit
from ml.audit.types import AuditFinding, AuditInput, AuditRun

Mode = Literal["auto", "guided", "manual"]
DROP_COLUMN_CHECKS = (
    "leakage.target_copy",
    "leakage.id_column",
    "leakage.name_tokens",
    "leakage.post_outcome_features",
    "leakage.single_feature_predictiveness",
)
DEDUPLICATE_CHECKS = ("leakage.duplicate_rows",)


class FixError(RuntimeError):
    """A fix could not be applied or the model could not be refitted; the message says why."""


@dataclass(frozen=True)
class Fix:
    kind: Literal["drop_column", "deduplicate"]
    check_id: str
    description: str
    code: str  # pandas that does the same on your own tables
    column: str | None = None


@dataclass
class FixReport:
    mode: Mode
    before: AuditRun
    proposed: list[Fix]
    applied: list[Fix] = field(default_factory=list)
    after: AuditRun | None = None
    metric: str | None = None
    metric_before: float | None = None
    metric_after: float | None = None
    note: str = ""

    @property
    def code(self) -> str:
        """The fixes as one pandas snippet (what manual mode shows)."""
        return "\n".join(f.code for f in self.proposed)


def propose_fixes(run: AuditRun) -> list[Fix]:
    """The menu fixes the audit's proven findings call for, one per column or action."""
    out: list[Fix] = []
    seen: set[tuple[str, str | None]] = set()

    def add(f: AuditFinding, fix: Fix) -> None:
        if (fix.kind, fix.column) not in seen:
            seen.add((fix.kind, fix.column))
            out.append(fix)

    for f in run.findings:
        if f.status != "found":
            continue
        if f.check_id in DROP_COLUMN_CHECKS and f.column:
            col = f.column
            add(
                f,
                Fix(
                    "drop_column",
                    f.check_id,
                    f"Drop {col!r}: {f.title}",
                    f"df = df.drop(columns=[{col!r}]); train_df = train_df.drop(columns=[{col!r}])",
                    col,
                ),
            )
        elif f.check_id in DEDUPLICATE_CHECKS:
            add(
                f,
                Fix(
                    "deduplicate",
                    f.check_id,
                    "Drop exact duplicate rows",
                    "df = df.drop_duplicates(); train_df = train_df.drop_duplicates()",
                ),
            )
    return out


def _apply(frame: pd.DataFrame | None, fixes: list[Fix]) -> pd.DataFrame | None:
    if frame is None:
        return None
    for fix in fixes:
        if fix.kind == "drop_column" and fix.column in frame.columns:
            frame = frame.drop(columns=[fix.column])
        elif fix.kind == "deduplicate":
            frame = frame.drop_duplicates()
    return frame


def _metric(inp: AuditInput) -> tuple[str, float] | None:
    task = Task.of(inp.data[inp.target])
    preds = _eval_preds(inp, task)
    if preds is None:
        return None
    name = (
        "r2"
        if task.regression
        else "roc_auc"
        if task.positive and preds.score is not None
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
    them the fixes are proposed and not applied."""
    before = run_audit(inp, checks, seed=seed)
    report = FixReport(mode, before, propose_fixes(before))
    first = _metric(inp)
    if first:
        report.metric, report.metric_before = first
    if mode == "manual" or not report.proposed:
        report.note = "No fix applied." if mode == "manual" else "The audit proposed no fix."
        return report
    if mode == "guided" and approve is None:
        raise ValueError("guided mode needs an approve function")
    chosen = (
        [f for f in report.proposed if f.check_id == "leakage.target_copy"]
        if mode == "auto"
        else [f for f in report.proposed if approve and approve(f)]
    )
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
    data = _apply(inp.data, chosen)
    train = _apply(inp.train, chosen)
    assert data is not None and train is not None
    kept = [c for c in features if c in train.columns]
    try:
        fitted = clone(estimator).fit(train[kept], train[inp.target])
    except (ValueError, KeyError, TypeError) as exc:
        raise FixError(
            f"the model could not be refitted without the changed columns: {exc}"
        ) from exc
    adapter = InProcessModel(fitted, kept)
    fixed = AuditInput(
        data=data,
        target=inp.target,
        predictions=pd.Series(adapter.predict(data), index=data.index, name="prediction"),
        model=adapter,
        train=train,
        time_column=inp.time_column,
        claimed_metric=None,  # the old claim described the old model
        id_column=inp.id_column if inp.id_column in data.columns else None,
        sensitive_columns=tuple(c for c in inp.sensitive_columns if c in data.columns),
    )
    report.applied = chosen
    report.after = run_audit(fixed, checks, seed=seed)
    after = _metric(fixed)
    if after:
        report.metric_after = after[1]
    report.note = "Refitted on the fixed training rows; the score is the refitted model on the fixed evaluation rows, computed once."
    return report
