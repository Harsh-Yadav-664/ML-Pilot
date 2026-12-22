"""Review a declared late input without exposing the final cohort to selection."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter, process_time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.audit import AuditInput, frame_hash, run_audit
from ml.audit.checks.evaluation import _fast_auc

TIMING = "leakage.availability"
CHECKS = [
    TIMING,
    "leakage.target_copy",
    "leakage.train_test_overlap",
    "leakage.preprocessing_fit_on_all",
]


def _validate(df: pd.DataFrame, target: str, time: str, group: str) -> None:
    if df.empty or df[[time, group, target]].isna().any().any() or set(df[target]) != {0, 1}:
        raise ValueError(
            "Each cohort needs complete group/time and binary labels with both classes"
        )
    if (
        not (
            pd.api.types.is_numeric_dtype(df[time])
            or pd.api.types.is_datetime64_any_dtype(df[time])
        )
        or not df[time].is_monotonic_increasing
    ):
        raise ValueError("Use ordered numeric or datetime cutoffs")


def _later(left: pd.DataFrame, right: pd.DataFrame, time: str, group: str) -> None:
    if left[time].max() >= right[time].min() or left[group].isin(right[group]).any():
        raise ValueError("Require strictly later cohorts and disjoint groups")


def _interval(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, groups: pd.Series
) -> tuple[float, float]:
    """Paired resampling of entire entities, never individual repeated rows."""
    codes, keys = pd.factorize(groups)
    if len(keys) < 30:
        raise ValueError("Need 30 independent validation groups")
    blocks = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(259)
    deltas = []
    for _ in range(500):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(keys), size=len(keys))])
        if len(np.unique(y[idx])) == 2:
            deltas.append(_fast_auc(y[idx], a[idx], 1) - _fast_auc(y[idx], b[idx], 1))
    if len(deltas) < 475:
        raise ValueError("Too few usable group bootstrap draws")
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return float(lo), float(hi)


def locked_repair(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    load_final: Callable[[], pd.DataFrame],
    *,
    target: str,
    time: str,
    group: str,
    availability: dict[str, str],
    approve: tuple[str, ...] = (),
    minimum_auc: float = 0.5,
) -> dict[str, Any]:
    """One binary refit with predeclared feature timing. No caller model or saved artifact."""
    if (
        not 0.5 <= minimum_auc <= 1
        or not availability
        or set(availability) & {target, time, group}
        or not set(availability.values()) <= {"before", "after"}
    ):
        raise ValueError("Require feature-only before/after declarations and a valid floor")
    for df in (train, validation):
        _validate(df, target, time, group)
    _later(train, validation, time, group)
    before = run_audit(
        AuditInput(
            data=validation,
            target=target,
            model_inputs=tuple(availability),
            availability=tuple(availability.items()),
        ),
        [TIMING],
    )
    drops = [f.column for f in before.findings if f.status == "found" and f.column]
    result: dict[str, Any] = {
        "proposed": drops,
        "status": "awaiting approval",
        "versions": before.library_versions,
        "floor": minimum_auc,
        "training_hash": frame_hash(train),
        "validation_hash": frame_hash(validation),
    }
    if not drops or set(approve) != set(drops):
        if not drops:
            result["status"] = "no declared repair"
        return result
    keep = [c for c in availability if c not in drops]
    if not keep:
        raise ValueError("No features remain")
    columns = [*keep, time, group, target]

    # Audit before fitting. Reject unresolved leakage or overlap.
    def check(df: pd.DataFrame) -> dict[str, str]:
        audit = run_audit(
            AuditInput(
                data=df[columns],
                train=train[columns],
                target=target,
                time_column=time,
                id_column=group,
                model_inputs=tuple(keep),
                availability=tuple((c, "before") for c in keep),
            ),
            CHECKS,
        )
        return {f.check_id: f.status for f in audit.findings}

    result["kept"] = keep
    result["reaudit"] = check(validation)
    if any(v != "clear" for v in result["reaudit"].values()):
        result["status"] = "unresolved findings"
        return result
    models: dict[str, Any] = {
        "challenger": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "candidate": HistGradientBoostingClassifier(
            max_iter=80, early_stopping=False, random_state=259
        ),
    }
    y = validation[target].to_numpy()
    predictions = {}
    for name, model in models.items():
        start, cpu = perf_counter(), process_time()
        model.fit(train[keep], train[target])
        fitted = perf_counter()
        predictions[name] = model.predict_proba(validation[keep])[:, 1]
        end = perf_counter()
        result[name] = {
            "fit_seconds": fitted - start,
            "batch_seconds": end - fitted,
            "cpu_seconds": process_time() - cpu,
            "auc": _fast_auc(y, predictions[name], 1),
        }
    calibration = run_audit(
        AuditInput(
            data=validation[columns],
            target=target,
            predictions=pd.Series(predictions["candidate"], index=validation.index),
        ),
        ["robustness.calibration"],
    )
    result["calibration_review"] = [
        {"severity": f.severity, "status": f.status, "summary": f.explanation}
        for f in calibration.findings
    ]
    low, high = _interval(y, predictions["candidate"], predictions["challenger"], validation[group])
    result["paired_auc_delta_ci"] = [low, high]
    if low < 0 or result["candidate"]["auc"] < minimum_auc:
        result["status"] = "validation gate failed"
        return result
    final = load_final()
    _validate(final, target, time, group)
    for df in (train, validation):
        _later(df, final, time, group)
    scores = models["candidate"].predict_proba(final[keep])[:, 1]
    result["final_auc"] = _fast_auc(final[target].to_numpy(), scores, 1)
    result["final_hash"] = frame_hash(final)
    result["status"] = "measured" if result["final_auc"] >= minimum_auc else "final floor missed"
    return result
