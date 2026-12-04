"""The comparison models of the builder benchmark that are not MLPilot's or AutoGluon's (#197).

``lgbm_default``  LightGBM with its default parameters, fitted on train + validation rows.
``lgbm_tuned``    LightGBM whose parameters are chosen by random search **on the validation rows**
                  (fit on train, early-stopped and scored on validation); the winner is refit on
                  train + validation. The test rows are never given to this module's fits.
``tabicl``        TabICL, a pretrained tabular foundation model, if installed (CPU only here).

All three read the table through MLPilot's own ``model_frame`` (numbers as floats, text as
categories), so the comparison with MLPilot's LightGBM baseline is about the model, not the parsing.
"""

from __future__ import annotations

import importlib.metadata
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score

from ml.features.table_baseline import model_frame

EARLY_STOP = 50
MAX_TREES = 2000
TABICL_MAX_ROWS = 20_000  # TabICL on a CPU is slow beyond this; a larger table is "not available"


class Unavailable(ValueError):
    """The method cannot run this task here (not installed, not supported): reported, not hidden."""


def features(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    return model_frame(frame.drop(columns=[target]))


def lgbm_model(task: str, seed: int, **params: Any) -> Any:
    cls = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
    return cls(random_state=seed, verbose=-1, **params)


def full_proba(model: Any, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Class probabilities with one column per class, also when a class had no training row."""
    raw = np.asarray(model.predict_proba(X))
    if n_classes == 2:
        return raw[:, 1] if raw.shape[1] == 2 else np.zeros(len(X))
    out = np.zeros((len(X), n_classes))
    out[:, [int(c) for c in model.classes_]] = raw
    return out


def predict(model: Any, X: pd.DataFrame, task: str, n_classes: int) -> np.ndarray:
    if task == "regression":
        return np.asarray(model.predict(X), dtype="float64")
    return full_proba(model, X, n_classes)


def val_loss(task: str, y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """The validation loss a tuning trial is judged by (lower is better); the same metric the
    benchmark scores on test: ROC-AUC, log loss or RMSE."""
    if task == "regression":
        return float(np.sqrt(mean_squared_error(y, pred)))
    if task == "multiclass":
        return float(log_loss(y, pred, labels=np.arange(n_classes)))
    return 1.0 - float(roc_auc_score(y, pred))


def lgbm_default(
    frame: pd.DataFrame, target: str, fit: np.ndarray, test: np.ndarray, task: str, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    X, y = features(frame, target), frame[target].to_numpy()
    n_classes = int(frame[target].nunique()) if task != "regression" else 0
    model = lgbm_model(task, seed).fit(X.iloc[fit], y[fit])
    pred = predict(model, X.iloc[test], task, n_classes)
    return pred, {"name": "LightGBM", "version": lgb.__version__, "params": "library defaults"}


def sample_params(rng: np.random.Generator) -> dict[str, Any]:
    """One random-search draw (the first trial of a search is the defaults, not a draw)."""
    return {
        "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
        "num_leaves": int(np.exp(rng.uniform(np.log(4), np.log(256)))),
        "min_child_samples": int(rng.integers(2, 100)),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "subsample_freq": 1,
        "colsample_bytree": float(rng.uniform(0.4, 1.0)),
        "reg_alpha": float(np.exp(rng.uniform(np.log(1e-8), np.log(10.0)))),
        "reg_lambda": float(np.exp(rng.uniform(np.log(1e-8), np.log(10.0)))),
    }


def lgbm_tuned(
    frame: pd.DataFrame,
    target: str,
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    task: str,
    seed: int,
    trials: int,
    seconds: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Random search on the validation rows, then one refit on train + validation."""
    X, y = features(frame, target), frame[target].to_numpy()
    n_classes = int(frame[target].nunique()) if task != "regression" else 0
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    best: tuple[float, dict[str, Any], int] | None = None
    done = 0
    for trial in range(trials):
        if trial and time.monotonic() - started > seconds:
            break
        params = {} if trial == 0 else sample_params(rng)
        model = lgbm_model(task, seed, n_estimators=MAX_TREES, **params)
        model.fit(
            X.iloc[train],
            y[train],
            eval_set=[(X.iloc[val], y[val])],
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        loss = val_loss(task, y[val], predict(model, X.iloc[val], task, n_classes), n_classes)
        done += 1
        if best is None or loss < best[0]:
            best = (loss, params, max(10, int(model.best_iteration_ or MAX_TREES)))
    assert best is not None
    loss, params, trees = best
    final = lgbm_model(task, seed, n_estimators=trees, **params)
    fit = np.sort(np.concatenate([train, val]))
    final.fit(X.iloc[fit], y[fit])
    pred = predict(final, X.iloc[test], task, n_classes)
    return pred, {
        "name": "LightGBM",
        "version": lgb.__version__,
        "tuned_on": "validation rows only",
        "trials": done,
        "trials_budget": trials,
        "tune_seconds_budget": seconds,
        "best_validation_loss": round(loss, 5),
        "best_params": params,
        "n_estimators": trees,
    }


def tabicl_scores(
    frame: pd.DataFrame, target: str, fit: np.ndarray, test: np.ndarray, task: str, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """TabICL (pretrained, in-context; no gradient step on the data), or ``Unavailable``."""
    try:
        from tabicl import TabICLClassifier, TabICLRegressor
    except ImportError as e:
        raise Unavailable("tabicl is not installed (pip install tabicl)") from e
    if len(fit) > TABICL_MAX_ROWS:
        raise Unavailable(f"more than {TABICL_MAX_ROWS} rows; not run on a CPU")
    X, y = features(frame, target), frame[target].to_numpy()
    n_classes = int(frame[target].nunique()) if task != "regression" else 0
    cls = TabICLRegressor if task == "regression" else TabICLClassifier
    model = cls(random_state=seed, device="cpu").fit(X.iloc[fit], y[fit])
    pred = predict(model, X.iloc[test], task, n_classes)
    return pred, {"name": "TabICL", "version": importlib.metadata.version("tabicl")}
