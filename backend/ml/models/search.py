"""Budgeted, CPU-first model search (#199): a strong model within a time limit the person sets.

Given the feature table a run ended with and its train and validation rows, ``search`` tries a
small portfolio of hand-picked LightGBM and CatBoost configurations (``PORTFOLIO``) by successive
halving, then averages the best few:

* **Rungs.** Every configuration is fitted with at most ``RUNGS[0]`` trees, stopped early on the
  validation rows. The better half (never fewer than ``ENSEMBLE_MAX``) goes on to the next rung,
  which allows more trees, and so on. A configuration that stopped early below its cap has
  converged and is not fitted again.
* **Ensemble.** The fitted models are ranked by the task's metric on the validation rows
  (``TaskKind.fold_score``: PR-AUC, MAE or log loss). The final model is the plain average of the
  best 1, 2 or 3 of them, whichever average scores best on the validation rows (a tie goes to
  fewer models).
* **Refit.** The chosen members are refit on train + validation rows with the number of trees
  they stopped at, as the run's single LightGBM is (``run_loop.refit_on_train_val``).

Every fit trains on training rows and is stopped early and scored on validation rows. The test
rows are not given to this module: the caller scores them once, after it returns. Because the
models are chosen on the validation rows, their validation scores are selection scores (on the
optimistic side), and the record says so.

The time budget is a deadline. No fit starts after it and a fit in progress stops at it (a
callback in LightGBM and CatBoost) and keeps the trees it has. The time the refit will need (the
measured fit time of the current best models, scaled to the larger data) is held back from the
search. A member whose refit would pass the deadline keeps its train-only model, and the record
says which. The record holds the wall time and the CPU time used. The deadline is checked after
every boosting iteration, so a single iteration that is slow (a very large table, or a machine
busy with other work) can carry a fit past it by that iteration's time.
"""

from __future__ import annotations

import importlib.metadata
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.features.baseline import LGBM_PARAMS
from ml.metrics.kinds import UNSEEN, TaskKind
from ml.models.engines import CatBoostModel

Engine = Literal["lightgbm", "catboost"]
Clock = Callable[[], float]


@dataclass(frozen=True)
class Config:
    name: str
    engine: Engine
    params: dict[str, Any] = field(hash=False)


_BASE = {k: v for k, v in LGBM_PARAMS.items() if k != "n_estimators"}

# Hand-picked, not tuned on any benchmark: the run's own LightGBM, three common variations of it
# (larger trees, extremely randomised trees, small regularised trees) and three CatBoost depths.
# The engines alternate, so a short budget still tries both.
PORTFOLIO: tuple[Config, ...] = (
    Config("lgbm_mlpilot", "lightgbm", dict(_BASE)),
    Config("catboost_d6", "catboost", {"depth": 6, "learning_rate": 0.05}),
    Config(
        "lgbm_large",
        "lightgbm",
        {**_BASE, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 5},
    ),
    Config("catboost_d4", "catboost", {"depth": 4, "learning_rate": 0.08, "l2_leaf_reg": 5.0}),
    Config("lgbm_extra_trees", "lightgbm", {**_BASE, "num_leaves": 31, "extra_trees": True}),
    Config("catboost_d8", "catboost", {"depth": 8, "learning_rate": 0.03}),
    Config(
        "lgbm_small",
        "lightgbm",
        {**_BASE, "num_leaves": 7, "min_child_samples": 40, "reg_lambda": 5.0},
    ),
)
RUNGS: tuple[int, ...] = (150, 600, 3000)  # the most trees a fit may grow, per rung
ETA = 2  # each rung keeps 1/ETA of the configurations (but never fewer than ENSEMBLE_MAX)
ENSEMBLE_MAX = 3
EARLY_STOPPING_ROUNDS = 50
REFIT_SAFETY = 1.25  # the refit's time is estimated from the fit's time with this margin
MIN_TREES = 10  # as run_loop.refit_on_train_val
CATBOOST_EVAL = {"binary": "PRAUC", "regression": "MAE", "multiclass": "MultiClass"}

_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}


class SearchError(ValueError):
    """No model could be fitted (for example a budget that ended before the first fit)."""


def parse_budget(value: str | float) -> float:
    """Seconds from ``300``, ``"90s"``, ``"5m"``, ``"1.5h"``. Raises ValueError otherwise."""
    if isinstance(value, int | float) and not isinstance(value, bool):  # True is not 1 second
        seconds = float(value)
    else:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", str(value).lower())
        if m is None:
            raise ValueError(f"A time budget is like 90s, 5m or 1h (seconds if no unit): {value!r}")
        seconds = float(m[1]) * _UNITS[m[2]]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"A time budget must be more than 0 seconds: {value!r}")
    return seconds


class _Deadline:
    def __init__(self, at: float, clock: Clock) -> None:
        self.at, self.clock, self.fired = at, clock, False

    def passed(self) -> bool:
        return self.clock() >= self.at

    # LightGBM: a callback after each iteration; stopping keeps every tree grown so far
    def lightgbm(self) -> Callable[[Any], None]:
        def stop(env: Any) -> None:
            if self.passed():
                self.fired = True
                raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

        return stop

    # CatBoost: an object whose after_iteration returns False to stop
    def after_iteration(self, info: Any) -> bool:
        if self.passed():
            self.fired = True
            return False
        return True


@dataclass
class Fitted:
    """One fit of one configuration, trained on the training rows."""

    config: Config
    rung: int
    cap: int
    model: Any = field(repr=False)
    trees: int  # the trees it predicts with
    score: float  # the task's metric on the validation rows
    seconds: float
    stopped_by: Literal["early_stopping", "cap", "budget"]
    val_pred: np.ndarray = field(repr=False)

    @property
    def converged(self) -> bool:
        return self.stopped_by == "early_stopping"

    @property
    def grown(self) -> int:
        """The trees the fit grew (early stopping grows some past the best before it stops)."""
        if self.stopped_by == "cap":
            return self.cap
        if self.stopped_by == "early_stopping":
            return min(self.cap, self.trees + EARLY_STOPPING_ROUNDS)
        return self.trees

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.name,
            "engine": self.config.engine,
            "rung": self.rung,
            "max_trees": self.cap,
            "trees": self.trees,
            "val_score": round(self.score, 6),
            "seconds": round(self.seconds, 3),
            "stopped_by": self.stopped_by,
        }


class Ensemble:
    """The plain average of the members' predictions (probabilities, or values for regression)."""

    def __init__(self, models: list[Any], kind: TaskKind) -> None:
        self.models, self.kind = models, kind
        if kind.task == "binary":
            self.classes_ = np.array([0, 1])
        elif kind.task == "multiclass":
            self.classes_ = np.arange(len(kind.classes))

    def _mean(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([self.kind.predict(m, X) for m in self.models], axis=0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self._mean(X)
        return np.column_stack([1.0 - p, p]) if self.kind.task == "binary" else p

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = self._mean(X)
        if self.kind.task == "regression":
            return p
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


@dataclass
class SearchResult:
    model: Ensemble = field(
        repr=False
    )  # the members refit on train + validation where time allowed
    members: list[Fitted]
    refit: list[bool]  # per member: refit on train + validation (else the train-only model)
    val_score: float  # the ensemble's validation score (a selection score)
    val_pred: np.ndarray = field(repr=False)  # the train-only ensemble's validation predictions
    trials: list[Fitted]
    kind: TaskKind
    budget_seconds: float
    wall_seconds: float
    cpu_seconds: float
    stop_reason: Literal["completed", "budget"]

    def record(self) -> dict[str, Any]:
        """What the run stores: the budget, the time and CPU used, every fit, and the ensemble."""
        return {
            "method": (
                f"successive halving over {len(PORTFOLIO)} configurations (rungs of at most "
                f"{', '.join(map(str, RUNGS))} trees, each rung keeps 1/{ETA}, at least "
                f"{ENSEMBLE_MAX}); every fit trained on the training rows and stopped early on the "
                "validation rows; the ensemble is the average of the best 1 to "
                f"{ENSEMBLE_MAX} models on the validation rows; members refit on train + "
                "validation rows"
            ),
            "metric": self.kind.metric,
            "higher_is_better": self.kind.higher_is_better,
            "budget_seconds": self.budget_seconds,
            "wall_seconds": round(self.wall_seconds, 3),
            "cpu_seconds": round(self.cpu_seconds, 3),
            "stop_reason": self.stop_reason,
            "trials": [t.to_dict() for t in self.trials],
            "ensemble": {
                "members": [
                    {**m.to_dict(), "params": m.config.params, "refit_on_train_val": r}
                    for m, r in zip(self.members, self.refit, strict=True)
                ],
                "val_score": round(self.val_score, 6),
            },
            "selection_note": (
                "validation scores chose the models, so they are selection scores (optimistic), "
                "not estimates; the test rows were not used by the search"
            ),
            "engines": {
                "lightgbm": lgb.__version__,
                "catboost": importlib.metadata.version("catboost"),
            },
        }


def _better(kind: TaskKind, a: float, b: float) -> bool:
    return a > b if kind.higher_is_better else a < b


def _fit(
    config: Config,
    cap: int,
    X: pd.DataFrame,
    y: np.ndarray,
    rows: np.ndarray,
    val: np.ndarray | None,
    kind: TaskKind,
    seed: int,
    deadline: _Deadline,
) -> tuple[Any, int]:
    """One model of ``config`` with at most ``cap`` trees, trained on ``rows``; stopped early on
    ``val`` if given. Returns the model and the trees it predicts with."""
    if config.engine == "lightgbm":
        model = kind.estimator({**config.params, "n_estimators": cap}, seed)
        callbacks = [deadline.lightgbm()]
        more: dict[str, Any] = {}
        if val is not None:
            callbacks.insert(0, lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False))
            more = {"eval_set": [(X.iloc[val], y[val])], "eval_metric": kind.eval_metric}
        model.fit(X.iloc[rows], y[rows], callbacks=callbacks, **more)
        trees = int(model.best_iteration_ or model.booster_.current_iteration())
        return model, trees
    loss = {"binary": "Logloss", "multiclass": "MultiClass"}.get(kind.task)
    if kind.task == "regression":
        loss = "Tweedie:variance_power=1.5" if kind.objective == "tweedie" else "RMSE"
    model = CatBoostModel(
        task=kind.task,
        iterations=cap,
        loss_function=loss,
        eval_metric=CATBOOST_EVAL[kind.task],
        random_state=seed,
        **config.params,
    )
    eval_set = (X.iloc[val], y[val]) if val is not None else None
    model.fit(
        X.iloc[rows],
        y[rows],
        eval_set=eval_set,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS if val is not None else None,
        callbacks=[deadline],
    )
    return model, model.n_trees_


def search(
    frame: pd.DataFrame,
    y: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
    *,
    budget_seconds: float,
    kind: TaskKind | None = None,
    seed: int = 42,
    portfolio: tuple[Config, ...] = PORTFOLIO,
    rungs: tuple[int, ...] = RUNGS,
    clock: Clock = time.monotonic,
) -> SearchResult:
    """The search, the ensemble and the refit, within ``budget_seconds`` (see the module text).

    ``train`` and ``val`` are row positions of ``frame``; no other row is read."""
    started, cpu_started = clock(), time.process_time()
    end = started + budget_seconds
    kind = kind or TaskKind()
    y = np.asarray(y)
    train = np.asarray(train)[y[train] != UNSEEN]
    val = np.asarray(val)[y[val] != UNSEEN]  # a class the training rows lack cannot be scored
    refit_rows = np.sort(np.concatenate([train, val]))
    ratio = len(refit_rows) / max(1, len(train))
    if len(np.unique(y[train])) < 2:  # CatBoost (and LightGBM multiclass) refuse both of these
        raise SearchError("every training row has the same target value: nothing to learn")
    if all(frame.iloc[train, i].nunique(dropna=False) < 2 for i in range(frame.shape[1])):
        raise SearchError("every feature has one value only on the training rows")

    best: dict[str, Fitted] = {}  # per configuration, its best fit so far
    trials: list[Fitted] = []
    stop_reason: Literal["completed", "budget"] = "completed"

    def ranked() -> list[Fitted]:
        return sorted(best.values(), key=lambda f: -f.score if kind.higher_is_better else f.score)

    def choose() -> tuple[list[Fitted], float, np.ndarray]:
        """The ensemble: the average of the best k on the validation rows, k = 1 to
        ENSEMBLE_MAX, whichever scores best there (a tie goes to the smaller k)."""
        top = ranked()[:ENSEMBLE_MAX]
        chosen, chosen_score, chosen_pred = top[:1], top[0].score, top[0].val_pred
        for k in range(2, len(top) + 1):
            pred = np.mean([f.val_pred for f in top[:k]], axis=0)
            score = kind.fold_score(y[val], pred)
            if _better(kind, score, chosen_score):
                chosen, chosen_score, chosen_pred = top[:k], score, pred
        return chosen, chosen_score, chosen_pred

    def reserve() -> float:
        """Seconds held back for refitting the ensemble that would be chosen now."""
        if not best:
            return 0.0
        members = choose()[0]
        return REFIT_SAFETY * ratio * sum(f.seconds * f.trees / max(1, f.grown) for f in members)

    alive = list(portfolio)
    for rung, cap in enumerate(rungs):
        for config in alive:
            done = best.get(config.name)
            if done is not None and done.converged:
                continue  # it stopped early below its cap: more trees would not change it
            deadline = _Deadline(end - reserve(), clock)
            if deadline.passed():
                stop_reason = "budget"
                break
            t0 = clock()
            model, trees = _fit(config, cap, frame, y, train, val, kind, seed, deadline)
            pred = kind.predict(model, frame.iloc[val])
            fitted = Fitted(
                config,
                rung,
                cap,
                model,
                trees,
                kind.fold_score(y[val], pred),
                clock() - t0,
                "budget"
                if deadline.fired
                else ("early_stopping" if trees + EARLY_STOPPING_ROUNDS < cap else "cap"),
                pred,
            )
            trials.append(fitted)
            if done is None or _better(kind, fitted.score, done.score):
                best[config.name] = fitted
            if deadline.fired:
                stop_reason = "budget"
                break
        if stop_reason == "budget":
            break
        keep = max(ENSEMBLE_MAX, math.ceil(len(alive) / ETA))
        order = {f.config.name: i for i, f in enumerate(ranked())}
        alive = sorted(alive, key=lambda c: order.get(c.name, len(order)))[:keep]

    if not best:
        raise SearchError(
            f"no model could be fitted within the time budget of {budget_seconds:.1f} s"
        )

    chosen, chosen_score, chosen_pred = choose()

    # the refit on train + validation, each with the trees it stopped at
    models: list[Any] = []
    refit: list[bool] = []
    for member in chosen:
        deadline = _Deadline(end, clock)
        trees = max(MIN_TREES, member.trees)
        model = None
        expected = ratio * member.seconds * trees / max(1, member.grown)
        if clock() + expected < end:  # a refit that cannot end in time is not started
            model, _ = _fit(member.config, trees, frame, y, refit_rows, None, kind, seed, deadline)
        if model is None or deadline.fired:
            models.append(member.model)  # no time to refit: the model that was validated
            refit.append(False)
        else:
            models.append(model)
            refit.append(True)

    return SearchResult(
        model=Ensemble(models, kind),
        members=chosen,
        refit=refit,
        val_score=chosen_score,
        val_pred=chosen_pred,
        trials=trials,
        kind=kind,
        budget_seconds=budget_seconds,
        wall_seconds=clock() - started,
        cpu_seconds=time.process_time() - cpu_started,
        stop_reason=stop_reason,
    )
