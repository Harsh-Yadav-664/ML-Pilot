"""The budgeted, CPU-first model search (#199): the time budget, the test rows, the ensemble."""

from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from ml.features.table_baseline import model_frame
from ml.metrics.kinds import TaskKind
from ml.models import search as ms
from ml.models.engines import CatBoostModel


def table(n: int, seed: int = 0, n_numbers: int = 12) -> tuple[pd.DataFrame, np.ndarray]:
    """Numbers, one text column with a missing value, and a label with an interaction in it."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(n_numbers)})
    df["plan"] = rng.choice(["basic", "plus", "pro", None], size=n)
    signal = df.x0 + df.x1 * df.x2 + (df.plan == "pro") + rng.normal(size=n)
    return model_frame(df), (signal > 0.8).astype(int).to_numpy()


def parts(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    return np.sort(order[:a]), np.sort(order[a:b]), np.sort(order[b:])


SMALL = (  # one configuration per engine keeps the tests quick
    ms.Config("lgbm", "lightgbm", {"learning_rate": 0.1, "num_leaves": 15}),
    ms.Config("lgbm_small", "lightgbm", {"learning_rate": 0.1, "num_leaves": 4}),
    ms.Config("catboost", "catboost", {"depth": 4, "learning_rate": 0.1}),
    ms.Config("catboost_d6", "catboost", {"depth": 6, "learning_rate": 0.1}),
)


class Fits:
    """Every row any LightGBM or CatBoost fit trained on or was stopped early on."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows: set[int] = set()
        real_lgbm, real_cat = lgb.LGBMClassifier.fit, CatBoostModel.fit

        def lgbm_fit(model: Any, X: pd.DataFrame, y: Any, **kwargs: Any) -> Any:
            self.rows.update(X.index)
            for eval_x, _ in kwargs.get("eval_set") or []:
                self.rows.update(eval_x.index)
            return real_lgbm(model, X, y, **kwargs)

        def cat_fit(model: Any, X: pd.DataFrame, y: Any, eval_set: Any = None, **kw: Any) -> Any:
            self.rows.update(X.index)
            if eval_set is not None:
                self.rows.update(eval_set[0].index)
            return real_cat(model, X, y, eval_set=eval_set, **kw)

        monkeypatch.setattr(lgb.LGBMClassifier, "fit", lgbm_fit)
        monkeypatch.setattr(CatBoostModel, "fit", cat_fit)


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("5m", 300.0), ("90s", 90.0), ("1.5h", 5400.0), ("300", 300.0), (45, 45.0), (" 2M ", 120.0)],
)
def test_a_budget_is_read_in_seconds_minutes_or_hours(text: Any, seconds: float) -> None:
    assert ms.parse_budget(text) == seconds


@pytest.mark.parametrize("text", ["0", "-5m", "five minutes", "5d", "", True, float("inf")])
def test_a_budget_that_is_not_a_positive_time_is_refused(text: Any) -> None:
    with pytest.raises(ValueError):
        ms.parse_budget(text)


@pytest.mark.parametrize("budget", [2.0, 5.0])
def test_the_search_respects_the_time_budget_within_10_percent(budget: float) -> None:
    """A table large enough that the full search would take far longer than the budget: the
    search, the ensemble and the refit together end within the budget plus 10%."""
    X, y = table(60_000)
    train, val, _ = parts(len(y))
    started = time.monotonic()
    found = ms.search(X, y, train, val, budget_seconds=budget, seed=0)
    wall = time.monotonic() - started

    print(
        f"\nbudget {budget:.1f} s: wall {wall:.2f} s, CPU {found.cpu_seconds:.2f} s, "
        f"{len(found.trials)} fits, stop {found.stop_reason}, ensemble "
        f"{[m.config.name for m in found.members]}, refit {found.refit}"
    )
    assert wall <= 1.10 * budget
    assert found.stop_reason == "budget"  # the budget, not the portfolio, ended it
    assert found.wall_seconds <= wall and found.cpu_seconds > 0
    assert found.record()["budget_seconds"] == budget


def test_a_budget_too_short_for_any_fit_fails_loudly() -> None:
    X, y = table(500)
    train, val, _ = parts(len(y))
    with pytest.raises(ms.SearchError, match="no model could be fitted"):
        ms.search(X, y, train, val, budget_seconds=1e-9, seed=0)


def test_no_fit_ever_sees_a_test_row(monkeypatch: pytest.MonkeyPatch) -> None:
    fits = Fits(monkeypatch)
    X, y = table(2000)
    train, val, test = parts(len(y))
    ms.search(X, y, train, val, budget_seconds=60, portfolio=SMALL, rungs=(50, 400), seed=0)
    assert fits.rows.isdisjoint(test) and fits.rows == {*train, *val}


def test_successive_halving_keeps_the_better_half_and_the_ensemble_is_chosen_on_validation() -> (
    None
):
    X, y = table(3000)
    train, val, _ = parts(len(y))
    found = ms.search(X, y, train, val, budget_seconds=120, portfolio=SMALL, rungs=(30, 400))
    kind = TaskKind()

    assert found.stop_reason == "completed"
    first = [t for t in found.trials if t.rung == 0]
    second = [t for t in found.trials if t.rung == 1]
    assert {t.config.name for t in first} == {c.name for c in SMALL}
    # every first fit hit its cap of 30 trees; the best 3 of 4 (ENSEMBLE_MAX) go on
    assert all(t.stopped_by == "cap" for t in first)
    worst = min(first, key=lambda t: t.score).config.name
    assert {t.config.name for t in second} == {c.name for c in SMALL} - {worst}
    assert all(t.cap == 400 for t in second)

    # the ensemble: 1 to 3 models, its validation score is the score of its average and at
    # least as good as its best member's, and no model left out of it is better than a member
    assert 1 <= len(found.members) <= ms.ENSEMBLE_MAX
    assert found.val_score == kind.fold_score(y[val], found.val_pred)
    assert found.val_score >= max(m.score for m in found.members)
    best_per_config: dict[str, float] = {}
    for t in found.trials:
        best_per_config[t.config.name] = max(best_per_config.get(t.config.name, 0.0), t.score)
    members = {m.config.name for m in found.members}
    weakest_member = min(m.score for m in found.members)
    assert all(s <= weakest_member for name, s in best_per_config.items() if name not in members)
    assert found.refit == [True] * len(found.members)

    # predictions of the final (refit) model, and a record that can be stored as JSON
    prob = found.model.predict_proba(X.iloc[val])
    assert prob.shape == (len(val), 2) and np.allclose(prob.sum(axis=1), 1)
    record = json.loads(json.dumps(found.record()))
    assert record["metric"] == "pr_auc" and record["stop_reason"] == "completed"
    assert len(record["trials"]) == len(found.trials)
    assert record["ensemble"]["members"][0]["params"] == found.members[0].config.params
    assert "selection scores" in record["selection_note"]
    assert record["engines"]["catboost"][0].isdigit()


def test_a_configuration_that_stopped_early_is_not_fitted_again() -> None:
    X, y = table(1500)
    train, val, _ = parts(len(y))
    found = ms.search(X, y, train, val, budget_seconds=120, portfolio=SMALL, rungs=(2000, 4000))
    # with 2000 trees allowed and a learning rate of 0.1 every model stops early in the first rung
    assert all(t.rung == 0 and t.stopped_by == "early_stopping" for t in found.trials)
    assert len(found.trials) == len(SMALL)


def test_the_search_also_runs_a_regression_task() -> None:
    X, y = table(1500)
    rng = np.random.default_rng(1)
    target = X["x0"].to_numpy() * 3 + rng.normal(size=len(X))
    train, val, test = parts(len(y))
    kind = TaskKind("regression", "regression")
    found = ms.search(
        X, target, train, val, kind=kind, budget_seconds=60, portfolio=SMALL, rungs=(50, 400)
    )
    pred = found.model.predict(X.iloc[test])
    assert pred.shape == (len(test),) and found.record()["metric"] == "mae"
    assert np.abs(pred - target[test]).mean() < np.abs(target[test] - target[train].mean()).mean()
