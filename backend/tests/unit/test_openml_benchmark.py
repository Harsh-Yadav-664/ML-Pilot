"""The OpenML single-table benchmark (#67, #197): the parts that do not need a download.

A small synthetic table stands in for an OpenML dataset; the splits, the metrics, the test-set
discipline, the result files and the table built from them are the real ones. The numbers of the
benchmark come from the workflow (.github/workflows/benchmark-openml.yml), never from here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lightgbm as lgb
import numpy as np
import openml_harness as h
import openml_report as report
import openml_run as cli
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from ai.gateway import PROVIDER_FACTORIES
from ml.agents import run_loop
from ml.features.table_baseline import build_table_baseline
from tests.unit.test_llm_sql import Scripted


def table(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """The target depends on the sum of four columns: a formula says it, trees find it slowly."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 5)})
    df["plan"] = rng.choice(["basic", "plus", "pro"], size=n)
    signal = df[["x1", "x2", "x3", "x4"]].sum(axis=1) + 0.5 * rng.normal(size=n)
    df["churn"] = np.where(signal > 1.4, "yes", "no")
    return df


@pytest.fixture
def data() -> h.Data:
    frame, info = h.binary_target(table(), "churn")
    meta = {
        "source": "synthetic",
        "id": 0,
        "name": "toy",
        "licence": None,
        "target": "churn",
        **info,
    }
    return h.Data({**meta, "n_rows": len(frame), "n_features": frame.shape[1] - 1}, frame, "churn")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for setting, _, _ in PROVIDER_FACTORIES.values():
        monkeypatch.delenv(setting, raising=False)


class Scored:
    """Records what was scored: the benchmark's one test scoring, and the run loop's (never)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.loop_calls = 0
        self.fitted: set[int] = set()  # the rows any LightGBM fit saw, as training or eval data
        real_score, real_loop = h.score, run_loop.score_test

        def score(y: np.ndarray, prob: np.ndarray, *task: str) -> dict[str, float]:
            self.calls.append((np.asarray(y), np.asarray(prob)))
            return real_score(y, prob, *task)

        def loop_score(*args: Any, **kwargs: Any) -> dict[str, float]:
            self.loop_calls += 1
            return real_loop(*args, **kwargs)

        real_fit = lgb.LGBMClassifier.fit

        def fit(model: Any, X: pd.DataFrame, y: Any, **kwargs: Any) -> Any:
            self.fitted.update(X.index)
            for eval_x, _ in kwargs.get("eval_set") or []:
                self.fitted.update(eval_x.index)
            return real_fit(model, X, y, **kwargs)

        monkeypatch.setattr(lgb.LGBMClassifier, "fit", fit)
        monkeypatch.setattr(h, "score", score)
        monkeypatch.setattr(run_loop, "score_test", loop_score)


def test_the_target_is_zero_one_with_the_rarer_class_as_one() -> None:
    frame, info = h.binary_target(table(), "churn")
    assert info["positive_class"] == "yes" and frame["churn"].isin([0, 1]).all()
    assert info["base_rate"] == round(float(frame["churn"].mean()), 4) < 0.5
    tie = pd.DataFrame({"y": ["a", "b"] * 5, "x": range(10)})
    assert h.binary_target(tie, "y")[1]["positive_class"] == "b"  # a tie: the later label
    with pytest.raises(h.BenchError, match="3 classes"):
        h.binary_target(pd.DataFrame({"y": list("abc")}), "y")
    with pytest.raises(h.BenchError, match="missing"):
        h.binary_target(pd.DataFrame({"y": ["a", None, "b"]}), "y")


def test_one_stratified_split_per_seed_and_the_baseline_uses_it(data: h.Data) -> None:
    train, val, test = h.split_rows(data.frame, data.target, seed=3)
    assert len({*train, *val, *test}) == len(data.frame) == len(train) + len(val) + len(test)
    assert [round(len(p) / len(data.frame), 2) for p in (train, val, test)] == [0.6, 0.2, 0.2]
    rates = [data.frame[data.target].iloc[p].mean() for p in (train, val, test)]
    assert max(rates) - min(rates) < 0.01  # stratified
    again = h.split_rows(data.frame, data.target, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), again, strict=True))
    other = h.split_rows(data.frame, data.target, seed=4)
    assert h.split_hash(*other) != h.split_hash(train, val, test)
    # the product's own baseline splits the same rows, so every method shares the split
    _, task = build_table_baseline(data.frame, data.target, seed=3, positive_class=1)
    assert np.array_equal(task.split.test, test) and np.array_equal(task.split.train, train)


async def test_lightgbm_is_scored_once_and_the_test_labels_are_not_read_before(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = Scored(monkeypatch)
    record = await h.run_method(data, "lightgbm", h.Settings(seed=1))
    ((y, prob),) = scored.calls
    train, val, test = h.split_rows(data.frame, data.target, 1)
    assert len(y) == len(test) == record["rows"]["test"] and scored.loop_calls == 0
    assert record["test"]["roc_auc"] == roc_auc_score(y, prob)
    assert record["test"]["pr_auc"] == average_precision_score(y, prob)
    assert record["test"]["pr_auc"] > 2 * record["test"]["base_rate"]  # the toy table has signal
    assert record["llm"] is None and record["engine"]["name"] == "LightGBM"
    json.dumps(record)
    # no model was fitted or early-stopped on a test row, and every row of the other parts was used
    assert scored.fitted.isdisjoint(test) and scored.fitted == {*train, *val}


async def test_mlpilot_without_a_model_is_the_baseline_and_says_so(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = Scored(monkeypatch)
    profiled: list[int] = []  # what the model is told about the data comes from these rows
    real_profile = h.DataProfiler.profile

    def profile(self: Any, df: pd.DataFrame, **kwargs: Any) -> Any:
        profiled.append(len(df))
        return real_profile(self, df, **kwargs)

    monkeypatch.setattr(h.DataProfiler, "profile", profile)
    a = await h.run_method(data, "lightgbm", h.Settings(seed=2))
    b = await h.run_method(data, "mlpilot", h.Settings(seed=2))
    train, val, _ = h.split_rows(data.frame, data.target, 2)
    assert profiled == [len(train) + len(val)]  # the test rows' target stays out of the prompt
    assert b["llm"]["answered"] is False and b["llm"]["decision_modes"] == {"fallback": 1}
    assert b["llm"]["cost_usd_estimated"] == 0.0 or b["llm"]["answered_by"] == ["stub:stub-default"]
    assert b["agent"]["stop_reason"] == "no_llm" and b["agent"]["accepted"] == []
    assert b["test"] == a["test"] and b["split_hash"] == a["split_hash"]
    assert scored.loop_calls == 0 and len(scored.calls) == 2  # one scoring per run


async def test_mlpilot_with_a_model_keeps_a_feature_only_when_the_rule_accepts_it(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = Scored(monkeypatch)
    answers = [
        {"name": "total", "formula": "x1 + x2 + x3 + x4", "reason": "the sum is the signal"},
        {"name": "x3_doubled", "formula": "x3 + x3", "reason": "a rescaled copy"},
    ]
    settings = h.Settings(seed=0, max_rounds=2, patience=2, model="fake:model")
    record = await h.run_method(data, "mlpilot", settings, gateway=Scripted(answers))
    assert record["llm"]["answered"] is True and record["llm"]["answered_by"] == ["fake:fake-1"]
    assert record["llm"]["decision_modes"] == {"llm": 2}
    assert record["agent"]["accepted"] == ["total"]  # the copy adds nothing and is rejected
    assert record["features"]["n"] == 6 and scored.loop_calls == 0 and len(scored.calls) == 1
    _, _, test = h.split_rows(data.frame, data.target, 0)
    assert scored.fitted.isdisjoint(test)  # candidates were judged on folds of train + validation
    base = await h.run_method(data, "lightgbm", h.Settings(seed=0))
    assert record["test"]["pr_auc"] > base["test"]["pr_auc"]


async def test_the_budgeted_build_searches_within_its_budget_and_scores_the_test_rows_once(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml.models.engines import CatBoostModel

    scored = Scored(monkeypatch)
    real_cat = CatBoostModel.fit

    def cat_fit(model: Any, X: pd.DataFrame, y: Any, eval_set: Any = None, **kw: Any) -> Any:
        scored.fitted.update(X.index)
        if eval_set is not None:
            scored.fitted.update(eval_set[0].index)
        return real_cat(model, X, y, eval_set=eval_set, **kw)

    monkeypatch.setattr(CatBoostModel, "fit", cat_fit)
    record = await h.run_method(data, "mlpilot_budget", h.Settings(seed=0, budget_seconds=8.0))
    searched = record["engine"]["model_search"]
    train, val, test = h.split_rows(data.frame, data.target, 0)
    assert record["engine"]["time_budget_seconds"] == 8.0
    # the search gets what the baseline and the loop left (the time limit itself is tested in
    # test_model_search.py, on a table large enough to reach it)
    assert 0 < searched["budget_seconds"] <= 8.0 and searched["trials"]
    assert {t["engine"] for t in searched["trials"]} == {"lightgbm", "catboost"}
    assert scored.loop_calls == 0 and len(scored.calls) == 1  # the test rows, once, at the end
    assert scored.fitted.isdisjoint(test) and scored.fitted == {*train, *val}
    assert record["agent"]["stop_reason"] == "no_llm"  # the stub proposes nothing
    json.dumps(record)


def _record(
    data: h.Data, method: str, seed: int, score: float, seconds: float, cpu: float = 10.0
) -> dict:
    """A result record as ``run_method`` writes it, with the given test score (ROC-AUC)."""
    train, val, test = h.split_rows(data.frame, data.target, seed)
    cpu_hours = cpu / 3600
    return {
        "schema_version": h.SCHEMA_VERSION,
        "status": "ok",
        "dataset": data.meta,
        "task": data.task,
        "method": method,
        "seed": seed,
        "test": {"pr_auc": score, "roc_auc": score, "base_rate": 0.3, "n": 240.0},
        "split_hash": h.split_hash(train, val, test),
        "engine": {
            "name": "AutoGluon",
            "version": "x",
            "preset": "p",
            "time_limit_seconds": 9,
            "eval_metric": "roc_auc",
            "trials": 3,
            "trials_budget": 25,
            "tune_seconds_budget": 60.0,
        },
        "llm": {"answered": False} if method == "mlpilot" else None,
        "agent": {"accepted": [], "stop_reason": "no_llm"} if method == "mlpilot" else None,
        "wall_seconds": seconds,
        "resources": {
            "wall_seconds": seconds,
            "cpu_seconds": cpu,
            "cpu_hours": cpu_hours,
            "cpu_usd_per_hour_assumed": 0.05,
            "cost_usd_cpu": cpu_hours * 0.05,
            "cost_usd_llm": 0.0,
            "cost_usd_total": cpu_hours * 0.05,
        },
        "environment": h.environment() | {"torch": None},
    }


def test_the_table_is_built_from_the_result_files_only(data: h.Data, tmp_path: Path) -> None:
    scores = {
        "mlpilot": [0.71, 0.73, 0.75],
        "lgbm_default": [0.70, 0.72, 0.74],
        "ag_medium": [0.80, 0.82, 0.84],
    }
    for method, values in scores.items():
        for seed, value in enumerate(values):
            h.write_result(tmp_path, _record(data, method, seed, value, 5.0, cpu=18.0))
    failed = _record(data, "ag_medium", 3, 0, 0) | {"status": "failed", "error": "boom"}
    h.write_result(tmp_path, failed)
    missing = h.not_run(
        data, "tabicl", h.Settings(), "not_available", reason="tabicl is not installed"
    )
    h.write_result(tmp_path, missing)
    text = report.write(tmp_path, tmp_path / "RESULTS.md")
    assert (tmp_path / "RESULTS.md").read_text(encoding="utf-8") == text
    assert "0.7200 ± 0.0200" in text and "**0.8200 ± 0.0200** (1 failed)" in text  # best is bold
    assert "roc_auc (higher is better)" in text
    assert "not available: tabicl is not installed" in text
    assert "MLPilot against AutoGluon medium" in text and "-0.0900 ± 0.0000" in text
    assert "MLPilot better on 0, worse or equal on 1" in text  # honest: AutoGluon wins this one
    assert "MLPilot against LightGBM default" in text and "+0.0100 ± 0.0000" in text
    assert "none of the 3 mlpilot runs was answered by a model" in text
    assert "**Cost assumption: $0.05 per CPU-hour**" in text and "0.00500" in text  # 18 s CPU
    assert "same train / validation / test rows" in text and "Hardware:" in text
    assert not re.search(r"DIFFERENT SPLITS", text)


def test_the_best_of_a_row_follows_the_direction_of_its_metric(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": np.arange(100.0), "y": np.arange(100.0)})
    meta = {"source": "synthetic", "id": 9, "name": "line", "task": "regression", "licence": None}
    meta |= {"url": "", "n_rows": 100, "n_features": 1}
    reg = h.Data(meta, frame, "y")
    for method, rmse in (("lgbm_default", 3.0), ("lgbm_tuned", 2.0)):
        record = _record(reg, method, 0, 0.0, 1.0) | {"test": {"rmse": rmse, "mae": 1, "n": 20.0}}
        h.write_result(tmp_path, record)
    h.write_result(
        tmp_path, h.not_run(reg, "mlpilot", h.Settings(), "not_available", reason="binary only")
    )
    text = report.render(report.collect(tmp_path))
    assert "rmse (lower is better)" in text and "**2.0000 (1 seed)**" in text
    assert "not available: binary only" in text and "**3.0000" not in text


def test_a_method_that_used_another_split_is_flagged(data: h.Data, tmp_path: Path) -> None:
    h.write_result(tmp_path, _record(data, "lgbm_default", 0, 0.7, 1))
    other = _record(data, "mlpilot", 0, 0.7, 1) | {"split_hash": "different"}
    h.write_result(tmp_path, other)
    assert "DIFFERENT SPLITS across methods for toy (0)" in report.render(report.collect(tmp_path))


def test_the_command_line_writes_a_result_and_the_table(data: h.Data, tmp_path: Path) -> None:
    csv = tmp_path / "toy.csv"
    table().to_csv(csv, index=False)
    out = tmp_path / "results"
    for seed in ("0", "1"):
        args = ["--csv", str(csv), "--target", "churn", "--method", "lgbm_default", "--seed", seed]
        assert cli.main([*args, "--results-dir", str(out)]) == 0
    assert sorted(p.name for p in out.glob("*/*.json")) == [
        "lgbm_default_seed0.json",
        "lgbm_default_seed1.json",
    ]
    md = tmp_path / "RESULTS.md"
    assert cli.main(["--aggregate", "--results-dir", str(out), "--markdown", md.as_posix()]) == 0
    assert "## Test score" in md.read_text(encoding="utf-8") and "±" in md.read_text(
        encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        cli.parse(["--method", "mlpilot"])  # a dataset is needed
    assert h.not_run(data, "ag_medium", h.Settings(), "failed", error="x")["status"] == "failed"


def test_a_method_that_cannot_do_the_task_is_recorded_as_not_available(tmp_path: Path) -> None:
    csv = tmp_path / "prices.csv"
    rng = np.random.default_rng(0)
    pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)}).assign(
        price=lambda d: 3 * d.a + d.b
    ).to_csv(csv, index=False)
    out = tmp_path / "results"
    base = ["--csv", str(csv), "--target", "price", "--regression", "--results-dir", str(out)]
    assert cli.main([*base, "--method", "mlpilot"]) == 0  # exit 0: it is a result, not a failure
    record = json.loads((out / "prices-prices" / "mlpilot_seed0.json").read_text(encoding="utf-8"))
    assert record["status"] == "not_available" and "binary only" in record["reason"]
    assert "test" not in record and record["task"] == "regression"


def test_the_target_is_a_code_for_multiclass_and_a_float_for_regression() -> None:
    frame = pd.DataFrame({"y": list("cabcab") * 3, "x": range(18)})
    out, info = h.prepare_target(frame, "y", regression=False)
    assert info == {"task": "multiclass", "n_classes": 3} and set(out["y"]) == {0, 1, 2}
    assert out["y"].iloc[0] == 2  # classes are coded in sorted label order: a=0, b=1, c=2
    out, info = h.prepare_target(pd.DataFrame({"y": [1, 2, 3, 4]}), "y", regression=True)
    assert info == {"task": "regression"} and out["y"].dtype == "float64"
    with pytest.raises(h.BenchError, match="one class"):
        h.prepare_target(pd.DataFrame({"y": ["a", "a"]}), "y", regression=False)


def test_scores_by_task_and_the_cost_estimate() -> None:
    y = np.array([0, 1, 2, 1])
    p = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.2, 0.6, 0.2]])
    s = h.score(y, p * 2, "multiclass")  # rows are normalised, so scaled rows score the same
    assert s["accuracy"] == 1.0 and s["log_loss"] == pytest.approx(
        -np.log([0.8, 0.8, 0.8, 0.6]).mean()
    )
    r = h.score(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]), "regression")
    assert r["rmse"] == pytest.approx(np.sqrt(4 / 3)) and r["mae"] == pytest.approx(2 / 3)
    res = h.resources(10.0, 7200.0, {"cost_usd_estimated": 0.25}, h.Settings(cpu_usd_per_hour=0.05))
    assert res["cpu_hours"] == 2.0 and res["cost_usd_cpu"] == pytest.approx(0.10)
    assert res["cost_usd_llm"] == 0.25 and res["cost_usd_total"] == pytest.approx(0.35)
    assert h.resources(1.0, 0.0, None, h.Settings())["cost_usd_llm"] == 0.0


async def test_default_lightgbm_never_sees_the_test_rows(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = Scored(monkeypatch)
    record = await h.run_method(data, "lgbm_default", h.Settings(seed=1))
    train, val, test = h.split_rows(data.frame, data.target, 1)
    ((y, prob),) = scored.calls
    assert len(y) == len(test) and record["engine"]["params"] == "library defaults"
    assert scored.fitted == {*train, *val} and record["resources"]["cpu_seconds"] > 0
    assert record["task"] == "binary" and record["test"]["roc_auc"] == roc_auc_score(y, prob)


async def test_tuned_lightgbm_is_tuned_on_validation_rows_and_refit_without_the_test_rows(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored = Scored(monkeypatch)
    settings = h.Settings(seed=3, tune_trials=4, tune_seconds=600.0)
    record = await h.run_method(data, "lgbm_tuned", settings)
    train, val, test = h.split_rows(data.frame, data.target, 3)
    assert len(scored.calls) == 1 and scored.fitted.isdisjoint(test)  # no fit or eval on test rows
    assert scored.fitted == {*train, *val}
    e = record["engine"]
    assert e["trials"] == 4 and e["tuned_on"] == "validation rows only"
    assert 0.0 <= e["best_validation_loss"] < 0.5  # 1 - ROC-AUC on the validation rows
    # the first trial is the defaults, so the tuned model is never judged worse on validation
    assert "best_params" in e and e["n_estimators"] >= 10


async def test_lightgbm_methods_run_regression_and_multiclass_tasks() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    frame["price"] = 2 * frame.a - frame.b + 0.1 * rng.normal(size=300)
    frame["kind"] = np.where(frame.a > 0.5, "hi", np.where(frame.a < -0.5, "lo", "mid"))
    for target, regression, metric in (("price", True, "rmse"), ("kind", False, "log_loss")):
        data_ = frame.drop(columns="kind" if regression else "price")
        prepared, info = h.prepare_target(data_, target, regression)
        meta = {"source": "synthetic", "id": 1, "name": target, "licence": None, **info}
        d = h.Data(meta | {"n_rows": 300, "n_features": 2}, prepared, target)
        for method in ("lgbm_default", "lgbm_tuned"):
            settings = h.Settings(seed=0, tune_trials=3)
            record = await h.run_method(d, method, settings)
            assert record["task"] == info["task"] and record["test"][metric] > 0
        with pytest.raises(h.Unavailable, match="binary only"):
            await h.run_method(d, "mlpilot", h.Settings())


async def test_tabicl_is_not_available_unless_installed_and_classification(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "tabicl", None)  # makes the import fail
    with pytest.raises(h.Unavailable, match="not installed"):
        await h.run_method(data, "tabicl", h.Settings())


def test_openml_loading_reads_the_licence_and_makes_the_target_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openml = pytest.importorskip(
        "openml", reason="pip install -r benchmarks/openml/requirements.txt"
    )
    X = table().drop(columns="churn")
    y = table()["churn"]
    fake = SimpleNamespace(
        name="toy", version=1, licence="CC0", default_target_attribute="churn",
        get_data=lambda target: (X, y, [False] * 5, list(X.columns)),
    )  # fmt: skip
    seen: dict[str, Any] = {}

    def get_dataset(dataset_id: int, **kwargs: Any) -> SimpleNamespace:
        seen.update(id=dataset_id, **kwargs)
        return fake

    monkeypatch.setattr(openml.datasets, "get_dataset", get_dataset)
    loaded = h.load_openml(31)
    assert seen["id"] == 31 and loaded.meta["licence"] == "CC0" and loaded.meta["name"] == "toy"
    assert loaded.meta["url"].endswith("/d/31") and loaded.frame["churn"].isin([0, 1]).all()
    assert loaded.task == "binary"


def test_autogluon_gets_the_train_and_validation_rows_and_never_the_test_rows(
    data: h.Data, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With AutoGluon installed the next test runs it for real; the split is checked either way."""
    seen: dict[str, Any] = {}

    def fake(method: str, frame: pd.DataFrame, target: str, fit: np.ndarray, test: np.ndarray, *a):
        seen.update(fit=fit, test=test, method=method)
        return np.linspace(0, 1, len(test)), {"name": "AutoGluon", "version": "fake"}

    monkeypatch.setattr(h, "ag_scores", fake)
    import asyncio

    record = asyncio.run(h.run_method(data, "ag_best", h.Settings(seed=5)))
    train, val, test = h.split_rows(data.frame, data.target, 5)
    assert np.array_equal(seen["test"], test) and not set(seen["fit"]) & set(test)
    assert set(seen["fit"]) == {*train, *val} and record["method"] == "ag_best"
    assert seen["method"] == "ag_best" and h.AG_PRESETS["ag_best"] == "best_quality"


def test_autogluon_runs_on_the_same_split(data: h.Data) -> None:
    pytest.importorskip(
        "autogluon.tabular", reason="pip install -r benchmarks/openml/requirements.txt"
    )
    import asyncio

    settings = h.Settings(seed=0, ag_seconds=30)
    ag = asyncio.run(h.run_method(data, "ag_medium", settings))
    lgbm = asyncio.run(h.run_method(data, "lgbm_default", settings))
    assert ag["split_hash"] == lgbm["split_hash"] and ag["test"]["n"] == lgbm["test"]["n"]
    assert ag["test"]["roc_auc"] > 0.7 and ag["engine"]["time_limit_seconds"] == 30
    assert ag["engine"]["preset"] == "medium_quality" and ag["resources"]["cpu_seconds"] > 0


def test_the_openml_datasets_are_pinned_distinct_and_permissively_licensed() -> None:
    names = [name for name, _, _ in h.DATASETS.values()]
    assert len(set(names)) == len(h.DATASETS) == 24
    tasks = [task for _, task, _ in h.DATASETS.values()]
    assert {t: tasks.count(t) for t in set(tasks)} == {
        "binary": 10,
        "multiclass": 6,
        "regression": 8,
    }
    allowed = {"Public", "CC BY 4.0", "CC0: Public Domain"}  # none non-commercial or copyleft
    assert {lic for _, _, lic in h.DATASETS.values()} <= allowed
    assert set(h.QUICK) < set(h.DATASETS) and 2 <= len(h.QUICK) <= 4
    assert h.REGRESSION == {i for i, (_, t, _) in h.DATASETS.items() if t == "regression"}
    assert {h.DATASETS[i][1] for i in h.QUICK} == {"binary", "multiclass", "regression"}
    assert set(h.DEFAULT_METHODS) <= set(h.METHODS)
