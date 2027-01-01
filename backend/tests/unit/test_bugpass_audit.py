"""False alarms, misses and repro snippets that did not reproduce, found by attacking the audit."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml.audit import AuditInput, ClaimedMetric, run_audit
from ml.audit.adapters import from_model
from ml.validation.leakage import post_outcome_signals, time_interleaving

F = ["a", "b", "c"]


def _table(n: int, seed: int = 0, labels: tuple = (0, 1)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=F)
    p = 1 / (1 + np.exp(-(2 * X.a + X.b)))
    return X.assign(y=np.where(rng.random(n) < p, labels[1], labels[0]))


def _prices(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=F)
    return X.assign(y=(1e6 + 3e5 * rng.normal(size=n)).round().astype(int))


def _one(inp: AuditInput, check: str):
    return run_audit(inp, [check]).findings[0]


def test_whole_number_target_is_not_copied_by_every_feature():
    assert _prices(100).y.is_unique
    assert _one(AuditInput(_prices(100), "y"), "leakage.target_copy").status == "clear"


def test_few_rows_of_a_decimal_target_are_not_copied_by_every_feature():
    df = _prices(15).assign(y=lambda d: d.y / 7)
    assert _one(AuditInput(df, "y"), "leakage.target_copy").status == "clear"


def test_leak_of_a_whole_number_target_is_found():
    df = _prices(400)
    df["leak"] = df.y + np.random.default_rng(2).normal(size=400) * 2e4
    f = _one(AuditInput(df, "y"), "leakage.single_feature_predictiveness")
    assert (f.status, f.column) == ("found", "leak")


def test_a_rare_class_does_not_hide_a_leak():
    df = _table(300)
    df["leak"] = df.y + np.random.default_rng(2).normal(size=300) * 0.01
    df.loc[:1, "y"] = 2
    f = _one(AuditInput(df, "y"), "leakage.single_feature_predictiveness")
    assert (f.status, f.column) == ("found", "leak")


@pytest.mark.parametrize("check", ["id_column", "single_feature_predictiveness", "duplicate_rows"])
def test_too_few_rows_is_not_clear(check):
    df = _table(40).sort_values("y").iloc[[0, 1, 2, 3, -1]].reset_index(drop=True)
    assert _one(AuditInput(df, "y"), f"leakage.{check}").status == "not_available"


def test_a_rare_row_with_an_empty_cell_is_not_a_post_outcome_feature():
    df = _table(300).assign(y=0)
    df.loc[5, "y"] = 1
    df.loc[[5, 50, 90], "a"] = np.nan
    assert post_outcome_signals(df, "y") == []


def test_day_first_dates_are_read_the_same_way_in_every_column():
    when = pd.Series(pd.date_range("2024-01-01", periods=300, freq="D"))
    df = _table(300).assign(
        when=when.dt.strftime("%d/%m/%Y"),
        registered=(when - pd.Timedelta("20D")).dt.strftime("%d/%m/%Y"),
    )
    assert post_outcome_signals(df, "y", "when") == []
    # 1 to 10 August: no day above 12, so only the training rows say which number is the day
    got = time_interleaving(df.iloc[:213], df.iloc[213:223], "when")
    assert got is not None and got["share_before_train_end"] == 0


def test_class_order_of_the_model_is_used_for_probabilities():
    train, test = _table(2000, 1, ("no", "YES")), _table(1000, 2, ("no", "YES"))
    inp = from_model(test, "y", LogisticRegression().fit(train[F], train.y), train=train)
    assert _one(inp, "robustness.calibration").status == "clear"


def test_repro_of_a_model_audit_reproduces():
    train, test = _table(900, 1), _table(400, 2)
    model = LogisticRegression(C=0.003).fit(train[F], train.y)
    claim = ClaimedMetric(name="auc", value=0.99)
    inp = from_model(test, "y", model, train=train, claimed_metric=claim)
    ids = ["evaluation.claimed_metric", "challenger.baselines", "robustness.calibration"]
    found = run_audit(inp, ids).findings
    assert [f.status for f in found] == ["found"] * 3
    for f in found:
        scope = {"df": test, "train_df": train, "pred": inp.predictions, "model": inp.model}
        exec(f.repro, scope)  # noqa: S102  (our own deterministic snippet)


def test_training_rows_without_a_label_do_not_crash_the_honest_split():
    train, test = _table(900, 1), _table(300, 2)
    model = LogisticRegression().fit(train[F], train.y)
    gaps = train.assign(y=train.y.astype(float).where(train.index > 4))
    f = _one(from_model(test, "y", model, train=gaps), "evaluation.honest_split")
    assert f.status == "clear"


def test_honest_split_keeps_the_named_entity_on_one_side():
    df = _table(400).assign(who=np.repeat(np.arange(100), 4))
    inp = from_model(df, "y", LogisticRegression().fit(df[F], df.y))
    f = _one(AuditInput(**{**inp.__dict__, "id_column": "who"}), "evaluation.honest_split")
    assert (f.evidence["split"], f.evidence["group_column"]) == ("grouped", "who")


def test_sampling_noise_on_few_rows_is_not_drift_or_miscalibration():
    rng = np.random.default_rng(3)
    for seed in range(8):
        train, test = _table(400, seed), _table(40, seed + 100)
        assert _one(AuditInput(test, "y", train=train), "robustness.drift").status != "found"
        p = pd.Series(rng.uniform(size=100))
        df = pd.DataFrame({"x": p, "y": (rng.random(100) < p).astype(int)})
        assert _one(AuditInput(df, "y", p), "robustness.calibration").status != "found"


def test_a_real_shift_on_few_rows_is_still_drift():
    test = _table(40, 9).assign(b=lambda d: d.b + 3)
    f = _one(AuditInput(test, "y", train=_table(400, 1)), "robustness.drift")
    assert (f.status, f.column) == ("found", "b")


def test_honest_split_allows_for_the_noise_of_both_scores():
    wrong = 0
    for seed in range(20):
        train, test = _table(400, seed), _table(100, seed + 50)
        inp = from_model(test, "y", LogisticRegression().fit(train[F], train.y), train=train)
        wrong += _one(inp, "evaluation.honest_split").status == "found"
    assert wrong <= 1


def test_look_alike_rows_of_a_few_categories_are_not_copies():
    rng = np.random.default_rng(0)

    def rows(n: int) -> pd.DataFrame:
        plan, region = rng.integers(0, 2, n), rng.integers(0, 4, n)
        return pd.DataFrame({"plan": plan, "region": region, "y": rng.integers(0, 2, n)})

    inp = AuditInput(rows(300), "y", train=rows(1000))
    assert _one(inp, "leakage.train_test_overlap").status == "not_available"
    train = _table(1000).assign(plan=1)
    copied = AuditInput(train.iloc[:300].reset_index(drop=True), "y", train=train)
    assert _one(copied, "leakage.train_test_overlap").severity == "critical"


def test_repro_of_a_slice_on_a_date_column_runs():
    df = _table(400).assign(month=[datetime.date(2024, 1 + i % 4, 1) for i in range(400)])
    pred = df.y.where(df.index % 4 != 0, 1 - df.y)
    f = _one(AuditInput(df, "y", pred), "slices.discovery")
    assert "datetime.date" in f.repro
    exec(f.repro, {"df": df, "pred": pred})  # noqa: S102  (our own deterministic snippet)
