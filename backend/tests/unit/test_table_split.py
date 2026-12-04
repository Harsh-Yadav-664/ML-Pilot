"""The split of a single table is chosen from its columns (#198): time, grouped or stratified.

A dataset with a timestamp gets a time split, one with repeated ids a grouped split, and the
choice and its reason are in the split summary that every experiment of the run stores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.features.table_baseline import build_table_baseline
from ml.validation.splits import (
    SplitError,
    SplitPlan,
    choose_table_split,
    detect_group_column,
    detect_time_column,
    make_table_folds,
    make_table_parts,
)
from tests.fixtures.tables import frame, repeated, timed

# -- the choice -----------------------------------------------------------------------------------


def test_a_timestamp_column_gets_a_time_split_and_says_so() -> None:
    choice = choose_table_split(timed(), "y")
    assert (choice.kind, choice.time_column, choice.time_source) == ("time", "date", "detected")
    assert choice.group_column is None
    assert "date" in choice.reason and "latest 20%" in choice.reason and "future" in choice.reason


def test_repeated_ids_get_a_grouped_split_and_say_so() -> None:
    choice = choose_table_split(repeated(), "y")
    assert (choice.kind, choice.group_column, choice.group_source) == (
        "grouped",
        "customer_id",
        "detected",
    )
    assert choice.time_column is None
    assert "customer_id" in choice.reason and "never saw" in choice.reason


def test_time_wins_over_a_repeated_id_and_the_overlap_is_noted() -> None:
    df = repeated().assign(date=pd.date_range("2022-01-01", periods=1200, freq="D"))
    choice = choose_table_split(df, "y")
    assert (choice.kind, choice.time_column, choice.group_column) == ("time", "date", "customer_id")
    assert choice.notes and "customer_id" in choice.notes[0]


def test_a_table_with_neither_is_split_at_random_with_the_class_shares_kept() -> None:
    choice = choose_table_split(frame(), "y")
    assert (
        choice.kind == "stratified" and choice.time_column is None and choice.group_column is None
    )
    assert "same class shares" in choice.reason
    # a number to predict has no classes to keep
    regression = frame().assign(y=lambda d: d["x1"] * 3.0)
    assert choose_table_split(regression, "y").kind == "random"


def test_the_user_can_name_the_time_and_the_id_column() -> None:
    df = frame(year=np.repeat(np.arange(2000, 2012), 100), account=np.tile(np.arange(120), 10))
    auto = choose_table_split(df, "y")
    assert auto.kind == "stratified"  # a bare year and an odd id name are not detected
    by_user = choose_table_split(df, "y", time="year")
    assert (by_user.kind, by_user.time_column, by_user.time_source) == ("time", "year", "user")
    assert "you named it" in by_user.reason
    grouped = choose_table_split(df, "y", group="account")
    assert (grouped.kind, grouped.group_column, grouped.group_source) == (
        "grouped",
        "account",
        "user",
    )


def test_a_named_column_that_cannot_be_used_is_an_error() -> None:
    df = timed()
    with pytest.raises(SplitError, match="'nope' is not in the table"):
        choose_table_split(df, "y", time="nope")
    with pytest.raises(SplitError, match="cannot be the target"):
        choose_table_split(df, "y", group="y")
    with pytest.raises(SplitError, match="neither times nor numbers"):
        choose_table_split(df, "y", time="plan")
    with pytest.raises(SplitError, match="both the time column and the id column"):
        choose_table_split(df, "y", time="date", group="date")
    with pytest.raises(SplitError, match="missing value"):
        choose_table_split(df.assign(date=df["date"].where(df.index > 3)), "y", time="date")


def test_detection_is_careful() -> None:
    n = 400
    df = frame(n)
    # a date that describes the entity is no clock
    births = df.assign(birth_date=pd.date_range("1950-01-01", periods=n, freq="W").astype(str))
    assert detect_time_column(births) is None
    # a column that is only partly dates is no clock either
    partly = df.assign(note=[f"2024-01-0{i % 9 + 1}" if i % 2 else "n/a" for i in range(n)])
    assert detect_time_column(partly) is None
    # numbers stored as text are not dates
    assert detect_time_column(df.assign(code=[str(i) for i in range(n)])) is None
    # a gap in the times: the column cannot place that row, so it is not picked
    gap = df.assign(date=pd.date_range("2024-01-01", periods=n).where(df.index > 0))
    assert detect_time_column(gap) is None
    # a name that says "date" beats an unnamed column; with equal names the one with more times
    both = df.assign(
        d1=pd.date_range("2024-01-01", periods=n, freq="h"),
        created_at=pd.date_range("2024-01-01", periods=n).repeat(1),
    )
    assert detect_time_column(both) == "created_at"
    # ids: a category repeats but is not an id; a row id has no repeats; too few ids is no group
    cat = df.assign(city=np.tile(["a", "b", "c", "d", "e"], n // 5))
    assert detect_group_column(cat) is None
    assert detect_group_column(df) is None
    assert detect_group_column(df.assign(user_id=np.tile([1, 2, 3], n // 3 + 1)[:n])) is None
    assert detect_group_column(repeated(n, ids=40)) == "customer_id"


# -- the split itself -----------------------------------------------------------------------------


def test_a_time_split_tests_on_the_latest_rows_and_never_cuts_through_one_time() -> None:
    df = timed()
    choice = choose_table_split(df, "y")
    parts = make_table_parts(df, df["y"], choice, SplitPlan())
    when = pd.to_datetime(df["date"])
    assert when.iloc[parts.train].max() < when.iloc[parts.val].min()
    assert when.iloc[parts.val].max() < when.iloc[parts.test].min()
    assert sorted(np.concatenate([parts.train, parts.val, parts.test]).tolist()) == list(
        range(len(df))
    )
    assert [len(parts.train), len(parts.val), len(parts.test)] == [720, 240, 240]
    assert parts.details["test_from"] == when.iloc[parts.test].min().isoformat()

    # many rows share each time: a boundary may not fall inside one
    coarse = df.assign(date=pd.to_datetime(df["date"]).dt.to_period("M").astype(str) + "-01")
    ties = make_table_parts(
        coarse, coarse["y"], choose_table_split(coarse, "y", time="date"), SplitPlan()
    )
    months = pd.to_datetime(coarse["date"])
    assert months.iloc[ties.train].max() < months.iloc[ties.val].min()
    assert months.iloc[ties.val].max() < months.iloc[ties.test].min()


def test_a_grouped_split_keeps_every_id_in_one_part() -> None:
    df = repeated()
    choice = choose_table_split(df, "y")
    parts = make_table_parts(df, df["y"], choice, SplitPlan())
    ids = df["customer_id"]
    sets = [set(ids.iloc[p]) for p in (parts.train, parts.val, parts.test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert all(len(p) > 100 for p in (parts.train, parts.val, parts.test))
    assert parts.details["ids_in_two_parts"] == 0
    assert parts.details["n_ids"] == ids.nunique()
    # fixed by the seed
    again = make_table_parts(df, df["y"], choice, SplitPlan())
    assert np.array_equal(parts.test, again.test)


def test_the_folds_of_a_time_split_validate_on_later_rows_than_they_train_on() -> None:
    df = timed()
    choice = choose_table_split(df, "y")
    parts = make_table_parts(df, df["y"], choice, SplitPlan())
    pool = np.sort(np.concatenate([parts.train, parts.val]))
    folds = make_table_folds(df, df["y"].to_numpy(), choice, pool, seed=42)
    assert len(folds) == 5
    when = pd.to_datetime(df["date"])
    test_rows = set(parts.test.tolist())
    for train, val in folds:
        assert when.iloc[train].max() < when.iloc[val].min()
        assert not (set(train.tolist()) | set(val.tolist())) & test_rows


def test_the_folds_of_a_grouped_split_never_share_an_id() -> None:
    df = repeated()
    choice = choose_table_split(df, "y")
    parts = make_table_parts(df, df["y"], choice, SplitPlan())
    pool = np.sort(np.concatenate([parts.train, parts.val]))
    folds = make_table_folds(df, df["y"].to_numpy(), choice, pool, seed=42)
    assert len(folds) == 15  # 5 x 3 as for a random split
    for train, val in folds:
        assert not set(df["customer_id"].iloc[train]) & set(df["customer_id"].iloc[val])


def test_a_split_that_cannot_be_made_says_so() -> None:
    df = timed(60)
    constant = df.assign(date="2024-01-01")
    choice = choose_table_split(constant, "y", time="date")
    with pytest.raises(SplitError, match="same time"):
        make_table_parts(constant, constant["y"], choice, SplitPlan())
    few = repeated(300, ids=3)
    choice = choose_table_split(few, "y", group="customer_id")
    with pytest.raises(SplitError, match="at least 5 are needed"):
        make_table_parts(few, few["y"], choice, SplitPlan())


# -- the baseline on each split -------------------------------------------------------------------


def test_the_baseline_records_the_choice_and_keeps_the_split_columns_out_of_the_features() -> None:
    df = timed()
    choice = choose_table_split(df, "y")
    baseline, task = build_table_baseline(df, "y", split_choice=choice)
    summary = task.split.summary()
    assert summary["strategy"] == "time_holdout" and summary["split_type"] == "time"
    assert summary["time_column"] == "date" and summary["reason"] == choice.reason
    assert summary["acceptance_fold_kind"] == "temporal" and baseline.fold_kind == "temporal"
    assert baseline.split == summary
    assert "date" not in task.features.columns and "date" in task.report["excluded_features"]
    when = pd.to_datetime(df["date"])
    assert when.iloc[task.split.train].max() < when.iloc[task.split.test].min()
    assert task.split.fold_rows.max() >= 0 and not set(task.split.pool.tolist()) & set(
        task.split.test.tolist()
    )

    grouped = repeated()
    baseline, task = build_table_baseline(
        grouped, "y", split_choice=choose_table_split(grouped, "y")
    )
    assert task.split.summary()["strategy"] == "grouped_holdout"
    assert baseline.fold_kind == "grouped"
    assert "customer_id" in task.report["excluded_features"]
    assert "customer_id" not in task.features.columns


def test_without_a_choice_the_baseline_splits_as_it_always_did() -> None:
    _, task = build_table_baseline(frame(), "y")
    summary = task.split.summary()
    assert summary["strategy"] == "random_holdout" and summary["stratified"] is True
    assert summary["acceptance_folds"] == 15
