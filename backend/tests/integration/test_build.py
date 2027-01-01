"""Single-table builder mode (#198): ``mlpilot.build`` and ``mlpilot build`` on one table.

The run is the one of an uploaded file (the table run service, the one run loop), started from a
DataFrame, a CSV or a Parquet file. The language model is the offline stub; where a feature is
wanted the planner is scripted. These tests are plain functions on purpose: ``mlpilot.build`` is
what a notebook calls, and it runs its own event loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from typer.testing import CliRunner

import mlpilot
from app.core import datasets
from app.services import llm_gateway
from ml.agents import run_loop
from ml.experiments.planner import ExperimentPlanner
from mlpilot import cli
from tests.fixtures.gateway import stub_gateway
from tests.fixtures.tables import SUMMED, frame, repeated, summed, timed


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, metadata_db_url: str) -> None:
    """The offline stub, an empty upload folder, and the migrated test database."""
    monkeypatch.setattr(cli, "migrate", lambda: None)
    monkeypatch.setattr(llm_gateway, "make_gateway", stub_gateway)
    monkeypatch.setattr(datasets, "UPLOAD_DIR", tmp_path / "uploads")


@pytest.fixture
def scripted_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stub has no planner output; propose one real formula (the signal of the test tables)."""
    answers = iter(
        [
            {"name": "total", "formula": SUMMED},
            {"name": "x3_doubled", "formula": "x3 + x3"},
        ]
    )

    async def propose(self: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            **next(answers),
            "reason": "the label depends on the sum",
            "non_redundant_reasoning": "new",
        }

    monkeypatch.setattr(ExperimentPlanner, "generate_next_hypothesis", propose)


@pytest.fixture
def test_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """How many rows each scoring of the test rows was given: the spy on the test set."""
    calls: list[int] = []
    real = run_loop.score_test

    def spy(model: Any, features: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> dict[str, float]:
        calls.append(len(y))
        return real(model, features, y, **kwargs)

    monkeypatch.setattr(run_loop, "score_test", spy)
    return calls


def stored(metadata_db_url: str, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The run's manifest and its experiments' manifests, read back from the metadata database."""
    import json

    engine = create_engine(metadata_db_url.replace("sqlite+aiosqlite", "sqlite"))
    with engine.connect() as conn:
        run = conn.execute(text("SELECT manifest FROM runs WHERE id = :r"), {"r": run_id}).one()
        exps = conn.execute(
            text("SELECT manifest, parameters FROM experiments WHERE run_id = :r"), {"r": run_id}
        ).all()
    engine.dispose()
    return json.loads(run[0]), [
        {"manifest": json.loads(m), "parameters": json.loads(p)} for m, p in exps
    ]


# -- the choice is made and recorded --------------------------------------------------------------


def test_a_table_with_a_timestamp_gets_a_time_split_recorded_in_the_manifest(
    metadata_db_url: str, test_calls: list[int]
) -> None:
    df = timed()
    built = mlpilot.build(df, "y")

    assert built.split["split_type"] == "time" and built.split["strategy"] == "time_holdout"
    assert built.split["time_column"] == "date" and built.split["time_column_source"] == "detected"
    assert "latest 20%" in built.split["reason"]
    # the test rows are the latest ones: the split boundaries are dates, and the test starts last
    assert built.split["first_time"] < built.split["val_from"] < built.split["test_from"]
    assert [built.split[k] for k in ("n_train", "n_val", "n_test")] == [720, 240, 240]

    run_manifest, experiments = stored(metadata_db_url, built.run_id)
    assert run_manifest["split_choice"]["kind"] == "time"
    assert run_manifest["split_choice"]["time_column"] == "date"
    assert run_manifest["split_choice"]["reason"] == built.split["reason"]
    assert run_manifest["split"]["split_type"] == "time"
    assert built.manifest == run_manifest
    # every experiment of the run carries the choice and its reason
    assert experiments and all(
        e["manifest"]["split"]["split_type"] == "time"
        and e["manifest"]["split"]["reason"] == built.split["reason"]
        and e["parameters"]["split_choice"]["time_column"] == "date"
        for e in experiments
    )
    # the date decides the split and is not a feature
    assert "date" not in built.feature_names
    assert test_calls == [240]  # the test rows were scored once, and they are the latest 240
    print(f"\n{built}\nsplit: {built.split['reason']}")


def test_a_table_with_repeated_ids_gets_a_grouped_split_recorded_in_the_manifest(
    metadata_db_url: str,
) -> None:
    df = repeated()
    built = mlpilot.build(df, "y")

    assert built.split["split_type"] == "grouped" and built.split["id_column"] == "customer_id"
    assert built.split["ids_in_two_parts"] == 0
    assert (
        built.split["ids_in_training"]
        + built.split["ids_in_validation"]
        + built.split["ids_in_test"]
        == df["customer_id"].nunique()
    )
    assert "never saw" in built.split["reason"]
    run_manifest, experiments = stored(metadata_db_url, built.run_id)
    assert run_manifest["split_choice"]["kind"] == "grouped"
    assert run_manifest["split_choice"]["group_column"] == "customer_id"
    assert all(e["manifest"]["split"]["split_type"] == "grouped" for e in experiments)
    assert "customer_id" not in built.feature_names
    print(f"\n{built}\nsplit: {built.split['reason']}")


def test_a_table_with_neither_is_split_at_random_and_the_user_can_name_the_columns() -> None:
    plain = mlpilot.build(frame(), "y")
    assert plain.split["split_type"] == "stratified" and plain.split["strategy"] == "random_holdout"

    df = frame(period=np.repeat(np.arange(12), 100), account=np.tile(np.arange(120), 10))
    by_time = mlpilot.build(df, "y", time="period")
    assert (by_time.split["split_type"], by_time.split["time_column_source"]) == ("time", "user")
    by_id = mlpilot.build(df, "y", id="account")
    assert (by_id.split["split_type"], by_id.split["id_column_source"]) == ("grouped", "user")
    assert mlpilot.build(df, "y", group="account").split["split_type"] == "grouped"
    with pytest.raises(ValueError, match="id= and group="):
        mlpilot.build(df, "y", id="account", group="period")


# -- a notebook calls build -----------------------------------------------------------------------


def test_a_notebook_calls_build_and_gets_a_model_metrics_and_a_report(
    scripted_features: None, test_calls: list[int]
) -> None:
    from mlpilot import build  # as in a notebook: `from mlpilot import build`

    df = summed()
    built = build(df, "y", max_rounds=2)

    # a model that predicts
    assert built.status == "ready"
    probabilities = built.model.predict_proba(built.frame)[:, 1]
    assert (
        probabilities.shape == (len(df),)
        and 0.0 <= probabilities.min() <= probabilities.max() <= 1.0
    )
    assert built.feature_names[-1] == "total"
    assert built.features == [{"name": "total", "formula": SUMMED}]

    # metrics: the test rows were scored once, after the decisions
    test = built.metrics["test"]
    assert test is not None and test["pr_auc"] > test["base_rate"] and test["n_test"] == 600
    assert test_calls == [600]
    assert (
        built.metrics["validation"]["pr_auc"]
        > built.metrics["baseline_validation"]["pr_auc"] - 0.05
    )
    assert built.test_error is None

    # a report that says what was done, in Markdown and HTML
    text_out = str(built.report)
    assert text_out == built.report.markdown == built.report._repr_markdown_()
    assert built.report.sections == [
        "Summary",
        "Audit of the model",
        "How the rows were split",
        "Features tried",
        "What this does not show",
        "To reproduce it",
    ]
    assert built.split["reason"] in text_out
    assert "scored once" in text_out and SUMMED in text_out
    assert "| total |" in text_out and "| x3_doubled |" in text_out
    assert "| PR-AUC |" in text_out and "date" in text_out
    assert "<h1>" in built.report.html and "<script" not in built.report.html
    print(f"\n{built}\n" + text_out)


def test_without_a_language_model_the_build_is_the_baseline_and_says_so() -> None:
    built = mlpilot.build(timed(), "y")
    assert built.stop_reason == "no_llm" and built.features == []
    assert built.metrics["test"] is not None
    assert "No language model answered" in built.report.markdown


def test_csv_and_parquet_files_build_the_same_model_as_the_dataframe(tmp_path: Path) -> None:
    df = timed(900)
    df.to_csv(tmp_path / "events.csv", index=False)
    df.to_parquet(tmp_path / "events.parquet", index=False)

    from_frame = mlpilot.build(df, "y")
    from_csv = mlpilot.build(str(tmp_path / "events.csv"), "y")
    from_parquet = mlpilot.build(tmp_path / "events.parquet", "y")

    for built in (from_frame, from_csv, from_parquet):
        assert built.split["split_type"] == "time" and built.split["time_column"] == "date"
    assert from_csv.metrics["test"] == from_frame.metrics["test"]
    assert from_csv.data_version_id == from_frame.data_version_id  # the same bytes: one version
    assert from_parquet.metrics["test"] is not None


def test_a_build_that_cannot_be_made_fails_loudly(tmp_path: Path) -> None:
    df = timed()
    with pytest.raises(RuntimeError, match="'nope' is not in the table"):
        mlpilot.build(df, "nope")
    with pytest.raises(RuntimeError, match="'when' is not in the table"):
        mlpilot.build(df, "y", time="when")
    with pytest.raises(RuntimeError, match="neither times nor numbers"):
        mlpilot.build(df, "y", time="plan")
    with pytest.raises(RuntimeError, match="two-class"):
        mlpilot.build(df.assign(y=np.arange(len(df)) % 3), "y")
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a CSV or Parquet file"):
        mlpilot.build(tmp_path / "notes.txt", "y")
    with pytest.raises(FileNotFoundError):
        mlpilot.build(tmp_path / "missing.csv", "y")


# -- the command line calls the same service ------------------------------------------------------


def test_the_command_line_builds_from_a_file_and_writes_the_report(tmp_path: Path) -> None:
    timed().to_csv(tmp_path / "events.csv", index=False)
    out = tmp_path / "report.md"
    result = CliRunner().invoke(
        cli.app,
        ["build", "--data", str(tmp_path / "events.csv"), "--target", "y", "--report", str(out)],
    )
    print(f"\n$ mlpilot build --data events.csv --target y --report report.md\n{result.output}")
    assert result.exit_code == 0, (result.output, result.exception)
    assert "split: time." in result.output and "'date'" in result.output
    assert "rows: train 720, validation 240, test 240" in result.output
    assert "test PR-AUC (scored once, at the end):" in result.output
    report = out.read_text(encoding="utf-8")
    assert "How the rows were split" in report and "model report" in report

    named = CliRunner().invoke(
        cli.app,
        ["build", "--data", str(tmp_path / "events.csv"), "--target", "y", "--id", "row_id"],
    )
    assert named.exit_code == 0, (named.output, named.exception)
    assert "split: time." in named.output  # time still wins over an id

    missing = CliRunner().invoke(
        cli.app, ["build", "--data", str(tmp_path / "no.csv"), "--target", "y"]
    )
    assert missing.exit_code == 1 and "There is no file at" in missing.output
    bad = CliRunner().invoke(
        cli.app, ["build", "--data", str(tmp_path / "events.csv"), "--target", "nope"]
    )
    assert bad.exit_code == 1 and "'nope' is not in the table" in bad.output


# -- a time budget adds the model search (#199) ---------------------------------------------------


def budgets(metadata_db_url: str, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The run's budget and what it used, read back from the metadata database."""
    import json

    engine = create_engine(metadata_db_url.replace("sqlite+aiosqlite", "sqlite"))
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT budget, budget_used FROM runs WHERE id = :r"), {"r": run_id}
        ).one()
    engine.dispose()
    return json.loads(row[0]), json.loads(row[1])


def test_a_build_with_a_time_budget_searches_models_and_scores_the_test_rows_once(
    metadata_db_url: str, test_calls: list[int]
) -> None:
    from ml.models.search import Ensemble

    built = mlpilot.build(frame(), "y", budget="10s")

    searched = built.model_search
    assert searched is not None and searched["status"] == "ran"
    assert 0 < searched["budget_seconds"] <= 10  # what was left after the baseline and the loop
    assert searched["wall_seconds"] <= 1.1 * searched["budget_seconds"]
    assert searched["cpu_seconds"] > 0 and searched["trials"]
    assert 1 <= len(searched["ensemble"]["members"]) <= 3
    assert {t["engine"] for t in searched["trials"]} == {"lightgbm", "catboost"}
    # the model handed back is the ensemble the test rows were scored with, once
    assert isinstance(built.model, Ensemble)
    assert test_calls == [240] and built.metrics["test"] is not None
    prob = built.model.predict_proba(built.frame)[:, 1]
    assert prob.shape == (1200,) and 0.0 <= prob.min() <= prob.max() <= 1.0
    # the validation metrics are the ensemble's (selection scores, as the record says)
    assert built.metrics["validation"]["pr_auc"] == pytest.approx(
        searched["ensemble"]["val_score"], abs=1e-6
    )

    run_manifest, experiments = stored(metadata_db_url, built.run_id)
    assert run_manifest["model_search"] == searched
    champion = [e for e in experiments if "model_search" in e["manifest"]]
    assert len(champion) == 1
    assert "budgeted model search" in champion[0]["manifest"]["final_model"]
    budget, used = budgets(metadata_db_url, built.run_id)
    assert budget["time_budget_seconds"] == 10.0
    assert used["wall_seconds"] <= 11.0 and used["cpu_seconds"] > 0
    print(f"\n{built}\nmodel search: {searched['ensemble']}, {searched['wall_seconds']} s")


def test_every_run_records_its_wall_time_and_cpu_time(metadata_db_url: str) -> None:
    built = mlpilot.build(frame(), "y")
    assert built.model_search is None
    budget, used = budgets(metadata_db_url, built.run_id)
    assert budget["time_budget_seconds"] is None
    assert used["wall_seconds"] > 0 and used["cpu_seconds"] > 0


def test_the_command_line_takes_a_budget(tmp_path: Path) -> None:
    frame().to_csv(tmp_path / "table.csv", index=False)
    args = ["build", "--data", str(tmp_path / "table.csv"), "--target", "y"]
    result = CliRunner().invoke(cli.app, [*args, "--budget", "10s"])
    print(f"\n$ mlpilot build --data table.csv --target y --budget 10s\n{result.output}")
    assert result.exit_code == 0, (result.output, result.exception)
    assert "model search:" in result.output and "s CPU" in result.output
    bad = CliRunner().invoke(cli.app, [*args, "--budget", "soon"])
    assert bad.exit_code == 1 and "A time budget is like 90s, 5m or 1h" in bad.output
    with pytest.raises(ValueError, match="more than 0 seconds"):
        mlpilot.build(frame(), "y", budget=0)


# -- auto, guided, manual (#202) --------------------------------------------------------------------


def test_guided_asks_before_each_feature_and_a_no_keeps_it_out(scripted_features: None) -> None:
    asked: list[str] = []

    def no(proposal: dict[str, Any]) -> bool:
        asked.append(proposal["name"])
        return False

    built = mlpilot.build(summed(), "y", mode="guided", approve=no)
    assert asked[:2] == ["total", "x3_doubled"] and built.features == []
    assert built.manifest["mode"] == "guided"
    with pytest.raises(ValueError, match="approve"):
        mlpilot.build(summed(), "y", mode="guided")


def test_manual_measures_and_suggests_but_adds_nothing(
    scripted_features: None, metadata_db_url: str
) -> None:
    built = mlpilot.build(summed(), "y", mode="manual")
    assert built.features == [] and "total" not in built.feature_names
    engine = create_engine(metadata_db_url.replace("sqlite+aiosqlite", "sqlite"))
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT status, gain FROM features WHERE run_id = :r AND name = 'total'"),
            {"r": built.run_id},
        ).all()
    engine.dispose()
    assert [r[0] for r in rows] == ["suggested"] and "mean_gain" in rows[0][1]  # it was measured
