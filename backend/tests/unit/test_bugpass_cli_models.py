"""Bugs found by attacking the command line, the Python API and the model search."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ml.metrics.kinds import TaskKind
from ml.models.engines import CatBoostModel
from ml.models.search import SearchError, search
from mlpilot import cli

BACKEND = Path(__file__).resolve().parents[2]


def _table(n: int = 150) -> tuple[pd.DataFrame, np.ndarray]:
    x = pd.DataFrame(np.random.default_rng(0).random((n, 2)), columns=["a", "b"])
    return x, (x["a"] > 0.5).astype(int).to_numpy()


def test_build_works_inside_a_running_event_loop(tmp_path: Path) -> None:
    """A notebook: the migration also starts a loop, and failed with "asyncio.run() cannot ..."."""
    script = tmp_path / "notebook.py"
    script.write_text(
        "import asyncio, mlpilot, numpy as np, pandas as pd\n"
        "x = pd.DataFrame(np.random.default_rng(0).random((120, 2)), columns=['a', 'b'])\n"
        "x['y'] = (x.a > .5).astype(int)\n"
        "async def cell():\n"
        "    return mlpilot.build(x, 'y', max_rounds=1)\n"
        "print('built', asyncio.run(cell()).run_id)\n",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "MLPILOT_HOME": str(tmp_path / "home"),
        "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path / 'm.db'}",
        "PYTHONPATH": str(BACKEND),
    }
    done = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "built " in done.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["build", "-d", "x.csv", "-y", "y", "--report"],
        ["audit", "-d", "x.csv", "-y", "y", "--pred-col", "p", "--out"],
        ["export", "--out"],
    ],
)
def test_output_path_that_is_a_folder_is_refused_before_the_work(
    args: list[str], tmp_path: Path
) -> None:
    out = CliRunner().invoke(cli.app, [*args, str(tmp_path)])
    assert out.exit_code == cli.EXIT_FAILED
    assert "is a folder" in out.output


def test_fix_refuses_a_missing_output_folder_before_the_work(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "m.skops"
    args = ["fix", "-d", "x.csv", "--train", "x.csv", "-y", "y", "--model", "m.skops"]
    out = CliRunner().invoke(cli.app, [*args, "--out-model", str(target)])
    assert out.exit_code == cli.EXIT_FAILED
    assert "does not exist; create it first" in out.output


@pytest.mark.parametrize("option", ["--max-cost-usd", "--max-seconds"])
def test_a_limit_of_zero_is_not_no_limit(option: str) -> None:
    out = CliRunner().invoke(cli.app, ["run", option, "0"])
    assert out.exit_code == cli.EXIT_FAILED
    assert f"{option} must be more than 0" in out.output


def test_bad_build_mode_prints_one_error() -> None:
    out = CliRunner().invoke(cli.app, ["build", "-d", "x.csv", "-y", "y", "--mode", "x"])
    assert out.exit_code == cli.EXIT_FAILED
    assert out.output.count("Error:") == 1


async def test_default_run_is_never_a_table_build() -> None:
    """report, export and score said "Run not found" when the newest run came from `build`."""
    relational = SimpleNamespace(id="aaa", task_spec_id="t")
    build = SimpleNamespace(id="bbb", task_spec_id=None)

    class Db:
        async def scalars(self, query: Any) -> Any:
            return SimpleNamespace(all=lambda: [relational, build])

    db: Any = Db()
    assert (await cli.pick_run(db, "p", None)).id == "aaa"
    assert (await cli.pick_run(db, "p", "bbb")).id == "bbb"


@pytest.mark.parametrize("constant", ["features", "target"])
def test_search_with_nothing_to_learn_is_a_search_error(constant: str) -> None:
    """CatBoost's own error got past the caller, which only falls back on a SearchError."""
    x, y = _table()
    if constant == "features":
        x = pd.DataFrame({"a": np.ones(len(x)), "b": pd.Categorical(["k"] * len(x))})
    else:
        y = np.ones(len(x), dtype=int)
    with pytest.raises(SearchError, match="one value only|same target value"):
        search(x, y, np.arange(100), np.arange(100, 150), budget_seconds=5)


def test_catboost_reads_nullable_booleans_with_missing_values() -> None:
    x, y = _table()
    x["flag"] = pd.array([True, None, False] * 50, dtype="boolean")
    model = CatBoostModel(iterations=5).fit(x, y)
    assert model.predict_proba(x).shape == (150, 2)
    assert str(x["flag"].dtype) == "boolean"  # the caller's table is not changed


@pytest.mark.parametrize("classes", [("h", "m"), ("h", "l", "m")])
def test_multiclass_fit_on_rows_with_two_classes(classes: tuple[str, ...]) -> None:
    """LightGBM refuses objective="multiclass" when the rows hold only two classes."""
    x, y = _table()
    codes = np.where(y == 1, len(classes) - 1, 0)
    kind = TaskKind("multiclass", "multiclass", classes)
    model = kind.estimator({"n_estimators": 20}, 0)
    model.fit(x, codes, eval_set=[(x, codes)], eval_metric=kind.eval_metric)
    pred = kind.predict(model, x)
    assert pred.shape == (150, len(classes))
    assert kind.fold_score(codes, pred) < 0.5


def test_start_checks_for_npm_before_starting_the_backend(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location("mlpilot_start", BACKEND.parent / "start.py")
    assert spec is not None and spec.loader is not None
    start = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(start)
    started: list[Any] = []
    monkeypatch.setattr(start, "write_ui_token", lambda token: None)
    monkeypatch.setattr(start, "load_or_create_token", lambda: "t")
    monkeypatch.setattr(start.shutil, "which", lambda name: None)
    monkeypatch.setattr(start.subprocess, "Popen", lambda *a, **k: started.append(a))
    with pytest.raises(SystemExit) as stopped:
        start.main()
    assert stopped.value.code == 1
    assert not started
    assert "npm was not found" in capsys.readouterr().out
