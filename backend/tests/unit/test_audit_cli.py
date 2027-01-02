"""`mlpilot audit`, `mlpilot.audit(...)` and `%audit` (#191): three doors on one service.

The fixture model is a real scikit-learn pipeline, audited as a joblib file (sandboxed), as
predictions in a CSV, as an object, and behind a loopback HTTP endpoint. The leaky table holds a
column that is a copy of the label, which the leakage check proves, so the exit code is tested on
both a clean and a leaky input.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

import mlpilot
from ml.audit import REGISTRY
from ml.audit.adapters import AdapterError
from ml.audit.service import AuditResult, parse_claim
from mlpilot.cli import EXIT_FAILED, EXIT_FINDINGS, app
from tests.unit.test_audit_adapters import _Server

FEATURES = ["a", "b", "c"]
BACKEND = Path(__file__).resolve().parents[2]


def _frame(n: int, seed: int, leak: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=FEATURES)
    df["y"] = ((df["a"] + 0.5 * df["b"] + rng.normal(0, 1.0, n)) > 0).astype(int)
    if leak:
        df["leak"] = df["y"]  # a copy of the label: proven leakage
    return df


@pytest.fixture
def clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _frame(400, 1, False), _frame(300, 2, False)


@pytest.fixture
def leaky() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _frame(400, 1, True), _frame(300, 2, True)


@pytest.fixture
def model(clean: tuple[pd.DataFrame, pd.DataFrame]) -> Any:
    return LogisticRegression().fit(clean[0][FEATURES], clean[0]["y"])


def _write(
    tmp_path: Path, tables: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> dict[str, Path]:
    train, test = tables
    paths = {
        "train": tmp_path / "train.csv",
        "test": tmp_path / "test.csv",
        "scored": tmp_path / "scored.csv",
        "model": tmp_path / "model.joblib",
    }
    train.to_csv(paths["train"], index=False)
    test.to_csv(paths["test"], index=False)
    test.assign(p=model.predict_proba(test[FEATURES])[:, 1]).to_csv(paths["scored"], index=False)
    joblib.dump(model, paths["model"])
    return paths


def _audit(*args: object) -> Any:
    return CliRunner().invoke(app, ["audit", *map(str, args)])


# ---------------------------------------------------------------- the command


def test_cli_on_a_model_file_writes_html_and_json_and_exits_zero_when_clean(
    tmp_path: Path, clean: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    p = _write(tmp_path, clean, model)
    html, js = tmp_path / "report.html", tmp_path / "report.json"
    result = _audit("--data", p["test"], "--target", "y", "--model", p["model"], "--train", p["train"],
                    "--claim", "auc=0.91", "--out", html, "--out", js)  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Verdict:" in result.output and "Report written to" in result.output
    assert html.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html")
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 1 and doc["run"]["target"] == "y"
    assert doc["claimed_metric"] == {"name": "auc", "value": 0.91, "split": None}
    assert doc["severity_counts"]["critical"] == 0
    assert set(doc["run"]["data_hashes"]) == {"data", "train", "predictions"}  # a model ran


def test_cli_exits_with_findings_on_a_leak_and_fail_on_decides_the_bar(
    tmp_path: Path, leaky: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    p = _write(tmp_path, leaky, model)
    base = ["--data", p["scored"], "--target", "y", "--pred-col", "p", "--train", p["train"]]
    bad = _audit(*base, "--json")
    assert bad.exit_code == EXIT_FINDINGS, bad.output
    doc = json.loads(bad.stdout)  # --json: the report on stdout, nothing else
    leaks = [f for f in doc["findings"] if f["severity"] == "critical"]
    assert leaks and all(f["repro"].strip() for f in leaks)
    assert "at or above high" in bad.stderr
    assert _audit(*base, "--fail-on", "none").exit_code == 0
    assert _audit(*base, "--fail-on", "low").exit_code == EXIT_FINDINGS


def test_cli_with_predictions_reports_model_checks_as_not_available(
    tmp_path: Path, clean: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    p = _write(tmp_path, clean, model)
    result = _audit("--data", p["scored"], "--target", "y", "--pred-col", "p")
    assert result.exit_code == 0, result.output
    doc = json.loads(
        _audit("--data", p["scored"], "--target", "y", "--pred-col", "p", "--json").stdout
    )
    assert set(doc["run"]["data_hashes"]) == {"data", "predictions"}


def test_cli_runs_every_registered_check(
    tmp_path: Path, clean: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    p = _write(tmp_path, clean, model)
    run = json.loads(
        _audit("--data", p["test"], "--target", "y", "--model", p["model"], "--json").stdout
    )
    assert set(run["run"]["check_versions"]) == {c.id for c in REGISTRY.get()}


def test_cli_audits_an_http_endpoint(
    tmp_path: Path, clean: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    p = _write(tmp_path, clean, model)
    server = _Server(model)
    try:
        result = _audit("--data", p["test"], "--target", "y", "--endpoint", server.url,
                        "--features", "a,b,c", "--json")  # fmt: skip
    finally:
        server.close()
    assert result.exit_code == 0, result.output
    assert server.received and set(server.received[0][0]) == set(FEATURES)  # features only
    assert "predictions" in json.loads(result.stdout)["run"]["data_hashes"]


def test_cli_failures_are_loud_not_empty(
    tmp_path: Path, clean: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    p = _write(tmp_path, clean, model)
    for args, message in [
        (["--data", p["test"], "--target", "y"], "exactly one of"),
        (["--data", p["test"], "--target", "y", "--pred-col", "p", "--model", p["model"]], "exactly one"),
        (["--data", p["scored"], "--target", "y", "--pred-col", "nope"], "not in the table"),
        (["--data", p["scored"], "--target", "nope", "--pred-col", "p"], "target column"),
        (["--data", p["scored"], "--target", "y", "--pred-col", "p", "--claim", "nonsense"], "claim must"),
        (["--data", p["scored"], "--target", "y", "--pred-col", "p", "--fail-on", "bad"], "--fail-on"),
        (["--data", tmp_path / "gone.csv", "--target", "y", "--pred-col", "p"], ""),
    ]:  # fmt: skip
        result = _audit(*args)
        assert result.exit_code == EXIT_FAILED, (args, result.output)
        assert message in result.output, (args, result.output)


# ---------------------------------------------------------------- the Python API


def test_python_api_returns_findings_html_and_a_notebook_view(
    leaky: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    train, test = leaky
    result = mlpilot.audit(
        model, test[FEATURES], test["y"], train[FEATURES], train["y"], claim="auc=0.91"
    )
    assert isinstance(result, AuditResult)
    assert {f.check_id for f in result.findings} >= {c.id for c in REGISTRY.get()}
    assert result.run.claimed_metric is not None and result.run.claimed_metric.value == 0.91
    assert result.to_html().lstrip().lower().startswith("<!doctype html")
    assert "<iframe" in result._repr_html_() and "Verdict" in str(result)
    # no leak in the columns this model was given: nothing critical. The made-up claim (0.91) and
    # the error near the class boundary are rightly reported by the evaluation and slice checks.
    assert result.verdict != "do not ship"
    assert not [f for f in result.findings if f.status == "found" and f.severity == "critical"]
    # the same service as the command: same checks, same versions, on the same rows
    assert result.run.check_versions == {c.id: c.version for c in REGISTRY.get()}
    assert result.run.rows == len(test) and set(result.run.data_hashes) == {
        "data",
        "train",
        "predictions",
    }


def test_python_api_finds_the_leak_the_command_finds(
    tmp_path: Path, leaky: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    train, test = leaky
    result = mlpilot.audit(
        model, test[FEATURES + ["leak"]], test["y"], train.drop(columns="y"), train["y"]
    )
    assert (
        any(f.severity == "critical" for f in result.failing()) and result.verdict == "do not ship"
    )
    assert result.save(tmp_path / "r.md").read_text(encoding="utf-8").strip()


def test_python_api_argument_errors_are_loud(
    clean: tuple[pd.DataFrame, pd.DataFrame], model: Any
) -> None:
    _, test = clean
    with pytest.raises(ValueError, match="together"):
        mlpilot.audit(model, test[FEATURES], test["y"], X_train=test[FEATURES])
    with pytest.raises(ValueError, match="rows"):
        mlpilot.audit(model, test[FEATURES], test["y"][:5])
    with pytest.raises(ValueError, match="already has"):
        mlpilot.audit(model, test, test["y"])
    with pytest.raises(ValueError, match="claim must"):
        mlpilot.audit(model, test[FEATURES], test["y"], claim="auc is high")


def test_parse_claim() -> None:
    assert parse_claim("AUC = 0.91").model_dump() == {"name": "AUC", "value": 0.91, "split": None}
    assert parse_claim({"auc": 0.9}) is not None and parse_claim(None) is None
    with pytest.raises(ValueError, match="one metric"):
        parse_claim({"a": 1, "b": 2})


def test_import_needs_no_ipython_and_no_server_code() -> None:
    code = (
        "import sys, mlpilot, mlpilot.jupyter; "
        "assert 'IPython' not in sys.modules and 'app.core.config' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=BACKEND, check=True)


def test_arrays_work_and_mixed_up_inputs_are_explained() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    fitted = LogisticRegression().fit(X[:200], y[:200])
    assert mlpilot.audit(fitted, X[200:], y[200:]).verdict
    with pytest.raises(ValueError, match="is the order X, y"):
        mlpilot.audit(fitted, y[200:], X[200:])
    with pytest.raises(ValueError, match="X_train has 200 rows, y_train has 300"):
        mlpilot.audit(fitted, X[200:], y[200:], X[:200], y)
    with pytest.raises(AdapterError, match="form the model was trained on"):
        mlpilot.audit(fitted, X[200:], np.where(y[200:] == 1, "yes", "no"))


# ---------------------------------------------------------------- the notebook magic


def test_the_magic_runs_in_a_headless_ipython_shell(
    leaky: tuple[pd.DataFrame, pd.DataFrame], model: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("IPython")
    from IPython.core.interactiveshell import InteractiveShell

    train, test = leaky
    shell = InteractiveShell.instance()
    try:
        shell.run_line_magic("load_ext", "mlpilot")
        shell.user_ns.update(
            model=model,
            X_test=test[FEATURES + ["leak"]],
            y_test=test["y"],
            X_train=train[FEATURES + ["leak"]],
            y_train=train["y"],
        )
        result = shell.run_line_magic(
            "audit", "model X_test y_test X_train y_train --claim auc=0.91"
        )
        assert isinstance(result, AuditResult) and result.verdict == "do not ship"
        assert result.run.claimed_metric is not None and result.run.claimed_metric.name == "auc"
        assert "iframe" in shell.display_formatter.format(result)[0]["text/html"]
        from IPython.utils.capture import capture_output

        with capture_output() as shown:
            result.show()
        assert "<iframe" in shown.outputs[0].data["text/html"]
        with pytest.raises(ValueError, match="Usage: %audit"):
            shell.run_line_magic("audit", "model")
        # Expressions with brackets, quotes and spaces are one argument each; an id can be named.
        shell.user_ns["test"] = test.assign(person=range(len(test)))
        again = shell.run_line_magic(
            "audit", "model test.drop(columns=['y', 'person']) test['y'] --claim 'auc=0.91'"
        )
        assert again.verdict
        with pytest.raises(ValueError, match="nobody"):
            shell.run_line_magic("audit", "model X_test y_test --id nobody")
    finally:
        InteractiveShell.clear_instance()
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------- the quickstart examples


def _doc_blocks(language: str) -> list[str]:
    text = (BACKEND.parent / "docs" / "quickstart.md").read_text(encoding="utf-8")
    return re.findall(rf"```{language} audit-example\n(.*?)```", text, re.DOTALL)


def test_the_quickstart_audit_examples_run(
    tmp_path: Path,
    clean: tuple[pd.DataFrame, pd.DataFrame],
    model: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(tmp_path, clean, model)
    (python_block,) = _doc_blocks("python")
    assert len(python_block.strip().splitlines()) == 5
    done = subprocess.run(
        [sys.executable, "-c", python_block],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(BACKEND)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Verdict:" in done.stdout

    monkeypatch.chdir(tmp_path)
    (bash_block,) = _doc_blocks("bash")
    for line in bash_block.strip().splitlines():
        command = shlex.split(line)
        assert command[:2] == ["mlpilot", "audit"]
        result = CliRunner().invoke(app, command[1:])
        assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))["verdict"]
    assert (tmp_path / "audit.html").stat().st_size > 0


def test_the_same_person_on_both_sides_is_found_when_the_id_is_named(tmp_path: Path) -> None:
    def rows(people: range, seed: int) -> pd.DataFrame:
        df = _frame(300, seed, False)
        return df.assign(person=np.resize(list(people), 300), p=df["a"] > 0)

    rows(range(40), 1).to_csv(tmp_path / "train.csv", index=False)
    rows(range(30, 70), 2).to_csv(tmp_path / "test.csv", index=False)
    args = ["--data", tmp_path / "test.csv", "--target", "y", "--pred-col", "p"]
    args += ["--train", tmp_path / "train.csv", "--json", "--fail-on", "none"]

    def overlap(*extra: str) -> list[str]:
        found = json.loads(_audit(*args, *extra).stdout)["findings"]
        return [f["explanation"] for f in found if f["check_id"] == "leakage.train_test_overlap"]

    assert overlap() == []  # nothing says who a row is about
    assert any("person" in text for text in overlap("--id", "person"))
