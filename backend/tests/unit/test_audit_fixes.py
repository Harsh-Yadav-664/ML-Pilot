"""Fix loop (#201): a planted leak is removed in auto mode; guided mode applies only what is approved."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

import mlpilot
from ml.audit import fixes
from ml.audit.adapters import from_model, load_model_file
from ml.audit.fixes import FixError, FixReport, fix_and_reaudit, propose_fixes
from ml.audit.runner import run_audit
from ml.audit.types import AuditFinding
from mlpilot import cli

CHECKS = ["leakage.target_copy", "leakage.duplicate_rows", "leakage.id_column"]


def _tables(dup: bool = False):
    def make(n: int, seed: int) -> pd.DataFrame:
        r = np.random.default_rng(seed)
        x1, x2 = r.normal(size=n), r.normal(size=n)
        y = (x1 + 0.5 * x2 + r.normal(0, 1.0, n) > 0).astype(int)
        return pd.DataFrame({"x1": x1, "x2": x2, "leak": y, "y": y})

    train, test = make(600, 1), make(600, 2)
    if dup:
        train = pd.concat([train, train.iloc[:300]], ignore_index=True)
    return train, test


def _input(dup: bool = False):
    train, test = _tables(dup)
    cols = ["x1", "x2", "leak"]
    model = RandomForestClassifier(n_estimators=50, random_state=0).fit(train[cols], train["y"])
    return from_model(test, "y", model, feature_columns=cols, train=train)


def test_auto_mode_removes_a_planted_leak_and_reports_the_honest_score() -> None:
    r = fix_and_reaudit(_input(), "auto", checks=CHECKS)
    assert [f.column for f in r.applied if f.kind == "drop_column"] == ["leak"]
    assert any(f.status == "found" and f.severity == "critical" for f in r.before.findings)
    assert r.after is not None
    assert not [f for f in r.after.findings if f.status == "found"]  # the re-audit is clean
    assert r.metric == "roc_auc"
    assert r.metric_before is not None and r.metric_before > 0.99  # the leaky score
    assert r.metric_after is not None and 0.6 < r.metric_after < 0.9  # the honest one
    assert "'leak'" in r.code


def test_guided_mode_applies_only_the_approved_fixes() -> None:
    inp = _input(dup=True)
    proposed = propose_fixes(run_audit(inp, CHECKS))
    assert {f.kind for f in proposed} == {"drop_column", "deduplicate"}
    r = fix_and_reaudit(inp, "guided", approve=lambda f: f.kind == "deduplicate", checks=CHECKS)
    assert [f.kind for f in r.applied] == ["deduplicate"]
    assert r.after is not None
    still = {f.check_id for f in r.after.findings if f.status == "found"}
    assert "leakage.target_copy" in still and "leakage.duplicate_rows" not in still


def test_manual_mode_applies_nothing_and_shows_code() -> None:
    r = fix_and_reaudit(_input(), "manual", checks=CHECKS)
    assert r.applied == [] and r.after is None and "leak" in r.code


def test_guided_mode_without_an_approver_is_refused_and_refit_needs_a_model() -> None:
    with pytest.raises(ValueError):
        fix_and_reaudit(_input(), "guided", checks=CHECKS)
    inp = _input()
    no_model = type(inp)(data=inp.data, target="y", predictions=inp.predictions, train=inp.train)
    with pytest.raises(FixError):
        fix_and_reaudit(no_model, "auto", checks=CHECKS)


def test_auto_does_not_delete_a_legitimate_historical_signal_on_name_alone():
    train, test = _tables()
    train, test = [
        df.drop(columns="leak").rename(columns={"x1": "past_orders", "y": "future_orders"})
        for df in (train, test)
    ]
    cols = ["past_orders", "x2"]
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(
        train[cols], train.future_orders
    )
    inp = from_model(test, "future_orders", model, feature_columns=cols, train=train)
    result = fix_and_reaudit(inp, "auto", checks=["leakage.name_tokens"])
    assert result.proposed and not result.applied and result.after is None
    assert "review" in result.note.lower()
    assert fix_and_reaudit(
        inp, "guided", approve=lambda _: True, checks=["leakage.name_tokens"]
    ).applied


def _rows(n: int, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": r.normal(size=n), "x2": r.normal(size=n)})
    df["y"] = (df["x1"] + r.normal(0, 1.0, n) > 0).astype(int)
    return df


def _finding(check_id: str, **evidence: object) -> AuditFinding:
    return AuditFinding(
        check_id=check_id,
        status="found",
        severity="high",
        title="t",
        explanation="e",
        evidence=evidence,
        repro="r",
    )


def test_a_random_split_is_redone_by_time_with_the_same_sizes() -> None:
    df = _rows(900, 3).assign(t=pd.date_range("2024-01-01", periods=900, freq="h"))
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    train, test = df.iloc[:600], df.iloc[600:]
    model = LogisticRegression().fit(train[["x1", "x2"]], train["y"])
    inp = from_model(test, "y", model, feature_columns=["x1", "x2"], train=train, time_column="t")
    r = fix_and_reaudit(inp, "auto", checks=["leakage.random_split_time_order"])
    assert [f.kind for f in r.applied] == ["split_by_time"]
    assert "not directly comparable" in r.note  # other rows are scored now
    assert r.after is not None and not [f for f in r.after.findings if f.status == "found"]
    # the printed code gives the same split
    scope = {"pd": pd, "train_df": train, "df": test}
    exec(r.applied[0].code, scope)  # noqa: S102 - our own fixed text, run as a reader would
    assert scope["train_df"]["t"].max() < scope["df"]["t"].min() and len(scope["df"]) == 300


def test_a_scaler_fitted_on_all_rows_is_refitted_on_the_training_rows() -> None:
    raw = pd.concat([_rows(600, 4), _rows(300, 5).assign(x1=lambda d: d["x1"] + 3)])
    raw["x1"] = (raw["x1"] - raw["x1"].mean()) / raw["x1"].std(ddof=0)
    train, test = raw.iloc[:600].reset_index(drop=True), raw.iloc[600:].reset_index(drop=True)
    model = LogisticRegression().fit(train[["x1", "x2"]], train["y"])
    inp = from_model(test, "y", model, feature_columns=["x1", "x2"], train=train)
    check = ["leakage.preprocessing_fit_on_all"]
    r = fix_and_reaudit(inp, "auto", checks=check)
    assert [(f.kind, f.column) for f in r.applied] == [("refit_preprocessing", "x1")]
    assert r.after is not None and not [f for f in r.after.findings if f.status == "found"]


def test_rows_shared_with_training_are_dropped_only_when_approved() -> None:
    train = _rows(600, 6)
    test = pd.concat([_rows(300, 7), train.iloc[:100]], ignore_index=True)
    model = LogisticRegression().fit(train[["x1", "x2"]], train["y"])
    inp = from_model(test, "y", model, feature_columns=["x1", "x2"], train=train)
    check = ["leakage.train_test_overlap"]
    assert fix_and_reaudit(inp, "auto", checks=check).applied == []
    r = fix_and_reaudit(inp, "guided", approve=lambda f: True, checks=check)
    assert [f.kind for f in r.applied] == ["drop_overlap"] and "not directly comparable" in r.note
    assert r.after is not None and not [f for f in r.after.findings if f.status == "found"]


def _improve(
    monkeypatch: pytest.MonkeyPatch, train: pd.DataFrame, test: pd.DataFrame, f: AuditFinding
) -> FixReport:
    """The fix loop on one given finding: the checks have their own tests."""
    real = fixes.run_audit
    monkeypatch.setattr(
        fixes, "run_audit", lambda *a, **k: real(*a, **k).model_copy(update={"findings": [f]})
    )
    cols = [c for c in train.columns if c != "y"]
    model = LogisticRegression().fit(train[cols], train["y"])
    inp = from_model(test, "y", model, feature_columns=cols, train=train)
    return fix_and_reaudit(inp, "auto", checks=["leakage.target_copy"])


def test_class_weights_are_kept_only_when_they_win_on_training_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rare(n: int, seed: int, shift: float) -> pd.DataFrame:
        r = np.random.default_rng(seed)
        y = (r.random(n) < 0.08).astype(int)
        return pd.DataFrame({"x": r.normal(size=n) + shift * y, "y": y})

    found = _finding("evaluation.metric_misuse", majority_share=0.92)
    won = _improve(monkeypatch, rare(3000, 1, 1.5), rare(1000, 2, 1.5), found)
    assert [f.kind for f in won.applied] == ["rebalance"] and won.trials[0].gain > 0
    assert won.model.get_params()["class_weight"] == "balanced"
    # no signal at all: the weights cannot help, and the model stays as it was
    lost = _improve(monkeypatch, rare(3000, 1, 0.0), rare(1000, 2, 0.0), found)
    assert lost.applied == [] and not lost.trials[0].kept and lost.after is None
    assert "nothing changed" in lost.note


def test_a_failing_group_gets_its_own_input_and_the_model_can_be_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def rows(n: int, seed: int) -> pd.DataFrame:
        r = np.random.default_rng(seed)
        df = pd.DataFrame({"x": r.normal(size=n), "age": r.uniform(20, 80, n)})
        logit = df["x"] + 3.0 * ((df["age"] >= 40) & (df["age"] < 50))
        df["y"] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        return df

    group = {"column": "age", "low": 40.0, "high": 50.0}
    found = _finding(
        "slices.discovery",
        filter="(df['age'] >= 40) & (df['age'] < 50)",
        conditions=[group],
    )
    test = rows(1000, 2)
    r = _improve(monkeypatch, rows(3000, 1), test, found)
    assert [f.kind for f in r.applied] == ["slice_feature"]
    assert r.metric_after is not None and r.metric_before is not None
    assert r.metric_after > r.metric_before

    skops_io = pytest.importorskip("skops.io")
    skops_io.dump(r.model, tmp_path / "m.skops")
    again = load_model_file(tmp_path / "m.skops")
    assert np.allclose(
        again.predict_proba(test)[:, 1], r.model.predict_proba(test[["x", "age"]])[:, 1]
    )


def test_probabilities_are_recalibrated_when_it_lowers_the_log_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tests.unit.test_audit_fixes.LogisticRegression",
        lambda: RandomForestClassifier(n_estimators=20, random_state=0),
    )
    r = _improve(monkeypatch, _rows(1500, 8), _rows(500, 9), _finding("robustness.calibration"))
    assert [f.kind for f in r.applied] == ["recalibrate"] and r.trials[0].metric == "log loss"


def test_the_command_and_the_function_fix_a_saved_model(tmp_path: Path) -> None:
    skops_io = pytest.importorskip("skops.io")
    train, test = _tables()
    cols = ["x1", "x2", "leak"]
    model = LogisticRegression().fit(train[cols], train["y"])
    skops_io.dump(model, tmp_path / "m.skops")
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    args = ["fix", "-d", tmp_path / "test.csv", "--train", tmp_path / "train.csv", "-y", "y"]
    args += ["--model", tmp_path / "m.skops", "--features", ",".join(cols)]

    def run(*extra: object, **kw: object):
        return CliRunner().invoke(cli.app, [str(a) for a in (*args, *extra)], **kw)  # type: ignore[arg-type]

    out = tmp_path / "fixed.skops"
    auto = run("--mode", "auto", "--out-model", out)
    assert auto.exit_code == 0, auto.output
    assert "Drop 'leak'" in auto.output and "before" in auto.output
    assert load_model_file(out).feature_columns == ["x1", "x2"]
    manual = run("--mode", "manual")
    assert manual.exit_code == 0 and "df.drop(columns=['leak'])" in manual.output
    asked = run("--mode", "guided", input="n\n" * 9)
    assert asked.exit_code == 0 and "No fix was approved" in asked.output
    pickle = CliRunner().invoke(cli.app, [str(a) for a in args[:-3]] + ["m.pkl"])
    assert pickle.exit_code != 0 and ".skops" in pickle.output

    result = mlpilot.fix(model, test[cols], test["y"], train[cols], train["y"])
    assert [f.column for f in result.applied] == ["leak"] and result.feature_columns == ["x1", "x2"]
