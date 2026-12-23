"""Fix loop (#201): a planted leak is removed in auto mode; guided mode applies only what is approved."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.audit.adapters import from_model
from ml.audit.fixes import FixError, fix_and_reaudit, propose_fixes
from ml.audit.runner import run_audit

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
