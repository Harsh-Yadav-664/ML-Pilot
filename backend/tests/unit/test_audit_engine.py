"""Model audit engine (#182): finding type, check registry, runner and the leakage wrappers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from ml.audit import (
    REGISTRY,
    AuditCheck,
    AuditFinding,
    AuditInput,
    AuditRun,
    CheckRegistry,
    LLMUsage,
    run_audit,
)
from ml.validation.leakage import DEFAULT_CHECKS, scan
from tests.fixtures.leakage.suite import CASES

BACKEND = Path(__file__).resolve().parents[2]


def _clean(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    spend = np.round(rng.uniform(10, 200, n), 2)
    logit = -0.03 * tenure + 0.01 * spend - 0.5
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"tenure": tenure, "plan": plan, "spend": spend, "churn": churn})


def _with_copied_target() -> pd.DataFrame:
    df = _clean()
    df["status_flag"] = np.where(df["churn"] == 1, "gone", "active")  # target, relabelled
    return df


def _only(run: AuditRun, check_id: str) -> list[AuditFinding]:
    return [f for f in run.findings if f.check_id == check_id]


# --- acceptance: copied target is critical with a repro; clean data is clear --------------------


def test_copied_target_yields_a_critical_finding_with_a_repro_that_reproduces():
    df = _with_copied_target()
    run = run_audit(AuditInput(data=df, target="churn"), ["leakage.target_copy"])
    (finding,) = _only(run, "leakage.target_copy")
    assert finding.status == "found"
    assert finding.severity == "critical"
    assert finding.column == "status_flag"
    assert finding.repro.strip() and finding.explanation and finding.evidence["rows_checked"] == 300
    # The snippet is meant for the user's own data: run it on this table and it must pass ...
    exec(finding.repro, {"df": df})  # noqa: S102  (our own deterministic snippet, not LLM output)
    # ... and on a table where that column is not a copy it must fail: it really shows the problem.
    with pytest.raises(AssertionError):
        exec(finding.repro, {"df": _clean().assign(status_flag="active")})  # noqa: S102


def test_clean_dataset_is_clear_for_the_same_check():
    run = run_audit(AuditInput(data=_clean(), target="churn"), ["leakage.target_copy"])
    (finding,) = _only(run, "leakage.target_copy")
    assert finding.status == "clear"
    assert finding.severity == "info"
    assert finding.not_available_reason is None


# --- acceptance: a check that needs a time column reports not_available -------------------------


class _NeedsTime(AuditCheck):
    id = "test.needs_time"
    title = "Needs a time column"
    needs_time = True
    calls = 0

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        type(self).calls += 1
        return []


def test_check_that_needs_a_time_column_is_not_available_without_one():
    registry = CheckRegistry()
    registry.register(_NeedsTime)
    _NeedsTime.calls = 0
    run = run_audit(AuditInput(data=_clean(), target="churn"), registry=registry)
    (finding,) = run.findings
    assert finding.status == "not_available"
    assert finding.severity == "info"
    assert finding.not_available_reason and "time column" in finding.not_available_reason
    assert _NeedsTime.calls == 0, "the check must not run on input it cannot use"

    df = _clean().assign(signup=pd.date_range("2024-01-01", periods=300, freq="D"))
    run = run_audit(AuditInput(data=df, target="churn", time_column="signup"), registry=registry)
    assert [f.status for f in run.findings] == ["clear"] and _NeedsTime.calls == 1


@pytest.mark.parametrize(
    "flag, phrase", [("needs_predictions", "predictions"), ("needs_model", "model")]
)
def test_missing_predictions_or_model_are_reported_with_a_reason(flag, phrase):
    check = type("Needs", (AuditCheck,), {"id": f"test.{flag}", "title": "t", flag: True})
    registry = CheckRegistry()
    registry.register(check)
    (finding,) = run_audit(AuditInput(data=_clean(), target="churn"), registry=registry).findings
    assert finding.status == "not_available" and phrase in (finding.not_available_reason or "")


# --- the finding type refuses findings without proof ---------------------------------------------


def test_finding_rules():
    with pytest.raises(ValidationError, match="repro"):
        AuditFinding(check_id="x", severity="high", title="t", explanation="e", status="found")
    with pytest.raises(ValidationError, match="reason"):
        AuditFinding(
            check_id="x", severity="info", title="t", explanation="e", status="not_available"
        )
    with pytest.raises(ValidationError, match="severity"):
        AuditFinding(check_id="x", severity="critical", title="t", explanation="e", status="clear")
    with pytest.raises(ValidationError, match="reason"):
        AuditFinding(
            check_id="x",
            severity="info",
            title="t",
            explanation="e",
            status="clear",
            not_available_reason="r",
        )
    with pytest.raises(ValidationError):
        AuditFinding(
            check_id="x", severity="severe", title="t", explanation="e", repro="r", status="found"
        )
    ok = AuditFinding(
        check_id="x",
        severity="low",
        title="t",
        explanation="e",
        repro="print(1)",
        status="found",
        evidence={"auc": np.float64(0.5), "n": np.int64(3), "xs": [np.bool_(True)]},
    )
    assert ok.evidence == {"auc": 0.5, "n": 3, "xs": [True]}
    assert type(ok.evidence["n"]) is int  # numpy scalars become plain JSON numbers


# --- the leakage checks are wrapped, not rewritten ----------------------------------------------


def test_every_leakage_check_is_registered_as_an_audit_check():
    wrapped = {cls.leakage_check for cls in REGISTRY.get() if hasattr(cls, "leakage_check")}
    assert wrapped == set(DEFAULT_CHECKS)
    assert {c.id for c in REGISTRY.get()} >= {f"leakage.{c.name}" for c in DEFAULT_CHECKS}


LEAKAGE_IDS = [c.id for c in REGISTRY.get() if c.id.startswith("leakage.")]


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_audit_wrappers_report_exactly_what_scan_reports(case):
    table = case.build()
    expected = {(f"leakage.{f.check}", f.column) for f in scan(table, case.target)}
    wrappers = [
        c.id for c in REGISTRY.get() if hasattr(c, "leakage_check")
    ]  # not the two-table checks
    run = run_audit(AuditInput(data=table, target=case.target), wrappers)
    found = {(f.check_id, f.column) for f in run.findings if f.status == "found"}
    assert found == expected
    for f in run.findings:
        if f.status == "found":
            exec(f.repro, {"df": table})  # noqa: S102  (every repro reproduces its finding)
    clear = {f.check_id for f in run.findings if f.status == "clear"}
    assert clear == set(wrappers) - {c for c, _ in found}


def test_severity_mapping_from_leakage_to_audit():
    case = next(c for c in CASES if c.name == "target copy")
    run = run_audit(AuditInput(data=case.build(), target=case.target))
    by_column = {(f.check_id, f.column): f for f in run.findings if f.status == "found"}
    copy = by_column[("leakage.target_copy", "is_active")]
    assert copy.severity == "critical" and copy.evidence["leakage_severity"] == "block"
    assert copy.evidence["category"] == "L2" and copy.evidence["table"] == "data"


def test_training_table_is_scanned_when_given():
    train = _with_copied_target()
    test = _clean(seed=1).assign(status_flag="active")
    run = run_audit(AuditInput(data=test, target="churn", train=train), ["leakage.target_copy"])
    (finding,) = run.findings
    assert finding.status == "found" and finding.evidence["table"] == "train"
    assert "train table" in finding.repro


# --- runner: reproducibility record, loud failures, input validation -----------------------------


def test_run_records_what_is_needed_to_reproduce_it():
    df = _with_copied_target()
    preds = pd.Series(np.linspace(0, 1, len(df)))
    llm = LLMUsage(provider="stub", model="stub-1")
    run = run_audit(
        AuditInput(data=df, target="churn", predictions=preds),
        ["leakage.target_copy", "leakage.id_column"],
        seed=7,
        llm=llm,
    )
    assert run.seed == 7 and run.llm == llm
    assert run.check_versions == {"leakage.target_copy": "1", "leakage.id_column": "1"}
    assert set(run.data_hashes) == {"data", "predictions"}
    assert all(len(h) == 64 for h in run.data_hashes.values())
    assert {"python", "numpy", "pandas", "scikit-learn", "mlpilot"} <= set(run.library_versions)
    assert run.target == "churn" and run.rows == len(df)
    assert AuditRun.model_validate_json(run.model_dump_json()) == run

    same = run_audit(AuditInput(data=df.copy(), target="churn"), ["leakage.target_copy"])
    changed = df.copy()
    changed.loc[0, "tenure"] += 1
    other = run_audit(AuditInput(data=changed, target="churn"), ["leakage.target_copy"])
    assert same.data_hashes["data"] == run.data_hashes["data"] != other.data_hashes["data"]
    assert run.llm is not None and same.llm is None


def test_a_crashing_check_raises_with_its_id():
    class Boom(AuditCheck):
        id = "test.boom"
        title = "Boom"

        def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
            raise RuntimeError("broken")

    registry = CheckRegistry()
    registry.register(Boom)
    with pytest.raises(RuntimeError, match="broken") as info:
        run_audit(AuditInput(data=_clean(), target="churn"), registry=registry)
    assert any("test.boom" in note for note in info.value.__notes__)


def test_registry_refuses_duplicates_and_unknown_ids():
    registry = CheckRegistry()
    registry.register(_NeedsTime)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(_NeedsTime)
    with pytest.raises(KeyError, match="no.such"):
        run_audit(AuditInput(data=_clean(), target="churn"), ["no.such"], registry=registry)


def test_audit_input_is_validated():
    df = _clean()
    with pytest.raises(ValueError, match="target"):
        AuditInput(data=df, target="missing")
    with pytest.raises(ValueError, match="time column"):
        AuditInput(data=df, target="churn", time_column="when")
    with pytest.raises(ValueError, match="predictions"):
        AuditInput(data=df, target="churn", predictions=pd.Series([0.1, 0.2]))
    with pytest.raises(ValueError, match="train"):
        AuditInput(data=df, target="churn", train=df.drop(columns="churn"))


def test_engine_does_not_import_the_server_or_the_metadata_db():
    code = (
        "import sys, ml.audit; "
        "bad = {'fastapi', 'sqlalchemy', 'app'} & set(sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], cwd=BACKEND, check=True)
