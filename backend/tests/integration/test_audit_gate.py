"""The audit gate (#200): every model MLPilot builds is audited before it is marked ready.

A table run audits its final model with the one audit engine (``ml.audit``). A critical finding
ends the run ``blocked`` with the finding; a clean run ends ``ready``. Export refuses a blocked
(or unaudited) run unless a person records an override note, and the note is in the export's
manifest. The language model is the offline stub.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core import datasets
from app.db.models import Run
from app.jobs import runner
from app.services import table_run_service
from ml.agents import run_loop
from ml.audit import AuditFinding, AuditRun, gate
from ml.reports import to_markdown
from tests.fixtures.api import API
from tests.fixtures.gateway import stub_gateway
from tests.fixtures.tables import frame


@pytest.fixture(autouse=True)
def uploads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(datasets, "UPLOAD_DIR", tmp_path / "uploads")


def leaked() -> pd.DataFrame:
    """The clean table plus a planted leak: the label written out as text."""
    df = frame()
    return df.assign(churn_flag=np.where(df["y"] == 1, "yes", "no"))


async def build(df: pd.DataFrame, project_id: str) -> table_run_service.TableBuild:
    return await table_run_service.build(
        df, "y", project_id=project_id, max_rounds=1, gateway=stub_gateway()
    )


async def stored_run(run_id: str) -> Run:
    async with runner.sessions()() as db:
        run = await db.get(Run, run_id)
        assert run is not None
        return run


async def test_a_planted_leak_blocks_the_run_and_its_export_until_overridden(
    client, project_id
) -> None:
    built = await build(leaked(), project_id)

    # the run ends blocked, with the finding that blocked it
    assert built.status == "blocked"
    run = await stored_run(built.run_id)
    assert run.status == "blocked"
    audit = run.manifest["audit"]
    assert audit["status"] == "blocked" and audit["verdict"] == "do not ship"
    blocking = {(b["check_id"], b["column"]) for b in audit["blocking"]}
    assert ("leakage.target_copy", "churn_flag") in blocking
    assert "critical problem" in audit["reason"] and "churn_flag" in audit["reason"]
    # the audit is stored with the run: the report as JSON in the manifest, and the files
    found = [f for f in audit["doc"]["findings"] if f["check_id"] == "leakage.target_copy"]
    assert found and found[0]["severity"] == "critical" and found[0]["repro"]
    assert "do not ship" in Path(audit["files"]["html"]).read_text(encoding="utf-8")
    assert Path(audit["files"]["json"]).is_file() and Path(audit["files"]["markdown"]).is_file()
    assert built.result["status"] == "blocked"

    # the run report says so and links to the audit report
    report = to_markdown(built.report)
    assert "Audit of the model" in report and "Status: blocked" in report
    assert audit["report"] in report and "leakage.target_copy" in report

    # export is refused, for the champion and for any experiment of the run
    base = f"{API}/projects/{project_id}/experiments"
    champion = built.result["champion_id"]
    refused = await client.get(f"{base}/{champion}/export")
    assert refused.status_code == 409 and "blocked by its audit" in refused.json()["detail"]
    refused = await client.get(
        f"{base}/champion/export", params={"data_version_id": built.data_version_id}
    )
    assert refused.status_code == 409

    # an override needs a note; it is recorded and the run stays blocked
    url = f"{API}/projects/{project_id}/runs/{built.run_id}/audit/override"
    assert (await client.post(url, json={"note": "ok"})).status_code == 422
    note = "churn_flag is filled in after the outcome; exporting only to reproduce the bug"
    overridden = await client.post(url, json={"note": note})
    assert overridden.status_code == 200, overridden.text
    assert overridden.json()["status"] == "blocked"
    run = await stored_run(built.run_id)
    assert run.status == "blocked" and run.manifest["audit"]["override"]["note"] == note

    # now the export works, and the override is in its manifest and in the script itself
    exported = await client.get(f"{base}/{champion}/export")
    assert exported.status_code == 200, exported.text
    manifest = exported.json()["manifest"]
    assert manifest["run_id"] == built.run_id
    assert manifest["audit"]["status"] == "blocked"
    assert manifest["audit"]["override"]["note"] == note
    assert note in exported.json()["script"] and "# Export manifest:" in exported.json()["script"]


async def test_a_clean_run_ends_ready_and_exports(client, project_id) -> None:
    built = await build(frame(), project_id)

    assert built.status == "ready"
    run = await stored_run(built.run_id)
    assert run.status == "ready"
    audit = run.manifest["audit"]
    assert audit["blocking"] == [] and audit["override"] is None
    assert audit["verdict"] in ("trustworthy", "issues found")
    assert not any(
        f["severity"] == "critical" and f["status"] == "found" for f in audit["doc"]["findings"]
    )
    assert "Status: ready" in to_markdown(built.report)

    base = f"{API}/projects/{project_id}/experiments"
    exported = await client.get(f"{base}/{built.result['champion_id']}/export")
    assert exported.status_code == 200, exported.text
    assert exported.json()["manifest"]["audit"]["status"] == "ready"
    assert exported.json()["manifest"]["audit"]["override"] is None

    # a ready run cannot be overridden: there is nothing to override
    url = f"{API}/projects/{project_id}/runs/{built.run_id}/audit/override"
    assert (await client.post(url, json={"note": "nothing to override here"})).status_code == 409

    # a table run that was never audited (as before the gate) is not exported
    async with runner.sessions()() as db:
        row = await db.get(Run, built.run_id)
        assert row is not None
        row.status = "completed"
        row.manifest = {k: v for k, v in row.manifest.items() if k != "audit"}
        await db.commit()
    refused = await client.get(f"{base}/{built.result['champion_id']}/export")
    assert refused.status_code == 409 and "not audited" in refused.json()["detail"]


async def test_an_audit_that_crashes_fails_the_run(
    project_id, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("check exploded")

    monkeypatch.setattr(run_loop, "audit_final_model", broken)
    with pytest.raises(RuntimeError, match="check exploded"):
        await build(frame(), project_id)
    async with runner.sessions()() as db:
        from sqlalchemy import select

        runs = (await db.scalars(select(Run).where(Run.project_id == project_id))).all()
    assert [r.status for r in runs] == ["failed"]
    assert "check exploded" in (runs[0].error or "")


def finding(status: str, severity: str = "info") -> AuditFinding:
    extra = {"repro": "assert True"} if status == "found" else {}
    if status == "not_available":
        extra["not_available_reason"] = "needs a model"
    return AuditFinding(
        check_id="c", severity=severity, title="t", explanation="e", status=status, **extra
    )


def audit_of(*findings: AuditFinding) -> AuditRun:
    return AuditRun(
        target="y",
        time_column=None,
        rows=1,
        claimed_metric=None,
        seed=0,
        data_hashes={},
        check_versions={},
        library_versions={},
        llm=None,
        findings=list(findings),
    )


def test_the_gate_passes_only_an_audit_that_ran_and_proved_nothing_critical() -> None:
    assert gate(audit_of(finding("clear"), finding("found", "high"))).status == "ready"
    blocked = gate(audit_of(finding("clear"), finding("found", "critical")))
    assert blocked.status == "blocked" and len(blocked.blocking) == 1
    # an audit that could run nothing, or ran no check at all, never passes a model
    assert gate(audit_of(finding("not_available"))).status == "blocked"
    assert gate(audit_of()).status == "blocked"
