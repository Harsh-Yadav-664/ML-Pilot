"""Model audits through the API (#195): upload rows and predictions, run, read the findings.

The routes call the one audit service (`ml.audit.service`, as `mlpilot audit` does), so these tests
check the plumbing: the job, the stored report, the failure and refusal paths, and that uploads are
removed. The leaky table holds a column that is a copy of the label, which the leakage check
proves as a critical finding. No network, no LLM.
"""

from __future__ import annotations

import asyncio
import io
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.core import datasets
from tests.fixtures.api import API, create_project

FEATURES = ["a", "b", "c"]


@pytest.fixture(autouse=True)
def uploads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(datasets, "UPLOAD_DIR", tmp_path / "uploads")
    return tmp_path / "uploads"


def frame(leak: bool = True, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=FEATURES)
    df["y"] = ((df["a"] + 0.5 * df["b"] + rng.normal(0, 1.0, n)) > 0).astype(int)
    if leak:
        df["leak"] = df["y"]
    df["p"] = 1 / (1 + np.exp(-(df["a"] + 0.5 * df["b"])))
    return df


def csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


async def start(client: httpx.AsyncClient, project_id: str, **kw: Any) -> httpx.Response:
    files = {
        k: (f"{k}.csv" if k != "model" else "m.skops", v) for k, v in kw.pop("files", {}).items()
    }
    return await client.post(f"{API}/projects/{project_id}/audits/", data=kw, files=files or None)


async def finish(client: httpx.AsyncClient, project_id: str, audit_id: str) -> dict[str, Any]:
    url = f"{API}/projects/{project_id}/audits/{audit_id}"
    for _ in range(300):
        body = dict((await client.get(url)).json())
        if body["status"] in ("succeeded", "failed"):
            return body
        await asyncio.sleep(0.1)
    raise AssertionError("the audit did not finish")


async def test_audit_of_a_leaky_table_is_run_and_its_report_fetched(
    client: httpx.AsyncClient, project_id: str, uploads: Path
) -> None:
    resp = await start(
        client,
        project_id,
        target="y",
        predictions="p",
        claim="auc=0.99",
        files={"data": csv(frame())},
    )
    assert resp.status_code == 202, resp.text
    assert resp.json()["status"] in ("queued", "running")
    audit = await finish(client, project_id, resp.json()["id"])

    assert audit["status"] == "succeeded", audit
    assert audit["verdict"] == "do not ship"
    assert audit["investigation"] is None
    report = audit["report"]
    assert report["verdict"] == "do not ship"
    critical = [f for f in report["findings"] if f["severity"] == "critical"]
    assert critical and all(f["repro"].strip() for f in critical)
    assert any(f["column"] == "leak" for f in critical)
    # #201: the fixes are suggested with code; the server changes nothing
    drop = next(f for f in audit["fixes"] if f["check_id"] == "leakage.target_copy")
    assert drop["safe"] and "drop(columns=['leak'])" in drop["code"]
    assert report["not_checked"] and all(n["reason"] for n in report["not_checked"])
    assert audit["input"]["data"] == "data.csv" and audit["input"]["claim"] == "auc=0.99"

    html = await client.get(f"{API}/projects/{project_id}/audits/{audit['id']}/report.html")
    assert html.status_code == 200 and html.headers["content-type"].startswith("text/html")
    assert "do not ship" in html.text and "leak" in html.text

    listed = (await client.get(f"{API}/projects/{project_id}/audits/")).json()
    assert [a["id"] for a in listed] == [audit["id"]] and "report" not in listed[0]
    assert not list(uploads.rglob("*.csv")), "the uploaded rows are removed after the audit"


async def test_clean_table_is_not_blocked(client: httpx.AsyncClient, project_id: str) -> None:
    resp = await start(
        client, project_id, target="y", predictions="p", files={"data": csv(frame(leak=False))}
    )
    audit = await finish(client, project_id, resp.json()["id"])
    assert audit["status"] == "succeeded"
    assert not [f for f in audit["report"]["findings"] if f["severity"] == "critical"]
    assert audit["verdict"] != "do not ship"


async def test_a_database_query_is_read_through_a_saved_connection(
    client: httpx.AsyncClient, project_id: str, tmp_path: Path
) -> None:
    db = tmp_path / "scores.sqlite"
    with sqlite3.connect(db) as con:
        frame().to_sql("scored", con, index=False)
    conn = await client.post(
        f"{API}/projects/{project_id}/connections/",
        json={"name": "scores", "dialect": "sqlite", "database": str(db)},
    )
    assert conn.status_code == 201, conn.text
    resp = await start(
        client,
        project_id,
        target="y",
        predictions="p",
        connection_id=conn.json()["id"],
        query="SELECT * FROM scored",
    )
    assert resp.status_code == 202, resp.text
    audit = await finish(client, project_id, resp.json()["id"])
    assert audit["status"] == "succeeded", audit
    assert audit["verdict"] == "do not ship"
    assert audit["input"]["data"].startswith("query on connection")

    write = await start(
        client,
        project_id,
        target="y",
        predictions="p",
        connection_id=conn.json()["id"],
        query="DELETE FROM scored",
    )
    failed = await finish(client, project_id, write.json()["id"])
    assert failed["status"] == "failed" and failed["error"]
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM scored").fetchone()[0] == 400


async def test_a_skops_model_file_is_audited(
    client: httpx.AsyncClient, project_id: str, tmp_path: Path
) -> None:
    skops_io = pytest.importorskip("skops.io")
    df = frame()
    model = LogisticRegression().fit(df[FEATURES], df["y"])
    path = tmp_path / "m.skops"
    skops_io.dump(model, path)
    resp = await start(
        client,
        project_id,
        target="y",
        feature_columns="a,b,c",
        files={"data": csv(df), "model": path.read_bytes()},
    )
    assert resp.status_code == 202, resp.text
    audit = await finish(client, project_id, resp.json()["id"])
    assert audit["status"] == "succeeded", audit
    assert audit["report"]["honest_metric"] is not None or audit["report"]["not_checked"]


async def test_approved_fixes_retrain_the_model_as_a_new_audit(
    client: httpx.AsyncClient, project_id: str, tmp_path: Path, uploads: Path
) -> None:
    skops_io = pytest.importorskip("skops.io")
    df = frame(n=600).drop(columns="p")
    train, data = df.iloc[:400], df.iloc[400:]
    used = [*FEATURES, "leak"]
    path = tmp_path / "m.skops"
    skops_io.dump(LogisticRegression().fit(train[used], train["y"]), path)
    files = {"data": csv(data), "train": csv(train), "model": path.read_bytes()}
    form = {"target": "y", "feature_columns": ",".join(used)}

    # without the training rows: no retrain, and the page can say what to ask for
    partial = {k: v for k, v in files.items() if k != "train"}
    resp = await start(client, project_id, **form, files=partial)
    short = await finish(client, project_id, resp.json()["id"])
    assert "the rows it was trained on" in short["fix_blocked"]

    resp = await start(client, project_id, **form, files=files)
    first = await finish(client, project_id, resp.json()["id"])
    assert first["fix_blocked"] is None and first["earlier_retrains"] == 0
    drop = next(i for i, f in enumerate(first["fixes"]) if f["check_id"] == "leakage.target_copy")

    async def fix(audit_id: str, fixes: list[int], **other: bytes) -> httpx.Response:
        sent = {k: (f"{k}.skops" if k == "model" else f"{k}.csv", v) for k, v in files.items()}
        sent |= {k: (sent[k][0], v) for k, v in other.items()}
        url = f"{API}/projects/{project_id}/audits/{audit_id}/fix"
        return await client.post(url, data={"fixes": fixes}, files=sent)

    assert (await fix(short["id"], [0])).status_code == 409
    assert (await fix(first["id"], [99])).status_code == 422
    changed = await fix(first["id"], [drop], data=csv(data.iloc[1:]))
    assert changed.status_code == 409 and "not the one that was audited" in changed.text

    resp = await fix(first["id"], [drop])
    assert resp.status_code == 202, resp.text
    fixed = await finish(client, project_id, resp.json()["id"])
    assert fixed["status"] == "succeeded", fixed["error"]
    out = fixed["outcome"]
    assert out["fix_of"] == first["id"] and len(out["applied"]) == 1 and "leak" in out["applied"][0]
    assert out["before"] > 0.99 > out["after"] > 0.7  # the leak's score is gone
    assert out["problems_after"] < out["problems_before"] and out["earlier_retrains"] == 0
    assert not any(f["check_id"] == "leakage.target_copy" for f in fixed["report"]["findings"])

    again = (await client.get(f"{API}/projects/{project_id}/audits/{first['id']}")).json()
    assert again["report"] == first["report"]  # the original is kept as it was
    assert again["earlier_retrains"] == 1  # and says its evaluation rows were used
    repeat = await fix(fixed["id"], [0])
    assert repeat.status_code == 409 and "already refitted" in repeat.text
    assert not list(uploads.rglob("*.*"))  # no upload is kept


async def test_a_pickle_model_is_refused_up_front(
    client: httpx.AsyncClient, project_id: str, uploads: Path
) -> None:
    resp = await client.post(
        f"{API}/projects/{project_id}/audits/",
        data={"target": "y", "feature_columns": "a,b,c"},
        files={"data": ("d.csv", csv(frame())), "model": ("m.joblib", b"not read")},
    )
    assert resp.status_code == 400
    assert "arbitrary code" in resp.json()["detail"]
    assert not [p for p in uploads.rglob("*") if p.is_file()], "no upload is kept"
    assert (await client.get(f"{API}/projects/{project_id}/audits/")).json() == []


@pytest.mark.parametrize(
    "form, files",
    [
        ({"target": "y"}, {"data": io.BytesIO(csv(frame()))}),  # nothing to audit
        (
            {"target": "y", "predictions": "p", "endpoint": "http://x.test/p"},
            {"data": io.BytesIO(csv(frame()))},
        ),
        ({"target": "y", "predictions": "p"}, {}),  # no rows
        (
            {"target": "y", "predictions": "p", "claim": "nonsense"},
            {"data": io.BytesIO(csv(frame()))},
        ),
        ({"target": "y", "predictions": "p", "connection_id": "nope", "query": "SELECT 1"}, {}),
    ],
)
async def test_bad_requests_are_refused(
    client: httpx.AsyncClient, project_id: str, form: dict[str, str], files: dict[str, Any]
) -> None:
    resp = await client.post(
        f"{API}/projects/{project_id}/audits/",
        data=form,
        files={k: (f"{k}.csv", v) for k, v in files.items()} or None,
    )
    assert resp.status_code in (404, 422), resp.text


async def test_an_audit_that_cannot_run_fails_loudly(
    client: httpx.AsyncClient, project_id: str
) -> None:
    resp = await start(
        client, project_id, target="missing", predictions="p", files={"data": csv(frame())}
    )
    audit = await finish(client, project_id, resp.json()["id"])
    assert audit["status"] == "failed"
    assert "missing" in audit["error"]
    assert audit["report"] is None
    html = await client.get(f"{API}/projects/{project_id}/audits/{audit['id']}/report.html")
    assert html.status_code == 409


async def test_an_audit_belongs_to_its_project(client: httpx.AsyncClient, project_id: str) -> None:
    resp = await start(
        client, project_id, target="y", predictions="p", files={"data": csv(frame())}
    )
    audit_id = resp.json()["id"]
    await finish(client, project_id, audit_id)
    other = await create_project(client, "other")
    assert (await client.get(f"{API}/projects/{other}/audits/{audit_id}")).status_code == 404
    assert (await client.get(f"{API}/projects/{other}/audits/")).json() == []


async def test_queue_limit_and_cancel_release_private_uploads(
    client, project_id, uploads, job_worker, monkeypatch
):
    from app.services import model_audit_service as svc

    await job_worker.stop(drain=5)
    monkeypatch.setattr(svc, "MAX_ACTIVE_AUDITS", 1)

    async def submit():
        return await start(
            client, project_id, target="y", predictions="p", files={"data": csv(frame())}
        )

    first = await submit()
    assert first.status_code == 202
    workdir = svc.workdir_of(first.json()["id"])
    assert (workdir / "data.csv").is_file()
    assert (await submit()).status_code == 429
    assert len(list(uploads.rglob("*.csv"))) == 1
    url = f"{API}/projects/{project_id}/jobs/{first.json()['job_id']}/cancel"
    cancelled = await client.post(url)
    assert cancelled.json()["status"] == "cancelled"
    assert not workdir.exists()
    assert (await client.post(url)).status_code == 409
    assert (await submit()).status_code == 202


async def test_running_cancel_discards_result(client, project_id, uploads, monkeypatch):
    from threading import Event

    from app.services import model_audit_service as svc

    started, release = Event(), Event()

    def pause(*args):
        started.set()
        assert release.wait(15)
        return {}, "unused", "trustworthy", None

    monkeypatch.setattr(svc, "_run", pause)
    response = await start(
        client, project_id, target="y", predictions="p", files={"data": csv(frame())}
    )
    try:
        assert await asyncio.to_thread(started.wait, 10)
        url = f"{API}/projects/{project_id}/jobs/{response.json()['job_id']}/cancel"
        cancel = await client.post(url)
        assert cancel.json()["cancel_requested"]
    finally:
        release.set()
    result = await finish(client, project_id, response.json()["id"])
    assert result["status"] == "failed" and "cancel" in result["error"]
    assert result["report"] is None and not list(uploads.rglob("*.csv"))


async def test_oversize_input_leaves_no_private_copy(client, project_id, uploads, monkeypatch):
    from app.services import model_audit_service as svc

    monkeypatch.setattr(svc, "MAX_UPLOAD_BYTES", 16)
    response = await start(
        client, project_id, target="y", predictions="p", files={"data": csv(frame())}
    )
    assert response.status_code == 413 and not list(uploads.rglob("*.csv"))


async def test_restart_reclaims_stale_audit_files(client, project_id, job_worker):
    from app.db.models import Job
    from app.jobs import runner
    from app.services import model_audit_service as svc

    await job_worker.stop(drain=5)
    response = await start(
        client, project_id, target="y", predictions="p", files={"data": csv(frame())}
    )
    audit = response.json()
    workdir = svc.workdir_of(audit["id"])
    assert workdir.stat().st_mode & 0o077 == 0
    async with runner.sessions()() as db:
        job = await db.get(Job, audit["job_id"])
        job.status = "running"
        await db.commit()
    assert audit["job_id"] in await runner.recover_interrupted(stale_after=0)
    assert not workdir.exists()
    assert (await finish(client, project_id, audit["id"]))["error"] == runner.INTERRUPTED


async def test_investigation_is_bounded_saved_and_private(client, project_id, uploads):
    import json

    data = frame()
    data["group"] = ["sensitive-value", "other"] * (len(data) // 2)
    response = await start(
        client,
        project_id,
        target="y",
        predictions="p",
        claim="auc=0.99",
        trace_budget=1,
        files={"data": csv(data)},
    )
    assert response.status_code == 202
    audit = await finish(client, project_id, response.json()["id"])
    assert audit["status"] == "succeeded" and audit["verdict"] == "do not ship"
    trace = audit["investigation"]
    assert trace["outcome"] == "abstain" and trace["executions"] == 2
    assert len(trace["trace"]) == 1 and trace["trace"][0]["verified"]
    assert len(trace["trace"][0]["proof_sha256"]) == 64
    assert trace["hashes"] == audit["report"]["run"]["data_hashes"]
    assert "sensitive-value" not in json.dumps(trace)
    assert "Tool budget exhausted." in trace["requests"]
    reread = await client.get(f"{API}/projects/{project_id}/audits/{audit['id']}")
    assert reread.json()["investigation"] == trace
    assert not list(uploads.rglob("*.csv"))


async def test_investigation_stops_on_declared_late_input(client, project_id):
    from sklearn.metrics import roc_auc_score

    data = frame(False)
    claim = f"auc={roc_auc_score(data.y, data.p)}"
    response = await start(
        client,
        project_id,
        target="y",
        predictions="p",
        claim=claim,
        trace_budget=8,
        feature_columns="a,b,c",
        availability="a=before,b=after,c=before",
        files={"data": csv(data)},
    )
    audit = await finish(client, project_id, response.json()["id"])
    trace = audit["investigation"]
    assert trace["outcome"] == "blocked" and trace["executions"] == 4
    assert [t["tool"] for t in trace["trace"]] == [
        "evaluation.claimed_metric",
        "leakage.availability",
    ]
    assert trace["trace"][-1]["found"] == 1


@pytest.mark.parametrize(
    "budget,claim,predictions",
    [(9, "auc=1", "p"), (-1, "auc=1", "p"), (2, "", "p"), (3, "auc=1", "a,b")],
)
async def test_bad_investigation_never_queues(
    client, project_id, uploads, budget, claim, predictions
):
    response = await start(
        client,
        project_id,
        target="y",
        predictions=predictions,
        claim=claim,
        trace_budget=budget,
        files={"data": csv(frame())},
    )
    assert response.status_code == 422
    assert not list(uploads.rglob("*.csv"))


@pytest.mark.parametrize("role", ["data", "train"])
async def test_investigation_refuses_oversize_and_removes_all_inputs(
    client, project_id, uploads, role
):
    response = await start(
        client,
        project_id,
        files={"data": csv(frame()), role: b"x" * 8_000_001},
        target="y",
        predictions="p",
        claim="auc=0.7",
        trace_budget=2,
    )
    assert response.status_code == 413
    assert not list(uploads.rglob("*.csv"))


async def test_investigation_rejects_excess_rows(client, project_id, uploads):
    response = await start(
        client,
        project_id,
        files={"data": b"y,p\n" + b"1,0.9\n0,0.1\n" * 25001},
        target="y",
        predictions="p",
        claim="auc=0.7",
        trace_budget=2,
    )
    audit = await finish(client, project_id, response.json()["id"])
    assert audit["status"] == "failed" and "50000" in audit["error"]
    assert not audit["investigation"] and not audit["report"]


async def test_a_token_in_the_endpoint_url_is_used_but_never_stored(
    client, project_id, uploads, monkeypatch
):
    from app.db.models import Job
    from app.jobs import runner
    from app.services import model_audit_service as svc

    used: list[str] = []

    def stop_here(*args: Any, **kwargs: Any) -> None:
        used.append(kwargs["endpoint"])
        raise ValueError("stopped by the test")

    monkeypatch.setattr(svc, "run_audit_service", stop_here)
    url = "http://model.test/score?token=s3cret-t0ken"
    response = await start(
        client, project_id, target="y", endpoint=url, files={"data": csv(frame())}
    )
    audit = response.json()
    assert (await finish(client, project_id, audit["id"]))["status"] == "failed"
    assert used == [url]
    async with runner.sessions()() as db:
        job = await db.get(Job, audit["job_id"])
        assert "s3cret" not in str(job.params) and job.params["endpoint"] == "http://model.test"
    assert not svc.workdir_of(audit["id"]).exists()
