"""What the API promises is what it did: saved before it answers, really deleted, never stuck."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from typer.testing import CliRunner

from app.core import datasets
from app.db import session as db_session
from app.db.base import Base
from app.db.models import Audit, DataVersion, Experiment, Job, JobEvent, Run
from app.db.session import get_db
from app.jobs import runner
from app.main import app
from mlpilot.cli import app as cli
from tests.fixtures.api import API, create_project

CSV = "x,y\n" + "\n".join(f"{i},{i % 2}" for i in range(60)) + "\n"


@pytest.fixture
def factory(metadata_db_url):
    return async_sessionmaker(
        create_async_engine(metadata_db_url, poolclass=NullPool), expire_on_commit=False
    )


async def upload(client, project_id: str, csv: str = CSV, name: str = "a.csv") -> str:
    r = await client.post(
        f"{API}/projects/{project_id}/datasets/upload", files={"file": (name, csv.encode())}
    )
    assert r.status_code == 200, r.text
    return r.json()["data_version_id"]


async def test_a_failed_save_is_not_answered_with_success(client):
    async def cannot_commit():
        async with db_session.AsyncSessionLocal() as session:
            yield session
            raise RuntimeError("disk full")

    app.dependency_overrides[get_db] = cannot_commit
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=client.headers
    ) as c:
        r = await c.post(
            f"{API}/projects/", json={"name": "p", "task_type": "binary_classification"}
        )
    assert r.status_code == 500


async def test_a_project_can_be_renamed(client, project_id):
    r = await client.patch(f"{API}/projects/{project_id}", json={"name": "New name"})
    assert r.status_code == 200, r.text
    assert (await client.get(f"{API}/projects/{project_id}")).json()["name"] == "New name"


async def test_deleting_a_project_removes_its_rows_and_files(client, project_id, factory):
    version = await upload(client, project_id)
    async with factory() as db:
        run = Run(id="del-run", project_id=project_id, engine="e", status="completed")
        job = Job(id="del-job", project_id=project_id, run_id=run.id, kind="k", status="succeeded")
        exp = Experiment(
            id="del-exp",
            project_id=project_id,
            run_id=run.id,
            dataset_version="v",
            hypothesis="h",
            change_description="c",
            model_name="m",
            status="completed",
        )
        for row in (run, job, exp):
            db.add(row)
            await db.flush()
        run.champion_experiment_id = exp.id
        db.add(JobEvent(job_id=job.id, seq=1, type="log", payload={}))
        db.add(Audit(id="del-audit", project_id=project_id, job_id=job.id, status="succeeded"))
        await db.commit()
    stored = list(datasets.VERSIONS_DIR.glob(f"{version}.*"))
    assert stored
    assert (datasets.PROJECTS_DIR / project_id).exists()

    assert (await client.delete(f"{API}/projects/{project_id}")).status_code == 204

    assert (await client.get(f"{API}/projects/{project_id}")).status_code == 404
    assert not (datasets.PROJECTS_DIR / project_id).exists()
    assert not any(p.exists() for p in stored)
    async with factory() as db:
        for table in Base.metadata.sorted_tables:
            if "project_id" in table.c:
                left = select(func.count()).where(table.c.project_id == project_id)
                assert await db.scalar(left) == 0, table.name
        events = select(func.count()).select_from(JobEvent).where(JobEvent.job_id == "del-job")
        assert await db.scalar(events) == 0


async def test_data_another_project_uses_survives_the_delete(client, project_id, factory):
    csv = CSV.replace("x,", "shared,")
    other = await create_project(client)
    version = await upload(client, project_id, csv)
    assert await upload(client, other, csv) == version
    assert (await client.delete(f"{API}/projects/{project_id}")).status_code == 204
    async with factory() as db:
        row = await db.get(DataVersion, version)
    assert row is not None
    assert row.project_id == other
    columns = await client.get(
        f"{API}/projects/{other}/datasets/{version}/columns",
        params={"target_column": "y"},
    )
    assert columns.status_code == 200, columns.text


async def test_a_project_with_running_work_is_not_deleted(client, project_id, factory):
    async with factory() as db:
        db.add(
            Job(
                id="busy",
                project_id=project_id,
                kind="k",
                status="running",
                heartbeat_at=datetime.now(UTC),
            )
        )
        await db.commit()
    assert (await client.delete(f"{API}/projects/{project_id}")).status_code == 409
    async with factory() as db:
        (await db.get(Job, "busy")).status = "cancelled"
        await db.commit()
    assert (await client.get(f"{API}/projects/{project_id}")).status_code == 200


async def _started(factory, project_id: str, name: str, status: str) -> None:
    old = datetime.now(UTC) - timedelta(hours=1)
    async with factory() as db:
        db.add(Run(id=f"{name}-run", project_id=project_id, engine="e", status=status))
        await db.flush()
        db.add(
            Job(
                id=f"{name}-job",
                project_id=project_id,
                run_id=f"{name}-run",
                kind="no_such_kind",
                status=status,
                heartbeat_at=old if status == "running" else None,
            )
        )
        await db.flush()
        db.add(
            Audit(id=f"{name}-audit", project_id=project_id, job_id=f"{name}-job", status=status)
        )
        await db.commit()


async def test_a_restart_ends_the_run_and_audit_it_interrupted(factory, project_id):
    await _started(factory, project_id, "restart", "running")
    await runner.recover_interrupted(30)
    async with factory() as db:
        run, audit = await db.get(Run, "restart-run"), await db.get(Audit, "restart-audit")
    assert (run.status, run.error) == ("failed", runner.INTERRUPTED)
    assert (audit.status, audit.error) == ("failed", runner.INTERRUPTED)
    assert run.finished_at is not None


async def test_cancelling_a_queued_job_ends_its_run(factory, project_id, job_worker):
    await job_worker.stop()  # nothing may claim the job first
    await _started(factory, project_id, "queued", "queued")
    async with factory() as db:
        await runner.request_cancel(db, await db.get(Job, "queued-job"))
        await db.commit()
        run, audit = await db.get(Run, "queued-run"), await db.get(Audit, "queued-audit")
    assert (run.status, audit.status) == ("cancelled", "failed")


async def test_odd_files_are_profiled_or_refused_readably(client, project_id):
    rows = "\n".join(f"{10**18 + i},{'inf' if i == 3 else i / 7},{i % 2}" for i in range(40))
    version = await upload(client, project_id, f"id,v,y\n{rows}\n", "UPPER.CSV")
    r = await client.get(
        f"{API}/projects/{project_id}/datasets/{version}/columns",
        params={"target_column": "y"},
    )
    assert r.status_code == 200, r.text
    assert all(len(c["dist"]) == 12 for c in r.json())

    broken = await client.post(
        f"{API}/projects/{project_id}/datasets/upload",
        files={"file": ("bad.csv", b"a,b\n1,2\n3,4,5,6\n")},
    )
    assert broken.status_code == 400
    assert "readable CSV" in broken.json()["detail"]
    assert "/" not in broken.json()["detail"]

    sample = await client.post(
        f"{API}/projects/{project_id}/datasets/sample", json={"dataset_name": "x" * 5000}
    )
    assert sample.status_code == 404
    assert (await client.get(f"{API}/projects/?page=99999999999999999999")).status_code == 422


def test_a_missing_output_folder_is_refused_before_the_work(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text(CSV)
    out = tmp_path / "nowhere" / "r.html"
    r = CliRunner().invoke(
        cli, ["audit", str(data), "--target", "y", "--pred-col", "x", "--out", str(out)]
    )
    assert r.exit_code == 1
    assert "does not exist" in r.output
