"""Regressions of the run services and the job runner: resume, concurrent requests, guided mode."""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

import app.db.session as db_session
from app.core import datasets
from app.db.models import Experiment, Feature, Job, Run, RunCheckpoint
from app.jobs import runner
from app.jobs.runner import JobWorker, handler
from app.schemas.runs import RunLoopRequest
from app.services import baseline_service, run_service
from app.services.run_service import RunService
from ml.agents.settings_nl import parse
from ml.experiments.acceptance import DEFAULT_RULE
from ml.experiments.planner import ExperimentPlanner
from ml.export.artifacts import SHAP_FILE, artifact_dir
from tests.fixtures.api import API
from tests.integration.test_baseline_run_api import TABLES, connection, started_run  # noqa: F401
from tests.integration.test_job_runner import FINAL, _wait
from tests.integration.test_run_control_api import pending, start
from tests.integration.test_run_loop_api import GOOD, finished, runs_url, test_calls  # noqa: F401
from tests.integration.test_tasks_api import take_snapshot
from tests.unit.test_feature_engine import Costly
from tests.unit.test_llm_sql import answer


@pytest.fixture
def accept_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DEFAULT_RULE, "min_gain", -1.0)
    monkeypatch.setitem(DEFAULT_RULE, "std_multiplier", -1e6)


@handler("bugpass_quick")
async def _quick(ctx: runner.JobContext, params: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True}


async def test_a_resumed_run_keeps_its_budget_history_and_champion_model(
    client: httpx.AsyncClient,
    project_id: str,
    connection: str,
    test_calls: list[int],
    accept_all: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled at the question of round 2, then resumed with no budget left."""
    gateway = Costly([answer(k) for k in GOOD], cost=0.01)
    run_id, job_id = await start(
        client,
        project_id,
        connection,
        monkeypatch,
        gateway,
        max_rounds=3,
        patience=3,
        max_cost_usd=0.01,
        approval_mode="approve_each_feature",
        checkpoint_timeout_seconds=60,
    )
    first = await pending(client, project_id, run_id, 1)
    url = runs_url(project_id, f"/{run_id}")
    await client.post(f"{url}/settings/apply", json={"message": "budget $0.02"})
    await client.post(f"{url}/checkpoints/{first['id']}", json={"decision": "approve"})
    second = await pending(client, project_id, run_id, 2)
    await client.post(f"{API}/projects/{project_id}/jobs/{job_id}/cancel")
    assert (await finished(client, project_id, job_id))["status"] == "cancelled"
    # the question went with the run: answering it would change nothing
    shown = (await client.get(f"{url}/checkpoints")).json()
    assert [c["state"] for c in shown] == ["approved", "timeout"]
    late = await client.post(f"{url}/checkpoints/{second['id']}", json={"decision": "approve"})
    assert late.status_code == 409

    await _set_budget(run_id, max_cost_usd=0.01)  # what round 1 already cost
    res = await client.post(f"{url}/resume")
    assert res.status_code == 202, res.text
    job = await finished(client, project_id, res.json()["job_id"])
    assert job["status"] == "succeeded", job
    state = (await client.get(url)).json()
    assert state["stop_reason"] == "budget:cost" and state["rounds"] == 1
    assert len(gateway.prompts) == 2  # the resume asked for nothing more
    assert state["budget_used"]["cost_usd"] == pytest.approx(0.01)
    assert state["budget_used"]["proposals"] == 1
    assert state["error"] is None  # no longer "cancelled by request"
    async with db_session.AsyncSessionLocal() as db:
        run = await db.get(Run, run_id)
        assert run is not None
        assert run.manifest["run_loop"]["accepted"] == ["refund_count_14d"]
        assert run.manifest["run_loop"]["rounds"] == 1
    # the saved model is the champion's, not the baseline's
    folder = artifact_dir(datasets.PROJECTS_DIR, project_id, run_id)
    assert "refund_count_14d" in json.loads((folder / SHAP_FILE).read_text())["mean_abs"]

    # it stopped at its budget and the test rows were scored: no second look at them
    assert state["status"] == "stopped" and len(test_calls) == 1
    again = await client.post(f"{url}/resume")
    assert again.status_code == 409 and "test rows" in again.json()["detail"]


async def _set_budget(run_id: str, **changes: Any) -> None:
    async with db_session.AsyncSessionLocal() as db:
        run = await db.get(Run, run_id)
        assert run is not None
        run.budget = {**run.budget, **changes}
        await db.commit()


async def test_two_requests_at_once_start_or_resume_a_run_once(
    client: httpx.AsyncClient, project_id: str, connection: str, job_worker: JobWorker
) -> None:
    await job_worker.stop()
    version = await take_snapshot_with(job_worker, client, project_id, connection)
    _, run_id = await started_run(client, project_id, connection, version)
    async with db_session.AsyncSessionLocal() as one, db_session.AsyncSessionLocal() as two:
        seen = [await one.get(Run, run_id), await two.get(Run, run_id)]  # both read "created"
        assert all(seen)
        await RunService(one).start(project_id, run_id, RunLoopRequest())
        await one.commit()
        with pytest.raises(HTTPException) as refused:
            await RunService(two).start(project_id, run_id, RunLoopRequest())
        assert refused.value.status_code == 409
        await two.rollback()
    async with db_session.AsyncSessionLocal() as db:
        jobs = (await db.scalars(select(Job).where(Job.run_id == run_id))).all()
        assert len(jobs) == 1
        run = await db.get(Run, run_id)
        assert run is not None
        exp = Experiment(
            id="00000000-0000-0000-0000-00000000c0de",
            project_id=project_id,
            dataset_version="v",
            hypothesis="h",
            change_description="c",
            model_name="m",
            manifest={"kind": "champion"},
        )
        db.add(exp)
        await db.flush()
        jobs[0].status, run.status, run.champion_experiment_id = "cancelled", "cancelled", exp.id
        await db.commit()
    async with db_session.AsyncSessionLocal() as one, db_session.AsyncSessionLocal() as two:
        seen = [await one.get(Run, run_id), await two.get(Run, run_id)]
        assert all(seen)
        await RunService(one).resume(project_id, run_id)
        await one.commit()
        with pytest.raises(HTTPException) as refused:
            await RunService(two).resume(project_id, run_id)
        assert refused.value.status_code == 409


async def test_a_baseline_overtaken_by_the_run_itself_is_not_recorded(
    client: httpx.AsyncClient, project_id: str, connection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = await take_snapshot(client, project_id, connection, "2025-01-01T00:00:00Z", TABLES)
    task_id, run_id = await started_run(client, project_id, connection, version)
    real = asyncio.to_thread

    async def overtaken(fn: Any, *args: Any, **kwargs: Any) -> Any:
        out = await real(fn, *args, **kwargs)
        if fn is baseline_service._load:  # meanwhile someone pressed start
            async with db_session.AsyncSessionLocal() as db:
                run = await db.get(Run, run_id)
                assert run is not None
                run.status = "running"
                await db.commit()
        return out

    monkeypatch.setattr(baseline_service.asyncio, "to_thread", overtaken)
    res = await client.post(f"{API}/projects/{project_id}/tasks/{task_id}/runs/{run_id}/baseline")
    assert res.status_code == 409, res.text
    async with db_session.AsyncSessionLocal() as db:
        made = (await db.scalars(select(Experiment).where(Experiment.run_id == run_id))).all()
        assert made == []


async def take_snapshot_with(
    worker: JobWorker, client: httpx.AsyncClient, project_id: str, connection: str
) -> str:
    """A snapshot, then no worker: what is queued afterwards stays queued."""
    await worker.start()
    try:
        return str(
            await take_snapshot(client, project_id, connection, "2025-01-01T00:00:00Z", TABLES)
        )
    finally:
        await worker.stop(drain=10)


async def test_cancelling_a_job_a_worker_just_claimed_still_stops_it(
    client: httpx.AsyncClient, project_id: str, job_worker: JobWorker
) -> None:
    await job_worker.stop()
    async with db_session.AsyncSessionLocal() as db:
        job = await runner.enqueue(db, project_id=project_id, kind="bugpass_quick", params={})
        await db.commit()
        assert job.status == "queued"  # the request read it here
        claimed = await runner._claim()
        assert claimed is not None and claimed.id == job.id
        await runner.request_cancel(db, job)
        await db.commit()
    async with db_session.AsyncSessionLocal() as db:
        row = await db.get(Job, job.id)
        assert row is not None and row.status == "running" and row.cancel_requested is True


async def test_a_busy_database_does_not_end_the_worker(
    client: httpx.AsyncClient,
    project_id: str,
    job_worker: JobWorker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await job_worker.stop()
    real, failures = runner._claim, [1, 2, 3]

    async def busy_first() -> Job | None:
        if failures:
            failures.pop()
            raise OperationalError("UPDATE jobs", {}, Exception("database is locked"))
        return await real()

    monkeypatch.setattr(runner, "_claim", busy_first)
    worker = JobWorker(concurrency=1, idle_poll=0.05)
    await worker.start()
    try:
        async with db_session.AsyncSessionLocal() as db:
            job = await runner.enqueue(db, project_id=project_id, kind="bugpass_quick", params={})
            await db.commit()
        done = await _wait(client, project_id, job.id, lambda j: j["status"] in FINAL, timeout=5)
        assert done["status"] == "succeeded"
    finally:
        for task in worker._loops:  # a loop that died re-raises its error in stop()
            if task.done():
                worker._tasks.remove(task)
        await worker.stop(drain=5)


async def _table_job(
    client: httpx.AsyncClient, project_id: str, monkeypatch: pytest.MonkeyPatch, **params: Any
) -> str:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 4)), columns=[f"f{i}" for i in range(4)])
    df["target"] = (df["f0"] + df["f1"] + rng.normal(size=300) > 0).astype(int)
    up = await client.post(
        f"{API}/projects/{project_id}/datasets/upload",
        files={"file": ("d.csv", df.to_csv(index=False).encode())},
    )
    version = up.json()["data_version_id"]
    count = iter(range(100))

    async def propose(self: Any, **kwargs: Any) -> dict[str, Any]:
        i = next(count)
        return {
            "name": f"made_{i}",
            "formula": ["f0 + f1", "f0 * f2", "f1 - f3", "f2 * f3"][i % 4],
            "reason": "r",
            "non_redundant_reasoning": "n",
        }

    monkeypatch.setattr(ExperimentPlanner, "generate_next_hypothesis", propose)
    async with db_session.AsyncSessionLocal() as db:
        path = str(datasets.VERSIONS_DIR / f"{version}.csv")
        job = await runner.enqueue(
            db,
            project_id=project_id,
            kind="auto_optimize",
            params={
                "project_id": project_id,
                "data_version_id": version,
                "dataset_path": path,
                "target_column": "target",
                "n_hypotheses": 4,
                **params,
            },
        )
        await db.commit()
    runner.notify()
    return str(job.id)


async def _table_question(job_id: str, number: int) -> RunCheckpoint:
    for _ in range(300):
        async with db_session.AsyncSessionLocal() as db:
            row = await db.scalar(
                select(RunCheckpoint)
                .join(Job, Job.run_id == RunCheckpoint.run_id)
                .where(
                    Job.id == job_id,
                    RunCheckpoint.round == number,
                    RunCheckpoint.state == "pending",
                )
            )
        if row is not None:
            return row
        await asyncio.sleep(0.1)
    raise AssertionError(f"no question for round {number}")


async def test_a_cancelled_guided_table_run_keeps_its_last_champion_and_its_vetoes(
    client: httpx.AsyncClient,
    project_id: str,
    accept_all: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = await _table_job(client, project_id, monkeypatch, mode="guided")
    for number, decision in ((1, "veto"), (2, "approve")):
        asked = await _table_question(job_id, number)
        said = await client.post(
            runs_url(project_id, f"/{asked.run_id}/checkpoints/{asked.id}"),
            json={"decision": decision},
        )
        assert said.status_code == 200, said.text
    asked = await _table_question(job_id, 3)
    await client.post(f"{API}/projects/{project_id}/jobs/{job_id}/cancel")
    await _wait(client, project_id, job_id, lambda j: j["status"] in FINAL)
    async with db_session.AsyncSessionLocal() as db:
        run = await db.get(Run, asked.run_id)
        assert run is not None and run.status == "cancelled"
        champion = await db.get(Experiment, run.champion_experiment_id)
        assert champion is not None and champion.feature_set == ["made_1"]
        vetoed = await db.scalar(
            select(Experiment).where(
                Experiment.run_id == run.id,
                Experiment.decision_mode == "rule",
                Experiment.status == "rejected_invalid",
            )
        )
        assert vetoed is not None and "vetoed" in (vetoed.decision_reason or "")
        assert "invalid_formula" not in vetoed.parameters
        features = (await db.scalars(select(Feature).where(Feature.run_id == run.id))).all()
        assert {f.name: f.status for f in features} == {"made_0": "vetoed", "made_1": "accepted"}


async def test_a_guided_table_run_still_stops_at_its_time_budget(
    client: httpx.AsyncClient, project_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = await _table_job(
        client, project_id, monkeypatch, mode="guided", budget_seconds=6.0, n_hypotheses=2
    )
    asked = await _table_question(job_id, 1)
    await asyncio.sleep(3.2)  # longer than the half of the budget the loop may use
    await client.post(
        runs_url(project_id, f"/{asked.run_id}/checkpoints/{asked.id}"), json={"decision": "veto"}
    )
    job = await _wait(
        client,
        project_id,
        job_id,
        lambda j: (
            j["status"] in FINAL or (j["current_step"] or "").startswith(("Round 2", "Searching"))
        ),
    )
    assert not job["current_step"].startswith("Round 2"), job
    done = await _wait(client, project_id, job_id, lambda j: j["status"] in FINAL)
    assert done["status"] == "succeeded", done
    assert done["result"]["stop_reason"] == "budget:time"


@pytest.mark.parametrize(
    "message", ["don't ask me before each feature", "never ask me about every feature"]
)
def test_declining_the_questions_does_not_turn_them_on(message: str) -> None:
    diff = parse(message, {"approval_mode": "approve_each_feature"})
    assert {k: v["to"] for k, v in diff.changes.items()} == {"approval_mode": "auto"}
    assert diff.unrecognised == []


@pytest.mark.parametrize("rollouts", [1, 2])
async def test_a_crash_after_the_test_rows_were_scored_does_not_allow_a_second_scoring(
    client: httpx.AsyncClient,
    project_id: str,
    connection: str,
    test_calls: list[int],
    monkeypatch: pytest.MonkeyPatch,
    rollouts: int,
) -> None:
    async def crash(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the server died here")

    monkeypatch.setattr(run_service, "_finish", crash)
    run_id, job_id = await start(
        client,
        project_id,
        connection,
        monkeypatch,
        Costly([answer(k) for k in GOOD], cost=0.0),
        max_rounds=1,
        rollouts=rollouts,
    )
    assert (await finished(client, project_id, job_id))["status"] == "failed"
    assert len(test_calls) == 1
    again = await client.post(runs_url(project_id, f"/{run_id}/resume"))
    assert again.status_code == 409 and "test rows" in again.json()["detail"]
