"""The kinds of work the job runner knows how to do.

Imported once at start-up (app.main) so the handlers are registered.
"""

from __future__ import annotations

from typing import Any

from ai.gateway import AIGateway
from app.db.models import Experiment, Job
from app.jobs.runner import JobContext, handler, sessions
from app.schemas.snapshot import SnapshotRequest
from app.services import llm_gateway
from app.services.experiment_service import ExperimentService
from app.services.snapshot_service import SnapshotService


def make_gateway() -> AIGateway:
    """The LLM gateway jobs use (tests replace it with the offline stub)."""
    return llm_gateway.make_gateway()


@handler("experiment")
async def run_experiment(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """Train one queued experiment (baseline, one feature, or an AI-cleaned baseline)."""
    exp_id = params["experiment_id"]
    await ctx.step("Training", 0.0, experiment_id=exp_id)
    await ExperimentService(None).run_experiment_background(exp_id)
    async with sessions()() as db:
        exp = await db.get(Experiment, exp_id)
    if exp is None:
        raise LookupError(f"Experiment {exp_id} disappeared while running")
    await ctx.emit("cv_result", experiment_id=exp_id, status=exp.status, metrics=exp.metrics or {})
    if exp.status == "failed":
        # The experiment row carries the reason too; the job must not read 'succeeded'.
        raise RuntimeError(exp.decision_reason or "experiment failed")
    return {"experiment_id": exp_id, "status": exp.status}


@handler("auto_optimize")
async def run_auto_optimize(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """The agent loop for a single table: the one run loop, with formulas as the features."""
    from app.services import table_run_service

    return await table_run_service.execute(ctx, params, make_gateway)


@handler("relational_run")
async def run_relational(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """A relational run (#58): baseline, then the proposer loop with acceptance by gain."""
    from app.services import run_service

    return await run_service.execute(ctx, params, make_gateway)


@handler("audit")
async def run_audit(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """A model audit (#195): the one audit service, stored with its report."""
    from app.services import model_audit_service

    return await model_audit_service.execute(ctx, params)


@handler("snapshot")
async def run_snapshot(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """Copy the wanted tables of a connected database into the project (#97)."""
    request = SnapshotRequest.model_validate(params["request"])
    async with sessions()() as db:
        job = await db.get(Job, ctx.job_id)
        if job is None:
            raise LookupError("The snapshot job disappeared")

        async def progress(message: str, fraction: float) -> None:
            await ctx.step(message, fraction)

        version = await SnapshotService(db).take(
            job.project_id, params["connection_id"], request, progress
        )
        await db.commit()
    await ctx.emit("checkpoint", data_version_id=version.id, rows=version.n_rows)
    return {
        "data_version_id": version.id,
        "short_hash": version.short_hash,
        "rows": version.n_rows,
        "as_of": version.as_of.isoformat(),
    }
