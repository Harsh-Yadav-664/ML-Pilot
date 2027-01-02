"""Model audits from the API (#195): store the request, run the one audit service as a job.

The audit itself is `ml.audit.service.audit`, the same call `mlpilot audit` makes; nothing of an
audit is decided here. This module keeps the uploads of one audit in a private folder, runs the
audit in a worker thread, stores the report and removes the uploads. Server rules: model files go
through the adapters' server mode (pickle and joblib are refused), a database is read through a
saved read-only connection and the SQL guard.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shutil
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException, UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import datasets
from app.core.errors import describe
from app.db.models import Audit, Job
from app.jobs import runner
from app.schemas.api import (
    AuditRead,
    AuditSummary,
    FixOutcome,
    FixTrial,
    InvestigationRead,
    SuggestedFix,
)
from app.services.connection_service import ConnectionService
from ml.audit.adapters import PICKLE_SUFFIXES, from_model, load_model_file, pickle_refusal
from ml.audit.checks.availability import with_availability
from ml.audit.fixes import Fix, _problems, fix_and_reaudit, propose_fixes
from ml.audit.service import audit as run_audit_service
from ml.audit.service import parse_claim
from ml.data.engine import arrow_to_pandas
from ml.data.ingestion.sql_loader import DEFAULT_ROW_LIMIT, DEFAULT_TIMEOUT_SECONDS
from ml.reports.audit import AuditReportDoc, build_audit_report

logger = logging.getLogger(__name__)

# Single-process self-host mode. Serialize admission until the enqueue commits.
admission = asyncio.Lock()
MAX_ACTIVE_AUDITS = 8


async def require_capacity(db: AsyncSession) -> None:
    active = await db.scalar(
        select(func.count())
        .select_from(Job)
        .where(Job.kind == "audit", Job.status.in_(("queued", "running")))
    )
    if active is not None and active >= MAX_ACTIVE_AUDITS:
        raise HTTPException(
            429, "Audit queue is full. Retry when a job finishes.", headers={"Retry-After": "30"}
        )


async def discard_uploads(job: Job) -> None:
    # Derive the directory from the server-generated UUID, never a supplied path.
    audit_id = str(uuid.UUID(job.params["audit_id"]))
    try:
        await asyncio.to_thread(shutil.rmtree, workdir_of(audit_id))
    except FileNotFoundError:
        return
    except OSError:
        logger.exception("Could not clean up audit %s", audit_id)


async def cancel(db: AsyncSession, job: Job) -> Job:
    """Win the claim race before deleting queued inputs. Running work stops cooperatively."""
    changed = await db.execute(
        update(Job)
        .where(Job.id == job.id, Job.status == "queued")
        .values(status="cancelled", finished_at=datetime.now(UTC))
    )
    queued = changed.rowcount == 1  # type: ignore[attr-defined]
    if not queued:
        running = await db.execute(
            update(Job)
            .where(Job.id == job.id, Job.status == "running")
            .values(cancel_requested=True)
        )
        if not running.rowcount:  # type: ignore[attr-defined]
            raise HTTPException(409, "Audit already finished")
    else:
        await runner.close_owner(db, job, "cancelled", "the audit job was cancelled")
    await db.commit()
    await db.refresh(job)
    if queued:
        await discard_uploads(job)
    return job


MAX_UPLOAD_BYTES = 200 * 1024 * 1024
FINAL = ("succeeded", "failed")


def workdir_of(audit_id: str) -> Path:
    return Path(datasets.UPLOAD_DIR) / "audits" / audit_id


def validate_trace(
    params: dict[str, Any],
    data: UploadFile | None,
    train: UploadFile | None,
    model: UploadFile | None,
) -> None:
    if (
        data is None
        or model is not None
        or params.get("connection_id")
        or params.get("endpoint")
        or not params.get("claim")
        or len(params.get("predictions") or []) != 1
        or any(
            not (file.filename or "").lower().endswith(".csv")
            for file in (data, train)
            if file is not None
        )
    ):
        raise HTTPException(
            422,
            "Verified steps require a scored CSV, one prediction column, a claim and optional training CSV.",
        )


def public_trace(result: dict[str, Any]) -> dict[str, Any]:
    """Project only tool metadata and counts. Keep free-form findings out of the trace."""
    steps = []
    for step in result["trace"]:
        statuses = [item["status"] for item in step["observations"]]
        steps.append(
            {
                **step,
                "found": statuses.count("found"),
                "unavailable": statuses.count("not_available"),
            }
        )
    # A check-specific unavailable reason can include values from the input.
    unavailable = {
        obs["reason"] for step in result["trace"] for obs in step["observations"] if obs["reason"]
    }
    messages = [msg for msg in result["requests"] if msg not in unavailable]
    if unavailable:
        messages.append("Review the unavailable checks in the full report.")
    return InvestigationRead.model_validate(
        {**result, "trace": steps, "requests": messages}
    ).model_dump(mode="json")


async def save_upload(upload: UploadFile, workdir: Path, role: str, *, trace: bool = False) -> Path:
    """Copy an upload into the audit's private folder under a name we choose (never the user's)."""
    suffix = Path(upload.filename or "").suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
        suffix = ""
    target = workdir / f"{role}{suffix}"

    def copy() -> None:
        workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        size = 0
        with open(target, "xb") as out:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if trace and size > 8_000_000:
                    raise HTTPException(413, "Each investigation CSV must be at most 8 MB.")
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"{role} is larger than {MAX_UPLOAD_BYTES >> 20} MB")
                out.write(chunk)

    await asyncio.to_thread(copy)
    return target


def _keep_endpoint(workdir: Path, url: str) -> str:
    """Write the full URL beside the audit's uploads, which are deleted when its job ends, so that
    a token in it never stays in the jobs table. Returns the file's path."""
    workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = workdir / "endpoint"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(url)
    return str(path)


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _origin(url: str) -> str:
    """The endpoint without its path or query: a token may be in either."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"


async def create(
    db: AsyncSession,
    project_id: str,
    audit_id: str,
    *,
    params: dict[str, Any],
    names: dict[str, str | None],
) -> Audit:
    """Check the request, record the audit and queue its job. ``params`` has the saved files'
    paths (``data``, ``train``, ``model``) and the form fields; ``names`` the files' own names."""
    has_file, has_sql = params.get("data") is not None, params.get("connection_id") is not None
    if has_file == has_sql:
        raise HTTPException(422, "Give the data as a file or as a connection with a query")
    if has_sql:
        if not (params.get("query") or "").strip():
            raise HTTPException(422, "A connection needs a query")
        await ConnectionService(db).get(project_id, params["connection_id"])
    brought = [k for k in ("predictions", "model", "endpoint") if params.get(k)]
    if len(brought) != 1:
        raise HTTPException(
            422,
            "Bring exactly one of predictions (columns of the data), a model file or an endpoint",
        )
    model = names.get("model")
    if model and Path(model).suffix.lower() in PICKLE_SUFFIXES:
        raise HTTPException(400, pickle_refusal(model))
    try:
        endpoint = _origin(params["endpoint"]) if params.get("endpoint") else None
    except ValueError:
        raise HTTPException(422, "The endpoint is not a valid URL") from None
    try:
        parse_claim(params.get("claim"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None

    summary: dict[str, Any] = {
        "data": names.get("data") or f"query on connection {params.get('connection_id')}",
        "train": names.get("train"),
        "target": params["target"],
        "predictions": params.get("predictions"),
        "model": model,
        "endpoint": endpoint,
        "time_column": params.get("time_column"),
        "id_column": params.get("id_column"),
        "claim": params.get("claim"),
        "trace_budget": params.get("trace_budget", 0),
        "feature_columns": params.get("feature_columns"),
        "availability": params.get("availability"),
        "seed": params.get("seed", 0),
        "sha256": {  # the uploads are deleted; a retrain must bring the same files again
            role: await asyncio.to_thread(_sha256, params[role])
            for role in ("data", "train", "model")
            if params.get(role)
        },
    }
    if endpoint is not None:
        kept = await asyncio.to_thread(
            _keep_endpoint, workdir_of(audit_id), str(params["endpoint"])
        )
        params = {**params, "endpoint": endpoint, "endpoint_file": kept}
    return await _queue(db, project_id, audit_id, summary, params)


async def _queue(
    db: AsyncSession, project_id: str, audit_id: str, summary: dict[str, Any], params: dict
) -> Audit:
    audit = Audit(id=audit_id, project_id=project_id, input=summary)
    db.add(audit)
    job = await runner.enqueue(
        db,
        project_id=project_id,
        kind="audit",
        params={**params, "audit_id": audit_id, "workdir": str(workdir_of(audit_id))},
    )
    audit.job_id = job.id
    await db.flush()
    return audit


def _run(
    params: dict[str, Any], source: Any
) -> tuple[dict[str, Any], str, str, dict[str, Any] | None]:
    """The audit, in a worker thread: (report as JSON, report as HTML, verdict)."""
    data = (
        arrow_to_pandas(
            source.query(
                params["query"], limit=DEFAULT_ROW_LIMIT, timeout_s=DEFAULT_TIMEOUT_SECONDS
            )
        )
        if source is not None
        else params["data"]
    )
    columns = params.get("predictions")
    endpoint_file = params.get("endpoint_file")
    endpoint = Path(endpoint_file).read_text() if endpoint_file else params.get("endpoint")
    result = run_audit_service(
        data,
        params["target"],
        predictions=(columns[0] if len(columns) == 1 else columns) if columns else None,
        model=params.get("model"),
        endpoint=endpoint,
        feature_columns=params.get("feature_columns") or None,
        train=params.get("train"),
        time_column=params.get("time_column"),
        id_column=params.get("id_column"),
        availability=params.get("availability"),
        claim=params.get("claim"),
        seed=params.get("seed", 0),
        server_mode=True,
        trace_budget=params.get("trace_budget", 0),
    )
    trace = public_trace(result.investigation) if result.investigation else None
    return result.report.doc.model_dump(mode="json"), result.to_html(), result.verdict, trace


def _fix_key(f: Fix) -> list[str | None]:
    return [f.kind, f.column, f.code]


def fix_blocked(audit: Audit) -> str | None:
    """Why this audit's fixes cannot be applied here, and what to ask the model's owner for."""
    given, model = audit.input, str(audit.input.get("model") or "")
    if given.get("fix_of"):
        return (
            "This model was already refitted once and scored on these evaluation rows. Fixing it "
            "again on the same rows would tune against them: audit it on newer rows first."
        )
    missing = []
    if not model.lower().endswith(".skops"):
        missing.append("the scikit-learn model saved with skops (.skops)")
    if not given.get("train"):
        missing.append("the rows it was trained on")
    if missing:
        return (
            f"Retraining needs {' and '.join(missing)}. Ask the model's owner for them, "
            "then audit again with them."
        )
    if set(given.get("sha256") or ()) != {"data", "train", "model"}:
        return "Retraining needs the evaluation rows as a file. Audit again with files."
    return None


async def _earlier_retrains(db: AsyncSession, audit: Audit) -> int:
    """Retrains already scored on the same evaluation rows, in this project."""
    rows = (audit.input.get("sha256") or {}).get("data")
    if not rows:
        return 0
    others = await db.scalars(
        select(Audit.input).where(
            Audit.project_id == audit.project_id, Audit.id != audit.id, Audit.status != "failed"
        )
    )
    return sum(bool(i.get("fix_of")) and i.get("sha256", {}).get("data") == rows for i in others)


async def create_fix(
    db: AsyncSession, project_id: str, audit_id: str, *, of: str, chosen: list[int], files: dict
) -> Audit:
    """Queue a retrain with the approved fixes of audit ``of``, as a new audit linked to it."""
    audit = await _get(db, project_id, of)
    if audit.status != "succeeded" or not audit.report:
        raise HTTPException(409, f"The audit has no findings to fix ({audit.status})")
    if reason := fix_blocked(audit):
        raise HTTPException(409, reason)
    report = AuditReportDoc.model_validate(audit.report)
    fixes = propose_fixes(report.findings, audit.input.get("time_column"))
    if not chosen or any(not 0 <= n < len(fixes) for n in chosen):
        raise HTTPException(422, f"Choose fixes by their number, 0 to {len(fixes) - 1}")
    for role, path in files.items():
        if await asyncio.to_thread(_sha256, path) != audit.input["sha256"][role]:
            raise HTTPException(
                409, f"The {role} file is not the one that was audited: {audit.input[role]}"
            )
    given = audit.input
    summary = {
        **given,
        "claim": None,  # it described the old model
        "trace_budget": 0,
        "fix_of": of,
        "earlier_retrains": await _earlier_retrains(db, audit),
    }
    names = ("target", "feature_columns", "time_column", "id_column", "availability", "claim")
    params = {
        **{k: given.get(k) for k in names},
        **files,
        "seed": given["seed"],
        "fixes": [_fix_key(fixes[n]) for n in chosen],
    }
    return await _queue(db, project_id, audit_id, summary, params)


def _run_fix(params: dict[str, Any]) -> tuple[dict[str, Any], str, str, dict[str, Any]]:
    """Refit with the approved fixes only and audit the result, in a worker thread."""
    columns = params.get("feature_columns")
    inp = from_model(
        params["data"],
        params["target"],
        load_model_file(params["model"], feature_columns=columns, server_mode=True),
        feature_columns=columns,
        train=params["train"],
        time_column=params.get("time_column"),
        claimed_metric=parse_claim(params.get("claim")),
    )
    if params.get("availability"):
        inputs = getattr(inp.model, "feature_columns", columns)
        inp = with_availability(inp, inputs, params["availability"])
    inp = replace(inp, id_column=params.get("id_column"))
    approved = params["fixes"]
    done = fix_and_reaudit(
        inp, "guided", approve=lambda f: _fix_key(f) in approved, seed=params["seed"]
    )
    if sum(_fix_key(f) in approved for f in done.proposed) != len(approved):
        raise RuntimeError("The audit no longer proposes a fix that was approved; audit again")
    lost = [
        (t.fix, "no clear gain on folds of the training rows") for t in done.trials if not t.kept
    ]
    outcome = {
        "applied": [f.description for f in done.applied],
        "not_applied": [f"{f.description}: {why}" for f, why in [*done.skipped, *lost]],
        "trials": [
            FixTrial(
                description=t.fix.description,
                metric=t.metric,
                gain=t.gain,
                low=t.ci95[0],
                high=t.ci95[1],
                kept=t.kept,
            ).model_dump()
            for t in done.trials
        ],
        "metric": done.metric,
        "before": done.metric_before,
        "after": done.metric_after,
        "problems_before": _problems(done.before),
        "problems_after": _problems(done.after) if done.after else None,
        "note": done.note,
    }
    report = build_audit_report(done.after or done.before)
    return report.doc.model_dump(mode="json"), report.to_html(), report.doc.verdict, outcome


async def execute(ctx: runner.JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """The job: run the audit and store its report, or record why it could not run."""
    async with runner.sessions()() as db:
        audit = await db.get(Audit, params["audit_id"])
        if audit is None:
            raise LookupError("The audit disappeared")
        audit.status = "running"
        source = None
        try:
            if params.get("connection_id"):
                svc = ConnectionService(db)
                source = svc.source(await svc.get(audit.project_id, params["connection_id"]))
            await db.commit()
            await ctx.step("Running the checks", 0.1)
            await ctx.check_cancelled()
            trace = outcome = None
            if params.get("fixes"):
                doc, html, verdict, outcome = await asyncio.to_thread(_run_fix, params)
            else:
                doc, html, verdict, trace = await asyncio.to_thread(_run, params, source)
            await ctx.check_cancelled()
        except runner.JobCancelled:
            audit.status, audit.error = "failed", "Audit cancelled by request"
            audit.finished_at = datetime.now(UTC)
            await db.commit()
            raise
        except Exception as exc:
            logger.exception("audit %s failed", audit.id)
            audit.status, audit.error = "failed", describe(exc)
            audit.finished_at = datetime.now(UTC)
            await db.commit()
            raise
        else:
            audit.status, audit.verdict = "succeeded", verdict
            audit.report, audit.report_html = doc, html
            if outcome is not None:
                audit.input = {**audit.input, "outcome": outcome}
            audit.finished_at = datetime.now(UTC)
            payload: dict[str, Any] = {"audit_id": audit.id, "verdict": verdict}
            if trace is not None:
                payload["investigation"] = trace
                # Publish both together, before the runner marks the job complete.
                await db.execute(update(Job).where(Job.id == ctx.job_id).values(result=payload))
            await db.commit()
            return payload
        finally:
            await asyncio.to_thread(shutil.rmtree, params["workdir"], ignore_errors=True)


async def _get(db: AsyncSession, project_id: str, audit_id: str) -> Audit:
    audit = await db.get(Audit, audit_id)
    if audit is None or audit.project_id != project_id:
        raise HTTPException(404, "Audit not found in this project")
    if audit.status not in FINAL and audit.job_id:
        # The job can end without the audit knowing (a restart, a cancel): say so, do not hang.
        job = await db.get(Job, audit.job_id)
        if job is not None and job.status in ("failed", "cancelled"):
            audit.status = "failed"
            audit.error = job.error or f"the audit job was {job.status}"
            audit.finished_at = job.finished_at or datetime.now(UTC)
            await db.commit()
    return audit


async def get(db: AsyncSession, project_id: str, audit_id: str) -> AuditRead:
    audit = await _get(db, project_id, audit_id)
    report = AuditReportDoc.model_validate(audit.report) if audit.report else None
    trace = None
    if report and audit.input.get("trace_budget") and audit.job_id:
        job = await db.get(Job, audit.job_id)
        if (
            job
            and job.project_id == project_id
            and job.result
            and job.result.get("audit_id") == audit.id
        ):
            trace = job.result.get("investigation")
    fixes = propose_fixes(report.findings, audit.input.get("time_column")) if report else []
    outcome = audit.input.get("outcome")
    return AuditRead(
        **AuditSummary.model_validate(audit).model_dump(),
        report=report,
        investigation=trace,
        fixes=[SuggestedFix.model_validate(f) for f in fixes],
        fix_blocked=fix_blocked(audit) if fixes else None,
        earlier_retrains=await _earlier_retrains(db, audit) if fixes else 0,
        outcome=FixOutcome(
            fix_of=audit.input["fix_of"],
            earlier_retrains=audit.input["earlier_retrains"],
            **outcome,
        )
        if outcome
        else None,
    )


async def list_audits(db: AsyncSession, project_id: str) -> list[AuditSummary]:
    rows = await db.scalars(
        select(Audit).where(Audit.project_id == project_id).order_by(Audit.created_at.desc())
    )
    return [AuditSummary.model_validate(a) for a in rows.all()]


async def report_html(db: AsyncSession, project_id: str, audit_id: str) -> str:
    audit = await _get(db, project_id, audit_id)
    if audit.report_html is None:
        raise HTTPException(409, f"The audit has no report ({audit.status})")
    return audit.report_html


def new_id() -> str:
    return str(uuid.uuid4())
