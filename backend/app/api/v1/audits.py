"""Model audits: start one, poll it, read its findings, download its report (#195).

The routes only take the request and call `app.services.model_audit_service`, which runs the same
audit service as `mlpilot audit`. Uploaded pickle and joblib model files are refused (server mode).
"""

from __future__ import annotations

import shutil
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Response, UploadFile, status
from fastapi.responses import HTMLResponse

from app.api.deps import DBSession, ProjectID
from app.jobs import runner
from app.schemas.api import AuditRead, AuditSummary
from app.services import model_audit_service as service

router = APIRouter(prefix="/projects/{project_id}/audits", tags=["audits"])


def _columns(text: str | None) -> list[str] | None:
    names = [c.strip() for c in (text or "").split(",") if c.strip()]
    return names or None


@router.post("/", response_model=AuditRead, status_code=status.HTTP_202_ACCEPTED)
async def create_audit(
    project_id: ProjectID,
    db: DBSession,
    target: Annotated[str, Form(description="The label column of the data")],
    data: Annotated[UploadFile | None, File(description="CSV, TSV or Parquet: the rows")] = None,
    connection_id: Annotated[str | None, Form(description="Or a saved connection...")] = None,
    query: Annotated[str | None, Form(description="...and one read-only SELECT on it")] = None,
    predictions: Annotated[
        str | None, Form(description="Prediction column(s), comma-separated")
    ] = None,
    model: Annotated[UploadFile | None, File(description=".onnx or .skops model file")] = None,
    endpoint: Annotated[str | None, Form(description="URL of a model that takes rows")] = None,
    feature_columns: Annotated[
        str | None, Form(description="Model inputs, comma-separated")
    ] = None,
    train: Annotated[
        UploadFile | None, File(description="The rows the model was trained on")
    ] = None,
    time_column: Annotated[str | None, Form()] = None,
    id_column: Annotated[
        str | None, Form(description="The person, account or device of a row")
    ] = None,
    availability: Annotated[
        str | None, Form(description="Feature timing relative to prediction")
    ] = None,
    claim: Annotated[str | None, Form(description="The owner's number, like auc=0.91")] = None,
    seed: Annotated[int, Form()] = 0,
    trace_budget: Annotated[
        int,
        Form(
            ge=0,
            le=8,
            description="Additional verified diagnostics for a scored CSV. Zero disables investigation.",
        ),
    ] = 0,
) -> AuditRead:
    """Start an audit as a job. Bring the rows (a file, or a saved connection and a query) and
    exactly one of: prediction columns, a model file, an endpoint. Poll ``GET /audits/{id}``."""
    audit_id = service.new_id()
    workdir = service.workdir_of(audit_id)
    params: dict[str, Any] = {
        "target": target,
        "connection_id": connection_id or None,
        "query": query,
        "predictions": _columns(predictions),
        "endpoint": endpoint or None,
        "feature_columns": _columns(feature_columns),
        "time_column": time_column or None,
        "id_column": id_column or None,
        "availability": availability or None,
        "claim": claim or None,
        "seed": seed,
        "trace_budget": trace_budget,
    }
    if trace_budget:
        service.validate_trace(params, data, train, model)
    names: dict[str, str | None] = {}
    async with service.admission:
        await service.require_capacity(db)
        try:
            for role, upload in (("data", data), ("train", train), ("model", model)):
                has_name = upload is not None and bool(upload.filename)
                saved = (
                    await service.save_upload(upload, workdir, role, trace=bool(trace_budget))
                    if upload and has_name
                    else None
                )
                params[role] = str(saved) if saved else None  # the job's params are JSON
                names[role] = (upload.filename if upload else None) or None
            audit = await service.create(db, project_id, audit_id, params=params, names=names)
            await db.commit()
        except BaseException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
    runner.notify()
    return await service.get(db, project_id, audit.id)


@router.post("/{audit_id}/fix", response_model=AuditRead, status_code=status.HTTP_202_ACCEPTED)
async def fix_audit(
    audit_id: str,
    project_id: ProjectID,
    db: DBSession,
    fixes: Annotated[list[int], Form(description="The approved fixes, by position in `fixes`")],
    data: Annotated[UploadFile, File(description="The same evaluation rows")],
    train: Annotated[UploadFile, File(description="The same training rows")],
    model: Annotated[UploadFile, File(description="The same .skops model")],
) -> AuditRead:
    """Refit the audited model with the fixes a person approved and audit it again, as a new audit
    (``outcome`` links it to this one, which stays as it was). Uploads are deleted after every
    audit, so the three files come again and must be the same ones."""
    new_id = service.new_id()
    workdir = service.workdir_of(new_id)
    async with service.admission:
        await service.require_capacity(db)
        try:
            files = {
                role: str(await service.save_upload(upload, workdir, role))
                for role, upload in (("data", data), ("train", train), ("model", model))
            }
            await service.create_fix(
                db, project_id, new_id, of=audit_id, chosen=sorted(set(fixes)), files=files
            )
            await db.commit()
        except BaseException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
    runner.notify()
    return await service.get(db, project_id, new_id)


@router.get("/", response_model=list[AuditSummary])
async def list_audits(project_id: ProjectID, db: DBSession) -> list[AuditSummary]:
    """The project's audits, newest first."""
    return await service.list_audits(db, project_id)


@router.get("/{audit_id}", response_model=AuditRead)
async def get_audit(audit_id: str, project_id: ProjectID, db: DBSession) -> AuditRead:
    """Status of an audit and, once it has succeeded, its report (verdict, findings, what was
    not checked). A failed audit has ``error``."""
    return await service.get(db, project_id, audit_id)


@router.get("/{audit_id}/report.html", response_class=HTMLResponse)
async def get_audit_report_html(audit_id: str, project_id: ProjectID, db: DBSession) -> Response:
    """The report as one HTML page (409 until the audit has succeeded)."""
    html = await service.report_html(db, project_id, audit_id)
    return HTMLResponse(
        html,
        headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:",
            "Content-Disposition": f'attachment; filename="audit-{audit_id}.html"',
        },
    )
