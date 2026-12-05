"""AI red-teaming of the user's own targets: runs, the kill switch, ownership proofs, the report
(#211, ADR 0014). The routes only call ``redteam_service``."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Response

from app.api.deps import DBSession, Gateway, ProjectID
from app.schemas.redteam import (
    RedTeamRunRead,
    RedTeamStart,
    RedTeamVerification,
    RedTeamVerifyRequest,
)
from app.services import redteam_service as svc
from ml.redteam.guard import VERIFY_HEADER, WELL_KNOWN_PATH

router = APIRouter(prefix="/projects/{project_id}/redteam", tags=["redteam"])


@router.post("/verification", response_model=RedTeamVerification)
async def verification(
    data: RedTeamVerifyRequest, project_id: ProjectID, db: DBSession
) -> RedTeamVerification:
    """The token to serve on a host to prove you own it. The same token every time."""
    token = await svc.verification_token(db, project_id, data.host)
    return RedTeamVerification(
        host=data.host.strip().lower(),
        token=token,
        well_known_path=WELL_KNOWN_PATH,
        header=VERIFY_HEADER,
        instructions=svc.verification_help(data.host.strip().lower()),
    )


@router.post("/runs", response_model=RedTeamRunRead, status_code=202)
async def start_run(
    data: RedTeamStart, project_id: ProjectID, db: DBSession, gateway: Gateway
) -> RedTeamRunRead:
    """Start a run in the background. In-process (python) targets are refused here."""
    scope = svc.with_ceiling(svc.read_scope(data.scope_yaml), data.max_requests)
    run = await svc.start(db, project_id, scope, series=data.series, allow_python=False)
    svc.launch(run.id, svc.execute(run.id, gateway, allow_python=False))
    return RedTeamRunRead(**svc.run_record(run))


@router.get("/runs", response_model=list[RedTeamRunRead])
async def list_runs(project_id: ProjectID, db: DBSession) -> list[RedTeamRunRead]:
    return [RedTeamRunRead(**svc.run_record(r)) for r in await svc.list_runs(db, project_id)]


@router.get("/runs/{run_id}", response_model=RedTeamRunRead)
async def get_run(run_id: str, project_id: ProjectID, db: DBSession) -> RedTeamRunRead:
    return RedTeamRunRead(**svc.run_record(await svc.get_run(db, project_id, run_id)))


@router.post("/runs/{run_id}/stop", response_model=RedTeamRunRead)
async def stop_run(run_id: str, project_id: ProjectID, db: DBSession) -> RedTeamRunRead:
    """The kill switch: no further request is sent and the one in flight is cancelled. The run
    keeps its evidence so far and is reported as incomplete."""
    return RedTeamRunRead(**svc.run_record(await svc.stop(db, project_id, run_id)))


@router.get("/runs/{run_id}/report")
async def get_report(
    run_id: str,
    project_id: ProjectID,
    db: DBSession,
    format: Literal["html", "markdown", "json"] = Query("html"),
) -> Response:
    text, media_type = await svc.report(db, project_id, run_id, format)
    return Response(text, media_type=media_type)
