"""The audit gate of a built model (#200): what may be exported, and the recorded override.

A table run ends ``ready`` or ``blocked`` by its audit (``table_run_service``). A model is
exported only from a ``ready`` run, or from a ``blocked`` one whose block a person overrode with a
note; the note and its time are kept in the run manifest and travel with the export. A run that was never audited (still running, failed, or older than the gate) is not
exported. Relational runs are exported by the bundle (``bundle_service``) and are not gated here.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Run


async def project_run(db: AsyncSession, project_id: str, run_id: str) -> Run:
    run = await db.get(Run, run_id)
    if run is None or run.project_id != project_id:
        raise HTTPException(404, "Run not found in this project")
    return run


async def override(db: AsyncSession, project_id: str, run_id: str, note: str) -> dict[str, Any]:
    """Record a note that lets a blocked run be exported; the run stays ``blocked``."""
    run = await project_run(db, project_id, run_id)
    if run.status != "blocked":
        raise HTTPException(409, f"Only a blocked run can be overridden; this one is {run.status}")
    audit = dict((run.manifest or {}).get("audit") or {})
    if not audit:
        raise HTTPException(409, "This run has no audit on record to override")
    audit["override"] = {"note": note.strip(), "at": datetime.now(UTC).isoformat()}
    run.manifest = {**run.manifest, "audit": audit}
    await db.flush()
    return audit


def export_manifest(run: Run) -> dict[str, Any] | None:
    """What an export of the run's model is made under, or 409 with the reason it is refused.

    ``None`` for a relational run (a task spec), which the gate does not cover.
    """
    if run.task_spec_id is not None:
        return None
    audit = (run.manifest or {}).get("audit") or {}
    if run.status == "blocked" and not audit.get("override"):
        raise HTTPException(
            409,
            f"Run {run.id} is blocked by its audit: {audit.get('reason', 'no reason recorded')} "
            "Fix the data, or record an override note to export it anyway.",
        )
    if run.status not in ("ready", "blocked") or not audit:
        raise HTTPException(
            409,
            f"Run {run.id} is {run.status} and its model was not audited; only a model whose "
            "audit marked it ready is exported.",
        )
    return {
        "run_id": run.id,
        "audit": {
            "status": audit["status"],
            "reason": audit["reason"],
            "report": audit["report"],
            "blocking": audit["blocking"],
            "override": audit.get("override"),
        },
    }
