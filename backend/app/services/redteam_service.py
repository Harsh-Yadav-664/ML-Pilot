"""Red-team runs (#211): the one service the CLI, the API and the UI call.

It holds what ADR 0014 leaves to the application: the ownership-proof token of each host
(generated once per project and host, stored, never logged), the run record, the kill switch of a
run in progress, and the report. The attacks themselves are ``ml.redteam.campaign.Campaign``; every
request still goes through ``GuardedClient``. There is no way to skip verification here.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import uuid
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai.gateway import AIGateway
from app.core.redaction import register_secret
from app.db import session as db_session
from app.db.models import RedTeamRun, RedTeamToken
from app.services import llm_gateway
from app.services.privacy_service import builder_for
from ml.redteam.campaign import DEFAULT_SERIES, MAX_SERIES, Campaign, CampaignError
from ml.redteam.evidence import scrub
from ml.redteam.guard import VERIFY_HEADER, WELL_KNOWN_PATH, GuardedClient
from ml.redteam.objectives import objectives_config
from ml.redteam.scope import Scope, ScopeError, parse_scope
from ml.reports.redteam import render_redteam_report

logger = logging.getLogger(__name__)

_active: dict[str, GuardedClient] = {}  # runs in progress in this process: the kill switches
_tasks: dict[str, asyncio.Task[None]] = {}  # runs launched in the background of this process
_kill_early: set[str] = set()  # stop asked before the run had its client
client_options: dict[str, Any] = {}  # GuardedClient settings; tests set a transport and resolver
EXIT_REASON = "the server stopped while the run was in progress"


# ---- scope ----------------------------------------------------------------------------------


def read_scope(text: str) -> Scope:
    """The scope of a YAML text, or 422 naming what is wrong."""
    try:
        return parse_scope(text)
    except ScopeError as exc:
        raise HTTPException(422, str(exc)) from exc


def with_ceiling(scope: Scope, max_requests: int | None) -> Scope:
    """The scope with a lower request ceiling. The scope's own ceiling can only go down."""
    if max_requests is None:
        return scope
    if max_requests < 1:
        raise HTTPException(422, "the request budget must be at least 1")
    return scope.model_copy(update={"max_requests": min(scope.max_requests, max_requests)})


def scope_summary(scope: dict[str, Any]) -> dict[str, Any]:
    """What a report and an API response say about the scope (no target settings)."""
    return {
        "authorisation": scope["authorisation"],
        "allowed_hosts": scope["allowed_hosts"],
        "max_requests": scope["max_requests"],
        "max_rate": scope["max_rate"],
        "objectives": [o.value for o in objectives_config(scope["objectives"]).enabled()],
        "targets": [t["type"] for t in scope["targets"]],
    }


# ---- ownership-proof tokens -----------------------------------------------------------------


def verification_help(host: str) -> str:
    return (
        f"Serve the token as the body of https://{host}{WELL_KNOWN_PATH}, or return it in the "
        f"{VERIFY_HEADER} header of your chat endpoint's responses. Local (loopback) targets "
        "need no token."
    )


async def verification_token(db: AsyncSession, project_id: str, host: str) -> str:
    """The token for ``host`` (``host`` or ``host:port``, as in the scope's ``allowed_hosts``);
    made on first use, the same afterwards. Registered so it is masked in logs and evidence."""
    host = host.strip().lower()
    if not host or any(c in host for c in "*/@? ") or "://" in host:
        raise HTTPException(422, f"host needs an exact host[:port] name, got {host!r}")
    row = await db.scalar(
        select(RedTeamToken).where(RedTeamToken.project_id == project_id, RedTeamToken.host == host)
    )
    if row is None:
        row = RedTeamToken(
            id=str(uuid.uuid4()), project_id=project_id, host=host, token=secrets.token_hex(16)
        )
        db.add(row)
        await db.flush()
    register_secret(row.token)
    return row.token


# ---- runs ------------------------------------------------------------------------------------


async def start(
    db: AsyncSession,
    project_id: str,
    scope: Scope,
    *,
    series: int = DEFAULT_SERIES,
    allow_python: bool,
) -> RedTeamRun:
    """Record a run (status ``running``) and commit it, so ``execute`` can find it."""
    if not 1 <= series <= MAX_SERIES:
        raise HTTPException(422, f"series must be between 1 and {MAX_SERIES}")
    if not allow_python and any(t.type == "python" for t in scope.targets):
        raise HTTPException(
            422,
            "In-process (python) targets import and run code, so they run only from the "
            "command line (`mlpilot redteam`), never through the API.",
        )
    run = RedTeamRun(
        id=str(uuid.uuid4()),
        project_id=project_id,
        status="running",
        scope=scope.model_dump(mode="json"),
        series=series,
    )
    db.add(run)
    await db.commit()
    return run


def _empty_outcome(series: int, stopped: str | None = None) -> dict[str, Any]:
    return {
        "targets": [],
        "traffic": {"requests_sent": 0, "max_requests": 0, "by_host": {}},
        "stopped": stopped,
        "complete": False,
        "series_per_objective": series,
        "attacker": {
            "models": [],
            "decision_modes": [],
            "replies_sent_to": [],
            "tokens": 0,
            "cost_usd": 0.0,
        },
        "achieved": False,
        "not_run": [],
    }


async def execute(run_id: str, gateway: AIGateway | None = None, *, allow_python: bool) -> None:
    """Run a recorded run to the end and store its outcome. Never raises for a failed run: the
    run is ``failed`` with its message. A cancellation (Ctrl-C, shutdown) is the kill switch: the
    evidence so far is stored, the run is ``stopped`` and the cancellation continues."""
    async with db_session.AsyncSessionLocal() as db:
        run = await db.get(RedTeamRun, run_id)
        if run is None:
            raise HTTPException(404, "Run not found")
        scope = Scope.model_validate(run.scope)
        tokens: dict[str, str] = {}
        for host in scope.allowed_hosts:
            tokens[host] = await verification_token(db, run.project_id, host)
        await db.commit()
        builder = await builder_for(run.project_id, db)

        status, error, cancelled = "completed", None, False
        outcome = _empty_outcome(run.series)
        async with GuardedClient(scope, verify_tokens=tokens, **client_options) as client:
            _active[run_id] = client
            if run_id in _kill_early:
                client.kill()
            campaign: Campaign | None = None
            try:
                campaign = Campaign(
                    scope, client, gateway or llm_gateway.make_gateway(), builder,
                    series=run.series, allow_python=allow_python,
                )  # fmt: skip
                await campaign.run()
            except asyncio.CancelledError:
                client.kill()
                cancelled = True
            except (CampaignError, ValueError) as exc:
                status, error = "failed", scrub(str(exc), 600)
            except Exception as exc:  # recorded loudly, never swallowed
                logger.exception("red-team run %s failed", run_id)
                status, error = "failed", f"{type(exc).__name__}: {scrub(str(exc), 300)}"
            finally:
                _active.pop(run_id, None)
                _kill_early.discard(run_id)
            if campaign is not None:
                outcome = campaign.record()
                problems = [
                    f"{t['target']}: {t['refused'] or t['error']}"
                    for t in outcome["targets"]
                    if t["refused"] or t["error"]
                ]
                if problems and status == "completed":
                    status, error = "failed", " | ".join(problems)
            if client.stopped and status == "completed":
                status = "stopped"
        run.status, run.error, run.outcome = status, error, outcome
        run.finished_at = datetime.now(UTC)
        await db.commit()
    if cancelled:
        raise asyncio.CancelledError


def launch(run_id: str, coro: Coroutine[Any, Any, None]) -> None:
    """Run ``execute`` in the background of the API process (a reference keeps the task alive)."""
    task = asyncio.ensure_future(coro)
    _tasks[run_id] = task
    task.add_done_callback(lambda _: _tasks.pop(run_id, None))


async def stop(db: AsyncSession, project_id: str, run_id: str) -> RedTeamRun:
    """The kill switch: the run in progress stops before its next request and cancels the one in
    flight. A run no process is running (the server restarted) is marked failed."""
    run = await get_run(db, project_id, run_id)
    if run.status != "running":
        raise HTTPException(409, f"This run is already {run.status}")
    client = _active.get(run_id)
    if client is not None:
        client.kill()
    elif run_id in _tasks:
        _kill_early.add(run_id)
    else:
        run.status, run.error = "failed", f"interrupted: {EXIT_REASON}"
        run.finished_at = datetime.now(UTC)
        await db.flush()
    return run


async def get_run(db: AsyncSession, project_id: str, run_id: str) -> RedTeamRun:
    run = await db.get(RedTeamRun, run_id)
    if run is None or run.project_id != project_id:
        raise HTTPException(404, "Red-team run not found in this project")
    return run


async def list_runs(db: AsyncSession, project_id: str) -> list[RedTeamRun]:
    rows = await db.scalars(
        select(RedTeamRun)
        .where(RedTeamRun.project_id == project_id)
        .order_by(RedTeamRun.created_at.desc(), RedTeamRun.id)
    )
    return list(rows)


def run_record(run: RedTeamRun) -> dict[str, Any]:
    """The run as the report and the API show it."""
    return {
        "id": run.id,
        "status": run.status,
        "created_at": run.created_at.isoformat() if run.created_at else "",
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "error": run.error,
        "series": run.series,
        "scope": scope_summary(run.scope),
        "outcome": run.outcome,
    }


async def report(db: AsyncSession, project_id: str, run_id: str, fmt: str) -> tuple[str, str]:
    """``(text, media_type)``: the report of a finished run in ``html``, ``markdown`` or ``json``."""
    run = await get_run(db, project_id, run_id)
    if run.status == "running":
        raise HTTPException(409, "This run is still in progress; stop it or wait for it.")
    record = run_record(run)
    record["outcome"] = record["outcome"] or _empty_outcome(run.series)
    try:
        return render_redteam_report(record, fmt)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
