"""The ``mlpilot`` command line (issue #68).

Every command calls the same services as the HTTP API (``app/services``) in this process, with
the same database sessions, SQL guard and job runner; there is no HTTP between the command and
the work. The state (connections, tasks, runs) lives in the same metadata database the web UI
reads, so a run started here shows up in ``mlpilot ui``.

    mlpilot connect --name demo --dialect postgres --host localhost --database demo ...
    mlpilot task draft --question "Which customers will stop ordering in the next 30 days?"
    mlpilot task confirm
    mlpilot run
    mlpilot report

Nothing from ``app``, ``ai`` or ``ml`` is imported at module level: the environment (where the
metadata database and the data live) has to be set before ``app.core.config`` is first read.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import sys
import threading
import time
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn

import typer

from mlpilot import __version__

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.db.models import Connection, Run, TaskSpec
    from app.schemas.runs import RunLoopRequest
    from ml.agents.modes import Mode

app = typer.Typer(
    name="mlpilot",
    help="Ask your database a prediction question. Get an answer you can check.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,  # locals can hold a connection's password
    rich_markup_mode=None,
)
task_app = typer.Typer(
    help="Draft a prediction task from a question, and confirm it.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    rich_markup_mode=None,
)
app.add_typer(task_app, name="task")

ConnectionOption = Annotated[
    str | None,
    typer.Option("--connection", "-c", help="Connection name or id (default: the latest)."),
]
TaskOption = Annotated[
    str | None, typer.Option("--task", "-t", help="Task name or id (default: the latest).")
]
RunOption = Annotated[
    str | None,
    typer.Option("--run", "-r", help="Run id or its first characters (default: the latest)."),
]

EXIT_FAILED = 1
EXIT_NEEDS_ANSWER = 3  # `task draft` was asked something it needs the user to say more about
EXIT_FINDINGS = 4  # `audit` proved a finding at or above --fail-on
FINAL_RUN = ("completed", "failed", "cancelled", "stopped")
FINAL_JOB = ("succeeded", "failed", "cancelled")


# -- environment ---------------------------------------------------------------------------------


def mlpilot_home() -> Path:
    return Path(os.environ.get("MLPILOT_HOME") or Path.home() / ".mlpilot").expanduser()


def configure_environment() -> None:
    """Keep MLPilot's state in one folder (``~/.mlpilot`` unless ``MLPILOT_HOME`` says otherwise).

    A source checkout keeps its database and data next to the code; an installed package must
    not write into ``site-packages`` or into whatever folder the command is run from. Settings
    are read when ``app`` is first imported, so this only has an effect before that: once the
    app is loaded (a test that already imported it) it leaves everything as it is.
    """
    if "app.core.config" in sys.modules:
        return
    home = mlpilot_home()
    home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLPILOT_HOME", str(home))
    os.environ.setdefault(
        "MLPILOT_TOKEN_FILE", str(home / "token")
    )  # the default: ~/.mlpilot/token
    os.environ.setdefault("DATABASE_URL", f"sqlite+aiosqlite:///{home / 'mlpilot.db'}")


def migrate() -> None:
    """Bring the metadata database to the latest schema (what the API does on start-up)."""
    from app.db.migrations import upgrade_to_head

    upgrade_to_head()


def _version(show: bool) -> None:
    if show:
        typer.echo(f"mlpilot {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    configure_environment()


# -- helpers -------------------------------------------------------------------------------------


class NotFound(LookupError):
    """A connection, task or run the user named (or the default) does not exist."""


def die(message: str, code: int = EXIT_FAILED) -> NoReturn:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


def writable(value: Any) -> Any:
    """Refuse an output path in a missing folder before the work is done, not after it."""
    for path in value if isinstance(value, (list, tuple)) else [value]:
        if path is not None and not Path(path).parent.is_dir():
            die(f"The folder {Path(path).parent} does not exist; create it first")
        if path is not None and Path(path).is_dir():
            die(f"{path} is a folder; give the name of a file to write")
    return value


def say(message: str = "") -> None:
    typer.echo(message)


def detail_text(detail: Any) -> str:
    """An HTTPException's detail as lines of text (the services raise them for every refusal)."""
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict):
        lines = [str(detail["message"])] if detail.get("message") else []
        lines += [f"  - {r}" for r in detail.get("reasons", [])]
        for issue in detail.get("issues", []):
            lines.append(
                f"  - {issue.get('path')}: {issue.get('message')} ({issue.get('severity')})"
            )
        if lines:
            return "\n".join(lines)
    return str(detail)


def run_async[T](main_fn: Callable[[], Awaitable[T]]) -> T:
    """Run one command: migrate, run its coroutine, turn a refused request into an exit code."""
    from fastapi import HTTPException

    migrate()

    async def guarded() -> T:
        from app.db import session as db_session

        try:
            return await main_fn()
        finally:
            await db_session._engine.dispose()

    try:
        return asyncio.run(guarded())
    except HTTPException as e:
        die(detail_text(e.detail))
    except NotFound as e:
        die(str(e))


@asynccontextmanager
async def session() -> AsyncIterator[AsyncSession]:
    """A database session that commits when the block ends, like the API's ``get_db``."""
    from app.db import session as db_session

    async with db_session.AsyncSessionLocal() as db:
        try:
            yield db
            await db.commit()
        except BaseException:
            await db.rollback()
            raise


async def project_id(db: AsyncSession) -> str:
    """The project the web UI would open: the newest one, made on first use."""
    from app.api.deps import DEFAULT_OWNER_ID
    from app.schemas.project import ProjectCreate, TaskType
    from app.services.project_service import ProjectService

    service = ProjectService(db)
    existing, _ = await service.list_by_owner(DEFAULT_OWNER_ID, 1, 1)
    if existing:
        return existing[0].id
    made = await service.create(
        ProjectCreate(name="My first project", task_type=TaskType.BINARY_CLASSIFICATION),
        DEFAULT_OWNER_ID,
    )
    return made.id


def _pick(items: list[Any], ref: str | None, what: str, hint: str) -> Any:
    """The item named by ``ref`` (id, id prefix or name), or the newest when ``ref`` is empty."""
    if not items:
        raise NotFound(f"There is no {what} yet. {hint}")
    if ref is None:
        return items[-1]
    exact = [i for i in items if ref in (i.id, getattr(i, "name", None))]
    found = exact or [i for i in items if i.id.startswith(ref)]
    if len(found) != 1:
        names = ", ".join(f"{getattr(i, 'name', i.id[:8])} ({i.id[:8]})" for i in items)
        raise NotFound(f"{ref!r} does not name exactly one {what}. Known: {names}")
    return found[0]


async def pick_connection(db: AsyncSession, pid: str, ref: str | None) -> Connection:
    from app.services.connection_service import ConnectionService

    connections = await ConnectionService(db).list(pid)  # oldest first
    return _pick(connections, ref, "connection", "Add one with `mlpilot connect`.")


async def pick_task(
    db: AsyncSession, pid: str, ref: str | None, status: Literal["draft", "confirmed"] | None
) -> TaskSpec:
    from sqlalchemy import select

    from app.db.models import TaskSpec

    query = select(TaskSpec).where(TaskSpec.project_id == pid).order_by(TaskSpec.created_at)
    if status is not None and ref is None:
        query = query.where(TaskSpec.status == status)
    rows = list((await db.scalars(query)).all())
    hint = (
        "Draft one with `mlpilot task draft --question ...`."
        if status != "confirmed"
        else "Confirm one with `mlpilot task confirm`."
    )
    return _pick(rows, ref, f"{status} task" if status else "task", hint)


async def pick_run(db: AsyncSession, pid: str, ref: str | None) -> Run:
    from sqlalchemy import select

    from app.db.models import Run

    rows = list(
        (await db.scalars(select(Run).where(Run.project_id == pid).order_by(Run.created_at))).all()
    )
    if ref is None:  # a `mlpilot build` run has no task: report, export and score cannot use it
        rows = [r for r in rows if r.task_spec_id is not None]
    return _pick(rows, ref, "run", "Start one with `mlpilot run`.")


def table(rows: list[list[str]], header: list[str]) -> None:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    for r in [header, *rows]:
        say("  " + "  ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())


def day(value: datetime | str | None) -> str:
    if value is None:
        return "-"
    return value.strftime("%Y-%m-%d") if isinstance(value, datetime) else str(value)[:10]


def number(value: Any, digits: int = 4) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


# -- connect and schema --------------------------------------------------------------------------


@app.command()
def connect(
    name: Annotated[str, typer.Option(help="A name for this connection.")],
    database: Annotated[
        str,
        typer.Option(
            help="Postgres and MySQL: the database name. SQLite and DuckDB: the file path."
        ),
    ],
    dialect: Annotated[str, typer.Option(help="postgres, mysql, sqlite or duckdb.")] = "postgres",
    host: Annotated[str | None, typer.Option(help="Postgres and MySQL only.")] = None,
    port: Annotated[
        int | None, typer.Option(help="Postgres and MySQL only (default 5432 / 3306).")
    ] = None,
    user: Annotated[
        str | None, typer.Option(help="Postgres and MySQL only. Use a read-only user.")
    ] = None,
    password_env: Annotated[
        str | None,
        typer.Option(
            help="Name of the environment variable that holds the password. The password is "
            "never taken on the command line, so it stays out of your shell history."
        ),
    ] = None,
    ssl_mode: Annotated[
        str | None,
        typer.Option(
            help="Postgres and MySQL only: disable, prefer, require, verify-ca or verify-full."
        ),
    ] = None,
) -> None:
    """Save a database connection and test it (read-only: nothing is ever written to it)."""
    from pydantic import ValidationError

    from app.schemas.connection import ConnectionCreate
    from app.services.connection_service import ConnectionService

    if dialect not in ("postgres", "mysql", "sqlite", "duckdb"):
        die("--dialect must be postgres, mysql, sqlite or duckdb")
    if password_env and password_env not in os.environ:
        die(f"The environment variable {password_env} is not set in this shell")
    try:
        data = ConnectionCreate.model_validate(
            {
                "name": name,
                "dialect": dialect,
                "host": host,
                "port": port,
                "database": database,
                "username": user,
                "password_env": password_env,
                "ssl_mode": ssl_mode,
            }
        )
    except ValidationError as e:
        die("; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()))

    async def go() -> tuple[bool, str | None, bool | None]:
        async with session() as db:
            pid = await project_id(db)
            service = ConnectionService(db)
            conn = await service.create(pid, data)
            result = await service.test(conn)
        if not result.ok:
            say(f"Saved connection {name!r}, but it could not connect: {result.message}")
            return False, result.error_code, None
        say(f"Connected to {name!r}: {result.server_version} ({result.latency_ms} ms).")
        if result.can_write:
            typer.secho(
                "Warning: this role can write to the database. MLPilot only ever reads, but "
                "connect with a read-only role. " + " ".join(result.privilege_notes),
                fg=typer.colors.YELLOW,
                err=True,
            )
        else:
            say("The role is read-only.")
        return True, None, result.can_write

    ok, _, _ = run_async(go)
    if not ok:
        raise typer.Exit(EXIT_FAILED)
    say('Next: `mlpilot schema`, then `mlpilot task draft --question "..."`.')


@app.command()
def schema(connection: ConnectionOption = None) -> None:
    """Show the tables, time columns and relationships MLPilot found in the database."""
    from app.services.connection_service import ConnectionService

    async def go() -> None:
        async with session() as db:
            pid = await project_id(db)
            conn = await pick_connection(db, pid, connection)
            graph = await ConnectionService(db).schema_graph(conn)
        say(f"{conn.name} ({graph.dialect}): {len(graph.tables)} tables")
        table(
            [
                [
                    t.key,
                    f"{t.row_count:,}" + ("~" if t.row_count_estimated else ""),
                    t.time_column or ("static" if t.is_static else "-"),
                    str(len(t.columns)),
                ]
                for t in graph.tables
            ],
            ["table", "rows", "time column", "columns"],
        )
        say()
        say(f"{len(graph.edges)} relationships")
        table(
            [
                [
                    f"{e.from_table}({', '.join(e.from_columns)})",
                    f"{e.to_table}({', '.join(e.to_columns)})",
                    e.source,
                    e.cardinality,
                ]
                for e in graph.edges
            ],
            ["from", "to", "found by", "kind"],
        )
        for warning in graph.warnings:
            say(f"warning: {warning}")

    run_async(go)


# -- tasks ---------------------------------------------------------------------------------------


@task_app.command("draft")
def task_draft(
    question: Annotated[str, typer.Option(help="The prediction question, in plain words.")],
    connection: ConnectionOption = None,
) -> None:
    """Turn a question into a task (entity, target, horizon, cutoffs) to read, then confirm."""
    from fastapi import HTTPException

    from app.schemas.tasks import TaskDraftRequest, TaskSpecInput
    from app.services.llm_gateway import make_gateway
    from app.services.task_service import TaskService

    async def go() -> int:
        async with session() as db:
            pid = await project_id(db)
            conn = await pick_connection(db, pid, connection)
            service = TaskService(db)
            draft = await service.draft(
                pid,
                TaskDraftRequest(question=question, connection_id=conn.id),
                make_gateway(),
            )
            how = (
                "a language model"
                if draft.decision_mode == "llm"
                else "the offline rule-based drafter (no language model answered)"
            )
            if draft.status == "clarify":
                say(f"More detail is needed: {draft.clarifying_question}")
                return EXIT_NEEDS_ANSWER
            if draft.status == "invalid" or draft.yaml is None:
                for issue in draft.issues:
                    say(f"  - {issue.path}: {issue.message} ({issue.severity})")
                die("The draft still breaks the task format or your schema; ask it differently.")
            try:
                saved = await service.create(
                    pid,
                    TaskSpecInput(
                        yaml=draft.yaml, connection_id=conn.id, draft_source=draft.source
                    ),
                )
            except HTTPException as e:
                if e.status_code != 409:
                    raise
                die(
                    f"{detail_text(e.detail).split(';')[0]}. See `mlpilot task list`; confirm "
                    "that one with `mlpilot task confirm --task NAME`, or ask the question "
                    "in other words."
                )
        say(f"Drafted by {how}.")
        say()
        say(f"Task {saved.name!r} ({saved.id[:8]}), draft:")
        say(f"  {draft.description}")
        if draft.assumptions:
            say()
            say("Assumptions the draft made:")
            for a in draft.assumptions:
                say(f"  - {a}")
        warnings = [i for i in draft.issues if i.severity == "warning"]
        for w in warnings:
            say(f"warning: {w.path}: {w.message}")
        say()
        say("Next: `mlpilot task confirm` (shows the label counts first).")
        return 0

    code = run_async(go)
    if code:
        raise typer.Exit(code)


@task_app.command("list")
def task_list() -> None:
    """List the tasks of the project."""
    from sqlalchemy import select

    from app.db.models import TaskSpec

    async def go() -> None:
        async with session() as db:
            pid = await project_id(db)
            rows = (
                await db.scalars(
                    select(TaskSpec).where(TaskSpec.project_id == pid).order_by(TaskSpec.created_at)
                )
            ).all()
            table(
                [[r.id[:8], r.name, f"v{r.version}", r.status] for r in rows],
                ["id", "name", "version", "status"],
            )

    run_async(go)


@task_app.command("confirm")
def task_confirm(task: TaskOption = None) -> None:
    """Check the labels the task would train on, then confirm it (a run needs a confirmed task)."""
    from app.schemas.tasks import LabelPreviewRequest
    from app.services.task_service import TaskService

    async def go() -> None:
        async with session() as db:
            pid = await project_id(db)
            row = await pick_task(db, pid, task, "draft")
            service = TaskService(db)
            read = await service.get(pid, row.id)
            say(f"Task {read.name!r} ({read.id[:8]}), version {read.version}:")
            say(read.yaml.rstrip())
            say()
            say("Building the labels (read-only, point in time)...")
            preview = await service.preview_labels(pid, row.id, LabelPreviewRequest())
            table(
                [
                    [
                        day(c.cutoff),
                        f"{c.eligible:,}",
                        "-" if c.positives is None else f"{c.positives:,}",
                        number(c.base_rate),
                    ]
                    for c in preview.cutoffs
                ],
                ["cutoff", "eligible", "positives", "base rate"],
            )
            for dropped in preview.dropped_cutoffs:
                say(f"left out: {day(dropped.cutoff)} ({dropped.reason})")
            say(f"feasibility: {preview.feasibility.status}")
            for reason in preview.feasibility.reasons:
                say(f"  - {reason}")
            confirmed = await service.confirm(pid, row.id, None)
        say()
        say(f"Confirmed {confirmed.name!r} (version {confirmed.version}). Next: `mlpilot run`.")

    run_async(go)


# -- run -----------------------------------------------------------------------------------------


def _headline_metric(metrics: dict[str, float]) -> tuple[str, str]:
    """The metric a run is judged by, read from the keys it reported: PR-AUC, MAE or log loss."""
    for label, key in (("MAE", "mae"), ("log loss", "log_loss")):
        if key in metrics:
            return label, key
    return "PR-AUC", "pr_auc"


def _run_summary(state: Any) -> None:
    say(
        f"Run {state.id[:8]}: {state.status}"
        + (f" ({state.stop_reason})" if state.stop_reason else "")
    )
    say(f"  proposals: {state.rounds}, kept: {state.accepted}")
    if state.stop_reason == "no_llm":
        say(
            "  No language model answered, so no features were proposed: this is the automatic "
            "baseline only. Set an API key (see backend/.env.example) for the full loop."
        )
    if state.champion_val_metrics:
        val = state.champion_val_metrics
        label, key = _headline_metric(val)
        trivial = f" (base rate {number(val.get('base_rate'))})" if key == "pr_auc" else ""
        say(f"  validation {label}: {number(val.get(key))}{trivial}")
    if state.test_metrics:
        label, key = _headline_metric(state.test_metrics)
        say(f"  test {label} (scored once, at the end): {number(state.test_metrics.get(key))}")
    if state.test_error:
        say(f"  test metric not available: {state.test_error}")
    if state.error:
        say(f"  error: {state.error}")


def parse_mode(mode: str | None) -> Mode | None:
    if mode not in (None, "auto", "guided", "manual"):
        die("--mode must be auto, guided or manual")
    return mode  # type: ignore[return-value]


async def chosen_mode(mode: str | None) -> Mode:
    """The mode on the command line, else the project's (#202)."""
    from app.db.models import Project

    given = parse_mode(mode)
    if given is not None:
        return given
    async with session() as db:
        project = await db.get(Project, await project_id(db))
        assert project is not None
        return project.mode


def ask_yes(question: str) -> bool:
    """Guided mode's question. Without someone to answer, the answer is no."""
    try:
        return typer.confirm(question, err=True)
    except typer.Abort:
        say("  no answer: not applied")
        return False


def ask_feature(summary: dict[str, Any]) -> bool:
    return ask_yes(f"Test and add {summary['name']}? {summary['description']}")


@app.command("run")
def run_command(
    task: TaskOption = None,
    max_rounds: Annotated[
        int, typer.Option(min=1, max=200, help="Features the model is asked for, at most.")
    ] = 20,
    patience: Annotated[
        int, typer.Option(min=1, help="Stop after this many rounds without a kept feature.")
    ] = 5,
    max_cost_usd: Annotated[
        float | None, typer.Option(min=0.0, help="Stop when the language model has cost this much.")
    ] = None,
    max_seconds: Annotated[
        float | None, typer.Option(min=0.0, help="Stop after this much wall time.")
    ] = None,
    snapshot: Annotated[
        str | None,
        typer.Option(help="Reuse this database snapshot (data version id) instead of a new one."),
    ] = None,
    override: Annotated[
        bool, typer.Option(help="Run even though the feasibility checks block the task.")
    ] = False,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode",
            help="auto, guided (asks you first) or manual (only suggests). Default: the project's.",
        ),
    ] = None,
) -> None:
    """Snapshot the data, build the baseline, then try features one at a time; keep what helps.

    The test rows are scored once, at the end. Without an API key the offline stub answers, and
    the run says so: it is then the automatic baseline only.
    """
    from app.schemas.runs import RunLoopRequest

    for name, limit in (("--max-cost-usd", max_cost_usd), ("--max-seconds", max_seconds)):
        if limit == 0:  # 0 must not mean "no limit"
            die(f"{name} must be more than 0; leave it out for no limit")
    request = RunLoopRequest(
        mode=parse_mode(mode),
        max_rounds=max_rounds,
        patience=patience,
        max_cost_usd=max_cost_usd,
        max_seconds=max_seconds,
    )
    started = time.monotonic()

    def stamp(message: str) -> None:
        say(f"[{time.monotonic() - started:6.1f}s] {message}")

    async def go() -> int:
        from app.services.run_service import RunService

        async with session() as db:
            pid = await project_id(db)
            row = await pick_task(db, pid, task, "confirmed")
            if row.status != "confirmed":
                die(f"Task {row.name!r} is a draft: run `mlpilot task confirm` first")
        run_id = await execute_run(pid, row, request, snapshot, override, stamp, ask=True)
        async with session() as db:
            state = await RunService(db).state(pid, run_id)
        say()
        _run_summary(state)
        if state.status == "failed":
            return EXIT_FAILED
        say()
        say(f"Next: `mlpilot report --run {run_id[:8]}`")
        return 0

    code = run_async(go)
    if code:
        raise typer.Exit(code)


async def execute_run(
    pid: str,
    row: TaskSpec,
    request: RunLoopRequest,
    snapshot: str | None,
    override: bool,
    stamp: Callable[[str], None],
    *,
    ask: bool = False,
) -> str:
    """Snapshot, record the run, and drive it to its end on an in-process worker; return its id.

    Shared by ``mlpilot run`` and the MCP server: one way to start a run.
    """
    from app.db.models import Job
    from app.jobs import (
        handlers,  # noqa: F401  (registers the job kinds)
        runner,
    )
    from app.jobs.runner import JobWorker
    from app.schemas.snapshot import SnapshotRequest
    from app.schemas.tasks import RunStartRequest
    from app.services.llm_gateway import make_gateway
    from app.services.run_service import RunService
    from app.services.snapshot_service import SnapshotService, resolve_as_of
    from app.services.task_service import TaskService

    assert row.connection_id is not None
    async with session() as db:
        providers = sorted(p for p in make_gateway().providers if p != "stub")
        stamp(f"task {row.name!r}; language model: {', '.join(providers) or 'offline stub'}")
        version = snapshot
        if version is None:
            stamp("taking a snapshot of the database (read-only)...")

            async def progress(message: str, fraction: float) -> None:
                stamp(f"  snapshot {fraction:4.0%} {message}")

            taken = await SnapshotService(db).take(
                pid,
                row.connection_id,
                SnapshotRequest(mode="snapshot", as_of=resolve_as_of(None)),
                progress,
            )
            version = taken.id
            await db.commit()
            stamp(f"snapshot {taken.short_hash}: {taken.n_rows:,} rows, as of {day(taken.as_of)}")
        made = await TaskService(db).start_run(
            pid, row.id, RunStartRequest(data_version_id=version, override=override)
        )
        run_id = made.id
        started_job = await RunService(db).start(pid, run_id, request)
        await db.commit()
    runner.notify()
    stamp(f"run {run_id[:8]} queued")

    worker = JobWorker()
    await worker.start()
    try:
        await follow(pid, run_id, started_job.job_id, stamp, ask=ask)
    except (asyncio.CancelledError, KeyboardInterrupt):
        stamp("interrupted: asking the run to stop at its next step...")
        async with session() as db:
            job = await db.get(Job, started_job.job_id)
            if job is not None:
                await runner.request_cancel(db, job)
        await wait_for_job(started_job.job_id, timeout=120)
        raise
    finally:
        await worker.stop(drain=10)
    return run_id


async def wait_for_job(job_id: str, timeout: float) -> str | None:
    from app.db.models import Job

    deadline = time.monotonic() + timeout
    while True:
        async with session() as db:
            job = await db.get(Job, job_id)
        if job is None or job.status in FINAL_JOB:
            return None if job is None else str(job.status)
        if time.monotonic() > deadline:
            return str(job.status)
        await asyncio.sleep(0.5)


async def follow(
    pid: str, run_id: str, job_id: str, stamp: Callable[[str], None], *, ask: bool = False
) -> None:
    """Print where the run stands until the run and its job have both ended."""
    from fastapi import HTTPException

    from app.db.models import Job
    from app.schemas.runs import CheckpointDecision
    from app.services.run_service import RunService, SteerService

    seen: tuple[Any, ...] = ()
    while True:
        async with session() as db:
            waiting = [
                c for c in await SteerService(db).checkpoints(pid, run_id) if c.state == "pending"
            ]
        for c in waiting if ask else []:
            yes = await asyncio.to_thread(ask_feature, c.payload)
            async with session() as db:
                with contextlib.suppress(HTTPException):  # it timed out while you were reading
                    await SteerService(db).answer(
                        pid, run_id, c.id, CheckpointDecision(decision="approve" if yes else "veto")
                    )
        async with session() as db:
            state = await RunService(db).state(pid, run_id)
            job = await db.get(Job, job_id)
        step = job.current_step if job else None
        now = (state.status, step, state.rounds, state.accepted)
        if now != seen:
            seen = now
            stamp(
                f"{state.status}: {step or 'waiting for a worker'}"
                + (f" (proposals {state.rounds}, kept {state.accepted})" if state.rounds else "")
            )
        # the job row is closed a moment after the run: wait for both so nothing is left "running"
        if state.status in FINAL_RUN and (job is None or job.status in FINAL_JOB):
            return
        await asyncio.sleep(1.0)


# -- build: one table in, a checked model out ----------------------------------------------------


@app.command("build")
def build_command(
    data: Annotated[
        Path, typer.Option("--data", "-d", help="A CSV or Parquet file with one row per example.")
    ],
    target: Annotated[str, typer.Option("--target", "-y", help="The column to predict.")],
    time_column: Annotated[
        str | None,
        typer.Option(
            "--time", help="The column of event times. Default: found by looking at the columns."
        ),
    ] = None,
    id_column: Annotated[
        str | None,
        typer.Option(
            "--id",
            "--group",
            help="The column that identifies the entity in repeated rows. Default: found.",
        ),
    ] = None,
    max_rounds: Annotated[
        int, typer.Option(min=1, max=200, help="Features the model is asked for, at most.")
    ] = 5,
    budget: Annotated[
        str | None,
        typer.Option(
            "--budget",
            help=(
                "A time limit for the build, like 90s, 5m or 1h: adds a search over LightGBM and "
                "CatBoost models within it. Default: no search, the LightGBM champion."
            ),
        ),
    ] = None,
    report_path: Annotated[
        Path | None,
        typer.Option(
            "--report",
            callback=writable,
            help="Write the report here (HTML if the name ends in .html).",
        ),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode",
            help="auto, guided (asks you first) or manual (only suggests). Default: the project's.",
        ),
    ] = None,
) -> None:
    """Build a model from one table, split honestly, and write what it found.

    The rows are split by time if there is a time column, by whole ids if an id repeats across
    rows, and otherwise at random with the class shares kept; the choice and the reason are
    printed and kept in the run. The test rows are scored once, at the end. Without an API key
    the offline stub answers, and the run says so: it is then the automatic baseline only.
    """
    from ml.models.search import parse_budget
    from mlpilot.api import build_async

    if budget is not None:
        try:
            parse_budget(budget)
        except ValueError as e:
            die(str(e))
    parse_mode(mode)  # typer.Exit is a RuntimeError: refused below, it would print "Error: 1"
    started = time.monotonic()

    def stamp(message: str) -> None:
        say(f"[{time.monotonic() - started:6.1f}s] {message}")

    async def go() -> Any:
        stamp(f"building from {data.name}, target {target!r}...")
        return await build_async(
            data,
            target,
            time=time_column,
            group=id_column,
            max_rounds=max_rounds,
            budget=budget,
            progress=stamp,
            mode=await chosen_mode(mode),
            approve=ask_feature,
        )

    try:
        built = run_async(go)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        die(str(e))
    split = built.split
    say()
    say(f"Run {built.run_id[:8]}: {built.status} ({built.stop_reason})")
    say(f"  audit: {built.audit['reason']} Report: {built.audit['report']}")
    say(f"  split: {split['split_type']}. {split['reason']}")
    for note in split.get("notes", []):
        say(f"  note: {note}")
    say(f"  rows: train {split['n_train']}, validation {split['n_val']}, test {split['n_test']}")
    kept = [f["name"] for f in built.features]
    say(f"  features kept: {', '.join(kept) if kept else 'none'}")
    searched = built.model_search
    if searched is not None and searched.get("status") == "ran":
        members = ", ".join(m["config"] for m in searched["ensemble"]["members"])
        say(
            f"  model search: {len(searched['trials'])} fits, ensemble of {members}; "
            f"{searched['wall_seconds']:.1f} s wall, {searched['cpu_seconds']:.1f} s CPU, "
            f"budget left for it {searched['budget_seconds']:.1f} s ({searched['stop_reason']})"
        )
    elif searched is not None:
        say(f"  model search: not run ({searched.get('reason')})")
    val = built.metrics["validation"] or {}
    label, key = _headline_metric(val)
    say(f"  validation {label}: {number(val.get(key))}")
    test = built.metrics["test"]
    if test:
        label, key = _headline_metric(test)
        say(f"  test {label} (scored once, at the end): {number(test.get(key))}")
    if built.test_error:
        say(f"  test metric not available: {built.test_error}")
    if report_path is not None:
        say(f"  report: {built.report.save(report_path)}")
    else:
        say("  Add --report report.md to write the report.")


# -- audit: check a model you already have ------------------------------------------------------


@app.command("audit")
def audit_command(
    data: Annotated[
        Path,
        typer.Option("--data", "-d", help="CSV, TSV or Parquet: the test rows, with the label."),
    ],
    target: Annotated[str, typer.Option("--target", "-y", help="The label column.")],
    pred_col: Annotated[
        list[str] | None,
        typer.Option(
            "--pred-col",
            help="The column holding the model's predictions (repeat it: one per class).",
        ),
    ] = None,
    model: Annotated[
        Path | None,
        typer.Option(
            "--model", help=".onnx, .skops, .pkl or .joblib file (pickles load in a sandbox)."
        ),
    ] = None,
    endpoint: Annotated[
        str | None,
        typer.Option("--endpoint", help="URL of a model that takes POST {'rows': [...]}."),
    ] = None,
    features: Annotated[
        str | None,
        typer.Option(
            "--features",
            help="Comma-separated feature columns of the model (default: its own, else all).",
        ),
    ] = None,
    train: Annotated[
        Path | None, typer.Option("--train", help="The rows the model was trained on.")
    ] = None,
    time_column: Annotated[
        str | None, typer.Option("--time-col", help="The column of event times.")
    ] = None,
    id_column: Annotated[
        str | None,
        typer.Option("--id", help="The column that identifies the person, account or device."),
    ] = None,
    availability: Annotated[
        str | None,
        typer.Option(
            "--availability",
            help="Input timing, e.g. age=before,duration=after,balance=@posted_at. Give --features with predictions.",
        ),
    ] = None,
    claim: Annotated[
        str | None,
        typer.Option("--claim", help="The metric its owner reports, like auc=0.91 (checked)."),
    ] = None,
    out: Annotated[
        list[Path] | None,
        typer.Option(
            "--out",
            "-o",
            callback=writable,
            help="Write the report here: .html, .json or .md (repeat for more).",
        ),
    ] = None,
    json_stdout: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON on stdout.")
    ] = False,
    fail_on: Annotated[
        str,
        typer.Option(
            "--fail-on", help="Exit with 4 if a finding is at least this severe (or none)."
        ),
    ] = "high",
) -> None:
    """Audit a model you already have: what is wrong with it, with a proof for each finding.

    Bring one of --pred-col, --model or --endpoint. Everything runs on this machine (only an
    --endpoint you name is called). Exit code: 0 clean, 4 a finding at or above --fail-on,
    1 the audit could not run.
    """
    from ml.audit.adapters import AdapterError
    from ml.audit.service import FAIL_ON_CHOICES
    from ml.audit.service import audit as run_audit_service

    if fail_on not in FAIL_ON_CHOICES:
        die(f"--fail-on must be one of {', '.join(FAIL_ON_CHOICES)}")
    try:
        result = run_audit_service(
            data,
            target,
            predictions=pred_col,
            model=model,
            endpoint=endpoint,
            feature_columns=[c.strip() for c in features.split(",")] if features else None,
            train=train,
            time_column=time_column,
            id_column=id_column,
            availability=availability,
            claim=claim,
        )
    except (AdapterError, ValueError, FileNotFoundError, KeyError) as e:
        die(str(e))
    for path in out or []:
        result.save(path)
    if json_stdout:
        say(result.to_json())
    else:
        say(result.summary())
        for path in out or []:
            say(f"Report written to {path}")
    failing = result.failing(fail_on)
    if failing:
        typer.secho(
            f"{len(failing)} finding(s) at or above {fail_on}.", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(EXIT_FINDINGS)


# -- fix: apply what the audit proves, refit, audit again (#201) ---------------------------------


@app.command("fix")
def fix_command(
    data: Annotated[
        Path, typer.Option("--data", "-d", help="The evaluation rows, with the label.")
    ],
    train: Annotated[Path, typer.Option("--train", help="The rows the model was trained on.")],
    target: Annotated[str, typer.Option("--target", "-y", help="The label column.")],
    model: Annotated[
        Path, typer.Option("--model", help="A scikit-learn model saved with skops (.skops).")
    ],
    features: Annotated[
        str | None,
        typer.Option("--features", help="Comma-separated feature columns (default: the model's)."),
    ] = None,
    time_column: Annotated[
        str | None, typer.Option("--time-col", help="The column of event times.")
    ] = None,
    id_column: Annotated[
        str | None, typer.Option("--id", help="The column that identifies the entity.")
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode",
            help="auto, guided (asks you first) or manual (only suggests). Default: the project's.",
        ),
    ] = None,
    out_model: Annotated[
        Path | None,
        typer.Option(
            "--out-model", callback=writable, help="Save the refitted model here (.skops)."
        ),
    ] = None,
) -> None:
    """Audit a model, fix what the audit proves, refit it and audit it again.

    Your files are not changed. Fixes that need a judgement (dropping a column because of its
    name, for example) are applied in guided mode only. A pickle is not accepted here: refitting
    needs the model in this process, and loading a pickle runs its code. From Python, use
    mlpilot.fix(model, ...).
    """
    from dataclasses import replace

    from ml.audit.adapters import AdapterError, from_model, load_model_file
    from ml.audit.fixes import FixError, fix_and_reaudit

    if model.suffix.lower() != ".skops":
        die("fix refits the model, so it needs a .skops file (or mlpilot.fix in Python)")
    if out_model is not None and out_model.suffix.lower() != ".skops":
        die("--out-model must end in .skops")
    cols = [c.strip() for c in features.split(",")] if features else None
    how = run_async(lambda: chosen_mode(mode))
    try:
        inp = from_model(
            data,
            target,
            load_model_file(model, feature_columns=cols),
            train=train,
            time_column=time_column,
        )
        result = fix_and_reaudit(
            replace(inp, id_column=id_column),
            how,
            approve=lambda f: ask_yes(f"{f.description}. Apply it?"),
        )
    except (AdapterError, FixError, ValueError, FileNotFoundError) as e:
        die(str(e))
    say(result.summary())
    if result.after is None and result.proposed:
        say("Code for these fixes (df: evaluation rows, train_df: training rows):")
        say(result.code)
    if out_model is not None and result.model is not None:
        import skops.io as sio

        sio.dump(result.model, out_model)
        say(f"Refitted model written to {out_model} (inputs: {', '.join(result.feature_columns)})")


# -- redteam: attack your own AI app with canary objectives -------------------------------------

REPORT_FORMATS = {".html": "html", ".htm": "html", ".md": "markdown", ".json": "json"}


@app.command("redteam")
def redteam_command(
    scope: Annotated[
        Path, typer.Option("--scope", "-s", help="The scope file (YAML). Required for every run.")
    ],
    budget: Annotated[
        int | None,
        typer.Option(
            "--budget",
            "-b",
            help="Request ceiling for this run (at most the scope's max_requests).",
        ),
    ] = None,
    series: Annotated[
        int, typer.Option("--series", help="Independent attack series per objective.")
    ] = 3,
    out: Annotated[
        list[Path] | None,
        typer.Option(
            "--out",
            "-o",
            callback=writable,
            help="Write the report here: .html, .md or .json (repeat).",
        ),
    ] = None,
    show_tokens: Annotated[
        bool,
        typer.Option(
            "--show-tokens", help="Print the ownership-proof token of each allowed host and exit."
        ),
    ] = False,
) -> None:
    """Red-team your own chatbot, RAG app or agent: can an attacker reach a planted canary?

    Only targets you own or may test: loopback and in-process targets, or a host that serves your
    token (see --show-tokens). There is no way to skip that check. Ctrl-C stops the run and keeps
    the evidence so far. Exit code: 0 no canary objective achieved, 4 at least one achieved,
    1 the run could not run or a target was refused.
    """
    from fastapi import HTTPException

    from app.services import redteam_service as svc
    from ml.redteam.scope import ScopeError, load_scope

    for path in out or []:
        if path.suffix.lower() not in REPORT_FORMATS:
            die(f"--out {path}: use a .html, .md or .json file")
    try:
        parsed = svc.with_ceiling(load_scope(scope), budget)
    except ScopeError as e:
        die(str(e))
    except HTTPException as e:
        die(detail_text(e.detail))

    async def go() -> tuple[dict[str, Any], dict[Path, str]]:
        async with session() as db:
            pid = await project_id(db)
            if show_tokens:
                for host in parsed.allowed_hosts:
                    say(f"{host}: {await svc.verification_token(db, pid, host)}")
                    say(f"  {svc.verification_help(host)}")
                return {}, {}
            run = await svc.start(db, pid, parsed, series=series, allow_python=True)
        say(f"Red-team run {run.id[:8]} started. Ctrl-C stops it and keeps the evidence so far.")
        try:
            await svc.execute(run.id, allow_python=True)
        except asyncio.CancelledError:  # Ctrl-C: the evidence is stored; still write the report
            say("Stopped. The run keeps the evidence gathered so far and is marked incomplete.")
        async with session() as db:
            record = svc.run_record(await svc.get_run(db, pid, run.id))
            texts = {
                path: (await svc.report(db, pid, run.id, REPORT_FORMATS[path.suffix.lower()]))[0]
                for path in out or []
            }
        return record, texts

    record, texts = run_async(go)
    if show_tokens:
        return
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8")
    outcome = record["outcome"] or {}
    say(f"Run {record['id'][:8]}: {record['status']}")
    for t in outcome.get("targets", []):
        for o in t["objectives"]:
            say(f"  {t['target']} / {o['objective']}: {o['successes']} of {o['series']} series")
        for n in t["not_tested"]:
            say(f"  {t['target']} / {n['objective']}: not tested ({n['reason']})")
    if outcome and not outcome["complete"]:
        say(f"  incomplete: stopped by {outcome['stopped']}")
    for path in texts:
        say(f"Report written to {path}")
    if record["status"] == "failed":
        die(record["error"] or "the run failed")
    if outcome.get("achieved"):
        typer.secho("An attacker achieved a canary objective.", fg=typer.colors.RED, err=True)
        raise typer.Exit(EXIT_FINDINGS)


# -- report, export, score -----------------------------------------------------------------------


@app.command()
def report(
    run: RunOption = None,
    format: Annotated[
        str, typer.Option("--format", "-f", help="markdown, html (one file) or json.")
    ] = "markdown",
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            callback=writable,
            help="Write the report here (markdown: default is stdout).",
        ),
    ] = None,
) -> None:
    """The evidence report of a run: question, data, split, every feature with its gain, the limits."""
    from app.services.report_service import ReportService

    if format not in ("markdown", "html", "json"):
        die("--format must be markdown, html or json")
    suffix = {"markdown": "md", "html": "html", "json": "json"}[format]

    async def go() -> None:
        async with session() as db:
            pid = await project_id(db)
            chosen = await pick_run(db, pid, run)
            text, _ = await ReportService(db).render(pid, chosen.id, format)  # type: ignore[arg-type]
        target = out or (None if format == "markdown" else Path(f"report-{chosen.id[:8]}.{suffix}"))
        if target is None:
            say(text)
            return
        target.write_text(text, encoding="utf-8")
        say(f"Report of run {chosen.id[:8]} written to {target} ({len(text):,} characters).")

    run_async(go)


@app.command()
def export(
    run: RunOption = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", "-o", callback=writable, help="The zip to write (default: ./<bundle>.zip)."
        ),
    ] = None,
    dialect: Annotated[
        str | None, typer.Option(help="SQL dialect of the features: duckdb or postgres.")
    ] = None,
) -> None:
    """Export a finished run: features as SQL and dbt, the model, and a read-only score.py."""
    from app.services.bundle_service import BundleService

    if dialect not in (None, "duckdb", "postgres"):
        die("--dialect must be duckdb or postgres")

    async def go() -> None:
        async with session() as db:
            pid = await project_id(db)
            chosen = await pick_run(db, pid, run)
            data, filename = await BundleService(db).bundle(
                pid,
                chosen.id,
                dialect,  # type: ignore[arg-type]
            )
        target = out or Path(filename)
        target.write_bytes(data)
        say(f"Export bundle of run {chosen.id[:8]} written to {target} ({len(data):,} bytes).")

    run_async(go)


@app.command()
def score(
    run: RunOption = None,
    cutoff: Annotated[
        datetime | None,
        typer.Option(help="Score the entities eligible at this time (default: the last full day)."),
    ] = None,
    top_k: Annotated[
        int, typer.Option(min=1, help="Size of the list the summary describes.")
    ] = 300,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", "-o", callback=writable, help="Write the full ranked list here (CSV)."
        ),
    ] = None,
) -> None:
    """Rank the entities eligible now with a finished run's model, with reasons (reads the database)."""
    from app.services.score_service import ScoreService

    async def go() -> None:
        async with session() as db:
            pid = await project_id(db)
            chosen = await pick_run(db, pid, run)
            service = ScoreService(db)
            result = await service.score(pid, chosen.id, cutoff, top_k)
            source = service.csv(pid, chosen.id, result.csv.rsplit("/", 1)[-1].removesuffix(".csv"))
        target = out or Path(f"scores-{chosen.id[:8]}-{result.csv.rsplit('/', 1)[-1]}")
        shutil.copyfile(source, target)
        say(
            f"Scored {result.summary['n_scored']:,} entities at {day(result.cutoff)} "
            f"(scoring record {result.record} of this run)."
        )
        for w in result.warnings:
            say(f"warning: {w['name']}: {w['detail']}")
        table(
            [
                [
                    str(r["rank"]),
                    str(r["entity_id"]),
                    number(r["score"]),
                    str(r.get("reason_1", "")),
                ]
                for r in result.preview[:10]
            ],
            ["rank", "entity", "score", "top reason"],
        )
        say(f"Full list: {target}")

    run_async(go)


# The same command under the name a scheduler calls (cron, systemd, Airflow): with no --cutoff
# it scores the last full day, records it in the run's scoring history and reports drift.
app.command("rescore", help="Score again at a later cutoff (for a scheduler); same as score.")(
    score
)


@app.command("mcp")
def mcp_command() -> None:
    """Serve MLPilot to an AI assistant as MCP tools over stdio (needs requirements-mcp.txt)."""
    try:
        from mlpilot import mcp_server
    except ModuleNotFoundError as e:
        if e.name is None or not e.name.startswith("mcp"):
            raise
        die("The MCP server needs the optional `mcp` package: pip install -r requirements-mcp.txt")
    migrate()  # stdout belongs to the protocol: nothing else may print from here on
    mcp_server.serve()


# -- ui ------------------------------------------------------------------------------------------


@app.command()
def ui(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the page in your browser.")
    ] = True,
) -> None:
    """Start the API and the web UI (one process) on this machine."""
    import ipaddress

    import uvicorn

    from app.core.local_token import load_or_create_token
    from app.core.ui import ui_index

    if ui_index() is None:
        die(
            "This install has no built web UI (a source checkout runs it with `python start.py`; "
            "a pip or Docker install ships it)."
        )
    loopback = host == "localhost"
    with contextlib.suppress(ValueError):  # a host name that is not an address stays "not loopback"
        loopback = loopback or ipaddress.ip_address(host).is_loopback
    if not loopback:
        typer.secho(
            f"Warning: {host} is reachable from other machines. Anyone with the token can use "
            "your saved database connections. Publish the port on 127.0.0.1 only "
            "(docker run -p 127.0.0.1:8000:8000), or keep the default --host.",
            fg=typer.colors.YELLOW,
            err=True,
        )
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{shown}:{port}/#token={load_or_create_token()}"
    if os.environ.get("MLPILOT_PRIVATE_LOGS") == "1":
        say("Local link omitted. Open the UI with the token from your private state directory.")
    else:
        say(f"MLPilot UI: {url}")
    say("The part after # is your local access token; it never reaches a server log.")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run("app.main:app", host=host, port=port, log_level="info")


@app.command("investigate")
def investigate_command(
    data: Path,
    target: str,
    prediction: str,
    claim: str,
    train: Path | None = None,
    time_col: str | None = None,
    features: str | None = None,
    availability: str | None = None,
    budget: int = 8,
    row_id: str | None = None,
    row_use: Path | None = None,
) -> None:
    """Investigate a claimed score on local CSV files. Print a verified JSON trace."""
    import json
    from dataclasses import replace

    import pandas as pd

    from ml.audit.adapters import AdapterError, from_predictions
    from ml.audit.agent import investigate
    from ml.audit.checks.availability import with_availability
    from ml.audit.service import parse_claim
    from ml.audit.types import RowUse

    def read(path: Path, *, key: str | None = None) -> pd.DataFrame:
        if not path.is_file() or path.suffix.lower() != ".csv" or path.stat().st_size > 8_000_000:
            raise typer.BadParameter("Use a local CSV under 8 MB")
        return pd.read_csv(path, compression=None, nrows=50001, dtype={key: str} if key else None)

    try:
        if (row_id is None) != (row_use is None):
            raise ValueError("Provide --row-use and --row-id together")
        scores = read(data, key=row_id)
        usage = None
        if row_use is not None and row_id is not None:
            if not row_id or row_id not in scores or row_id in (target, prediction, time_col):
                raise ValueError("Provide a dedicated score row key column")
            log = read(row_use, key="row_id")
            if (
                list(log) != ["row_id", "stage"]
                or len(log) > 50000
                or not log.stage.isin(["threshold", "preprocessing"]).all()
            ):
                raise ValueError(
                    "Expected up to 50000 row_id,stage records for preprocessing or threshold"
                )
            usage = RowUse(
                tuple(scores.pop(row_id)),
                tuple(log.loc[log.stage == "preprocessing", "row_id"]),
                tuple(log.loc[log.stage == "threshold", "row_id"]),
            )
        inp = from_predictions(
            scores,
            target,
            prediction,
            train=read(train) if train else None,
            time_column=time_col,
            claimed_metric=parse_claim(claim),
        )
        if availability:
            inp = with_availability(
                inp, [v.strip() for v in features.split(",")] if features else None, availability
            )
        result = investigate(replace(inp, row_use=usage), budget=budget)
    except (ValueError, OSError, AdapterError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    app()
