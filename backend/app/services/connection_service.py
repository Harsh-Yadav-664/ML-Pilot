"""Saved connections: create, read, test and open them without ever exposing the password."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import datasets, secrets
from app.db.models.connection import Connection
from app.db.models.table_stats import TableStatsCache
from app.schemas.connection import (
    ConnectionCreate,
    ConnectionRead,
    ConnectionTestResult,
    ConnectionUpdate,
    MutableCheckRead,
    MutableCheckRequest,
    MutableColumnRead,
    TableStatsRead,
)
from ml.data.engine import EngineError, QueryTimeout, arrow_to_pandas
from ml.data.profiling.db_stats import StatsConfig, TableStats, profile_table
from ml.data.schema_graph import (
    OverrideError,
    SchemaGraph,
    SchemaOverrides,
    apply_overrides,
    build_schema_graph,
    merge_overrides,
    refine_hints,
    table_keys,
    validate_overrides,
)
from ml.data.sources import ConnectionFailure, ConnectionSpec, SourceWithChecks, open_source
from ml.data.sources.duckdb_file import is_duckdb_file
from ml.data.sources.sqlite import is_sqlite_file
from ml.data.workspace import workspace_for
from ml.tasks.mutable_columns import observe_mutable

logger = logging.getLogger(__name__)

SERVER_DIALECTS = ("postgres", "mysql")  # network databases; the others are files
FILE_CHECKS = {"sqlite": is_sqlite_file, "duckdb": is_duckdb_file}


def check_database_file(dialect: str, path: str) -> str:
    """The resolved path of a SQLite/DuckDB file, or HTTP 400 if it isn't a usable one.

    The file must exist and carry the right header, so this can't be used to open some other
    file, and it can't be one of MLPilot's own (a project's work.duckdb or a stored version).
    """
    resolved = Path(path).expanduser().resolve()
    for own in (datasets.PROJECTS_DIR, datasets.VERSIONS_DIR):
        if resolved.is_relative_to(Path(own).resolve()):
            raise HTTPException(400, "That file belongs to MLPilot itself and can't be connected")
    if not resolved.is_file() or not FILE_CHECKS[dialect](resolved):
        raise HTTPException(400, f"{path!r} is not a readable {dialect} database file")
    return str(resolved)


def to_read(conn: Connection) -> ConnectionRead:
    ssl = conn.ssl or {}
    return ConnectionRead(
        id=conn.id,
        project_id=conn.project_id,
        name=conn.name,
        dialect=conn.dialect,  # type: ignore[arg-type]
        host=conn.host,
        port=conn.port,
        database=conn.database or "",
        username=conn.username,
        secret=secrets.describe(conn.secret_ref),
        ssl_mode=ssl.get("mode"),
        ssl_root_cert=ssl.get("root_cert"),
        last_tested_at=conn.last_tested_at,
        can_write=conn.can_write,
        writeback=conn.writeback,
        created_at=conn.created_at,
    )


def _secret_ref(password: str | None, password_env: str | None) -> str | None:
    if password is not None and password_env is not None:
        raise HTTPException(400, "Give either password or password_env, not both")
    try:
        if password is not None:
            return secrets.store_secret(password)
        if password_env is not None:
            return secrets.env_ref(password_env)
    except secrets.SecretError as e:
        raise HTTPException(400, str(e)) from None
    return None


class ConnectionService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get(self, project_id: str, connection_id: str) -> Connection:
        conn = await self.db.get(Connection, connection_id)
        if conn is None or conn.project_id != project_id:
            raise HTTPException(404, "Connection not found")
        return conn

    async def list(self, project_id: str) -> list[Connection]:
        result = await self.db.execute(
            select(Connection)
            .where(Connection.project_id == project_id)
            .order_by(Connection.created_at, Connection.name)
        )
        return list(result.scalars())

    async def _require_unique_name(
        self, project_id: str, name: str, *, keep: str | None = None
    ) -> None:
        for other in await self.list(project_id):
            if other.name == name and other.id != keep:
                raise HTTPException(409, f"A connection named {name!r} already exists")

    async def create(self, project_id: str, data: ConnectionCreate) -> Connection:
        await self._require_unique_name(project_id, data.name)
        database = data.database
        if data.dialect in SERVER_DIALECTS:
            if not (data.host and data.username):
                raise HTTPException(400, f"A {data.dialect} connection needs host and username")
        else:
            database = check_database_file(data.dialect, database)
        if data.writeback and data.dialect != "postgres":
            raise HTTPException(400, "Write-back is only available for Postgres")
        ref = _secret_ref(
            data.password.get_secret_value() if data.password else None, data.password_env
        )
        conn = Connection(
            id=str(uuid.uuid4()),
            project_id=project_id,
            name=data.name,
            dialect=data.dialect,
            host=data.host,
            port=data.port,
            database=database,
            username=data.username,
            secret_ref=ref,
            ssl=_ssl_json(data.ssl_mode, data.ssl_root_cert)
            if data.dialect in SERVER_DIALECTS
            else None,
            writeback=data.writeback,
        )
        self.db.add(conn)
        await self.db.flush()
        await self.db.refresh(conn)
        logger.info("Saved %s connection %r (%s)", conn.dialect, conn.name, conn.id)
        return conn

    async def update(
        self, project_id: str, connection_id: str, data: ConnectionUpdate
    ) -> Connection:
        conn = await self.get(project_id, connection_id)
        if data.name is not None and data.name != conn.name:
            await self._require_unique_name(project_id, data.name, keep=conn.id)
            conn.name = data.name
        for field in ("host", "port", "username"):
            value = getattr(data, field)
            if value is not None:
                setattr(conn, field, value)
        if data.database is not None:
            conn.database = (
                data.database
                if conn.dialect in SERVER_DIALECTS
                else check_database_file(conn.dialect, data.database)
            )
        if data.password is not None or data.password_env is not None:
            conn.secret_ref = _secret_ref(
                data.password.get_secret_value() if data.password else None, data.password_env
            )
        if data.ssl_mode is not None or data.ssl_root_cert is not None:
            current = conn.ssl or {}
            conn.ssl = _ssl_json(
                data.ssl_mode or current.get("mode"), data.ssl_root_cert or current.get("root_cert")
            )
        conn.last_tested_at = None  # what was tested is no longer what is saved
        conn.can_write = None
        await self._drop_cached_stats(conn.id)  # the database it describes may be another one
        await self.db.flush()
        return conn

    async def delete(self, project_id: str, connection_id: str) -> None:
        conn = await self.get(project_id, connection_id)
        await self._drop_cached_stats(conn.id)
        await self.db.delete(conn)
        await self.db.flush()

    # -- using a connection ---------------------------------------------------------

    def spec(self, conn: Connection) -> ConnectionSpec:
        """The connection with its password resolved. HTTP 400 if the secret can't be read."""
        try:
            password = secrets.resolve_secret(conn.secret_ref)
        except secrets.SecretError as e:
            raise HTTPException(400, str(e)) from None
        ssl = conn.ssl or {}
        database = conn.database or ""
        if conn.dialect not in SERVER_DIALECTS:
            database = check_database_file(conn.dialect, database)
        return ConnectionSpec(
            dialect=conn.dialect,  # type: ignore[arg-type]
            database=database,
            host=conn.host,
            port=conn.port,
            username=conn.username,
            password=password,
            ssl_mode=ssl.get("mode") or "prefer",
            ssl_root_cert=ssl.get("root_cert"),
        )

    def source(self, conn: Connection) -> SourceWithChecks:
        if conn.writeback:
            raise HTTPException(
                400, "This is a write-back connection; reading uses a read-only connection"
            )
        return open_source(self.spec(conn))

    async def schema_graph(self, conn: Connection) -> SchemaGraph:
        """Tables, keys and time columns of the database, with the saved overrides applied."""
        overrides = SchemaOverrides.model_validate(conn.schema_overrides or {})
        graph = apply_overrides(await self._read_schema(conn), overrides)
        return refine_hints(graph, await self._cached_semantic_types(conn))

    async def update_schema_overrides(
        self, conn: Connection, patch: SchemaOverrides
    ) -> SchemaGraph:
        """Check ``patch`` against the live schema, save it, return the graph it produces."""
        merged = merge_overrides(conn.schema_overrides, patch)
        base = await self._read_schema(conn)
        try:
            validate_overrides(base, merged)
        except OverrideError as e:
            raise HTTPException(422, str(e)) from None
        conn.schema_overrides = merged.model_dump(mode="json")
        await self.db.flush()
        return apply_overrides(base, merged)

    async def mutable_check(self, conn: Connection, body: MutableCheckRequest) -> MutableCheckRead:
        """Compare two snapshots of the database for columns that change after their row exists
        (#139) and, unless told not to, save them as mutable in the schema overrides. A query
        that reads one then gets a point-in-time warning naming the column."""
        if body.older_version_id == body.newer_version_id:
            raise HTTPException(422, "Give two different snapshots: nothing changes between one")
        graph = await self.schema_graph(conn)
        workspace = workspace_for(conn.project_id, datasets.PROJECTS_DIR)

        def load(version_id: str) -> dict[str, object]:
            refs = workspace.snapshot_tables(version_id)
            return {
                key: arrow_to_pandas(workspace.source.read_table(ref)) for key, ref in refs.items()
            }

        try:
            older = await asyncio.to_thread(load, body.older_version_id)
            newer = await asyncio.to_thread(load, body.newer_version_id)
        except EngineError as e:
            raise HTTPException(422, str(e)) from None
        report = observe_mutable(older, newer, graph)  # type: ignore[arg-type]
        saved = False
        found = report.as_overrides()
        if body.save and found:
            stored = SchemaOverrides.model_validate(conn.schema_overrides or {})
            merged = dict(stored.mutable_columns or {})
            for t, cols in found.items():
                merged[t] = sorted({*merged.get(t, []), *cols})
            updated = stored.model_copy(update={"mutable_columns": merged})
            conn.schema_overrides = updated.model_dump(mode="json")
            await self.db.flush()
            saved = True
        return MutableCheckRead(
            mutable=[MutableColumnRead(**o.as_dict()) for o in report.mutable],  # type: ignore[arg-type]
            checked_tables=report.checked_tables,
            skipped=[f"{t}: {why}" for t, why in report.skipped],
            saved=saved,
            note=(
                "Only changes between these two snapshots are seen: a column that did not change "
                "in that time is not proven immutable."
            ),
        )

    async def _read_schema(self, conn: Connection) -> SchemaGraph:
        source = self.source(conn)
        try:
            return await asyncio.to_thread(build_schema_graph, source)
        except (ConnectionFailure, EngineError) as e:
            raise HTTPException(502, f"Could not read the schema: {e}") from None

    async def table_stats(
        self, conn: Connection, table: str, *, refresh: bool = False
    ) -> TableStatsRead:
        """Column statistics of one table, computed in the database and cached on the connection.

        ``refresh`` recomputes. A database file that changed (size or mtime) is recomputed on its
        own; a live Postgres database keeps its statistics until they are refreshed."""
        source = self.source(conn)
        key = _stats_cache_key(conn, source)
        row = (
            await self.db.execute(
                select(TableStatsCache).where(
                    TableStatsCache.connection_id == conn.id, TableStatsCache.table_key == table
                )
            )
        ).scalar_one_or_none()
        if row is not None and row.cache_key == key and not refresh:
            return TableStatsRead(
                stats=TableStats.model_validate(row.payload),
                computed_at=row.computed_at.replace(tzinfo=UTC),  # SQLite drops the zone
                cached=True,
            )

        def run() -> TableStats:
            keys = table_keys(source.list_tables(), source.dialect)
            refs = {key: ref for ref, key in keys.items()}
            if table not in refs:
                raise HTTPException(404, f"Table {table!r} not found")
            found = profile_table(source, refs[table], StatsConfig())
            return found.model_copy(update={"table": table})

        try:
            stats = await asyncio.to_thread(run)
        except (ConnectionFailure, EngineError) as e:
            raise HTTPException(502, f"Could not profile {table!r}: {e}") from None
        now = datetime.now(UTC)
        payload = stats.model_dump(mode="json")
        if row is None:
            self.db.add(
                TableStatsCache(
                    id=str(uuid.uuid4()),
                    connection_id=conn.id,
                    table_key=table,
                    cache_key=key,
                    payload=payload,
                    computed_at=now,
                )
            )
        else:
            row.cache_key, row.payload, row.computed_at = key, payload, now
        await self.db.flush()
        return TableStatsRead(stats=stats, computed_at=now, cached=False)

    async def _cached_semantic_types(self, conn: Connection) -> dict[str, dict[str, str]]:
        """Semantic types from the statistics computed so far (still valid for the database)."""
        key = _stats_cache_key(conn, self.source(conn))
        rows = (
            await self.db.execute(
                select(TableStatsCache).where(
                    TableStatsCache.connection_id == conn.id, TableStatsCache.cache_key == key
                )
            )
        ).scalars()
        return {
            r.table_key: {c["name"]: c["semantic_type"] for c in r.payload["columns"]} for r in rows
        }

    async def _drop_cached_stats(self, connection_id: str) -> None:
        await self.db.execute(
            delete(TableStatsCache).where(TableStatsCache.connection_id == connection_id)
        )

    async def test(self, conn: Connection) -> ConnectionTestResult:
        """Connect, read the server version and the role's privileges. Failures are reported
        in the result (``ok=False`` with a short code and message), never raised."""
        source = open_source(self.spec(conn))  # a write-back connection can be tested too

        def run() -> ConnectionTestResult:
            started = time.perf_counter()
            try:
                source.check()
                version = source.server_version()
                latency = round((time.perf_counter() - started) * 1000)
                privileges = source.privileges()
            except ConnectionFailure as e:
                return ConnectionTestResult(ok=False, error_code=e.code, message=e.message)
            except EngineError as e:  # it opened, but the first read failed (a damaged file)
                code = "timeout" if isinstance(e, QueryTimeout) else "other"
                return ConnectionTestResult(ok=False, error_code=code, message=str(e))
            return ConnectionTestResult(
                ok=True,
                server_version=version,
                latency_ms=latency,
                can_write=privileges.can_write,
                privilege_notes=privileges.notes,
            )

        result = await asyncio.to_thread(run)
        conn.last_tested_at = datetime.now(UTC)
        conn.can_write = result.can_write
        await self.db.flush()
        logger.info("Tested connection %r (%s): ok=%s", conn.name, conn.id, result.ok)
        return result


def _ssl_json(mode: str | None, root_cert: str | None) -> dict[str, str] | None:
    out = {k: v for k, v in (("mode", mode), ("root_cert", root_cert)) if v}
    return out or None


def _stats_cache_key(conn: Connection, source: SourceWithChecks) -> str:
    if conn.dialect in SERVER_DIALECTS:
        return "live"
    stat = Path(conn.database or "").stat()
    key = f"{stat.st_size}:{stat.st_mtime_ns}"
    # Committed changes wait in the write-ahead log; the main file only changes at a checkpoint.
    wal = Path(f"{conn.database}{'-wal' if conn.dialect == 'sqlite' else '.wal'}")
    if wal.is_file() and (log := wal.stat()).st_size:
        key += f":{log.st_size}:{log.st_mtime_ns}"
    return key
