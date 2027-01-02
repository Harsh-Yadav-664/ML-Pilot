"""Regression tests for bugs found by attacking the SQL guard, sources, snapshots and profiling."""

from __future__ import annotations

import os
import sqlite3
import types
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import duckdb
import pandas as pd
import pg8000.native
import pytest

from app.services.connection_service import ConnectionService, _stats_cache_key
from ml.data import sql_guard
from ml.data.engine import TableRef
from ml.data.profiling.db_stats import profile_table
from ml.data.profiling.profiler import DataProfiler
from ml.data.schema_graph import build_schema_graph, type_kind
from ml.data.snapshot import create_snapshot, live_version
from ml.data.sources import ConnectionSpec, open_source
from ml.data.workspace import workspace_for
from ml.tasks.pit_guard import check

ALLOWED = {"orders", "main.orders", "public.orders"}
AS_OF = datetime(2024, 1, 5, 12, tzinfo=UTC)


def _sqlite(path: Path, script: str) -> Any:
    con = sqlite3.connect(path)
    con.executescript(script)
    con.close()
    return open_source(ConnectionSpec("sqlite", str(path)))


# -- SQL guard -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        (d, sql)
        for d in ("postgres", "duckdb", "mysql")
        for sql in (
            "WITH secret AS (SELECT * FROM secret) SELECT * FROM secret",
            "WITH a AS (SELECT * FROM secret), secret AS (SELECT 1 AS x) SELECT * FROM a",
            "WITH RECURSIVE secret AS (SELECT * FROM secret) SELECT * FROM secret",
            (
                "WITH RECURSIVE secret AS (SELECT a FROM secret UNION ALL SELECT a + 1 FROM secret "
                "WHERE a < 3) SELECT * FROM secret"
            ),
        )
    ]
    + [
        (d, "SELECT * FROM (WITH secret AS (SELECT 1 AS a) SELECT * FROM secret) AS x, secret")
        for d in sql_guard.DIALECTS
    ]
    + [("postgres", 'WITH "SECRET" AS (SELECT 1 AS a) SELECT * FROM secret')],
)
def test_a_cte_name_does_not_hide_a_real_table_outside_its_scope(dialect: str, sql: str) -> None:
    with pytest.raises(sql_guard.SqlRejected) as refused:
        sql_guard.guard(sql, dialect, allowed_tables=ALLOWED)
    assert refused.value.code == "table_not_allowed"


def test_a_cte_name_does_not_hide_a_system_table() -> None:
    with pytest.raises(sql_guard.SqlRejected) as refused:
        sql_guard.guard(
            "WITH pg_authid AS (SELECT * FROM pg_authid) SELECT * FROM pg_authid", "postgres"
        )
    assert refused.value.code == "denied_table"


@pytest.mark.parametrize("dialect", sql_guard.DIALECTS)
@pytest.mark.parametrize(
    "sql",
    [
        "WITH a AS (SELECT * FROM orders), b AS (SELECT * FROM a) SELECT * FROM b JOIN a ON 1 = 1",
        "WITH a AS (SELECT * FROM orders) SELECT * FROM a UNION ALL SELECT * FROM a",
        "WITH a AS (SELECT * FROM orders) SELECT (SELECT COUNT(*) FROM a) AS n FROM orders",
        (
            "WITH a AS (SELECT 1 AS x), b AS (WITH c AS (SELECT * FROM a) SELECT * FROM c, a) "
            "SELECT * FROM b"
        ),
        (
            "WITH RECURSIVE n AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM n WHERE x < 3) "
            "SELECT * FROM n, orders"
        ),
    ],
)
def test_ctes_in_scope_are_still_recognised(dialect: str, sql: str) -> None:
    assert sql_guard.guard(sql, dialect, allowed_tables=ALLOWED).tables <= {"orders"}


@pytest.mark.parametrize(
    "item", ["1 IN secret", "1 NOT IN main.secret", "1 IN 'secret'", '1 IN "secret"']
)
def test_sqlite_in_table_shorthand_is_checked_against_the_allowlist(item: str) -> None:
    with pytest.raises(sql_guard.SqlRejected) as refused:
        sql_guard.guard(f"SELECT {item} AS x FROM orders", "sqlite", allowed_tables=ALLOWED)
    assert refused.value.code == "table_not_allowed"
    ok = "WITH t AS (SELECT 1) SELECT 1 IN t, 1 IN orders, 1 IN (1, 2) FROM orders"
    assert sql_guard.guard(ok, "sqlite", allowed_tables=ALLOWED).tables == {"orders"}


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("postgres", "SELECT * FROM ts_stat('SELECT v FROM secret')"),
        ("postgres", "SELECT ts_rewrite(CAST('a' AS tsquery), 'SELECT t, s FROM secret')"),
        ("postgres", "SELECT * FROM crosstab('SELECT * FROM secret') AS c(a int, b int)"),
        (
            "duckdb",
            "SELECT * FROM json_execute_serialized_sql(json_serialize_sql('select * from secret'))",
        ),
        ("duckdb", "SELECT * FROM histogram_values(secret, a)"),
        ("duckdb", "SELECT * FROM histogram(secret, a)"),
        ("duckdb", "SELECT stats FROM pragma_storage_info('secret')"),
        ("duckdb", "SELECT * FROM duckdb_secrets()"),
    ],
)
def test_functions_that_read_tables_out_of_sight_are_refused(dialect: str, sql: str) -> None:
    with pytest.raises(sql_guard.SqlRejected) as refused:
        sql_guard.guard(sql, dialect, allowed_tables=ALLOWED)
    assert refused.value.code == "denied_function"


def test_the_duckdb_histogram_aggregate_is_still_allowed() -> None:
    sql_guard.guard("SELECT histogram(a) FROM orders", "duckdb", allowed_tables=ALLOWED)


def test_rows_to_arrow_keeps_columns_with_the_same_name_and_unsigned_integers() -> None:
    table = sql_guard.rows_to_arrow(["id", "id", "id_1"], [(1, 2, 3)])
    assert table.to_pylist() == [{"id": 1, "id_2": 2, "id_1": 3}]
    assert sql_guard.rows_to_arrow(["n"], [(2**64 - 1,), (None,)])["n"].to_pylist() == [
        2**64 - 1,
        None,
    ]
    assert sql_guard.rows_to_arrow(["n"], [(2**70,)])["n"].to_pylist() == [str(2**70)]


def test_mysql_sessions_read_timestamps_as_utc() -> None:
    sent: list[str] = []

    class Cursor:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None: ...

        def execute(self, sql: str) -> None:
            sent.append(sql)

    handle = types.SimpleNamespace(cursor=Cursor, rollback=lambda: None, close=lambda: None)
    source = types.SimpleNamespace(dialect="mysql", connect=lambda _t: handle)
    with sql_guard.read_only_session(source, 5):  # type: ignore[arg-type]
        pass
    assert "SET SESSION time_zone = '+00:00'" in sent
    assert sent[-1] == "START TRANSACTION READ ONLY"


# -- SQLite and DuckDB schemas ---------------------------------------------------------------


def test_sqlite_generated_columns_and_foreign_keys_in_another_case(tmp_path: Path) -> None:
    source = _sqlite(
        tmp_path / "a.db",
        """CREATE TABLE Customers (Id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, buyer INT REFERENCES customers(ID),
          payer INT REFERENCES CUSTOMERS, amount REAL,
          v REAL GENERATED ALWAYS AS (amount * 2) VIRTUAL,
          s REAL GENERATED ALWAYS AS (amount * 3) STORED);""",
    )
    graph = build_schema_graph(source)
    orders = next(t for t in graph.tables if t.key == "orders")
    assert [c.name for c in orders.columns] == ["id", "buyer", "payer", "amount", "v", "s"]
    assert {(e.from_columns[0], e.to_table, e.to_columns[0]) for e in graph.edges} == {
        ("buyer", "Customers", "Id"),
        ("payer", "Customers", "Id"),
    }
    assert graph.warnings == []


def test_nested_types_are_not_numbers() -> None:
    for name in (
        "INTEGER[]",
        "INTEGER[3]",
        "STRUCT(x INTEGER)",
        "MAP(INTEGER, INTEGER)",
        "ENUM('print', 'sad')",
        "INTERVAL",
        "interval",
        "point",
        "int4range",
        "daterange",
    ):
        assert type_kind(name) == "other", name
    assert type_kind("BIGINT UNSIGNED") == "integer"
    assert type_kind("timestamp with time zone") == "timestamp"


def test_duckdb_tables_with_nested_columns_and_infinity_can_be_profiled(tmp_path: Path) -> None:
    path = tmp_path / "a.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute(
            "CREATE TABLE t (a INT[], iv INTERVAL, s STRUCT(x INT), m MAP(INT, INT), "
            "e ENUM('print', 'sad'), x DOUBLE, y DOUBLE)"
        )
        con.execute(
            "INSERT INTO t VALUES ([1], INTERVAL 1 DAY, {'x': 1}, MAP {1: 2}, 'sad', 'inf', 1), "
            "(NULL, NULL, NULL, NULL, NULL, 1, 3)"
        )
    stats = profile_table(
        open_source(ConnectionSpec("duckdb", str(path))), TableRef("t", "main")
    ).columns
    by_name = {c.name: c for c in stats}
    assert by_name["a"].semantic_type == "other" and by_name["a"].non_null == 1
    assert by_name["x"].max == float("inf") and by_name["x"].stddev is None
    assert by_name["y"].stddev == pytest.approx(2**0.5)


def test_sqlite_infinity_can_be_profiled(tmp_path: Path) -> None:
    source = _sqlite(
        tmp_path / "a.db", "CREATE TABLE t (x REAL); INSERT INTO t VALUES (9e999), (1), (2);"
    )
    (column,) = profile_table(source, TableRef("t", "main")).columns
    assert column.max == float("inf") and column.p50 == 2 and column.stddev is None


# -- snapshots -------------------------------------------------------------------------------


@pytest.mark.parametrize("declared", ["TEXT", "DATETIME"])
def test_sqlite_snapshot_compares_times_as_times(tmp_path: Path, declared: str) -> None:
    source = _sqlite(
        tmp_path / "a.db",
        f"""CREATE TABLE ev (id INT, created_at {declared});
        INSERT INTO ev VALUES (1, '2024-01-05T08:00:00'), (2, '2024-01-05 11:59:59.9'),
          (3, '2024-01-05T13:00:00'), (4, '2024-01-05 13:30:00+02:00'), (5, '2024-01-04'),
          (6, '01/02/2099'), (7, 1999999999), (8, NULL), (9, '2024-01-05T12:00:00Z');""",
    )
    graph = build_schema_graph(source)
    workspace = workspace_for("p", tmp_path)
    snap = create_snapshot(source, graph, workspace, as_of=AS_OF)
    ref = workspace.snapshot_tables(snap.id)["ev"]
    kept = workspace.source.execute(f"SELECT id FROM {ref.sql()} ORDER BY id")
    assert [r[0] for r in kept] == [1, 2, 4, 5, 9]
    record = snap.description.tables["ev"]
    assert record.null_time_rows == 3  # not a time, a bare number, and NULL
    assert record.max_event_time == "2024-01-05 12:00:00"
    live = live_version(source, graph, as_of=AS_OF).description.tables["ev"]
    assert (live.rows, live.null_time_rows, live.max_event_time) == (5, 3, "2024-01-05 12:00:00")


# -- data frames -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        pd.array([1, None], "Int64"),
        pd.array([None, None], "Int64"),
        pd.array([True, None], "boolean"),
        [[1], [1]],
        [{"a": 1}, None],
    ],
)
def test_profiler_handles_nullable_and_nested_columns(values: Any) -> None:
    frame = pd.DataFrame({"a": values, "b": [1, 1]})
    result = DataProfiler().profile(frame, "a")
    assert result.column_stats["a"]["count"] == int(frame["a"].count())
    assert result.column_stats["a"]["dtype"] == str(frame["a"].dtype)
    assert result.duplicate_rows == int(frame["a"].map(repr).duplicated().sum())


# -- saved connections -----------------------------------------------------------------------


async def test_testing_a_damaged_sqlite_file_reports_a_failure(tmp_path: Path) -> None:
    path = tmp_path / "bad.db"
    path.write_bytes(b"SQLite format 3\x00" + b"\x07" * 4096)
    conn = types.SimpleNamespace(
        id="c", name="bad", dialect="sqlite", database=str(path), host=None, port=None,
        username=None, secret_ref=None, ssl=None, writeback=False,
    )  # fmt: skip

    async def flush() -> None: ...

    service = ConnectionService(types.SimpleNamespace(flush=flush))  # type: ignore[arg-type]
    result = await service.test(conn)  # type: ignore[arg-type]
    assert not result.ok and result.error_code and result.message


def test_statistics_cache_key_sees_changes_in_the_sqlite_wal(tmp_path: Path) -> None:
    path = tmp_path / "wal.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("CREATE TABLE t (a INT)")
    con.commit()
    conn = types.SimpleNamespace(dialect="sqlite", database=str(path))
    before = _stats_cache_key(conn, None)  # type: ignore[arg-type]
    assert _stats_cache_key(conn, None) == before  # type: ignore[arg-type]
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    assert _stats_cache_key(conn, None) != before  # type: ignore[arg-type]
    con.close()


# -- Postgres (skipped without a test server) -------------------------------------------------

PG = {k: os.environ.get(f"MLPILOT_TEST_PG_{k}", "") for k in ("HOST", "USER", "PASSWORD", "DB")}
SCHEMA = "pgbugpass"  # a legal schema name that LIKE 'pg_%' also matches
READER = "mlpilot_bugpass_reader"


@pytest.fixture
def pg_spec() -> Iterator[ConnectionSpec]:
    if not PG["HOST"]:
        pytest.skip("no Postgres test server")
    port = int(os.environ.get("MLPILOT_TEST_PG_PORT", "5432"))
    con = pg8000.native.Connection(
        PG["USER"], host=PG["HOST"], port=port, database=PG["DB"], password=PG["PASSWORD"]
    )
    cleanup = (
        f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE",
        f"DROP ROLE IF EXISTS {READER}",
    )
    for sql in (
        *cleanup,
        f"CREATE SCHEMA {SCHEMA}",
        f"CREATE TABLE {SCHEMA}.t (id int PRIMARY KEY, j json, p point, iv interval, a int[])",
        (
            f"INSERT INTO {SCHEMA}.t VALUES (1, '{{}}', '(1,2)', '1 day', '{{1}}'), "
            "(2, NULL, NULL, NULL, NULL)"
        ),
        f"CREATE ROLE {READER} LOGIN PASSWORD 'reader-pw'",
        f"GRANT USAGE ON SCHEMA {SCHEMA} TO {READER}",
        f"GRANT SELECT, UPDATE (j) ON {SCHEMA}.t TO {READER}",
    ):
        con.run(sql)
    try:
        yield ConnectionSpec(
            "postgres", PG["DB"], host=PG["HOST"], port=port, username=READER, password="reader-pw"
        )
    finally:
        for sql in cleanup:
            con.run(sql)
        con.close()


def test_postgres_schema_named_pg_something_and_types_without_equality(
    pg_spec: ConnectionSpec,
) -> None:
    source = open_source(pg_spec)
    table = TableRef("t", SCHEMA)
    assert table in source.list_tables()
    stats = {c.name: c for c in profile_table(source, table).columns}
    assert {n: c.distinct for n, c in stats.items()} == {"id": 2, "j": 1, "p": 1, "iv": 1, "a": 1}
    two = source.query(f"SELECT x.id, y.id FROM {SCHEMA}.t x JOIN {SCHEMA}.t y ON x.id < y.id",
                       limit=5, timeout_s=5)  # fmt: skip
    assert two.to_pylist() == [{"id": 1, "id_1": 2}]


def test_postgres_column_level_write_grant_is_reported(pg_spec: ConnectionSpec) -> None:
    rights = open_source(pg_spec).privileges()
    assert rights.can_write and "the role can write to 1 table(s)" in rights.notes


def test_tables_of_one_name_in_main_and_public_are_both_kept(tmp_path: Path) -> None:
    path = tmp_path / "two.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, a INTEGER)")
        con.execute("CREATE SCHEMA public")
        con.execute("CREATE TABLE public.orders (id INTEGER PRIMARY KEY, b INTEGER)")
        con.execute("CREATE TABLE public.only_here (id INTEGER)")
    source = open_source(ConnectionSpec("duckdb", str(path)))
    graph = build_schema_graph(source)
    found = {t.key: [c.name for c in t.columns] for t in graph.tables}
    assert found == {"orders": ["id", "a"], "public.orders": ["id", "b"], "only_here": ["id"]}
    # a feature query names tables without their schema, so it may not pick one of the two
    query = "SELECT l.entity_id, l.cutoff_time, count(*) AS n FROM __labels AS l JOIN {} AS o ON o.id = l.entity_id GROUP BY 1, 2"
    for name in ("orders", "public.orders"):
        assert "ambiguous_table" in [
            r.code for r in check(query.format(name), graph, "duckdb").reasons
        ]
