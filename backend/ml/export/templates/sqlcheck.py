"""The SQL guard rules of MLPilot, as far as this bundle needs them: one SELECT, nothing else.

A vendored copy of the rules in MLPilot's ml/data/sql_guard.py (layer 1: single statement, parsed
with sqlglot, a query only, no data or schema changes anywhere inside it, no file or session
functions, no system tables holding secrets). tests/unit/test_export_sqlcheck.py runs the same
hostile matrix against it and fails if the copied rules drift. score.py also opens its
connection read-only; this check is the second layer and refuses before anything is sent.
"""

from __future__ import annotations

from typing import Any

import sqlglot
from sqlglot import exp

MAX_SQL_CHARS = 100_000_000  # the VALUES list of a validation set is long; the rules are not

# Functions with side effects, or that reach outside the database (files, other servers,
# sessions, settings). Matched on the bare name, lower case.
DENIED_FUNCTIONS = frozenset(
    {
        # Postgres
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "set_config",
        "nextval",
        "setval",
        "currval",
        "lastval",
        "pg_notify",
        "pg_stat_file",
        "pg_current_logfile",
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "query_to_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "table_to_xml",
        "table_to_xml_and_xmlschema",
        "schema_to_xml",
        "schema_to_xml_and_xmlschema",
        "database_to_xml",
        "database_to_xml_and_xmlschema",
        "txid_current",
        "pg_current_xact_id",
        "pg_export_snapshot",
        "pg_import_system_collations",
        "pg_switch_wal",
        "pg_promote",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_log_backend_memory_contexts",
        "make_lo",
        # MySQL
        "sleep",
        "benchmark",
        "load_file",
        "get_lock",
        "release_lock",
        "release_all_locks",
        "is_free_lock",
        "is_used_lock",
        "master_pos_wait",
        "source_pos_wait",
        "wait_for_executed_gtid_set",
        "wait_until_sql_thread_after_gtids",
        "sys_exec",
        "sys_eval",
        # SQLite
        "load_extension",
        "readfile",
        "writefile",
        "edit",
        "fts3_tokenizer",
        # DuckDB
        "glob",
        "getenv",
        "query",
        "query_table",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "parquet_kv_metadata",
        "parquet_file_metadata",
        "sniff_csv",
        "iceberg_scan",
        "delta_scan",
        "sqlite_scan",
        "postgres_scan",
        "postgres_query",
        "mysql_query",
        "install",
        "load",
    }
)
DENIED_PREFIXES = (
    "dblink",
    "lo_",
    "pg_read_",
    "pg_ls_",
    "pg_file",
    "pg_advisory",
    "pg_try_advisory",
    "pg_terminate",
    "pg_cancel",
    "pg_create_",
    "pg_drop_replication",
    "pg_replication_",
    "pg_logical_",
    "pg_backup",
    "pg_start_backup",
    "pg_stop_backup",
    "pg_wal_replay",
    "pg_stat_reset",
    "pg_log_",
    "read_",  # DuckDB file readers (read_csv, read_parquet, read_text, ...)
)
# Functions that run SQL given as text, or read a table named in an argument: layer 1 sees no
# table in the tree, so neither the allowlist nor the rules above would apply to what they read.
INDIRECT_READ_FUNCTIONS = frozenset(
    {
        # Postgres (core, tablefunc, xml2)
        "ts_stat",
        "ts_rewrite",
        "crosstab",
        "crosstab2",
        "crosstab3",
        "crosstab4",
        "crosstab_hash",
        "connectby",
        "xpath_table",
        "pg_stat_get_activity",
        # DuckDB
        "json_execute_serialized_sql",
        "pragma_storage_info",  # min and max of every column segment
        "duckdb_table_sample",
        "duckdb_secrets",
        "which_secret",
    }
)
# DuckDB: histogram(table, column) in FROM reads a table; histogram(x) is a plain aggregate.
INDIRECT_TABLE_FUNCTIONS = frozenset({"histogram", "histogram_values"})
# System tables that hold secrets or other sessions' work, refused even without an allowlist.
DENIED_TABLES = frozenset(
    {
        "pg_authid",
        "pg_shadow",
        "pg_user_mapping",
        "pg_user_mappings",
        "pg_largeobject",
        "pg_largeobject_metadata",
        "pg_stat_activity",
        "pg_hba_file_rules",
        "pg_ident_file_mappings",
        "pg_file_settings",
        "pg_subscription",
        "duckdb_secrets",
    }
)


def _classes(*names: str) -> tuple[type[exp.Expression], ...]:
    """The sqlglot classes of these names that exist in the installed version."""
    return tuple(getattr(exp, n) for n in names if isinstance(getattr(exp, n, None), type))


# Node types that may not appear anywhere in a query, with the rejection code for each.
# Checked before the statement type, so a data-modifying CTE is reported as what it is.
FORBIDDEN_NODES: list[tuple[tuple[type[exp.Expression], ...], str]] = [
    (_classes("Insert", "Update", "Delete", "Merge"), "dml"),
    (
        _classes(
            "Create",
            "Drop",
            "Alter",
            "TruncateTable",
            "Grant",
            "Revoke",
            "Comment",
            "Refresh",
            "Analyze",
            "LoadData",
            "Cache",
            "Uncache",
            "Install",
        ),
        "ddl",
    ),
    (_classes("Into"), "select_into"),
    (_classes("Lock"), "locking_clause"),
    (_classes("Copy"), "copy"),
    (_classes("Set", "SetItem"), "set"),
    (_classes("Transaction", "Commit", "Rollback"), "transaction_control"),
    (_classes("Command"), "command"),  # CALL, DO, EXPLAIN, PREPARE, LOCK, VACUUM, SHOW, ...
    (_classes("Pragma", "Attach", "Detach", "Use", "Kill", "Describe", "Show"), "not_a_select"),
]
REASONS = {
    "dml": "it changes data (also refused inside a CTE)",
    "ddl": "it changes the schema or permissions",
    "select_into": "SELECT ... INTO creates a table",
    "locking_clause": "it locks rows (FOR UPDATE / FOR SHARE)",
    "copy": "COPY reads or writes files and programs",
    "set": "it changes settings",
    "transaction_control": "it controls the transaction",
    "command": "it is a command, not a query",
    "not_a_select": "it is not a query",
}
ALLOWED_ROOTS = _classes("Select", "Union", "Intersect", "Except")


class SqlRefused(ValueError):
    """The statement is not a single read-only SELECT; ``code`` is the guard's code."""

    def __init__(self, code: str, reason: str) -> None:
        self.code = code
        super().__init__(f"{code}: {reason}")


def _first_line(e: Exception) -> str:
    return str(e).splitlines()[0][:200] if str(e) else type(e).__name__


def _function_name(func: exp.Func) -> str:
    if isinstance(func, exp.Anonymous):
        return str(func.name).lower()
    return func.sql_name().lower()


def _ident(identifier: exp.Expression | None, dialect: str) -> str:
    if not isinstance(identifier, exp.Identifier):
        return identifier.name.lower() if identifier is not None else ""
    # Postgres folds unquoted names to lower case and keeps quoted ones; SQLite and DuckDB
    # match names case-insensitively. Lower case is the common key for the allowlist.
    return str(identifier.this).lower()


def _is_cte(node: Any, identifier: Any, name: str, dialect: str) -> bool:
    """Does the unqualified table ``name`` at ``node`` mean a CTE that is in scope there?

    A CTE only hides a table of the same name inside its own query and in the CTEs after it:
    ``WITH t AS (SELECT * FROM t) SELECT * FROM t`` reads the real table ``t``.
    """
    exact = name
    if dialect == "postgres" and isinstance(identifier, exp.Identifier) and identifier.quoted:
        exact = str(identifier.this)  # "T" and t are different names there

    def named(cte: Any) -> bool:
        alias = cte.args["alias"].this
        if dialect == "postgres" and isinstance(alias, exp.Identifier) and alias.quoted:
            return str(alias.this) == exact
        return str(cte.alias_or_name).lower() == exact

    child: Any = node
    path: list[Any] = [node]
    while (parent := child.parent) is not None:
        if isinstance(parent, exp.With):
            own = next(i for i, cte in enumerate(parent.expressions) if cte is child)
            if dialect == "sqlite":  # every CTE of the clause is visible; a cycle is an error
                visible = list(parent.expressions)
            else:
                visible = list(parent.expressions[:own])
                body = child.this
                if (
                    parent.args.get("recursive")
                    and isinstance(body, exp.Union)
                    and any(step is body.expression for step in path)
                ):
                    visible.append(child)  # the recursive branch reads the CTE itself
            if any(named(cte) for cte in visible):
                return True
            child = parent.parent  # the query of this WITH: its clause is done
            path += [parent, child]
            continue
        for clause in parent.args.values():
            if isinstance(clause, exp.With) and any(named(cte) for cte in clause.expressions):
                return True
        path.append(parent)
        child = parent
    return False


def _table_names(tree: Any, dialect: str) -> set[str]:
    """Every table the query reads, as ``name`` or ``schema.name`` (CTE names excluded)."""
    names: set[str] = set()
    if dialect == "sqlite":  # ``x IN orders`` is short for ``x IN (SELECT * FROM orders)``
        for node in tree.find_all(exp.In):
            field = node.args.get("field")
            if isinstance(field, exp.Column | exp.Literal):
                schema = field.table.lower() if isinstance(field, exp.Column) else ""
                name = field.name.lower()
                if schema or not _is_cte(node, field.this, name, dialect):
                    names.add(f"{schema}.{name}" if schema else name)
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            continue  # a table function such as generate_series(...); functions are checked
        name = _ident(table.this, dialect)
        schema = _ident(table.args.get("db"), dialect)
        catalog = _ident(table.args.get("catalog"), dialect)
        if not schema and _is_cte(table, table.this, name, dialect):
            continue
        parts = [p for p in (catalog, schema, name) if p]
        names.add(".".join(parts))
    return names


def check(sql: str, dialect: str) -> exp.Query:
    if not sql.strip():
        raise SqlRefused("empty", "The query is empty")
    if len(sql) > MAX_SQL_CHARS:
        raise SqlRefused("too_long", f"The query is longer than {MAX_SQL_CHARS} characters")
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except sqlglot.errors.SqlglotError as e:
        raise SqlRefused("parse_error", f"Could not parse the query: {_first_line(e)}") from None
    if len(statements) != 1:
        raise SqlRefused(
            "multi_statement", f"Exactly one statement is allowed, got {len(statements)}"
        )
    tree = statements[0]
    for node in tree.walk():
        for classes, code in FORBIDDEN_NODES:
            if isinstance(node, classes):
                raise SqlRefused(
                    code,
                    f"Only read-only SELECT queries can run; {node.key.upper()}: {REASONS[code]}",
                )
    if not isinstance(tree, ALLOWED_ROOTS):
        raise SqlRefused("not_a_select", f"Only SELECT queries are allowed, got {tree.key.upper()}")
    for func in tree.find_all(exp.Func):
        name = _function_name(func)
        if name in DENIED_FUNCTIONS or name.startswith(DENIED_PREFIXES):
            raise SqlRefused("denied_function", f"The function {name}() is not allowed")
        if name in INDIRECT_READ_FUNCTIONS or (
            name in INDIRECT_TABLE_FUNCTIONS and isinstance(func.parent, exp.Table)
        ):
            raise SqlRefused(
                "denied_function", f"The function {name}() reads tables that cannot be checked"
            )
    names = _table_names(tree, dialect)
    for name in names:
        if name.rsplit(".", 1)[-1] in DENIED_TABLES:
            raise SqlRefused("denied_table", f"The system table {name} is not allowed")
    assert isinstance(tree, exp.Query)
    return tree
