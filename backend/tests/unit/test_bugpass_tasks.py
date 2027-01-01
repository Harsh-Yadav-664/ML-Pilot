"""Regression tests for bugs found by attacking ml/tasks with small scripts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from ml.data.schema_graph import SchemaGraph, build_schema_graph
from ml.data.sources import ConnectionSpec, open_source
from ml.tasks.feasibility import check_feasibility
from ml.tasks.labels import run_on_source
from ml.tasks.pit_guard import check
from ml.tasks.spec import from_yaml, validate_against

AS_OF = datetime(2024, 7, 1, tzinfo=UTC)
SPEC = """
name: churn
entity: {table: customers, key: customer_id, created_at: signup_at}
target: {type: binary, expression: {table: orders, agg: count, compare: "= 0"}}
horizon: 30d
cutoffs: {start: 2024-01-01, end: 2024-06-01, every: 1 month}
split: {val_from: 2024-03-01, test_from: 2024-05-01}
"""


@pytest.fixture
def shop(tmp_path: Path) -> tuple[Any, SchemaGraph]:
    import duckdb

    path = tmp_path / "shop.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        """
        CREATE TABLE customers (customer_id BIGINT PRIMARY KEY, legacy_id BIGINT, signup_at TIMESTAMP,
                                plan VARCHAR);
        CREATE TABLE orders (order_id BIGINT PRIMARY KEY,
                             customer_id BIGINT REFERENCES customers(customer_id),
                             ordered_at TIMESTAMP, shipped_at TIMESTAMP);
        INSERT INTO customers VALUES (1, 901, '2024-02-10', 'a'), (2, 902, '2024-02-11', 'b');
        INSERT INTO orders VALUES (1, 1, '2024-03-05', '2024-03-06'), (2, 2, '2024-04-05', NULL);
        """
    )
    con.close()
    source = open_source(ConnectionSpec(dialect="duckdb", database=str(path)))
    return source, build_schema_graph(source)


def errors(graph: SchemaGraph, old: str = "", new: str = "") -> dict[str, str]:
    assert old in SPEC
    issues = validate_against(from_yaml(SPEC.replace(old, new) if old else SPEC), graph, AS_OF)
    return {i.path: i.message for i in issues if i.severity == "error"}


def test_the_base_spec_is_valid(shop: tuple[Any, SchemaGraph]) -> None:
    assert errors(shop[1]) == {}


def codes(graph: SchemaGraph, source: str) -> list[str]:
    sql = (
        "SELECT l.entity_id, l.cutoff_time, (SELECT count(*) FROM "
        + source
        + ") AS value FROM __labels l"
    )
    return [r.code for r in check(sql, graph).reasons]


def test_a_column_alias_list_cannot_put_the_bound_on_another_column(
    shop: tuple[Any, SchemaGraph],
) -> None:
    """``o.ordered_at`` here is really ``shipped_at``: orders from after the cutoff were counted."""
    got = codes(
        shop[1],
        "orders o(order_id, customer_id, shipped_at, ordered_at) "
        "WHERE o.customer_id = l.entity_id AND o.ordered_at < l.cutoff_time",
    )
    assert got == ["column_aliases"]
    swapped = (
        "SELECT l.entity_id, l.cutoff_time, 1 AS value FROM __labels l(cutoff_time, entity_id)"
    )
    assert [r.code for r in check(swapped, shop[1]).reasons] == ["column_aliases"]


@pytest.mark.parametrize(
    "source",
    [
        "orders o TABLESAMPLE 10% WHERE o.ordered_at < l.cutoff_time",
        "orders o WHERE o.ordered_at < l.cutoff_time USING SAMPLE 10%",
    ],
)
def test_sampling_is_not_deterministic(shop: tuple[Any, SchemaGraph], source: str) -> None:
    assert codes(shop[1], source) == ["nondeterministic"]


@pytest.mark.parametrize(
    "call", ["utc_timestamp()", "utc_date()", "utc_time()", "uniform(1, 9, 3)", "current_user"]
)
def test_other_names_of_the_clock_and_of_random_are_refused(
    shop: tuple[Any, SchemaGraph], call: str
) -> None:
    """sqlglot knows utc_timestamp() and writes it as CURRENT_TIMESTAMP in the checked query."""
    sql = f"SELECT l.entity_id, l.cutoff_time, {call} AS value FROM __labels l"
    result = check(sql, shop[1])
    assert [r.code for r in result.reasons] == ["nondeterministic"], result.sql


def test_a_window_that_starts_after_the_horizon_is_an_error(shop: tuple[Any, SchemaGraph]) -> None:
    """It was accepted, and every customer was labelled as churned (no row can be in the window)."""
    got = errors(
        shop[1],
        "target: {type: binary,",
        "target: {type: binary, window: {start: \":cutoff + interval '40 days'\"},",
    )
    assert "must end after it starts" in got["target.window"]


def test_an_entity_key_the_target_does_not_point_at_is_an_error(
    shop: tuple[Any, SchemaGraph],
) -> None:
    """orders.customer_id was compared with customers.legacy_id, so every count was 0."""
    got = errors(shop[1], "key: customer_id", "key: legacy_id")
    assert "cannot be matched" in got["entity.key"]


@pytest.mark.parametrize(
    ("old", "new", "path"),
    [
        ("horizon: 30d", "horizon: 99999999d", "horizon"),
        ("every: 1 month", "every: 99999999 months", "cutoffs.every"),
        ("every: 1 month", "every: 999999999999 weeks", "cutoffs.every"),
    ],
)
def test_a_huge_duration_is_an_issue_not_a_crash(
    shop: tuple[Any, SchemaGraph], old: str, new: str, path: str
) -> None:
    assert "longer than 100 years" in errors(shop[1], old, new)[path]


def test_cutoffs_without_any_eligible_entity_are_counted_as_zero(
    shop: tuple[Any, SchemaGraph],
) -> None:
    source, graph = shop
    spec = from_yaml(SPEC)
    run = run_on_source(spec, graph, source, AS_OF)
    assert [(c.cutoff.month, c.eligible, c.positives) for c in run.counts] == [
        (1, 0, 0),
        (2, 0, 0),
        (3, 2, 1),
        (4, 2, 1),
        (5, 2, 2),
        (6, 2, 2),
    ]
    report = check_feasibility(spec, run.counts)
    eligible = next(c for c in report.checks if c.code == "eligible_per_cutoff")
    assert eligible.numbers["min_eligible"] == 0
