"""Regression tests for bugs found by attacking the feature code and the table folds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from ml.data.schema_graph import Column, Edge, EdgeRef, SchemaGraph, Table
from ml.features.compile import compile
from ml.features.dfs import generate
from ml.features.engine import sample_entities
from ml.features.ir import NAME, FeatureIR, Predicate
from ml.features.safe_eval import InvalidFormula, evaluate_formula
from ml.features.table_baseline import build_table_baseline
from ml.tasks.pit_verify import run_feature
from ml.validation.splits import SplitError, TableSplitChoice, choose_table_split, make_table_folds

T = pd.Timestamp


# -- the formula evaluator -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("small * 200", [200.0, 40000.0]),
        ("small * 300", [300.0, 60000.0]),  # raised OverflowError, which ended the run
        ("small - 5", [-4.0, 195.0]),
        ("-small", [-1.0, -200.0]),
        ("wide * wide", [2.0**64, 1.0]),
        ("abs(lowest)", [2.0**63, 1.0]),
        ("flag + flag", [2.0, 0.0]),
    ],
)
def test_integer_columns_do_not_wrap_around(formula: str, expected: list[float]) -> None:
    df = pd.DataFrame(
        {
            "small": np.array([1, 200], dtype="uint8"),
            "wide": np.array([2**32, 1], dtype="int64"),
            "lowest": np.array([-(2**63), 1], dtype="int64"),
            "flag": [True, False],
        }
    )
    assert evaluate_formula(formula, df).tolist() == expected


def test_constants_do_not_wrap_around() -> None:
    df = pd.DataFrame({"a": [1]})
    formula = "1000000000000 * 10000000 * 1000000000000 * a"
    assert evaluate_formula(formula, df).tolist() == [1e31]


def test_arithmetic_on_text_never_repeats_or_joins_the_text() -> None:
    df = pd.DataFrame({"t": ["7", "8"], "word": ["a", "b"]}, dtype=object)
    assert evaluate_formula("t * 3", df).tolist() == [21.0, 24.0]  # was 777, 888
    assert evaluate_formula("t + t", df).tolist() == [14.0, 16.0]  # was 77, 88
    with pytest.raises(InvalidFormula):
        evaluate_formula("word * 1000000000000", df)  # was a request for 1 TB of memory


def test_a_missing_time_is_nan() -> None:
    df = pd.DataFrame({"d": [T("2024-01-02"), pd.NaT], "e": [T("2024-01-01")] * 2})
    for formula in ("d", "d - e", "abs(d)"):
        assert np.isnan(evaluate_formula(formula, df)[1]), formula


# -- baseline features -----------------------------------------------------------------------------


def _col(name: str, type_: str, hint: str) -> Column:
    return Column.model_validate({"name": name, "type": type_, "nullable": True, "hint": hint})


def _table(name: str, key: str, columns: list[Column], **kw: Any) -> Table:
    return Table(
        key=name,
        name=name,
        db_schema="main",
        row_count=1,
        primary_key=[key],
        columns=[_col(key, "BIGINT", "id"), *columns],
        **kw,
    )


def _edge(child: str, column: str, parent: str, key: str) -> Edge:
    return Edge(
        from_table=child,
        from_columns=[column],
        to_table=parent,
        to_columns=[key],
        source="declared",
        confidence=1.0,
        cardinality="1:N",
    )


def _graph(
    extra: list[Column] | None = None,
    entity: list[Column] | None = None,
    orders: str = "orders",
    second_key: bool = False,
) -> SchemaGraph:
    edges = [_edge(orders, "cid", "customers", "id"), _edge("items", "oid", orders, "oid")]
    if second_key:
        edges.append(_edge(orders, "gift_cid", "customers", "id"))
    columns = [
        _col("cid", "BIGINT", "id"),
        _col("gift_cid", "BIGINT", "id"),
        _col("ts", "TIMESTAMP", "time"),
        *(extra or []),
    ]
    return SchemaGraph(
        dialect="duckdb",
        tables=[
            _table("customers", "id", entity or [], is_static=True),
            _table(orders, "oid", columns, time_column="ts"),
            _table(
                "items",
                "iid",
                [_col("oid", "BIGINT", "id"), _col("kind", "VARCHAR", "text")],
                is_static=True,
            ),
        ],
        edges=edges,
    )


PAY = [_col("pay", "VARCHAR", "categorical")]


@pytest.mark.parametrize(
    ("graph", "options"),
    [
        (_graph(PAY), {"top_values": {("orders", "pay"): ["A+", "A-"]}}),
        (_graph(PAY), {"top_values": {("orders", "pay"): ["Card", "card"]}}),
        (_graph(PAY), {"top_values": {("orders", "pay"): ["Café", "日本", "中国"]}}),
        (_graph(second_key=True), {}),
        (_graph(orders="2024_orders"), {}),
        (_graph([_col("Unit Price", "DOUBLE", "numeric"), _col("unit_price", "DOUBLE", "numeric")]), {}),
        (_graph(entity=[_col("age_days", "BIGINT", "numeric")]), {"entity_created_at": "id"}),
    ],
    ids=["symbols", "case", "non-ascii", "two-foreign-keys", "digit", "columns", "age-days"],
)  # fmt: skip
def test_names_that_shorten_to_the_same_text_do_not_stop_the_baseline(
    graph: SchemaGraph, options: dict[str, Any]
) -> None:
    made = generate(graph, "customers", **options).candidates
    names = [c.name for c in made]
    assert len(set(names)) == len(names)
    assert all(NAME.match(n) for n in names)
    assert all(c.ir is None or c.ir.name == c.name for c in made)
    again = generate(graph, "customers", **options).candidates
    assert [(c.name, c.sql) for c in again] == [(c.name, c.sql) for c in made]


# -- compiled features -----------------------------------------------------------------------------


def _item_feature(agg: str, op: str, value: str | None) -> list[float | None]:
    graph = _graph()
    path = [
        EdgeRef.model_validate(e.model_dump(include=set(EdgeRef.model_fields))) for e in graph.edges
    ]
    ir = FeatureIR.model_validate(
        {
            "name": "f",
            "entity_table": "customers",
            "path": path,
            "source_table": "items",
            "agg": agg,
            "filter": [Predicate.model_validate({"column": "kind", "op": op, "value": value})],
        }
    )
    compile(ir, graph, "postgres")  # the guard accepts it there too
    orders = pd.DataFrame(
        {
            "oid": [1, 2, 3],
            "cid": [1, 1, 2],
            "gift_cid": [1, 1, 2],
            "ts": [T("2024-01-01"), T("2024-01-20"), T("2024-01-10")],
        }
    )
    tables = {
        "customers": pa.table({"id": [1, 2, 3]}),
        "orders": pa.Table.from_pandas(orders),
        "items": pa.table({"iid": [1, 2], "oid": [1, 1], "kind": ["x", "y"]}),
    }
    labels = pd.DataFrame({"entity_id": [1, 2, 3], "cutoff_time": [T("2024-02-01")] * 3})
    out = run_feature(compile(ir, graph), tables, labels, graph).sort_values("entity_id")
    return [None if pd.isna(v) else float(v) for v in out["value"]]


def test_share_counts_only_rows_of_the_source_table() -> None:
    # customer 1 has two items (one is x) and one order without items; 2 and 3 have no items
    assert _item_feature("share", "=", "x") == [0.5, None, None]
    assert _item_feature("share", "is_null", None) == [0.0, None, None]


def test_days_since_respects_the_filter_when_the_time_is_on_the_parent() -> None:
    # the last order with an x item is order 1 (31 days); order 2 is later but has no item
    assert _item_feature("days_since_last", "=", "x") == [31.0, None, None]


def test_sampling_entities_with_text_classes() -> None:
    labels = pd.DataFrame({"entity_id": range(100), "label": ["gold", "silver"] * 50})
    kept, sampling = sample_entities(labels, max_rows=20)
    assert len(kept) == 20
    assert sampling.sampled


# -- folds -----------------------------------------------------------------------------------------


def test_grouped_folds_with_fewer_ids_than_folds() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"gid": np.arange(300) % 5, "x": rng.normal(size=300), "y": rng.integers(0, 2, 300)}
    )
    choice = choose_table_split(df, "y", group="gid")
    _, task = build_table_baseline(df, "y", split_choice=choice)  # was a bare sklearn ValueError
    gid = df["gid"].to_numpy()
    assert task.split.folds
    for f in task.split.folds:
        assert not set(gid[f.train]) & set(gid[f.val])
        assert not (set(f.train) | set(f.val)) & set(task.split.test)


def test_grouped_folds_each_hold_both_classes() -> None:
    gid = np.arange(400) // 10
    y = np.isin(gid, [1, 5, 9, 20]).astype(int)
    df = pd.DataFrame({"gid": gid, "y": y})
    choice = TableSplitChoice(kind="grouped", group_column="gid", reason="")
    folds = make_table_folds(df, y, choice, np.arange(400), seed=42)
    assert all(len(set(y[part])) == 2 for fold in folds for part in fold)
    one_id = (gid == 1).astype(int)
    with pytest.raises(SplitError, match="both classes"):
        make_table_folds(df, one_id, choice, np.arange(400), seed=42)


def test_stratified_folds_each_hold_both_classes() -> None:
    y = np.zeros(200, dtype=int)
    y[[3, 90, 150]] = 1
    choice = TableSplitChoice(kind="stratified", reason="")
    folds = make_table_folds(pd.DataFrame({"y": y}), y, choice, np.arange(200), seed=42)
    assert len(folds) == 9
    assert all(len(set(y[part])) == 2 for fold in folds for part in fold)
    y[[3, 90]] = 0
    with pytest.raises(SplitError, match="single row"):
        make_table_folds(pd.DataFrame({"y": y}), y, choice, np.arange(200), seed=42)
