"""Slice discovery (#187): planted slices are found first, noise is not, repros reproduce."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.audit import REGISTRY, AuditFinding, AuditInput, run_audit
from ml.audit.checks.slices import SensitiveGroups, SliceDiscovery, bh_adjust

REGIONS = ["north", "south", "east", "west"]


def _table(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "region": rng.choice(REGIONS, n),
            "plan": rng.choice(["basic", "plus", "pro"], n),
            "tenure": rng.integers(1, 72, n),
            "spend": np.round(rng.uniform(10, 200, n), 2),
            "noise": rng.normal(size=n),
            "label": rng.integers(0, 2, n),
        }
    )


def _wrong_labels(df: pd.DataFrame, p_wrong: np.ndarray, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed + 1000)
    flip = rng.random(len(df)) < p_wrong
    return pd.Series(np.where(flip, 1 - df["label"], df["label"]), index=df.index)


def _audit(df: pd.DataFrame, pred: pd.Series | pd.DataFrame, **kw) -> list[AuditFinding]:
    run = run_audit(AuditInput(data=df, target=kw.pop("target", "label"), predictions=pred, **kw))
    return [f for f in run.findings if f.check_id == "slices.discovery"]


def _planted(n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    df = _table(n, seed)
    p = np.where(df["region"] == "north", 0.40, 0.08)
    return df, _wrong_labels(df, p, seed)


def test_registered_with_the_audit_engine():
    ids = {c.id for c in REGISTRY.get()}
    assert {"slices.discovery", "slices.sensitive_groups"} <= ids


# --- acceptance: the planted slice is found first -------------------------------------------------


def test_planted_region_slice_is_found_first_with_a_pandas_repro():
    df, pred = _planted()
    found = _audit(df, pred)
    first = found[0]
    assert first.status == "found"
    assert first.evidence["filter"] == "(df['region'] == 'north')"
    assert first.column == "region"
    assert first.evidence["metric_in"] > 0.3 and first.evidence["metric_out"] < 0.12
    lo, hi = first.evidence["gap_ci"]
    assert 0 < lo < first.evidence["gap"] < hi  # supported: the interval excludes zero
    assert first.evidence["p_adjusted"] < 1e-6
    assert first.evidence["slices_tested"] > 20  # the correction counted the whole search
    assert first.severity in {"high", "medium"}
    assert "df['region'] == 'north'" in first.repro


def test_the_repro_runs_and_reproduces_the_numbers():
    df, pred = _planted()
    first = _audit(df, pred)[0]
    ns: dict = {"df": df, "pred": pred}
    exec(first.repro, ns)  # noqa: S102  (our own generated snippet, on test data)
    mask = ns["mask"]
    assert int(mask.sum()) == first.evidence["rows_in"]
    assert ns["loss"][mask].mean() == pytest.approx(first.evidence["metric_in"])
    assert ns["loss"][~mask].mean() == pytest.approx(first.evidence["metric_out"])
    assert (mask == (df["region"] == "north").to_numpy()).all()


def test_numeric_bin_filter_is_an_exact_pandas_expression():
    df = _table(3000, 3)
    p = np.where(df["spend"] < 60, 0.45, 0.08)
    found = _audit(df, _wrong_labels(df, p, 3))
    top = found[0]
    assert top.column == "spend"
    ns: dict = {"df": df, "pred": _wrong_labels(df, p, 3)}
    exec(top.repro, ns)  # noqa: S102
    assert int(ns["mask"].sum()) == top.evidence["rows_in"]
    assert top.evidence["rows_in"] / len(df) == pytest.approx(0.25, abs=0.05)


def test_a_pair_of_conditions_is_found_when_neither_alone_explains_it():
    df = _table(6000, 5)
    both = (df["region"] == "east") & (df["plan"] == "pro")
    pred = _wrong_labels(df, np.where(both, 0.9, 0.08), 5)
    found = _audit(df, pred)
    pairs = [f for f in found if len(f.evidence["columns"]) == 2]
    assert pairs and set(pairs[0].evidence["columns"]) == {"region", "plan"}
    assert pairs[0].column is None
    ns: dict = {"df": df, "pred": pred}
    exec(pairs[0].repro, ns)  # noqa: S102
    assert int(ns["mask"].sum()) == int(both.sum())


def test_regression_slice_is_found_with_absolute_error():
    rng = np.random.default_rng(7)
    df = _table(2000, 7)
    y = 10 + 0.5 * df["tenure"] + rng.normal(0, 1, len(df))
    sigma = np.where(df["region"] == "west", 5.0, 1.0)
    df["label"] = y
    pred = pd.Series(y + rng.normal(0, 1, len(df)) * sigma + 0.0, index=df.index)
    first = _audit(df, pred)[0]
    assert first.evidence["metric"] == "mean_absolute_error"
    assert first.evidence["filter"] == "(df['region'] == 'west')"
    ns: dict = {"df": df, "pred": pred}
    exec(first.repro, ns)  # noqa: S102
    assert ns["loss"][ns["mask"]].mean() == pytest.approx(first.evidence["metric_in"])


@pytest.mark.parametrize("kind", ["labels", "proba_series", "proba_frame"])
def test_all_prediction_shapes_give_the_same_slice(kind):
    df, wrong = _planted(2500, 2)
    if kind == "labels":
        pred: pd.Series | pd.DataFrame = wrong
    elif kind == "proba_series":
        pred = wrong.astype(float) * 0.8 + 0.1
    else:
        pred = pd.DataFrame({"0": 1 - wrong, "1": wrong.astype(float)}, index=df.index)
    first = _audit(df, pred)[0]
    assert first.evidence["filter"] == "(df['region'] == 'north')"
    ns: dict = {"df": df, "pred": pred}
    exec(first.repro, ns)  # noqa: S102
    assert ns["loss"][ns["mask"]].mean() == pytest.approx(first.evidence["metric_in"])


# --- acceptance: no planted slice, nothing passes the corrected threshold ------------------------


def test_no_slice_passes_the_corrected_threshold_in_at_least_95_percent_of_20_seeds_classification():
    clean = 0
    for seed in range(20):
        df = _table(1500, seed)
        pred = _wrong_labels(df, np.full(len(df), 0.15), seed)  # wrong 15% of the time, anywhere
        clean += _audit(df, pred)[0].status != "found"
    assert clean >= 19, f"false alarms in {20 - clean} of 20 seeds"


def test_no_slice_passes_the_corrected_threshold_in_at_least_95_percent_of_20_seeds_regression():
    clean = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        df = _table(1500, seed)
        df["label"] = rng.normal(size=len(df))
        pred = pd.Series(df["label"] + rng.standard_t(4, len(df)), index=df.index)  # heavy tails
        clean += _audit(df, pred)[0].status != "found"
    assert clean >= 19, f"false alarms in {20 - clean} of 20 seeds"


def test_a_clean_result_is_reported_as_clear():
    df = _table(1500, 1)
    (only,) = _audit(df, _wrong_labels(df, np.full(len(df), 0.15), 1))
    assert only.status == "clear"


# --- statistics ---------------------------------------------------------------------------------


def test_benjamini_hochberg_matches_the_textbook_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert bh_adjust(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert bh_adjust(np.array([0.9, 0.9])) == pytest.approx([0.9, 0.9])


def test_minimum_slice_size_is_enforced_and_configurable():
    df = _table(1500, 4)
    small = np.zeros(len(df), bool)
    small[:25] = True  # 25 rows, always wrong; the rest wrong 8%
    df["batch"] = np.where(small, "late", "ok")
    pred = _wrong_labels(df, np.where(small, 1.0, 0.08), 4)
    inp = AuditInput(data=df, target="label", predictions=pred)
    assert [f.status for f in SliceDiscovery().run(inp, 0)] == []  # min_rows 30: too small
    found = SliceDiscovery(min_rows=10).run(inp, 0)
    assert found and found[0].evidence["filter"] == "(df['batch'] == 'late')"
    assert all(f.evidence["rows_in"] >= 10 for f in found)


def test_a_slice_that_is_only_a_little_worse_is_not_reported_even_if_significant():
    df = _table(60000, 6)  # huge n: a 10% relative gap is significant but immaterial
    pred = _wrong_labels(df, np.where(df["region"] == "north", 0.165, 0.15), 6)
    assert SliceDiscovery().run(AuditInput(data=df, target="label", predictions=pred), 0) == []


# --- not available, never a guess ----------------------------------------------------------------


def test_without_predictions_the_runner_reports_not_available():
    run = run_audit(AuditInput(data=_table(100, 0), target="label"), ["slices.discovery"])
    (f,) = run.findings
    assert f.status == "not_available" and "predictions" in (f.not_available_reason or "")


def test_missing_values_or_foreign_predictions_are_not_available():
    df, pred = _planted(500)
    with_nan = pred.astype(float)
    with_nan.iloc[3] = np.nan
    assert _audit(df, with_nan)[0].status == "not_available"
    assert _audit(df, pd.Series(["a", "b"] * 250, index=df.index))[0].status == "not_available"


def test_too_little_data_is_not_available():
    df = _table(40, 0)
    (f,) = _audit(df, _wrong_labels(df, np.full(40, 0.3), 0))
    assert f.status == "not_available" and "30" in (f.not_available_reason or "")


# --- sensitive attributes ------------------------------------------------------------------------


def test_sensitive_groups_without_a_declaration_are_not_available():
    run = run_audit(
        AuditInput(data=_table(100, 0), target="label", predictions=pd.Series(0, index=range(100))),
        ["slices.sensitive_groups"],
    )
    (f,) = run.findings
    assert f.status == "not_available" and "sensitive" in (f.not_available_reason or "")


def test_undeclared_column_is_refused_when_the_input_is_built():
    with pytest.raises(ValueError, match="sensitive columns"):
        AuditInput(data=_table(10, 0), target="label", sensitive_columns=("age",))


def test_sensitive_table_lists_every_group_even_when_nothing_is_significant():
    df = _table(2000, 8)
    pred = _wrong_labels(df, np.full(len(df), 0.15), 8)
    (f,) = SensitiveGroups().run(
        AuditInput(data=df, target="label", predictions=pred, sensitive_columns=("region",)), 0
    )
    assert f.status == "found" and f.severity == "info"
    groups = f.evidence["groups"]
    assert sorted(g["filter"] for g in groups) == sorted(
        f"(df['region'] == {r!r})" for r in REGIONS
    )
    assert all("metric_in" in g and "gap_ci" in g and "p_adjusted" in g for g in groups)
    assert f.evidence["significantly_worse"] == 0
    ns: dict = {"df": df, "pred": pred}
    exec(f.repro, ns)  # noqa: S102


def test_sensitive_table_flags_a_significantly_worse_group_and_skips_tiny_ones():
    df, pred = _planted(3000, 9)
    df["sex"] = np.where(np.arange(len(df)) < 12, "x", np.where(np.arange(len(df)) % 2, "f", "m"))
    (f,) = SensitiveGroups().run(
        AuditInput(data=df, target="label", predictions=pred, sensitive_columns=("region", "sex")),
        0,
    )
    worse = [g for g in f.evidence["groups"] if g.get("significantly_worse")]
    assert [g["filter"] for g in worse] == ["(df['region'] == 'north')"]
    assert f.severity in {"high", "medium"}
    tiny = next(g for g in f.evidence["groups"] if g["filter"] == "(df['sex'] == 'x')")
    assert tiny["rows"] == 12 and "not assessed" in tiny["note"] and "metric_in" not in tiny


@pytest.mark.parametrize("persists", [True, False])
def test_later_confirmation_keeps_exploratory_findings(persists: bool):
    df = pd.DataFrame(
        {"channel": np.arange(1200) % 3, "when": np.arange(1200), "label": np.arange(1200) % 2}
    )
    wrong = (df.channel == 0) & ((df.when < 600) | persists)
    inp = AuditInput(
        data=df, target="label", predictions=df.label ^ wrong.astype(int), time_column="when"
    )
    top = SliceDiscovery().run(inp, 0)[0]
    assert top.status == "found" and top.evidence["screen_severity"] == "high"
    assert top.evidence["confirmation"]["confirmed"] is persists
    assert top.severity == ("high" if persists else "medium")
    assert top.evidence["confirmation"]["inside"] == 200


def test_repeated_entities_cannot_confirm_themselves():
    df = pd.DataFrame(
        {
            "entity": np.arange(800) % 400,
            "when": np.arange(800),
            "label": np.arange(800) % 2,
            "group": np.arange(800) % 4,
        }
    )
    inp = AuditInput(
        data=df,
        target="label",
        predictions=df.label ^ (df.group == 0).astype(int),
        time_column="when",
        id_column="entity",
    )
    top = SliceDiscovery().run(inp, 0)[0]
    assert top.severity == "medium" and not top.evidence["confirmation"]["confirmed"]
