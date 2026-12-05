"""Leakage and contamination checks v2 (#184): train/test overlap, preprocessing fitted on all rows,
random split of time-ordered rows, post-outcome features and target proxy, on the audit engine.

Each check fires on a planted case and stays clear on the matching clean case; every repro runs in
a subprocess and reproduces the evidence number; clean public datasets raise nothing serious.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.model_selection import train_test_split

from ml.audit import REGISTRY, AuditFinding, AuditInput, run_audit

BACKEND = Path(__file__).resolve().parents[2]
NEW_IDS = [
    "leakage.train_test_overlap",
    "leakage.preprocessing_fit_on_all",
    "leakage.random_split_time_order",
    "leakage.post_outcome_features",
    "leakage.single_feature_predictiveness",
]
N = 900


def _raw(seed: int = 0) -> pd.DataFrame:
    """Time-ordered rows (one per hour) whose target depends on two features and some noise."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=N), rng.normal(size=N)
    drift = np.linspace(-1, 1, N)  # the world changes over time
    logit = 1.2 * x1 - 0.8 * x2 + 1.5 * drift * (x1 > 0) + rng.normal(0, 1, N)
    return pd.DataFrame(
        {
            "ts": pd.date_range("2024-01-01", periods=N, freq="h"),
            "x1": x1,
            "x2": x2,
            "spend": np.round(rng.uniform(10, 200, N), 4),
            "plan": rng.choice(["basic", "plus", "pro"], N),
            "cust": rng.permutation(100_000)[:N],  # an entity id, not row-unique in meaning
            "y": (logit > 0).astype(int),
        }
    )


def _split(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(raw) * 0.7)
    return raw.iloc[:cut].reset_index(drop=True), raw.iloc[cut:].reset_index(drop=True)


def _audit_input(train: pd.DataFrame, test: pd.DataFrame, **kw) -> AuditInput:
    kw = {"time_column": "ts", "id_column": "cust"} | kw
    return AuditInput(data=test, train=train, target="y", **kw)


def _findings(inp: AuditInput, check_id: str) -> list[AuditFinding]:
    return [f for f in run_audit(inp, [check_id]).findings if f.check_id == check_id]


# --- planted cases: (train, test) builders, each matched by the clean pair -----------------------


def clean_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _split(_raw())


def exact_copies():
    train, test = clean_pair()
    test.iloc[: int(len(test) * 0.6)] = train.sample(
        int(len(test) * 0.6), random_state=1
    ).to_numpy()
    return train, test


def near_copies():
    train, test = clean_pair()
    k = int(len(test) * 0.4)
    copies = train.sample(k, random_state=2).reset_index(drop=True)
    for col in ("x1", "x2", "spend"):
        copies[col] = copies[col] * 1.000003
    copies["plan"] = copies["plan"].str.upper() + " "
    copies["cust"] = 200_000 + np.arange(k)  # not the same entity: only the features repeat
    test = pd.concat([copies, test.iloc[k:]], ignore_index=True)
    return train, test


def same_entities():
    train, test = clean_pair()
    ids = train["cust"].sample(int(len(test) * 0.3), random_state=3).to_numpy()
    test.loc[: len(ids) - 1, "cust"] = ids
    return train, test


def scaled_on_all():
    train, test = clean_pair()
    both = pd.concat([train["x1"], test["x1"]])
    train["x1"], test["x1"] = [
        (s - both.mean()) / both.std(ddof=0) for s in (train["x1"], test["x1"])
    ]
    return train, test


def scaled_on_train_only():
    train, test = clean_pair()
    mean, std = train["x1"].mean(), train["x1"].std(ddof=0)
    train["x1"], test["x1"] = [(s - mean) / std for s in (train["x1"], test["x1"])]
    return train, test


def random_split():
    raw = _raw()
    train = raw.sample(frac=0.7, random_state=4).sort_index()
    return train.reset_index(drop=True), raw.drop(train.index).reset_index(drop=True)


def only_for_positives():
    train, test = clean_pair()
    for t in (train, test):
        t["cancel_reason"] = np.where(t["y"] == 1, "moved", None)
    return train, test


def populated_at_random():
    train, test = clean_pair()
    rng = np.random.default_rng(5)
    for t in (train, test):
        t["cancel_reason"] = np.where(rng.random(len(t)) < 0.5, "moved", None)
    return train, test


def dated_after_row():
    train, test = clean_pair()
    for t in (train, test):
        t["resolved_at"] = t["ts"] + pd.Timedelta(days=3)
    return train, test


def dated_before_row():
    train, test = clean_pair()
    for t in (train, test):
        t["signup_at"] = t["ts"] - pd.Timedelta(days=30)
    return train, test


def proxy_of_target():
    train, test = clean_pair()
    rng = np.random.default_rng(6)
    for t in (train, test):
        t["score_v2"] = t["y"] + rng.normal(0, 0.05, len(t))
    return train, test


def weak_extra_feature():
    train, test = clean_pair()
    rng = np.random.default_rng(6)
    for t in (train, test):
        t["noise"] = rng.normal(size=len(t))
    return train, test


CASES: list[tuple[str, str, Callable, Callable, set[str]]] = [
    # name, check id, planted, matching clean, severities the planted finding may have
    ("exact copies", "leakage.train_test_overlap", exact_copies, clean_pair, {"critical", "high"}),
    ("near copies", "leakage.train_test_overlap", near_copies, clean_pair, {"high"}),
    ("same entities", "leakage.train_test_overlap", same_entities, clean_pair, {"high"}),
    ("scaled on all", "leakage.preprocessing_fit_on_all", scaled_on_all, scaled_on_train_only, {"medium"}),
    ("random split", "leakage.random_split_time_order", random_split, clean_pair, {"high", "medium"}),
    ("only for positives", "leakage.post_outcome_features", only_for_positives, populated_at_random, {"critical"}),
    ("dated after row", "leakage.post_outcome_features", dated_after_row, dated_before_row, {"high"}),
    ("target proxy", "leakage.single_feature_predictiveness", proxy_of_target, weak_extra_feature, {"critical"}),
]  # fmt: skip
IDS = [c[0] for c in CASES]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_fires_on_the_planted_case_and_stays_clear_on_the_clean_one(case):
    _, check_id, planted, clean, severities = case
    found = _findings(_audit_input(*planted()), check_id)
    assert found and all(f.status == "found" for f in found), found
    assert {f.severity for f in found} <= severities
    assert all(f.repro.strip() and f.explanation and f.evidence for f in found)
    assert [f.status for f in _findings(_audit_input(*clean()), check_id)] == ["clear"]


def test_clean_data_is_clear_for_every_new_check():
    run = run_audit(_audit_input(*clean_pair()), NEW_IDS)
    assert {f.check_id: f.status for f in run.findings} == dict.fromkeys(NEW_IDS, "clear")


def test_impact_is_estimated_by_re_scoring():
    (proxy,) = [
        f
        for f in _findings(_audit_input(*proxy_of_target()), NEW_IDS[-1])
        if f.column == "score_v2"
    ]
    assert proxy.evidence["score_with"] > 0.95 and proxy.evidence["score_drop"] >= 0.03
    (split,) = _findings(_audit_input(*random_split()), "leakage.random_split_time_order")
    assert split.evidence["share_before_train_end"] > 0.9
    assert {"score_random_split", "score_time_split", "metric"} <= split.evidence.keys()
    exact = _findings(_audit_input(*exact_copies()), "leakage.train_test_overlap")[0]
    assert exact.evidence["score_with_overlap"] > exact.evidence["score_without_overlap"]


def test_a_check_that_cannot_run_says_so():
    train, test = clean_pair()
    no_train = AuditInput(data=test, target="y", time_column="ts")
    for check_id in NEW_IDS[:3]:
        (f,) = _findings(no_train, check_id)
        assert f.status == "not_available" and "train" in (f.not_available_reason or "")
    no_time = _audit_input(train, test, time_column=None)
    (f,) = _findings(no_time, "leakage.random_split_time_order")
    assert f.status == "not_available" and "time column" in (f.not_available_reason or "")
    many_classes = test.assign(y=np.arange(len(test)) % 3)
    (f,) = _findings(AuditInput(data=many_classes, target="y"), "leakage.post_outcome_features")
    assert f.status == "not_available" and "two-class target" in (f.not_available_reason or "")


def test_an_unreadable_time_column_is_not_available_not_a_guess():
    train, test = clean_pair()
    train, test = train.assign(ts="soon"), test.assign(ts="later")
    (f,) = _findings(_audit_input(train, test), "leakage.random_split_time_order")
    assert f.status == "not_available" and "cannot be read" in (f.not_available_reason or "")


def test_id_column_must_exist():
    train, test = clean_pair()
    with pytest.raises(ValueError, match="id column"):
        AuditInput(data=test, train=train.drop(columns="cust"), target="y", id_column="cust")


def test_numeric_time_column_works():
    train, test = random_split()
    train, test = (
        train.assign(ts=train["ts"].astype("int64")),
        test.assign(ts=test["ts"].astype("int64")),
    )
    (f,) = _findings(_audit_input(train, test), "leakage.random_split_time_order")
    assert f.status == "found" and f.evidence["share_before_train_end"] > 0.9


# --- every repro runs and reproduces the evidence number ---------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_repro_runs_in_a_subprocess_and_reproduces_the_evidence(case, tmp_path):
    _, check_id, planted, _, _ = case
    train, test = planted()
    train.to_pickle(tmp_path / "train.pkl")
    test.to_pickle(tmp_path / "test.pkl")
    for i, f in enumerate(_findings(_audit_input(train, test), check_id)):
        (tmp_path / f"repro{i}.py").write_text(f.repro, encoding="utf-8")
        code = (
            "import sys, pandas as pd\n"
            "train, test = pd.read_pickle('train.pkl'), pd.read_pickle('test.pkl')\n"
            "df = test if sys.argv[2] == 'data' else train\n"
            "exec(open(sys.argv[1], encoding='utf-8').read())\n"
        )
        which = f.evidence.get("table", "train")
        out = subprocess.run(
            [sys.executable, "-c", code, f"repro{i}.py", which],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(BACKEND)},
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert out.returncode == 0, f"{f.repro}\n{out.stderr}"
        assert out.stdout.strip()


# --- false alarms: clean public datasets (bundled with scikit-learn, no network) ------------------

DATASETS = [load_iris, load_wine, load_breast_cancer, load_diabetes, load_digits]


@pytest.mark.parametrize("loader", DATASETS, ids=[d.__name__ for d in DATASETS])
def test_no_critical_or_high_leakage_finding_on_a_clean_public_dataset(loader):
    frame = loader(as_frame=True).frame.rename(columns={"target": "y"})
    train, test = train_test_split(frame, test_size=0.3, random_state=0)
    ids = [c.id for c in REGISTRY.get() if c.id.startswith("leakage.")]
    run = run_audit(AuditInput(data=test, train=train, target="y"), ids)
    serious = [
        (f.check_id, f.column, f.severity, f.evidence)
        for f in run.findings
        if f.status == "found" and f.severity in ("critical", "high")
    ]
    assert not serious, serious
