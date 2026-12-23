"""Offline audit benchmark. All corruption is confined to disposable fixtures."""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ml.audit.runner import run_audit
from ml.audit.types import AuditFinding, AuditInput, ClaimedMetric
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXPECTED = {
    "copy": "leakage.target_copy",
    "proxy": "leakage.single_feature_predictiveness",
    "future": "leakage.post_outcome_features",
    "random_time": "leakage.random_split_time_order",
    "duplicates": "leakage.train_test_overlap",
    "scaler": "leakage.preprocessing_fit_on_all",
    "threshold": "evaluation.metric_misuse",
    "slice": "slices.discovery",
    "encoder": "robustness.perturbation",
    "calibration": "robustness.calibration",
}
CHECKS = [
    *EXPECTED.values(),
    "leakage.name_tokens",
    "leakage.global_normalisation",
    "leakage.duplicate_rows",
    "leakage.id_column",
    "evaluation.claimed_metric",
    "robustness.drift",
]


class DigitModel:
    def __init__(self, train: pd.DataFrame, kind: str):
        self.kind = kind
        self.feature_columns = [
            c for c in train if c not in ("event", "entity", "cutoff")
        ]
        self.encoder = OneHotEncoder(
            handle_unknown="error" if kind == "encoder" else "ignore",
            sparse_output=False,
        ).fit(train[["channel"]])
        self.model = LogisticRegression(max_iter=500).fit(
            self.features(train), train.event
        )

    def features(self, x: pd.DataFrame) -> np.ndarray:
        numeric = x.filter(regex="^pixel|^event_history$|^signal$").fillna(0)
        if self.kind == "future":
            numeric = numeric.assign(recorded=x.recorded_at.notna().astype(float))
        return np.column_stack(
            [numeric, self.encoder.transform(x[["channel"]].fillna("a"))]
        )

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(self.features(x))[:, 1]
        if self.kind == "slice":
            p = np.where(x.channel == "a", 1 - p, p)
        if self.kind == "calibration":
            p = 0.45 + 0.1 * p
        return np.column_stack([1 - p, p])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


def case(kind: str, seed: int) -> AuditInput:
    if kind not in {*EXPECTED, "clean"}:
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    X, y = load_digits(return_X_y=True)
    order = rng.permutation(len(y))[:1600]
    df = pd.DataFrame(X[order, 12:24], columns=[f"pixel{i}" for i in range(12)])
    df["event"] = (y[order] >= 5).astype(int)
    if seed % 5 >= 2:
        # Known conditional probability on the same public covariates.
        z = (df.pixel1 - df.pixel9) / 6
        df["event"] = rng.binomial(1, 1 / (1 + np.exp(-z)))
    df["channel"] = rng.choice(list("abcd"), len(df))
    df["entity"] = np.arange(len(df)) // 4
    df["cutoff"] = pd.date_range("2020-01-01", periods=len(df), freq="h")
    # Simulated completed events before observation begins, independent of outcomes.
    df["event_history"] = rng.poisson(3, len(df)).astype(float)
    if kind in ("copy", "proxy"):
        df["signal"] = df.event ^ (
            rng.random(len(df)) < (0.04 if kind == "proxy" else 0)
        )
        df["signal"] = df.signal.astype(float)
    if kind == "future":
        df["recorded_at"] = (df.cutoff + pd.Timedelta(minutes=30)).where(df.event == 1)
    if kind == "random_time":
        df = df.iloc[(rng.permutation(400)[:, None] * 4 + np.arange(4)).ravel()]
    train, data = df.iloc[:1000].copy(), df.iloc[1000:].copy()
    if kind == "duplicates":
        train = pd.concat([train.iloc[:880], data.iloc[:120]])
    if kind == "scaler":
        scale = StandardScaler().fit(df[["pixel0"]])
        for part in (train, data):
            part["pixel0"] = scale.transform(part[["pixel0"]]).ravel()
    train = train.reset_index(drop=True)
    data = data.reset_index(drop=True)
    model = DigitModel(train, kind)
    p = model.predict_proba(data)[:, 1]
    # Simulate a submitted validation claim. Never use this threshold for prediction.
    score = accuracy_score(data.event, p >= 0.5)
    if kind == "threshold":
        score = max(
            accuracy_score(data.event, p >= c) for c in np.linspace(0.1, 0.9, 41)
        )
    return AuditInput(
        data=data,
        train=train,
        target="event",
        time_column="cutoff",
        id_column="entity",
        model=model,
        predictions=pd.Series(p),
        claimed_metric=ClaimedMetric(name="accuracy", value=score),
    )


def matches(kind: str, f: AuditFinding) -> bool:
    if f.status != "found":
        return False
    if kind == "clean":
        return f.severity in ("critical", "high")
    if f.check_id != EXPECTED[kind]:
        return False
    if kind == "encoder":
        return any(
            t["test"] == "unseen_category" and "failure" in t
            for t in f.evidence["tests"]
        )
    if kind == "threshold":
        return "best_threshold" in f.evidence
    column = {
        "copy": "signal",
        "proxy": "signal",
        "future": "recorded_at",
        "slice": "channel",
        "scaler": "pixel0",
    }.get(kind)
    return column is None or f.column == column


def evaluate(kind: str, seed: int) -> dict[str, Any]:
    inp = case(kind, seed)
    start = time.perf_counter()
    report = run_audit(inp, CHECKS, seed=seed)
    elapsed = time.perf_counter() - start
    return {
        "kind": kind,
        "seed": seed,
        "seconds": elapsed,
        "hit": any(matches(kind, f) for f in report.findings),
        "report": report.model_dump(mode="json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for kind in [*EXPECTED, "clean"]:
        count = (
            (5 if args.quick else 30) if kind == "clean" else (1 if args.quick else 6)
        )
        group = [evaluate(kind, i + 100) for i in range(count)]
        rows.extend(group)
        print(kind, sum(r["hit"] for r in group), "/", count, flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, allow_nan=False))
    print(
        "Median seconds", statistics.median(r["seconds"] for r in rows), "LLM cost $0"
    )

    if args.quick:
        hits = sum(r["hit"] for r in rows if r["kind"] != "clean")
        alarms = sum(r["hit"] for r in rows if r["kind"] == "clean")
        if hits < 9 or alarms > 2:
            raise SystemExit(f"Regression: {hits}/10 detected, {alarms}/5 alarms")


if __name__ == "__main__":
    main()
