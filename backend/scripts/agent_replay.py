"""Paired historical UCI bank comparison using the #253 digest."""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.audit import AuditInput, ClaimedMetric, run_audit
from ml.audit.agent import CLAIM, TIMING, investigate
from ml.audit.checks.availability import with_availability


def main(path: Path) -> None:
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
    ):
        raise ValueError("Wrong Bank Marketing release")
    raw = pd.read_csv(path, sep=";")
    raw.y = (raw.y == "yes").astype(int)
    cut = len(raw) * 4 // 5
    train, test = raw.iloc[:cut], raw.iloc[cut:]
    for late in (False, True):
        features = ["age", "pdays", "previous"] + (["duration"] if late else [])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[features], train.y)
        p = model.predict_proba(test[features])[:, 1]
        auc = roc_auc_score(test.y, p)
        base = AuditInput(
            data=test[features + ["y"]].reset_index(drop=True),
            target="y",
            predictions=pd.Series(p),
            claimed_metric=ClaimedMetric(name="auc", value=auc),
        )
        for mode in ("blind", "declared", "inflated"):
            inp = (
                base
                if mode == "blind"
                else with_availability(
                    base,
                    features,
                    "age=before,pdays=before,previous=before" + (",duration=after" if late else ""),
                )
            )
            if mode == "inflated":
                inp = replace(inp, claimed_metric=ClaimedMetric(name="auc", value=0.99))
            start = perf_counter()
            fixed = run_audit(inp, [CLAIM, TIMING])
            elapsed = perf_counter() - start
            result = investigate(inp)
            print(
                json.dumps(
                    {
                        "duration": late,
                        "mode": mode,
                        "auc": auc,
                        "fixed_seconds": elapsed,
                        "fixed": [f.status for f in fixed.findings],
                        "agent": result,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
