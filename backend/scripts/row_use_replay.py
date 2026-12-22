"""Local row-use replay on two fixed public classification datasets."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.audit import AuditInput, ClaimedMetric
from ml.audit.agent import USAGE, investigate
from ml.audit.types import RowUse


def keys(rows: np.ndarray) -> tuple[str, ...]:
    return tuple(str(i) for i in rows)


def main() -> None:
    for loader, expected in [
        (load_iris, "6e592aace77bce225cd6af938de731a5798c8c30ee9cc5f1cd6abdea81e3bb25"),
        (load_breast_cancer, "54cbf95e148c6eed11e8b2ac1637b5f44a8053293412279de71c47b345e9eb50"),
    ]:
        x, y = loader(return_X_y=True)
        if hashlib.sha256(np.column_stack([x, y]).astype("<f8").tobytes()).hexdigest() != expected:
            raise ValueError("Unexpected dataset version")
        y = (y == 1).astype(int)
        train, other = train_test_split(
            np.arange(len(y)), train_size=0.4, stratify=y, random_state=269
        )
        val, holdout = train_test_split(other, test_size=0.5, stratify=y[other], random_state=269)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
            x[train], y[train]
        )
        validation_scores = model.predict_proba(x[val])[:, 1]
        cuts = np.linspace(0.1, 0.9, 41)
        threshold = max(cuts, key=lambda c: np.mean((validation_scores >= c) == y[val]))
        for name, rows in [("fit", train), ("selection", val), ("independent", holdout)]:
            scores = (
                validation_scores if name == "selection" else model.predict_proba(x[rows])[:, 1]
            )
            labels = (scores >= threshold).astype(int)
            accuracy = float(np.mean(labels == y[rows]))
            inp = AuditInput(
                data=pd.DataFrame(x[rows], columns=[f"x{i}" for i in range(x.shape[1])]).assign(
                    y=y[rows]
                ),
                target="y",
                predictions=pd.Series(labels),
                claimed_metric=ClaimedMetric(name="accuracy", value=accuracy),
            )
            for logged in (False, True):
                review = (
                    replace(inp, row_use=RowUse(keys(rows), keys(train), keys(val)))
                    if logged
                    else inp
                )
                report = investigate(review)
                stage = [
                    o["evidence"]["stage"]
                    for t in report["trace"]
                    if t["tool"] == USAGE
                    for o in t["observations"]
                    if o["status"] == "found"
                ]
                print(
                    json.dumps(
                        {
                            "task": loader.__name__,
                            "cohort": name,
                            "rows": len(rows),
                            "threshold": threshold,
                            "accuracy": accuracy,
                            "logged": logged,
                            "reused": stage,
                            "agent": report,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
