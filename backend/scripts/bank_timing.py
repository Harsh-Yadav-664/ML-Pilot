"""Fixed historical comparison for the pre-call decision. See docs/prediction-time.md."""

from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.audit.service import audit

SHA = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"


def compare(archive: Path, output: Path) -> None:
    blob = archive.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Unexpected UCI archive. Verify its source and version.")
    with (
        zipfile.ZipFile(io.BytesIO(blob)) as outer,
        zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip"))) as inner,
        inner.open("bank-additional/bank-additional-full.csv") as f,
    ):
        df = pd.read_csv(f, sep=";")
    df["y"] = (df["y"] == "yes").astype(int)
    cut = 4 * len(df) // 5
    train, test = df.iloc[:cut], df.iloc[cut:]
    print(f"{len(train)} training rows and {len(test)} later evaluation rows")
    output.mkdir(parents=True, exist_ok=True)
    prior = ["age", "pdays", "previous"]
    rules = "age=before,pdays=before,previous=before,duration=after"
    for name, columns in [("historical", [*prior, "duration"]), ("pre-call", prior)]:
        # Reproduce the invalid historical setup only as a diagnostic control.
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[columns], train.y)
        p = model.predict_proba(test[columns])[:, 1]
        auc = float(roc_auc_score(test.y, p))
        rows = test[[*prior, "duration", "y"]].assign(score=p)
        result = audit(
            rows,
            "y",
            predictions="score",
            feature_columns=columns,
            claim={"roc_auc": auc},
            availability=rules,
            checks=["leakage.availability", "evaluation.claimed_metric"],
        )
        print(name, f"ROC AUC {auc:.6f}", result.verdict)
        result.save(output / f"{name}.html")
        result.save(output / f"{name}.json")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
