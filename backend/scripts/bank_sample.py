"""Generate the offline UCI bank demo from the same frozen model recipe as agent_replay."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def generate(source: Path, out: Path) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != (
        "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
    ):
        raise ValueError("Expected UCI bank-full.csv")
    raw = pd.read_csv(source, sep=";")
    raw.y = (raw.y == "yes").astype(int)
    cut = len(raw) * 4 // 5
    train, later = raw.iloc[:cut], raw.iloc[cut:]
    prior = ["age", "pdays", "previous"]
    variants = {}
    for name, columns in (("historical", [*prior, "duration"]), ("precall", prior)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[columns], train.y)
        score = np.round(model.predict_proba(later[columns])[:, 1], 10)
        sample = later[columns + ["y"]].assign(score=score)
        variants[name] = {
            "features": columns,
            "claim": f"auc={roc_auc_score(later.y, score):.8f}",
            "csv": sample.to_csv(index=False, lineterminator="\n"),
        }
    out.write_text(json.dumps(variants, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
