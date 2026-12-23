"""Reproduce a holdout audit on public aggregate Chicago ridership. Run from backend."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ml.audit.service import audit


def main(path: str) -> None:
    df = pd.read_csv(path, parse_dates=["service_date"]).set_index("service_date").sort_index()
    df = df.loc["2023-01-01":"2026-09-30"]
    if not df.index.equals(pd.date_range("2023-01-01", "2026-09-30")):
        raise ValueError(
            "Expected one observation per day from January 2023 through September 2026"
        )
    X = pd.get_dummies(df.index.dayofweek, dtype=float)
    X.index = df.index
    X.columns = [f"weekday_{i}" for i in X.columns]
    X["season"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    X["cosine"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    y = (df.total_rides > 1000000).astype(int)
    model = LogisticRegression().fit(X.loc[:"2024"], y.loc[:"2024"])

    def score(year: str) -> float:
        return float(roc_auc_score(y.loc[year], model.predict_proba(X.loc[year])[:, 1]))

    claim = score("2025")
    data = X.loc["2026"].copy()
    data["busy"] = y.loc["2026"]
    data["probability"] = model.predict_proba(X.loc["2026"])[:, 1]
    data["date"] = data.index.strftime("%Y-%m-%d")
    data.to_csv("ridership-holdout.csv", index=False)
    result = audit(
        "ridership-holdout.csv",
        "busy",
        predictions="probability",
        time_column="date",
        claim=f"auc={claim:.8f}",
    )
    print(len(data), claim, score("2026"))
    print([f.evidence for f in result.run.findings if f.check_id == "evaluation.claimed_metric"])
    Path("ridership-report.html").write_text(result.to_html(), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
