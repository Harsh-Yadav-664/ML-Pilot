"""Historical UCI Bike Sharing gate. The script never fits on post-ride totals."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ml.audit.repair_gate import locked_repair


def main(path: Path, apply: bool, history: bool) -> None:
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "0a65d7c94e1cc288c5c39a2deaf3317c6fd915ef799c13475a7d1f7e1a96272b"
    ):
        raise ValueError("Unexpected dataset")
    df = pd.read_csv(path)
    df["day"] = df.weekday.ne(df.weekday.shift()).cumsum()
    df["clock"] = df.index
    prior = {}
    if history:
        for feature in ("hum", "temp", "windspeed"):
            name = "prior_" + feature
            df[name] = df[feature].shift(24)
            prior[name] = "before"
        df = df.iloc[24:]
    month = 12 * df.yr + df.mnth

    def cohort(mask: pd.Series) -> pd.DataFrame:
        table = df.loc[mask].copy()
        return table.assign(busy=(table.cnt >= 200).astype(int)).drop(columns=["registered", "cnt"])

    result = locked_repair(
        cohort(month <= 12),
        cohort((month > 12) & (month <= 18)),
        lambda: cohort(month > 18),
        target="busy",
        time="clock",
        group="day",
        availability={
            "hr": "before",
            "workingday": "before",
            "holiday": "before",
            "weekday": "before",
            "mnth": "before",
            "casual": "after",
            **prior,
        },
        approve=("casual",) if apply else (),
        minimum_auc=0.7,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    main(args.path, args.approve, args.history)
