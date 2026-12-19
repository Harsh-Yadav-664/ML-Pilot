"""Independent implementation of the scikit-learn feature selection example."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import train_test_split


def replay(pooled: bool) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    rng = np.random.RandomState(42)
    x = rng.standard_normal((200, 10000))
    y = rng.choice(2, 200)
    train, test = train_test_split(np.arange(len(x)), random_state=42)
    fit = np.arange(len(x)) if pooled else train
    features = SelectKBest(k=25).fit(x[fit], y[fit]).transform(x)
    model = HistGradientBoostingClassifier(random_state=1).fit(
        features[train], y[train]
    )
    pred = model.predict(features[test])
    frame = pd.DataFrame(features, columns=[f"x{i}" for i in range(25)]).assign(label=y)
    return (
        frame.iloc[train],
        frame.iloc[test].assign(pred=pred),
        float(np.mean(pred == y[test])),
    )


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    for pooled in [True, False]:
        train, test, score = replay(pooled)
        folder = out / ("pooled" if pooled else "corrected")
        folder.mkdir()
        train.to_csv(folder / "train.csv", index=False)
        test.to_csv(folder / "eval.csv", index=False)
        t = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlpilot",
                "audit",
                "--train",
                str(folder / "train.csv"),
                "--data",
                str(folder / "eval.csv"),
                "--target",
                "label",
                "--pred-col",
                "pred",
                "--claim",
                f"accuracy={score}",
                "--out",
                str(folder / "report.json"),
                "--fail-on",
                "none",
            ],
            check=True,
        )
        print(
            json.dumps(
                {
                    "case": folder.name,
                    "accuracy": score,
                    "cli_seconds": time.perf_counter() - t,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
