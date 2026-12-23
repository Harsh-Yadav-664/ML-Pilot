"""Frozen external tasks for paired screening and escalation tests."""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
from ml.audit import AuditInput, run_audit
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def replay() -> None:
    for loader, digest in [
        (load_wine, "b6ff7c6847be41ee158bdf2267e98a97e1d240566564154aba1c0cc61f551fc3"),
        (
            load_breast_cancer,
            "54cbf95e148c6eed11e8b2ac1637b5f44a8053293412279de71c47b345e9eb50",
        ),
    ]:
        x, y = loader(return_X_y=True)
        if (
            hashlib.sha256(np.column_stack([x, y]).astype("<f8").tobytes()).hexdigest()
            != digest
        ):
            raise ValueError("Dataset changed")
        for seed in [*range(800, 805), *range(1600, 1605)]:
            rng = np.random.default_rng(seed)
            train, test = np.array_split(rng.permutation(len(y)), 2)
            model = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000)
            ).fit(x[train], y[train])
            pred = model.predict(x[test])
            df = pd.DataFrame(x[test], columns=[f"v{i}" for i in range(x.shape[1])])
            df["device"] = rng.integers(0, 2, len(test))
            df["label"] = y[test]
            for corrupt in [False, True]:
                scores = (pred + corrupt * df.device) % len(np.unique(y[train]))
                start = perf_counter()
                report = run_audit(
                    AuditInput(data=df, target="label", predictions=scores),
                    ["slices.discovery"],
                )
                found = [
                    f
                    for f in report.findings
                    if f.status == "found" and (not corrupt or f.column == "device")
                ]
                print(
                    json.dumps(
                        {
                            "task": loader.__name__,
                            "seed": seed,
                            "corrupt": corrupt,
                            "screen": any(
                                f.evidence["screen_severity"] == "high" for f in found
                            ),
                            "high": any(f.severity == "high" for f in found),
                            "found": bool(found),
                            "seconds": perf_counter() - start,
                            "hashes": report.data_hashes,
                        }
                    )
                )


if __name__ == "__main__":
    replay()
