"""Three documented leaks on three different public datasets (#193), each replayed twice: as it was
first done and as its source corrected it. Both versions go through `mlpilot audit`.

    python benchmarks/audit/real_cases/independent/replay.py WORKDIR

It downloads the data (pinned by SHA-256), and never runs code from a source. What counts as
finding the leak is fixed in ``CASES`` before the audit runs.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HAR = (
    "https://huggingface.co/datasets/Beothuk/uci-har-federated/resolve/"
    "a8378d4897d5d553b6761616d1ce606593a8fee0/data/"
)
FILES = {
    "credit.csv": (
        (
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
            "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv/AER/CreditCard.csv"
        ),
        "3eb5396fd275b2383536a3f1de39b22b9047a93d5c8cb0557bb1b90b1b13e0a9",
    ),
    "har_train.parquet": (
        HAR + "train-00000-of-00001.parquet",
        "68e9cbd4b9dff4bf4b8f9fe3d86fbc18ebcb7434b65da12a24976741ce229d3b",
    ),
    "har_test.parquet": (
        HAR + "test-00000-of-00001.parquet",
        "4ee0ffa0daa6e74856344e093ae384853d4865fcee428e4f24201a25b56263d8",
    ),
    "colon.arff": (
        "https://openml.org/data/v1/download/22112148/Colon.arff",
        "3dee5443f3fa9b5feb76c924485ebcc2b62b7941bc3e6777111d72244782f910",
    ),
}
LEAKS = ["expenditure", "share", "active", "majorcards"]  # the four the tutorial drops


@dataclass
class Split:
    """Training rows, evaluation rows and the model's answers: what an auditor is handed."""

    train: pd.DataFrame
    data: pd.DataFrame
    accuracy: float  # mean over the source's whole validation design
    id_column: str | None = None


def fetch(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = work / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=120) as reply:
                path.write_bytes(reply.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{name} is not the file these results were made with")


def _folds(
    x: pd.DataFrame,
    y: pd.Series,
    folds: Iterator[tuple[np.ndarray, np.ndarray]],
    fit: Callable,
) -> tuple[list[float], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The accuracy of every fold, and the first fold's rows and answers."""
    scores, first = [], None
    for a, b in folds:
        said = fit(x.iloc[a], y.iloc[a]).predict(x.iloc[b])
        scores.append(float(accuracy_score(y.iloc[b], said)))
        first = first or (a, b, said)
    assert first is not None
    return scores, first


def _handed(
    table: pd.DataFrame,
    y: pd.Series,
    scores: list[float],
    first: tuple,
    id_column: str | None = None,
) -> Split:
    a, b, said = first
    full = pd.concat([table, y.rename("y")], axis=1)
    return Split(
        full.iloc[a],
        full.iloc[b].assign(prediction=said),
        float(np.mean(scores)),
        id_column,
    )


def credit(work: Path, leaky: bool) -> Split:
    """Kaggle's data leakage tutorial: spending on a card is used to predict who gets a card."""
    df = pd.read_csv(work / "credit.csv", index_col=0)
    y = (df.pop("card") == "yes").astype(int)
    df[["owner", "selfemp"]] = (df[["owner", "selfemp"]] == "yes").astype(int)
    x = df if leaky else df.drop(columns=LEAKS)
    folds = StratifiedKFold(5).split(x, y)
    scores, first = _folds(
        x, y, folds, lambda a, b: RandomForestClassifier(100, random_state=0).fit(a, b)
    )
    return _handed(x, y, scores, first)


def har(work: Path, leaky: bool) -> Split:
    """Saeb et al. 2017: windows of one person's walk in both training and evaluation rows."""
    df = pd.concat(
        [pd.read_parquet(work / f"har_{s}.parquet") for s in ("train", "test")]
    )
    df = df.reset_index(drop=True)
    y, person = df.pop("target").astype(int), df.pop("subject_id")
    x = df.drop(columns="activity_label").add_prefix("f")
    rng = np.random.default_rng(0)
    unit = np.arange(len(x)) if leaky else person.to_numpy()
    groups = rng.permutation(np.unique(unit))
    folds = [
        (np.flatnonzero(~np.isin(unit, g)), np.flatnonzero(np.isin(unit, g)))
        for g in np.array_split(groups, 10)
    ]
    scores, first = _folds(
        x,
        y,
        iter(folds),
        lambda a, b: RandomForestClassifier(50, random_state=0).fit(a, b),
    )
    return _handed(x.assign(person=person), y, scores, first, "person")


def colon(work: Path, leaky: bool) -> Split:
    """Ambroise and McLachlan 2002: genes chosen with the labels of the evaluation samples."""
    text = (work / "colon.arff").read_text()
    df = pd.read_csv(StringIO(text.split("@DATA", 1)[1]), header=None)
    y = pd.Series(pd.factorize(df.pop(df.columns[-1]), sort=True)[0])
    x = df.add_prefix("gene")
    pick = SelectKBest(f_classif, k=20)
    svm = make_pipeline(StandardScaler(), SVC(kernel="linear"))
    if leaky:
        x = x.loc[:, pick.fit(x, y).get_support()]
    model = svm if leaky else make_pipeline(pick, svm)
    scores: list[float] = []
    first = None
    for seed in range(10):  # 62 samples: one ten-fold run is noise
        folds = StratifiedKFold(10, shuffle=True, random_state=seed).split(x, y)
        s, f = _folds(x, y, folds, lambda a, b: model.fit(a, b))
        scores, first = scores + s, first or f
    assert first is not None
    return _handed(x, y, scores, first)


CASES: dict[str, tuple[Callable[[Path, bool], Split], Callable[[dict], bool]]] = {
    "credit": (
        credit,
        lambda f: f["column"] in LEAKS and f["check_id"].startswith("leakage."),
    ),
    "har": (har, lambda f: f["check_id"] == "leakage.train_test_overlap"),
    "colon": (colon, lambda f: "selection" in f["check_id"]),
}


def audit(folder: Path, s: Split) -> tuple[float, dict]:
    s.train.to_parquet(folder / "train.parquet", index=False)
    s.data.to_parquet(folder / "data.parquet", index=False)
    cmd = [
        sys.executable,
        "-m",
        "mlpilot",
        "audit",
        "--fail-on",
        "none",
        "--target",
        "y",
    ]
    cmd += [
        "--train",
        str(folder / "train.parquet"),
        "--data",
        str(folder / "data.parquet"),
    ]
    cmd += ["--pred-col", "prediction", "--out", str(folder / "report.json")]
    if s.id_column:
        cmd += ["--id", s.id_column]
    started = time.perf_counter()
    with (folder / "audit.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=log)
    return time.perf_counter() - started, json.loads(
        (folder / "report.json").read_text()
    )


def main(work: Path) -> None:
    fetch(work)
    print(
        "| Case | Version | Accuracy | Leak found | Other leakage findings | Audit s |"
    )
    print("|---|---|---:|---|---|---:|")
    for name, (build, is_the_leak) in CASES.items():
        for leaky in (True, False):
            version = "first" if leaky else "corrected"
            folder = work / name / version
            folder.mkdir(parents=True, exist_ok=True)
            split = build(work, leaky)
            seconds, report = audit(folder, split)
            hits = [f for f in report["findings"] if is_the_leak(f)]
            rest = Counter(
                f"{f['check_id']} ({f['severity']})"
                for f in report["findings"]
                if f["check_id"].startswith("leakage.") and f not in hits
            )
            found = ", ".join(
                f"{f['column'] or f['check_id']} ({f['severity']})" for f in hits
            )
            print(
                f"| {name} | {version} | {split.accuracy:.3f} | {found or 'no'} | "
                f"{'; '.join(f'{n} x {k}' for k, n in rest.items()) or 'none'} | {seconds:.0f} |",
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
