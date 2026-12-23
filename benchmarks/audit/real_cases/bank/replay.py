"""Independent ROC AUC replays. Each paired pipeline is specified before scoring."""

import argparse
import calendar
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CASES = ("aghasalim", "tahamohmadf19-dev", "diskaver-it", "Jessi-Liu", "weztcy")
SHA = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"


def split(name: str, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    if name in ("aghasalim", "weztcy"):
        cut = int(len(y) * 0.8)
        return idx[:cut], idx[cut:]
    a, b = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
    return a, b


def design(
    name: str, raw: pd.DataFrame, include: bool, weight: float
) -> tuple[pd.DataFrame, ColumnTransformer, Any]:
    x = raw.drop(columns=["y"] if include else ["y", "duration"])
    model: Any = LogisticRegression(max_iter=2000, random_state=42)
    num: Any = StandardScaler()
    cat = OneHotEncoder(handle_unknown="ignore")
    if name == "diskaver-it":
        x["was_contacted_before"] = np.where(x.pdays == -1, "no", "yes")
        x["pdays_since_contact"] = x.pop("pdays").clip(lower=0)
        cat = OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False
        )
    if name in ("aghasalim", "weztcy"):
        x["was_contacted"] = (x.pdays != -1).astype(int)
        if name == "aghasalim":
            cat = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
        else:
            cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            num = "passthrough"
            model = HistGradientBoostingClassifier(
                class_weight="balanced",
                max_iter=150,
                learning_rate=0.08,
                min_samples_leaf=20,
                random_state=42,
            )
    if name == "Jessi-Liu":
        x["totalcontact"] = x.campaign + x.previous
        x["is_prev_contact"] = (x.pdays != -1).astype(int)
        x["pdays"] = x.pdays.replace(-1, 1000)
        for c in ("balance", "duration", "previous"):
            if c in x:
                x[c] = np.log1p(x[c].clip(lower=0))
        x["month"] = x.month.map(
            {m.lower(): i for i, m in enumerate(calendar.month_abbr)}
        )
        x["education"] = x.education.map(
            {"unknown": 0, "primary": 1, "secondary": 2, "tertiary": 3}
        )
        cat = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
        model = XGBClassifier(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=4.0,
            scale_pos_weight=weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=1,
        )
    nums = x.select_dtypes(include="number").columns.tolist()
    if name in ("aghasalim", "diskaver-it", "weztcy") and include:
        nums.remove("duration")
        nums.insert(-1 if name == "weztcy" else len(nums), "duration")
    cols = [c for c in x if c not in nums]
    steps = [("num", num, nums), ("cat", cat, cols)]
    if name in ("aghasalim", "tahamohmadf19-dev"):
        steps.reverse()
    return x, ColumnTransformer(steps), model


def audit(folder: Path, auc: float) -> float:
    start = time.perf_counter()
    cmd = [
        sys.executable,
        "-m",
        "mlpilot",
        "audit",
        "--train",
        str(folder / "train.parquet"),
        "--data",
        str(folder / "eval.parquet"),
        "--target",
        "y",
        "--pred-col",
        "probability",
        "--claim",
        f"auc={auc}",
        "--out",
        str(folder / "report.json"),
        "--fail-on",
        "none",
    ]
    with (folder / "audit.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log)
    return time.perf_counter() - start


def main(name: str, path: Path, out: Path) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unrecognized input")
    raw = pd.read_csv(path, sep=";")
    y = (raw.y == "yes").astype(int)
    a, b = split(name, y)
    weight = (y.iloc[a] == 0).sum() / y.iloc[a].sum()
    for include in (True, False):
        folder = out / name / ("submitted" if include else "removed")
        folder.mkdir(parents=True, exist_ok=False)
        x, prep, model = design(name, raw, include, weight)
        model.fit(prep.fit_transform(x.iloc[a]), y.iloc[a])
        probability = model.predict_proba(prep.transform(x.iloc[b]))[:, 1]
        auc = roc_auc_score(y.iloc[b], probability)
        print(name, include, auc, flush=True)
        x.iloc[a].assign(y=y.iloc[a]).to_parquet(folder / "train.parquet", index=False)
        x.iloc[b].assign(y=y.iloc[b], probability=probability).to_parquet(
            folder / "eval.parquet", index=False
        )
        elapsed = audit(folder, auc)
        (folder / "results.json").write_text(
            json.dumps({"auc": auc, "seconds": elapsed, "rows": len(b)})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CASES)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.name, args.input, args.output)
