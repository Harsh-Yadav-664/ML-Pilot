"""Revisit original high slice flags on the unused 197 digits for each seed."""

import json
from itertools import product

import numpy as np
import pandas as pd
from ml.audit import run_audit
from ml.audit.checks.slices import BINS, MAX_CATEGORIES, _conditions
from scipy.stats import fisher_exact
from sklearn.datasets import load_digits

from benchmarks.audit.run import case


def masks(source: pd.DataFrame, new: pd.DataFrame, col: str) -> dict[str, np.ndarray]:
    ref = source[col]
    conds = _conditions(source, col, MAX_CATEGORIES)
    if col == "channel" or ref.nunique() <= MAX_CATEGORIES:
        return {c.expr: (new[col] == ref[c.mask].iloc[0]).to_numpy() for c in conds}
    edges = np.unique(ref.quantile(np.linspace(0, 1, BINS + 1)[1:-1]))
    bins = np.searchsorted(edges, new[col], side="right")
    return {c.expr: bins == i for i, c in enumerate(conds)}


def main() -> None:
    x, y = load_digits(return_X_y=True)
    for seed in range(100, 130):
        if seed % 5 >= 2:
            continue
        inp = case("clean", seed)
        assert inp.model is not None
        order = np.random.default_rng(seed).permutation(len(y))[1600:]
        data = pd.DataFrame(x[order, 12:24], columns=[f"pixel{i}" for i in range(12)])
        rng = np.random.default_rng(seed + 5000)
        data["channel"] = rng.choice(list("abcd"), len(order))
        data["event_history"] = rng.poisson(3, len(order))
        data["entity"] = 400 + np.arange(len(order)) // 4
        wrong = inp.model.predict(data) != (y[order] >= 5)
        report = run_audit(inp, ["slices.discovery"], seed=seed)
        for f in report.findings:
            if f.evidence.get("screen_severity") != "high":
                continue
            groups = [masks(inp.data, data, col) for col in f.evidence["columns"]]
            keys = next(
                keys
                for keys in product(*groups)
                if " & ".join(keys) == f.evidence["filter"]
            )
            inside = np.logical_and.reduce(
                [g[k] for g, k in zip(groups, keys, strict=True)]
            )
            a, b = wrong[inside], wrong[~inside]
            result = {
                "seed": seed,
                "filter": f.evidence["filter"],
                "inside": len(a),
                "confirmed": f.severity == "high",
            }
            if len(a) and len(b):
                test = fisher_exact(
                    [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]],
                    alternative="greater",
                )
                result.update(gap=float(a.mean() - b.mean()), p=float(test.pvalue))
            print(json.dumps(result))


if __name__ == "__main__":
    main()
