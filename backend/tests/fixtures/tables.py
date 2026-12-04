"""Small single tables for the split and builder tests (#198)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def frame(n: int = 1200, seed: int = 0, **extra: object) -> pd.DataFrame:
    """Unique row ids, no time column, no repeated id: nothing to split by but chance."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "x1": x1,
            "x2": x2,
            "plan": rng.choice(["basic", "plus", "pro"], size=n),
            "y": (x1 + x2 + rng.normal(scale=0.7, size=n) > 0.8).astype(int),
        }
    )
    for name, value in extra.items():
        df[name] = value
    return df


def timed(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """A table of events, one per day (shuffled): the order is in the column, not in the rows."""
    df = frame(n, seed, date=pd.date_range("2022-01-01", periods=n, freq="D").astype(str))
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


SUMMED = " + ".join(f"x{i}" for i in range(1, 9))


def summed(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Events over time where the label depends on the sum of eight columns: trees find that
    slowly, one formula (``SUMMED``) says it."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "date": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
            **{f"x{i}": rng.normal(size=n) for i in range(1, 9)},
        }
    )
    signal = df[[f"x{i}" for i in range(1, 9)]].sum(axis=1) + 1.0 * rng.normal(size=n)
    df["y"] = (signal > 3.0).astype(int)
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


def repeated(n: int = 1200, seed: int = 0, ids: int = 150) -> pd.DataFrame:
    """Several rows per customer, no time column."""
    rng = np.random.default_rng(seed)
    return frame(n, seed, customer_id=[f"c{i}" for i in rng.integers(0, ids, size=n)])
