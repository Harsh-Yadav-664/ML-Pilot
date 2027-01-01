"""Column-level statistics helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def as_float(value: Any) -> float:
    """A statistic as a float; pandas' nullable types give ``pd.NA`` where others give NaN."""
    return float("nan") if value is pd.NA else float(value)


def hashable(series: pd.Series) -> pd.Series:
    """The series with lists, dicts and arrays (nested Parquet columns) as text, so that equal
    values can be counted."""
    if series.dtype != object:
        return series
    return series.map(lambda v: repr(v) if getattr(v, "__hash__", None) is None else v)


def numeric_column_stats(series: pd.Series) -> dict[str, Any]:
    """Compute numeric statistics for a Series."""
    desc = series.describe()
    return {
        "dtype": str(series.dtype),
        "count": int(series.count()),
        "missing": int(series.isna().sum()),
        "missing_pct": float(series.isna().mean()),
        "mean": as_float(desc["mean"]) if "mean" in desc else None,
        "std": as_float(desc["std"]) if "std" in desc else None,
        "min": as_float(desc["min"]) if "min" in desc else None,
        "q25": as_float(desc["25%"]) if "25%" in desc else None,
        "median": as_float(desc["50%"]) if "50%" in desc else None,
        "q75": as_float(desc["75%"]) if "75%" in desc else None,
        "max": as_float(desc["max"]) if "max" in desc else None,
        "skew": as_float(series.skew()) if pd.api.types.is_numeric_dtype(series) else None,
        "kurtosis": as_float(series.kurtosis()) if pd.api.types.is_numeric_dtype(series) else None,
    }


def categorical_column_stats(series: pd.Series) -> dict[str, Any]:
    """Compute categorical statistics for a Series."""
    dtype = str(series.dtype)
    series = hashable(series)
    vc = series.value_counts()
    return {
        "dtype": dtype,
        "count": int(series.count()),
        "missing": int(series.isna().sum()),
        "missing_pct": float(series.isna().mean()),
        "n_unique": int(series.nunique()),
        "top_values": {str(k): int(v) for k, v in vc.head(10).items()},
    }


def column_stats(series: pd.Series) -> dict[str, Any]:
    """Dispatch to numeric or categorical stat computation."""
    if pd.api.types.is_numeric_dtype(series):
        return numeric_column_stats(series)
    return categorical_column_stats(series)
