"""The baseline of a single-table task (CSV, Parquet): the start of the one run loop (#151).

A table with a target column is a one-table database, and its task runs through the same loop
as a relational one (``ml.agents.run_loop``). Only the starting point differs, and this module
builds it:

* **Preprocessing** is the existing one (``prepare_feature_frame``: id-like columns dropped,
  numbers stored as text converted). Text columns become LightGBM categories.
* **Split** is chosen by ``ml.validation.splits.choose_table_split`` (#198): by time if the
  table has a time column, else grouped if an id repeats across rows, else random and stratified
  (the default when no choice is passed, as before). The choice and its reason are kept in the
  split summary. The columns that decide the split are not features. The target is encoded from
  the training rows only.
* **Acceptance folds** come from the same choice and use the train and validation rows only
  (never the test rows): expanding time windows, grouped K-fold, or repeated stratified K-fold
  (5 x 3 by default as before). The same folds score the champion and every candidate, and the
  paired rule of ``ml.experiments.acceptance.decide`` accepts or rejects.
* **Model** is LightGBM, stopped early on the validation rows, as in the relational baseline.

The result is the same ``BaselineResult`` a relational baseline gives, so the loop, the
acceptance rule and the one scoring of the test rows are shared. Binary targets only: a target
with more classes raises ``BaselineError`` (the older formula loop handled those; see
``docs/features.md``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.core.targets import TargetEncoder
from ml.data.preparation.feature_frame import prepare_feature_frame
from ml.experiments.acceptance import DEFAULT_RULE
from ml.features.baseline import (
    EARLY_STOPPING_ROUNDS,
    LGBM_PARAMS,
    BaselineError,
    BaselineResult,
    KeptFeature,
    fit_validated,
)
from ml.features.dfs import Candidate
from ml.validation.splits import (
    SplitError,
    SplitPlan,
    TableSplitChoice,
    _is_regression,
    make_table_folds,
    make_table_parts,
)

SEED = 42

# the strategy name each kind of split is recorded under ("random_holdout" is the earlier name of
# the stratified split, kept so older records read the same)
STRATEGY = {
    "time": "time_holdout",
    "grouped": "grouped_holdout",
    "stratified": "random_holdout",
    "random": "random_holdout",
}
# what the acceptance folds are called in a decision's rule ("temporal" as for a relational task)
FOLD_KIND = {"time": "temporal", "grouped": "grouped", "stratified": "random", "random": "random"}

DEFAULT_CHOICE = TableSplitChoice(
    kind="stratified",
    reason=(
        "Rows are split at random with the same class shares in each part (no time column or "
        "id column was given)."
    ),
)


@dataclass
class TableFold:
    train: np.ndarray
    val: np.ndarray


@dataclass
class TableSplit:
    """Positional row indices of the split of one table (time, grouped, stratified or random)."""

    plan: SplitPlan
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    folds: list[TableFold]
    pool: np.ndarray = field(repr=False, default_factory=lambda: np.array([], dtype=int))
    choice: TableSplitChoice = field(default_factory=lambda: DEFAULT_CHOICE.model_copy())
    details: dict[str, Any] = field(default_factory=dict)  # for example the time boundaries

    @property
    def fold_rows(self) -> np.ndarray:
        """The rows the acceptance folds are drawn from: train and validation, never test."""
        return self.pool

    def summary(self) -> dict[str, Any]:
        """What is recorded on the run and on every experiment: the choice, why, and the sizes."""
        return {
            "strategy": STRATEGY[self.choice.kind],
            "split_type": self.choice.kind,
            "reason": self.choice.reason,
            "notes": list(self.choice.notes),
            "time_column": self.choice.time_column,
            "id_column": self.choice.group_column,
            "time_column_source": self.choice.time_source,
            "id_column_source": self.choice.group_source,
            "seed": self.plan.seed,
            "stratified": self.choice.kind == "stratified",
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "acceptance_folds": len(self.folds),
            "acceptance_fold_kind": FOLD_KIND[self.choice.kind],
            **self.details,
        }


@dataclass
class TableTask:
    """What a formula proposer and the recorder need besides the baseline result."""

    target_column: str
    features: pd.DataFrame = field(repr=False)  # prepared columns, original dtypes, row order
    y: np.ndarray = field(repr=False)  # encoded labels, 1 is the positive class
    encoder: TargetEncoder
    report: dict[str, Any]  # excluded_features, numeric_coercion
    split: TableSplit


def model_frame(features: pd.DataFrame) -> pd.DataFrame:
    """The columns as a model reads them: numbers as floats, text as categories."""
    out: dict[str, pd.Series] = {}
    for name in features.columns:
        col = features[name]
        if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
            out[str(name)] = col.astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(col):
            days = (col - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400.0
            out[str(name)] = days.astype("float64")
        else:
            out[str(name)] = col.astype("string").astype("category")
    return pd.DataFrame(out, index=features.index)


def build_table_baseline(
    df: pd.DataFrame,
    target_column: str,
    *,
    seed: int = SEED,
    positive_class: Any | None = None,
    rule: dict[str, Any] | None = None,
    split_choice: TableSplitChoice | None = None,
) -> tuple[BaselineResult, TableTask]:
    """The prepared table, its split and folds, and the LightGBM baseline on them.

    ``split_choice`` (from ``choose_table_split``) says how to split; without it the rows are
    split at random with the class shares kept, as before.
    """
    started = time.monotonic()
    if target_column not in df.columns:
        raise BaselineError(f"Target column {target_column!r} not found in the dataset")
    df = df.reset_index(drop=True)
    target = df[target_column]
    if _is_regression(target):
        raise BaselineError(
            f"{target_column!r} is a number with {target.nunique()} different values. A build from "
            "one table handles two-class targets only: predict a yes/no column made from it instead"
        )
    if target.isna().any():
        raise BaselineError(
            f"The target column {target_column!r} has {int(target.isna().sum())} missing values; "
            "rows without a label cannot train or test a model"
        )
    choice = split_choice or DEFAULT_CHOICE
    held_out = choice.held_out_columns
    features, report = prepare_feature_frame(df.drop(columns=[target_column, *held_out]))
    report["excluded_features"] = {**report["excluded_features"], **held_out}
    if features.shape[1] == 0:
        raise BaselineError("no feature column is left after the id-like columns are dropped")
    features = features.reset_index(drop=True)

    # the loop needs validation rows for early stopping, so a small table is split by holdout
    # rather than by CV, whatever the choice
    plan = SplitPlan(strategy="holdout", seed=seed)
    try:
        parts = make_table_parts(df, target, choice, plan)
    except ValueError as e:  # SplitError is one
        raise BaselineError(f"The table cannot be split: {e}") from e
    indices = parts
    try:
        encoder = TargetEncoder.fit(target.iloc[indices.train], positive_class)
        y = encoder.transform(target)
    except ValueError as e:
        raise BaselineError(str(e)) from e
    if not encoder.is_binary:
        raise BaselineError(
            f"The run loop handles two-class targets; {target_column!r} has "
            f"{len(encoder.classes)} classes"
        )
    for part, rows in (
        ("training", indices.train),
        ("validation", indices.val),
        ("test", indices.test),
    ):
        if len(set(y[rows])) < 2:
            raise BaselineError(f"the {part} rows have only one class; there is nothing to learn")

    pool = np.sort(np.concatenate([indices.train, indices.val]))
    spec = {**DEFAULT_RULE, **(rule or {})}
    try:
        fold_rows = make_table_folds(
            df,
            y,
            choice,
            pool,
            seed=seed,
            n_splits=spec["n_splits"],
            n_repeats=spec["n_repeats"],
        )
    except SplitError as e:
        raise BaselineError(f"The acceptance folds cannot be made: {e}") from e
    folds = [TableFold(a, b) for a, b in fold_rows]
    split = TableSplit(
        plan, indices.train, indices.val, indices.test, folds, pool, choice, parts.details
    )

    frame = model_frame(features)
    try:
        model, metrics, shares = fit_validated(frame, y, split.train, split.val, seed)
    except SplitError as e:
        raise BaselineError(str(e)) from e
    ranked = sorted(shares.items(), key=lambda p: -p[1])
    kept = [
        KeptFeature(
            Candidate(name, "attribute", 0, f"the column {name} of the table", ""), float(share)
        )
        for name, share in ranked
    ]
    result = BaselineResult(
        features=kept,
        dropped=[],
        skipped_tables=[],
        candidates=frame.shape[1],
        metrics=metrics,
        split=split.summary(),
        params={**LGBM_PARAMS, "early_stopping_rounds": EARLY_STOPPING_ROUNDS},
        seed=seed,
        engine="lightgbm",
        engine_version=lgb.__version__,
        seconds=time.monotonic() - started,
        model=model,
        frame=frame,
        labels=pd.DataFrame({"label": y}),
        train=split.train,
        graph=None,
        temporal=split,
        fold_kind=FOLD_KIND[choice.kind],
        report_threshold=True,
    )
    return result, TableTask(target_column, features, y, encoder, report, split)
