"""One split contract for every experiment: which rows train, validate and test.

Tuning, early stopping, ensembles and keep/reject decisions only ever see the
train and validation rows. The test rows are scored once, at the end.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

from ml.validation.leakage import day_first

if TYPE_CHECKING:
    from ml.tasks.spec import TaskSpec

# Below this many rows a single validation split is too noisy; use inner CV instead.
SMALL_DATA_ROWS = 2000


class SplitError(ValueError):
    """The split cannot be made as asked (never a silent empty or leaky split)."""


RANDOM_SPLIT_REFUSED = (
    "A relational task cannot use a random split: rows of the same entity at nearby cutoffs "
    "would land in both training and test, and a training label could cover the test period. "
    "Use the temporal split (train on earlier cutoffs, test on later ones)."
)


class SplitPlan(BaseModel):
    strategy: Literal["holdout", "cv", "temporal"] = "holdout"
    seed: int = 42
    test_fraction: float = Field(0.2, gt=0, lt=1)
    # holdout: share of all rows used for validation
    val_fraction: float = Field(0.2, gt=0, lt=1)
    # cv: number of inner folds over the non-test rows
    inner_folds: int | None = Field(None, ge=2)
    # temporal (filled in by the relational task work, #52)
    val_time: str | None = None
    test_time: str | None = None

    @classmethod
    def default_for(cls, n_rows: int, config: dict[str, Any] | None = None) -> SplitPlan:
        """Holdout for normal-sized data, inner 5-fold CV under SMALL_DATA_ROWS rows."""
        config = dict(config or {})
        # Older experiments used random_state / test_size / val_size.
        if "random_state" in config:
            config.setdefault("seed", config.pop("random_state"))
        if "test_size" in config:
            config.setdefault("test_fraction", config.pop("test_size"))
        if "val_size" in config:
            config.setdefault("val_fraction", config.pop("val_size"))
        known = {k: v for k, v in config.items() if k in cls.model_fields}
        if "strategy" not in known and n_rows < SMALL_DATA_ROWS:
            known.update(strategy="cv", inner_folds=known.get("inner_folds") or 5)
        if known.get("strategy") == "cv" and not known.get("inner_folds"):
            known["inner_folds"] = 5
        return cls(**known)


@dataclass
class SplitIndices:
    """Positional row indices. For cv, `train` holds all non-test rows and `folds` the inner folds."""

    plan: SplitPlan
    stratified: bool
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.plan.strategy,
            "seed": self.plan.seed,
            "stratified": self.stratified,
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "inner_folds": len(self.folds) or None,
        }


def make_splits(
    y: pd.Series | np.ndarray, plan: SplitPlan, *, relational: bool = False
) -> SplitIndices:
    """Turn a target column and a plan into disjoint train/val/test row indices.

    Random splits (holdout, cv) are refused for relational tasks (``relational=True``): rows of
    one entity at nearby times would land on both sides, and a training label could cover the
    test period.
    """
    if plan.strategy == "temporal":
        raise SplitError(
            "A temporal split needs each row's cutoff and label window end: "
            "use make_temporal_splits"
        )
    if relational:
        raise SplitError(RANDOM_SPLIT_REFUSED)
    y = pd.Series(np.asarray(y))
    rows = np.arange(len(y))
    stratified = bool(y.value_counts().min() >= max(5, plan.inner_folds or 0))
    strat = y if stratified else None
    rest, test = train_test_split(
        rows, test_size=plan.test_fraction, random_state=plan.seed, stratify=strat
    )
    rest, test = np.sort(rest), np.sort(test)

    if plan.strategy == "cv":
        splitter = (
            StratifiedKFold(n_splits=plan.inner_folds, shuffle=True, random_state=plan.seed)
            if stratified
            else KFold(n_splits=plan.inner_folds, shuffle=True, random_state=plan.seed)
        )
        folds = [(rest[a], rest[b]) for a, b in splitter.split(rest, y.iloc[rest])]
        return SplitIndices(
            plan, stratified, train=rest, val=np.array([], dtype=int), test=test, folds=folds
        )

    val_share = plan.val_fraction / (1 - plan.test_fraction)
    train, val = train_test_split(
        rest,
        test_size=val_share,
        random_state=plan.seed,
        stratify=y.iloc[rest] if stratified else None,
    )
    return SplitIndices(plan, stratified, train=np.sort(train), val=np.sort(val), test=test)


# -- temporal splits for relational tasks (#52) -----------------------------------------------

Part = Literal["train", "val", "test", "purged_train", "purged_val"]


class TemporalSplitPlan(BaseModel):
    """Which cutoffs train, validate and test, by date. There is no seed: nothing is random."""

    strategy: Literal["temporal"] = "temporal"
    val_from: datetime
    test_from: datetime
    folds: int = Field(3, ge=2, description="Expanding-window folds over the training cutoffs")

    @classmethod
    def from_spec(cls, spec: TaskSpec, folds: int = 3) -> TemporalSplitPlan:
        return cls(
            val_from=_midnight(spec.split.val_from),
            test_from=_midnight(spec.split.test_from),
            folds=folds,
        )


def split_plan_for_task(spec: TaskSpec, requested: str | None = None) -> TemporalSplitPlan:
    """The plan a relational task runs with. Any other strategy is refused with a clear message."""
    if requested not in (None, "temporal"):
        raise SplitError(RANDOM_SPLIT_REFUSED)
    return TemporalSplitPlan.from_spec(spec)


def _midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def _naive_utc(value: Any) -> pd.Timestamp:
    """A time as naive UTC. A missing or unreadable time is an error, never a silent part."""
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as e:
        raise SplitError(f"{value!r} is not a time") from e
    if ts is pd.NaT:
        raise SplitError("a cutoff or label window end is missing (NaT); fix or drop that row")
    return ts.tz_convert(UTC).tz_localize(None) if ts.tzinfo else ts


def _naive_utc_column(values: pd.Series | np.ndarray, name: str) -> pd.Series:
    """A column of times as naive UTC; naive values are read as UTC, offsets are converted."""
    try:
        parsed = pd.to_datetime(pd.Series(np.asarray(values)), utc=True)
    except (ValueError, TypeError) as e:
        raise SplitError(f"{name} holds a value that is not a time: {e}") from e
    if parsed.isna().any():
        raise SplitError(
            f"{name} has {int(parsed.isna().sum())} missing value(s); fix or drop them"
        )
    return parsed.dt.tz_localize(None)


def _plan_times(plan: TemporalSplitPlan) -> tuple[pd.Timestamp, pd.Timestamp]:
    val_from, test_from = _naive_utc(plan.val_from), _naive_utc(plan.test_from)
    if not val_from < test_from:
        raise SplitError("val_from must be before test_from")
    return val_from, test_from


def partition_cutoffs(
    pairs: list[tuple[Any, Any]], plan: TemporalSplitPlan
) -> dict[tuple[pd.Timestamp, pd.Timestamp], Part]:
    """The part of every (cutoff, label window end).

    * train: the cutoff is before ``val_from`` and its label window ends by ``val_from``, so no
      training label sees an event of the validation period;
    * val: the cutoff is in ``[val_from, test_from)`` and its window ends by ``test_from``;
    * test: the cutoff is at or after ``test_from``;
    * purged_train / purged_val: rows whose window crosses the next boundary. They are left out
      of fitting and scoring altogether, and reported.
    """
    val_from, test_from = _plan_times(plan)
    out: dict[tuple[pd.Timestamp, pd.Timestamp], Part] = {}
    for cutoff, window_end in pairs:
        c, w = _naive_utc(cutoff), _naive_utc(window_end)
        if w < c:
            raise SplitError(f"a label window ends ({w}) before its cutoff ({c})")
        part: Part
        if c >= test_from:
            part = "test"
        elif c >= val_from:
            part = "val" if w <= test_from else "purged_val"
        else:
            part = "train" if w <= val_from else "purged_train"
        out[(c, w)] = part
    return out


def expanding_folds(
    train_pairs: list[tuple[Any, Any]], folds: int
) -> list[tuple[list[tuple[pd.Timestamp, pd.Timestamp]], list[tuple[pd.Timestamp, pd.Timestamp]]]]:
    """Expanding-window folds over the training cutoffs, with the same gap rule.

    The distinct cutoffs are cut into ``folds + 1`` consecutive blocks. Fold ``i`` validates on
    block ``i`` and trains on every row of an earlier block whose label window ends by the first
    cutoff of block ``i``.
    """
    pairs = sorted({(_naive_utc(c), _naive_utc(w)) for c, w in train_pairs})
    cutoffs = sorted({c for c, _ in pairs})
    if len(cutoffs) < folds + 1:
        raise SplitError(
            f"{folds} folds need at least {folds + 1} training cutoffs, there are {len(cutoffs)}: "
            "use fewer folds, more cutoffs or an earlier val_from"
        )
    blocks = [list(b) for b in np.array_split(np.array(cutoffs, dtype="datetime64[ns]"), folds + 1)]
    out = []
    for i in range(1, folds + 1):
        start = pd.Timestamp(blocks[i][0])
        in_block = {pd.Timestamp(c) for c in blocks[i]}
        val = [p for p in pairs if p[0] in in_block]
        train = [p for p in pairs if p[0] < start and p[1] <= start]
        if not train:
            raise SplitError(
                f"fold {i} has no training rows: label windows of the earliest cutoffs end after "
                f"{start}. Use fewer folds, a longer training range or a shorter horizon"
            )
        out.append((train, val))
    return out


class RowSplit(Protocol):
    """What the run loop needs of a split, temporal or random: positional row indices.

    ``train`` and ``val`` fit and early-stop the champion, ``test`` is scored once, and
    ``folds`` (each with ``train`` and ``val`` rows) are the paired folds of the acceptance rule,
    drawn from ``fold_rows``.
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    @property
    def fold_rows(self) -> np.ndarray: ...

    @property
    def folds(self) -> Sequence[Any]: ...


@dataclass
class TemporalFold:
    train: np.ndarray
    val: np.ndarray
    val_start: pd.Timestamp
    val_end: pd.Timestamp


@dataclass
class TemporalSplit:
    """Positional row indices of a temporal split."""

    plan: TemporalSplitPlan
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    purged_train: np.ndarray
    purged_val: np.ndarray
    folds: list[TemporalFold]
    parts: dict[tuple[pd.Timestamp, pd.Timestamp], Part]
    max_train_window_end: pd.Timestamp
    max_val_window_end: pd.Timestamp | None
    entity_overlap: dict[str, int] | None = None

    @property
    def fold_rows(self) -> np.ndarray:
        """The rows the acceptance folds are drawn from: the training rows."""
        return self.train

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": "temporal",
            "val_from": self.plan.val_from.isoformat(),
            "test_from": self.plan.test_from.isoformat(),
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "n_purged_train": len(self.purged_train),
            "n_purged_val": len(self.purged_val),
            "max_train_window_end": self.max_train_window_end.isoformat(),
            "max_val_window_end": (
                self.max_val_window_end.isoformat() if self.max_val_window_end is not None else None
            ),
            "folds": [
                {
                    "n_train": len(f.train),
                    "n_val": len(f.val),
                    "val_from": f.val_start.isoformat(),
                    "val_to": f.val_end.isoformat(),
                }
                for f in self.folds
            ],
            "entity_overlap": self.entity_overlap,
        }


def timeline(
    parts: dict[tuple[pd.Timestamp, pd.Timestamp], Part], rows: dict[Any, int] | None = None
) -> list[dict[str, Any]]:
    """One entry per (cutoff, window end), in time order: for the run view."""
    out = []
    for (c, w), part in sorted(parts.items()):
        out.append(
            {
                "cutoff": c.isoformat(),
                "window_end": w.isoformat(),
                "part": part,
                "rows": (rows or {}).get((c, w)),
            }
        )
    return out


def make_temporal_splits(
    cutoff_time: pd.Series | np.ndarray,
    window_end: pd.Series | np.ndarray,
    plan: TemporalSplitPlan,
    entity_id: pd.Series | np.ndarray | None = None,
) -> TemporalSplit:
    """Split label rows by cutoff date, never at random.

    ``cutoff_time`` and ``window_end`` hold one value per row (the ``cutoff_time`` and
    ``label_window_end`` columns of the label table). Raises ``SplitError`` if train, validation
    or test would be empty. With ``entity_id`` the split also reports how many entities appear in
    more than one part (expected for relational tasks, but the report shows it).
    """
    cut = _naive_utc_column(cutoff_time, "cutoff_time")
    end = _naive_utc_column(window_end, "window_end")
    if len(cut) != len(end):
        raise SplitError("cutoff_time and window_end need the same length")
    pairs = list(zip(cut, end, strict=True))
    parts = partition_cutoffs(sorted(set(pairs)), plan)
    row_part = pd.Series([parts[p] for p in pairs])

    def idx(part: Part) -> np.ndarray:
        return np.flatnonzero((row_part == part).to_numpy())

    train, val, test = idx("train"), idx("val"), idx("test")
    for name, rows in (("training", train), ("validation", val), ("test", test)):
        if len(rows) == 0:
            raise SplitError(
                f"No {name} rows: check val_from, test_from, the horizon and the cutoff range"
            )
    folds = []
    for fold_train, fold_val in expanding_folds(
        [p for p in parts if parts[p] == "train"], plan.folds
    ):
        in_train = set(fold_train)
        in_val = set(fold_val)
        folds.append(
            TemporalFold(
                train=np.flatnonzero(np.array([p in in_train for p in pairs])),
                val=np.flatnonzero(np.array([p in in_val for p in pairs])),
                val_start=min(c for c, _ in fold_val),
                val_end=max(c for c, _ in fold_val),
            )
        )
    overlap = None
    if entity_id is not None:
        ent = np.asarray(entity_id)
        e_train, e_val, e_test = set(ent[train]), set(ent[val]), set(ent[test])
        overlap = {
            "train_and_val": len(e_train & e_val),
            "train_and_test": len(e_train & e_test),
            "val_and_test": len(e_val & e_test),
            "entities_in_train": len(e_train),
            "entities_in_test": len(e_test),
        }
    return TemporalSplit(
        plan=plan,
        train=train,
        val=val,
        test=test,
        purged_train=idx("purged_train"),
        purged_val=idx("purged_val"),
        folds=folds,
        parts=parts,
        max_train_window_end=end.iloc[train].max(),
        max_val_window_end=end.iloc[val].max(),
        entity_overlap=overlap,
    )


# -- single-table splits (#198) ---------------------------------------------------------------
#
# A table with a target column has no task spec, so nothing says which rows are "later" or which
# rows belong together. ``choose_table_split`` looks at the columns and picks the most honest
# split it can justify, in this order:
#
#   time        a column of times: the earliest rows train, the latest rows are the test set
#   grouped     an id column whose values repeat: whole ids go to one part, never two
#   stratified  neither: random rows, the same class shares in every part
#   random      neither and the target is a number (regression): random rows
#
# The choice and the reason, in plain words, are recorded on the run. The user can name the time
# column (``time``) or the id column (``group``) instead of leaving it to the detection.

TableSplitKind = Literal["time", "grouped", "stratified", "random"]

# Fewer distinct times or ids than this is not an axis or a set of entities worth splitting by.
MIN_DISTINCT_TIMES = 10
MIN_AUTO_GROUPS = 10
MIN_USER_GROUPS = 5
# An id column "repeats" when the table has at least this many rows per distinct id on average.
MIN_ROWS_PER_ID = 1.05
# A numeric target with more distinct values than this is a number to predict, not classes.
MAX_CLASSES = 20
MAX_GROUP_TRIES = 30
MAX_TIME_FOLDS = 5

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_TIME_WORDS = frozenset(
    [
        "date",
        "time",
        "timestamp",
        "datetime",
        "ts",
        "created",
        "updated",
        "at",
        "on",
        "day",
        "month",
        "week",
        "year",
        "period",
        "when",
    ]
)
# a date that describes the entity, not an event: it is no clock to split by
_NOT_EVENT_WORDS = frozenset(
    [
        "birth",
        "born",
        "dob",
        "expiry",
        "expires",
        "expiration",
        "expire",
        "due",
        "deadline",
        "end",
        "until",
        "valid",
    ]
)
_ID_WORDS = frozenset(["id", "ids", "uid", "uuid", "guid", "key"])
_ENTITY_WORDS = frozenset(
    [
        "customer",
        "user",
        "client",
        "account",
        "patient",
        "device",
        "order",
        "session",
        "member",
        "person",
        "product",
        "store",
        "item",
        "subscriber",
        "employee",
        "driver",
        "student",
        "visitor",
        "household",
    ]
)


class TableSplitChoice(BaseModel):
    """Which split a single table runs with, and why. Stored on the run and on every experiment."""

    kind: TableSplitKind
    time_column: str | None = None
    group_column: str | None = None
    time_source: Literal["user", "detected"] | None = None
    group_source: Literal["user", "detected"] | None = None
    reason: str
    notes: list[str] = Field(default_factory=list)

    @property
    def held_out_columns(self) -> dict[str, str]:
        """The columns that decide the split; they are not features, and why."""
        out: dict[str, str] = {}
        if self.time_column:
            out[self.time_column] = (
                "used to split the rows by time (the test rows are later than the training rows)"
            )
        if self.group_column:
            out[self.group_column] = (
                "used to keep rows of one id together"
                if self.kind == "grouped"
                else "an id that repeats across rows; the model must not learn the ids"
            )
        return out


def _words(name: Any) -> set[str]:
    return {w.lower() for w in _WORD.findall(str(name))}


def _is_id_name(name: Any) -> bool:
    """True for "id", "user_id", "customerID", "orderId", "sessionid", "device_key"."""
    words = _words(name)
    if words & _ID_WORDS:
        return True
    lowered = str(name).lower()
    return any(lowered == f"{w}id" for w in _ENTITY_WORDS)


def _is_text(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _as_times(series: pd.Series) -> pd.Series | None:
    """The column as naive-UTC times, or None if it is not a column of times.

    Text is read as times only if no more than half of a sample looks like a plain number and
    every value that is present parses: a column that is only partly dates is not a clock.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, utc=True)
    elif _is_text(series):
        sample = series.dropna().head(200).astype(str)
        if sample.empty or pd.to_numeric(sample, errors="coerce").notna().mean() > 0.5:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(series, errors="coerce", utc=True, dayfirst=day_first(series))
        if int(parsed.isna().sum()) > int(series.isna().sum()):
            return None
    else:
        return None
    return parsed.dt.tz_localize(None)


def time_values(series: pd.Series, name: str) -> pd.Series:
    """The values to order the rows by: times, or numbers (a year, an epoch) if the user named it.

    A missing value cannot be placed in time, so it is an error, never a silent part.
    """
    if series.isna().any():
        raise SplitError(
            f"The time column {name!r} has {int(series.isna().sum())} missing value(s); "
            "fix or drop those rows, or name another time column"
        )
    times = _as_times(series)
    if times is not None:
        return times
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype("float64")
    raise SplitError(
        f"The column {name!r} holds neither times nor numbers, so rows cannot be ordered by it"
    )


def detect_time_column(df: pd.DataFrame, exclude: Sequence[str] = ()) -> str | None:
    """The column of event times, if the table has one.

    A candidate has times in every row, at least ``MIN_DISTINCT_TIMES`` distinct ones, and a name
    that does not say it describes the entity (birth date, expiry date). A name such as ``date``
    or ``created_at`` wins over an unnamed column; then the column with more distinct times.
    """
    best: tuple[int, int, int] | None = None
    found: str | None = None
    for position, col in enumerate(df.columns):
        if col in exclude or df[col].isna().any() or _words(col) & _NOT_EVENT_WORDS:
            continue
        times = _as_times(df[col])
        if times is None or times.nunique() < MIN_DISTINCT_TIMES:
            continue
        score = (2 if _words(col) & _TIME_WORDS else 0, int(times.nunique()), -position)
        if best is None or score > best:
            best, found = score, str(col)
    return found


def detect_group_column(df: pd.DataFrame, exclude: Sequence[str] = ()) -> str | None:
    """The id column whose values repeat across rows (several rows per customer, device, ...).

    Only a column that is named like an id counts: a category such as ``city`` repeats too, and
    keeping each city on one side would be a different (and wrong) split. A column with one value
    per row is a row id, not a group. If several qualify, the one with the fewest, largest groups
    wins (the strictest separation).
    """
    n = len(df)
    best: tuple[int, int] | None = None
    found: str | None = None
    for position, col in enumerate(df.columns):
        series = df[col]
        if (
            col in exclude
            or not _is_id_name(col)
            or pd.api.types.is_float_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or series.isna().any()
        ):
            continue
        n_ids = int(series.nunique())
        if n_ids < MIN_AUTO_GROUPS or n_ids >= n or n / n_ids < MIN_ROWS_PER_ID:
            continue
        score = (-n_ids, -position)
        if best is None or score > best:
            best, found = score, str(col)
    return found


def _is_regression(target: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(target)
        and not pd.api.types.is_bool_dtype(target)
        and int(target.nunique()) > MAX_CLASSES
    )


def choose_table_split(
    df: pd.DataFrame,
    target: str,
    *,
    time: str | None = None,
    group: str | None = None,
    plan: SplitPlan | None = None,
) -> TableSplitChoice:
    """Pick time, grouped, stratified or random for one table, and say why in plain words.

    ``time`` and ``group`` name the columns when the user knows better than the detection; a
    named column that does not exist or cannot be used is an error. Nothing is split here.
    """
    plan = plan or SplitPlan()
    if target not in df.columns:
        raise SplitError(f"The target column {target!r} is not in the table")
    for label, col in (("time", time), ("id", group)):
        if col is not None and col not in df.columns:
            raise SplitError(
                f"The {label} column {col!r} is not in the table. "
                f"Columns: {', '.join(map(str, df.columns))}"
            )
        if col == target:
            raise SplitError(f"The {label} column cannot be the target {target!r}")
    if time is not None and time == group:
        raise SplitError(f"{time!r} cannot be both the time column and the id column")

    time_source: Literal["user", "detected"] | None = "user" if time is not None else None
    if time is None:
        time = detect_time_column(df, exclude=[c for c in (target, group) if c is not None])
        time_source = "detected" if time is not None else None
    if time is not None:
        time_values(df[time], time)  # a named column that is not a time is refused now
    group_source: Literal["user", "detected"] | None = "user" if group is not None else None
    if group is None:
        group = detect_group_column(df, exclude=[c for c in (target, time) if c is not None])
        group_source = "detected" if group is not None else None

    n = len(df)
    test_pct = round(plan.test_fraction * 100)
    val_pct = round(plan.val_fraction * 100)
    train_pct = 100 - test_pct - val_pct
    ids = int(df[group].nunique()) if group is not None else 0
    notes: list[str] = []
    if time is not None:
        kind: TableSplitKind = "time"
        found = "you named it" if time_source == "user" else "found by looking at the columns"
        reason = (
            f"Rows are ordered by {time!r}, the time column ({found}). The earliest {train_pct}% "
            f"of rows train the model, the next {val_pct}% validate it and the latest {test_pct}% "
            "are the test set. A model is used on rows from after the ones it learned from, so "
            "it is tested the same way; a random split would let it see the future."
        )
        if group is not None:
            notes.append(
                f"{group!r} repeats across rows ({ids} ids in {n} rows) and the same ids appear "
                "on both sides of the time split. That is expected when the model scores known "
                "ids later; it is not a leak of the future."
            )
    elif group is not None:
        kind = "grouped"
        found = "you named it" if group_source == "user" else "found by looking at the columns"
        reason = (
            f"{group!r} repeats ({ids} ids in {n} rows; {found}), and no time column was found. "
            f"Whole ids go to one part only: about {train_pct}% of rows train, {val_pct}% "
            f"validate and {test_pct}% are the test set, and the test set holds ids the model "
            "never saw. A random split would put the same id on both sides and look better than "
            "the model really is."
        )
    elif _is_regression(df[target]):
        kind = "random"
        reason = (
            "No time column and no repeated id were found, and the target is a number, so rows "
            f"are split at random: {train_pct}% train, {val_pct}% validate, {test_pct}% test."
        )
    else:
        kind = "stratified"
        reason = (
            "No time column and no repeated id were found, so rows are split at random with the "
            f"same class shares in each part: {train_pct}% train, {val_pct}% validate, "
            f"{test_pct}% test."
        )
    return TableSplitChoice(
        kind=kind,
        time_column=time,
        group_column=group,
        time_source=time_source,
        group_source=group_source,
        reason=reason,
        notes=notes,
    )


@dataclass
class TableParts:
    """Train, validation and test rows (positional) of one table, and what describes them."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    details: dict[str, Any]


def _scalar(value: Any) -> Any:
    return value.isoformat() if isinstance(value, pd.Timestamp) else float(value)


def _group_codes(series: pd.Series) -> np.ndarray:
    """One integer per row; a row without an id is an id of its own (it links to nobody)."""
    codes, _ = pd.factorize(series)
    codes = codes.astype(np.int64)
    missing = codes < 0
    codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return codes


def _snapped_cuts(sorted_key: np.ndarray, wanted: list[int], what: str) -> list[int]:
    """Cut positions near ``wanted`` that never separate two rows with the same time."""
    boundaries = np.flatnonzero(sorted_key[1:] != sorted_key[:-1]) + 1
    if len(boundaries) == 0:
        raise SplitError(f"Every row has the same time, so {what} cannot be split by time")
    cuts = [int(boundaries[np.argmin(np.abs(boundaries - w))]) for w in wanted]
    if any(b <= a for a, b in pairwise(cuts)):
        raise SplitError(
            f"Too few distinct times to split {what} by time: use a time column with more values"
        )
    return cuts


def make_table_parts(
    df: pd.DataFrame, target: pd.Series, choice: TableSplitChoice, plan: SplitPlan
) -> TableParts:
    """Train, validation and test rows for the chosen split. Disjoint; the test rows are never
    used for a fit or a decision."""
    if choice.kind in ("stratified", "random"):
        picked = make_splits(target, plan.model_copy(update={"strategy": "holdout"}))
        return TableParts(picked.train, picked.val, picked.test, {})
    if choice.kind == "time":
        return _time_parts(df, choice, plan)
    return _grouped_parts(df, target, choice, plan)


def _time_parts(df: pd.DataFrame, choice: TableSplitChoice, plan: SplitPlan) -> TableParts:
    assert choice.time_column is not None
    key = time_values(df[choice.time_column], choice.time_column).to_numpy()
    order = np.argsort(key, kind="stable")
    n = len(order)
    train_end, val_end = _snapped_cuts(
        key[order],
        [
            round(n * (1 - plan.test_fraction - plan.val_fraction)),
            round(n * (1 - plan.test_fraction)),
        ],
        "the table",
    )
    train = np.sort(order[:train_end])
    val = np.sort(order[train_end:val_end])
    test = np.sort(order[val_end:])
    ordered = pd.Series(key[order])
    details: dict[str, Any] = {
        "time_column": choice.time_column,
        "first_time": _scalar(ordered.iloc[0]),
        "val_from": _scalar(ordered.iloc[train_end]),
        "test_from": _scalar(ordered.iloc[val_end]),
        "last_time": _scalar(ordered.iloc[-1]),
    }
    if choice.group_column is not None:
        ids = df[choice.group_column].to_numpy()
        seen, tested = set(ids[train]) | set(ids[val]), set(ids[test])
        details["ids_in_test"] = len(tested)
        details["ids_in_test_also_in_training"] = len(tested & seen)
    return TableParts(train, val, test, details)


def _grouped_parts(
    df: pd.DataFrame, target: pd.Series, choice: TableSplitChoice, plan: SplitPlan
) -> TableParts:
    assert choice.group_column is not None
    codes = _group_codes(df[choice.group_column])
    counts = np.bincount(codes)
    groups = np.flatnonzero(counts)
    if len(groups) < MIN_USER_GROUPS:
        raise SplitError(
            f"{choice.group_column!r} has {len(groups)} distinct id(s); at least "
            f"{MIN_USER_GROUPS} are needed to keep whole ids in train, validation and test"
        )
    n = len(codes)
    binary = int(target.dropna().nunique()) == 2
    for attempt in range(MAX_GROUP_TRIES):
        rng = np.random.default_rng(plan.seed + attempt)
        label = np.zeros(len(counts), dtype=np.int8)  # 0 train, 1 validation, 2 test
        stage, filled = 2, 0
        for g in rng.permutation(groups):
            if stage == 2 and filled >= plan.test_fraction * n:
                stage, filled = 1, 0
            if stage == 1 and filled >= plan.val_fraction * n:
                stage = 0
            label[g] = stage
            if stage:
                filled += int(counts[g])
        rows = label[codes]
        train, val, test = (np.flatnonzero(rows == k) for k in (0, 1, 2))
        if min(len(train), len(val), len(test)) == 0:
            continue
        if binary and any(target.iloc[p].nunique() < 2 for p in (train, val, test)):
            continue  # try the next draw of ids: a part with one class cannot be scored
        return TableParts(
            train,
            val,
            test,
            {
                "group_column": choice.group_column,
                "n_ids": len(groups),
                "ids_in_training": int((label[groups] == 0).sum()),
                "ids_in_validation": int((label[groups] == 1).sum()),
                "ids_in_test": int((label[groups] == 2).sum()),
                "ids_in_two_parts": 0,
                "draw": attempt + 1,
            },
        )
    raise SplitError(
        f"Whole {choice.group_column!r} ids could not be split into train, validation and test "
        "parts that each hold both classes; there are too few ids or one class is too rare"
    )


def make_table_folds(
    df: pd.DataFrame,
    y: np.ndarray,
    choice: TableSplitChoice,
    pool: np.ndarray,
    *,
    seed: int,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The folds that score every candidate feature, from the train and validation rows only.

    time        expanding windows: each fold validates on a later block and trains on earlier ones
    grouped     no id is in the training and the validation rows of one fold
    stratified  repeated stratified K-fold (as before); random: repeated K-fold
    ``y`` is the encoded target of every row; ``pool`` the positional rows that may be used.
    """
    binary = len(np.unique(y[pool])) == 2
    if choice.kind == "stratified":
        rarest = int(np.unique(y[pool], return_counts=True)[1].min())
        if rarest < 2:
            raise SplitError(
                "one class has a single row outside the test set; folds that each hold every "
                "class need at least two"
            )
        # with more folds than rows of the rarest class, some fold would lack that class
        n_splits = min(n_splits, rarest)
        stratified = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed
        )
        return [(pool[a], pool[b]) for a, b in stratified.split(pool, y[pool])]
    if choice.kind == "random":
        shuffled = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        return [(pool[a], pool[b]) for a, b in shuffled.split(pool)]
    if choice.kind == "grouped":
        assert choice.group_column is not None
        codes = _group_codes(df[choice.group_column])[pool]
        n_ids = len(np.unique(codes))
        most = min(n_splits, n_ids)
        if binary:
            most = min(most, int(np.bincount(np.unique(y[pool], return_inverse=True)[1]).min()))
        for k in range(most, 1, -1):  # fewer folds if the ids cannot fill them with both classes
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for repeat in range(n_repeats if binary else 1):
                grouped = (
                    StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + repeat)
                    if binary
                    else GroupKFold(n_splits=k)
                )
                out += [(pool[a], pool[b]) for a, b in grouped.split(pool, y[pool], groups=codes)]
            if not binary or all(len(np.unique(y[part])) == 2 for fold in out for part in fold):
                return out
        raise SplitError(
            f"Whole {choice.group_column!r} ids cannot be put into folds that each hold both "
            f"classes: there are {n_ids} ids outside the test set, or one class is in too few ids"
        )
    assert choice.time_column is not None
    key = time_values(df[choice.time_column], choice.time_column).to_numpy()[pool]
    by_time = np.argsort(key, kind="stable")
    ordered, sorted_key = pool[by_time], key[by_time]
    for k in range(MAX_TIME_FOLDS, 1, -1):
        try:
            cuts = _snapped_cuts(
                sorted_key, [round(m * len(pool) / (k + 1)) for m in range(1, k + 1)], "the folds"
            )
        except SplitError:
            continue
        blocks = np.split(ordered, cuts)
        folds = [(np.sort(np.concatenate(blocks[:i])), np.sort(blocks[i])) for i in range(1, k + 1)]
        if not binary or all(len(np.unique(y[part])) == 2 for fold in folds for part in fold):
            return folds
    raise SplitError(
        "The time-ordered folds cannot each hold both classes: the rows are too few, or one "
        "class is too rare in part of the period"
    )
