"""Leakage checks for a single table, reported as evidence-carrying findings.

Each check is a small class with a `name`, a `category` from Kapoor & Narayanan's
taxonomy, and `run(table, target, context) -> list[Finding]`:

- L1  no train/test separation (e.g. duplicated rows that land on both sides)
- L2  illegitimate feature (target copies, post-outcome columns, features that
      alone predict the target almost perfectly)
- L3  test-set contamination via pre-processing (globally normalised columns)
- L4  temporal leakage (timestamp columns; point-in-time checks are #51/#54)
- ID  row identifiers (not leakage by themselves, but must not be features)

A finding with severity `block` or `warn` is a flag; `info` is context only.
The same Finding type is used by the evidence report (#60).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

Severity = Literal["block", "warn", "info"]
FLAG_SEVERITIES = ("block", "warn")


@dataclass
class Finding:
    column: str | None
    check: str
    category: str
    severity: Severity
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def flagged(self) -> bool:
        return self.severity in FLAG_SEVERITIES

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def name_tokens(name: str) -> list[str]:
    """Whole lower-case tokens of a column name: 'InternetService' -> ['internet', 'service']."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


_DMY = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-]\d{4}\b")


def day_first(series: pd.Series) -> bool:
    """Whether a text column writes 31/12/2024. pandas reads 01/02/2024 as January 2 and 13/02/2024
    as February 13 in the same column, which shuffles the rows, so it is told. True only when some
    first number is above 12 and no second one is; otherwise month first, pandas' own reading."""
    parts = series.dropna().astype("string").str.extract(_DMY)
    if parts.isna().to_numpy().any() or parts.empty:
        return False
    first, second = (parts[i].astype(int) for i in (0, 1))
    return bool(first.max() > 12 and second.max() <= 12)


def looks_like_datetime(series: pd.Series) -> bool:
    """True when (almost) all values of a column parse as dates or times."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype("string").head(200)
    if sample.empty or not sample.str.contains(r"\d", regex=True).all():
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= 0.95)


def _is_binary_or_categorical(y: pd.Series) -> bool:
    # Whole numbers with many values (prices, counts) are a quantity, not that many classes.
    quantity = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    return not quantity or y.nunique(dropna=True) <= 20


def _as_numeric(series: pd.Series) -> np.ndarray:
    """One column as a numeric vector for a small tree: categories become codes, NaN a sentinel."""
    if pd.api.types.is_bool_dtype(series):
        series = series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy(dtype="float64", copy=True)
    else:
        values = pd.factorize(series.astype("string"), sort=True)[0].astype("float64")
        values[series.isna().to_numpy()] = np.nan
    finite = values[np.isfinite(values)]
    sentinel = (finite.min() - 1.0) if finite.size else -1.0
    return np.where(np.isfinite(values), values, sentinel).reshape(-1, 1)


@dataclass
class Context:
    """Facts shared by the checks, computed once per scan."""

    id_columns: set[str] = field(default_factory=set)
    max_rows: int = 20000
    seed: int = 0


class Check:
    name = "check"
    category = "L2"

    def run(self, table: pd.DataFrame, target: str, context: Context) -> list[Finding]:
        raise NotImplementedError

    @classmethod
    def skip_reason(cls, table: pd.DataFrame, target: str) -> str | None:
        """Why `run` would look at nothing, so its empty result must not be read as clean."""
        return None


def _too_few(rows: int, minimum: int) -> str | None:
    return f"it needs at least {minimum} rows, the table has {rows}" if rows < minimum else None


class IdColumnCheck(Check):
    """Row identifiers: almost all values unique, and either text or monotonic integers."""

    name = "id_column"
    category = "ID"

    @classmethod
    def skip_reason(cls, table, target):
        return _too_few(len(table), 20)

    def run(self, table, target, context):
        out = []
        n = len(table)
        for col in table.columns.drop(target):
            s = table[col]
            if n < 20 or pd.api.types.is_float_dtype(s) or pd.api.types.is_bool_dtype(s):
                continue
            ratio = s.nunique(dropna=True) / n
            if ratio <= 0.95:
                continue
            if looks_like_datetime(s):
                continue  # unique timestamps are times, not identifiers (NameTokenCheck notes them)
            is_text = not pd.api.types.is_numeric_dtype(s)
            monotonic = (not is_text) and (s.is_monotonic_increasing or s.is_monotonic_decreasing)
            if is_text or monotonic:
                context.id_columns.add(col)
                out.append(
                    Finding(
                        col,
                        self.name,
                        self.category,
                        "warn",
                        f"'{col}' identifies rows ({ratio:.0%} unique{', monotonic' if monotonic else ''}); "
                        "it should not be used as a feature.",
                        {
                            "unique_ratio": round(ratio, 4),
                            "monotonic": bool(monotonic),
                            "text": is_text,
                        },
                    )
                )
        return out


class TargetCopyCheck(Check):
    """A column that is the target under a one-to-one relabelling (e.g. 'Yes'/'No' -> 1/0)."""

    name = "target_copy"
    category = "L2"

    @classmethod
    def skip_reason(cls, table, target):
        return _too_few(int(table[target].notna().sum()), 10)

    def run(self, table, target, context):
        y = table[target]
        out = [] if _is_binary_or_categorical(y) else self._continuous(table, target)
        done = {f.column for f in out}
        for col in table.columns.drop(target):
            pair = table[[col, target]].dropna()
            if col in done or len(pair) < 10 or pair[col].nunique() < 2:
                continue
            if 2 * pair[col].nunique() > len(pair):
                continue  # values that hardly repeat pair up one to one by chance
            forward = pair.groupby(col, observed=True)[target].nunique().max()
            backward = pair.groupby(target, observed=True)[col].nunique().max()
            if forward == 1 and backward == 1 and pair[col].nunique() == y.nunique(dropna=True):
                out.append(
                    Finding(
                        col,
                        self.name,
                        self.category,
                        "block",
                        f"'{col}' is a one-to-one relabelling of the target '{target}'.",
                        {"rows_checked": len(pair), "distinct_values": int(pair[col].nunique())},
                    )
                )
        return out

    def _continuous(self, table, target):
        """For a numeric target: a column that is a (near) perfectly monotone function of it."""
        out = []
        for col in table.columns.drop(target):
            if not pd.api.types.is_numeric_dtype(table[col]) or pd.api.types.is_bool_dtype(
                table[col]
            ):
                continue
            pair = table[[col, target]].dropna()
            if len(pair) < 10 or pair[col].nunique() < 3:
                continue
            rho = abs(float(pair[col].corr(pair[target], method="spearman")))
            if rho > 0.999:
                out.append(
                    Finding(
                        col,
                        self.name,
                        self.category,
                        "block",
                        f"'{col}' rises and falls with the target '{target}' almost exactly (rank correlation {rho:.4f}).",
                        {"spearman": round(rho, 6), "rows_checked": len(pair)},
                    )
                )
        return out


# Tokens that name something only known after the outcome (whole tokens only).
POST_OUTCOME_TOKENS = {
    "cancelled",
    "canceled",
    "cancellation",
    "churned",
    "refund",
    "refunded",
    "chargeback",
    "outcome",
    "result",
    "resolved",
    "resolution",
    "closed",
    "terminated",
    "termination",
    "default",
    "defaulted",
    "writeoff",
    "collections",
    "label",
    "after",
    "post",
    "final",
}
TIME_TOKENS = {
    "date",
    "time",
    "timestamp",
    "datetime",
    "created",
    "updated",
    "modified",
    "at",
    "on",
}


class NameTokenCheck(Check):
    """Names that point at the target or at post-outcome information, matched as whole tokens."""

    name = "name_tokens"
    category = "L2"

    def run(self, table, target, context):
        out = []
        target_tokens = set(name_tokens(target)) - {"is", "has", "flag", "y"}
        for col in table.columns.drop(target):
            tokens = name_tokens(col)
            hits = sorted((set(tokens) & POST_OUTCOME_TOKENS) | (set(tokens) & target_tokens))
            if hits:
                out.append(
                    Finding(
                        col,
                        self.name,
                        self.category,
                        "warn",
                        f"'{col}' names {', '.join(repr(h) for h in hits)}, which suggests it is only known "
                        "after the outcome. Confirm it is available at prediction time.",
                        {"tokens": tokens, "matched": hits},
                    )
                )
            elif set(tokens) & {"date", "time", "timestamp", "datetime"} or (
                tokens[-1:] in (["at"], ["on"]) and len(tokens) > 1
            ):
                out.append(
                    Finding(
                        col,
                        self.name,
                        "L4",
                        "info",
                        f"'{col}' looks like a timestamp; use time-based splits if rows are ordered in time.",
                        {"tokens": tokens},
                    )
                )
        return out


class SingleFeatureCheck(Check):
    """One column alone predicts the target almost perfectly (3-fold CV, depth-3 tree)."""

    name = "single_feature_predictiveness"
    category = "L2"
    block_at = 0.98
    warn_at = 0.90

    @classmethod
    def skip_reason(cls, table, target):
        y = table[target].dropna()
        if not _is_binary_or_categorical(y):
            return _too_few(len(y), 20)
        if int((y.astype("string").value_counts() >= 3).sum()) < 2:
            return "it needs at least two target classes with 3 rows each"
        return None

    def run(self, table, target, context):
        data = (
            table
            if len(table) <= context.max_rows
            else table.sample(context.max_rows, random_state=context.seed)
        )
        data = data[data[target].notna()]
        y_raw = data[target]
        classify = _is_binary_or_categorical(y_raw)
        if classify:
            text = y_raw.astype("string")
            common = (text.map(text.value_counts()) >= 3).to_numpy(dtype=bool)
            data, text = data[common], text[common]  # a class of 1 or 2 rows cannot be in 3 folds
            y = pd.factorize(text)[0]
            if len(np.unique(y)) < 2:
                return []
            folds = StratifiedKFold(3, shuffle=True, random_state=context.seed)
        else:
            y = y_raw.to_numpy(dtype="float64")
            folds = KFold(3, shuffle=True, random_state=context.seed)
        metric = "roc_auc" if classify else "r2"
        out = []
        for col in data.columns.drop(target):
            if col in context.id_columns and not pd.api.types.is_numeric_dtype(data[col]):
                continue  # text IDs are already reported; their codes are arbitrary
            X = _as_numeric(data[col])
            if np.unique(X).size < 2:
                continue
            score = self._cv_score(X, y, classify, folds, context.seed)
            if score is None or score <= self.warn_at:
                continue
            severity = "block" if score > self.block_at else "warn"
            out.append(
                Finding(
                    col,
                    self.name,
                    self.category,
                    severity,
                    f"'{col}' alone predicts '{target}' with {metric} {score:.3f}. Real signals rarely do; "
                    "check it is not derived from the outcome.",
                    {
                        "metric": metric,
                        "score": round(score, 4),
                        "folds": 3,
                        "model": "decision tree, depth 3",
                        "rows": len(data),
                    },
                )
            )
        return out

    @staticmethod
    def _cv_score(X, y, classify, folds, seed) -> float | None:
        scores = []
        for fit_idx, val_idx in folds.split(X, y):
            if classify:
                model = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(
                    X[fit_idx], y[fit_idx]
                )
                prob = model.predict_proba(X[val_idx])
                classes = model.classes_
                if len(np.unique(y[val_idx])) < 2:
                    continue
                if len(classes) == 2:
                    scores.append(roc_auc_score(y[val_idx], prob[:, 1]))
                else:
                    full = np.zeros((len(val_idx), int(y.max()) + 1))
                    full[:, classes] = prob
                    present = np.unique(y[val_idx])
                    full = full[:, present] / np.clip(
                        full[:, present].sum(axis=1, keepdims=True), 1e-12, None
                    )
                    scores.append(
                        roc_auc_score(y[val_idx], full, multi_class="ovr", labels=present)
                    )
            else:
                model = DecisionTreeRegressor(max_depth=3, random_state=seed).fit(
                    X[fit_idx], y[fit_idx]
                )
                scores.append(r2_score(y[val_idx], model.predict(X[val_idx])))
        return float(np.mean(scores)) if scores else None


class DuplicateRowsCheck(Check):
    """Identical feature rows (IDs ignored): random splits put copies on both sides."""

    name = "duplicate_rows"
    category = "L1"
    warn_share = 0.05

    @classmethod
    def skip_reason(cls, table, target):
        return _too_few(len(table), 20)

    def run(self, table, target, context):
        features = table.drop(columns=[target, *context.id_columns])
        if features.shape[1] == 0 or len(features) < 20:
            return []
        dup_mask = features.duplicated(keep=False)
        share = float(dup_mask.mean())
        if share <= self.warn_share:
            return []
        conflicting = int(
            table[dup_mask]
            .groupby(list(features.columns), dropna=False, observed=True)[target]
            .nunique()
            .gt(1)
            .sum()
        )
        return [
            Finding(
                None,
                self.name,
                self.category,
                "warn",
                f"{share:.0%} of rows have an exact duplicate (ignoring IDs). A random split puts copies in both "
                "train and test, which inflates test scores.",
                {
                    "duplicated_rows": int(dup_mask.sum()),
                    "share": round(share, 4),
                    "duplicate_groups_with_different_targets": conflicting,
                },
            )
        ]


class GlobalNormalisationCheck(Check):
    """Continuous columns that look min-max scaled or z-scored on the whole file."""

    name = "global_normalisation"
    category = "L3"

    @classmethod
    def skip_reason(cls, table, target):
        return _too_few(len(table), 20)

    def run(self, table, target, context):
        out = []
        for col in table.columns.drop(target):
            s = table[col]
            if not pd.api.types.is_float_dtype(s):
                continue
            v = s.dropna()
            if len(v) < 20 or v.nunique() <= 2 or np.allclose(v, v.round()):
                continue
            lo, hi, mean, std = (
                float(v.min()),
                float(v.max()),
                float(v.mean()),
                float(v.std(ddof=0)),
            )
            minmax = abs(lo) < 1e-12 and abs(hi - 1.0) < 1e-9
            zscore = abs(mean) < 1e-9 and (
                abs(std - 1.0) < 1e-6 or abs(float(v.std(ddof=1)) - 1.0) < 1e-6
            )
            if minmax or zscore:
                kind = (
                    "min-max scaled to exactly [0, 1]"
                    if minmax
                    else "standardised to mean 0, std 1"
                )
                out.append(
                    Finding(
                        col,
                        self.name,
                        self.category,
                        "warn",
                        f"'{col}' is {kind} over the whole file, so test rows influenced the scaling. "
                        "Use the raw column; MLPilot fits scaling on training rows only.",
                        {"min": lo, "max": hi, "mean": round(mean, 12), "std": round(std, 12)},
                    )
                )
        return out


# --- Two-table checks (train rows and evaluation rows) used by the model audit (#184) -----------
# The model owner built the split, so these look at both tables. Plain functions with plain-number
# results: the audit wrappers in `ml/audit/checks/leakage.py` turn them into findings with a repro.


def _xy(table: pd.DataFrame, target: str, drop: set[str]):
    """Feature matrix, encoded target, classification flag and target-present mask of a table."""
    cols = [c for c in table.columns if c != target and c not in drop]
    X = np.hstack([_as_numeric(table[c]) for c in cols]) if cols else None
    y_raw = table[target]
    classify = _is_binary_or_categorical(y_raw)
    y = (
        pd.factorize(y_raw.astype("string"))[0]
        if classify
        else y_raw.to_numpy(dtype="float64", na_value=np.nan)
    )
    return X, y, classify, y_raw.notna().to_numpy()


def _fit_score(X_fit, y_fit, X_val, y_val, classify: bool, seed: int) -> float | None:
    """Fit a small boosted-tree model, score it on held-out rows (roc_auc or r2); None if undefined."""
    if len(y_fit) < 5 or len(y_val) < 2:
        return None
    if not classify:
        model_r = HistGradientBoostingRegressor(max_iter=50, random_state=seed).fit(X_fit, y_fit)
        return float(r2_score(y_val, model_r.predict(X_val)))
    model = HistGradientBoostingClassifier(max_iter=50, random_state=seed).fit(X_fit, y_fit)
    classes = model.classes_
    if len(classes) < 2 or set(np.unique(y_val)) != set(classes):
        return None
    prob = model.predict_proba(X_val)
    if len(classes) == 2:
        return float(roc_auc_score(y_val, prob[:, 1]))
    return float(roc_auc_score(y_val, prob, multi_class="ovr", labels=classes))


def _metric(table: pd.DataFrame, target: str) -> str:
    return "roc_auc" if _is_binary_or_categorical(table[target]) else "r2"


def model_score(
    table: pd.DataFrame, target: str, drop=(), seed: int = 0, max_rows: int = 20000
) -> tuple[str, float] | None:
    """3-fold CV score of a small boosted-tree model on all columns except `drop`, used to
    estimate a finding's impact (the score with and without a column). None if not defined."""
    data = table if len(table) <= max_rows else table.sample(max_rows, random_state=seed)
    X, y, classify, ok = _xy(data, target, set(drop))
    if X is None:
        return None
    X, y = X[ok], y[ok]
    if classify:
        counts = np.bincount(y)
        if len(counts) < 2 or counts.min() < 3:
            return None
        folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    else:
        folds = KFold(3, shuffle=True, random_state=seed)
    scores = [
        s
        for fit, val in folds.split(X, y)
        if (s := _fit_score(X[fit], y[fit], X[val], y[val], classify, seed)) is not None
    ]
    return (_metric(data, target), float(np.mean(scores))) if scores else None


def holdout_score(
    train: pd.DataFrame, test: pd.DataFrame, target: str, drop=(), seed: int = 0
) -> tuple[str, float] | None:
    """Score of a small boosted-tree model fitted on `train` and scored on `test` (same encoding)."""
    both = pd.concat([train, test], ignore_index=True)
    X, y, classify, ok = _xy(both, target, set(drop))
    if X is None:
        return None
    is_train = np.arange(len(both)) < len(train)
    fit, val = is_train & ok, ~is_train & ok
    score = _fit_score(X[fit], y[fit], X[val], y[val], classify, seed)
    return None if score is None else (_metric(both, target), score)


def _round_significant(x: pd.Series, digits: int = 3) -> pd.Series:
    v = x.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 10.0 ** (np.floor(np.log10(np.abs(v))) - (digits - 1))
        rounded = np.round(v / scale) * scale
    return pd.Series(np.where((v == 0) | ~np.isfinite(v), v, rounded), index=x.index)


def _row_keys(frame: pd.DataFrame, columns: list[str], near: bool) -> np.ndarray:
    """One hash per row. `near`: numbers rounded to 3 significant digits, text trimmed and lower-cased."""
    parts: dict[str, pd.Series] = {}
    for c in columns:
        s = frame[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            x = pd.Series(s.to_numpy(dtype="float64", na_value=np.nan), index=s.index)
            parts[c] = _round_significant(x) if near else x
        else:
            text = s.astype("string")
            parts[c] = text.str.strip().str.lower() if near else text
    return pd.util.hash_pandas_object(pd.DataFrame(parts), index=False).to_numpy()


def overlap_masks(
    train: pd.DataFrame, test: pd.DataFrame, target: str, id_column: str | None = None
) -> dict[str, Any]:
    """Which test rows have an exact / near copy among the training rows (IDs and target ignored),
    and which carry an entity ID that is also in the training rows."""
    ctx = Context()
    IdColumnCheck().run(train, target, ctx)
    ids = ctx.id_columns | ({id_column} if id_column else set())
    cols = [c for c in train.columns if c in test.columns and c != target and c not in ids]
    out: dict[str, Any] = {"id_columns_ignored": sorted(ids), "feature_columns": len(cols)}
    if cols and len(test):
        out["exact"] = np.isin(_row_keys(test, cols, False), _row_keys(train, cols, False))
        near = np.isin(_row_keys(test, cols, True), _row_keys(train, cols, True))
        out["near_only"] = near & ~out["exact"]
    if id_column:
        out["same_id"] = (
            test[id_column].notna().to_numpy()
            & test[id_column].isin(train[id_column].dropna()).to_numpy()
        )
    return out


def overlap_by_chance(
    train: pd.DataFrame, test: pd.DataFrame, ignore: set[str], target: str, seed: int = 0
) -> dict[str, float]:
    """The `overlap_masks` shares to expect with no copied row: every training column is shuffled
    on its own, which breaks real copies up. Near 0 with a continuous column, near 1 when a few
    categories are all there is (two people of the same plan and region are not one row)."""
    rng = np.random.default_rng(seed)
    cols = [c for c in train.columns if c in test.columns and c != target and c not in ignore]
    if not cols or not len(test):
        return {}
    mixed = pd.DataFrame({c: train[c].array.take(rng.permutation(len(train))) for c in cols})
    exact, near = (
        np.isin(_row_keys(test, cols, n), _row_keys(mixed, cols, n)) for n in (False, True)
    )
    return {"exact": float(exact.mean()), "near_only": float((near & ~exact).mean())}


def train_test_overlap(
    train: pd.DataFrame, test: pd.DataFrame, target: str, id_column: str | None = None
) -> dict[str, Any]:
    """Shares of test rows that are exact copies, near copies (only), or same-entity rows of train."""
    m = overlap_masks(train, test, target, id_column)
    out: dict[str, Any] = {
        "train_rows": len(train),
        "test_rows": len(test),
        "feature_columns": m["feature_columns"],
        "id_columns_ignored": m["id_columns_ignored"],
    }
    for key, name in (("exact", "exact_share"), ("near_only", "near_only_share")):
        if key in m:
            out[name] = float(m[key].mean())
    if "same_id" in m:
        out["id_column"] = id_column
        out["id_share"] = float(m["same_id"].mean())
        out["shared_ids"] = int(test.loc[m["same_id"], id_column].nunique())
    return out


def scaling_fitted_on_all(train: pd.DataFrame, test: pd.DataFrame, target: str) -> list[Finding]:
    """Columns that are standardised or min-max scaled over train and test together, but not over
    the training rows alone (a scaler fitted on training rows only leaves the training rows exact)."""
    both = pd.concat([train, test], ignore_index=True)
    on_train = {f.column for f in GlobalNormalisationCheck().run(train, target, Context())}
    out = []
    for f in GlobalNormalisationCheck().run(both, target, Context()):
        if f.column in on_train:
            continue
        t = train[f.column].dropna()
        kind = "min-max scaled to [0, 1]" if abs(f.evidence["min"]) < 1e-12 else "standardised"
        out.append(
            Finding(
                f.column,
                "preprocessing_fit_on_all",
                "L3",
                "warn",
                f"'{f.column}' is exactly {kind} over train and test together but not over the "
                "training rows alone, so the scaler was fitted on the test rows too.",
                {
                    **f.evidence,
                    "kind": kind,
                    "train_min": float(t.min()),
                    "train_max": float(t.max()),
                    "train_mean": round(float(t.mean()), 6),
                    "train_std": round(float(t.std(ddof=0)), 6),
                },
            )
        )
    return out


def _is_numeric_time(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _as_time(
    s: pd.Series, numeric: bool, dayfirst: bool | None = None, min_read: float = 0.95
) -> pd.Series | None:
    if numeric:
        return pd.Series(s.to_numpy(dtype="float64", na_value=np.nan), index=s.index)
    first = day_first(s) if dayfirst is None else dayfirst
    t = pd.to_datetime(s, errors="coerce", utc=True, format="mixed", dayfirst=first)
    return t if t.notna().mean() >= min_read else None


def _shared_day_first(a: pd.Series, b: pd.Series) -> bool:
    """One reading for two columns that are compared: a short one may hold no day above 12."""
    return day_first(pd.concat([a.astype("string"), b.astype("string")], ignore_index=True))


def time_interleaving(train: pd.DataFrame, test: pd.DataFrame, time_column: str) -> dict | None:
    """Share of test rows older than the newest training row (about 0 after a time-based split,
    close to 1 after a random split of time-ordered rows). None when the times cannot be read."""
    numeric = _is_numeric_time(train[time_column])
    first = not numeric and _shared_day_first(train[time_column], test[time_column])
    a = _as_time(train[time_column], numeric, first)
    b = _as_time(test[time_column], numeric, first)
    if a is None or b is None or a.notna().sum() == 0 or b.notna().sum() == 0:
        return None
    latest = a.max()
    return {
        "share_before_train_end": float((b.dropna() < latest).mean()),
        "train_latest": str(latest),
        "test_earliest": str(b.min()),
        "train_rows": int(a.notna().sum()),
        "test_rows": int(b.notna().sum()),
    }


def time_ordered_resplit(
    train: pd.DataFrame, test: pd.DataFrame, time_column: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same rows and sizes, split by time: the oldest rows train, the newest rows test."""
    both = pd.concat([train, test], ignore_index=True)
    key = _as_time(both[time_column], _is_numeric_time(train[time_column]))
    if key is None:
        raise ValueError(f"time column {time_column!r} cannot be read as times")
    ordered = both.loc[key.dropna().sort_values(kind="stable").index]
    n = round(len(ordered) * len(train) / (len(train) + len(test)))
    return ordered.iloc[:n], ordered.iloc[n:]


def post_outcome_signals(
    table: pd.DataFrame,
    target: str,
    time_column: str | None = None,
    skip=(),
    min_auc: float = 0.9,
) -> list[dict[str, Any]]:
    """Features that look recorded after the outcome. Two signals:

    - `populated_by_class`: for a two-class target, a column that is empty for (almost) one class
      and filled for the other. `auc` is how well "is it empty?" alone separates the classes.
    - `after_row_time`: a date column later than the row's own time (`time_column`).
    """
    out: list[dict[str, Any]] = []
    skipped = {target, time_column, *skip}
    y = table[target]
    classes = sorted(y.dropna().unique().tolist(), key=str)
    if len(classes) == 2:
        known = y.notna().to_numpy()
        y_bin = (y[known] == classes[1]).to_numpy().astype(int)
        for col in table.columns:
            missing = table[col].isna().to_numpy()
            if col in skipped or not 0 < missing[known].sum() < known.sum():
                continue
            auc = float(roc_auc_score(y_bin, missing[known]))
            strength = max(auc, 1 - auc)
            if strength < min_auc:
                continue
            filled = ~missing[known]
            filled_ones = int((filled & (y_bin == 1)).sum())
            cells = [
                [filled_ones, int(y_bin.sum()) - filled_ones],
                [int(filled.sum()) - filled_ones, int((~filled & (y_bin == 0)).sum())],
            ]
            if fisher_exact(cells)[1] > 0.01 / len(table.columns):
                continue  # one or two rows of a rare class can be empty by chance
            by_class = {
                str(c): round(float(missing[(y == c).to_numpy()].mean()), 4) for c in classes
            }
            out.append(
                {
                    "column": col,
                    "kind": "populated_by_class",
                    "auc": round(strength, 4),
                    "empty_share_by_class": by_class,
                    "rows": int(known.sum()),
                }
            )
    if time_column and not _is_numeric_time(table[time_column]):
        row_time = _as_time(table[time_column], False)
        for col in table.columns:
            if col in skipped or row_time is None or not looks_like_datetime(table[col]):
                continue
            first = day_first(table[col]) or _shared_day_first(table[col], table[time_column])
            when = _as_time(table[col], False, first, min_read=0.0)
            assert when is not None
            both = when.notna() & row_time.notna()
            if both.sum() < 20:
                continue
            share = float((when[both] > row_time[both]).mean())
            if share >= 0.05:
                out.append(
                    {
                        "column": col,
                        "kind": "after_row_time",
                        "share_after": round(share, 4),
                        "rows": int(both.sum()),
                    }
                )
    return out


DEFAULT_CHECKS: tuple[type[Check], ...] = (
    IdColumnCheck,  # first: other checks use the IDs it finds
    TargetCopyCheck,
    NameTokenCheck,
    SingleFeatureCheck,
    DuplicateRowsCheck,
    GlobalNormalisationCheck,
)


def scan(
    table: pd.DataFrame,
    target: str,
    checks: tuple[type[Check], ...] = DEFAULT_CHECKS,
    context: Context | None = None,
) -> list[Finding]:
    """Run every check. A check that crashes raises; failures are never hidden."""
    if target not in table.columns:
        raise ValueError(f"Target column '{target}' not found")
    context = context or Context()
    findings: list[Finding] = []
    for check in checks:
        findings.extend(check().run(table, target, context))
    # One row per column: keep the most severe finding first, the rest stay as evidence.
    order = {"block": 0, "warn": 1, "info": 2}
    return sorted(findings, key=lambda f: (order[f.severity], str(f.column)))


def flagged_columns(findings: list[Finding]) -> set[str]:
    return {f.column for f in findings if f.flagged and f.column is not None}
