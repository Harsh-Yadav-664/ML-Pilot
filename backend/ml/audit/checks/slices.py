"""Slice discovery (#187): groups of rows where the model fails much more often than elsewhere.

A model with a good average can still fail for one region or product line. The search is a small
lattice (SliceLine style): every condition on one column, and every pair of conditions on two
different columns. A condition is a quartile bin of a number, or one of the most common values of
a category. Each slice is compared with the rest of the rows, one-sided ("is it worse inside?"),
and the p-values of all slices tested are corrected with Benjamini-Hochberg. A slice is reported
only if:

* it and the rest each have at least `min_rows` rows,
* its corrected p-value is at most `alpha`, and
* its error is at least `MIN_RATIO` times the error outside (a practical-size filter, not a test).

The loss per row is 0/1 (wrong class) for classification and the absolute error for regression.
Classification uses Fisher's exact test (hypergeometric tail) and Wilson/Newcombe intervals;
regression uses Welch's t-test and t intervals. The intervals are 95%, not corrected for the
search: the slice was picked because it looked bad, so they are optimistic. Deterministic: no
random numbers are used, so the seed has no effect.

`slices.sensitive_groups` shows the same numbers for every group of the attributes the user
declared sensitive (`AuditInput.sensitive_columns`), significant or not.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml.audit.checks.evaluation import Task
from ml.audit.registry import AuditCheck, register
from ml.audit.types import AuditFinding, AuditInput, Severity
from ml.validation.leakage import day_first

CONFIDENCE = 0.95
MIN_RATIO = 1.25  # inside error must be at least 1.25x the error outside
BINS = 4
MAX_CATEGORIES = 8  # most common values per column in the search; categorical = at most this many
MAX_CONDITIONS = 200  # bounds the pair search (memory); columns beyond it are listed as skipped
MAX_FINDINGS = 10
MAX_GROUPS = 50  # per sensitive attribute
CLASSIFICATION_MAX_CLASSES = 20
Z = float(stats.norm.ppf(0.5 + CONFIDENCE / 2))


class _Unavailable(Exception):
    """The check cannot run on this input; the message is the reason."""


# --- per-row loss ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Loss:
    values: np.ndarray  # one number per row, higher is worse
    classification: bool
    metric: str
    repro: list[str]  # pandas lines that define `loss` from `df`, `pred` and the target


def _numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s))


def _loss(inp: AuditInput) -> _Loss:
    y, pred, t = inp.data[inp.target], inp.predictions, inp.target
    assert pred is not None
    if y.isna().any() or pred.isna().to_numpy().any():
        raise _Unavailable("the target or the predictions have missing values")
    numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    if numeric and y.nunique() > CLASSIFICATION_MAX_CLASSES:
        if isinstance(pred, pd.DataFrame) or not pd.api.types.is_numeric_dtype(pred):
            raise _Unavailable("regression needs one numeric prediction column")
        values = np.abs(y.to_numpy(float) - pred.to_numpy(float))
        return _Loss(
            values,
            False,
            "mean_absolute_error",
            [f"loss = np.abs(df[{t!r}].to_numpy(float) - pred.to_numpy(float))"],
        )
    classes = sorted(y.unique().tolist(), key=str)
    if isinstance(pred, pd.DataFrame):  # one probability column per class
        if not {str(c) for c in pred.columns} <= {str(c) for c in classes}:
            raise _Unavailable("the prediction columns are not class names of the target")
        predicted = np.asarray(pred.columns.astype(str))[pred.to_numpy(float).argmax(axis=1)]
        wrong = predicted != y.astype(str).to_numpy()
        line = (
            f"loss = (np.asarray(pred.columns.astype(str))[pred.to_numpy(float).argmax(axis=1)]"
            f" != df[{t!r}].astype(str).to_numpy()).astype(float)"
        )
    elif set(pred.unique().tolist()) <= set(classes):  # predicted labels
        wrong = pred.to_numpy() != y.to_numpy()
        line = f"loss = (pred.to_numpy() != df[{t!r}].to_numpy()).astype(float)"
    elif len(classes) == 2 and _numeric(pred) and pred.between(0, 1).all():  # P(positive class)
        lo, hi = (_plain(c) for c in Task.of(y, pred).classes)
        wrong = np.where(pred.to_numpy(float) >= 0.5, hi, lo) != y.to_numpy()
        line = (
            f"loss = (np.where(pred.to_numpy(float) >= 0.5, {hi!r}, {lo!r})"
            f" != df[{t!r}].to_numpy()).astype(float)"
        )
    else:
        raise _Unavailable("the predictions are neither class labels nor probabilities")
    return _Loss(wrong.astype(float), True, "error_rate", [line])


# --- candidate conditions ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Condition:
    column: str
    expr: str  # a pandas boolean expression over `df`
    mask: np.ndarray
    spec: dict[str, Any]  # the same as data: `equals`, or `low` (included) and `high` (excluded)


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def _conditions(df: pd.DataFrame, column: str, max_categories: int) -> list[_Condition]:
    """Bins of a number or the most common values of a category; none for other column types."""
    s, ref = df[column], f"df[{column!r}]"
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
            return []
        values = s.value_counts().index[:max_categories]
        return [
            _Condition(
                column,
                f"({ref} == {_plain(v)!r})",
                (s == v).to_numpy(),
                {"column": column, "equals": _plain(v)},
            )
            for v in values
        ]
    if s.nunique() <= max_categories:
        return [
            _Condition(
                column,
                f"({ref} == {_plain(v)!r})",
                (s == v).to_numpy(),
                {"column": column, "equals": _plain(v)},
            )
            for v in sorted(s.dropna().unique())
        ]
    edges = [float(e) for e in np.unique(s.quantile(np.linspace(0, 1, BINS + 1)[1:-1]))]

    def spec(low: float | None, high: float | None) -> dict[str, Any]:
        return {"column": column, "low": low, "high": high}

    first = f"({ref} < {edges[0]!r})"
    out = [_Condition(column, first, (s < edges[0]).to_numpy(), spec(None, edges[0]))]
    for lo, hi in pairwise(edges):
        expr = f"(({ref} >= {lo!r}) & ({ref} < {hi!r}))"
        out.append(_Condition(column, expr, ((s >= lo) & (s < hi)).to_numpy(), spec(lo, hi)))
    last = f"({ref} >= {edges[-1]!r})"
    out.append(_Condition(column, last, (s >= edges[-1]).to_numpy(), spec(edges[-1], None)))
    return out


# --- statistics --------------------------------------------------------------------------------


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (valid for independent or positively dependent tests)."""
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def _wilson(p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    denom = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / denom
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denom
    return np.maximum(centre - half, 0), np.minimum(centre + half, 1)


@dataclass(frozen=True)
class _Tests:
    """Inside-versus-outside results for slices; one array entry per slice."""

    metric_in: np.ndarray
    metric_out: np.ndarray
    gap: np.ndarray
    gap_low: np.ndarray
    gap_high: np.ndarray
    in_low: np.ndarray
    in_high: np.ndarray
    p: np.ndarray  # one-sided: the error is larger inside


def _test(loss: _Loss, n: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> _Tests:
    """Compare the rows of each slice (count `n`, loss sum `s1`, squared sum `s2`) with the rest."""
    total_n, total1, total2 = len(loss.values), loss.values.sum(), (loss.values**2).sum()
    n_out, s1_out, s2_out = total_n - n, total1 - s1, total2 - s2
    m_in, m_out = s1 / n, s1_out / n_out
    gap = m_in - m_out
    if loss.classification:
        p = stats.hypergeom.sf(np.rint(s1) - 1, total_n, round(total1), n)
        in_low, in_high = _wilson(m_in, n)
        out_low, out_high = _wilson(m_out, n_out)  # Newcombe's interval for the difference
        gap_low = gap - np.sqrt((m_in - in_low) ** 2 + (out_high - m_out) ** 2)
        gap_high = gap + np.sqrt((in_high - m_in) ** 2 + (m_out - out_low) ** 2)
    else:
        v_in = np.maximum((s2 - s1**2 / n) / (n - 1), 0) / n  # variance of each mean
        v_out = np.maximum((s2_out - s1_out**2 / n_out) / (n_out - 1), 0) / n_out
        se = np.sqrt(np.maximum(v_in + v_out, 1e-24))
        df = se**4 / (
            np.maximum(v_in, 1e-30) ** 2 / (n - 1) + np.maximum(v_out, 1e-30) ** 2 / (n_out - 1)
        )
        p = stats.t.sf(gap / se, df)
        q = stats.t.ppf(0.5 + CONFIDENCE / 2, df)
        gap_low, gap_high = gap - q * se, gap + q * se
        half = stats.t.ppf(0.5 + CONFIDENCE / 2, n - 1) * np.sqrt(v_in)
        in_low, in_high = m_in - half, m_in + half
    return _Tests(m_in, m_out, gap, gap_low, gap_high, in_low, in_high, np.asarray(p, float))


def _severity(ratio: float) -> Severity:
    return "high" if ratio >= 2 else "medium" if ratio >= 1.5 else "low"


def _ratio(m_in: float, m_out: float) -> float | None:
    return None if m_out <= 0 else m_in / m_out


def _evidence(loss: _Loss, t: _Tests, k: int, n: int, n_out: int) -> dict[str, Any]:
    return {
        "metric": loss.metric,
        "rows_in": n,
        "rows_out": n_out,
        "metric_in": t.metric_in[k],
        "metric_out": t.metric_out[k],
        "metric_in_ci": [t.in_low[k], t.in_high[k]],
        "gap": t.gap[k],
        "gap_ci": [t.gap_low[k], t.gap_high[k]],
        "ci_level": CONFIDENCE,
        "ci_note": "not corrected for the search, so optimistic for the slices that were picked",
        "ratio": _ratio(float(t.metric_in[k]), float(t.metric_out[k])),
        "p_value": t.p[k],
    }


def _prefix(loss: _Loss) -> list[str]:
    return [
        "import datetime",  # a column of dates is filtered with datetime.date(...)
        "import numpy as np",
        "# df: your evaluation table; pred: the model's predictions, one per row of df, same order",
        *loss.repro,
    ]


def _slice_sums(loss: _Loss, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row count, loss sum and squared loss sum of every column (a slice) of a 0/1 matrix."""
    e = loss.values
    return masks.sum(0), e @ masks, (e**2) @ masks


# --- checks ------------------------------------------------------------------------------------


class _SliceCheck(AuditCheck):
    needs_predictions = True

    def __init__(self, min_rows: int = 30, alpha: float = 0.05) -> None:
        if min_rows < 2 or not 0 < alpha < 1:
            raise ValueError("min_rows must be at least 2 and alpha between 0 and 1")
        self.min_rows, self.alpha = min_rows, alpha

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        try:
            return self._run(inp)
        except _Unavailable as exc:
            return [AuditFinding.not_available(self.id, self.title, str(exc))]

    def _run(self, inp: AuditInput) -> list[AuditFinding]:
        raise NotImplementedError


def _partitions(inp: AuditInput) -> tuple[np.ndarray, np.ndarray, str]:
    """Split without labels. Keep time ties intact and purge shared entities."""
    size = len(inp.data)
    if inp.time_column:
        times = inp.data[inp.time_column]
        if not pd.api.types.is_numeric_dtype(times):
            times = pd.to_datetime(
                times, utc=True, errors="coerce", format="mixed", dayfirst=day_first(times)
            )
        if times.isna().any():
            return np.array([], int), np.array([], int), "unreadable time"
        cutoff = times.sort_values().iloc[size // 2]
        left = np.flatnonzero(times < cutoff)
        right = np.flatnonzero(times >= cutoff)
        mode = "later rows"
    else:
        order = np.random.default_rng(0).permutation(size)
        left, right = order[: size // 2], order[size // 2 :]
        mode = "fixed random halves"
    if inp.id_column:
        ids = inp.data[inp.id_column]
        if ids.isna().any():
            return np.array([], int), np.array([], int), "missing entity"
        if not inp.time_column:
            keys = ids.unique()
            selected = np.random.default_rng(0).permutation(len(keys))[: len(keys) // 2]
            train = ids.isin(keys[selected])
            left, right = np.flatnonzero(train), np.flatnonzero(~train)
        right = right[~ids.iloc[right].isin(ids.iloc[left]).to_numpy()]
        # Avoid counting correlated repeats as independent replication.
        right = right[~ids.iloc[right].duplicated().to_numpy()]
        mode += ", one observation per unseen entity"
    return left, right, mode


def _confirm(
    inp: AuditInput,
    loss: _Loss,
    masks: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    hits: list[int],
    minimum: int,
    alpha: float,
) -> dict[int, dict[str, Any]]:
    """Rank the entire covariate-defined family on discovery outcomes only.

    Testing only original hits would reuse confirmation outcomes in selection.
    The second-stage family is fixed before inspecting its losses.
    """
    left, right, mode = _partitions(inp)
    # Full screen enforces min_rows. Fisher is exact for sparse held-out counts.
    # Welch still needs the original sample floor for its approximation.
    if loss.classification:
        minimum = 2
    info = {
        k: {"partition": mode, "confirmed": False, "reason": "insufficient independent support"}
        for k in hits
    }
    if min(len(left), len(right)) < 2 * minimum:
        return info
    m = masks[left]
    e = loss.values[left]
    a, b = first, np.maximum(second, first)
    counts = (m.T @ m)[a, b]
    eligible = np.flatnonzero((counts >= minimum) & (len(left) - counts >= minimum))
    if not len(eligible):
        return info
    sums = ((m * e[:, None]).T @ m)[a, b]
    squares = ((m * e[:, None] ** 2).T @ m)[a, b]
    discovery = _test(replace(loss, values=e), counts[eligible], sums[eligible], squares[eligible])
    ranked = eligible[np.argsort(discovery.p, kind="stable")[:MAX_FINDINGS]]
    held = replace(loss, values=loss.values[right])
    for k in hits:
        record = info[k]
        record.update(
            discovery_rows=len(left), confirmation_rows=len(right), family_size=len(ranked)
        )
        if k not in ranked:
            record.update(reason="outside discovery shortlist")
            continue
        mask = (masks[right, a[k]] * masks[right, b[k]])[:, None]
        n, s1, s2 = _slice_sums(held, mask)
        record.update(inside=int(n[0]), outside=len(right) - int(n[0]))
        if min(n[0], len(right) - n[0]) < minimum:
            continue
        test = _test(held, n, s1, s2)
        p = min(1.0, float(test.p[0]) * len(ranked))
        effect = test.metric_in[0] >= MIN_RATIO * test.metric_out[0] and test.gap_low[0] > 0
        confirmed = bool(p <= alpha and effect)
        record.update(
            confirmed=confirmed,
            reason="replicated" if confirmed else "adjusted test or material gap not replicated",
            adjusted_p=p,
            gap=float(test.gap[0]),
            gap_ci=[test.gap_low[0], test.gap_high[0]],
        )
    return info


@register
class SliceDiscovery(_SliceCheck):
    id = "slices.discovery"
    version = "2"
    title = "Groups where the model fails"
    clear_explanation = (
        "No group of rows (one or two conditions) has an error rate that is significantly and "
        "materially higher than the rest, after correcting for the number of groups searched."
    )

    def _run(self, inp: AuditInput) -> list[AuditFinding]:
        loss = _loss(inp)
        conds: list[_Condition] = []
        skipped: list[str] = []
        for column in inp.data.columns.drop(inp.target):
            found = _conditions(inp.data, str(column), MAX_CATEGORIES)
            if len(conds) + len(found) > MAX_CONDITIONS:
                skipped.append(str(column))
            else:
                conds += found
        total = len(loss.values)
        usable = [c for c in conds if self.min_rows <= c.mask.sum() <= total - self.min_rows]
        if not usable:
            return [
                AuditFinding.not_available(
                    self.id,
                    self.title,
                    f"no condition splits the data into two parts of at least {self.min_rows} rows",
                )
            ]
        masks = np.column_stack([c.mask for c in usable]).astype(float)
        cols = np.array([c.column for c in usable])
        i, j = np.triu_indices(len(usable), 1)
        keep = cols[i] != cols[j]
        i, j = i[keep], j[keep]
        e = loss.values
        both = masks.T @ masks
        sums = (masks * e[:, None]).T @ masks, (masks * (e**2)[:, None]).T @ masks
        n_pair, s1_pair, s2_pair = both[i, j], sums[0][i, j], sums[1][i, j]
        n1, s1_1, s2_1 = _slice_sums(loss, masks)
        n = np.concatenate([n1, n_pair])
        s1, s2 = np.concatenate([s1_1, s1_pair]), np.concatenate([s2_1, s2_pair])
        first = np.concatenate([np.arange(len(usable)), i])
        second = np.concatenate([np.full(len(usable), -1), j])
        ok = (n >= self.min_rows) & (total - n >= self.min_rows)
        n, s1, s2, first, second = n[ok], s1[ok], s2[ok], first[ok], second[ok]
        t = _test(loss, n, s1, s2)
        p_adj = bh_adjust(t.p)
        with np.errstate(divide="ignore", invalid="ignore"):
            material = t.metric_in >= MIN_RATIO * t.metric_out
        hits = np.flatnonzero((p_adj <= self.alpha) & material & (t.gap > 0))
        single_hit = {int(first[k]): k for k in hits if second[k] < 0}
        chosen = []
        for h in hits:
            if second[h] >= 0:  # a pair is kept only if clearly worse than a significant parent
                parents = [single_hit[x] for x in (first[h], second[h]) if int(x) in single_hit]
                if any(t.metric_in[h] < MIN_RATIO * t.metric_in[q] for q in parents):
                    continue
            chosen.append(int(h))
        chosen.sort(key=lambda k: (p_adj[k], -t.gap[k]))
        out = []
        selected = chosen[:MAX_FINDINGS]
        confirmation = (
            _confirm(inp, loss, masks, first, second, selected, self.min_rows, self.alpha)
            if selected
            else {}
        )
        for k in selected:
            parts = [usable[first[k]]] + ([usable[second[k]]] if second[k] >= 0 else [])
            finding = self._finding(loss, t, p_adj, k, int(n[k]), total, parts, len(n), skipped)
            details = confirmation[k]
            finding.evidence.update(confirmation=details, screen_severity=finding.severity)
            finding.explanation += f" Confirmation ({details['partition']}): {details['reason']}. This measures subgroup error, not leakage."
            if not details["confirmed"]:
                finding.title = f"Exploratory subgroup of {int(n[k])} rows needs validation"
                if finding.severity == "high":
                    finding.severity = "medium"
            out.append(finding)
        return out

    def _finding(
        self,
        loss: _Loss,
        t: _Tests,
        p_adj: np.ndarray,
        k: int,
        n: int,
        total: int,
        parts: list[_Condition],
        tested: int,
        skipped: list[str],
    ) -> AuditFinding:
        expr = " & ".join(c.expr for c in parts)
        ev = _evidence(loss, t, k, n, total - n)
        ev.update(
            filter=expr,
            conditions=[c.spec for c in parts],
            columns=[c.column for c in parts],
            p_adjusted=p_adj[k],
            slices_tested=tested,
            alpha=self.alpha,
            min_rows=self.min_rows,
            share_of_rows=n / total,
            columns_skipped=skipped,
        )
        what = loss.metric.replace("_", " ")
        explanation = (
            f"On {n} of {total} rows ({n / total:.0%}) the {what} is {t.metric_in[k]:.3g} against "
            f"{t.metric_out[k]:.3g} on the other rows (gap {t.gap[k]:.3g}, 95% interval "
            f"{t.gap_low[k]:.3g} to {t.gap_high[k]:.3g}). The p-value after correcting for the "
            f"{tested} groups searched is {p_adj[k]:.2g}."
        )
        repro = "\n".join(
            [
                *_prefix(loss),
                f"mask = ({expr}).to_numpy()",
                f"assert mask.sum() == {n}, 'not reproduced'",
                "print(mask.sum(), loss[mask].mean(), loss[~mask].mean())  # inside vs outside",
            ]
        )
        return AuditFinding(
            check_id=self.id,
            severity=_severity(ev["ratio"] if ev["ratio"] is not None else np.inf),
            title=f"Model fails on a group of {n} rows ({n / total:.0%} of the data)",
            explanation=explanation,
            evidence=ev,
            repro=repro,
            status="found",
            column=parts[0].column if len(parts) == 1 else None,
        )


@register
class SensitiveGroups(_SliceCheck):
    id = "slices.sensitive_groups"
    title = "Accuracy by sensitive group"

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        if not inp.sensitive_columns:
            return "no sensitive attributes were declared (AuditInput.sensitive_columns)"
        return super().missing(inp)

    def _run(self, inp: AuditInput) -> list[AuditFinding]:
        loss = _loss(inp)
        groups = [
            (column, c)
            for column in inp.sensitive_columns
            for c in _conditions(inp.data, column, MAX_GROUPS)
        ]
        if not groups:
            return [
                AuditFinding.not_available(
                    self.id, self.title, "the declared columns have no groups to compare"
                )
            ]
        total = len(loss.values)
        n, s1, s2 = _slice_sums(loss, np.column_stack([c.mask for _, c in groups]).astype(float))
        ok = (n >= self.min_rows) & (total - n >= self.min_rows)
        if not ok.any():
            return [
                AuditFinding.not_available(
                    self.id,
                    self.title,
                    f"no group of a declared attribute has at least {self.min_rows} rows",
                )
            ]
        t = _test(loss, n[ok], s1[ok], s2[ok])
        p_adj = bh_adjust(t.p)
        with np.errstate(divide="ignore", invalid="ignore"):
            flagged = (p_adj <= self.alpha) & (t.metric_in >= MIN_RATIO * t.metric_out)
        rows, pos = [], 0
        for idx, (column, c) in enumerate(groups):
            row: dict[str, Any] = {"attribute": column, "filter": c.expr, "rows": int(n[idx])}
            if ok[idx]:
                row |= _evidence(loss, t, pos, int(n[idx]), total - int(n[idx]))
                row |= {"p_adjusted": p_adj[pos], "significantly_worse": bool(flagged[pos])}
                pos += 1
            else:
                row["note"] = f"fewer than {self.min_rows} rows (or rows outside): not assessed"
            rows.append(row)
        worst = [r for r in rows if r.get("significantly_worse")]
        severity: Severity = "info"
        if worst:
            severity = _severity(
                max(r["ratio"] if r["ratio"] is not None else np.inf for r in worst)
            )
        names = ", ".join(inp.sensitive_columns)
        lines = [f"    {r['filter']!r}: {r['filter']}," for r in rows]
        repro = "\n".join(
            [
                *_prefix(loss),
                "groups = {",
                *lines,
                "}",
                "for name, mask in groups.items():",
                "    m = mask.to_numpy()",
                "    print(name, m.sum(), loss[m].mean(), loss[~m].mean())  # inside vs outside",
            ]
        )
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=f"Model {loss.metric.replace('_', ' ')} by group of {names}",
                explanation=(
                    f"{len(worst)} of {int(ok.sum())} assessed groups are significantly worse "
                    f"than the rest (corrected for the groups compared, p <= {self.alpha}). "
                    "The table lists every group, significant or not."
                ),
                evidence={
                    "metric": loss.metric,
                    "attributes": list(inp.sensitive_columns),
                    "groups": rows,
                    "groups_assessed": int(ok.sum()),
                    "significantly_worse": len(worst),
                    "alpha": self.alpha,
                    "min_rows": self.min_rows,
                },
                repro=repro,
                status="found",
            )
        ]
