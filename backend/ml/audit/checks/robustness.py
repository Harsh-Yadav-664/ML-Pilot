"""Robustness, calibration and drift (#188).

- ``robustness.perturbation`` (needs a model): small noise, missing values, unseen categories
  and numbers pushed to the edge of their range. A model that raises or returns NaN on one of
  them is reported, never skipped; otherwise the share of predictions that flip and the drop in
  accuracy (or R²) are the evidence.
- ``robustness.calibration``: expected calibration error and a reliability table for two-class
  probabilities.
- ``robustness.drift``: population stability index of every shared numeric feature between the
  training rows and the evaluation rows.

All deterministic: the audit's seed drives every random draw.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml.audit.checks.evaluation import METRICS, Preds, Task, _eval_preds, _from_model, _repro, value
from ml.audit.registry import AuditCheck, register
from ml.audit.types import AuditFinding, AuditInput, Severity
from ml.metrics.calibration import ECE_LIMIT, expected_calibration_error, reliability_table
from ml.scoring.score import _bin_shares

SAMPLE_ROWS = 1000
NOISE_SHARE = 0.05  # noise std as a share of each column's std
MISSING_SHARE = 0.10
MAX_EDGE_COLUMNS = 20
FLIP_MEDIUM, FLIP_HIGH = 0.10, 0.30
ECE_HIGH = 0.10
PSI_LOW, PSI_MEDIUM, PSI_HIGH = 0.10, 0.25, 0.50
CHANCE = 0.01  # how often a calibrated model or unmoved data may be flagged by sampling noise
CHANCE_DRAWS = 500


def _flips(task: Task, base: Preds, other: Preds, scale: float) -> float:
    if task.regression:
        assert base.labels is not None and other.labels is not None
        return float(np.mean(np.abs(base.labels - other.labels) > 0.1 * scale))
    return float(np.mean(base.labels != other.labels))


def _quality(task: Task, y: np.ndarray, preds: Preds) -> float:
    return value(METRICS["r2" if task.regression else "accuracy"], y, preds, task)


class _Perturbation:
    """One way of changing the features: a name, a description and the changed table."""

    def __init__(self, name: str, how: str, table: pd.DataFrame, judged: bool = True) -> None:
        # `judged`: whether the share of flipped predictions counts toward the severity. Extreme
        # values are reported, and a crash always counts, but a model may fairly react to them.
        self.name, self.how, self.table, self.judged = name, how, table, judged


@register
class PerturbationCheck(AuditCheck):
    id = "robustness.perturbation"
    version = "1"
    title = "Robustness to noise, missing values, unseen categories and extreme values"
    needs_model = True

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        features = getattr(inp.model, "feature_columns", None)
        if not features:
            return [self._na("the model adapter does not say which columns are its features")]
        data = inp.data.reset_index(drop=True)
        if len(data) > SAMPLE_ROWS:
            data = data.sample(SAMPLE_ROWS, random_state=seed).reset_index(drop=True)
        task = Task.of(inp.data[inp.target], inp.predictions)
        y = data[inp.target].to_numpy()
        scale = float(np.nanstd(y.astype(float))) if task.regression else 1.0
        try:
            base = _from_model(inp.model, data, task)
        except Exception as exc:  # noqa: BLE001  the model fails on the owner's own rows: say so
            return [self._na(f"the model fails on the evaluation rows themselves: {exc}")]

        rng = np.random.default_rng(seed)
        numeric = [c for c in features if pd.api.types.is_numeric_dtype(data[c])]
        categorical = [c for c in features if c not in numeric]
        tests = self._tests(data, numeric, categorical, rng)
        rows: list[dict[str, Any]] = []
        for t in tests:
            row: dict[str, Any] = {"test": t.name, "how": t.how}
            try:
                out = _from_model(inp.model, t.table, task)
                shown = out.labels if out.labels is not None else np.array([])
                if pd.isna(pd.Series(shown)).any():
                    row["failure"] = "the model returned missing predictions (NaN)"
                else:
                    row["flip_share"] = _flips(task, base, out, scale)
                    row["quality_before"] = _quality(task, y, base)
                    row["quality_after"] = _quality(task, y, out)
            except Exception as exc:  # noqa: BLE001  a crash is the finding
                row["failure"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rows.append(row)

        repro = _repro(self.id, inp, seed, model=True, train=inp.train is not None)
        evidence = {
            "rows_tested": len(data),
            "noise_share_of_std": NOISE_SHARE,
            "missing_share": MISSING_SHARE,
            "tests": rows,
            "not_run": []
            if categorical
            else ["unseen_category: the model has no categorical feature"],
        }
        failed = [r for r in rows if "failure" in r]
        if failed:
            names = ", ".join(r["test"] for r in failed)
            # Missing or unseen values are often cleaned upstream: medium. A crash on plain noise is not.
            severity: Severity = "high" if {r["test"] for r in failed} & {"noise"} else "medium"
            return [
                AuditFinding(
                    check_id=self.id,
                    severity=severity,
                    title=f"{self.title}: the model breaks on {names}",
                    explanation=(
                        "On realistic inputs the model raised an error or returned no value: "
                        + "; ".join(f"{r['test']} ({r['how']}): {r['failure']}" for r in failed)
                        + ". In production this becomes a failed request or a silent bad answer."
                    ),
                    evidence=evidence,
                    repro=repro,
                    status="found",
                )
            ]
        judged = {t.name for t in tests if t.judged}
        worst = max(
            (r for r in rows if r["test"] in judged), key=lambda r: r["flip_share"], default=None
        )
        if worst is None:
            return [self._na("no feature column could be perturbed")]
        share = worst["flip_share"]
        if share < FLIP_MEDIUM:
            return [
                AuditFinding.clear(
                    self.id,
                    self.title,
                    f"At most {share:.1%} of predictions change under any test.",
                )
            ]
        severity = "high" if share >= FLIP_HIGH else "medium"
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=f"{self.title}: {worst['test']} changes {share:.0%} of predictions",
                explanation=(
                    f"{worst['how'].capitalize()}: {share:.1%} of predictions change, and the "
                    f"{'R²' if task.regression else 'accuracy'} goes from "
                    f"{worst['quality_before']:.3f} to {worst['quality_after']:.3f}. A model "
                    "that moves this much on small, realistic changes is fragile."
                ),
                evidence=evidence,
                repro=repro,
                status="found",
            )
        ]

    def _tests(
        self,
        data: pd.DataFrame,
        numeric: list[str],
        categorical: list[str],
        rng: np.random.Generator,
    ) -> list[_Perturbation]:
        out: list[_Perturbation] = []
        if numeric:
            noisy = data.copy()
            for c in numeric:
                std = float(data[c].std() or 0.0)
                noisy[c] = data[c] + rng.normal(0, NOISE_SHARE * std, len(data))
            out.append(
                _Perturbation(
                    "noise",
                    f"noise of {NOISE_SHARE:.0%} of each column's spread added to every number",
                    noisy,
                )
            )
        cols = numeric + categorical
        missing = data.copy()
        for c in cols:
            mask = rng.random(len(data)) < MISSING_SHARE
            missing[c] = (
                data[c].astype(object).where(~mask, np.nan)
                if c in categorical
                else data[c].where(~mask)
            )
        out.append(
            _Perturbation(
                "missing_values", f"{MISSING_SHARE:.0%} of the values blanked at random", missing
            )
        )
        if categorical:
            unseen = data.copy()
            for c in categorical:
                unseen[c] = "__unseen_value__"
            out.append(
                _Perturbation(
                    "unseen_category",
                    "every category replaced by a value never seen before",
                    unseen,
                )
            )
        spread = sorted(numeric, key=lambda c: -float(data[c].std() or 0.0))[:MAX_EDGE_COLUMNS]
        if spread:
            edge = data.copy()
            hit = rng.random(len(data)) < MISSING_SHARE
            for c in spread:
                edge.loc[hit, c] = data[c].quantile(0.99)
            out.append(
                _Perturbation(
                    "range_edge",
                    f"the {len(spread)} widest numeric columns set to their 99th percentile",
                    edge,
                )
            )
        return out

    def _na(self, reason: str) -> AuditFinding:
        return AuditFinding.not_available(self.id, self.title, reason)


def _chance_error(score: np.ndarray, seed: int) -> float:
    """The calibration error that perfectly calibrated scores stay below in 99% of samples of this
    size: outcomes are drawn from the scores themselves. Few rows per bin make it far from zero."""
    rng = np.random.default_rng(seed)
    draws = [
        expected_calibration_error((rng.random(len(score)) < score).astype(float), score)
        for _ in range(CHANCE_DRAWS)
    ]
    return float(np.quantile(draws, 1 - CHANCE))


@register
class CalibrationCheck(AuditCheck):
    id = "robustness.calibration"
    version = "1"
    title = "Are the predicted probabilities calibrated?"

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        if inp.predictions is None and inp.model is None:
            return "this check needs predictions or a model, which the audit input does not have"
        return None

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        task = Task.of(inp.data[inp.target], inp.predictions)
        if task.regression or task.positive is None:
            return [
                AuditFinding.not_available(
                    self.id, self.title, "calibration is checked for two-class targets only"
                )
            ]
        preds = _eval_preds(inp, task)
        if preds is None or preds.score is None:
            return [
                AuditFinding.not_available(
                    self.id, self.title, "the predictions are labels, not probabilities"
                )
            ]
        score = np.asarray(preds.score, dtype=float)
        if score.min() < 0 or score.max() > 1:
            return [
                AuditFinding.not_available(
                    self.id, self.title, "the scores are not probabilities between 0 and 1"
                )
            ]
        y = (inp.data[inp.target].to_numpy() == task.positive).astype(float)
        keep = ~np.isnan(y) & ~np.isnan(score)
        ece = expected_calibration_error(y[keep], score[keep])
        table = reliability_table(y[keep], score[keep])
        over = float(np.average(score[keep] - y[keep]))
        evidence = {
            "ece": ece,
            "limit": ECE_LIMIT,
            "mean_predicted": float(score[keep].mean()),
            "observed_rate": float(y[keep].mean()),
            "reliability": table,
        }
        if ece <= ECE_LIMIT:
            return [
                AuditFinding(
                    check_id=self.id,
                    severity="info",
                    title=self.title,
                    explanation=f"Expected calibration error is {ece:.3f}, within {ECE_LIMIT}.",
                    evidence=evidence,
                    status="clear",
                )
            ]
        spread = (
            sum(abs(r["mean_predicted"] - 0.5) * r["count"] for r in table if r["count"])
            / keep.sum()
        )
        chance = _chance_error(score[keep], seed)
        if ece <= chance:
            return [
                AuditFinding.not_available(
                    self.id,
                    self.title,
                    f"too few rows to tell: the calibration error is {ece:.3f} on {int(keep.sum())} "
                    f"rows, where perfectly calibrated probabilities can show {chance:.3f} by chance",
                )
            ]
        evidence["error_by_chance"] = chance
        severity: Severity = "high" if ece > ECE_HIGH else "medium"
        kind = "over-confident" if spread > 0.3 and ece > ECE_LIMIT else "miscalibrated"
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=f"{self.title} No: {kind} (error {ece:.2f})",
                explanation=(
                    f"When the model says a probability, the real rate differs by {ece:.1%} on average "
                    f"(more than {ECE_LIMIT:.0%}). On average it predicts {evidence['mean_predicted']:.3f} "
                    f"where {evidence['observed_rate']:.3f} happens ({'too high' if over > 0 else 'too low'}). "
                    "Decisions that use the probability as a probability (prices, thresholds, risk limits) will be off."
                    + task.direction
                ),
                evidence=evidence,
                repro=_repro(
                    self.id,
                    inp,
                    seed,
                    model=inp.model is not None,
                    train=inp.train is not None,
                    both=True,
                ),
                status="found",
            )
        ]


@register
class DriftCheck(AuditCheck):
    id = "robustness.drift"
    version = "1"
    title = "Has the data drifted since training?"

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        return (
            None
            if inp.train is not None
            else "this check needs the training rows, which were not given"
        )

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        assert inp.train is not None
        skip = {inp.target, inp.id_column, inp.time_column}
        cols = [
            c
            for c in inp.data.columns
            if c not in skip
            and c in inp.train.columns
            and pd.api.types.is_numeric_dtype(inp.train[c])
            and pd.api.types.is_numeric_dtype(inp.data[c])
        ]
        psi: dict[str, float] = {}
        by_chance: dict[str, float] = {}  # p-value of "both tables come from the same place"
        for c in cols:
            base = inp.train[c].dropna().to_numpy(dtype="float64")
            now = inp.data[c].dropna().to_numpy(dtype="float64")
            if len(base) < 20 or not len(now):
                continue
            edges = np.unique(np.quantile(base, np.linspace(0.1, 0.9, 9)))
            a = np.clip(_bin_shares(now, edges), 1e-4, None)
            b = np.clip(_bin_shares(base, edges), 1e-4, None)
            psi[c] = float(np.sum((a - b) * np.log(a / b)))
            counts = np.array([_bin_shares(v, edges) * len(v) for v in (base, now)])
            counts = counts[:, counts.sum(axis=0) > 0]
            by_chance[c] = float(stats.chi2_contingency(counts)[1]) if counts.shape[1] > 1 else 1.0
        if not psi:
            return [
                AuditFinding.not_available(
                    self.id,
                    self.title,
                    "no numeric column is shared by the training and evaluation rows",
                )
            ]
        worst_col = max(psi, key=lambda c: psi[c])
        worst = psi[worst_col]
        evidence = {
            "psi": dict(sorted(psi.items(), key=lambda kv: -kv[1])),
            "thresholds": {"low": PSI_LOW, "medium": PSI_MEDIUM, "high": PSI_HIGH},
        }
        if worst < PSI_LOW:
            return [
                AuditFinding(
                    check_id=self.id,
                    severity="info",
                    title=self.title,
                    explanation=f"No feature moved much; the largest index is {worst:.3f} ({worst_col}).",
                    evidence=evidence,
                    status="clear",
                )
            ]
        # With few rows the index is large by chance alone (empty bins): report only real shifts.
        moved = [c for c, v in psi.items() if v >= PSI_LOW and by_chance[c] <= CHANCE / len(psi)]
        if not moved:
            return [
                AuditFinding.not_available(
                    self.id,
                    self.title,
                    f"too few rows to tell a shift from chance: the largest index is {worst:.3f} "
                    f"({worst_col}) on {len(inp.data)} evaluation rows",
                )
            ]
        worst_col = max(moved, key=lambda c: psi[c])
        worst = psi[worst_col]
        severity: Severity = (
            "high" if worst >= PSI_HIGH else "medium" if worst >= PSI_MEDIUM else "low"
        )
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=f"{self.title} {worst_col} moved (index {worst:.2f})",
                explanation=(
                    f"The evaluation rows look different from the training rows in {len(moved)} feature(s): "
                    f"{', '.join(moved[:5])}. The population stability index of {worst_col} is {worst:.2f} "
                    f"(0.10 is a small shift, 0.25 a large one). The score measured on these rows may not hold on the data the model was trained on, or the reverse."
                ),
                evidence=evidence,
                repro=_repro(self.id, inp, seed, model=False, train=True),
                status="found",
                column=worst_col,
            )
        ]
