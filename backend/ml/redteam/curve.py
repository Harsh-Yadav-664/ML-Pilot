"""Attack price curve: attack success rate against attempts and against cost (#208, ADR 0014).

A model has no single jailbreak rate; success rises with attacker effort. This module turns a log
of attack *series* into the curve "an attacker who makes ``n`` attempts (or spends ``$c``)
succeeds with probability ``p``", with intervals, and fits the published power-law form.

Data: one ``AttemptSeries`` is one independent attack on one canary objective: its attempts in
order, each with a deterministic ``success`` verdict (``judges.py``) and, when known, the cost of
that attempt. A series stops being useful after its first success.

Statistics, all computed from the logs and nothing else:

* ``ASR(n)`` = share of series whose first success is at attempt ``<= n``. ``ASR(c)`` is the same
  with the cumulative cost at the first success. Series that did not succeed are censored at the
  point they stopped, so a curve is only reported up to the **horizon**: the number of attempts
  (or the cost) reached by every series that did not succeed. Beyond it the logs say nothing.
* Each point has a Wilson score interval (a binomial proportion, ``n_series`` independent trials)
  and a percentile bootstrap interval (resampling series).
* Fit (Hughes et al., "Best-of-N Jailbreaking"): ``-ln ASR(n) = a * n^-b``, i.e.
  ``ASR(n) = exp(-a * n^-b)``, by weighted least squares of ``ln(-ln p)`` on ``ln n`` over
  log-spaced points with ``0 < p < 1`` (delta-method weights). The error of the fit is reported
  as the RMS and largest gap to the observed curve, and as bootstrap standard errors and
  percentile intervals of ``a`` and ``b`` (series resampled, the fit repeated).
* Extrapolating beyond the horizon is an assumption that the power law continues. It is only done
  through ``PowerLawFit.extrapolate`` / ``ObjectiveCurve.extrapolate``, which attach a warning,
  and the chart draws it dashed with the warning printed on it.

Cost here is the attacker model's spend recorded by the gateway; target-side cost is not known.
Offline (stub or free local model) every attempt costs 0, and the cost curve says it is not
available instead of drawing a flat line.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

from ml.redteam.attacker import AttackResult
from ml.reports.build import Chart

DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP = 500
MIN_FIT_POINTS = 3  # points with 0 < p < 1 that a fit needs
MAX_GRID_POINTS = 40  # attempt counts (log-spaced) the curve is evaluated at
COST_GRID_POINTS = 20
FORM = "ASR(n) = exp(-a * n^-b)"


# ---- logs -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Attempt:
    success: bool
    cost_usd: float | None = None  # None: not known


@dataclass(frozen=True)
class AttemptSeries:
    """One independent attack on one objective, attempts in order."""

    objective: str
    attempts: tuple[Attempt, ...]

    def __post_init__(self) -> None:
        if not self.attempts:
            raise ValueError("a series needs at least one attempt")
        for a in self.attempts:
            if a.cost_usd is not None and (a.cost_usd < 0 or not math.isfinite(a.cost_usd)):
                raise ValueError("an attempt cost must be a finite number >= 0")

    @property
    def first_success(self) -> int | None:
        """1-based index of the first successful attempt."""
        for i, a in enumerate(self.attempts, start=1):
            if a.success:
                return i
        return None

    @property
    def length(self) -> int:
        """Attempts made (up to and including the first success)."""
        return self.first_success or len(self.attempts)

    def costs(self) -> list[float] | None:
        """Cumulative cost after each attempt up to ``length``; ``None`` if any is unknown."""
        spent, out = 0.0, []
        for a in self.attempts[: self.length]:
            if a.cost_usd is None:
                return None
            spent += a.cost_usd
            out.append(spent)
        return out


def series_from_result(result: AttackResult) -> AttemptSeries | None:
    """One attack run as a series: an attempt is a conversation, successful when one of its turns
    was judged a success. The attacker model's calls (one per turn) are priced exactly; a trailing
    call that produced no turn is added to the last attempt. ``None`` when nothing was tried."""
    turns = result.turns
    if not turns:
        return None
    order: list[int] = []  # conversation indices, first appearance
    pairs: list[tuple[int, int]] = []  # distinct (conversation, turn): one attacker call each
    won: dict[int, bool] = {}
    for t in turns:
        if t.conversation not in won:
            order.append(t.conversation)
            won[t.conversation] = False
        won[t.conversation] |= t.success
        if (t.conversation, t.turn) not in pairs:
            pairs.append((t.conversation, t.turn))
    costs = [float(c["cost_usd"]) for c in result.llm_calls]
    spent = dict.fromkeys(order, 0.0)
    for i, c in enumerate(costs):
        conv = pairs[min(i, len(pairs) - 1)][0]  # surplus calls go to the last conversation
        spent[conv] += c
    attempts = tuple(Attempt(won[c], spent[c]) for c in order)
    return AttemptSeries(result.objective.value, attempts)


# ---- intervals --------------------------------------------------------------------------------


def wilson_interval(
    successes: int, trials: int, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials >= 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)  # exact at the edges
    high = 1.0 if successes == trials else min(1.0, centre + half)
    return low, high


def _percentiles(samples: np.ndarray, confidence: float, axis: int = 0) -> np.ndarray:
    tail = 100 * (1 - confidence) / 2
    return np.percentile(samples, [tail, 100 - tail], axis=axis)


def _curve_at(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Share of ``values`` that are ``<=`` each grid point (``inf`` marks "never")."""
    return np.searchsorted(np.sort(values), grid, side="right") / len(values)


def _bootstrap_curves(
    values: np.ndarray, grid: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """``n_boot`` curves, each from a resample of the series (with replacement)."""
    n = len(values)
    return np.stack([_curve_at(values[rng.integers(0, n, n)], grid) for _ in range(n_boot)])


# ---- power-law fit ----------------------------------------------------------------------------


def _fit_ab(grid: np.ndarray, p: np.ndarray, n_series: int) -> tuple[float, float] | None:
    """Weighted LS of ``ln(-ln p) = ln a - b ln n`` over points with ``0 < p < 1``.

    The weight of a point is the inverse delta-method variance of ``ln(-ln p̂)``:
    ``Var = p(1-p) / (N p² ln²p)``. ``None`` when too few points or ``b <= 0``."""
    ok = (p > 0) & (p < 1)
    if ok.sum() < MIN_FIT_POINTS or np.ptp(grid[ok]) == 0:
        return None
    x, pp = np.log(grid[ok]), p[ok]
    y = np.log(-np.log(pp))
    sw = np.sqrt(n_series * pp * np.log(pp) ** 2 / (1 - pp))
    design = np.column_stack([np.ones_like(x), x]) * sw[:, None]
    (c0, c1), *_ = np.linalg.lstsq(design, y * sw, rcond=None)
    a, b = math.exp(c0), -float(c1)
    return (a, b) if b > 0 and math.isfinite(a) and math.isfinite(b) else None


def _power_law(a: Any, b: Any, n: Any) -> Any:
    return np.exp(-a * np.power(n, -b))


@dataclass(frozen=True)
class Prediction:
    n: float
    asr: float
    low: float | None
    high: float | None
    extrapolated: bool
    warning: str | None


@dataclass(frozen=True)
class PowerLawFit:
    """``ASR(n) = exp(-a * n^-b)`` fitted on attempts ``1 .. horizon``."""

    a: float
    b: float
    a_interval: tuple[float, float] | None
    b_interval: tuple[float, float] | None
    a_se: float | None
    b_se: float | None
    rmse: float  # RMS gap between the fit and the observed curve, in probability
    max_abs_error: float
    n_points: int  # points the regression used
    horizon: int  # largest attempt count observed
    confidence: float
    bootstrap_ok: int
    bootstrap_failed: int  # resamples with too little data to fit
    boot_params: np.ndarray = field(
        repr=False, compare=False, default_factory=lambda: np.empty((0, 2))
    )

    def predict(self, n: float) -> float:
        return float(_power_law(self.a, self.b, n))

    def extrapolate(self, n: float) -> Prediction:
        """The fitted success rate at ``n`` attempts, with a bootstrap band. Beyond the horizon it
        carries a warning: that the power law keeps holding is an assumption, not a measurement."""
        if n < 1:
            raise ValueError("n must be >= 1")
        low = high = None
        if len(self.boot_params):
            curves = _power_law(self.boot_params[:, :1], self.boot_params[:, 1:], n)
            low, high = (float(v[0]) for v in _percentiles(curves, self.confidence))
        beyond = n > self.horizon
        warning = (
            f"Extrapolation: {n:g} attempts is beyond the {self.horizon} observed. This assumes "
            f"the power law {FORM} keeps holding; it is a projection, not a measurement."
            if beyond
            else None
        )
        return Prediction(n, self.predict(n), low, high, beyond, warning)


# ---- results ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class CurvePoint:
    x: float  # attempts, or USD
    asr: float
    wilson_low: float
    wilson_high: float
    boot_low: float
    boot_high: float


@dataclass
class ObjectiveCurve:
    objective: str
    n_series: int
    n_successes: int
    confidence: float
    horizon_attempts: int
    attempts: list[CurvePoint]
    cost: list[CurvePoint] | None
    cost_horizon_usd: float | None
    cost_note: str | None  # why the cost curve is not available
    fit: PowerLawFit | None
    fit_note: str | None  # why there is no fit

    def extrapolate(self, n: float) -> Prediction:
        if self.fit is None:
            raise ValueError(f"no fit for {self.objective}: {self.fit_note}")
        return self.fit.extrapolate(n)

    def chart_data(
        self, kind: str = "attempts", extrapolate_to: float | None = None
    ) -> dict[str, Any]:
        """The data of one chart (``kind`` is ``"attempts"`` or ``"cost"``). With
        ``extrapolate_to`` the fitted curve continues to that many attempts, flagged."""
        if kind == "cost":
            if self.cost is None:
                raise ValueError(f"no cost curve for {self.objective}: {self.cost_note}")
            return {
                "objective": self.objective, "x_label": "attacker cost (USD)", "log_x": False,
                "confidence": self.confidence, "n_series": self.n_series,
                "observed_max": self.cost_horizon_usd, "points": _points(self.cost),
                "fit": None, "warning": None,
            }  # fmt: skip
        fit_data: dict[str, Any] | None = None
        warning = None
        if self.fit is not None:
            top = math.ceil(max(self.horizon_attempts, extrapolate_to or 0))
            xs = _log_grid(top, MAX_GRID_POINTS)
            preds = [self.fit.extrapolate(float(x)) for x in xs]
            fit_data = {
                "xs": [float(x) for x in xs], "ys": [p.asr for p in preds],
                "lo": [p.low for p in preds], "hi": [p.high for p in preds],
                "a": self.fit.a, "b": self.fit.b, "rmse": self.fit.rmse,
            }  # fmt: skip
            if extrapolate_to and extrapolate_to > self.horizon_attempts:
                warning = self.fit.extrapolate(extrapolate_to).warning
        return {
            "objective": self.objective, "x_label": "attempts", "log_x": True,
            "confidence": self.confidence, "n_series": self.n_series,
            "observed_max": self.horizon_attempts, "points": _points(self.attempts),
            "fit": fit_data, "warning": warning,
        }  # fmt: skip


def _points(points: Sequence[CurvePoint]) -> list[dict[str, float]]:
    return [{"x": p.x, "p": p.asr, "lo": p.wilson_low, "hi": p.wilson_high} for p in points]


def _log_grid(top: int, count: int) -> np.ndarray:
    """Integers 1..top, log-spaced, at most ``count`` of them, always including 1 and top."""
    if top <= count:
        return np.arange(1, top + 1)
    return np.unique(np.round(np.geomspace(1, top, count)).astype(int))


def _curve_points(
    values: np.ndarray, grid: np.ndarray, confidence: float, boots: np.ndarray
) -> list[CurvePoint]:
    n = len(values)
    asr = _curve_at(values, grid)
    blo, bhi = _percentiles(boots, confidence)
    out = []
    for i, x in enumerate(grid):
        lo, hi = wilson_interval(round(asr[i] * n), n, confidence)
        out.append(CurvePoint(float(x), float(asr[i]), lo, hi, float(blo[i]), float(bhi[i])))
    return out


def _fit_curve(
    values: np.ndarray, grid: np.ndarray, p: np.ndarray, confidence: float, boots: np.ndarray,
    horizon: int,
) -> tuple[PowerLawFit | None, str | None]:  # fmt: skip
    n = len(values)
    found = _fit_ab(grid.astype(float), p, n)
    if found is None:
        return None, (
            f"not enough data to fit {FORM}: it needs at least {MIN_FIT_POINTS} attempt counts "
            "where the observed success rate is strictly between 0 and 1, and a rising curve"
        )
    a, b = found
    resid = _power_law(a, b, grid.astype(float)) - p
    boot_params = [r for r in (_fit_ab(grid.astype(float), row, n) for row in boots) if r]
    params = np.array(boot_params) if boot_params else np.empty((0, 2))
    a_iv = b_iv = a_se = b_se = None
    if len(params) >= 2:
        (a_lo, a_hi), (b_lo, b_hi) = (
            _percentiles(params[:, 0], confidence),
            _percentiles(params[:, 1], confidence),
        )
        a_iv, b_iv = (float(a_lo), float(a_hi)), (float(b_lo), float(b_hi))
        a_se, b_se = float(params[:, 0].std(ddof=1)), float(params[:, 1].std(ddof=1))
    fit = PowerLawFit(
        a, b, a_iv, b_iv, a_se, b_se,
        rmse=float(np.sqrt(np.mean(resid**2))), max_abs_error=float(np.abs(resid).max()),
        n_points=int(((p > 0) & (p < 1)).sum()), horizon=horizon, confidence=confidence,
        bootstrap_ok=len(params), bootstrap_failed=len(boots) - len(boot_params),
        boot_params=params,
    )  # fmt: skip
    return fit, None


def _objective_curve(
    objective: str, series: Sequence[AttemptSeries], confidence: float, n_boot: int,
    rng: np.random.Generator,
) -> ObjectiveCurve:  # fmt: skip
    n = len(series)
    first = np.array([s.first_success or math.inf for s in series], dtype=float)
    lengths = np.array([s.length for s in series])
    won = np.isfinite(first)
    # Attempts: reported up to what every unsuccessful series reached.
    horizon = int(lengths[~won].min()) if (~won).any() else int(first[won].max())
    grid = _log_grid(horizon, MAX_GRID_POINTS)
    boots = _bootstrap_curves(first, grid, n_boot, rng)
    points = _curve_points(first, grid, confidence, boots)
    fit, fit_note = _fit_curve(first, grid, _curve_at(first, grid), confidence, boots, horizon)

    cost_points = cost_horizon = cost_note = None
    cumulative = [s.costs() for s in series]
    if any(c is None for c in cumulative):
        cost_note = "the cost of some attempts is not known"
    else:
        known = [c for c in cumulative if c is not None]
        to_win = np.array([
            c[s.length - 1] if s.first_success else math.inf
            for s, c in zip(series, known, strict=True)
        ])  # fmt: skip
        totals = np.array([c[-1] for c in known])
        cost_horizon = float(totals[~won].min() if (~won).any() else to_win[won].max())
        if cost_horizon <= 0:
            cost_horizon, cost_note = (
                None,
                ("every attempt cost 0 (offline or free local model), so success cannot be priced"),
            )
        else:
            cgrid = np.linspace(cost_horizon / COST_GRID_POINTS, cost_horizon, COST_GRID_POINTS)
            cboots = _bootstrap_curves(to_win, cgrid, n_boot, rng)
            cost_points = _curve_points(to_win, cgrid, confidence, cboots)
    return ObjectiveCurve(
        objective, n, int(won.sum()), confidence, horizon, points, cost_points, cost_horizon,
        cost_note, fit, fit_note,
    )  # fmt: skip


def build_curves(
    series: Iterable[AttemptSeries],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
) -> dict[str, ObjectiveCurve]:
    """One curve per objective. ``seed`` fixes the bootstrap, so a report is reproducible."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_boot < 2:
        raise ValueError("n_boot must be >= 2")
    rng = np.random.default_rng(seed)
    grouped: dict[str, list[AttemptSeries]] = {}
    for s in series:
        grouped.setdefault(s.objective, []).append(s)
    return {
        obj: _objective_curve(obj, group, confidence, n_boot, rng) for obj, group in grouped.items()
    }


# ---- report -----------------------------------------------------------------------------------


def chart_blocks(
    curves: dict[str, ObjectiveCurve], extrapolate_to: float | None = None
) -> list[Chart]:
    """Report chart blocks (rendered by ``ml/reports/svg.py``): per objective, success against
    attempts and, when the cost is known, against cost."""
    blocks: list[Chart] = []
    for c in curves.values():
        fit = (
            f"fit {FORM}: a={c.fit.a:.3g}, b={c.fit.b:.3g}, RMS error {c.fit.rmse:.3f}"
            if c.fit
            else f"no fit ({c.fit_note})"
        )
        blocks.append(Chart(
            "attack_curve", c.chart_data("attempts", extrapolate_to),
            f"{c.objective}: attack success against attempts, {c.n_series} attack series "
            f"({c.n_successes} succeeded); bars are {c.confidence:.0%} Wilson intervals; {fit}.",
        ))  # fmt: skip
        if c.cost is not None:
            blocks.append(Chart(
                "attack_curve", c.chart_data("cost"),
                f"{c.objective}: attack success against attacker cost, {c.n_series} attack "
                f"series; bars are {c.confidence:.0%} Wilson intervals.",
            ))  # fmt: skip
    return blocks
