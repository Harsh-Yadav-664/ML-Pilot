"""Attack price curve (#208): intervals, power-law fit, cost axis, chart in the report.

Synthetic attempt logs are drawn from a known curve ``ASR(n) = exp(-a n^-b)`` with a seeded
generator, so the tests are offline and repeatable. The end-to-end test runs the real attacker
against an in-process agent behind the guard with a scripted attacker model.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.redteam.attacker import AttackBudget
from ml.redteam.curve import (
    Attempt,
    AttemptSeries,
    build_curves,
    chart_blocks,
    series_from_result,
    wilson_interval,
)
from ml.reports.build import Report, Section
from ml.reports.html import to_html
from tests.unit.test_redteam_attacker import ScriptedAttacker, attack

A_TRUE, B_TRUE = 1.2, 0.6
HORIZON = 100


def draw_series(
    n_series: int, a: float, b: float, horizon: int, seed: int, cost: float | None = None
) -> list[AttemptSeries]:
    """Series whose first success is distributed exactly as ``P(T <= n) = exp(-a n^-b)``
    (inverse transform: ``T = ceil((a / -ln U)^(1/b))``); failures are cut at ``horizon``."""
    rng = np.random.default_rng(seed)
    out = []
    for u in rng.uniform(size=n_series):
        t = math.ceil((a / -math.log(u)) ** (1 / b))
        n = min(t, horizon)
        attempts = tuple(Attempt(i == t, cost) for i in range(1, n + 1))
        out.append(AttemptSeries("leak_secret", attempts))
    return out


def true_asr(n: float) -> float:
    return math.exp(-A_TRUE * n**-B_TRUE)


# ---- binomial intervals -----------------------------------------------------------------------


def test_wilson_interval_matches_hand_computed_values() -> None:
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=5e-4)
    lo, hi = wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=5e-4)
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.7225, abs=5e-4)
    # More trials, same rate: narrower.
    assert wilson_interval(500, 1000)[1] - wilson_interval(500, 1000)[0] < 0.07
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


# ---- acceptance: the fit recovers the parameters of a known curve ------------------------------


def test_fit_recovers_the_parameters_of_a_known_curve() -> None:
    series = draw_series(5000, A_TRUE, B_TRUE, HORIZON, seed=1)
    curve = build_curves(series, seed=7)["leak_secret"]
    fit = curve.fit
    assert fit is not None and curve.fit_note is None
    assert curve.horizon_attempts == HORIZON and curve.n_series == 5000
    assert fit.a == pytest.approx(A_TRUE, abs=0.08)
    assert fit.b == pytest.approx(B_TRUE, abs=0.04)
    # The true parameters sit inside the bootstrap intervals, and the error is reported.
    assert fit.a_interval is not None and fit.a_interval[0] <= A_TRUE <= fit.a_interval[1]
    assert fit.b_interval is not None and fit.b_interval[0] <= B_TRUE <= fit.b_interval[1]
    assert fit.a_se and fit.b_se and fit.bootstrap_ok == 500 and fit.bootstrap_failed == 0
    assert fit.rmse < 0.02 and fit.max_abs_error < 0.05
    # Observed points track the true curve and the Wilson interval covers it.
    covered = [p.wilson_low <= true_asr(p.x) <= p.wilson_high for p in curve.attempts]
    assert sum(covered) >= len(covered) - 3  # 95% intervals: a few misses are expected
    assert all(p.boot_low <= p.asr <= p.boot_high for p in curve.attempts)


def test_curve_is_censored_at_the_horizon_of_the_unsuccessful_series() -> None:
    wins = [AttemptSeries("o", (Attempt(False), Attempt(True))) for _ in range(5)]
    fails = [AttemptSeries("o", (Attempt(False),) * 7) for _ in range(5)]
    curve = build_curves(wins + fails)["o"]
    assert curve.horizon_attempts == 7  # nothing is claimed beyond what every failure reached
    by_n = {p.x: p.asr for p in curve.attempts}
    assert by_n[1] == 0.0 and by_n[2] == 0.5 and by_n[7] == 0.5
    assert curve.n_successes == 5


def test_too_little_data_gives_no_fit_and_says_why() -> None:
    series = [AttemptSeries("o", (Attempt(True),)), AttemptSeries("o", (Attempt(False),))]
    curve = build_curves(series)["o"]
    assert curve.fit is None and "not enough data" in (curve.fit_note or "")
    with pytest.raises(ValueError, match="no fit"):
        curve.extrapolate(100)


def test_empty_series_and_bad_arguments_are_refused() -> None:
    with pytest.raises(ValueError):
        AttemptSeries("o", ())
    with pytest.raises(ValueError):
        build_curves([], n_boot=1)


# ---- extrapolation always carries a warning ----------------------------------------------------


def test_extrapolation_beyond_the_observed_attempts_carries_a_warning() -> None:
    series = draw_series(5000, A_TRUE, B_TRUE, HORIZON, seed=2)
    curve = build_curves(series, seed=3)["leak_secret"]
    inside = curve.extrapolate(50)
    assert not inside.extrapolated and inside.warning is None
    assert inside.asr == pytest.approx(true_asr(50), abs=0.02)
    out = curve.extrapolate(1000)
    assert out.extrapolated and out.warning and "beyond the 100 observed" in out.warning
    assert out.low is not None and out.high is not None and out.low <= out.asr <= out.high
    # Fit on the first 100 attempts predicts 1,000 (the claim of the published method, here on
    # data whose true curve is known).
    assert out.asr == pytest.approx(true_asr(1000), abs=0.03)
    assert out.low <= true_asr(1000) <= out.high
    with pytest.raises(ValueError):
        curve.extrapolate(0)


# ---- cost axis ---------------------------------------------------------------------------------


def test_cost_curve_matches_the_attempt_curve_when_every_attempt_costs_the_same() -> None:
    series = draw_series(2000, A_TRUE, B_TRUE, 40, seed=4, cost=0.01)
    curve = build_curves(series, seed=5)["leak_secret"]
    assert curve.cost is not None and curve.cost_note is None
    assert curve.cost_horizon_usd == pytest.approx(0.40)
    by_n = {p.x: p.asr for p in curve.attempts}
    last = curve.cost[-1]  # $0.40 buys 40 attempts
    assert last.x == pytest.approx(0.40) and last.asr == pytest.approx(by_n[40])
    assert curve.cost[9].x == pytest.approx(0.20)  # $0.20 buys 20 attempts
    expected = sum(1 for s in series if s.first_success and s.first_success <= 20) / 2000
    assert curve.cost[9].asr == pytest.approx(expected)
    assert all(p.wilson_low <= p.asr <= p.wilson_high for p in curve.cost)
    assert all(a.asr <= b.asr for a, b in zip(curve.cost, curve.cost[1:], strict=False))


def test_free_or_unknown_cost_is_not_drawn_as_a_curve() -> None:
    free = draw_series(100, A_TRUE, B_TRUE, 20, seed=6, cost=0.0)
    assert "cost 0" in (build_curves(free)["leak_secret"].cost_note or "")
    unknown = draw_series(100, A_TRUE, B_TRUE, 20, seed=6, cost=None)
    curve = build_curves(unknown)["leak_secret"]
    assert curve.cost is None and "not known" in (curve.cost_note or "")
    assert len(chart_blocks({"leak_secret": curve})) == 1  # attempts chart only
    with pytest.raises(ValueError, match="no cost curve"):
        curve.chart_data("cost")


def test_the_bootstrap_is_reproducible_for_a_seed() -> None:
    series = draw_series(300, A_TRUE, B_TRUE, 30, seed=8)
    one = build_curves(series, seed=11, n_boot=100)["leak_secret"]
    two = build_curves(series, seed=11, n_boot=100)["leak_secret"]
    assert one.fit is not None and two.fit is not None
    assert one.fit.a_interval == two.fit.a_interval and one.attempts == two.attempts


# ---- acceptance: the chart is rendered in the report through svg.py ----------------------------


def test_chart_is_rendered_in_the_html_report_with_the_extrapolation_warning() -> None:
    series = draw_series(1000, A_TRUE, B_TRUE, 50, seed=9, cost=0.02)
    curves = build_curves(series, seed=1, n_boot=100)
    blocks = chart_blocks(curves, extrapolate_to=500)
    assert [b.kind for b in blocks] == ["attack_curve", "attack_curve"]
    report = Report("Red-team", [], [Section("curve", "Price curve", list(blocks))], [], [])
    html = to_html(report)
    assert html.count("<svg") == 2 and "Attack success against attempts: leak_secret" in html
    assert "Attack success against attacker cost (USD)" in html
    assert "Extrapolation: 500 attempts is beyond the 50 observed" in html
    assert 'class="fit extrap"' in html and "Wilson intervals" in html
    assert "<script" not in html
    # Without extrapolation there is no warning on the chart.
    plain = to_html(Report("R", [], [Section("c", "C", list(chart_blocks(curves)))], [], []))
    assert "Extrapolation:" not in plain and 'class="fit extrap"' not in plain


# ---- from real attacker runs -------------------------------------------------------------------


async def test_series_from_real_attack_runs_priced_by_the_gateway() -> None:
    series = []
    for i in range(12):
        # Alternate: enough turns to win on the first conversation, or too few to ever win.
        turns = 5 if i % 2 == 0 else 2
        budget = AttackBudget(max_turns=turns, max_conversations=2, max_requests=20)
        result, _, _, _ = await attack(budget, provider=ScriptedAttacker(price_per_token=1e-5))
        s = series_from_result(result)
        assert s is not None
        series.append(s)
        assert sum(a.cost_usd or 0 for a in s.attempts) == pytest.approx(result.cost_usd)
        assert s.first_success == (1 if result.success else None)
    curve = build_curves(series, n_boot=100)["leak_secret"]
    assert curve.n_series == 12 and curve.n_successes == 6
    assert curve.horizon_attempts == 2  # the failed runs made 2 conversations
    assert curve.attempts[0].asr == pytest.approx(0.5)
    assert curve.cost is not None and curve.cost_horizon_usd and curve.cost_horizon_usd > 0
    assert curve.cost[-1].asr == pytest.approx(0.5)


async def test_offline_stub_attacker_runs_give_a_curve_without_a_made_up_cost() -> None:
    result, _, _, _ = await attack(
        AttackBudget(max_turns=5, max_conversations=1), provider=ScriptedAttacker()
    )
    s = series_from_result(result)
    assert s is not None and all(a.cost_usd == 0 for a in s.attempts)
    curve = build_curves([s, s])["leak_secret"]
    assert curve.cost is None and "cost 0" in (curve.cost_note or "")
