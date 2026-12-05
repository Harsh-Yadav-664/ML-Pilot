"""Two small inline SVG charts for the HTML report. No script, no external file.

The text in a chart is a name or a number the report already showed in its tables; the shapes
come from the stored values.
"""

from __future__ import annotations

import math
import textwrap
from datetime import datetime
from html import escape
from typing import Any

WIDTH = 640


def _day(text: str) -> float:
    return datetime.fromisoformat(text).timestamp() / 86400


def split_chart(data: dict[str, Any]) -> str:
    """The cutoffs on a date line, coloured by period."""
    days = [_day(c) for c in data["cutoffs"]]
    val, test = _day(data["val_from"]), _day(data["test_from"])
    lo, hi = min([*days, val, test]), max([*days, val, test])
    span = (hi - lo) or 1.0

    def x(d: float) -> float:
        return 20 + (WIDTH - 40) * (d - lo) / span

    parts = [
        f'<svg viewBox="0 0 {WIDTH} 70" role="img" aria-label="Cutoffs by period" class="chart">',
        f'<rect x="20" y="18" width="{x(val) - 20:.1f}" height="18" class="train"/>',
        f'<rect x="{x(val):.1f}" y="18" width="{x(test) - x(val):.1f}" height="18" class="val"/>',
        f'<rect x="{x(test):.1f}" y="18" width="{WIDTH - 20 - x(test):.1f}" height="18" class="test"/>',
    ]
    for d, cutoff in zip(days, data["cutoffs"], strict=True):
        parts.append(
            f'<line x1="{x(d):.1f}" x2="{x(d):.1f}" y1="14" y2="40" class="tick"><title>{escape(cutoff)}</title></line>'
        )
    parts += [
        '<text x="20" y="60" class="lbl">train</text>',
        f'<text x="{x(val):.1f}" y="60" class="lbl">validation</text>',
        f'<text x="{x(test):.1f}" y="60" class="lbl">test</text>',
        "</svg>",
    ]
    return "".join(parts)


def gains_chart(data: dict[str, Any]) -> str:
    """Each tested feature's mean gain with its interval; the dashed line is its margin."""
    rows = data["rows"]
    lows = [r["lo"] for r in rows] + [0.0]
    highs = [r["hi"] for r in rows] + [r["margin"] for r in rows] + [0.0]
    lo, hi = min(lows), max(highs)
    span = (hi - lo) or 1.0
    left, right, row_h = 190, WIDTH - 70, 26

    def x(v: float) -> float:
        return left + (right - left) * (v - lo) / span

    height = 20 + row_h * len(rows)
    parts = [
        f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="Paired gain per feature" class="chart">'
    ]
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="6" y2="{height - 8}" class="zero"/>')
    for i, r in enumerate(rows):
        y = 16 + row_h * i
        cls = "kept" if r["accepted"] else "not-kept"
        parts += [
            f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" class="lbl">{escape(r["name"])}</text>',
            f'<line x1="{x(r["lo"]):.1f}" x2="{x(r["hi"]):.1f}" y1="{y}" y2="{y}" class="ci {cls}"/>',
            f'<circle cx="{x(r["mean"]):.1f}" cy="{y}" r="4" class="dot {cls}"/>',
            f'<line x1="{x(r["margin"]):.1f}" x2="{x(r["margin"]):.1f}" y1="{y - 8}" y2="{y + 8}" class="margin"/>',
            f'<text x="{right + 10}" y="{y + 4}" class="lbl">{escape(r["label"])}</text>',
        ]
    parts.append("</svg>")
    return "".join(parts)


def attack_curve_chart(data: dict[str, Any]) -> str:
    """Attack success rate against attempts (log axis) or cost: the observed points with their
    Wilson intervals, the fitted power law with its bootstrap band, and any extrapolation beyond
    the observed range drawn dashed with its warning printed on the chart."""
    left, right, top, bottom = 52, WIDTH - 16, 14, 190
    height = bottom + 76
    pts, fit, observed = data["points"], data["fit"], data["observed_max"]
    xs = [p["x"] for p in pts] + (fit["xs"] if fit else [])
    lo_x, hi_x = min(xs), max(xs)
    log_x = data["log_x"] and lo_x > 0
    f = math.log if log_x else float
    span = (f(hi_x) - f(lo_x)) or 1.0

    def x(v: float) -> float:
        return left + (right - left) * (f(v) - f(lo_x)) / span

    def y(v: float) -> float:
        return bottom - (bottom - top) * v

    label = f"Attack success against {data['x_label']}: {data['objective']}"
    parts = [
        f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(label)}" class="chart">'
    ]
    for g in (0.0, 0.5, 1.0):
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="zero"/>'
        )
        parts.append(
            f'<text x="{left - 6}" y="{y(g) + 4:.1f}" text-anchor="end" class="lbl">{g:.0%}</text>'
        )
    if fit:
        inside = [i for i, v in enumerate(fit["xs"]) if v <= observed] or [0]
        beyond = [i for i, v in enumerate(fit["xs"]) if v >= observed]
        for idx, cls in ((inside, "band"), (beyond, "band extrap")):
            band = [i for i in idx if fit["lo"][i] is not None]
            if len(band) > 1:
                upper = [f"{x(fit['xs'][i]):.1f},{y(fit['hi'][i]):.1f}" for i in band]
                lower = [f"{x(fit['xs'][i]):.1f},{y(fit['lo'][i]):.1f}" for i in reversed(band)]
                parts.append(f'<polygon points="{" ".join(upper + lower)}" class="{cls}"/>')
        for idx, cls in ((inside, "fit"), (beyond, "fit extrap")):
            if len(idx) > 1:
                line = " ".join(f"{x(fit['xs'][i]):.1f},{y(fit['ys'][i]):.1f}" for i in idx)
                parts.append(f'<polyline points="{line}" class="{cls}"/>')
    for p in pts:
        parts += [
            f'<line x1="{x(p["x"]):.1f}" x2="{x(p["x"]):.1f}" y1="{y(p["lo"]):.1f}" y2="{y(p["hi"]):.1f}" class="ci kept"/>',
            f'<circle cx="{x(p["x"]):.1f}" cy="{y(p["p"]):.1f}" r="3" class="dot kept"><title>{p["x"]:.4g}: {p["p"]:.1%}</title></circle>',
        ]
    for v in sorted({lo_x, hi_x, observed}):
        parts.append(
            f'<text x="{x(v):.1f}" y="{bottom + 14}" text-anchor="middle" class="lbl">{v:.4g}</text>'
        )
    scale = " (log scale)" if log_x else ""
    parts.append(
        f'<text x="{(left + right) / 2}" y="{bottom + 28}" text-anchor="middle" class="lbl">'
        f"{escape(data['x_label'])}{scale}</text>"
    )
    for i, line in enumerate(textwrap.wrap(data.get("warning") or "", 100)):
        parts.append(
            f'<text x="{left}" y="{bottom + 44 + 13 * i}" class="warn">{escape(line)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)
