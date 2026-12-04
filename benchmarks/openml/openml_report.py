"""``benchmarks/openml/RESULTS.md`` from the result files of real runs (issues #67 and #197).

The tables are computed from ``<results>/<id>-<name>/<method>_seed<n>.json`` and from nothing else:
no number is typed in. A method with no ok result on a dataset shows why: "not available: reason"
(it cannot do the task), "failed: error", or "not run" (no file).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openml_harness import CPU_USD_PER_HOUR, METHODS, PRIMARY

Records = dict[str, list[dict[str, Any]]]  # method -> runs on one dataset


def collect(results: Path) -> list[dict[str, Any]]:
    records = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(results.glob("*/*_seed*.json"))
    ]
    if not records:
        raise FileNotFoundError(f"no result files under {results}")
    return records


def mean_std(values: list[float], digits: int = 4) -> str:
    """``mean ± std`` (sample standard deviation); the std needs two or more seeds."""
    mean = statistics.fmean(values)
    if len(values) < 2:
        return f"{mean:.{digits}f} (1 seed)"
    return f"{mean:.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def _ok(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in runs if r["status"] == "ok"]


def _by_seed(
    runs: list[dict[str, Any]], pick: Callable[[dict[str, Any]], float]
) -> dict[int, float]:
    return {int(r["seed"]): pick(r) for r in _ok(runs)}


def _why(runs: list[dict[str, Any]]) -> str:
    """The cell of a method with no ok run."""
    if not runs:
        return "not run"
    bad = [r for r in runs if r["status"] == "failed"]
    if bad:
        return "failed: " + "; ".join(sorted({str(r.get("error"))[:70] for r in bad}))
    return "not available: " + "; ".join(sorted({str(r.get("reason"))[:90] for r in runs}))


def _score(task: str) -> Callable[[dict[str, Any]], float]:
    metric = PRIMARY[task][0]
    return lambda r: float(r["test"][metric])


def table(
    by_dataset: dict[str, Records],
    tasks: dict[str, str],
    methods: list[str],
    pick: Callable[[str], Callable[[dict[str, Any]], float]],
    fmt: Callable[[list[float]], str],
    higher_is_better: Callable[[str], bool],
    metric_column: bool = False,
) -> list[str]:
    """One row per dataset, one column per method; the best mean of a row is bold, in the
    direction ``higher_is_better`` gives for the row's task. ``metric_column`` adds the metric."""
    head = "| Dataset | " + ("Metric | " if metric_column else "")
    lines = [
        head + " | ".join(METHODS[m] for m in methods) + " |",
        "|---|" + ("---|" if metric_column else "") + "---|" * len(methods),
    ]
    for name, runs in by_dataset.items():
        values = {m: [pick(tasks[name])(r) for r in _ok(runs.get(m, []))] for m in methods}
        means = {m: statistics.fmean(v) for m, v in values.items() if v}
        higher = higher_is_better(tasks[name])
        best = (max if higher else min)(means.values()) if means else None
        cells = []
        for m in methods:
            if not values[m]:
                cells.append(_why(runs.get(m, [])))
                continue
            text = fmt(values[m])
            n_bad = len(runs[m]) - len(values[m])
            if means[m] == best:
                text = f"**{text}**"
            cells.append(text + (f" ({n_bad} failed)" if n_bad else ""))
        metric = ""
        if metric_column:
            metric = f"{PRIMARY[tasks[name]][0]} ({'higher' if higher else 'lower'} is better) | "
        lines.append(f"| {name} | {metric}" + " | ".join(cells) + " |")
    return lines


def score_table(
    by_dataset: dict[str, Records], tasks: dict[str, str], methods: list[str]
) -> list[str]:
    """The primary score per dataset (ROC-AUC higher, log loss and RMSE lower is better)."""
    return table(
        by_dataset,
        tasks,
        methods,
        _score,
        mean_std,
        lambda task: PRIMARY[task][1],
        metric_column=True,
    )


def total_row(
    by_dataset: dict[str, Records],
    methods: list[str],
    pick: Callable[[dict[str, Any]], float],
    fmt: str,
) -> str:
    """Per method, the sum of the per-dataset means over the datasets it ran on."""
    cells = []
    for m in methods:
        sums = [
            statistics.fmean(pick(r) for r in _ok(runs[m]))
            for runs in by_dataset.values()
            if _ok(runs.get(m, []))
        ]
        n = len(sums)
        cells.append(f"{sum(sums):{fmt}} ({n} of {len(by_dataset)} datasets)" if n else "")
    return "| **Total** | " + " | ".join(cells) + " |"


def resource_table(
    by_dataset: dict[str, Records], tasks: dict[str, str], methods: list[str], key: str, fmt: str
) -> list[str]:
    """Wall time, CPU-hours or cost per dataset and method (lower is better), with a total row."""

    def pick(_task: str) -> Callable[[dict[str, Any]], float]:
        return lambda r: float(r["resources"][key])

    lines = table(
        by_dataset,
        tasks,
        methods,
        pick,
        lambda v: f"{statistics.fmean(v):{fmt}}",
        lambda _task: False,
    )
    return [*lines, total_row(by_dataset, methods, pick(""), fmt)]


def versus(
    by_dataset: dict[str, Records], tasks: dict[str, str], other: str, ours: str = "mlpilot"
) -> list[str]:
    """MLPilot (``ours``) against ``other``, seed by seed on the same split. The gap is signed so
    that a positive number always means MLPilot is better (lower loss for log loss and RMSE)."""
    rows: list[tuple[str, float, float, int, int, float | None]] = []
    for name, runs in by_dataset.items():
        pick = _score(tasks[name])
        sign = 1.0 if PRIMARY[tasks[name]][1] else -1.0
        a, b = _by_seed(runs.get(ours, []), pick), _by_seed(runs.get(other, []), pick)
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        gaps = [sign * (a[s] - b[s]) for s in seeds]
        cpu_a = [r["resources"]["cpu_seconds"] for r in _ok(runs[ours])]
        cpu_b = [r["resources"]["cpu_seconds"] for r in _ok(runs[other])]
        ratio = (
            statistics.fmean(cpu_b) / statistics.fmean(cpu_a) if statistics.fmean(cpu_a) else None
        )
        rows.append(
            (
                name,
                statistics.fmean(gaps),
                statistics.pstdev(gaps),
                sum(g > 0 for g in gaps),
                len(gaps),
                ratio,
            )
        )
    if not rows:
        return []
    lines = [
        (
            f"| Dataset | {"MLPilot" if ours == "mlpilot" else METHODS[ours]} better than {METHODS[other]} by (mean ± std over seeds; "
            "negative = MLPilot loses) | Seeds where MLPilot is better | CPU time of the other ÷ "
            "MLPilot's |"
        ),
        "|---|---|---|---|",
    ]
    for name, mean, std, wins, n, ratio in rows:
        r = f"{ratio:.1f}x" if ratio is not None else "n/a"
        lines.append(f"| {name} | {mean:+.4f} ± {std:.4f} | {wins} of {n} | {r} |")
    better = sum(mean > 0 for _, mean, *_ in rows)
    lines.append(
        f"| **{len(rows)} datasets with both** | | MLPilot better on {better}, worse or equal on "
        f"{len(rows) - better} (by the mean) | |"
    )
    return lines


def llm_line(by_dataset: dict[str, Records]) -> str:
    runs = [r for d in by_dataset.values() for r in _ok(d.get("mlpilot", [])) if r.get("llm")]
    if not runs:
        return "- LLM: no mlpilot run."
    answered = [r for r in runs if r["llm"]["answered"]]
    accepted = sum(len(r["agent"]["accepted"]) for r in runs)
    if not answered:
        return (
            f"- LLM: none of the {len(runs)} mlpilot runs was answered by a model (offline stub): "
            f"no feature was proposed, the LLM cost is $0, and `mlpilot` is the MLPilot baseline run "
            f"through the loop. What is measured is the builder's baseline, **not** the LLM feature "
            f"search."
        )
    cost = sum(r["llm"]["cost_usd_estimated"] for r in runs)
    models = sorted({m for r in answered for m in r["llm"]["answered_by"]})
    return (
        f"- LLM: {len(answered)} of {len(runs)} mlpilot runs were answered by {', '.join(models)}; "
        f"{accepted} features accepted in total; estimated cost ${cost:.4f} in total "
        f"(the gateway counts words, not tokens)."
    )


def budgets_line(records: list[dict[str, Any]]) -> list[str]:
    ok = _ok(records)
    out = []
    ag = [r["engine"] for r in ok if r["method"].startswith("ag_")]
    if ag:
        out.append(
            f"- AutoGluon {ag[0]['version']}: one fit per run with a time limit of "
            f"{ag[0]['time_limit_seconds']} s, presets `medium_quality` and `best_quality`, "
            f"eval metric ROC-AUC / log loss / RMSE by task, fitted on train + validation rows; its "
            "own seed is its default."
        )
    tuned = [r["engine"] for r in ok if r["method"] == "lgbm_tuned"]
    if tuned:
        out.append(
            f"- Tuned LightGBM: random search, at most {tuned[0]['trials_budget']} trials and "
            f"{tuned[0]['tune_seconds_budget']:.0f} s; the first trial is the library defaults; each trial is "
            "fitted on the train rows and early-stopped and scored on the validation rows only; the "
            "winner is refit on train + validation. The test rows are never used for tuning."
        )
    budgeted = [r["engine"] for r in ok if r["method"] == "mlpilot_budget"]
    if budgeted:
        limits = sorted({e["time_budget_seconds"] for e in budgeted})
        fits = [len(e["model_search"]["trials"]) for e in budgeted]
        stops = sorted({e["model_search"]["stop_reason"] for e in budgeted})
        out.append(
            f"- MLPilot budgeted search (#199): a time budget of {', '.join(f'{b:.0f}' for b in limits)} s "
            "for the whole build (the loop may use half; the model search the rest). The search "
            "fits LightGBM and CatBoost configurations by successive halving on the train rows, stops "
            "each early and ranks them on the validation rows (PR-AUC), averages the best 1 to 3 and "
            f"refits them on train + validation; {min(fits)} to {max(fits)} fits per run; the search "
            f"ended by: {', '.join(stops)}. The test rows are scored once, after it."
        )
    ti = [r["engine"] for r in ok if r["method"] == "tabicl"]
    if ti:
        out.append(
            f"- TabICL {ti[0]['version']}: pretrained weights (BSD-3-Clause, downloaded from Hugging Face), run on the CPU."
        )
    else:
        out.append(
            "- TabICL: not available in this run (not installed or not supported for the task)."
        )
    return out


def render(records: list[dict[str, Any]]) -> str:
    env = next(
        (r["environment"] for r in records if r["status"] == "ok"), records[0]["environment"]
    )
    groups: dict[str, Records] = {}
    meta: dict[str, dict[str, Any]] = {}
    tasks: dict[str, str] = {}
    for r in sorted(records, key=lambda r: (str(r["task"]), str(r["dataset"]["name"]))):
        d = r["dataset"]
        name = f"{d['name']} ({d['id']})"
        meta[name], tasks[name] = d, str(r["task"])
        groups.setdefault(name, defaultdict(list))[r["method"]].append(r)
    seeds = sorted({int(r["seed"]) for r in records})
    methods = [m for m in METHODS if any(r["method"] == m for r in records)]
    commits = sorted({str(r["environment"]["mlpilot_commit"]) for r in records})
    price = next(
        (r["resources"]["cpu_usd_per_hour_assumed"] for r in records if r["status"] == "ok"),
        CPU_USD_PER_HOUR,
    )

    def ver(key: str) -> str:
        """The version(s) of a package over all runs; 'in some runs only' if not all had it."""
        found = {r["environment"].get(key) for r in records}
        text = ", ".join(sorted(str(v) for v in found if v)) or "not installed"
        return text + (" (in some runs only)" if None in found and len(found) > 1 else "")

    lines = [
        "# OpenML single-table benchmark: MLPilot's builder, AutoGluon, LightGBM, TabICL",
        "",
        (
            "Generated by `benchmarks/openml/openml_run.py --aggregate` from the result files of "
            "real runs; nothing in this file is typed in."
        ),
        "",
        f"- MLPilot commit the runs were made on: {', '.join(c[:12] for c in commits)}"
        + (f"; CI run {env['ci_run']}." if env.get("ci_run") else "."),
        (
            f"- Hardware: {env.get('cpu_model') or 'unknown CPU'}, {env.get('cpus')} logical CPUs, "
            f"{env.get('ram_gb') or 'unknown'} GB RAM, no GPU used; {env.get('os')}."
        ),
        (
            f"- Versions: Python {env['python']}, LightGBM {ver('lightgbm')}, scikit-learn "
            f"{ver('scikit_learn')}, pandas {ver('pandas')}, AutoGluon {ver('autogluon')}, "
            f"CatBoost {ver('catboost')}, XGBoost {ver('xgboost')}, torch {ver('torch')}, "
            f"TabICL {ver('tabicl')}."
        ),
        (
            f"- Seeds {', '.join(map(str, seeds))}. Per dataset and seed ONE 60/20/20 train / "
            "validation / test split (stratified where each class has 5 or more rows), the same rows for "
            "every method (checked below); the test rows are scored once per run, after every fit and "
            "every decision. Score = ROC-AUC (binary), log loss (multiclass) or RMSE (regression), mean ± "
            "sample standard deviation over seeds; the best mean of a row is bold. A difference smaller "
            "than the spread over seeds is not a win."
        ),
        (
            f"- **Cost assumption: ${price} per CPU-hour** (about one general-purpose cloud vCPU, "
            "on demand; an assumption, not a quote). CPU-hours are the CPU time the run used (all threads "
            "of the benchmark process; child processes only on POSIX), not the time a machine would be "
            "billed for, so a real bill is higher whenever the CPUs are partly idle. Cost = CPU-hours × "
            "price + the language-model cost where a model answered. Wall time is the fit, refit and "
            "scoring; the dataset download is not counted."
        ),
        (
            "- MLPilot's single-table run loop is binary only: on multiclass and regression tasks "
            "the `mlpilot` and `mlpilot_budget` columns say so and have no number."
        ),
        *budgets_line(records),
        llm_line(groups),
        "",
        "## Test score",
        "",
        *score_table(groups, tasks, methods),
        "",
        "## Wall time per run (seconds, mean over seeds)",
        "",
        *resource_table(groups, tasks, methods, "wall_seconds", ".1f"),
        "",
        "## CPU-hours per run (mean over seeds)",
        "",
        *resource_table(groups, tasks, methods, "cpu_hours", ".5f"),
        "",
        f"## Estimated cost per run, USD (CPU-hours × ${price}, plus LLM cost)",
        "",
        *resource_table(groups, tasks, methods, "cost_usd_total", ".5f"),
        "",
    ]
    for ours in ("mlpilot", "mlpilot_budget"):
        for other in methods:
            if other in ("mlpilot", ours):
                continue
            t = versus(groups, tasks, other, ours)
            if t:
                title = f"{"MLPilot" if ours == "mlpilot" else METHODS[ours]} against {METHODS[other]}, same split per seed"
                lines += [f"## {title}", "", *t, ""]
    mismatched = [
        name
        for name, runs in groups.items()
        for seed in seeds
        if len(
            {
                r["split_hash"]
                for m in runs.values()
                for r in m
                if r["seed"] == seed and r["status"] == "ok"
            }
        )
        > 1
    ]
    lines += [
        "## Datasets",
        "",
        "| Dataset | Task | Rows | Features | Licence as read from OpenML |",
        "|---|---|---|---|---|",
        *(
            f"| [{n}]({m.get('url', '')}) | {tasks[n]} | {m['n_rows']} | {m['n_features']} "
            f"| {m.get('licence') or 'not stated'} |"
            for n, m in meta.items()
        ),
        "",
        "Split check: "
        + (
            f"DIFFERENT SPLITS across methods for {', '.join(mismatched)}"
            if mismatched
            else "every method of a dataset and seed used the same train / validation / test rows."
        ),
        "",
    ]
    return "\n".join(lines)


def write(results: Path, out: Path) -> str:
    text = render(collect(results))
    out.write_text(text, encoding="utf-8")
    return text
