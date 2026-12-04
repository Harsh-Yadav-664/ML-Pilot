"""Single-table benchmark on OpenML: MLPilot's builder against the strongest free tools (#67, #197).

OpenML datasets (``DATASETS``, pinned by OpenML dataset id; binary, multiclass and regression) are
run by several methods on **one** train / validation / test split per dataset and seed (60 / 20 / 20,
made by the product's own ``make_splits``), and the test rows are scored **once** per run, by
``score``:

    mlpilot       the MLPilot baseline of a table (``build_table_baseline``), then the run loop
                  (``ml.agents.run_loop``) with formula features proposed by a model and kept only
                  when the paired rule accepts them. Without a model and its key the offline stub
                  answers, proposes nothing (``llm.answered`` is false) and this is the baseline
                  run through the loop: the record says so. Binary tasks only (the single-table run
                  loop is binary); on the others the record is "not available"
    mlpilot_budget  ``mlpilot`` with a time budget (``--budget``, 5 minutes by default) as
                  ``mlpilot build --budget`` runs it (#199): the loop may use half, the rest goes
                  to the model search (``ml.models.search``: LightGBM and CatBoost configurations
                  by successive halving on the validation rows, then the average of the best 1-3)
    lightgbm      the same baseline without the loop (binary only)
    lgbm_default  LightGBM with library defaults, on train + validation
    lgbm_tuned    LightGBM tuned by random search on the validation rows only, refit on train + val
    ag_medium     AutoGluon ``medium_quality`` with a time limit, fitted on train + validation
    ag_best       AutoGluon ``best_quality`` with a time limit, fitted on train + validation
    tabicl        TabICL (pretrained, CPU), when installed

Each record also carries the wall time, the CPU time and an estimated cloud cost (CPU-hours at a
stated price; plus the language-model cost for MLPilot). Nothing here chooses anything on the test
rows: they are scored after every decision is made, and no fit ever sees them. A result file is
written from a run; ``openml_report`` reads only result files.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from ai.context_builder import ContextBuilder
from ml.agents import run_loop as loop
from ml.data.profiling.profiler import DataProfiler
from ml.experiments.planner import ExperimentPlanner
from ml.features.baseline import BaselineResult
from ml.features.engine import Budget
from ml.features.formula_proposer import FormulaProposer
from ml.features.table_baseline import TableTask, build_table_baseline
from ml.metrics.kinds import TaskKind
from ml.models.search import search
from ml.validation.splits import SplitPlan, make_splits
from openml_models import Unavailable, lgbm_default, lgbm_tuned, tabicl_scores

# The gateway helpers of the RelBench harness (benchmarks/relbench is on the path, see openml_run).
from relbench_harness import Recorded, make_gateway  # isort: skip

SCHEMA_VERSION = 2
# Method keys, in the order the tables show them.
METHODS = {
    "mlpilot": "MLPilot (builder)",
    "mlpilot_budget": "MLPilot (builder, budgeted search)",
    "lightgbm": "MLPilot baseline (no loop)",
    "lgbm_default": "LightGBM default",
    "lgbm_tuned": "LightGBM tuned",
    "ag_medium": "AutoGluon medium",
    "ag_best": "AutoGluon best",
    "tabicl": "TabICL",
}
DEFAULT_METHODS = (
    "mlpilot",
    "mlpilot_budget",
    "lgbm_default",
    "lgbm_tuned",
    "ag_medium",
    "ag_best",
    "tabicl",
)
AG_PRESETS = {"ag_medium": "medium_quality", "ag_best": "best_quality"}
# The score every method is judged by, per task: (metric, higher is better). It is also the tuning
# loss of lgbm_tuned and AutoGluon's eval metric.
PRIMARY = {
    "binary": ("roc_auc", True),
    "multiclass": ("log_loss", False),
    "regression": ("rmse", False),
}
AG_METRICS = {
    "binary": "roc_auc",
    "multiclass": "log_loss",
    "regression": "root_mean_squared_error",
}
# ASSUMPTION, not a quote: the on-demand price of one general-purpose cloud vCPU-hour (about what an
# AWS m5.large costs per vCPU in us-east-1). Override with --cpu-usd-per-hour.
CPU_USD_PER_HOUR = 0.048
ENV_MODEL = "MLPILOT_BENCH_CHEAP_MODEL"
REPO = Path(__file__).resolve().parents[2]
AG_TMP = Path(__file__).resolve().parent / "results" / "_tmp"  # git-ignored with the results
# TabArena-style list: 24 OpenML datasets (10 binary, 6 multiclass, 8 regression; 583 to 13932 rows)
# from the OpenML-CC18 and OpenML-CTR23 benchmarking suites, the curated suites TabArena also draws
# on. id: (name, task, licence as OpenML states it on 2026-12-04). The licences are not asserted
# by us: "Public" is OpenML's own label for a dataset that is openly downloadable and carries no
# named licence (all 16 classification sets); the regression sets carry a named permissive licence
# (CC BY 4.0, CC0). The data is downloaded by the run, never redistributed here. Datasets with a
# non-commercial or copyleft licence in CTR23 (socmob, health_insurance) were left out. Every
# record also holds the licence read from OpenML when the dataset was loaded.
DATASETS: dict[int, tuple[str, str, str]] = {
    37: ("diabetes", "binary", "Public"),  # 768 rows, 8 features
    31: ("credit-g", "binary", "Public"),  # 1000 rows, 20 features
    29: ("credit-approval", "binary", "Public"),  # 690 rows, 15 features
    1464: ("blood-transfusion-service-center", "binary", "Public"),  # 748 rows, 4 features
    1494: ("qsar-biodeg", "binary", "Public"),  # 1055 rows, 41 features
    1480: ("ilpd", "binary", "Public"),  # 583 rows, 10 features
    1489: ("phoneme", "binary", "Public"),  # 5404 rows, 5 features
    44: ("spambase", "binary", "Public"),  # 4601 rows, 57 features
    1067: ("kc1", "binary", "Public"),  # 2109 rows, 21 features
    1487: ("ozone-level-8hr", "binary", "Public"),  # 2534 rows, 72 features
    54: ("vehicle", "multiclass", "Public"),  # 846 rows, 18 features
    23: ("cmc", "multiclass", "Public"),  # 1473 rows, 9 features
    188: ("eucalyptus", "multiclass", "Public"),  # 736 rows, 19 features
    40975: ("car", "multiclass", "Public"),  # 1728 rows, 6 features
    40984: ("segment", "multiclass", "Public"),  # 2310 rows, 19 features
    1497: ("wall-robot-navigation", "multiclass", "Public"),  # 5456 rows, 24 features
    44957: ("airfoil_self_noise", "regression", "CC BY 4.0"),  # 1503 rows, 5 features
    44959: ("concrete_compressive_strength", "regression", "CC BY 4.0"),  # 1030 rows, 8 features
    44956: ("abalone", "regression", "CC BY 4.0"),  # 4177 rows, 8 features
    44972: ("red_wine", "regression", "CC BY 4.0"),  # 1599 rows, 11 features
    44960: ("energy_efficiency", "regression", "CC BY 4.0"),  # 768 rows, 8 features
    44970: ("QSAR_fish_toxicity", "regression", "CC BY 4.0"),  # 908 rows, 6 features
    44973: ("grid_stability", "regression", "CC BY 4.0"),  # 10000 rows, 12 features
    44983: ("miami_housing", "regression", "CC0: Public Domain"),  # 13932 rows, 15 features
}
REGRESSION = frozenset(i for i, (_, task, _) in DATASETS.items() if task == "regression")
# The quick subset the workflow runs by default: one binary, one multiclass, one regression set
# plus one more binary set (small, each method finishes in about a minute).
QUICK = (37, 31, 54, 44959)


class BenchError(ValueError):
    """The run cannot be done as asked (never a silent partial result)."""


@dataclass(frozen=True)
class Settings:
    """What one run may spend. The language-model budget is the same as RelBench's."""

    seed: int = 0
    max_rounds: int = 10
    patience: int = 5
    max_cost_usd: float | None = 1.0
    max_seconds: float | None = 600.0
    model: str | None = None  # "provider:model" for the mlpilot method
    ag_seconds: int = 90  # AutoGluon time limit for one fit (medium and best)
    tune_trials: int = 25  # lgbm_tuned: random-search trials (the first one is the defaults)
    tune_seconds: float = 60.0  # lgbm_tuned: no new trial after this many seconds
    cpu_usd_per_hour: float = CPU_USD_PER_HOUR
    budget_seconds: float = 300.0  # mlpilot_budget: the time budget of the whole build


@dataclass
class Data:
    """One dataset as the methods see it: a frame whose target is 0/1, a class code or a number."""

    meta: dict[str, Any]
    frame: pd.DataFrame
    target: str

    @property
    def task(self) -> str:
        return str(self.meta["task"])


# -- data ----------------------------------------------------------------------------------------


def binary_target(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The frame with its target as 0/1, 1 being the rarer class (ties: the later label)."""
    y = frame[target]
    if y.isna().any():
        raise BenchError(f"the target {target!r} has missing values")
    counts = y.astype(str).value_counts()
    if len(counts) != 2:
        raise BenchError(f"the target {target!r} has {len(counts)} classes; this one is binary")
    positive = min(sorted(counts.index, reverse=True), key=lambda c: counts[c])
    out = frame.copy()
    out[target] = (y.astype(str) == positive).astype(int)
    info = {"task": "binary", "positive_class": positive}
    return out, info | {"base_rate": round(float(out[target].mean()), 4)}


def prepare_target(
    frame: pd.DataFrame, target: str, regression: bool
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The target as the methods read it: 0/1 (binary), a class code 0..k-1 (multiclass, classes
    sorted by label) or a float (regression)."""
    y = frame[target]
    if y.isna().any():
        raise BenchError(f"the target {target!r} has missing values")
    if regression:
        out = frame.copy()
        out[target] = pd.to_numeric(y).astype("float64")
        return out, {"task": "regression"}
    labels = sorted(y.astype(str).unique())
    if len(labels) == 2:
        return binary_target(frame, target)
    if len(labels) < 2:
        raise BenchError(f"the target {target!r} has one class")
    out = frame.copy()
    out[target] = y.astype(str).map({c: i for i, c in enumerate(labels)}).astype(int)
    return out, {"task": "multiclass", "n_classes": len(labels)}


def load_openml(dataset_id: int) -> Data:
    """Download one OpenML dataset (cached by openml-python) and read its licence from OpenML."""
    import openml

    ds = openml.datasets.get_dataset(
        dataset_id, download_data=True, download_qualities=False, download_features_meta_data=False
    )
    target = ds.default_target_attribute
    if not target or "," in target:
        raise BenchError(f"OpenML {dataset_id} has no single default target ({target!r})")
    X, y, _, _ = ds.get_data(target=target)
    frame, info = prepare_target(
        pd.concat([pd.DataFrame(X), pd.Series(y, name=target)], axis=1),
        target,
        regression=dataset_id in REGRESSION,
    )
    meta = {
        "source": "openml",
        "id": dataset_id,
        "name": ds.name,
        "version": ds.version,
        "licence": getattr(ds, "licence", None),
        "url": f"https://www.openml.org/d/{dataset_id}",
        "target": target,
        "n_rows": len(frame),
        "n_features": frame.shape[1] - 1,
        **info,
    }
    return Data(meta, frame, target)


def load_csv(path: Path, target: str, regression: bool = False) -> Data:
    frame, info = prepare_target(pd.read_csv(path), target, regression)
    meta = {
        "source": "csv",
        "id": path.stem,
        "name": path.stem,
        "licence": None,
        "target": target,
        "n_rows": len(frame),
        "n_features": frame.shape[1] - 1,
        **info,
    }
    return Data(meta, frame, target)


# -- the one split and the one scoring ------------------------------------------------------------


def split_rows(frame: pd.DataFrame, target: str, seed: int) -> tuple[np.ndarray, ...]:
    """Train, validation and test row positions: stratified, 60 / 20 / 20, fixed by the seed."""
    s = make_splits(frame[target], SplitPlan(strategy="holdout", seed=seed))
    return s.train, s.val, s.test


def split_hash(*parts: np.ndarray) -> str:
    """A fingerprint of the split, so the report can check that every method had the same rows."""
    h = hashlib.sha1()
    for p in parts:
        h.update(np.asarray(p, dtype="int64").tobytes())
    return h.hexdigest()[:12]


def score(y: np.ndarray, pred: np.ndarray, task: str = "binary") -> dict[str, float]:
    """The test metrics. The one place the test rows are scored; every run calls it once.

    ``pred`` is the probability of class 1 (binary), one probability column per class
    (multiclass) or the predicted value (regression)."""
    if task == "regression":
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)),
            "n": float(len(y)),
        }
    if task == "multiclass":
        k = pred.shape[1]
        pred = pred / pred.sum(axis=1, keepdims=True)  # AutoGluon's rows sum to 1 only about
        return {
            "log_loss": float(log_loss(y, pred, labels=np.arange(k))),
            "accuracy": float(accuracy_score(y, pred.argmax(axis=1))),
            "n": float(len(y)),
        }
    return {
        "pr_auc": float(average_precision_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, pred)),
        "base_rate": float(np.mean(y)),
        "n": float(len(y)),
    }


# -- running a method -----------------------------------------------------------------------------


def cpu_seconds() -> float:
    """CPU time used so far by this process (all threads) and, where the OS reports it, by the
    child processes it has finished with (POSIX). Child processes are not counted on Windows."""
    total = time.process_time()
    if sys.platform != "win32":
        import resource

        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        total += used.ru_utime + used.ru_stime
    return total


def ag_scores(
    method: str,
    frame: pd.DataFrame,
    target: str,
    fit: np.ndarray,
    test: np.ndarray,
    task: str,
    settings: Settings,
) -> tuple[np.ndarray, dict[str, Any]]:
    """AutoGluon fitted on ``fit`` rows (train + validation), predictions for the test rows."""
    from autogluon.tabular import TabularPredictor

    preset = AG_PRESETS[method]
    # Under the repository, not the system temp dir: on Windows AutoGluon's best_quality (its
    # DyStack sub-fit) fails with "path is on mount D:, start on mount C:" when the two differ.
    AG_TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ag-", dir=AG_TMP) as tmp:
        predictor = TabularPredictor(
            label=target, problem_type=task, eval_metric=AG_METRICS[task], path=tmp, verbosity=0
        ).fit(frame.iloc[fit], time_limit=settings.ag_seconds, presets=preset)
        X = frame.iloc[test].drop(columns=[target])
        if task == "regression":
            pred = predictor.predict(X).to_numpy(dtype="float64")
        else:
            proba = predictor.predict_proba(X)
            if task == "binary":
                pred = proba[1].to_numpy(dtype="float64")
            else:
                k = int(frame[target].max()) + 1
                pred = proba.reindex(columns=range(k), fill_value=0.0).to_numpy(dtype="float64")
        best = predictor.model_best
        n_models = len(predictor.model_names())
    return pred, {
        "name": "AutoGluon",
        "version": importlib.metadata.version("autogluon.tabular"),
        "time_limit_seconds": settings.ag_seconds,
        "preset": preset,
        "eval_metric": AG_METRICS[task],
        "best_model": best,
        "models_fitted": n_models,
        "seed": "AutoGluon's own default; the seed changes the split only",
    }


async def run_mlpilot_loop(
    data: Data,
    baseline: BaselineResult,
    task: TableTask,
    settings: Settings,
    gateway: Any,
    max_seconds: float | None = None,
) -> loop.RunOutcome:
    """The run loop of a table, as ``table_run_service`` runs it, with one difference: the profile
    the model hears about is built from the train and validation rows, so even the test rows' class
    balance stays out of the prompt. The test rows are not scored here."""
    pool = data.frame.iloc[task.split.pool]
    proposer = FormulaProposer(
        planner=ExperimentPlanner(gateway, ContextBuilder()),
        profile=DataProfiler().profile(pool, target_column=data.target),
        task=task,
        baseline=baseline,
    )
    config = loop.RunConfig(
        max_rounds=settings.max_rounds,
        patience=settings.patience,
        budget=Budget(
            settings.max_cost_usd, settings.max_seconds if max_seconds is None else max_seconds
        ),
        seed=settings.seed,
    )
    return await loop.run_loop(baseline, proposer, config, score_test=False)


async def mlpilot_scores(
    data: Data, method: str, settings: Settings, gateway: Any, train: np.ndarray, val: np.ndarray
) -> tuple[
    np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None
]:
    """The baseline (``lightgbm``), the baseline plus the run loop (``mlpilot``), or both plus the
    budgeted model search (``mlpilot_budget``) of a binary table: test probabilities, engine,
    features, llm summary and agent summary."""
    started = time.monotonic()
    frame, target = data.frame, data.target
    test = split_rows(frame, target, settings.seed)[2]
    baseline, task = build_table_baseline(frame, target, seed=settings.seed, positive_class=1)
    assert baseline.temporal is not None and baseline.frame is not None
    if not (
        np.array_equal(task.split.train, train)
        and np.array_equal(task.split.val, val)
        and np.array_equal(task.split.test, test)
    ):
        raise BenchError("the baseline's split differs from the benchmark's split")
    champion_frame, best = baseline.frame, int(baseline.metrics["best_iteration"])
    llm: dict[str, Any] | None = None
    agent: dict[str, Any] | None = None
    budget = settings.budget_seconds if method == "mlpilot_budget" else None
    if method in ("mlpilot", "mlpilot_budget"):
        recorded = Recorded(gateway or make_gateway(settings.model))
        loop_seconds = None
        if budget is not None:  # as table_run_service: the loop may use half of the budget
            loop_seconds = min(settings.max_seconds or budget, budget * 0.5)
        outcome = await run_mlpilot_loop(data, baseline, task, settings, recorded, loop_seconds)
        champion_frame, best = outcome.champion.frame, outcome.champion.best_iteration
        llm = recorded.summary(settings.model)
        agent = {
            "stop_reason": outcome.stop_reason,
            "rounds": len(outcome.rounds),
            "accepted": [r.record.proposal.name for r in outcome.accepted if r.record.proposal],
            "budget": {
                "max_rounds": settings.max_rounds,
                "patience": settings.patience,
                "max_cost_usd": settings.max_cost_usd,
                "max_seconds": settings.max_seconds,
            },
            "budget_used": outcome.used,
        }
    y = frame[target].to_numpy(dtype=int)
    if budget is not None:
        # the rest of the budget: chosen on the validation rows, the test rows are not given
        found = search(
            champion_frame,
            y,
            task.split.train,
            task.split.val,
            budget_seconds=max(1e-3, budget - (time.monotonic() - started)),
            kind=TaskKind(),
            seed=settings.seed,
        )
        prob = np.asarray(found.model.predict_proba(champion_frame.iloc[test]))[:, 1]
        engine = {
            "name": "MLPilot model search (LightGBM + CatBoost)",
            "version": lgb.__version__,
            "time_budget_seconds": budget,
            "model_search": found.record(),
        }
    else:
        model = loop.refit_on_train_val(champion_frame, best, y, task.split, settings.seed)
        prob = np.asarray(model.predict_proba(champion_frame.iloc[test]))[:, 1]
        engine = {"name": "LightGBM", "version": lgb.__version__, "n_estimators": max(10, best)}
    features = {
        "n": champion_frame.shape[1],
        "excluded_by_preparation": task.report["excluded_features"],
    }
    return prob, engine, features, llm, agent


async def run_method(
    data: Data, method: str, settings: Settings, gateway: Any = None
) -> dict[str, Any]:
    """One run of one method on one dataset; returns the result record (see ``write_result``).

    Raises ``Unavailable`` when the method cannot do this task here (the CLI records that)."""
    if method not in METHODS:
        raise BenchError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")
    started, cpu_started = time.monotonic(), cpu_seconds()
    frame, target, task = data.frame, data.target, data.task
    train, val, test = split_rows(frame, target, settings.seed)
    fit_rows = np.sort(np.concatenate([train, val]))  # every final model: train + validation
    y = frame[target].to_numpy(dtype="float64" if task == "regression" else int)
    llm: dict[str, Any] | None = None
    agent: dict[str, Any] | None = None
    features: dict[str, Any] | None = None
    if method in ("mlpilot", "mlpilot_budget", "lightgbm"):
        if task != "binary":
            raise Unavailable(
                f"the single-table run loop of MLPilot is binary only; this task is {task}"
            )
        pred, engine, features, llm, agent = await mlpilot_scores(
            data, method, settings, gateway, train, val
        )
    elif method in AG_PRESETS:
        pred, engine = ag_scores(method, frame, target, fit_rows, test, task, settings)
    elif method == "lgbm_default":
        pred, engine = lgbm_default(frame, target, fit_rows, test, task, settings.seed)
    elif method == "lgbm_tuned":
        pred, engine = lgbm_tuned(
            frame, target, train, val, test, task, settings.seed,
            settings.tune_trials, settings.tune_seconds,
        )  # fmt: skip
    else:
        pred, engine = tabicl_scores(frame, target, fit_rows, test, task, settings.seed)
    # the one place the test labels are read, after every fit and every decision
    result = score(y[test], pred, task)
    wall = time.monotonic() - started
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "dataset": data.meta,
        "method": method,
        "method_name": METHODS[method],
        "seed": settings.seed,
        "task": task,
        "test": result,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "split_hash": split_hash(train, val, test),
        "engine": engine,
        "features": features,
        "llm": llm,
        "agent": agent,
        "wall_seconds": round(wall, 2),
        "resources": resources(wall, cpu_seconds() - cpu_started, llm, settings),
        "environment": environment(),
    }


def resources(
    wall: float, cpu: float, llm: dict[str, Any] | None, settings: Settings
) -> dict[str, Any]:
    """Wall time, CPU time and the estimated cost of one run. The cloud cost is CPU-hours at the
    stated price (an assumption); the language-model cost is the gateway's own estimate (it counts
    words, not tokens) and is 0 when no model answered."""
    cpu_hours = cpu / 3600.0
    cost_cpu = cpu_hours * settings.cpu_usd_per_hour
    cost_llm = float(llm["cost_usd_estimated"]) if llm else 0.0
    return {
        "wall_seconds": round(wall, 2),
        "cpu_seconds": round(cpu, 2),
        "cpu_hours": round(cpu_hours, 6),
        "cpu_usd_per_hour_assumed": settings.cpu_usd_per_hour,
        "cost_usd_cpu": round(cost_cpu, 6),
        "cost_usd_llm": round(cost_llm, 6),
        "cost_usd_total": round(cost_cpu + cost_llm, 6),
    }


def not_run(
    data: Data, method: str, settings: Settings, status: str, **fields: Any
) -> dict[str, Any]:
    """The record of a run that has no numbers: ``failed`` (error) or ``not_available`` (reason)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        **fields,
        "dataset": data.meta,
        "method": method,
        "method_name": METHODS[method],
        "seed": settings.seed,
        "task": data.task,
        "environment": environment(),
    }


# -- records ------------------------------------------------------------------------------------


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def cpu_model() -> str | None:
    """The CPU's marketing name where the OS gives it (Linux /proc/cpuinfo, else platform)."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if out.stdout.strip():
                return out.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or None


def ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        return None


def environment() -> dict[str, Any]:
    return {
        "lightgbm": lgb.__version__,
        "pandas": pd.__version__,
        "scikit_learn": package_version("scikit-learn"),
        "openml": package_version("openml"),
        "autogluon": package_version("autogluon.tabular"),
        "catboost": package_version("catboost"),
        "xgboost": package_version("xgboost"),
        "tabicl": package_version("tabicl"),
        "torch": package_version("torch"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu_model": cpu_model(),
        "ram_gb": ram_gb(),
        "gpu_used": False,  # no method here is given a GPU
        "cpus": os.cpu_count(),
        "mlpilot_commit": _commit(),
        "ci_run": os.environ.get("GITHUB_RUN_ID"),
    }


def _commit() -> str | None:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def write_result(out_dir: Path, record: dict[str, Any]) -> Path:
    name = f"{record['dataset']['id']}-{record['dataset']['name']}"
    path = out_dir / name / f"{record['method']}_seed{record['seed']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
