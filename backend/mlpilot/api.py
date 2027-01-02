"""``mlpilot.build``: one table in, a checked model and a report out (#198).

    import mlpilot

    built = mlpilot.build(df, "churned")            # a DataFrame, or "customers.csv" / ".parquet"
    built.metrics["test"]                           # scored once, at the end of the run
    built.split["reason"]                           # why the rows were split the way they were
    built.report                                    # the evidence report (Markdown in a notebook)
    built.model                                     # the LightGBM model, refit on train + validation
    built.status                                    # ready, or blocked: the model is audited (#200)
    built.audit_report                              # the audit, with proof for each finding

    built = mlpilot.build(df, "churned", budget="5m")   # adds the budgeted model search (#199)
    built.model_search["wall_seconds"]                  # time and CPU used, every fit, the ensemble

The split is chosen from the columns: by time if the table has a time column, by whole ids if an
id repeats across rows, otherwise at random with the class shares kept. Name the columns yourself
with ``time=`` and ``id=`` (or ``group=``) when the detection is not what you want.

This is the same run as an uploaded file in the web UI and ``mlpilot build`` on the command line
(``app.services.table_run_service``): the same baseline, feature loop, acceptance rule and single
scoring of the test rows. Without an API key the offline stub answers, so no features are proposed
and the result is the automatic baseline only (the run says so); with a key the loop proposes
formula features and keeps those that help on validation.

Like the command line, it keeps its state (the metadata database, the data versions) in
``~/.mlpilot`` unless ``MLPILOT_HOME`` says otherwise.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ml.agents.modes import Mode
from ml.audit.fixes import Fix, FixReport, fix_and_reaudit
from ml.audit.service import AuditResult
from ml.audit.service import audit as audit_service
from ml.audit.types import ClaimedMetric
from mlpilot import cli

Progress = Callable[[str], None]


@dataclass
class BuildReport:
    """The evidence report of a build: print it, show it in a notebook, or save it."""

    report: Any = field(repr=False)  # ml.reports.Report

    @property
    def markdown(self) -> str:
        from ml.reports import to_markdown

        return to_markdown(self.report)

    @property
    def html(self) -> str:
        from ml.reports import to_html

        return to_html(self.report)

    @property
    def sections(self) -> list[str]:
        return [s.title for s in self.report.sections]

    def __str__(self) -> str:
        return self.markdown

    def _repr_markdown_(self) -> str:  # what a notebook shows
        return self.markdown

    def save(self, path: str | Path) -> Path:
        """Write the report: HTML if the name ends in ``.html``, Markdown otherwise."""
        target = Path(path)
        target.write_text(
            self.html if target.suffix.lower() in (".html", ".htm") else self.markdown,
            encoding="utf-8",
        )
        return target


@dataclass
class BuildResult:
    """What ``mlpilot.build`` returns."""

    run_id: str
    status: str  # ready, or blocked when the audit of the model proved a critical problem (#200)
    stop_reason: str
    model: Any = field(repr=False)  # LightGBM, the champion's features refit on train + validation
    feature_names: list[str]  # the columns the model reads, in order
    features: list[dict[str, str]]  # proposed features that were kept (name, formula)
    metrics: dict[str, dict[str, float] | None]  # baseline_validation, validation, test
    test_error: str | None  # why there is no test metric, if there is none
    split: dict[str, Any]  # the choice, its plain-words reason and the sizes
    manifest: dict[str, Any] = field(repr=False)  # the run's manifest, as stored
    report: BuildReport = field(repr=False)
    data_version_id: str = ""
    project_id: str = ""
    frame: pd.DataFrame | None = field(repr=False, default=None)  # the rows the model reads
    audit: dict[str, Any] = field(repr=False, default_factory=dict)  # gate, reason, findings
    audit_report: BuildReport | None = field(repr=False, default=None)  # with proof per finding
    model_search: dict[str, Any] | None = field(repr=False, default=None)  # with a budget only

    def __str__(self) -> str:
        test = (self.metrics.get("test") or {}).get("pr_auc")
        text = f"Build {self.run_id[:8]} ({self.status}): {self.split['split_type']} split, " + (
            f"test PR-AUC {test:.4f}" if test is not None else "no test metric"
        )
        return text + (f". {self.audit['reason']}" if self.status == "blocked" else "")


class _Steps:
    """Passes the run's progress to a callback; ``None`` means silence."""

    def __init__(self, callback: Progress | None) -> None:
        self.callback = callback

    async def step(self, name: str, progress: float | None = None, **payload: Any) -> None:
        if self.callback is not None:
            self.callback(name)

    async def emit(self, type_: str, **payload: Any) -> int:
        if self.callback is not None and type_ == "feature_decision" and payload.get("name"):
            verdict = "kept" if payload.get("accepted") else "not kept"
            self.callback(f"feature {payload['name']}: {verdict}")
        return 0

    async def check_cancelled(self) -> None:
        return None


async def build_async(
    data: pd.DataFrame | str | Path,
    target: str,
    *,
    time: str | None = None,
    group: str | None = None,
    max_rounds: int = 5,
    budget: str | float | None = None,
    progress: Progress | None = None,
    mode: Mode = "auto",
    approve: Callable[[dict[str, Any]], bool] | None = None,
) -> BuildResult:
    """``build`` for code that is already async (the command line)."""
    from app.db import session as db_session
    from app.services import table_run_service

    cli.configure_environment()
    try:
        async with cli.session() as db:
            pid = await cli.project_id(db)
        built = await table_run_service.build(
            data,
            target,
            project_id=pid,
            time=time,
            group=group,
            max_rounds=max_rounds,
            budget=budget,
            hooks=_Steps(progress),
            mode=mode,
            approve=approve,
        )
    finally:
        await db_session._engine.dispose()
    return BuildResult(
        run_id=built.run_id,
        status=built.status,
        stop_reason=built.stop_reason,
        model=built.model,
        feature_names=built.feature_names,
        features=built.features,
        metrics=built.metrics,
        test_error=built.test_error,
        split=built.split,
        manifest=built.manifest,
        report=BuildReport(built.report),
        data_version_id=built.data_version_id,
        project_id=built.project_id,
        frame=built.frame,
        audit=built.audit,
        audit_report=BuildReport(built.audit_report.report),
        model_search=built.model_search,
    )


def _off_loop[T](work: Callable[[], T]) -> T:
    """Call ``work``, which starts its own event loop; in a notebook (one is running) in a thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return work()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(work).result()


def _run_sync[T](make: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run a coroutine to its end; inside a notebook (a loop is already running) in a thread."""
    return _off_loop(lambda: asyncio.run(make()))


def build(
    data: pd.DataFrame | str | Path,
    target: str,
    time: str | None = None,
    *,
    id: str | None = None,
    group: str | None = None,
    max_rounds: int = 5,
    budget: str | float | None = None,
    progress: Progress | None = None,
    mode: Mode = "auto",
    approve: Callable[[dict[str, Any]], bool] | None = None,
) -> BuildResult:
    """Build a model for ``target`` from one table, split honestly, and report on it.

    ``data`` is a DataFrame or the path of a CSV or Parquet file. ``time`` names the column of
    event times and ``id`` (or ``group``, the same thing) the column that identifies the entity
    in rows that repeat; leave them out and they are detected. The split is by time if there is a
    time column, else by whole ids, else random with the class shares kept; the choice and the
    reason are in ``result.split`` and the run manifest. The target needs two classes.

    ``budget`` (``"5m"``, ``"90s"``, ``"1h"`` or a number of seconds) is a time limit for the
    whole build: the feature loop may use half of it, and the rest goes to a search over
    LightGBM and CatBoost configurations (chosen on the validation rows, never the test rows)
    whose best one to three models are averaged. ``result.model_search`` says what it tried,
    what it chose, and the time and CPU it used.

    ``mode``: ``auto`` keeps every feature that helps; ``guided`` calls ``approve(proposal)``
    first (a dict with the name, description and reason) and tests only what returns True;
    ``manual`` tests and reports each one and adds none.

    Raises ``ValueError`` for data or columns that cannot be used, and ``RuntimeError`` (with the
    reason) when the run itself fails, for example a split that cannot be made.
    """
    if id is not None and group is not None and id != group:
        raise ValueError("Give the id column once: id= and group= are the same argument")
    if budget is not None:
        from ml.models.search import parse_budget

        parse_budget(budget)  # a bad budget fails before anything is stored
    if mode == "guided" and approve is None:
        raise ValueError("guided mode needs approve=, a function that answers for each feature")
    cli.configure_environment()
    _off_loop(cli.migrate)
    return _run_sync(
        lambda: build_async(
            data,
            target,
            time=time,
            group=id or group,
            max_rounds=max_rounds,
            budget=budget,
            progress=progress,
            mode=mode,
            approve=approve,
        )
    )


def _frame(X: Any, name: str) -> pd.DataFrame:
    """A table with text column names; an array's columns become x0, x1, ..."""
    if isinstance(X, pd.DataFrame):
        return X.rename(columns=str)
    if getattr(X, "ndim", None) != 2:
        raise ValueError(f"{name} must be a table of inputs (rows by columns); is the order X, y?")
    return pd.DataFrame(X).rename(columns=lambda i: f"x{i}")


def _labels(y: Any, name: str) -> pd.Series:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"{name} must be one column of labels, not {y.shape[1]}")
        y = y.iloc[:, 0]
    return y if isinstance(y, pd.Series) else pd.Series(y)


def _tables(
    X_test: pd.DataFrame, y_test: pd.Series, X_train: pd.DataFrame | None, y_train: pd.Series | None
) -> tuple[str, pd.DataFrame, pd.DataFrame | None]:
    """The label's name, and each table with its labels as a column."""
    if (X_train is None) != (y_train is None):
        raise ValueError("give X_train and y_train together, or neither")
    X_test, y_test = _frame(X_test, "X_test"), _labels(y_test, "y_test")
    if X_train is not None:
        X_train, y_train = _frame(X_train, "X_train"), _labels(y_train, "y_train")
        if missing := [c for c in X_test.columns if c not in X_train.columns]:
            raise ValueError(f"X_train lacks columns that X_test has: {missing}")
        if len(X_train) != len(y_train):
            raise ValueError(f"X_train has {len(X_train)} rows, y_train has {len(y_train)}")
    if len(X_test) != len(y_test):
        raise ValueError(f"X_test has {len(X_test)} rows, y_test has {len(y_test)}")
    target = str(getattr(y_test, "name", None) or "target")
    if target in X_test.columns:
        raise ValueError(f"name y_test (now {target!r}): X_test already has a column of that name")
    data = X_test.assign(**{target: pd.Series(y_test).to_numpy()})
    train = None
    if X_train is not None and y_train is not None:
        train = X_train.assign(**{target: pd.Series(y_train).to_numpy()})
    return target, data, train


def audit(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train: pd.DataFrame | None = None,
    y_train: pd.Series | None = None,
    time: str | None = None,
    claim: str | ClaimedMetric | Mapping[str, float] | None = None,
    *,
    availability: str | None = None,
    id: str | None = None,
    checks: list[str] | None = None,
    seed: int = 0,
) -> AuditResult:
    """Audit a model you already have, on your machine: what is wrong with it, with proof.

        report = mlpilot.audit(model, X_test, y_test, X_train, y_train, claim="auc=0.91")
        report.findings       # each with a severity and a snippet that reproduces it
        report.to_html()      # or report.show() in a notebook

    ``model`` is an object with ``predict`` (and ``predict_proba``), or the path of an ``.onnx``,
    ``.skops``, ``.pkl`` or ``.joblib`` file. ``time`` names the column of event times in
    ``X_test`` (and ``X_train``), ``id`` the one of the person, account or device. ``claim`` is the number its owner reports (``"auc=0.91"``): it
    is checked, never trusted. Nothing leaves the machine; every registered check runs, and one
    the input cannot support is reported as not available. This is the same service as the
    ``mlpilot audit`` command (``ml.audit.service``).
    """
    target, data, train = _tables(X_test, y_test, X_train, y_train)
    return audit_service(
        data,
        target,
        model=model,
        feature_columns=list(X_test.columns) if isinstance(model, str | Path) else None,
        train=train,
        time_column=time,
        id_column=id,
        claim=claim,
        availability=availability,
        checks=checks,
        seed=seed,
    )


def fix(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    time: str | None = None,
    *,
    mode: Mode = "auto",
    approve: Callable[[Fix], bool] | None = None,
    features: list[str] | None = None,
    id: str | None = None,
    checks: list[str] | None = None,
    seed: int = 0,
) -> FixReport:
    """Audit a scikit-learn model, fix what the audit proves, refit it and audit it again.

        result = mlpilot.fix(model, X_test, y_test, X_train, y_train, time="signup_date")
        print(result.summary())   # each fix, whether it was applied, and the score before and after
        result.model              # the refitted model; result.feature_columns are its inputs

    ``auto`` applies the fixes that are safe without a person, ``guided`` those ``approve(fix)``
    accepts and ``manual`` none: ``result.code`` is then the code to apply yourself. Your model
    and tables are not changed. ``features`` names the model's inputs when ``X_test`` has more
    columns; ``id`` names the column of the entity, to keep its rows on one side of the split.
    """
    from dataclasses import replace

    from ml.audit.adapters import from_model

    target, data, train = _tables(X_test, y_test, X_train, y_train)
    inp = from_model(data, target, model, feature_columns=features, train=train, time_column=time)
    return fix_and_reaudit(
        replace(inp, id_column=id), mode, approve=approve, checks=checks, seed=seed
    )
