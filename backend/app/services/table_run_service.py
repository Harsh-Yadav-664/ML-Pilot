"""A single-table run (CSV, Parquet): the agent job that runs on the one run loop (#151).

``execute`` is what the ``auto_optimize`` job does. It chooses the split of the table (time,
grouped or stratified: ``ml.validation.splits.choose_table_split``, #198), builds the baseline
(``ml.features.table_baseline``: the existing preprocessing, that split, LightGBM), then runs
``ml.agents.run_loop`` with a formula proposer. Acceptance is the loop's one paired rule and the
test rows are scored by the loop's one ``score_test``, once, at the end.

``build`` (#198) is the same run started from a DataFrame or a CSV/Parquet file instead of a data
version that is already in the project: it stores the data as a version, calls the same
``run_table``, and hands back the model, the metrics and a report. ``mlpilot.build`` and
``mlpilot build`` call it; there is no second pipeline.

Everything is recorded as it happens, in short transactions of its own:

* a ``Run`` row without a task spec (a table has none), whose ``Feature`` rows are the proposals
  (kind ``formula``, with the stage that stopped one or its paired gain);
* the baseline is the first champion, an ``Experiment``; each accepted feature is a child
  experiment (the new champion, ``decision: keep``); a feature that did not help is a child with
  ``decision: reject``; a formula that failed a check is ``rejected_invalid`` (nothing was
  trained). Their metrics are validation metrics: the test rows are not scored before the end;
* at the end the last champion's row gets the test metrics, scored once. A cancelled run has none.
* then the final model is audited (#200, ``ml.audit``): the run ends ``ready``, or ``blocked``
  when the audit proved a critical problem (or could run no check). The audit report is written
  beside the run and its JSON is kept in the run manifest; an audit that crashes fails the run.
  ``app.services.audit_service`` refuses to export a blocked run unless a note overrides it.

With a time budget (``budget_seconds``, #199: ``mlpilot build --budget 5m``) the feature loop may
use half of it (checked between rounds), and the rest goes to the budgeted model search
(``ml.models.search``): LightGBM and CatBoost configurations by successive halving on the
champion's features, fitted on the training rows and chosen on the validation rows, then an
average of the best one to three. That ensemble, not the champion's LightGBM, is then the model
whose test rows are scored, once (``run_loop.score_final_model``; the loop itself scores nothing).
Every run records its wall time and CPU time in ``budget_used``.

The job events ``proposal`` and ``decision`` are the ones the UI narrates.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sqlalchemy import update

from ai.gateway import AIGateway
from app.core import datasets
from app.core.config import settings
from app.db.models import Experiment, Job, Run
from app.jobs import runner
from app.jobs.runner import JobCancelled, JobContext
from app.services.feature_proposals import feature_row
from app.services.privacy_service import builder_for
from ml.agents import run_loop as loop
from ml.agents.decision_explainer import explain_decision
from ml.agents.hooks import LoopHooks, NoHooks
from ml.agents.modes import APPROVAL, DEFAULT_MODE, Mode
from ml.audit import AuditRun, Gate, gate
from ml.data.profiling.profiler import DataProfiler
from ml.data.workspace import workspace_for
from ml.experiments.planner import ExperimentPlanner
from ml.export.artifacts import artifact_dir
from ml.features.baseline import LGBM_PARAMS, BaselineError, BaselineResult
from ml.features.engine import Budget
from ml.features.formula_proposer import FormulaProposer
from ml.features.gain import FOLD_PARAMS
from ml.features.table_baseline import TableTask, build_table_baseline
from ml.metrics.calibration import choose_threshold
from ml.metrics.kinds import TaskKind
from ml.models.search import SearchError, SearchResult, parse_budget, search
from ml.reports import AuditReport, Report, build_audit_report
from ml.reports.table import build_table_report
from ml.validation.splits import SplitError, SplitPlan, choose_table_split

ENGINE = "LGBMClassifier"
IMPORTANCE_METHOD = "LightGBM share of total gain (built-in importance), not SHAP"
SEED = 42
Approver = Callable[[dict[str, Any]], bool]
LOOP_SHARE = 0.5  # with a time budget, the share the feature loop may use (between rounds)

_VERB = {"keep": "Accepted", "reject": "Rejected", "suggest": "Suggested (manual mode)"}

log = logging.getLogger(__name__)


class AskControl:
    """Guided mode without a server (``build``): each proposal goes to a function that answers."""

    def __init__(self, ask: Approver) -> None:
        self.ask = ask

    async def settings(self) -> loop.RunConfig | None:
        return None

    async def hints(self, number: int) -> list[str]:
        return []

    async def approve(self, number: int, summary: dict[str, Any]) -> loop.Answer:
        yes = await asyncio.to_thread(self.ask, summary)
        return loop.Answer("approve" if yes else "veto", "reply")


def _importances(shares: dict[str, float], top_n: int = 10) -> dict[str, float]:
    ranked = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return {k: round(v, 6) for k, v in ranked}


def validation_metrics(champion: loop.Champion, y: np.ndarray, task: TableTask) -> dict[str, float]:
    """The champion's validation metrics: ranking metrics, and the class decisions at the
    threshold that is best on the same validation rows (the test rows play no part)."""
    val = task.split.val
    prob = np.asarray(champion.model.predict_proba(champion.frame.iloc[val]))[:, 1]
    threshold = float(choose_threshold(y[val], prob)["value"])
    metrics: dict[str, float | None] = {
        **champion.metrics,
        **loop.classification_at(y[val], prob, threshold),
    }
    return {k: float(v) for k, v in metrics.items() if v is not None}


def search_validation_metrics(
    found: SearchResult, y: np.ndarray, task: TableTask
) -> tuple[dict[str, float], float]:
    """The search ensemble's validation metrics (selection scores: the models were chosen on these
    rows) and the threshold chosen on them, which the test rows are then scored at."""
    val, train = task.split.val, task.split.train
    threshold = float(choose_threshold(y[val], found.val_pred)["value"])
    metrics: dict[str, float | None] = {
        **TaskKind().evaluate(y[val], found.val_pred, y[train]),
        **loop.classification_at(y[val], found.val_pred, threshold),
    }
    return {k: float(v) for k, v in metrics.items() if v is not None}, threshold


class _Sink:
    """Writes each round as it ends: the proposal, and the experiment that records its outcome."""

    def __init__(
        self,
        ctx: LoopHooks,
        run_id: str,
        parent: str,
        *,
        project_id: str,
        dataset_path: str,
        data_version_id: str | None,
        task: TableTask,
        baseline: BaselineResult,
        gateway: AIGateway,
        builder: Any,
        seed: int,
    ) -> None:
        self.ctx = ctx
        self.run_id = run_id
        self.parent = parent  # the current champion's experiment
        self.project_id = project_id
        self.dataset_path = dataset_path
        self.data_version_id = data_version_id
        self.task = task
        self.baseline = baseline
        self.gateway = gateway
        self.builder = builder
        self.seed = seed
        self.position = 0
        self.champion_features: list[dict[str, str]] = []  # name and formula, in order added
        self.infos: list[dict[str, Any]] = []  # one per proposal, for the job result
        self.y = np.asarray(task.y)

    # -- what every experiment of the run records ----------------------------------------------
    def parameters(self, champion: loop.Champion, **more: Any) -> dict[str, Any]:
        t = self.task
        return {
            "target_column": t.target_column,
            "positive_class": t.encoder.positive_class,
            "target_encoding": t.encoder.to_dict(),
            "excluded_features": t.report["excluded_features"],
            "numeric_coercion": t.report["numeric_coercion"],
            "split_plan": t.split.plan.model_dump(),
            "split_choice": t.split.choice.model_dump(),
            "split": t.split.summary(),
            "feature_columns": champion.names,
            "best_params": {**LGBM_PARAMS, "n_estimators": max(10, champion.best_iteration)},
            "engine": {"name": ENGINE, "version": lgb.__version__},
            "feature_importances": _importances(champion.shares),
            "importance_method": IMPORTANCE_METHOD,
            "tuning": "none: fixed LightGBM parameters, stopped early on the validation rows",
            "run_loop": {"run_id": self.run_id, "fold_kind": self.baseline.fold_kind},
            **more,
        }

    def manifest(self, kind: str, **more: Any) -> dict[str, Any]:
        """What is needed to reproduce the row; named fields only, no prompt text, no secrets."""
        return {
            "kind": kind,
            "data_version_id": self.data_version_id,
            "target_column": self.task.target_column,
            "split": self.task.split.summary(),
            "seed": self.seed,
            "engine": {"name": ENGINE, "version": lgb.__version__, "params": LGBM_PARAMS},
            "features": list(self.champion_features),
            "decision_mode": "rule",
            "mlpilot_version": settings.APP_VERSION,
            **more,
        }

    async def round_done(self, rnd: loop.Round, champion: loop.Champion) -> None:
        self.position += 1
        record = rnd.record
        p = record.proposal
        meta = record.llm[0] if record.llm else {}
        await self.ctx.emit(
            "proposal",
            index=rnd.number,
            name=p.name if p else None,
            formula=p.formula if p else None,
            decision_mode=meta.get("decision_mode"),
        )
        exp_id: str | None = None
        decision = "reject"
        info: dict[str, Any]
        if p is None:
            # nothing usable came back: only the Feature row is kept, there is no experiment
            reason = f"Rejected: the proposal could not be read ({'; '.join(record.reasons)})."
            async with runner.sessions()() as db:
                db.add(feature_row(self.run_id, record, self.position, None))
                await db.commit()
            info = self._info(None, rnd, "reject", reason, None, meta)
            self.infos.append(info)
            await self._decision_event(rnd, None, "reject", reason)
            return
        if rnd.gain is None:
            # stopped by a check: the formula is invalid or a duplicate, nothing was trained
            why = "; ".join(record.reasons)
            if rnd.vetoed:
                unanswered = (rnd.checkpoint or {}).get("how") == "timeout"
                why = "nobody approved it in time" if unanswered else "it was vetoed"
            rule_summary = (
                f"Not added: {why}, so nothing was trained."
                if rnd.vetoed
                else f"Rejected: the formula is invalid ({why}), so nothing was trained."
                if record.stage in ("guard", "execution", "schema")
                else f"Rejected at the {record.stage} check: {why}"
            )
            explanation, mode = await explain_decision(
                self.gateway,
                self.builder,
                name=p.name,
                formula=p.formula,
                decision="reject",
                facts=rule_summary,
            )
            reason = rule_summary + (f" {explanation.strip()}" if explanation.strip() else "")
            exp_id = await self._write(
                rnd,
                champion,
                status="rejected_invalid",
                decision="reject",
                reason=reason,
                gain=None,
                metrics=None,
                invalid=None
                if rnd.vetoed
                else {"name": p.name, "formula": p.formula, "reason": why},
                meta=meta,
            )
        else:
            gain = rnd.gain
            lo, hi = gain.ci95
            decision = "suggest" if rnd.suggested else "keep" if gain.accepted else "reject"
            rule_summary = (
                f"{_VERB[decision]} by rule: mean {gain.metric} gain "
                f"{gain.mean_gain:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}) vs required margin "
                f"{gain.margin:.4f} over {len(gain.base_scores)} paired folds."
            )
            explanation, mode = await explain_decision(
                self.gateway,
                self.builder,
                name=p.name,
                formula=p.formula,
                decision=decision,
                facts=rule_summary,
            )
            reason = rule_summary + (f" {explanation.strip()}" if explanation.strip() else "")
            metrics = (
                await asyncio.to_thread(validation_metrics, champion, self.y, self.task)
                if rnd.accepted
                else None
            )
            exp_id = await self._write(
                rnd,
                champion,
                status="completed",
                decision=decision,
                reason=reason,
                gain=gain.to_dict(),
                metrics=metrics,
                invalid=None,
                meta=meta,
            )
        info = self._info(exp_id, rnd, decision, reason, mode, meta)
        self.infos.append(info)
        if rnd.accepted and p.formula is not None:
            self.champion_features.append({"name": p.name, "formula": p.formula})
        await self._decision_event(rnd, exp_id, decision, rule_summary)

    def _info(
        self,
        exp_id: str | None,
        rnd: loop.Round,
        decision: str,
        reason: str,
        mode: str | None,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        p = rnd.record.proposal
        return {
            "id": exp_id,
            "feature_name": p.name if p else None,
            "formula": p.formula if p else None,
            "decision": decision,
            "reason": reason,
            "decision_mode": "rule",
            "explanation_mode": mode,
            "acceptance": rnd.gain.to_dict() if rnd.gain else None,
            "hypothesis_llm": meta,
        }

    async def _decision_event(
        self, rnd: loop.Round, exp_id: str | None, decision: str, summary: str
    ) -> None:
        p = rnd.record.proposal
        await self.ctx.emit(
            "decision",
            experiment_id=exp_id,
            name=p.name if p else None,
            decision=decision,
            decision_mode="rule",
            reason=summary,
        )

    async def _write(
        self,
        rnd: loop.Round,
        champion: loop.Champion,
        *,
        status: str,
        decision: str,
        reason: str,
        gain: dict[str, Any] | None,
        metrics: dict[str, float] | None,
        invalid: dict[str, Any] | None,
        meta: dict[str, Any],
    ) -> str:
        p = rnd.record.proposal
        assert p is not None
        # a rejected candidate is described as the champion that stood when it was tried plus
        # itself; an accepted one is the new champion, whose parameters list its features
        before = list(self.champion_features)
        extra: dict[str, Any] = {
            "features": before,
            "feature_name": p.name,
            "formula": p.formula,
            "hypothesis_llm": meta,
        }
        if gain is not None:
            extra["acceptance"] = {**gain, "model": {"model": ENGINE, **FOLD_PARAMS}}
        if invalid is not None:
            extra["invalid_formula"] = invalid
        params = self.parameters(champion, **extra)
        if not rnd.accepted:
            # the candidate was not adopted: its champion is the previous one
            params["feature_columns"] = [*champion.names, p.name] if gain else champion.names
        exp = Experiment(
            id=str(uuid.uuid4()),
            parent_id=self.parent,
            project_id=self.project_id,
            dataset_version=self.dataset_path,
            hypothesis=p.rationale or "Generated hypothesis",
            change_description=f"Added feature: {p.name} via formula {p.formula}",
            model_name=ENGINE,
            feature_set=[p.name],
            parameters=params,
            validation_config=self.task.split.plan.model_dump(),
            metrics=metrics if metrics is not None else {},
            val_metrics=metrics,
            status=status,
            decision=decision,
            decision_reason=reason,
            decision_mode="rule",
            decision_detail=gain,
            runtime_seconds=rnd.seconds,
            run_id=self.run_id,
            data_version_id=self.data_version_id,
            manifest=self.manifest(
                "loop_champion" if rnd.accepted else "loop_candidate",
                round=rnd.number,
                added={"name": p.name, "formula": p.formula},
                llm=[_llm_entry(m) for m in rnd.record.llm],
            ),
        )
        async with runner.sessions()() as db:
            db.add(
                feature_row(
                    self.run_id,
                    rnd.record,
                    self.position,
                    rnd.gain,
                    rnd.vetoed,
                    suggested=rnd.suggested,
                )
            )
            db.add(exp)
            await db.flush()
            if rnd.accepted:
                # recorded now, so a cancelled or interrupted run keeps the champion it reached
                await db.execute(
                    update(Run).where(Run.id == self.run_id).values(champion_experiment_id=exp.id)
                )
                self.parent = exp.id
            await db.commit()
        return exp.id


def _llm_entry(meta: dict[str, Any]) -> dict[str, Any]:
    """The provider, model, tokens, cost and mode of one call; never the text."""
    keys = ("provider", "model", "tokens_in", "tokens_out", "cost_usd", "decision_mode")
    return {k: meta.get(k) for k in keys} | {"providers_failed": len(meta.get("errors") or [])}


async def _mark(run_id: str, status: str, error: str | None = None) -> None:
    async with runner.sessions()() as db:
        run = await db.get(Run, run_id)
        if run is not None:
            run.status, run.finished_at = status, datetime.now(UTC)
            if error:
                run.error = error[:2000]
            await db.commit()


async def execute(
    ctx: JobContext, params: dict[str, Any], make_gateway: Any = None
) -> dict[str, Any]:
    """The job: baseline, the run loop, the champion's test metrics. Fails loudly on an error."""
    gateway: AIGateway = (make_gateway or _default_gateway)()
    return (await run_table(ctx, params, gateway)).result


@dataclass
class TableRun:
    """What one run of a table leaves in memory, beside the rows it wrote."""

    run_id: str
    result: dict[str, Any]  # the job's result
    outcome: loop.RunOutcome
    baseline: BaselineResult
    task: TableTask
    sink: _Sink
    base_metrics: dict[str, float]
    champion_metrics: dict[str, float]
    n_rows: int
    n_columns: int
    audited: Audited
    final_model: Any = field(repr=False, default=None)  # the search ensemble, if a search ran
    model_search: dict[str, Any] | None = None  # what the search did, or why it did not run


async def run_table(
    ctx: LoopHooks, params: dict[str, Any], gateway: AIGateway, ask: Approver | None = None
) -> TableRun:
    """The one run of a table, for the job and for ``build``. Marks the run failed on an error."""
    run_id = str(uuid.uuid4())
    try:
        return await _run_table(ctx, run_id, params, gateway, ask)
    except JobCancelled:
        await _mark(
            run_id, "cancelled", "cancelled by request; the champion recorded so far is kept"
        )
        raise
    except (BaselineError, SplitError) as e:
        await _mark(run_id, "failed", str(e))
        raise RuntimeError(str(e)) from e
    except Exception as e:
        await _mark(run_id, "failed", f"{type(e).__name__}: {e}")
        raise


def _default_gateway() -> AIGateway:
    from app.jobs.handlers import make_gateway

    return make_gateway()


async def _run_table(
    ctx: LoopHooks,
    run_id: str,
    params: dict[str, Any],
    gateway: AIGateway,
    ask: Approver | None,
) -> TableRun:
    project_id = params["project_id"]
    dataset_path = params["dataset_path"]
    target = params["target_column"]
    rounds = int(params["n_hypotheses"])
    data_version_id = params.get("data_version_id")
    budget = params.get("budget_seconds")
    budget = float(budget) if budget is not None else None
    seed = SEED
    mode: Mode = params.get("mode") or DEFAULT_MODE
    started, cpu_started = time.monotonic(), time.process_time()

    await ctx.step("Profiling the data and training the baseline", 0.0)
    workspace = workspace_for(project_id, datasets.PROJECTS_DIR)
    df = await asyncio.to_thread(workspace.load, Path(dataset_path))
    profile = DataProfiler().profile(df, target_column=target)
    builder = await builder_for(project_id)
    # time, grouped or stratified: chosen from the columns unless the person named them (#198)
    choice = await asyncio.to_thread(
        choose_table_split,
        df,
        target,
        time=params.get("time_column"),
        group=params.get("id_column"),
        plan=SplitPlan(seed=seed),
    )
    baseline, task = await asyncio.to_thread(
        build_table_baseline, df, target, seed=seed, split_choice=choice
    )
    y = np.asarray(task.y)

    config = loop.RunConfig(
        max_rounds=rounds,
        patience=rounds,
        seed=seed,
        budget=Budget(max_seconds=budget * LOOP_SHARE) if budget is not None else Budget(),
        approval_mode=APPROVAL[mode],
    )
    state, scorer = await asyncio.to_thread(loop.start_state, baseline, config)
    base_metrics = await asyncio.to_thread(validation_metrics, state.champion, y, task)

    run = Run(
        id=run_id,
        project_id=project_id,
        task_spec_id=None,  # a table has no task spec
        data_version_id=data_version_id,
        split_plan=task.split.plan.model_dump(),
        engine=ENGINE,
        seed=seed,
        status="running",
        started_at=datetime.now(UTC),
        manifest={
            "kind": "table_run",
            "mode": mode,
            "target_column": target,
            "dataset": Path(dataset_path).name,
            "split_choice": choice.model_dump(),
            "split": task.split.summary(),
        },
        budget={
            "max_rounds": rounds,
            "patience": rounds,
            "time_budget_seconds": budget,
            "max_seconds": config.budget.max_seconds,  # the loop's share; DbControl reads it
            "mode": mode,
        },
    )
    sink = _Sink(
        ctx,
        run_id,
        "",
        project_id=project_id,
        dataset_path=dataset_path,
        data_version_id=data_version_id,
        task=task,
        baseline=baseline,
        gateway=gateway,
        builder=builder,
        seed=seed,
    )
    baseline_exp = Experiment(
        id=str(uuid.uuid4()),
        parent_id=None,
        project_id=project_id,
        dataset_version=dataset_path,
        hypothesis="Baseline without new features",
        change_description="Baseline run",
        model_name=ENGINE,
        feature_set=[],
        parameters=sink.parameters(state.champion, features=[]),
        validation_config=task.split.plan.model_dump(),
        metrics=base_metrics,
        val_metrics=base_metrics,
        status="completed",
        decision="pending",
        decision_mode="rule",
        runtime_seconds=baseline.seconds,
        run_id=run_id,
        data_version_id=data_version_id,
        manifest=sink.manifest("loop_baseline"),
    )
    async with runner.sessions()() as db:
        db.add(run)
        await db.flush()
        if isinstance(ctx, JobContext):  # so a restart can mark this run as interrupted
            await db.execute(update(Job).where(Job.id == ctx.job_id).values(run_id=run_id))
        db.add(baseline_exp)
        await db.flush()
        run.champion_experiment_id = baseline_exp.id
        await db.commit()
    sink.parent = baseline_exp.id
    await ctx.emit(
        "cv_result",
        experiment_id=baseline_exp.id,
        role="baseline",
        val_pr_auc=base_metrics.get("pr_auc"),
        val_f1=base_metrics.get("f1"),
    )

    proposer = FormulaProposer(
        planner=ExperimentPlanner(gateway, builder),
        profile=profile,
        task=task,
        baseline=baseline,
    )
    control: loop.Control | None = None
    if mode == "guided":
        if ask is not None:
            control = AskControl(ask)
        elif isinstance(ctx, JobContext):
            from app.services.run_service import DbControl

            control = DbControl(ctx, run_id, config)
        else:
            raise ValueError("guided mode needs someone to ask: give approve=")
    outcome = await loop.run_loop(
        baseline,
        proposer,
        config,
        control=control,
        hooks=ctx,
        sink=sink,
        state=state,
        scorer=scorer,
        score_test=budget is None,  # with a budget the search's model is scored instead
    )
    found: SearchResult | None = None
    searched: dict[str, Any] | None = None
    if budget is not None:
        outcome, found, searched = await _search_and_score(
            ctx, baseline, outcome, task, y, seed, budget - (time.monotonic() - started)
        )
    # the audit gate (#200): the run stays `running` until its final model is audited, then
    # ends `ready` or `blocked`; an audit that crashes fails the run (``run_table``). With a
    # budget the audited model is the search's ensemble, the model the test rows were scored with.
    audited = await asyncio.to_thread(
        audit_model,
        project_id,
        run_id,
        outcome.champion,
        y,
        task,
        seed,
        found.model if found is not None else None,
    )
    result, champion_metrics = await _finish(
        run_id,
        outcome,
        sink,
        baseline_exp.id,
        base_metrics,
        y,
        task,
        audited,
        found=found,
        searched=searched,
        used={
            "wall_seconds": round(time.monotonic() - started, 3),
            "cpu_seconds": round(time.process_time() - cpu_started, 3),
            "llm": llm_use(gateway),
        },
    )
    return TableRun(
        run_id,
        result,
        outcome,
        baseline,
        task,
        sink,
        base_metrics,
        champion_metrics,
        len(df),
        df.shape[1],
        audited,
        found.model if found is not None else None,
        searched,
    )


async def _search_and_score(
    ctx: LoopHooks,
    baseline: BaselineResult,
    outcome: loop.RunOutcome,
    task: TableTask,
    y: np.ndarray,
    seed: int,
    remaining: float,
) -> tuple[loop.RunOutcome, SearchResult | None, dict[str, Any]]:
    """The model search on the champion's features within the time left, then the one scoring
    of the test rows with its ensemble. If no model could be fitted in the time left, the
    champion's LightGBM is scored as without a budget, and the record says why."""
    champion, split = outcome.champion, task.split
    found: SearchResult | None = None
    reason = "the time budget was used up before the model search"
    if remaining > 0:
        await ctx.step("Searching models within the time budget", 0.9)
        try:
            found = await asyncio.to_thread(
                search,
                champion.frame,
                y,
                split.train,
                split.val,
                budget_seconds=remaining,
                seed=seed,
            )
        except SearchError as e:
            reason = str(e)
    await ctx.check_cancelled()
    if found is None:
        scored = await loop.score_chosen(baseline, outcome, seed)
        return scored, None, {"status": "not_run", "reason": reason}
    _, threshold = await asyncio.to_thread(search_validation_metrics, found, y, task)
    test, error = await asyncio.to_thread(
        loop.score_final_model, found.model, champion.frame, y, split, threshold=threshold
    )
    return replace(outcome, test=test, test_error=error), found, {"status": "ran", **found.record()}


def llm_use(gateway: AIGateway) -> dict[str, Any]:
    """The language model calls of this run: how many, by whom, and what they cost (estimated)."""
    answered = [c for c in gateway.calls if c.decision_mode == "llm"]
    return {
        "calls": len(answered),
        "models": sorted({f"{c.provider} {c.model}" for c in answered}),
        "cost_usd": round(sum(c.cost_usd for c in answered), 6),
    }


@dataclass
class Audited:
    """The final model and its audit (#200): the gate decides whether the run ends ready."""

    model: Any  # the champion's features refit on train and validation
    run: AuditRun
    gate: Gate
    report: AuditReport
    paths: dict[str, str]  # the audit report as HTML, Markdown and JSON, beside the run

    def record(self) -> dict[str, Any]:
        """What the run's manifest keeps of the audit: the gate, and the report as JSON."""
        return {
            "status": self.gate.status,
            "reason": self.gate.reason,
            "verdict": self.report.doc.verdict,
            "blocking": [
                {"check_id": f.check_id, "title": f.title, "column": f.column}
                for f in self.gate.blocking
            ],
            "report": self.paths["html"],
            "files": self.paths,
            "doc": self.report.doc.model_dump(mode="json"),
            "override": None,
        }


def audit_model(
    project_id: str,
    run_id: str,
    champion: loop.Champion,
    y: np.ndarray,
    task: TableTask,
    seed: int,
    model: Any = None,
) -> Audited:
    """Audit the final model with the one audit engine and write the audit report. The final
    model is the budgeted search's ensemble when a search ran (``model``), else the champion's
    features refit on train and validation: always the model the test rows were scored with."""
    if model is None:
        model = loop.refit_on_train_val(
            champion.frame, champion.best_iteration, y, task.split, seed
        )
    audit = loop.audit_final_model(model, champion, y, task.split, task.target_column, seed)
    report = build_audit_report(audit)
    folder = artifact_dir(datasets.PROJECTS_DIR, project_id, run_id)
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for kind, name, text in (
        ("html", "audit.html", report.to_html()),
        ("markdown", "audit.md", report.to_markdown()),
        ("json", "audit.json", report.to_json()),
    ):
        (folder / name).write_text(text, encoding="utf-8")
        paths[kind] = str(folder / name)
    return Audited(model, audit, gate(audit), report, paths)


async def _finish(
    run_id: str,
    outcome: loop.RunOutcome,
    sink: _Sink,
    baseline_id: str,
    base_metrics: dict[str, float],
    y: np.ndarray,
    task: TableTask,
    audited: Audited,
    *,
    found: SearchResult | None = None,
    searched: dict[str, Any] | None = None,
    used: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """The champion's row gets the test metrics (scored once, by the loop or after the model
    search); the run is closed `ready` or `blocked`, as its audit decided. With a search, the
    validation metrics are its ensemble's."""
    if found is not None:
        champion_metrics, _ = await asyncio.to_thread(search_validation_metrics, found, y, task)
        members = ", ".join(m.config.name for m in found.members)
        final_model = (
            f"the budgeted model search's ensemble ({members}) on the champion's features, "
            "refit on train and validation where time allowed; test scored once"
        )
    else:
        champion_metrics = await asyncio.to_thread(validation_metrics, outcome.champion, y, task)
        final_model = "the champion's features refit on train and validation; test scored once"
    now = datetime.now(UTC)
    async with runner.sessions()() as db:
        exp = await db.get(Experiment, sink.parent)
        assert exp is not None
        exp.val_metrics = champion_metrics
        if outcome.test is not None:
            # as for every experiment before: unprefixed keys are the test metrics, with the
            # test_ and val_ copies beside them
            exp.test_metrics = outcome.test
            exp.metrics = {
                **outcome.test,
                **{f"test_{k}": v for k, v in outcome.test.items()},
                **{f"val_{k}": v for k, v in champion_metrics.items()},
            }
        exp.manifest = {
            **(exp.manifest or {}),
            "final_model": final_model,
            "test_error": outcome.test_error,
            "stop_reason": outcome.stop_reason,
            **({"model_search": searched} if searched is not None else {}),
            "audit": audited.gate.status,
        }
        run = await db.get(Run, run_id)
        assert run is not None
        run.status = audited.gate.status
        run.finished_at = now
        run.champion_experiment_id = exp.id
        run.budget_used = {**outcome.used, "stopped": outcome.stop_reason, **(used or {})}
        run.manifest = {
            **run.manifest,
            **({"model_search": searched} if searched is not None else {}),
            "audit": audited.record(),
            "run_loop": {
                "status": outcome.status,
                "stop_reason": outcome.stop_reason,
                "rounds": len(outcome.rounds),
                "accepted": [r.record.proposal.name for r in outcome.accepted if r.record.proposal],
                "test_error": outcome.test_error,
                "at": now.isoformat(),
            },
        }
        await db.commit()
    kept = [i["feature_name"] for i in sink.infos if i["decision"] == "keep"]
    base_pr = base_metrics.get("pr_auc")
    best_pr = champion_metrics.get("pr_auc")
    summary = (
        f"Tested {len(sink.infos)} features. Baseline validation PR-AUC: "
        f"{base_pr:.4f}. Champion validation PR-AUC: {best_pr:.4f}. "
        f"Accepted: {', '.join(kept) if kept else 'None'}."
        if base_pr is not None and best_pr is not None
        else f"Tested {len(sink.infos)} features. Accepted: {', '.join(kept) if kept else 'None'}."
    )
    result: dict[str, Any] = {
        "run_id": run_id,
        "status": audited.gate.status,
        "audit": {
            "status": audited.gate.status,
            "reason": audited.gate.reason,
            "report": audited.paths["html"],
        },
        "stop_reason": outcome.stop_reason,
        "winner_features": kept,
        "champion_id": sink.parent,
        "champion_features": list(sink.champion_features),
        "experiments": sink.infos,
        "best_f1": champion_metrics.get("f1"),
        "best_pr_auc": best_pr,
        "test": outcome.test,
        "test_error": outcome.test_error,
        "summary": summary,
        "split": task.split.summary(),
        "baseline_metrics": base_metrics,
        "validation_metrics": champion_metrics,
        "model_search": searched,
        "resources": used,
    }
    return result, champion_metrics


# -- build: the same run, started from a DataFrame or a file (#198) -----------------------------


@dataclass
class TableBuild:
    """What ``build`` hands back: the model, the numbers, the split and the report."""

    run_id: str
    project_id: str
    data_version_id: str
    status: str  # ready or blocked: the audit gate (#200)
    stop_reason: str
    model: Any  # LightGBM, the champion's features refit on train and validation
    feature_names: list[str]  # the columns the model reads, in order
    features: list[dict[str, str]]  # the proposed features that were kept: name and formula
    metrics: dict[str, dict[str, float] | None]  # baseline, validation and test (once)
    test_error: str | None
    split: dict[str, Any]  # the choice, its reason and the sizes (also in the run manifest)
    manifest: dict[str, Any]  # the run's manifest as stored
    records: dict[str, Any]  # everything the report says
    report: Report
    result: dict[str, Any]  # the job result of the same run
    audit: dict[str, Any]  # the gate and the audit report, as the run manifest stores them
    audit_report: AuditReport
    frame: Any = field(repr=False, default=None)  # the model's input rows, for a first look
    model_search: dict[str, Any] | None = None  # the budgeted search's record, with a budget


def stage_data(data: pd.DataFrame | str | Path) -> tuple[Path, str]:
    """Write the data as a CSV in the upload folder (a data version is a CSV); return it and a
    name for it. A Parquet file is read and written as CSV; any other file type is refused."""
    os.makedirs(datasets.UPLOAD_DIR, exist_ok=True)
    source: Path | None = None
    if isinstance(data, pd.DataFrame):
        name, frame = "dataframe", data
    else:
        source = Path(data)
        if not source.is_file():
            raise FileNotFoundError(f"There is no file at {source}")
        suffix = source.suffix.lower()
        if suffix not in (".csv", ".parquet"):
            raise ValueError(f"{source.name} is not a CSV or Parquet file")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", source.stem)[:60] or "table"
        frame = pd.read_parquet(source) if suffix == ".parquet" else None
    staged = Path(datasets.UPLOAD_DIR) / f"{uuid.uuid4()}_{name}.csv"
    if frame is not None:
        frame.rename(columns=str).to_csv(staged, index=False)
    else:
        assert source is not None
        shutil.copyfile(source, staged)
    return staged, name


async def build(
    data: pd.DataFrame | str | Path,
    target: str,
    *,
    project_id: str,
    time: str | None = None,
    group: str | None = None,
    max_rounds: int = 5,
    budget: str | float | None = None,
    gateway: AIGateway | None = None,
    hooks: LoopHooks | None = None,
    mode: Mode = DEFAULT_MODE,
    approve: Approver | None = None,
) -> TableBuild:
    """Store the data as a version of the project and run the table run on it.

    ``time`` and ``group`` name the time column and the id column; leave them out and they are
    detected from the columns (``choose_table_split``). Everything else is ``run_table``: the same
    baseline, loop, acceptance rule and single scoring of the test rows as an uploaded file.
    ``budget`` (``"5m"``, ``"90s"`` or seconds) adds the budgeted model search (#199).
    ``mode`` is #202's: ``guided`` asks ``approve(proposal)`` before each feature is tested.
    """
    budget_seconds = parse_budget(budget) if budget is not None else None
    from fastapi import HTTPException

    from app.services import data_service
    from app.services.data_version_service import register_file_version

    staged, name = await asyncio.to_thread(stage_data, data)
    try:
        try:
            loaded = await asyncio.to_thread(
                data_service.register, staged, project_id, f"{name}.csv"
            )
        except HTTPException as e:
            raise ValueError(str(e.detail)) from e
        async with runner.sessions()() as db:
            stored = await register_file_version(
                db,
                staged,
                project_id,
                kind="file",
                origin={"type": "build", "filename": f"{name}.csv", "table": loaded.table},
                n_rows=loaded.rows,
                n_columns=len(loaded.columns),
            )
            await db.commit()
    finally:
        staged.unlink(missing_ok=True)
    params = {
        "project_id": project_id,
        "data_version_id": stored.id,
        "dataset_path": str(stored.path),
        "target_column": target,
        "n_hypotheses": max_rounds,
        "time_column": time,
        "id_column": group,
        "budget_seconds": budget_seconds,
        "mode": mode,
    }
    run = await run_table(hooks or NoHooks(), params, gateway or _default_gateway(), approve)
    champion = run.outcome.champion
    # the model of the report: the one the test rows were scored with and that was audited (the
    # search's ensemble, or the champion's features refit on train and validation); the test rows
    # take no part in its fit
    model = run.audited.model
    async with runner.sessions()() as db:
        row = await db.get(Run, run.run_id)
        assert row is not None
        manifest = dict(row.manifest or {})
    records = table_records(run, name, stored.id)
    return TableBuild(
        run_id=run.run_id,
        project_id=project_id,
        data_version_id=stored.id,
        status=run.audited.gate.status,
        stop_reason=run.outcome.stop_reason,
        model=model,
        feature_names=list(champion.names),
        features=list(run.sink.champion_features),
        metrics={
            "baseline_validation": run.base_metrics,
            "validation": run.champion_metrics,
            "test": run.outcome.test,
        },
        test_error=run.outcome.test_error,
        split=run.task.split.summary(),
        manifest=manifest,
        records=records,
        report=build_table_report(records),
        result=run.result,
        audit=manifest["audit"],
        audit_report=run.audited.report,
        frame=champion.frame,
        model_search=run.model_search,
    )


def table_records(run: TableRun, name: str, data_version_id: str) -> dict[str, Any]:
    """Everything the report of a table run may say, from what the run produced."""
    task, sink, champion = run.task, run.sink, run.outcome.champion
    tried = [i for i in sink.infos if i["feature_name"]]
    return {
        "table": {
            "name": name,
            "target": task.target_column,
            "rows": run.n_rows,
            "columns": run.n_columns,
        },
        "run": {
            "id": run.run_id,
            "status": run.audited.gate.status,
            "stop_reason": run.outcome.stop_reason,
            "seed": SEED,
            "engine": ENGINE,
            "engine_version": lgb.__version__,
            "data_version": data_version_id,
        },
        "llm": run.result["resources"]["llm"],
        "split": task.split.summary(),
        "audit": run.audited.record(),
        "excluded": [
            {"name": str(c), "reason": str(why)}
            for c, why in task.report["excluded_features"].items()
        ],
        "baseline": {"val_metrics": run.base_metrics},
        "final": {
            "val_metrics": run.champion_metrics,
            "test_metrics": run.outcome.test,
            "test_error": run.outcome.test_error,
            "n_features": len(champion.names),
        },
        "features": [
            {
                "name": i["feature_name"],
                "formula": i["formula"],
                "decision": i["decision"],
                "gain": i["acceptance"],
            }
            for i in tried
        ],
        "features_summary": {
            "tried": len(tried),
            "kept": sum(i["decision"] == "keep" for i in tried),
        },
        "model_search": run.model_search,
    }
