"""Finite predictions-only score investigation. No free-form tool dispatch."""

from __future__ import annotations

import hashlib
from time import perf_counter
from typing import Any

from ml.audit.checks.row_use import ROW_CHECKS, RowUseCheck
from ml.audit.runner import run_audit
from ml.audit.types import AuditInput, AuditRun

CLAIM = "evaluation.claimed_metric"
MISUSE = "evaluation.metric_misuse"
TIMING = "leakage.availability"
COPY = "leakage.target_copy"
OVERLAP = "leakage.train_test_overlap"
SCALE = "leakage.preprocessing_fit_on_all"
POST = "leakage.post_outcome_features"
NAME = "leakage.name_tokens"
SLICES = "slices.discovery"
USAGE = RowUseCheck.id
MENU = (CLAIM, USAGE, MISUSE, TIMING, COPY, OVERLAP, SCALE, POST, NAME, SLICES)
LIMIT = 8


def _found(report: AuditRun) -> bool:
    return any(f.status == "found" for f in report.findings)


def _next(inp: AuditInput, seen: dict[str, AuditRun], hint: str | None) -> tuple[str, str] | None:
    if not seen:
        return CLAIM, "Recompute the submitted metric on the supplied rows."
    if inp.row_use is not None and USAGE not in seen:
        return USAGE, "Verify the claimed independent evaluation against the supplied stage logs."
    if _found(seen[CLAIM]) and MISUSE not in seen:
        return MISUSE, "Score differs. Check evaluation and threshold selection."
    if TIMING not in seen and inp.availability:
        return TIMING, "Verify input arrival against the decision."
    if COPY not in seen:
        return COPY, "Check for a relabelled outcome."
    if hint in (POST, SLICES) and hint not in seen:
        return hint, "Recheck a prior hypothesis on these inputs."
    if inp.train is not None:
        if OVERLAP not in seen:
            return OVERLAP, "Look for shared rows or entities."
        if SCALE not in seen:
            return SCALE, "Check whether scaling used both partitions."
    if NAME not in seen:
        return NAME, "Look for outcome-related feature names."
    if POST not in seen and (_found(seen[NAME]) or not inp.availability):
        return POST, "Check missingness and date evidence before trusting names."
    if MISUSE not in seen:
        return MISUSE, "Test the scoring protocol."
    if SLICES not in seen:
        return SLICES, "Look for concentrated error."
    return None


def _proof(report: AuditRun) -> str:
    return hashlib.sha256(report.model_dump_json().encode()).hexdigest()


def _validate(inp: AuditInput, budget: int, hint: str | None) -> None:
    if inp.model is not None or inp.predictions is None or inp.claimed_metric is None:
        raise ValueError("Supply predictions and one claim without a model")
    if not 1 <= budget <= LIMIT:
        raise ValueError("Budget must be between 1 and 8")
    if hint not in (None, POST, SLICES):
        raise ValueError("Unknown advisory tool")
    for table in [inp.data, inp.train, inp.predictions]:
        if table is not None and (len(table) > 50000 or (table.ndim == 2 and table.shape[1] > 64)):
            raise ValueError("Limit 50000 rows and 64 columns per input")


def investigate(
    inp: AuditInput, *, budget: int = LIMIT, seed: int = 0, hint: str | None = None
) -> dict[str, Any]:
    """Every tool runs twice. Advice only orders the menu, never supplies findings."""
    _validate(inp, budget, hint)
    start = perf_counter()
    seen: dict[str, AuditRun] = {}
    trace = []
    missing = []
    outcome = "review"
    if not inp.availability:
        missing.append("Provide the actual model input list and availability at prediction time.")
    if inp.train is None:
        missing.append("Supply training rows.")
    if inp.row_use is None:
        missing.append(
            "Supply preprocessing and threshold selection logs to check evaluation row reuse."
        )
    for _ in range(budget):
        step = _next(inp, seen, hint)
        if step is None:
            break
        tool, reason = step
        tick = perf_counter()
        registry = ROW_CHECKS if tool == USAGE else None
        first = run_audit(inp, [tool], seed=seed, registry=registry)
        replay = run_audit(inp, [tool], seed=seed, registry=registry)
        if _proof(first) != _proof(replay):
            raise RuntimeError("Non-reproducible diagnostic")
        if seen and first.data_hashes != seen[CLAIM].data_hashes:
            raise RuntimeError("Input changed during review")
        seen[tool] = first
        trace.append(
            {
                "tool": tool,
                "why": reason,
                "proof_sha256": _proof(first),
                "seconds": perf_counter() - tick,
                "version": first.check_versions[tool],
                "verified": True,
                "observations": [
                    {
                        "status": f.status,
                        "finding": f.title,
                        "severity": f.severity,
                        "column": f.column,
                        "reason": f.not_available_reason,
                        "evidence": {
                            k: v
                            for k, v in f.evidence.items()
                            if k
                            in {
                                "claimed_value",
                                "honest_value",
                                "ci_low",
                                "ci_high",
                                "gap",
                                "stage",
                                "shared_rows",
                                "logged_rows",
                                "checked_rows",
                                "late_rows",
                                "declared_late",
                                "rows",
                                "score_drop",
                                "p_adjusted",
                            }
                        },
                    }
                    for f in first.findings
                ],
            }
        )
        missing.extend(f.not_available_reason for f in first.findings if f.not_available_reason)
        if any(f.severity == "critical" and f.status == "found" for f in first.findings):
            outcome = "blocked"
            break
    else:
        if _next(inp, seen, hint) is not None:
            missing.append("Tool budget exhausted.")
    if _found(seen[CLAIM]):
        missing.append(
            "Reconcile the metric, cohort and label definition with the original scorer."
        )
    if MISUSE in seen and _found(seen[MISUSE]):
        missing.append("Supply threshold search history and a locked holdout.")
    if outcome != "blocked" and missing:
        outcome = "abstain"
    return {
        "outcome": outcome,
        "trace": trace,
        "requests": missing,
        "budget": budget,
        "executions": 2 * len(trace),
        "not_run": [c for c in MENU if c not in seen],
        "hashes": seen[CLAIM].data_hashes,
        "seed": seed,
        "versions": seen[CLAIM].library_versions,
        "seconds": perf_counter() - start,
        "cost_usd": 0,
        "mode": "deterministic",
        "limit": "Repeatability does not verify the provenance of feature, fit or threshold declarations.",
    }


async def with_local_advice(
    inp: AuditInput, gateway: Any, context: Any, *, seed: int = 0, budget: int = LIMIT
) -> dict[str, Any]:
    """Optional companion to #256. The default CLI never imports a provider."""
    import asyncio
    from importlib import import_module

    from ai.context_builder import PrivacyLevel

    _validate(inp, budget, None)
    if context.policy.level != PrivacyLevel.schema_only or set(gateway.list_providers()) - {
        "stub",
        "ollama",
    }:
        raise ValueError("Require schema-only context and a stub or approved Ollama gateway")
    review = import_module("ml.audit.hypotheses").review_hypotheses
    start = perf_counter()
    proposal = await asyncio.wait_for(review(inp, gateway, context, seed=seed), timeout=60)
    hint = next((f.check_id for f in proposal.findings if f.check_id in (SLICES, POST)), None)
    result = await asyncio.to_thread(investigate, inp, budget=budget, seed=seed, hint=hint)
    if result["hashes"] != proposal.hashes:
        raise RuntimeError("Advice input changed")
    result.update(
        cost_usd=proposal.cost_usd,
        seconds=perf_counter() - start,
        advice={
            "provider": proposal.provider,
            "mode": proposal.decision_mode,
            "prompt_id": proposal.prompt_id,
            "rejected": proposal.rejected,
            "hint": hint,
            "checks": list(proposal.checks),
            "unavailable": proposal.unavailable,
        },
    )
    return result
