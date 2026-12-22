"""Optional, separately logged review. Never replace the baseline audit with this subset."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai.context_builder import (
    ColumnContext,
    ContextBuilder,
    DatasetContext,
    PrivacyLevel,
    PromptBuilder,
    TableContext,
)
from ai.gateway import AIGateway
from ai.router import TaskType
from ml.audit.hypothesis_prompt import SYSTEM
from ml.audit.runner import run_audit
from ml.audit.types import AuditFinding, AuditInput, AuditRun, LLMUsage
from ml.validation.leakage import _as_time, _is_numeric_time, looks_like_datetime

logger = logging.getLogger(__name__)
Action = Literal["check_target_copy", "check_time_order", "check_class_missingness", "check_slice"]
CHECKS: dict[Action, str] = {
    "check_target_copy": "leakage.target_copy",
    "check_time_order": "leakage.post_outcome_features",
    "check_class_missingness": "leakage.post_outcome_features",
    "check_slice": "slices.discovery",
}


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    action: Action
    column: str = Field(min_length=1, max_length=256)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypotheses: list[Proposal] = Field(max_length=8)


class Review(BaseModel):
    prompt_id: str
    provider: str
    model: str
    decision_mode: str
    cost_usd: float
    rejected: int
    unavailable: list[str]
    findings: list[AuditFinding]
    checks: dict[str, str]
    hashes: dict[str, str]
    seed: int


def _prompt_builder(inp: AuditInput, ctx: ContextBuilder, base: AuditRun) -> PromptBuilder:
    table = inp.train if inp.train is not None else inp.data
    hidden = {n.lower() for n in ctx.policy.hidden_names()}
    columns = []
    for col in table:
        if col.lower() in hidden or col in inp.sensitive_columns:
            continue
        series = table[col]
        columns.append(
            ColumnContext(
                name=col,
                type=series.dtype.kind,
                hint="target" if col == inp.target else None,
                stats={"null_fraction": float(series.isna().mean())} if len(series) else {},
            )
        )
    visible = {c.name for c in columns}
    dataset = DatasetContext(
        [
            TableContext(
                "audit",
                columns,
                row_count=len(table),
                time_column=inp.time_column if inp.time_column in visible else None,
            )
        ]
    )
    builder = ctx.prompt("audit_hypotheses", system=SYSTEM).dataset(dataset)
    if ctx.policy.allows(PrivacyLevel.schema_and_stats):
        builder.facts(
            "Fixed alerts",
            [
                {"check": f.check_id, "column": f.column}
                for f in base.findings
                if f.status == "found" and f.column in visible
            ],
        )
    return builder


def _parse(raw: dict[str, Any], allowed: set[str], pid: str) -> tuple[list[Proposal], int]:
    items = raw.get("hypotheses")
    if set(raw) != {"hypotheses"} or not isinstance(items, list) or len(items) > 8:
        logger.warning("Rejected invalid hypothesis batch prompt=%s", pid)
        return [], 1
    valid: list[Proposal] = []
    for index, item in enumerate(items):
        try:
            proposal = Proposal.model_validate(item)
        except ValidationError:
            logger.warning("Rejected malformed audit action prompt=%s index=%d", pid, index)
            continue
        if proposal.column not in allowed or proposal in valid:
            logger.warning("Rejected unknown or duplicate proposal prompt=%s index=%d", pid, index)
            continue
        valid.append(proposal)
    return valid, len(items) - len(valid)


def _match(p: Proposal, f: AuditFinding) -> bool:
    if f.status != "found" or f.column != p.column or f.check_id != CHECKS[p.action]:
        return False
    if p.action == "check_time_order":
        return f.evidence.get("kind") == "after_row_time"
    if p.action == "check_class_missingness":
        return f.evidence.get("kind") == "populated_by_class"
    return True


def _missing(inp: AuditInput, p: Proposal) -> str | None:
    table = inp.train if inp.train is not None else inp.data
    if p.action == "check_class_missingness" and table[inp.target].nunique() != 2:
        return "class missingness needs two outcomes"
    if p.action == "check_time_order":
        if inp.time_column is None:
            return "no prediction time supplied"
        clock = table[inp.time_column]
        cutoff = None if _is_numeric_time(clock) else _as_time(clock, False)
        if cutoff is None or not looks_like_datetime(table[p.column]):
            return "need two readable date columns"
        dates = pd.to_datetime(table[p.column], errors="coerce", utc=True, format="mixed")
        if (dates.notna() & cutoff.notna()).sum() < 20:
            return "need at least 20 paired dates"
    return None


async def review_hypotheses(
    inp: AuditInput, gateway: AIGateway, context: ContextBuilder, *, seed: int = 0
) -> Review:
    """Run from a notebook with the project's gateway and privacy context. This is opt-in."""
    base = await asyncio.to_thread(run_audit, inp, ["leakage.name_tokens"], seed=seed)
    builder = await asyncio.to_thread(_prompt_builder, inp, context, base)
    prompt = builder.build()
    response = await gateway.complete_structured_result(
        TaskType.HYPOTHESIZE, prompt, Batch.model_json_schema()
    )
    allowed = set(prompt.manifest.tables["audit"]) - {inp.target, inp.id_column, inp.time_column}
    proposals, rejected = _parse(response.structured, allowed, response.prompt_id)
    unavailable = []
    findings = []
    versions = base.check_versions.copy()
    for p in proposals.copy():
        if missing := await asyncio.to_thread(_missing, inp, p):
            unavailable.append(f"{p.column}: {missing}")
            proposals.remove(p)
    if proposals:
        ids = sorted({CHECKS[p.action] for p in proposals})
        result = await asyncio.to_thread(
            run_audit,
            inp,
            ids,
            seed=seed,
            llm=LLMUsage(provider=response.provider, model=response.model),
        )
        if result.data_hashes != base.data_hashes:
            raise ValueError("Audit inputs changed during review")
        versions.update(result.check_versions)
        for proposal in proposals:
            candidates = [f for f in result.findings if f.check_id == CHECKS[proposal.action]]
            if reason := next(
                (f.not_available_reason for f in candidates if f.status == "not_available"), None
            ):
                unavailable.append(f"{proposal.column}: {reason}")
                continue
            confirmed = [f for f in candidates if _match(proposal, f)]
            if not confirmed:
                rejected += 1
                continue
            for finding in confirmed:
                evidence = {
                    **finding.evidence,
                    "source": "llm_hypothesis",
                    "prompt_id": response.prompt_id,
                    "action": proposal.action,
                }
                findings.append(finding.model_copy(update={"evidence": evidence}))
    return Review(
        prompt_id=response.prompt_id,
        provider=response.provider,
        model=response.model,
        decision_mode=response.decision_mode,
        cost_usd=response.cost_usd,
        rejected=rejected,
        unavailable=unavailable,
        findings=findings,
        checks=versions,
        hashes=base.data_hashes,
        seed=seed,
    )
