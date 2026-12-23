"""Run audit checks on one `AuditInput` and record how to reproduce the result (ADR 0013).

Pure Python over pandas: the CLI, a notebook and the server call the same `run_audit`. A check
the input cannot support is reported `not_available`; a check that crashes raises (with its id
attached), because a missing result must never look like a clean one.
"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

import ml.audit.checks  # noqa: F401  (registers the built-in checks)
from ml.audit.registry import REGISTRY, CheckRegistry
from ml.audit.types import AuditFinding, AuditInput, AuditRun, LLMUsage

LIBRARIES = ("numpy", "pandas", "scikit-learn", "pydantic")


def frame_hash(obj: pd.DataFrame | pd.Series) -> str:
    """SHA-256 of a table's column names, dtypes, index and values (row order matters)."""
    frame = obj.to_frame() if isinstance(obj, pd.Series) else obj
    digest = hashlib.sha256()
    digest.update(json.dumps([[str(c), str(t)] for c, t in frame.dtypes.items()]).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    from mlpilot import __version__

    out = {"python": platform.python_version(), "mlpilot": __version__}
    out.update({name: version(name) for name in LIBRARIES})
    return out


def run_audit(
    inp: AuditInput,
    checks: list[str] | None = None,
    *,
    seed: int = 0,
    registry: CheckRegistry | None = None,
    llm: LLMUsage | None = None,
) -> AuditRun:
    """Run the given checks (all registered ones by default), in registry order."""
    selected = (REGISTRY if registry is None else registry).get(checks)
    findings: list[AuditFinding] = []
    for check in selected:
        reason = check.missing(inp)
        if reason is not None:
            findings.append(AuditFinding.not_available(check.id, check.title, reason))
            continue
        try:
            out = check().run(inp, seed)
        except Exception as exc:
            exc.add_note(f"in audit check {check.id} (version {check.version})")
            raise
        wrong = {f.check_id for f in out} - {check.id}
        if wrong:
            raise ValueError(f"audit check {check.id} returned findings for {sorted(wrong)}")
        findings.extend(out or [AuditFinding.clear(check.id, check.title, check.clear_explanation)])

    tables = {"data": inp.data, "train": inp.train, "predictions": inp.predictions}
    hashes = {k: frame_hash(v) for k, v in tables.items() if v is not None}
    if inp.row_use is not None:
        log = inp.row_use
        payload = json.dumps([log.evaluation, log.preprocessing, log.threshold])
        hashes["row_use"] = hashlib.sha256(payload.encode()).hexdigest()
    if inp.availability:
        policy = json.dumps([inp.model_inputs, inp.availability, inp.time_column])
        hashes["availability"] = hashlib.sha256(policy.encode()).hexdigest()
    return AuditRun(
        target=inp.target,
        time_column=inp.time_column,
        rows=len(inp.data),
        claimed_metric=inp.claimed_metric,
        seed=seed,
        data_hashes=hashes,
        check_versions={c.id: c.version for c in selected},
        library_versions=library_versions(),
        llm=llm,
        findings=findings,
    )


class Gate(BaseModel):
    """Whether a model MLPilot built may be marked ready (#200), decided by code from its audit.

    ``blocked`` when a check proved a critical problem, or when no check could run at all: an
    audit that looked at nothing must not pass a model. ``blocking`` holds the deciding findings.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "blocked"]
    reason: str
    blocking: list[AuditFinding]


def gate(run: AuditRun) -> Gate:
    """Ready only if at least one check ran and none proved a critical problem."""
    blocking = [f for f in run.findings if f.status == "found" and f.severity == "critical"]
    if blocking:
        named = "; ".join(f.title for f in blocking)
        reason = f"The audit proved {len(blocking)} critical problem(s): {named}."
        return Gate(status="blocked", reason=reason, blocking=blocking)
    if all(f.status == "not_available" for f in run.findings):
        reason = "No audit check could run on this model, so it was not audited."
        return Gate(status="blocked", reason=reason, blocking=[])
    return Gate(status="ready", reason="The audit proved no critical problem.", blocking=[])
