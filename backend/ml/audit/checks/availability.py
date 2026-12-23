"""Verify input availability at the decision point, independent of labels and scores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pandas as pd

from ml.audit.registry import AuditCheck, register
from ml.audit.types import AuditFinding, AuditInput


def with_availability(inp: AuditInput, features: Sequence[str] | None, text: str) -> AuditInput:
    """Keep the feature list independent from the timing inventory (which may be wider)."""
    inputs = tuple(features or ())
    pairs = []
    for part in text.split(","):
        name, _, raw = part.partition("=")
        pairs.append((name.strip(), raw.strip()))
    return replace(inp, model_inputs=inputs, availability=tuple(sorted(pairs)))


def _utc(values: pd.Series) -> pd.Series:
    # Require ISO timestamps. In particular never reinterpret integer IDs as epoch nanoseconds.
    return pd.to_datetime(values.astype("string"), format="ISO8601", utc=True, errors="coerce")


@register
class AvailabilityAudit(AuditCheck):
    id = "leakage.availability"
    title = "Were model inputs available at prediction time?"
    clear_explanation = "The supplied timing evidence covers all listed inputs with no late values."

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        if not inp.availability or not inp.model_inputs:
            return "supply the model inputs and when each becomes available"
        if inp.data.empty:
            return "no rows to review"
        return None

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        rules = dict(inp.availability)
        gaps: list[str] = []
        hits: list[AuditFinding] = []
        clock = inp.time_column
        cutoff = (
            _utc(inp.data[clock])
            if clock and any(r.startswith("@") for r in rules.values())
            else None
        )
        for name in inp.model_inputs:
            rule = rules.get(name)
            if rule is None:
                gaps.append(f"{name!r} has no timing rule")
                continue
            if rule == "before":
                continue
            if rule == "after":
                explanation = (
                    f"The model uses {name!r}, declared available only after the decision. "
                    "Confirm both the model inputs and the timing declaration with the data owner."
                )
                evidence: dict[str, int | bool] = {"declared_late": True}
            else:
                if cutoff is None:
                    gaps.append(f"{name!r} needs a prediction time column")
                    continue
                arrival = _utc(inp.data[rule[1:]])
                valid = cutoff.notna() & arrival.notna() & inp.data[name].notna()
                checked = int(valid.sum())
                unknown = len(valid) - checked
                if unknown:
                    gaps.append(
                        f"{name!r} has {unknown} rows with a missing value or unreadable time"
                    )
                late = int((valid & (arrival > cutoff)).sum())
                if not late:
                    continue
                evidence = {"late_rows": late, "checked_rows": checked, "unknown_rows": unknown}
                explanation = (
                    f"{name!r} arrived after prediction in {late} of {checked} checkable rows. "
                    f"Compared {rule[1:]!r} with {clock!r} in UTC. {unknown} rows remain unverified."
                )
            proof = [
                "# df is the evaluation table. Verify these inputs and timings against the source.",
                "from ml.audit import AuditInput, run_audit",
                f"inp = AuditInput(data=df, target={inp.target!r}, time_column={clock!r},",
                f"    model_inputs={inp.model_inputs!r}, availability={inp.availability!r})",
                f"hits = run_audit(inp, [{self.id!r}]).findings",
                f"assert any(f.column == {name!r} and f.evidence == {evidence!r} for f in hits)",
            ]
            hits.append(
                AuditFinding(
                    check_id=self.id,
                    column=name,
                    severity="critical",
                    status="found",
                    title=f"Input arrives too late: {name}",
                    explanation=explanation,
                    evidence=evidence,
                    repro="\n".join(proof),
                )
            )
        if gaps:
            hits.append(AuditFinding.not_available(self.id, self.title, ". ".join(gaps)))
        return hits
