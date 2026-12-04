"""The leakage scanner's checks (`ml.validation.leakage`) as audit checks: thin wrappers.

Each wrapper runs one existing `Check` exactly as `scan()` would (row identifiers found first, so
the checks that skip them see the same set) and converts its `Finding`s. The detection logic stays
in `ml/validation/leakage.py`, the one implementation. The table scanned is the training table
when the audit has one (the rows the model learned from), otherwise the evaluation data.
"""

from __future__ import annotations

from typing import ClassVar

from ml.audit.registry import AuditCheck, register
from ml.audit.types import AuditFinding, AuditInput, Severity
from ml.validation.leakage import (
    Check,
    Context,
    DuplicateRowsCheck,
    Finding,
    GlobalNormalisationCheck,
    IdColumnCheck,
    NameTokenCheck,
    SingleFeatureCheck,
    TargetCopyCheck,
)

# leakage severity -> audit severity. `block` is proof of a leak; `warn` is a strong suspicion.
SEVERITY: dict[str, Severity] = {"block": "critical", "warn": "medium", "info": "info"}


class LeakageAuditCheck(AuditCheck):
    leakage_check: ClassVar[type[Check]]
    severity_map: ClassVar[dict[str, Severity]] = SEVERITY

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        table, which = (inp.data, "data") if inp.train is None else (inp.train, "train")
        context = Context(seed=seed)
        if self.leakage_check is not IdColumnCheck:
            IdColumnCheck().run(table, inp.target, context)  # fills context.id_columns
        found = self.leakage_check().run(table, inp.target, context)
        return [self._convert(f, inp.target, which, seed) for f in found]

    def _convert(self, f: Finding, target: str, which: str, seed: int) -> AuditFinding:
        return AuditFinding(
            check_id=self.id,
            severity=self.severity_map[f.severity],
            title=self.title if f.column is None else f"{self.title}: {f.column!r}",
            explanation=f.explanation,
            evidence={
                **f.evidence,
                "category": f.category,
                "leakage_severity": f.severity,
                "table": which,
            },
            repro=self._repro(f, target, which, seed),
            status="found",
            column=f.column,
        )

    def _repro(self, f: Finding, target: str, which: str, seed: int) -> str:
        """Python that re-runs the same check on the user's table and asserts the finding."""
        name = self.leakage_check.__name__
        imports = sorted({"Context", "IdColumnCheck", name})
        lines = [
            f"# df: your {which} table as a pandas DataFrame",
            *self.plain_repro(f, target),
            f"from ml.validation.leakage import {', '.join(imports)}",
            f"ctx = Context(seed={seed})",
        ]
        if name != "IdColumnCheck":
            lines.append(
                f"IdColumnCheck().run(df, {target!r}, ctx)  # row IDs first, as scan() does"
            )
        match = "f.column is None" if f.column is None else f"f.column == {f.column!r}"
        lines += [
            f"found = [f for f in {name}().run(df, {target!r}, ctx) if {match}]",
            "assert found, 'not reproduced'",
            "print(found[0].explanation, found[0].evidence)",
        ]
        return "\n".join(lines)

    def plain_repro(self, f: Finding, target: str) -> list[str]:
        """Optional plain pandas lines that show the problem without MLPilot."""
        return []


@register
class IdColumnAudit(LeakageAuditCheck):
    id = "leakage.id_column"
    title = "Row identifier among the features"
    clear_explanation = "No column looks like a row identifier."
    leakage_check = IdColumnCheck


@register
class TargetCopyAudit(LeakageAuditCheck):
    id = "leakage.target_copy"
    title = "Copy of the target among the features"
    clear_explanation = (
        "No column is a one-to-one relabelling or exact monotone copy of the target."
    )
    leakage_check = TargetCopyCheck

    def plain_repro(self, f: Finding, target: str) -> list[str]:
        col = f.column
        if "spearman" in f.evidence:
            return [
                f"pair = df[[{col!r}, {target!r}]].dropna()",
                f"assert abs(pair[{col!r}].corr(pair[{target!r}], method='spearman')) > 0.999",
            ]
        return [
            f"pair = df[[{col!r}, {target!r}]].dropna()",
            f"assert pair.groupby({col!r})[{target!r}].nunique().max() == 1  # one target per value",
            f"assert pair.groupby({target!r})[{col!r}].nunique().max() == 1  # and back",
        ]


@register
class NameTokenAudit(LeakageAuditCheck):
    id = "leakage.name_tokens"
    title = "Column name points at the outcome"
    clear_explanation = "No column name points at the target or at post-outcome information."
    leakage_check = NameTokenCheck


@register
class SingleFeatureAudit(LeakageAuditCheck):
    id = "leakage.single_feature_predictiveness"
    title = "One feature alone predicts the target"
    clear_explanation = "No single feature predicts the target almost perfectly."
    leakage_check = SingleFeatureCheck
    # 0.90-0.98 AUC (or R2) from one column in a depth-3 tree is rarely a real signal.
    severity_map: ClassVar[dict[str, Severity]] = {**SEVERITY, "warn": "high"}


@register
class DuplicateRowsAudit(LeakageAuditCheck):
    id = "leakage.duplicate_rows"
    title = "Duplicated rows"
    clear_explanation = "Exact duplicate rows (IDs ignored) are at most 5% of the table."
    leakage_check = DuplicateRowsCheck


@register
class GlobalNormalisationAudit(LeakageAuditCheck):
    id = "leakage.global_normalisation"
    title = "Scaled on the whole file"
    clear_explanation = "No column looks min-max scaled or standardised over the whole file."
    leakage_check = GlobalNormalisationCheck
