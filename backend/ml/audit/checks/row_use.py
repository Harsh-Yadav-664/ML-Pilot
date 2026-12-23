"""Opt-in local diagnostic for a claimed independent score."""

from ml.audit.registry import AuditCheck, CheckRegistry
from ml.audit.types import AuditFinding, AuditInput

ROW_CHECKS = CheckRegistry()


@ROW_CHECKS.register
class RowUseCheck(AuditCheck):
    id = "evaluation.row_use"
    title = "Score row reuse"

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        log = inp.row_use
        if log is None:
            return [AuditFinding.not_available(self.id, self.title, "Supply a row-use log.")]
        review = set(log.evaluation)
        findings = []
        for stage, ids in (("preprocessing", log.preprocessing), ("threshold", log.threshold)):
            title = f"Score rows used during {stage} fitting"
            if not ids:
                findings.append(
                    AuditFinding.not_available(
                        self.id,
                        title,
                        f"Supply {stage} row IDs or document why this step was unnecessary.",
                    )
                )
                continue
            shared = len(review.intersection(ids))
            findings.append(
                AuditFinding(
                    check_id=self.id,
                    title=title,
                    status="found" if shared else "clear",
                    severity="critical" if shared else "info",
                    explanation=f"The supplied {stage} log shares {shared} of {len(review)} evaluation rows. Check log completeness and identifiers before claiming independence.",
                    evidence={
                        "stage": stage,
                        "shared_rows": shared,
                        "logged_rows": len(ids),
                        "checked_rows": len(review),
                    },
                    repro=f"assert len(set(inp.row_use.evaluation).intersection(inp.row_use.{stage})) == {shared}",
                )
            )
        return findings
