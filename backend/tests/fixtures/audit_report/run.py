"""A fixed `AuditRun` for the report tests: hand-written, so hashes and versions never change."""

from __future__ import annotations

from typing import Any

from ml.audit import AuditFinding, AuditRun, ClaimedMetric

SECRET_EMAIL = "jane.doe@example.org"  # a value of the sensitive column `email`
SECRET_SALARY = "71234.5"  # a value of the sensitive column `salary`


def fixture_run(*, leaky_evidence: bool = False, claim: bool = True) -> AuditRun:
    copy_evidence: dict[str, Any] = {
        "rows_checked": 300,
        "distinct_values": 2,
        "category": "L2",
        "table": "data",
    }
    if leaky_evidence:  # a check that (wrongly) put cell values into its evidence
        copy_evidence |= {"example": SECRET_EMAIL, "values": [SECRET_EMAIL, SECRET_SALARY]}
    findings = [
        AuditFinding(
            check_id="leakage.target_copy",
            severity="critical",
            title="Copy of the target among the features: 'status_flag'",
            explanation=(
                "'status_flag' is a one-to-one relabelling of the target"
                + (f" (for example {SECRET_EMAIL})" if leaky_evidence else "")
                + "."
            ),
            evidence=copy_evidence,
            repro=(
                "pair = df[['status_flag', 'churn']].dropna()\n"
                "assert pair.groupby('status_flag')['churn'].nunique().max() == 1"
            ),
            status="found",
            column="status_flag",
        ),
        AuditFinding(
            check_id="leakage.single_feature_predictiveness",
            severity="high",
            title="One feature alone predicts the target: 'tenure_days'",
            explanation="'tenure_days' alone separates the classes almost perfectly.",
            evidence={
                "metric": "roc_auc",
                "score": 0.9312,
                "folds": 3,
                "rows": 300,
                "model": "decision tree, depth 3",
            },
            repro="# df: your data table\nassert df[['tenure_days', 'churn']].corr().iloc[0, 1] != 0",
            status="found",
            column="tenure_days",
        ),
        AuditFinding(
            check_id="leakage.duplicate_rows",
            severity="medium",
            title="Duplicated rows",
            explanation="Some rows appear more than once.",
            evidence={"duplicated_rows": 24, "share": 0.08, "conflicting_groups": 0, "flag": True},
            repro="assert df.duplicated().sum() > 0",
            status="found",
        ),
        AuditFinding.clear(
            "leakage.id_column",
            "Row identifier among the features",
            "No column looks like a row identifier.",
        ),
        AuditFinding.not_available(
            "evaluation.honest_reevaluation",
            "Honest re-evaluation of the claimed metric",
            "needs predictions or a model; the input has neither",
        ),
        AuditFinding.not_available(
            "time.future_rows", "Rows after the cutoff", "needs a time column; the input has none"
        ),
    ]
    return AuditRun(
        target="churn",
        time_column=None,
        rows=300,
        claimed_metric=ClaimedMetric(name="roc_auc", value=0.91, split="80/20 random split")
        if claim
        else None,
        seed=0,
        data_hashes={"data": "ab" * 32},
        check_versions={f.check_id: "1" for f in findings},
        library_versions={"python": "3.12.0", "mlpilot": "0.0.0", "pandas": "2.0.0"},
        llm=None,
        findings=findings,
    )
