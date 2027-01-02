"""The audit report (#189): HTML, Markdown and JSON of one `AuditRun`, with proof for each finding.

Reuses the evidence report's blocks and writers (`build.Report`, `to_html`, `to_markdown`) and its
`Numbers` log. Rules for this file:

* a figure comes from the `AuditRun` (or a count derived from it) through ``n.num``; the claimed
  metric is shown as the owner's claim, never as evidence;
* a check that could not run is listed with its reason in "What we did not check"; a missing
  honest metric says "not available", never a guess;
* privacy (rule 6): numbers and flags in evidence are aggregates and are shown. Text in evidence
  could be a cell value, so it is shown only for known descriptive keys (`SAFE_TEXT_KEYS`) unless
  the caller opts in with ``show_values``. Whatever is shown, every value of a sensitive column
  (``sensitive_values``) is replaced by ``[redacted]`` in every text that comes from a finding.
  Numeric cells are not recognisable among aggregates; a check must not put raw numeric cells in
  its evidence.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ml.audit.types import SEVERITIES, AuditFinding, AuditRun, ClaimedMetric, LLMUsage, Severity
from ml.reports.build import Block, Bullets, Code, Report, Section, Table
from ml.reports.html import to_html
from ml.reports.markdown import to_markdown
from ml.reports.numbers import Numbers

REPORT_SCHEMA_VERSION = 1
SCHEMA_FILE = (
    Path(__file__).resolve().parents[3] / "docs" / "schemas" / "audit-report.v1.schema.json"
)
REDACTED = "[redacted]"
WITHHELD = "[withheld: may contain data values]"
# Evidence text that describes how a number was made, not a cell value.
SAFE_TEXT_KEYS = {
    "metric",
    "model",
    "category",
    "table",
    "leakage_severity",
    "tokens",
    "matched",
    "filter",
    "id_column",
}
MAX_EVIDENCE_ROWS = 40
_KEY = re.compile(r"^[A-Za-z0-9_]+$")

Verdict = Literal["trustworthy", "issues found", "do not ship", "inconclusive"]
VERDICT_TEXT: dict[str, str] = {
    "do not ship": "At least one critical problem was proven. The reported performance cannot be trusted.",
    "issues found": "No critical problem was proven, but the findings below weaken the reported performance.",
    "trustworthy": "Every check that could run found nothing. See what we did not check below.",
    "inconclusive": "The model itself could not be judged on this input, so nothing can be said about it. See what we did not check below for the reasons.",
}

# What to do about each check's finding (static advice, written by us, not by an LLM).
IMPACT: dict[str, str] = {
    "leakage.availability": "A historical score can reproduce even when an input would be missing at the decision point.",
    "leakage.id_column": "The model can memorise rows by their identifier, so scores on rows it has seen look better than they are.",
    "leakage.target_copy": "The model can read the answer from this column. Its score says nothing about predictions made when the answer is not known.",
    "leakage.name_tokens": "The column name suggests it is recorded after the outcome. If so, it is not available when the model must predict.",
    "leakage.single_feature_predictiveness": "A single column that predicts this well usually carries the answer itself, which inflates the score.",
    "leakage.duplicate_rows": "Copies of a row can land on both sides of a random split, which inflates the test score.",
    "leakage.global_normalisation": "Statistics computed on all rows let information from the test rows reach the training rows.",
}
FIX: dict[str, str] = {
    "leakage.availability": "Rebuild the feature as of prediction time or exclude it. Retrain and compare on a later holdout.",
    "leakage.id_column": "Drop the column from the features. Keep it only to join tables or to keep one entity on one side of the split.",
    "leakage.target_copy": "Remove the column, or rebuild it from data that exists before the prediction time, then re-evaluate.",
    "leakage.name_tokens": "Check when the column is recorded. If it is known only after the outcome, remove it.",
    "leakage.single_feature_predictiveness": "Find out how the column is made. If it uses the outcome or later data, remove or rebuild it, then re-evaluate.",
    "leakage.duplicate_rows": "Remove exact duplicates before splitting, or split so that duplicates stay on one side.",
    "leakage.global_normalisation": "Fit scalers and encoders on the training rows only, then apply them to the rest.",
}
GENERIC_IMPACT: dict[str, str] = {
    "critical": "Proven problem: the reported performance is not what the model will do in use.",
    "high": "Likely to change the reported performance noticeably.",
    "medium": "May change the reported performance; check before relying on it.",
    "low": "Small effect on the reported performance.",
    "info": "For information; no effect on the verdict.",
}
GENERIC_FIX = "Run the reproduction snippet, then fix the cause it points at and audit again."


class HonestMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float
    source_check: str


class ReportFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    check_id: str
    severity: Severity
    title: str
    explanation: str
    column: str | None
    evidence: dict[str, Any]
    impact: str
    repro: str
    suggested_fix: str


class NotChecked(BaseModel):
    model_config = ConfigDict(extra="forbid")
    check_id: str
    title: str
    reason: str


class RunInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str
    time_column: str | None
    rows: int
    seed: int
    data_hashes: dict[str, str]
    check_versions: dict[str, str]
    library_versions: dict[str, str]
    llm: LLMUsage | None


class AuditReportDoc(BaseModel):
    """The JSON of the report. `schema_version` changes when a field is removed or changes meaning."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    verdict: Verdict
    severity_counts: dict[Severity, int]
    claimed_metric: ClaimedMetric | None
    honest_metric: HonestMetric | None
    findings: list[ReportFinding]
    clear_checks: list[str]
    not_checked: list[NotChecked]
    run: RunInfo


@dataclass
class AuditReport:
    report: Report
    doc: AuditReportDoc

    def to_html(self) -> str:
        return to_html(self.report)

    def to_markdown(self) -> str:
        return to_markdown(self.report)

    def to_json(self) -> str:
        return self.doc.model_dump_json(indent=2) + "\n"


def sensitive_values_of(data: Any, columns: Iterable[str]) -> set[str]:
    """Every distinct cell of the given columns of a data frame, as text, for the redaction."""
    out: set[str] = set()
    for col in columns:
        out |= {str(v) for v in data[col].dropna().unique()}
    return out


def _redactor(values: Collection[str]) -> Callable[[str], str]:
    # Whole-value matches only (so a value 'ab' does not shred 'table'); longest first.
    todo = sorted({v for v in values if len(v) >= 2 or v.isalpha()}, key=len, reverse=True)

    def redact(text: str) -> str:
        for v in todo:
            if v in text:
                text = re.sub(rf"(?<!\w){re.escape(v)}(?!\w)", REDACTED, text)
        return text

    return redact


def _evidence(value: Any, safe: bool, redact: Callable[[str], str]) -> Any:
    """Evidence for the report: aggregates kept, text kept only when allowed, nothing unredacted."""
    if isinstance(value, dict):
        return {k: _evidence(v, safe or str(k) in SAFE_TEXT_KEYS, redact) for k, v in value.items()}
    if isinstance(value, list):
        return [_evidence(v, safe, redact) for v in value]
    if isinstance(value, str):
        return redact(value) if safe else WITHHELD
    return value  # numbers, booleans, None


def _leaves(
    node: Any, label: str = "", path: str | None = ""
) -> Iterable[tuple[str, str | None, Any]]:
    """(label, record path or None when the key cannot be a path, leaf) for a filtered evidence."""
    if isinstance(node, dict):
        for k, v in node.items():
            ok = path is not None and bool(_KEY.match(str(k)))
            yield from _leaves(
                v, f"{label}.{k}" if label else str(k), f"{path}.{k}" if ok else None
            )
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _leaves(v, f"{label}[{i}]", None if path is None else f"{path}[{i}]")
    else:
        yield label, path, node


def _shown(n: Numbers, label: str, path: str | None, leaf: Any) -> str:
    if isinstance(leaf, bool):
        return "yes" if leaf else "no"
    if leaf is None:
        return "none"
    if isinstance(leaf, int | float):
        if path is None:
            return WITHHELD
        return n.num(path, "int" if isinstance(leaf, int) else "f4")
    return str(leaf)


def _language(repro: str) -> str:
    return "sql" if repro.lstrip().upper().startswith(("SELECT", "WITH")) else "python"


def _impact(n: Numbers, base: str, f: AuditFinding, redact: Callable[[str], str]) -> str:
    ev = f.evidence

    def number(key: str) -> bool:
        return isinstance(ev.get(key), int | float) and not isinstance(ev.get(key), bool)

    if f.check_id == "leakage.single_feature_predictiveness" and number("score"):
        metric = f" {redact(str(ev['metric']))}" if isinstance(ev.get("metric"), str) else ""
        return (
            f"On its own this column scores {n.num(f'{base}.evidence.score', 'f3')}{metric} in a "
            f"depth-3 tree. {IMPACT[f.check_id]}"
        )
    if f.check_id == "leakage.duplicate_rows" and number("share"):
        return f"{n.num(f'{base}.evidence.share', 'pct1')}% of the rows have an exact duplicate. {IMPACT[f.check_id]}"
    return IMPACT.get(f.check_id) or GENERIC_IMPACT[f.severity]


def _honest(run: AuditRun) -> tuple[HonestMetric, int] | None:
    """The metric an `evaluation.*` check measured honestly (`metric` and `honest_value`)."""
    for i, f in enumerate(run.findings):
        v = f.evidence.get("honest_value")
        name = f.evidence.get("metric")
        if (
            f.check_id.startswith("evaluation.")
            and isinstance(name, str)
            and isinstance(v, int | float)
            and not isinstance(v, bool)
        ):
            return HonestMetric(name=name, value=float(v), source_check=f.check_id), i
    return None


# The checks that look at what the model predicts; the others only look at the table around it.
JUDGES_MODEL = {
    "challenger.baselines",
    "evaluation.claimed_metric",
    "evaluation.honest_split",
    "robustness.calibration",
    "robustness.perturbation",
    "slices.discovery",
}
CHECKS_CLAIM = {"evaluation.claimed_metric", "evaluation.honest_split"}


def _unjudged(run: AuditRun) -> bool:
    """Nothing ran, or what the audit was asked about was not looked at: no check could use the
    model's predictions, or none could check the claim. A tidy table is not a trustworthy model."""
    ran = {f.check_id for f in run.findings if f.status != "not_available"}
    asked = {f.check_id for f in run.findings}
    questions = [asked]
    if "predictions" in run.data_hashes:
        questions.append(JUDGES_MODEL & asked)
    if run.claimed_metric is not None:
        questions.append(CHECKS_CLAIM & asked)
    return not asked or any(q and not q & ran for q in questions)


def _verdict(run: AuditRun) -> Verdict:
    found = [f for f in run.findings if f.status == "found"]
    if any(f.severity == "critical" for f in found):
        return "do not ship"
    if any(f.severity != "info" for f in found):
        return "issues found"
    return "inconclusive" if _unjudged(run) else "trustworthy"


def build_audit_report(
    run: AuditRun, *, sensitive_values: Collection[str] = (), show_values: bool = False
) -> AuditReport:
    """The report of one audit. ``sensitive_values`` are redacted everywhere they could appear
    (see `sensitive_values_of`); ``show_values`` shows evidence text that is not known to be safe."""
    redact = _redactor(sensitive_values)
    verdict = _verdict(run)
    order = {s: i for i, s in enumerate(SEVERITIES)}
    found = sorted(
        ((i, f) for i, f in enumerate(run.findings) if f.status == "found"),
        key=lambda p: (order[p[1].severity], p[0]),
    )
    counts: dict[Severity, int] = {s: sum(f.severity == s for _, f in found) for s in SEVERITIES}
    clear = [f for f in run.findings if f.status == "clear"]
    missing = [f for f in run.findings if f.status == "not_available"]
    honest = _honest(run)
    claim = run.claimed_metric

    comparable = honest is not None and claim is not None and honest[0].name == claim.name
    gap_value = honest[0].value - claim.value if comparable and honest and claim else None
    records: dict[str, Any] = run.model_dump()
    records["summary"] = {
        "counts": counts,
        "found": len(found),
        "clear": len(clear),
        "not_checked": len(missing),
        "gap": gap_value,
    }
    n = Numbers(records)

    # --- summary
    summary: list[Block] = [f"Verdict: {verdict}. {VERDICT_TEXT[verdict]}"]
    summary.append(
        Table(
            ["Severity", "Findings"],
            [[s, n.num(f"summary.counts.{s}", "int")] for s in SEVERITIES],
        )
    )
    if claim is None:
        summary.append("Claimed metric: none was given.")
    else:
        shown_honest = (
            n.num(f"findings[{honest[1]}].evidence.honest_value", "f3")
            if honest
            else "not available"
        )
        gap = n.sign("summary.gap", "f3") if comparable else "not available"
        summary.append(
            Table(
                ["Metric", "Claimed by the owner", "Honest re-evaluation", "Difference"],
                [[redact(claim.name), n.num("claimed_metric.value", "f3"), shown_honest, gap]],
            )
        )
        how = f" Measured by the owner as: {redact(claim.split)}." if claim.split else ""
        summary.append(
            "The claimed value is the owner's number, shown to be checked, not as evidence."
            + how
            + ("" if honest else " No check measured an honest value for it.")
        )
    if verdict == "trustworthy" and missing:
        summary.append(
            f"{n.num('summary.not_checked', 'int')} check(s) could not run; the verdict covers only the others."
        )
    sections = [Section("summary", "Summary", summary)]

    # --- findings
    out_findings: list[ReportFinding] = []
    for k, (i, f) in enumerate(found, start=1):
        base = f"findings[{i}]"
        ev = _evidence(f.evidence, show_values, redact)
        rows = [
            [label, _shown(n, label, None if path is None else f"{base}.evidence{path}", leaf)]
            for label, path, leaf in _leaves(ev, "", "")
        ]
        extra = len(rows) - MAX_EVIDENCE_ROWS
        blocks: list[Block] = [redact(f.explanation)]
        if f.column:
            blocks.append(f"Column: {f.column}")
        if rows:
            blocks.append(Table(["Evidence", "Value"], rows[:MAX_EVIDENCE_ROWS]))
            if extra > 0:
                blocks.append(f"{extra} more evidence value(s) are in the JSON report.")
        impact = redact(_impact(n, base, f, redact))
        fix = FIX.get(f.check_id, GENERIC_FIX)
        repro = redact(f.repro)
        blocks += [
            f"Impact: {impact}",
            "Reproduce it on your data:",
            Code(repro, _language(repro)),
            f"Suggested fix: {fix}",
        ]
        title = redact(f.title)
        sections.append(Section(f"finding-{k}", f"{k}. {f.severity.upper()}: {title}", blocks))
        out_findings.append(
            ReportFinding(
                id=f"F{k}",
                check_id=f.check_id,
                severity=f.severity,
                title=title,
                explanation=redact(f.explanation),
                column=f.column,
                evidence=ev,
                impact=impact,
                repro=repro,
                suggested_fix=fix,
            )
        )
    if not found:
        sections.append(Section("findings", "Findings", ["No check found a problem."]))

    # --- checks that found nothing, checks that could not run
    if clear:
        sections.append(
            Section(
                "clear",
                "Checks that found nothing",
                [Bullets([f"{redact(c.title)} ({c.check_id})" for c in clear])],
            )
        )
    not_checked = [
        NotChecked(
            check_id=m.check_id, title=redact(m.title), reason=redact(m.not_available_reason or "")
        )
        for m in missing
    ]
    sections.append(
        Section(
            "not-checked",
            "What we did not check",
            [
                Table(
                    ["Check", "Why not"],
                    [[f"{c.title} ({c.check_id})", c.reason] for c in not_checked],
                )
            ]
            if not_checked
            else ["Every selected check ran."],
        )
    )

    # --- how to reproduce the audit itself
    repro_rows = (
        [["data hash " + k, v] for k, v in run.data_hashes.items()]
        + [["check " + k, v] for k, v in run.check_versions.items()]
        + [["library " + k, v] for k, v in run.library_versions.items()]
        + ([["LLM", f"{run.llm.provider} {run.llm.model}"]] if run.llm else [["LLM", "none used"]])
    )
    sections.append(
        Section(
            "reproduce",
            "How to reproduce this audit",
            [
                f"Seed {n.num('seed', 'int')}. The same data, checks and library versions give the same findings.",
                Table(["Item", "Value"], repro_rows),
            ],
        )
    )

    meta = [
        f"target {run.target}",
        f"{n.num('rows', 'int')} rows",
        f"report schema v{REPORT_SCHEMA_VERSION}",
    ]
    report = Report("Model audit report", meta, sections, n.log(), n.verbatim)
    doc = AuditReportDoc(
        verdict=verdict,
        severity_counts=counts,
        claimed_metric=claim,
        honest_metric=honest[0] if honest else None,
        findings=out_findings,
        clear_checks=[c.check_id for c in clear],
        not_checked=not_checked,
        run=RunInfo(**run.model_dump(include=set(RunInfo.model_fields))),
    )
    return AuditReport(report, doc)


def json_schema() -> str:
    return json.dumps(AuditReportDoc.model_json_schema(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":  # python -m ml.reports.audit: rewrite the committed schema file
    SCHEMA_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCHEMA_FILE.write_text(json_schema(), encoding="utf-8")
    print(f"wrote {SCHEMA_FILE}")
