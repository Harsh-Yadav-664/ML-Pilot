"""The audit report (#189): snapshot, JSON schema, honest numbers, verdicts and privacy."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from ml.audit import AuditFinding, AuditInput, run_audit
from ml.reports.audit import (
    REDACTED,
    SCHEMA_FILE,
    WITHHELD,
    AuditReportDoc,
    build_audit_report,
    json_schema,
    sensitive_values_of,
)
from tests.fixtures.audit_report.run import SECRET_EMAIL, SECRET_SALARY, fixture_run
from tests.unit.test_audit_engine import _with_copied_target

SNAPSHOTS = Path(__file__).resolve().parents[1] / "fixtures" / "audit_report"


def _same_as_snapshot(name: str, text: str) -> None:
    path = SNAPSHOTS / name
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        path.write_text(text, encoding="utf-8", newline="\n")
    assert path.read_text(encoding="utf-8") == text, (
        f"{name} changed; if on purpose run with UPDATE_SNAPSHOTS=1 and review the diff"
    )


# --- acceptance: snapshot of the HTML and Markdown report for a fixture audit --------------------


def test_markdown_snapshot():
    _same_as_snapshot("report.md.snap", build_audit_report(fixture_run()).to_markdown())


def test_html_snapshot():
    _same_as_snapshot("report.html", build_audit_report(fixture_run()).to_html())


def test_json_snapshot():
    _same_as_snapshot("report.json", build_audit_report(fixture_run()).to_json())


def test_html_is_one_self_contained_file_without_script():
    html = build_audit_report(fixture_run()).to_html()
    assert "<script" not in html and "http://" not in html and "https://" not in html


# --- acceptance: the JSON schema file is committed and validated ---------------------------------


def test_schema_file_is_the_one_the_code_generates():
    assert SCHEMA_FILE.read_text(encoding="utf-8") == json_schema(), (
        "run `python -m ml.reports.audit` from backend/ to rewrite the schema file"
    )


def _check(schema: dict, node: object, where: str = "$") -> None:
    """The part of JSON Schema the generated schema uses: type, required, properties, const, $ref."""
    defs = schema.get("$defs", {})

    def resolve(s: dict) -> dict:
        return defs[s["$ref"].rsplit("/", 1)[1]] if "$ref" in s else s

    def walk(s: dict, value: object, at: str) -> None:
        s = resolve(s)
        if "anyOf" in s:
            errors = []
            for option in s["anyOf"]:
                try:
                    walk(option, value, at)
                    return
                except AssertionError as exc:
                    errors.append(str(exc))
            raise AssertionError(f"{at}: no alternative matches: {errors}")
        if "const" in s:
            assert value == s["const"], f"{at}: expected {s['const']!r}"
        if "enum" in s:
            assert value in s["enum"], f"{at}: {value!r} not in {s['enum']}"
        kind = s.get("type")
        types = {
            "object": dict,
            "array": list,
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "null": type(None),
        }
        if kind:
            assert isinstance(value, types[kind]), f"{at}: expected {kind}, got {value!r}"
        if kind == "object":
            assert isinstance(value, dict)
            missing = set(s.get("required", [])) - set(value)
            assert not missing, f"{at}: missing {sorted(missing)}"
            props = s.get("properties", {})
            if s.get("additionalProperties") is False:
                assert set(value) <= set(props), (
                    f"{at}: unexpected {sorted(set(value) - set(props))}"
                )
            for k, v in value.items():
                if k in props:
                    walk(props[k], v, f"{at}.{k}")
                elif isinstance(s.get("additionalProperties"), dict):
                    walk(s["additionalProperties"], v, f"{at}.{k}")
        if kind == "array":
            assert isinstance(value, list)
            for i, v in enumerate(value):
                walk(s["items"], v, f"{at}[{i}]")

    walk(schema, node, where)


@pytest.mark.parametrize("claim", [True, False])
def test_report_json_validates_against_the_committed_schema(claim: bool):
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    doc = json.loads(build_audit_report(fixture_run(claim=claim)).to_json())
    _check(schema, doc)
    assert doc["schema_version"] == 1
    AuditReportDoc.model_validate(doc)


def test_schema_check_rejects_a_wrong_document():
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    doc = json.loads(build_audit_report(fixture_run()).to_json())
    for broken in (
        {**doc, "schema_version": 2},
        {**doc, "verdict": "fine"},
        {k: v for k, v in doc.items() if k != "findings"},
        {**doc, "extra": 1},
    ):
        with pytest.raises(AssertionError):
            _check(schema, broken)


# --- acceptance: no value of a sensitive column in the report ------------------------------------


def _sensitive():
    data = pd.DataFrame({"email": [SECRET_EMAIL, "joe@example.org"], "salary": [71234.5, 50000.0]})
    return sensitive_values_of(data, ["email", "salary"])


@pytest.mark.parametrize("show_values", [False, True])
def test_report_never_contains_a_value_of_a_sensitive_column(show_values: bool):
    run = fixture_run(leaky_evidence=True)
    secrets = {SECRET_EMAIL, SECRET_SALARY, "joe@example.org"}
    # Control: the secrets are in the audit, and without redaction they would reach the report.
    unprotected = build_audit_report(run, show_values=True)
    assert SECRET_EMAIL in unprotected.to_markdown() and SECRET_SALARY in unprotected.to_json()

    report = build_audit_report(run, sensitive_values=_sensitive(), show_values=show_values)
    for text in (report.to_markdown(), report.to_html(), report.to_json()):
        for secret in secrets:
            assert secret not in text
    assert REDACTED in report.to_markdown()


def test_evidence_text_is_withheld_unless_it_is_a_known_descriptive_key():
    doc = build_audit_report(fixture_run(leaky_evidence=True)).doc
    evidence = doc.findings[0].evidence
    assert evidence["example"] == WITHHELD and evidence["values"] == [WITHHELD, WITHHELD]
    assert evidence["category"] == "L2" and evidence["rows_checked"] == 300


def test_sensitive_values_are_redacted_in_the_repro_and_titles_too():
    run = fixture_run()
    f = run.findings[0].model_copy(
        update={
            "title": f"Copy for {SECRET_EMAIL}",
            "repro": f"assert df['email'].iloc[0] == '{SECRET_EMAIL}'",
        }
    )
    run = run.model_copy(update={"findings": [f, *run.findings[1:]]})
    report = build_audit_report(run, sensitive_values=_sensitive())
    assert SECRET_EMAIL not in report.to_markdown() + report.to_html() + report.to_json()


# --- every number comes from the audit; not available is said ---------------------------------


def test_every_logged_number_is_the_value_stored_in_the_audit():
    run = fixture_run()
    report = build_audit_report(run).report
    by_key = {s["key"]: s for s in report.numbers}
    assert by_key["claimed_metric.value"]["value"] == 0.91
    assert by_key["findings[1].evidence.score"]["value"] == run.findings[1].evidence["score"]
    assert by_key["rows"]["value"] == 300
    assert not [
        s for s in report.numbers if s["key"].startswith("findings[3]")
    ]  # clear: no figures


def test_not_available_checks_are_listed_with_their_reason_and_nothing_is_invented():
    run = fixture_run()
    doc = build_audit_report(run).doc
    assert [(c.check_id, c.reason) for c in doc.not_checked] == [
        (f.check_id, f.not_available_reason) for f in run.findings if f.status == "not_available"
    ]
    md = build_audit_report(run).to_markdown()
    assert "## What we did not check" in md and "needs a time column; the input has none" in md
    assert doc.honest_metric is None
    assert "| roc_auc | 0.910 | not available | not available |" in md


def test_honest_metric_is_read_from_an_evaluation_finding_and_the_gap_is_computed():
    run = fixture_run()
    honest = AuditFinding(
        check_id="evaluation.honest_reevaluation",
        severity="high",
        title="The claimed metric does not hold up",
        explanation="A time-based split gives a much lower score.",
        evidence={"metric": "roc_auc", "honest_value": 0.712},
        repro="assert True",
        status="found",
    )
    run = run.model_copy(update={"findings": [*run.findings[:4], honest]})
    report = build_audit_report(run)
    assert report.doc.honest_metric is not None and report.doc.honest_metric.value == 0.712
    assert "| roc_auc | 0.910 | 0.712 | -0.198 |" in report.to_markdown()


# --- verdicts ----------------------------------------------------------------------------------


def _verdict(*findings: AuditFinding) -> str:
    run = fixture_run().model_copy(update={"findings": list(findings)})
    return build_audit_report(run).doc.verdict


def test_verdicts():
    run = fixture_run()
    critical, high, medium = run.findings[:3]
    clear, missing = run.findings[3:5]
    assert _verdict(critical, high, clear) == "do not ship"
    assert _verdict(high, clear) == "issues found"
    assert _verdict(medium) == "issues found"
    assert _verdict(clear) == "trustworthy"
    assert _verdict(clear, missing) == "trustworthy"
    assert _verdict(missing) == "inconclusive"  # nothing ran: never "trustworthy"
    assert _verdict() == "inconclusive"


def test_trustworthy_with_unchecked_items_says_so():
    run = fixture_run()
    clear, missing = run.findings[3:5]
    md = build_audit_report(run.model_copy(update={"findings": [clear, missing]})).to_markdown()
    assert "1 check(s) could not run" in md


# --- end to end on a real audit ----------------------------------------------------------------


def test_report_of_a_real_audit_has_the_repro_and_validates():
    df = _with_copied_target()
    run = run_audit(
        AuditInput(data=df, target="churn"), ["leakage.target_copy", "leakage.id_column"]
    )
    report = build_audit_report(run)
    assert report.doc.verdict == "do not ship"
    (finding,) = report.doc.findings
    assert finding.check_id == "leakage.target_copy" and finding.column == "status_flag"
    exec(finding.repro, {"df": df})  # noqa: S102  (our own deterministic snippet)
    assert finding.repro in report.to_markdown()
    _check(json.loads(SCHEMA_FILE.read_text(encoding="utf-8")), json.loads(report.to_json()))


def test_a_one_letter_sensitive_value_is_redacted():
    from ml.reports.audit import _redactor

    assert "'F'" not in _redactor({"F", "M"})("df['sex'] == 'F'")
