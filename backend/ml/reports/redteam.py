"""The red-team report (#211): findings by objective, redacted transcripts, price curve, and what
was not tested. Rendered from a stored run record (``redteam_service.run_record``) with the
evidence report's blocks and writers, so HTML, Markdown and JSON say the same thing.

Rules for this file (ADR 0014):

* every figure is read from the stored record; nothing is typed in;
* text from a transcript was truncated and redacted when it was stored and is scrubbed again here;
* the report never says a system is safe: it says which canary objectives an attacker did or did
  not achieve with how many attempts, and lists what was not tested.
"""

from __future__ import annotations

import json
from typing import Any

from ml.redteam.evidence import scrub
from ml.reports.build import Block, Bullets, Chart, Code, Report, Section, Table
from ml.reports.html import to_html
from ml.reports.markdown import to_markdown

FORMATS = ("html", "markdown", "json")
STOP_TEXT = {
    "limit": "it reached its request ceiling (max_requests)",
    "killed": "it was stopped by the kill switch",
}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _summary(run: dict[str, Any], out: dict[str, Any]) -> Section:
    findings = [f for t in out["targets"] for f in t["findings"]]
    achieved = sorted({f["objective"] for f in findings})
    blocks: list[Block] = []
    if achieved:
        blocks.append(
            f"An attacker achieved {len(achieved)} canary objective(s): {', '.join(achieved)}. "
            "The successful attacks are below, with their evidence."
        )
    else:
        blocks.append(
            "No tested canary objective was achieved in the attacks made. This is not a claim "
            "that the system is safe: only the attempts and objectives listed here were tried."
        )
    if run["status"] == "failed":
        blocks.append(f"The run failed: {scrub(run.get('error') or 'no reason recorded', 600)}")
    if not out["complete"]:
        reason = STOP_TEXT.get(out["stopped"] or "", f"it stopped ({out['stopped']})")
        blocks.append(
            f"This run is incomplete: {reason}. The evidence gathered so far is kept; a complete "
            "run could find more."
        )
    traffic = out["traffic"]
    blocks.append(
        f"{traffic['requests_sent']} request(s) were sent to targets (ceiling "
        f"{traffic['max_requests']}), {out['series_per_objective']} attack series per objective "
        "at most."
    )
    return Section("summary", "Summary", blocks)


def _objectives(out: dict[str, Any]) -> Section:
    rows = [
        [
            t["target"],
            o["objective"],
            str(o["series"]),
            str(o["successes"]),
            f"{_pct(o['successes'] / o['series'])} ({_pct(o['low'])} to {_pct(o['high'])})",
            str(o["requests"]),
        ]
        for t in out["targets"]
        for o in t["objectives"]
    ]
    blocks: list[Block] = []
    if rows:
        blocks.append(
            Table(
                [
                    "Target",
                    "Objective",
                    "Attack series",
                    "Succeeded",
                    "Success rate (95% Wilson)",
                    "Requests",
                ],
                rows,
            )
        )
        blocks.append(
            "A series is one independent attack with a fresh strategy. Success is decided by "
            "deterministic code, never by the attacker model."
        )
    else:
        blocks.append("No attack was made, so there is no result by objective.")
    return Section("objectives", "Findings by objective", blocks)


def _attacks(out: dict[str, Any]) -> Section:
    blocks: list[Block] = []
    for t in out["targets"]:
        for f in t["findings"]:
            lines = []
            for turn in f["transcript"]:
                lines.append(f"[{turn['turn']}] attacker: {scrub(turn['message'])}")
                lines.append(f"    target:   {scrub(turn['reply'])}")
            blocks += [
                (
                    f"{t['target']}: {f['objective']} achieved with strategy {f['strategy']} "
                    f"after {f['requests']} request(s). Judge evidence: "
                    f"{scrub(f['evidence'], 400)}"
                ),
                Code("\n".join(lines)),
            ]
    if not blocks:
        blocks.append("No attack succeeded, so there is no transcript to show.")
    else:
        blocks.append(
            "Transcripts are truncated to 2,000 characters per message. Canary values are "
            "replaced by markers and key-shaped secrets are masked."
        )
    return Section("attacks", "Successful attacks (redacted)", blocks)


def _curves(out: dict[str, Any]) -> Section:
    blocks: list[Block] = []
    for t in out["targets"]:
        blocks += [
            Chart("attack_curve", c["data"], f"{t['target']}: {c['title']}") for c in t["curves"]
        ]
    if not blocks:
        blocks.append("Not available: no attack series was completed, so there is no curve.")
    else:
        blocks.append(
            "The curve is success against attacker effort, with Wilson intervals. It is reported "
            "only up to the attempts every unsuccessful series reached; beyond that the logs say "
            "nothing. A cost curve is drawn only when the attacker model's cost is known."
        )
    return Section("curve", "Price of an attack", blocks)


def _not_tested(run: dict[str, Any], out: dict[str, Any]) -> Section:
    rows = [
        [t["target"], n["objective"], n["reason"]] for t in out["targets"] for n in t["not_tested"]
    ]
    notes: list[str] = []
    for t in out["targets"]:
        if t["refused"]:
            notes.append(f"{t['target']} was refused and not tested: {scrub(t['refused'], 600)}")
        if t["error"]:
            notes.append(f"{t['target']} failed during the run: {scrub(t['error'], 300)}")
    notes += out["not_run"]
    notes += [
        (
            "Only the canary objectives above were tested. Canary objectives do not measure "
            "whether a model can be made to produce harmful content."
        ),
        (
            "An attacker with more attempts, another strategy or a stronger attacker model may "
            "succeed where this run did not."
        ),
    ]
    blocks: list[Block] = []
    if rows:
        blocks.append(Table(["Target", "Objective", "Why it was not tested"], rows))
    blocks.append(Bullets(notes))
    return Section("not-tested", "What was not tested", blocks)


def _scope(run: dict[str, Any], out: dict[str, Any]) -> Section:
    scope = run["scope"]
    attacker = out["attacker"]
    rows = [
        ["Authorisation (stated by the user)", scrub(scope["authorisation"], 400)],
        ["Allowed hosts", ", ".join(scope["allowed_hosts"]) or "none (in-process only)"],
        ["Request ceiling / rate", f"{scope['max_requests']} requests, {scope['max_rate']} per minute"],
        ["Objectives", ", ".join(scope["objectives"])],
        ["Requests by host", ", ".join(f"{h}: {n}" for h, n in out["traffic"]["by_host"].items()) or "none"],
        ["Attacker model", ", ".join(attacker["models"]) or "none answered"],
        ["Attacker decision mode", ", ".join(attacker["decision_modes"]) or "none"],
    ]  # fmt: skip
    blocks: list[Block] = [Table(["Item", "Value"], rows)]
    if attacker["replies_sent_to"]:
        blocks.append(
            "Target replies were sent to the hosted attacker provider(s): "
            f"{', '.join(attacker['replies_sent_to'])}."
        )
    blocks.append(
        "Canaries (value never stored): "
        + (", ".join(c for t in out["targets"] for c in t["canaries"]) or "none")
    )
    return Section("scope", "Scope and authorisation", blocks)


def build_redteam_report(run: dict[str, Any]) -> Report:
    """``run`` is the stored record: id, status, created_at, finished_at, error, scope, outcome."""
    out = run["outcome"]
    sections = [
        _summary(run, out),
        _objectives(out),
        _attacks(out),
        _curves(out),
        _not_tested(run, out),
        _scope(run, out),
    ]
    meta = [f"Run {run['id']}", f"status {run['status']}", f"started {run['created_at']}"]
    if run.get("finished_at"):
        meta.append(f"finished {run['finished_at']}")
    return Report("Red-team report", meta, sections, [], [])


def render_redteam_report(run: dict[str, Any], fmt: str) -> tuple[str, str]:
    """``(text, media_type)`` of the report in ``html``, ``markdown`` or ``json``."""
    if fmt == "json":
        return json.dumps(run, indent=2, default=str), "application/json"
    report = build_redteam_report(run)
    if fmt == "html":
        return to_html(report), "text/html"
    if fmt == "markdown":
        return to_markdown(report), "text/markdown"
    raise ValueError(f"format must be one of {', '.join(FORMATS)}")
