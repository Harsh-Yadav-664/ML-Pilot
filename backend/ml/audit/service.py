"""The one entry point of a model audit for people (#191): the `mlpilot audit` command, the
`mlpilot.audit(...)` Python function and the `%audit` notebook magic all call `audit` here.

It picks the adapter for what was brought (a predictions column, a model object or file, an HTTP
endpoint), runs every registered check (`run_audit`, so checks added later are picked up) and
builds the report. Pure pandas and pydantic: no server, no metadata database, no network except
the endpoint the user names. IPython is imported only inside `AuditResult.show`.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ml.audit.adapters import (
    HttpModel,
    TableSource,
    from_model,
    from_predictions,
    load_model_file,
    read_table,
)
from ml.audit.checks.availability import with_availability
from ml.audit.checks.evaluation import THRESHOLD_METRICS, metric_for
from ml.audit.runner import run_audit
from ml.audit.types import SEVERITIES, AuditFinding, AuditRun, ClaimedMetric
from ml.reports.audit import AuditReport, build_audit_report

FAIL_ON_CHOICES = (*SEVERITIES, "none")
_CLAIM = re.compile(r"^\s*([A-Za-z_][\w .-]*?)\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%?)\s*$")
UNIT_METRICS = THRESHOLD_METRICS | {"roc_auc", "pr_auc"}


def parse_claim(claim: str | ClaimedMetric | Mapping[str, float] | None) -> ClaimedMetric | None:
    """``"auc=0.91"``, ``{"auc": 0.91}`` or a `ClaimedMetric`: the number the owner reports."""
    if claim is None or isinstance(claim, ClaimedMetric):
        return claim
    if isinstance(claim, Mapping):
        if len(claim) != 1:
            raise ValueError("claim takes one metric, like {'auc': 0.91}")
        ((name, value),) = claim.items()
    else:
        found = _CLAIM.match(claim)
        if found is None:
            raise ValueError(f"claim must look like auc=0.91, not {claim!r}")
        name, value = found.group(1), float(found.group(2)) / (100 if found.group(3) else 1)
    metric = metric_for(str(name))
    if metric is not None and metric.name in UNIT_METRICS and not 0 <= float(value) <= 1:
        raise ValueError(f"{name} lies between 0 and 1, not {value}: write 0.91 or 91%")
    return ClaimedMetric(name=str(name), value=float(value))


@dataclass
class AuditResult:
    """One audit: its findings, the report in three formats, and a verdict for CI."""

    run: AuditRun
    report: AuditReport
    investigation: dict[str, Any] | None = None

    @property
    def findings(self) -> list[AuditFinding]:
        return self.run.findings

    @property
    def verdict(self) -> str:
        return self.report.doc.verdict

    def failing(self, fail_on: str = "high") -> list[AuditFinding]:
        """Findings proven at ``fail_on`` severity or worse; none for ``fail_on="none"``."""
        if fail_on not in FAIL_ON_CHOICES:
            raise ValueError(f"fail_on must be one of {', '.join(FAIL_ON_CHOICES)}")
        if fail_on == "none":
            return []
        worst = SEVERITIES.index(fail_on)  # type: ignore[arg-type]
        return [
            f
            for f in self.findings
            if f.status == "found" and SEVERITIES.index(f.severity) <= worst
        ]

    def to_html(self) -> str:
        return self.report.to_html()

    def to_markdown(self) -> str:
        return self.report.to_markdown()

    def to_json(self) -> str:
        return self.report.to_json()

    def save(self, path: str | Path) -> Path:
        """Write the report: ``.html``, ``.json``, or Markdown for any other name."""
        target = Path(path)
        writers = {".html": self.to_html, ".htm": self.to_html, ".json": self.to_json}
        target.write_text(writers.get(target.suffix.lower(), self.to_markdown)(), encoding="utf-8")
        return target

    def summary(self) -> str:
        """The verdict and one line per finding, for a terminal."""
        counts = self.report.doc.severity_counts
        found = ", ".join(f"{counts[s]} {s}" for s in SEVERITIES if counts[s]) or "none"
        lines = [f"Verdict: {self.verdict}. Findings: {found}."]
        for f in self.findings:
            if f.status == "found":
                lines.append(f"  [{f.severity}] {f.title} ({f.check_id})")
        missing = [f for f in self.findings if f.status == "not_available"]
        if missing:
            lines.append(f"  {len(missing)} check(s) not available on this input:")
            lines.extend(f"    {f.check_id}: {f.not_available_reason}" for f in missing)
        return "\n".join(lines)

    __str__ = summary

    def _repr_html_(self) -> str:  # what a notebook shows: the report, isolated from its CSS
        return (
            f'<iframe srcdoc="{html.escape(self.to_html(), quote=True)}" '
            'style="width:100%;height:640px;border:1px solid #ccc"></iframe>'
        )

    def show(self) -> None:
        """Render the report in a notebook (needs IPython, which a notebook has)."""
        from IPython.display import display

        display({"text/html": self._repr_html_()}, raw=True)


def audit(
    data: TableSource,
    target: str,
    *,
    predictions: str | Sequence[str] | None = None,
    model: Any = None,
    endpoint: str | None = None,
    feature_columns: Sequence[str] | None = None,
    train: TableSource | None = None,
    time_column: str | None = None,
    id_column: str | None = None,
    availability: str | None = None,
    claim: str | ClaimedMetric | Mapping[str, float] | None = None,
    checks: list[str] | None = None,
    seed: int = 0,
    server_mode: bool = False,
    trace_budget: int = 0,
) -> AuditResult:
    """Audit one model on ``data`` (the evaluation rows, with the label column ``target``).

    Bring exactly one of: ``predictions`` (the column, or one column per class, holding the
    model's output), ``model`` (an object with ``predict``, an adapter, or the path of an
    ``.onnx``, ``.skops``, ``.pkl`` or ``.joblib`` file; pickles load only in a locked-down
    subprocess) or ``endpoint`` (a URL that takes ``{"rows": [...]}``). Every registered check
    runs; those the input cannot support are reported as not available, with the reason.
    ``id_column`` names the person, account or device of a row, so that one of them in both the
    training and the evaluation rows is found.
    ``server_mode`` is for a shared server (the API): model files are loaded by the adapters'
    server rules, so pickle and joblib files are refused.
    """
    if sum(x is not None for x in (predictions, model, endpoint)) != 1:
        raise ValueError("bring exactly one of predictions, model or endpoint")
    if trace_budget and (
        not isinstance(predictions, str) or claim is None or not 1 <= trace_budget <= 8
    ):
        raise ValueError("Verification requires a single score column, a claim and 1 to 8 steps")
    metric = parse_claim(claim)
    df = read_table(data)
    common: dict[str, Any] = {"train": train, "time_column": time_column, "claimed_metric": metric}
    opened: Any = None  # an adapter made here (and so closed here), never the caller's own
    try:
        if predictions is not None:
            inp = from_predictions(df, target, predictions, **common)
        else:
            if endpoint is not None:
                cols = list(feature_columns or [c for c in df.columns if c != target])
                opened = HttpModel(endpoint, cols)
            elif isinstance(model, str | Path):
                opened = load_model_file(
                    model, feature_columns=feature_columns, server_mode=server_mode
                )
            inp = from_model(df, target, opened or model, feature_columns=feature_columns, **common)
        if availability is not None:
            inputs = getattr(inp.model, "feature_columns", feature_columns)
            inp = with_availability(inp, inputs, availability)
        if id_column is not None:
            inp = replace(inp, id_column=id_column)
        investigation = None
        if trace_budget:
            from ml.audit.agent import investigate

            investigation = investigate(inp, budget=trace_budget, seed=seed)
        run = run_audit(inp, checks, seed=seed)
        if investigation is not None and investigation["hashes"] != run.data_hashes:
            raise RuntimeError("The investigation and full audit inputs differ")
    finally:
        close = getattr(opened, "close", None)
        if callable(close):
            close()
    return AuditResult(run, build_audit_report(run), investigation)
