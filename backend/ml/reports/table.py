"""The report of a single-table run (#198): what was split how, what the numbers are.

It is built like the relational report (``build.py``): from ``records`` only, every figure goes
through ``Numbers.num`` and every stored string through ``Numbers.text``, so a number that is not
in the records cannot appear. It says less than the relational report because a table has no task
spec, no label windows and no point-in-time guard; it says so in the limitations.
"""

from __future__ import annotations

from typing import Any

from ml.reports.build import Bullets, Report, Section, Table, _get
from ml.reports.numbers import Numbers

LIMITS = [
    (
        "It was trained and tested on this one table. How it does on rows that differ from the "
        "table (another period, another customer base) is not measured."
    ),
    (
        "It ranks rows. Its scores were not checked for calibration, so a score is not a "
        "probability."
    ),
    (
        "Its features are patterns in this table, not causes, and nothing here says they still "
        "hold after the data changes (there is no drift monitoring)."
    ),
    (
        "The audit covers only the checks its report lists; a check that could not run is "
        "listed there as not checked, not as passed."
    ),
]


def build_table_report(records: dict[str, Any]) -> Report:
    n = Numbers(records)
    sections = [
        _summary(records, n),
        _audit(records, n),
        _split(records, n),
        _features(records, n),
        _limits(records),
        _reproduce(records, n),
    ]
    meta = [
        f"Run {n.text('run.id')}",
        f"status {n.text('run.status')}",
        f"data version {n.text('run.data_version')}",
    ]
    return Report(f"{n.text('table.name')}: model report", meta, sections, n.log(), n.verbatim)


def _summary(r: dict[str, Any], n: Numbers) -> Section:
    s = Section("summary", "Summary")
    s.blocks.append(
        f"Question: how well can {n.text('table.target')} be predicted from the other columns of "
        f"the table ({n.num('table.rows', 'int')} rows, {n.num('table.columns', 'int')} columns)?"
    )
    final = r["final"]
    test = final.get("test_metrics")
    if test:
        s.blocks.append(
            "Answer: on the test rows, "
            + _split_phrase(r, n)
            + f", the model's PR-AUC is {n.num('final.test_metrics.pr_auc', 'f4')}, against "
            f"{n.num('final.test_metrics.base_rate', 'f4')} for guessing at the base rate "
            f"({n.num('final.test_metrics.n_test', 'int')} rows scored). "
            "The test rows were scored once, after every decision was made."
        )
        body = [
            _row(r, n, label, key, fmt)
            for label, key, fmt in (
                ("PR-AUC", "pr_auc", "f4"),
                ("ROC-AUC", "roc_auc", "f4"),
                ("F1", "f1", "f4"),
                ("Accuracy", "accuracy", "f4"),
                ("Precision", "precision", "f4"),
                ("Recall", "recall", "f4"),
                ("Base rate", "base_rate", "f4"),
            )
            if key in test or key in final["val_metrics"]
        ]
        s.blocks.append(Table(["Metric", "Test", "Validation", "Baseline, validation"], body))
    else:
        why = final.get("test_error")
        s.blocks.append(
            "Answer: not available. The model could not be scored on the test rows"
            + (f": {n.text('final.test_error')}" if why else "")
            + f". Validation PR-AUC is {n.num('final.val_metrics.pr_auc', 'f4')}."
        )
    s.blocks.append(
        f"Model: {n.text('run.engine')}, {n.num('final.n_features', 'int')} feature column(s), "
        f"{n.num('features_summary.kept', 'int')} of {n.num('features_summary.tried', 'int')} "
        "proposed formula feature(s) kept."
    )
    s.blocks.append(
        "The validation column is what the run used to stop the model early and to pick "
        "features, so it is higher than what to expect on new data. Only the test column "
        "estimates that."
    )
    return s


def _audit(r: dict[str, Any], n: Numbers) -> Section:
    """The audit gate (#200): whether the model is ready, why, and where the audit report is."""
    s = Section("audit", "Audit of the model")
    a = r["audit"]
    s.blocks.append(
        f"Status: {n.text('audit.status')}. {n.text('audit.reason')} "
        f"Verdict of the audit: {n.text('audit.verdict')}."
    )
    if a["blocking"]:
        s.blocks.append(
            Table(
                ["Check", "Finding"],
                [
                    [n.text(f"audit.blocking[{i}].check_id"), n.text(f"audit.blocking[{i}].title")]
                    for i in range(len(a["blocking"]))
                ],
            )
        )
    if a.get("override"):
        s.blocks.append(
            f"The block was overridden on {n.text('audit.override.at')} with this note: "
            f"{n.text('audit.override.note')}"
        )
    elif a["status"] == "blocked":
        s.blocks.append(
            "A blocked model is not marked ready and is not exported, unless someone records a "
            "note that overrides the block."
        )
    s.blocks.append(f"Audit report, with the proof of each finding: {n.text('audit.report')}")
    return s


def _split_phrase(r: dict[str, Any], n: Numbers) -> str:
    kind = r["split"]["split_type"]
    if kind == "time":
        return f"the latest rows (from {n.text('split.test_from')})"
    if kind == "grouped":
        return f"ids the model never saw ({n.num('split.ids_in_test', 'int')} of them)"
    return "a random share of rows"


def _row(r: dict[str, Any], n: Numbers, label: str, key: str, fmt: str) -> list[str]:
    cells = []
    for root in ("final.test_metrics", "final.val_metrics", "baseline.val_metrics"):
        data = _get(r, root)
        cells.append(n.num(f"{root}.{key}", fmt) if data and key in data else "n/a")
    return [label, *cells]


def _split(r: dict[str, Any], n: Numbers) -> Section:
    s = Section("split", "How the rows were split")
    s.blocks.append(f"Split: {n.text('split.split_type')}. {n.text('split.reason')}")
    if r["split"].get("notes"):
        s.blocks.append(
            Bullets([n.text(f"split.notes[{i}]") for i in range(len(r["split"]["notes"]))])
        )
    s.blocks.append(
        Table(
            ["Part", "Rows", "Used for"],
            [
                ["Train", n.num("split.n_train", "int"), "fitting the model and the features"],
                ["Validation", n.num("split.n_val", "int"), "stopping the model early"],
                ["Test", n.num("split.n_test", "int"), "scored once, at the end"],
            ],
        )
    )
    s.blocks.append(
        "Features are accepted by code on "
        + {
            "temporal": "expanding time windows over the train and validation rows",
            "grouped": "folds that keep each id in one part, over the train and validation rows",
            "random": "repeated random folds over the train and validation rows",
        }[r["split"]["acceptance_fold_kind"]]
        + f" ({n.num('split.acceptance_folds', 'int')} folds); the test rows take no part in it."
    )
    if r["split"].get("val_from") is not None:
        s.blocks.append(
            f"The validation rows start {n.text('split.val_from')} and the test rows start "
            f"{n.text('split.test_from')}."
        )
    if r["excluded"]:
        s.blocks.append("Columns that are not features, and why:")
        s.blocks.append(
            Table(
                ["Column", "Why"],
                [
                    [n.text(f"excluded[{i}].name"), n.text(f"excluded[{i}].reason")]
                    for i in range(len(r["excluded"]))
                ],
            )
        )
    return s


def _features(r: dict[str, Any], n: Numbers) -> Section:
    s = Section("features", "Features tried")
    tried = r["features"]
    if r["llm"]["calls"]:
        models = ", ".join(n.text(f"llm.models[{i}]") for i in range(len(r["llm"]["models"])))
        s.blocks.append(
            f"Language model: {models}, {n.num('llm.calls', 'int')} call(s), estimated cost "
            f"${n.num('llm.cost_usd', 'usd')}."
        )
    if not tried:
        s.blocks.append(
            "No feature was proposed. "
            + (
                "No language model answered, so this is the automatic baseline only."
                if r["run"].get("stop_reason") == "no_llm"
                else "The run stopped before the first proposal."
            )
        )
        return s
    rows = []
    for i, f in enumerate(tried):
        gain = f.get("gain")
        rows.append(
            [
                n.text(f"features[{i}].name"),
                n.text(f"features[{i}].formula") if f.get("formula") else "n/a",
                n.text(f"features[{i}].decision"),
                n.num(f"features[{i}].gain.mean_gain", "f4") if gain else "not tested",
                n.num(f"features[{i}].gain.margin", "f4") if gain else "n/a",
            ]
        )
    s.blocks.append(
        Table(["Feature", "Formula", "Decision", "Mean paired gain", "Gain needed"], rows)
    )
    s.blocks.append(
        "A feature is kept only if its mean paired gain on the same folds beats the margin; the "
        "decision is made by code, not by the language model."
    )
    return s


def _limits(r: dict[str, Any]) -> Section:
    s = Section("limitations", "What this does not show")
    items = list(LIMITS)
    kind = r["split"]["split_type"]
    if kind == "time":
        items.insert(
            0,
            "The test rows are the latest part of the table. If the world changes after the "
            "last row, the numbers above will not hold.",
        )
    if kind in ("stratified", "random"):
        items.insert(
            0,
            "Rows were split at random. If rows of one customer or one period are related, this "
            "estimate can be too good; name a time column or an id column to split by it.",
        )
    s.blocks.append(Bullets(items))
    return s


def _reproduce(r: dict[str, Any], n: Numbers) -> Section:
    s = Section("reproduce", "To reproduce it")
    s.blocks.append(
        f"Seed {n.num('run.seed', 'int')}, {n.text('run.engine')} "
        f"{n.text('run.engine_version')}, data version {n.text('run.data_version')}. "
        f"Stopped: {n.text('run.stop_reason')}."
    )
    return s
