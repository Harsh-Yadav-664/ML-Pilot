"""The leakage scanner's checks (`ml.validation.leakage`) as audit checks: thin wrappers.

Each wrapper runs one existing `Check` exactly as `scan()` would (row identifiers found first, so
the checks that skip them see the same set) and converts its `Finding`s. The detection logic stays
in `ml/validation/leakage.py`, the one implementation. The table scanned is the training table
when the audit has one (the rows the model learned from), otherwise the evaluation data.

The checks after the wrappers (#184) look at the train and evaluation tables together, because the
model owner built the split: train/test overlap, preprocessing fitted on all rows, a random split
of time-ordered rows, features recorded after the outcome, and a target proxy whose impact is
measured by re-scoring without the column. Their detection code is in `ml/validation/leakage.py`.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pandas as pd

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
    holdout_score,
    model_score,
    overlap_by_chance,
    overlap_masks,
    post_outcome_signals,
    scaling_fitted_on_all,
    time_interleaving,
    time_ordered_resplit,
    train_test_overlap,
)

# leakage severity -> audit severity. `block` is proof of a leak; `warn` is a strong suspicion.
SEVERITY: dict[str, Severity] = {"block": "critical", "warn": "medium", "info": "info"}


class LeakageAuditCheck(AuditCheck):
    leakage_check: ClassVar[type[Check]]
    severity_map: ClassVar[dict[str, Severity]] = SEVERITY

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        return super().missing(inp) or cls.leakage_check.skip_reason(_table(inp)[0], inp.target)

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


# Removing a column must cost the model at least this much score for the column to count as
# carrying the model (a near-perfect column that other columns replace is suspicious, not decisive).
DECISIVE_DROP = 0.03


def _table(inp: AuditInput) -> tuple[pd.DataFrame, str]:
    return (inp.data, "data") if inp.train is None else (inp.train, "train")


def _id_columns(table: pd.DataFrame, target: str) -> set[str]:
    context = Context()
    IdColumnCheck().run(table, target, context)
    return context.id_columns


def _scores(with_: tuple[str, float] | None, without: tuple[str, float] | None) -> dict[str, Any]:
    if with_ is None or without is None:
        return {}
    return {
        "metric": with_[0],
        "score_with": round(with_[1], 4),
        "score_without": round(without[1], 4),
        "score_drop": round(with_[1] - without[1], 4),
    }


def _drop_impact(table: pd.DataFrame, target: str, column: str, seed: int) -> dict[str, Any]:
    """The cross-validated score with every column and without `column` (IDs never used)."""
    ids = _id_columns(table, target)
    return _scores(
        model_score(table, target, drop=ids, seed=seed),
        model_score(table, target, drop=ids | {column}, seed=seed),
    )


@register
class SingleFeatureAudit(LeakageAuditCheck):
    id = "leakage.single_feature_predictiveness"
    version = "2"
    title = "One feature alone predicts the target"
    clear_explanation = "No single feature predicts the target almost perfectly."
    leakage_check = SingleFeatureCheck
    # 0.90-0.98 AUC (or R2) from one column in a depth-3 tree is rarely a real signal.
    severity_map: ClassVar[dict[str, Severity]] = {**SEVERITY, "warn": "high"}

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        """Target proxy: the scanner's severity stands only if removing the column costs score."""
        table, _ = _table(inp)
        out = []
        for f in super().run(inp, seed):
            assert f.column is not None
            impact = _drop_impact(table, inp.target, f.column, seed)
            if impact:
                decisive = impact["score_drop"] >= DECISIVE_DROP
                severity: Severity = (
                    ("critical" if f.severity == "critical" else "high") if decisive else "medium"
                )
                f = f.model_copy(
                    update={
                        "severity": severity,
                        "evidence": {**f.evidence, **impact},
                        "explanation": f"{f.explanation} Re-scored without it, the other columns "
                        f"reach {impact['score_without']} {impact['metric']} (all columns: "
                        f"{impact['score_with']}).",
                    }
                )
            out.append(f)
        return out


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

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        if inp.train is not None:  # scaling fitted on the training rows alone is correct
            return "with training rows, leakage.preprocessing_fit_on_all answers this exactly"
        return super().missing(inp)


# --- checks on the train and evaluation tables together (#184) ------------------------------------


def _share_severity(share: float, cap: Severity = "critical") -> Severity | None:
    """How bad it is that this share of the evaluation rows is also on the training side."""
    order: tuple[Severity, ...] = ("critical", "high", "medium")
    if share < 0.05:
        return None
    level: Severity = "critical" if share >= 0.5 else "high" if share >= 0.2 else "medium"
    return order[max(order.index(level), order.index(cap))]


class _TrainCheck(AuditCheck):
    """A check that compares the training rows with the evaluation rows."""

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        if inp.train is None:
            return "this check needs the training rows (train), which the audit input does not have"
        return super().missing(inp)


def _tables_repro(*lines: str) -> str:
    header = "# train, test: your training rows and your evaluation rows as pandas DataFrames"
    return "\n".join([header, *lines])


@register
class TrainTestOverlapAudit(_TrainCheck):
    id = "leakage.train_test_overlap"
    title = "Evaluation rows also in the training rows"
    clear_explanation = (
        "At most 5% of the evaluation rows have a copy or a same-entity row in train."
    )

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        assert inp.train is not None
        train, test, target = inp.train, inp.data, inp.target
        r = train_test_overlap(train, test, target, inp.id_column)
        masks = overlap_masks(train, test, target, inp.id_column)
        ids = set(r["id_columns_ignored"])
        near = "a near copy (numbers equal to 3 digits, text equal ignoring case and spaces)"
        rows: list[tuple[str, str, str, Severity, str]] = [
            ("exact_share", "exact", "Exact copies", "critical", "an exact copy"),
            ("near_only_share", "near_only", "Near copies", "high", near),
            ("id_share", "same_id", "Same entity", "high", f"the same {inp.id_column!r}"),
        ]
        out = []
        chance = overlap_by_chance(train, test, ids, target, seed)
        for key, mask_key, label, cap, what in rows:
            if key not in r or _share_severity(r[key], cap) is None:
                continue
            expected = chance.get(mask_key, 0.0)
            severity = _share_severity(r[key] - expected, cap)
            if severity is None:
                out.append(
                    AuditFinding.not_available(
                        self.id,
                        f"{label} of training rows in the evaluation rows",
                        f"{r[key]:.1%} of the evaluation rows equal a training row, but the features "
                        f"take so few values that {expected:.1%} would by chance; name an id column "
                        "to tell copies from look-alikes",
                    )
                )
                continue
            impact = _scores(
                holdout_score(train, test, target, drop=ids, seed=seed),
                holdout_score(train, test[~masks[mask_key]], target, drop=ids, seed=seed),
            )
            evidence: dict[str, Any] = {
                key: round(r[key], 4),
                "train_rows": r["train_rows"],
                "test_rows": r["test_rows"],
                "id_columns_ignored": r["id_columns_ignored"],
            }
            if expected:
                evidence["share_by_chance"] = round(expected, 4)
            if impact:  # "without" means: without the overlapping evaluation rows
                evidence |= {
                    "metric": impact["metric"],
                    "score_with_overlap": impact["score_with"],
                    "score_without_overlap": impact["score_without"],
                }
            if key == "id_share":
                evidence |= {"id_column": inp.id_column, "shared_ids": r["shared_ids"]}
            tail = (
                f" Without those rows the score is {impact['score_without']} instead of "
                f"{impact['score_with']} {impact['metric']}."
                if impact
                else ""
            )
            out.append(
                AuditFinding(
                    check_id=self.id,
                    severity=severity,
                    title=f"{label} of training rows in the evaluation rows",
                    explanation=(
                        f"{r[key]:.1%} of the evaluation rows have {what} among the training "
                        "rows. A model that has seen these rows is scored on memory, not on "
                        "prediction, so the score is inflated." + tail
                    ),
                    evidence=evidence,
                    repro=_tables_repro(
                        "from ml.validation.leakage import train_test_overlap",
                        f"r = train_test_overlap(train, test, {target!r}, id_column={inp.id_column!r})",
                        f"assert round(r[{key!r}], 4) == {evidence[key]!r}, r",
                        "print(r)",
                    ),
                    status="found",
                )
            )
        return out


@register
class PreprocessingFitOnAllAudit(_TrainCheck):
    id = "leakage.preprocessing_fit_on_all"
    title = "Scaler fitted on train and test together"
    clear_explanation = "No column was scaled with statistics of the evaluation rows."

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        assert inp.train is not None
        out = []
        for f in scaling_fitted_on_all(inp.train, inp.data, inp.target):
            out.append(
                AuditFinding(
                    check_id=self.id,
                    severity="medium",  # the effect of scaling statistics is small; not re-scored
                    title=f"{self.title}: {f.column!r}",
                    explanation=f.explanation,
                    evidence={**f.evidence, "category": f.category},
                    repro=_tables_repro(
                        "from ml.validation.leakage import scaling_fitted_on_all",
                        f"found = [f for f in scaling_fitted_on_all(train, test, {inp.target!r}) if f.column == {f.column!r}]",
                        f"assert found and found[0].evidence == {f.evidence!r}, found",
                        "print(found[0].explanation)",
                    ),
                    status="found",
                    column=f.column,
                )
            )
        return out


@register
class RandomSplitTimeOrderAudit(_TrainCheck):
    id = "leakage.random_split_time_order"
    title = "Evaluation rows interleaved in time with training rows"
    clear_explanation = "The evaluation rows are (almost) all newer than the training rows."
    needs_time = True

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        assert inp.train is not None and inp.time_column is not None
        tc, target = inp.time_column, inp.target
        r = time_interleaving(inp.train, inp.data, tc)
        if r is None:
            reason = f"the time column {tc!r} cannot be read as times in both tables"
            return [AuditFinding.not_available(self.id, self.title, reason)]
        share = r["share_before_train_end"]
        if share < 0.05:
            return []
        drop = _id_columns(inp.train, target) | {tc}
        by_time = time_ordered_resplit(inp.train, inp.data, tc)
        scores = _scores(
            holdout_score(inp.train, inp.data, target, drop=drop, seed=seed),
            holdout_score(*by_time, target, drop=drop, seed=seed),
        )
        evidence = {**r, "share_before_train_end": round(share, 4), "time_column": tc}
        tail = ""
        if scores:
            evidence |= {
                "metric": scores["metric"],
                "score_random_split": scores["score_with"],
                "score_time_split": scores["score_without"],
            }
            tail = (
                f" Re-split by time (same sizes) the score is {scores['score_without']} instead "
                f"of {scores['score_with']} {scores['metric']}."
            )
        severity: Severity = (
            "high" if share >= 0.5 and scores.get("score_drop", 0.0) >= 0.02 else "medium"
        )
        return [
            AuditFinding(
                check_id=self.id,
                severity=severity,
                title=self.title,
                explanation=(
                    f"{share:.1%} of the evaluation rows are older than the newest training row "
                    f"({r['train_latest']}). The split ignores time, so the model is scored on "
                    "the past it was trained next to, not on the future it will face." + tail
                ),
                evidence=evidence,
                repro=_tables_repro(
                    "from ml.validation.leakage import time_interleaving",
                    f"r = time_interleaving(train, test, {tc!r})",
                    f"assert round(r['share_before_train_end'], 4) == {evidence['share_before_train_end']!r}, r",
                    "print(r)",
                ),
                status="found",
            )
        ]


@register
class PostOutcomeFeaturesAudit(AuditCheck):
    id = "leakage.post_outcome_features"
    title = "Feature recorded after the outcome"
    clear_explanation = "No feature is filled only for one outcome, or dated after its own row."

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        table, _ = _table(inp)
        if inp.time_column is None and table[inp.target].dropna().nunique() != 2:
            return "this check needs a two-class target or a time column, and the audit input has neither"
        return super().missing(inp)

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        table, which = _table(inp)
        target, tc = inp.target, inp.time_column
        ids = _id_columns(table, target)
        out = []
        for s in post_outcome_signals(table, target, tc, skip=ids):
            col, kind = s["column"], s["kind"]
            impact = _drop_impact(table, target, col, seed)
            decisive = impact.get("score_drop", 0.0) >= DECISIVE_DROP
            if kind == "populated_by_class":
                key = "auc"
                plain = f"print(df.groupby({target!r})[{col!r}].apply(lambda v: v.isna().mean()))"
                severity: Severity = "critical" if s["auc"] >= 0.98 and decisive else "high"
                explanation = (
                    f"'{col}' is empty for different shares of each outcome "
                    f"({s['empty_share_by_class']}); whether it is filled predicts '{target}' "
                    f"with AUC {s['auc']}. A value that exists only after the outcome (a "
                    "cancellation reason, a discharge date) is not known when the model must predict."
                )
            else:
                key, plain = "share_after", "pass"
                severity = "high" if s["share_after"] >= 0.5 else "medium"
                explanation = (
                    f"'{col}' is dated after the row's own time ({tc!r}) in {s['share_after']:.1%} "
                    "of rows, so it holds information from after the moment the model must predict."
                )
            if impact:
                explanation += (
                    f" Re-scored without it: {impact['score_without']} instead of "
                    f"{impact['score_with']} {impact['metric']}."
                )
            repro = [
                f"# df: your {which} table as a pandas DataFrame",
                plain,
                "from ml.validation.leakage import post_outcome_signals",
                f"sig = post_outcome_signals(df, {target!r}, time_column={tc!r}, skip={sorted(ids)!r})",
                f"s = next((s for s in sig if s['column'] == {col!r} and s['kind'] == {kind!r}), None)",
                f"assert s is not None and s[{key!r}] == {s[key]!r}, sig",
                "print(s)",
            ]
            out.append(
                AuditFinding(
                    check_id=self.id,
                    severity=severity,
                    title=f"{self.title}: {col!r}",
                    explanation=explanation,
                    evidence={**s, **impact, "table": which},
                    repro="\n".join(repro),
                    status="found",
                    column=col,
                )
            )
        return out
