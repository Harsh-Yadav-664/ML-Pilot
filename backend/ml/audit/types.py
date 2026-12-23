"""Core types of the model audit engine (ADR 0013): what goes in, what comes out.

An audit takes an `AuditInput` and returns an `AuditRun` holding one or more `AuditFinding`s per
check. A finding is `found` (with a reproducible snippet), `clear`, or `not_available` (with the
reason). Pure pandas/numpy/pydantic: no FastAPI, no metadata database, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

Severity = Literal["critical", "high", "medium", "low", "info"]
Status = Literal["found", "clear", "not_available"]
SEVERITIES: tuple[Severity, ...] = ("critical", "high", "medium", "low", "info")


def _builtin(value: Any) -> Any:
    """Evidence as plain JSON values: numpy scalars and arrays become Python numbers and lists."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_builtin(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _builtin(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_builtin(v) for v in value]
    return value


class AuditFinding(BaseModel):
    """One result of one check. Produced by deterministic code only, never by an LLM."""

    model_config = ConfigDict(extra="forbid")

    check_id: str
    severity: Severity
    title: str
    explanation: str  # plain words
    evidence: dict[str, Any] = {}  # the numbers behind the finding
    repro: str = ""  # Python or SQL that shows the finding on the user's data
    status: Status
    not_available_reason: str | None = None
    column: str | None = None  # the column the finding is about, when there is one

    @field_validator("evidence")
    @classmethod
    def _plain_evidence(cls, value: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = _builtin(value)
        return out

    @model_validator(mode="after")
    def _consistent(self) -> AuditFinding:
        if self.status == "found" and not self.repro.strip():
            raise ValueError("a found finding needs a repro snippet")
        if self.status != "found" and self.severity != "info":
            raise ValueError(f"a {self.status} result has severity 'info', not {self.severity!r}")
        if (self.status == "not_available") != bool(self.not_available_reason):
            raise ValueError("not_available_reason is required for, and only for, not_available")
        return self

    @classmethod
    def clear(cls, check_id: str, title: str, explanation: str) -> AuditFinding:
        return cls(
            check_id=check_id, severity="info", title=title, explanation=explanation, status="clear"
        )

    @classmethod
    def not_available(cls, check_id: str, title: str, reason: str) -> AuditFinding:
        return cls(
            check_id=check_id,
            severity="info",
            title=title,
            explanation=f"Not checked: {reason}",
            status="not_available",
            not_available_reason=reason,
        )


class ClaimedMetric(BaseModel):
    """The model owner's reported number, to be checked, never trusted."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float
    split: str | None = None  # how the owner says it was measured


class LLMUsage(BaseModel):
    """Which LLM an audit used, if any (hypotheses, #190). Checks themselves never use one."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str


@runtime_checkable
class ModelAdapter(Protocol):
    """Anything that predicts for a feature table; adapters (#183) wrap real models in this."""

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True, repr=False)
class RowUse:
    """Opaque row keys in score order and unique keys by fitting stage."""

    evaluation: tuple[str, ...]
    preprocessing: tuple[str, ...] = ()
    threshold: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.evaluation or not (self.preprocessing or self.threshold):
            raise ValueError("Supply evaluation keys and at least one logged stage")
        for keys in (self.evaluation, self.preprocessing, self.threshold):
            if (
                not isinstance(keys, tuple)
                or len(keys) > 50000
                or any(
                    not isinstance(k, str) or not k or len(k) > 128 or k != k.strip() for k in keys
                )
                or len(keys) != len(set(keys))
            ):
                raise ValueError(
                    "Use up to 50000 unique nonempty text keys per stage, at most 128 characters each"
                )


@dataclass(frozen=True)
class AuditInput:
    """What an audit looks at.

    `data` holds the evaluation rows: features plus the label column `target`. `predictions`
    (aligned with `data`, a Series or one column per class) and `model` are optional; so are
    the rows the model was trained on (`train`, same columns), a time column in both tables and
    the metric the owner claims and the sensitive attributes the user declares. Checks declare what they need; the runner skips the rest.
    """

    data: pd.DataFrame
    target: str
    predictions: pd.Series | pd.DataFrame | None = None
    model: ModelAdapter | None = None
    train: pd.DataFrame | None = None
    time_column: str | None = None
    claimed_metric: ClaimedMetric | None = None
    id_column: str | None = None  # an entity that must not be in both train and data (#184)
    sensitive_columns: tuple[str, ...] = ()  # attributes the user wants a per-group table for

    model_inputs: tuple[str, ...] = ()
    availability: tuple[tuple[str, str], ...] = ()

    row_use: RowUse | None = None

    def _validate_availability(self) -> None:
        inputs = self.model_inputs
        if not inputs or len(set(inputs)) != len(inputs):
            raise ValueError("Give the model's feature columns once each to check availability.")
        allowed = set(self.data.columns) - {self.target}
        if not set(inputs) <= allowed:
            raise ValueError(
                "Model features must exist in the data and exclude labels and predictions."
            )
        if self.time_column == self.target:
            raise ValueError("The prediction time cannot be the label.")
        rules: dict[str, str] = {}
        for name, rule in self.availability:
            if not name or name not in allowed or name in rules:
                raise ValueError(f"Unknown or repeated feature in availability: {name!r}.")
            if rule.startswith("@"):
                if rule[1:] not in allowed or rule[1:] in (name, self.time_column):
                    raise ValueError(f"Give a distinct arrival time column for {name!r}.")
            elif rule not in ("before", "after"):
                raise ValueError(f"Use {name}=before, {name}=after or {name}=@timestamp_column.")
            rules[name] = rule

    def __post_init__(self) -> None:
        if self.row_use is not None and len(self.row_use.evaluation) != len(self.data):
            raise ValueError("Expected one evaluation key per scored row")
        if self.availability:
            self._validate_availability()
        if self.target not in self.data.columns:
            raise ValueError(f"target column {self.target!r} is not in the data")
        if self.time_column is not None and self.time_column not in self.data.columns:
            raise ValueError(f"time column {self.time_column!r} is not in the data")
        for table in (self.data, self.train):
            if (
                self.id_column is not None
                and table is not None
                and self.id_column not in table.columns
            ):
                raise ValueError(
                    f"id column {self.id_column!r} is not in the data and the train table"
                )
        absent = [c for c in self.sensitive_columns if c not in self.data.columns]
        if absent:
            raise ValueError(f"sensitive columns {absent} are not in the data")
        if self.predictions is not None and len(self.predictions) != len(self.data):
            raise ValueError(
                f"predictions have {len(self.predictions)} rows, the data has {len(self.data)}"
            )
        if self.train is not None and self.target not in self.train.columns:
            raise ValueError(f"target column {self.target!r} is not in the train table")
        if self.train is not None and self.time_column not in (None, *self.train.columns):
            raise ValueError(f"time column {self.time_column!r} is not in the train table")
        if self.model is not None and not isinstance(self.model, ModelAdapter):
            raise ValueError("model must have a predict(X) method")


class AuditRun(BaseModel):
    """One audit: its findings plus everything needed to reproduce them."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    target: str
    time_column: str | None
    rows: int
    claimed_metric: ClaimedMetric | None
    seed: int
    data_hashes: dict[str, str]  # sha256 of data, train and predictions (those given)
    check_versions: dict[str, str]
    library_versions: dict[str, str]
    llm: LLMUsage | None
    findings: list[AuditFinding]
