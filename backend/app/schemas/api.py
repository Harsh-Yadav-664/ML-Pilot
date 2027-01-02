"""Request and response models of the resource API (`/api/v1/projects/...`).

These models are the contract with the frontend: the OpenAPI schema generated from
them is turned into `frontend/src/api/schema.d.ts`, and CI fails when the two drift.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ml.agents.modes import Mode
from ml.reports.audit import AuditReportDoc

# ---- Datasets (immutable data versions) -------------------------------------------------


class SampleDatasetRequest(BaseModel):
    dataset_name: str = "telecom_churn"


class SqlSnapshotRequest(BaseModel):
    """Run one read-only query and store the result as a data version.

    Name a saved connection (``connection_id``, see /connections) or, until the UI moves to
    those, pass a ``connection_string`` (never stored or echoed). Exactly one of the two.
    """

    connection_id: str | None = Field(None, description="A saved connection of this project")
    connection_string: str | None = Field(
        None, description="Legacy: read-only connection; never stored or echoed"
    )
    query: str


class DatasetInfo(BaseModel):
    """What loading data returns: the stored version and its columns."""

    data_version_id: str
    short_hash: str
    filename: str
    columns: list[str]
    total_rows: int
    default_target: str | None = None


class DataMetrics(BaseModel):
    total_rows: int
    total_columns: int
    missing_data_percent: float
    duplicate_rows: int


class ColumnProfile(BaseModel):
    name: str
    dtype: Literal["int", "float", "category", "datetime", "bool", "string"]
    role: Literal["feature", "target", "id"]
    missing_pct: float
    unique: int
    dist: list[float]


class LeakageFinding(BaseModel):
    id: str
    column: str
    message: str
    severity: Literal["low", "medium", "high"]
    category: str
    check: str
    evidence: dict[str, Any]


class FeatureSuggestion(BaseModel):
    name: str
    formula: str
    reason: str
    risk: str = ""
    required_columns: list[str] = Field(default_factory=list)
    availability_assumption: str = ""
    llm: dict[str, Any] | None = Field(
        None, description="Provider, model, cost and decision_mode of the call that proposed it"
    )


# ---- Experiments ------------------------------------------------------------------------


class SuggestionIn(BaseModel):
    name: str | None = None
    formula: str | None = None
    reason: str | None = None


class RunExperimentRequest(BaseModel):
    data_version_id: str
    target_column: str
    model_name: str | None = None
    parent_id: str | None = None
    feature_suggestion: SuggestionIn = Field(default_factory=SuggestionIn)


class DatasetTargetRequest(BaseModel):
    data_version_id: str
    target_column: str


class ExperimentNode(BaseModel):
    """One experiment as the UI's experiment tree shows it."""

    id: str
    parent_id: str | None
    data_version_id: str | None
    model_name: str
    status: str
    metrics: dict[str, float | None]
    runtime_seconds: float
    created_at: datetime
    title: str
    feature: str | None
    decision: Literal["keep", "reject", "suggest", "baseline", "none"]
    error: str | None
    hypothesis_mode: str | None = Field(
        None, description="'fallback' when the idea came from the offline stub, not a real LLM"
    )
    on_champion_path: bool
    champion: bool


class ExportScript(BaseModel):
    experiment_id: str
    filename: str
    script: str
    manifest: dict[str, Any] | None = Field(
        None,
        description=(
            "What the export was made under: the run's audit gate and any override note (#200). "
            "Empty for an experiment that belongs to no table run"
        ),
    )


class AuditOverride(BaseModel):
    """A person's reason to export a model its audit blocked; kept in the run manifest."""

    note: str = Field(min_length=10, max_length=2000, description="Why the block is overridden")


class AuditOverrideRead(BaseModel):
    run_id: str
    status: str = Field(description="Still blocked: an override allows export, not ready")
    audit: dict[str, Any] = Field(description="The run's audit record, with the override")


# ---- Agent jobs -------------------------------------------------------------------------


class AutoOptimizeRequest(BaseModel):
    data_version_id: str
    target_column: str
    n_hypotheses: int = Field(5, ge=1, le=20)
    mode: Mode | None = Field(None, description="Overrides the project's mode for this run")


class JobRead(BaseModel):
    """A background job (app/jobs/runner.py)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    progress: float
    current_step: str | None
    cancel_requested: bool
    error: str | None
    result: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class JobEventRead(BaseModel):
    """One entry of a job's ordered event log."""

    model_config = ConfigDict(from_attributes=True)

    seq: int
    ts: datetime
    # every kind a job emits: the steps and the old agent's events, then those of the run loop
    type: Literal[
        "step",
        "proposal",
        "guard",
        "cv_result",
        "decision",
        "checkpoint",
        "log",
        "baseline",
        "resume",
        "feature_proposal",
        "feature_decision",
        "budget_stop",
        "checkpoint_answered",
        "suggestion",
        "settings_changed",
        "run_finished",
        "mlflow",
    ]
    payload: dict[str, Any]


# ---- Chat -------------------------------------------------------------------------------


class AskRequest(BaseModel):
    query: str
    data_version_id: str | None = None
    target_column: str | None = None


class AskResponse(BaseModel):
    answer: str
    grounding_context: str


class Debrief(BaseModel):
    debrief: str
    feature_importances: dict[str, float]
    importance_method: str


# ---- Model audits ------------------------------------------------------------------------


class AuditSummary(BaseModel):
    """A model audit without its report (the list)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str | None
    status: Literal["queued", "running", "succeeded", "failed"]
    input: dict[str, Any] = Field(description="What was audited: names and columns, never rows")
    verdict: Literal["trustworthy", "issues found", "do not ship", "inconclusive"] | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class InvestigationStep(BaseModel):
    """Only diagnostic counts and replay metadata are exposed by the web view."""

    tool: str
    why: str
    version: str
    proof_sha256: str
    verified: bool
    seconds: float
    found: int
    unavailable: int


class InvestigationRead(BaseModel):
    outcome: Literal["review", "abstain", "blocked"]
    trace: list[InvestigationStep]
    requests: list[str]
    not_run: list[str]
    budget: int
    executions: int
    seconds: float
    hashes: dict[str, str]
    seed: int
    cost_usd: float
    mode: Literal["deterministic"]


class SuggestedFix(BaseModel):
    """A fix from the fixed menu of `ml.audit.fixes`, with code to apply it to your own tables."""

    model_config = ConfigDict(from_attributes=True)

    kind: str
    check_id: str
    description: str
    code: str
    safe: bool = Field(description="Whether `mlpilot fix` applies it in auto mode")


class FixTrial(BaseModel):
    """A paired comparison on folds of the training rows, which decides an improvement."""

    description: str
    metric: str
    gain: float = Field(description="Mean reduction of the loss per row")
    low: float
    high: float
    kept: bool


class FixOutcome(BaseModel):
    """What an approved retrain did. The audit it belongs to is the one of the refitted model."""

    fix_of: str = Field(description="The audit the fixes came from; it is unchanged")
    applied: list[str]
    not_applied: list[str] = Field(description="Approved, but not applied: each with the reason")
    trials: list[FixTrial]
    metric: str | None
    before: float | None
    after: float | None
    problems_before: int
    problems_after: int | None
    note: str
    earlier_retrains: int = Field(description="Retrains already scored on these evaluation rows")


class AuditRead(AuditSummary):
    """A model audit; ``report`` is set once it has succeeded."""

    report: AuditReportDoc | None
    investigation: InvestigationRead | None = None
    fixes: list[SuggestedFix] = Field(
        default_factory=list, description="Suggested only, until a person approves them"
    )
    fix_blocked: str | None = Field(
        None, description="Why these fixes cannot be applied here, and what to ask for"
    )
    earlier_retrains: int = Field(0, description="Retrains already scored on these evaluation rows")
    outcome: FixOutcome | None = Field(None, description="Set on the audit of a refitted model")
