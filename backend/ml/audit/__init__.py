"""Model audit engine (ADR 0013): find what is wrong with a model, with proof for each finding.

Independent of FastAPI and the metadata database: the CLI, a notebook and the server all call
`run_audit` on an `AuditInput`.
"""

from ml.audit.registry import REGISTRY, AuditCheck, CheckRegistry, register
from ml.audit.runner import Gate, frame_hash, gate, run_audit
from ml.audit.types import (
    SEVERITIES,
    AuditFinding,
    AuditInput,
    AuditRun,
    ClaimedMetric,
    LLMUsage,
    ModelAdapter,
    Severity,
    Status,
)

__all__ = [
    "REGISTRY",
    "SEVERITIES",
    "AuditCheck",
    "AuditFinding",
    "AuditInput",
    "AuditRun",
    "CheckRegistry",
    "ClaimedMetric",
    "Gate",
    "LLMUsage",
    "ModelAdapter",
    "Severity",
    "Status",
    "frame_hash",
    "gate",
    "register",
    "run_audit",
]
