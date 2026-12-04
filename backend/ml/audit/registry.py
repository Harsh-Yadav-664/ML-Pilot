"""Audit checks and the registry the runner picks them from (ADR 0013).

A check declares what it needs (`needs_predictions`, `needs_model`, `needs_time`); the runner
reports `not_available` with the reason instead of running it on input it cannot use. A check
returns its `found` findings (or an explicit `clear` / `not_available` of its own); an empty list
means clear. `version` is recorded in every run: bump it when a check's results can change.
"""

from __future__ import annotations

from typing import ClassVar, TypeVar

from ml.audit.types import AuditFinding, AuditInput


class AuditCheck:
    id: ClassVar[str]
    version: ClassVar[str] = "1"
    title: ClassVar[str]
    clear_explanation: ClassVar[str] = "No problem found."
    needs_predictions: ClassVar[bool] = False
    needs_model: ClassVar[bool] = False
    needs_time: ClassVar[bool] = False

    @classmethod
    def missing(cls, inp: AuditInput) -> str | None:
        """Why this check cannot run on `inp`, or None when it can."""
        lacking = []
        if cls.needs_predictions and inp.predictions is None:
            lacking.append("predictions")
        if cls.needs_model and inp.model is None:
            lacking.append("a model")
        if cls.needs_time and inp.time_column is None:
            lacking.append("a time column")
        if not lacking:
            return None
        return f"this check needs {' and '.join(lacking)}, which the audit input does not have"

    def run(self, inp: AuditInput, seed: int) -> list[AuditFinding]:
        raise NotImplementedError


C = TypeVar("C", bound=type[AuditCheck])


class CheckRegistry:
    """Checks by id, in registration order."""

    def __init__(self) -> None:
        self._checks: dict[str, type[AuditCheck]] = {}

    def register(self, check: C) -> C:
        if check.id in self._checks:
            raise ValueError(f"audit check {check.id!r} is already registered")
        self._checks[check.id] = check
        return check

    def get(self, ids: list[str] | None = None) -> list[type[AuditCheck]]:
        if ids is None:
            return list(self._checks.values())
        unknown = [i for i in ids if i not in self._checks]
        if unknown:
            raise KeyError(f"unknown audit checks {unknown}; known: {sorted(self._checks)}")
        return [self._checks[i] for i in ids]


REGISTRY = CheckRegistry()
register = REGISTRY.register
