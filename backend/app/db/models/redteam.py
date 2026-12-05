"""Red-team runs and the ownership-proof tokens of a project's target hosts (#211, ADR 0014)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class RedTeamRun(Base):
    """One run of a scope file. ``scope`` holds env var names, never keys; ``outcome`` holds the
    evidence, already truncated and redacted (``ml.redteam.evidence``)."""

    __tablename__ = "redteam_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False, index=True
    )
    # running, completed, stopped (killed or ceiling reached) or failed
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    scope: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    series: Mapped[int] = mapped_column(nullable=False)
    outcome: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class RedTeamToken(Base):
    """The token a user serves to prove they own ``host`` (ADR 0014 section 1). One per project and
    host, 128 random bits; it is served in public by design, but it is never logged."""

    __tablename__ = "redteam_tokens"
    __table_args__ = (UniqueConstraint("project_id", "host"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False, index=True
    )
    host: Mapped[str] = mapped_column(String(300), nullable=False)
    token: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
