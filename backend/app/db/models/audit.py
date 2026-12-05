"""Audit ORM model: one model audit of a project (`ml/audit`), run as a background job."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Audit(Base):
    __tablename__ = "audits"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id"), nullable=False, index=True
    )
    job_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("jobs.id"), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False)
    # What was audited: file names, columns, the endpoint's origin. Never a secret or a file's rows.
    input: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    verdict: Mapped[str | None] = mapped_column(String(20), nullable=True)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # AuditReportDoc as JSON
    report_html: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<Audit id={self.id!r} status={self.status!r}>"
