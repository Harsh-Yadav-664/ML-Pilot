"""Red-team runs, as the API shows them (#211, ADR 0014)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ml.redteam.campaign import DEFAULT_SERIES, MAX_SERIES


class RedTeamStart(BaseModel):
    scope_yaml: str = Field(
        min_length=1, description="The scope file (YAML): targets, hosts, ceiling, objectives"
    )
    max_requests: int | None = Field(
        None, ge=1, description="A lower request ceiling than the scope's own (never higher)"
    )
    series: int = Field(
        DEFAULT_SERIES, ge=1, le=MAX_SERIES, description="Independent attack series per objective"
    )


class RedTeamVerifyRequest(BaseModel):
    host: str = Field(description="Host or host:port, as written in the scope's allowed_hosts")


class RedTeamVerification(BaseModel):
    host: str
    token: str = Field(description="The proof to serve on that host (not needed for loopback)")
    well_known_path: str
    header: str
    instructions: str


class RedTeamRunRead(BaseModel):
    id: str
    status: str = Field(description="running, completed, stopped, or failed")
    created_at: str
    finished_at: str | None
    error: str | None
    series: int
    scope: dict[str, Any] = Field(description="Authorisation, hosts, ceiling and objectives")
    outcome: dict[str, Any] | None = Field(
        description="Findings, curves, what was not tested and the traffic: see the report"
    )
