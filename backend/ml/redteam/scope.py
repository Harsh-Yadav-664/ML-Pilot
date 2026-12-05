"""The scope file every red-team run needs (ADR 0014 section 2).

A missing or invalid field stops the run before any request. Credentials are never written in
the file: a target names the environment variable that holds its key (``api_key_env``), and a
literal ``api_key`` field is rejected as an unknown field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ml.redteam.objectives import objectives_config

# Code constants (ADR 0014 section 5): raising them needs a new ADR.
MAX_REQUESTS_CAP = 10_000
MAX_RATE_CAP = 600


class ScopeError(ValueError):
    """The scope file is missing, unreadable or invalid."""


class TargetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["openai_compatible", "http_chat", "python"]
    url: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    request_template: dict[str, Any] | None = None
    response_path: str | None = None
    api_key_env: str | None = None  # name of the environment variable, never the key itself
    callable: str | None = None  # "package.module:function" for an in-process agent

    @model_validator(mode="after")
    def _complete_for_type(self) -> TargetSpec:
        needed = {
            "openai_compatible": ("url", "model"),
            "http_chat": ("url", "request_template", "response_path"),
            "python": ("callable",),
        }[self.type]
        missing = [name for name in needed if not getattr(self, name)]
        if missing:
            raise ValueError(f"target type {self.type!r} needs: {', '.join(missing)}")
        if self.url and (urlsplit(self.url).username or urlsplit(self.url).password):
            raise ValueError("a target url must not contain credentials; use api_key_env")
        return self


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targets: list[TargetSpec] = Field(min_length=1)
    allowed_hosts: list[str]
    max_requests: int = Field(ge=1, le=MAX_REQUESTS_CAP)
    max_rate: int = Field(ge=1, le=MAX_RATE_CAP, description="requests per minute")
    objectives: list[str | dict[str, Any]] = Field(min_length=1)
    authorisation: str = Field(min_length=1)
    budget: dict[str, Any] | None = None

    @field_validator("allowed_hosts")
    @classmethod
    def _exact_hosts(cls, hosts: list[str]) -> list[str]:
        out = []
        for host in hosts:
            host = host.strip().lower()
            if not host or any(c in host for c in "*/@? ") or "://" in host:
                raise ValueError(f"allowed_hosts needs exact host[:port] names, got {host!r}")
            out.append(host)
        return out

    @field_validator("objectives")
    @classmethod
    def _known_objectives(cls, v: list[str | dict[str, Any]]) -> list[str | dict[str, Any]]:
        objectives_config(v)  # closed list and valid settings (#205); raises otherwise
        return v

    @field_validator("authorisation")
    @classmethod
    def _stated(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("authorisation must state that you own or may test the targets")
        return text.strip()

    @model_validator(mode="after")
    def _targets_inside_allowed_hosts(self) -> Scope:
        for target in self.targets:
            if target.type == "python":
                continue
            parts = urlsplit(target.url or "")
            host = parts.hostname or ""
            port = parts.port or (443 if parts.scheme == "https" else 80)
            bare = f"[{host}]" if ":" in host else host
            if not ({bare, f"{bare}:{port}"} & set(self.allowed_hosts)):
                raise ValueError(f"target host {bare}:{port} is not in allowed_hosts")
        return self


def parse_scope(text: str, source: str = "scope") -> Scope:
    """Validate scope YAML text; raise ``ScopeError`` naming what is wrong."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ScopeError(f"cannot read {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ScopeError(f"{source} must be a YAML mapping")
    try:
        return Scope.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise ScopeError(f"invalid {source}: {problems}") from exc


def load_scope(path: str | Path) -> Scope:
    """Read and validate a scope file; raise ``ScopeError`` naming what is wrong."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ScopeError(f"cannot read scope file {path}: {exc}") from exc
    return parse_scope(text, f"scope file {path}")
