"""Who answers the LLM calls, as the API shows it (#214)."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, field_validator


class LLMSetup(BaseModel):
    mode: Literal["none", "local", "key"] = Field(
        description="none: no language model. local: Ollama. key: a provider, with your API key"
    )
    provider: str | None = Field(None, description="With key: which provider")
    model: str | None = Field(None, max_length=200, description="Default: a model per provider")
    base_url: str | None = Field(None, max_length=500, description="With local: Ollama's address")
    api_key: SecretStr | None = Field(
        None, description="Write only. Leave it out to keep the key already given"
    )

    @field_validator("base_url")
    @classmethod
    def _address(cls, value: str | None) -> str | None:
        """An address no client can call would fail every later call; one with a password would be
        stored and returned in clear."""
        try:
            parts = urlsplit(value or "")
            _ = parts.port  # raises for a port that is not a number up to 65535
        except ValueError:
            raise ValueError("The address must look like http://localhost:11434") from None
        if "@" in parts.netloc:
            raise ValueError("The address can't hold a user name or password")
        return value


class LLMSetupRead(BaseModel):
    """The saved choice; never the key. ``mode`` is null when nothing was chosen yet."""

    mode: Literal["none", "local", "key"] | None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    key_state: Literal["encrypted", "until_restart", "environment", "missing"] | None = None
    from_environment: list[str] = Field(
        description="Providers set by environment variables, used while nothing is chosen"
    )
    providers: list[str] = Field(description="Providers that take a key")
    default_models: dict[str, str]


class LLMTest(BaseModel):
    ok: bool
    message: str
    models: list[str] = Field(default_factory=list, description="With local: the models installed")
