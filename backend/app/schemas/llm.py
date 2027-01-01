"""Who answers the LLM calls, as the API shows it (#214)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr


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
