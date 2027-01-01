"""Who answers MLPilot's LLM calls: nobody, a local model, or the person's own key (#214).

The choice belongs to the installation, not to a project, and is kept in ``llm.json`` beside the
other state (readable by its owner only). Without that file the environment decides, as before:
the ``*_API_KEY`` and ``OLLAMA_BASE_URL`` variables and ``MLPILOT_LLM_CONFIG``.

A key follows ADR 0011: it is encrypted under ``MLPILOT_SECRET_KEY`` or, when that is not set, kept
in memory until the server stops. It is never written in clear, logged or returned.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException

from ai.gateway import PROVIDER_FACTORIES, AIGateway, CallRecorder
from ai.llm_config import DEFAULT_TIERS
from ai.router import TaskRouter
from app.core import datasets
from app.core.config import settings
from app.core.redaction import register_secret
from app.core.secrets import KEY_VAR, SecretError, resolve_secret, store_secret
from app.schemas.llm import LLMSetup, LLMSetupRead, LLMTest

LOCAL = "ollama"
KEY_PROVIDERS = [p for p in PROVIDER_FACTORIES if p != LOCAL]
DEFAULT_URL = "http://localhost:11434"
MAX_KEY_BYTES = 1000
_in_memory: dict[str, str] = {}  # provider -> key, when there is no key to encrypt with


def _path() -> Any:
    return datasets.home() / "llm.json"


def _stored() -> dict[str, Any] | None:
    try:
        data: dict[str, Any] = json.loads(_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return data


def _key(stored: dict[str, Any]) -> str | None:
    """The chosen provider's key: the one given here, else the one in the environment."""
    provider = stored["provider"]
    if stored.get("secret_ref"):
        return resolve_secret(stored["secret_ref"])
    return _in_memory.get(provider) or getattr(settings, PROVIDER_FACTORIES[provider][0], None)


def read() -> LLMSetupRead:
    stored = _stored()
    options = {"providers": KEY_PROVIDERS, "default_models": _default_models()}
    if stored is None:
        found = [p for p, (var, _, _) in PROVIDER_FACTORIES.items() if getattr(settings, var, None)]
        return LLMSetupRead(mode=None, from_environment=found, **options)
    key_state = None
    if stored["mode"] == "key":
        if stored.get("secret_ref"):
            key_state = "encrypted"
        elif stored["provider"] in _in_memory:
            key_state = "until_restart"
        else:
            key_state = "environment" if _key(stored) else "missing"
    shown = {k: stored.get(k) for k in ("mode", "provider", "model", "base_url")}
    return LLMSetupRead(**shown, key_state=key_state, from_environment=[], **options)


def _default_models() -> dict[str, str]:
    """The model each provider is asked for when none is named."""
    firsts: dict[str, str] = {}
    for entry in DEFAULT_TIERS["reasoning"]:
        provider, _, model = entry.partition(":")
        firsts.setdefault(provider, model)
    return firsts


def save(body: LLMSetup) -> LLMSetupRead:
    data: dict[str, Any] = {"mode": body.mode}
    if body.mode == "local":
        url = (body.base_url or DEFAULT_URL).rstrip("/")
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            raise HTTPException(422, "The address must look like http://localhost:11434")
        data.update(provider=LOCAL, base_url=url, model=body.model or _default_models()[LOCAL])
    elif body.mode == "key":
        if body.provider not in KEY_PROVIDERS:
            raise HTTPException(422, f"Choose a provider: {', '.join(KEY_PROVIDERS)}")
        data.update(provider=body.provider, model=body.model or _default_models()[body.provider])
        old = _stored() or {}
        if body.api_key is not None:
            data.update(_keep(body.provider, body.api_key.get_secret_value().strip()))
        elif old.get("provider") == body.provider:
            data["secret_ref"] = old.get("secret_ref")
        try:
            known = _key(data)
        except SecretError as e:
            raise HTTPException(422, str(e)) from None
        if not known:
            raise HTTPException(422, "Enter the API key")
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(data, f)
    partial.replace(path)
    return read()


def _keep(provider: str, key: str) -> dict[str, str]:
    if not key:
        raise HTTPException(422, "Enter the API key")
    register_secret(key)
    if os.environ.get(KEY_VAR):
        try:
            return {"secret_ref": store_secret(key, max_bytes=MAX_KEY_BYTES)}
        except SecretError as e:
            raise HTTPException(422, str(e)) from None
    _in_memory[provider] = key
    return {}


def build_gateway(recorder: CallRecorder | None = None) -> AIGateway:
    """The gateway of the saved choice, or of the environment when nothing was chosen."""
    for var, _, _ in PROVIDER_FACTORIES.values():
        register_secret(getattr(settings, var, None))
    stored = _stored()
    if stored is None:
        return AIGateway(settings, recorder=recorder)
    config = SimpleNamespace()
    routing: dict[str, list[tuple[str, str]]] = {tier: [] for tier in DEFAULT_TIERS}
    if stored["mode"] != "none":
        provider = stored["provider"]
        value = stored["base_url"] if provider == LOCAL else _key(stored)
        setattr(config, PROVIDER_FACTORIES[provider][0], value)
        for tier in routing:
            # the red-team attacker reads the target's replies: local models only (ADR 0014)
            if tier != "attack" or provider == LOCAL:
                routing[tier] = [(provider, stored["model"])]
    return AIGateway(config, TaskRouter(routing), recorder)


async def test() -> LLMTest:
    """Contact the chosen provider once. Nothing of a project is sent."""
    gateway = build_gateway()
    named = [p for p in gateway.providers if p != "stub"]
    if not named:
        return LLMTest(
            ok=True, message="No language model is used. Checks and baselines still run."
        )
    provider = gateway.providers[named[0]]
    if not await provider.health_check():
        return LLMTest(
            ok=False, message=f"{named[0]} did not answer. Check the key or the address."
        )
    if named[0] != LOCAL:
        return LLMTest(ok=True, message=f"{named[0]} accepted the key.")
    models = [m.name for m in await provider.list_models()]
    wanted = (_stored() or {}).get("model") or _default_models()[LOCAL]
    if wanted not in models and f"{wanted}:latest" not in models:
        return LLMTest(
            ok=False, models=models, message=f"Ollama is running but has no model {wanted!r}. "
            f"Run: ollama pull {wanted}",
        )  # fmt: skip
    return LLMTest(ok=True, models=models, message=f"Ollama is running with {wanted}.")
