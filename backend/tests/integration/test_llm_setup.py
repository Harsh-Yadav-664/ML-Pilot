"""Choosing who answers the LLM calls: nobody, a local model, or the person's own key (#214)."""

from __future__ import annotations

import logging
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import create_engine, text

from ai.llm_config import DEFAULT_TIERS
from ai.providers.ollama_provider import OllamaProvider
from ai.providers.openai_compatible import OpenAIProvider
from app.core.secrets import KEY_VAR
from app.services import llm_setup_service as service
from app.services.llm_gateway import make_gateway
from tests.fixtures.api import API, create_project, load_sample

KEY = "sk-test-not-a-real-key-" + "9f3c" * 30  # longer than a password may be
URL = f"{API}/llm"


async def choose(client: httpx.AsyncClient, **body: Any) -> httpx.Response:
    return await client.put(URL, json=body)


async def test_the_key_is_encrypted_used_and_never_shown(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    metadata_db_url: str,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(KEY_VAR, Fernet.generate_key().decode())
    seen: list[str] = []

    async def refuse(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(self._client.api_key)
        raise RuntimeError(f"Incorrect API key provided: {self._client.api_key}")

    monkeypatch.setattr(OpenAIProvider, "complete", refuse)
    monkeypatch.setattr(OpenAIProvider, "complete_structured", refuse)
    project = await create_project(client)
    with caplog.at_level(logging.DEBUG):
        saved = await choose(client, mode="key", provider="openai", api_key=KEY)
        read = await client.get(URL)
        version = (await load_sample(client, project))["data_version_id"]
        used = await client.get(
            f"{API}/projects/{project}/datasets/{version}/suggestions",
            params={"target_column": "Churn", "objective": "Predict churn"},
        )
        calls = await client.get(f"{API}/projects/{project}/llm-calls")
    assert saved.status_code == 200 and saved.json()["key_state"] == "encrypted"
    assert seen and set(seen) == {KEY}  # the provider really got it, and quoted it back
    assert used.status_code == 200 and calls.json()

    stored = tmp_path / "llm.json"
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600
    engine = create_engine(metadata_db_url.replace("sqlite+aiosqlite", "sqlite"))
    with engine.connect() as conn:
        database = str(conn.execute(text("SELECT * FROM llm_calls")).all())
    engine.dispose()
    out = capfd.readouterr()
    files = "".join(p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.is_file())
    for shown in (
        saved.text,
        read.text,
        calls.text,
        caplog.text,
        database,
        out.out,
        out.err,
        files,
    ):
        assert KEY not in shown


async def test_without_an_encryption_key_it_lives_in_memory_only(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(KEY_VAR, raising=False)
    saved = (await choose(client, mode="key", provider="groq", model="m1", api_key=KEY)).json()
    assert saved["key_state"] == "until_restart" and saved["model"] == "m1"
    assert KEY not in (tmp_path / "llm.json").read_text()
    assert "groq" in make_gateway().list_providers()
    # another model, the same key
    assert (await choose(client, mode="key", provider="groq", model="m2")).json()["model"] == "m2"
    # after a restart the key is gone, and the page says so instead of failing later
    service._in_memory.clear()
    assert (await client.get(URL)).json()["key_state"] == "missing"
    assert make_gateway().list_providers() == ["stub"]


async def test_the_choice_decides_every_tier_but_a_hosted_model_is_never_the_attacker(
    client: httpx.AsyncClient,
) -> None:
    await choose(client, mode="key", provider="openai", model="gpt-x", api_key=KEY)
    tiers = service.build_gateway().router.routing
    assert tiers.pop("attack") == []
    assert all(entries == [("openai", "gpt-x")] for entries in tiers.values())

    await choose(client, mode="local", model="qwen", base_url="http://localhost:11434/")
    gateway = service.build_gateway()
    assert set(gateway.router.routing) == set(DEFAULT_TIERS)
    assert all(entries == [("ollama", "qwen")] for entries in gateway.router.routing.values())

    await choose(client, mode="none")
    assert service.build_gateway().list_providers() == ["stub"]


async def test_testing_a_local_model_says_what_is_missing(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await choose(client, mode="local", model="qwen", base_url="http://127.0.0.1:9")
    down = (await client.post(f"{URL}/test")).json()
    assert down["ok"] is False and "did not answer" in down["message"]

    class Found:
        name = "other:latest"

    async def models(self: Any) -> list[Any]:
        return [Found()]

    monkeypatch.setattr(OllamaProvider, "list_models", models)
    missing = (await client.post(f"{URL}/test")).json()
    assert missing["ok"] is False and "ollama pull qwen" in missing["message"]
    await choose(client, mode="local", model="other")
    assert (await client.post(f"{URL}/test")).json()["ok"] is True


async def test_bad_choices_are_refused(client: httpx.AsyncClient) -> None:
    for body in (
        {"mode": "key", "provider": "nobody", "api_key": KEY},
        {"mode": "key", "provider": "openai"},
        {"mode": "key", "provider": "openai", "api_key": " "},
        {"mode": "local", "base_url": "file:///etc/passwd"},
        {"mode": "local", "base_url": "http://user:pw@host"},
    ):
        refused = await choose(client, **body)
        assert refused.status_code == 422 and KEY not in refused.text, body
    assert (await client.get(URL)).json()["mode"] is None  # nothing was saved
