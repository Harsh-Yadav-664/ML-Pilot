"""The hosted providers against a mock transport: what is sent, read back and charged."""

from __future__ import annotations

import importlib
import json

import anthropic
import openai
import pytest

from ai.gateway import PROVIDER_FACTORIES, AIGateway
from ai.providers import openai_compatible as oc
from ai.providers.anthropic_provider import AnthropicProvider
from ai.router import TaskRouter, TaskType
from tests.fixtures.gateway import prompt

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}
OPENAI_LIKE = [
    oc.OpenAIProvider,
    oc.GroqProvider,
    oc.GeminiProvider,
    oc.NvidiaNIMProvider,
    oc.CerebrasProvider,
    oc.MistralProvider,
    oc.OpenRouterProvider,
]


def http(sdk, reply: dict, seen: list[dict]):
    """The SDK's own HTTP client over a transport that answers ``reply``."""
    base = next(c for c in sdk.DefaultAsyncHttpxClient.__mro__ if c.__module__.startswith("httpx"))
    lib = importlib.import_module(base.__module__.split(".")[0])  # httpx, or httpx2 in newer SDKs

    def answer(request):
        seen.append({"url": str(request.url), **json.loads(request.content)})
        return lib.Response(200, json=reply)

    return lib.AsyncClient(transport=lib.MockTransport(answer))


def chat(text: str | None, finish: str = "stop") -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000},
    }


def message(content: list[dict], stop: str = "end_turn") -> dict:
    return {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 2000},
    }


@pytest.mark.parametrize("cls", OPENAI_LIKE)
async def test_openai_like_providers_send_a_chat_request_and_parse_json(cls):
    seen: list[dict] = []
    provider = cls("test-key-not-real", http(openai, chat('```json\n{"a": 1}\n```'), seen))
    assert await provider.complete_structured("p", SCHEMA, system="s") == {"a": 1}
    assert seen[0]["url"].startswith(cls.BASE_URL or "https://api.openai.com/v1")
    assert seen[0]["url"].endswith("/chat/completions")
    assert seen[0]["model"] == cls.DEFAULT_MODEL
    assert [m["role"] for m in seen[0]["messages"]] == ["system", "user"]


async def test_an_empty_answer_is_a_failure_not_an_empty_string():
    provider = oc.GroqProvider("test-key-not-real", http(openai, chat(None, "length"), []))
    with pytest.raises(RuntimeError, match="length"):
        await provider.complete("p")


async def test_anthropic_skips_the_thinking_block_and_sends_no_temperature():
    seen: list[dict] = []
    reply = message(
        [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": '{"a": 1}'},
        ]
    )
    provider = AnthropicProvider("test-key-not-real", http(anthropic, reply, seen))
    assert await provider.complete_structured("p", SCHEMA) == {"a": 1}
    assert "temperature" not in seen[0]


async def test_an_anthropic_refusal_is_a_failure():
    reply = message([], "refusal")
    provider = AnthropicProvider("test-key-not-real", http(anthropic, reply, []))
    with pytest.raises(RuntimeError, match="refusal"):
        await provider.complete("p")


def test_prices_are_per_million_tokens():
    assert oc.OpenAIProvider("k").estimate_cost(1_000_000, 1_000_000) == pytest.approx(0.75)
    assert AnthropicProvider("k").estimate_cost(1_000_000, 0, "claude-opus-5-6") == 4.0
    # a model without a listed price is charged at the highest one
    assert oc.OpenAIProvider("k").estimate_cost(1_000_000, 0, "new-model") == 2.5
    assert oc.OpenRouterProvider("k").estimate_cost(10**6, 10**6, "x/y:free") == 0.0


async def test_the_gateway_charges_the_tokens_the_provider_reported():
    class Settings:
        OPENAI_API_KEY = "test-key-not-real"

    tiers = {t: [("openai", "gpt-4o-mini")] for t in ("cheap", "reasoning", "sql", "attack")}
    gateway = AIGateway(config=Settings(), router=TaskRouter(tiers))
    gateway.providers["openai"] = oc.OpenAIProvider("k", http(openai, chat("hi"), []))
    result = await gateway.complete_result(TaskType.SUMMARIZE, prompt("hello"))
    assert (result.provider, result.tokens_in, result.tokens_out) == ("openai", 1000, 2000)
    assert result.cost_usd == pytest.approx(0.00135)


def test_every_listed_provider_can_be_registered():
    class Settings:
        pass

    for setting, _, _ in PROVIDER_FACTORIES.values():
        setattr(Settings, setting, "http://localhost:1")
    assert set(AIGateway(config=Settings()).list_providers()) == {*PROVIDER_FACTORIES, "stub"}
