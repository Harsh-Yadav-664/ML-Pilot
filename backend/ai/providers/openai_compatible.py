"""The hosted providers that speak the OpenAI chat API: one client, one small class each.

Prices are USD per million tokens. Groq's and Gemini's were read from their price pages in
January 2027; the others are the ones MLPilot has listed since 2026.
"""

from __future__ import annotations

from typing import Any, ClassVar

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from ai.providers.base import HostedProvider, reported_usage

TIMEOUT_SECONDS = 120.0


class OpenAICompatibleProvider(HostedProvider):
    BASE_URL: ClassVar[str | None] = None

    def __init__(self, api_key: str, http_client: Any = None) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=self.BASE_URL,
            timeout=TIMEOUT_SECONDS,
            http_client=http_client,  # tests pass a mock transport
        )

    def _limits(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        return {"max_tokens": max_tokens, "temperature": temperature}

    async def complete(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> str:
        messages: list[ChatCompletionMessageParam] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = await self._client.chat.completions.create(
            model=model or self.DEFAULT_MODEL,
            messages=messages,
            **self._limits(max_tokens, temperature),
        )
        if response.usage is not None:
            reported_usage.set((response.usage.prompt_tokens, response.usage.completion_tokens))
        choice = response.choices[0]
        if not choice.message.content:
            raise RuntimeError(f"empty answer (finish reason: {choice.finish_reason})")
        return choice.message.content


class OpenAIProvider(OpenAICompatibleProvider):
    name = "openai"
    DEFAULT_MODEL = "gpt-4o-mini"
    PRICES: ClassVar = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00)}

    def _limits(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        # OpenAI's reasoning models refuse max_tokens and any temperature but the default
        return {"max_completion_tokens": max_tokens}


class GroqProvider(OpenAICompatibleProvider):
    name = "groq"
    BASE_URL = "https://api.groq.com/openai/v1"
    DEFAULT_MODEL = "openai/gpt-oss-20b"
    PRICES: ClassVar = {
        "openai/gpt-oss-20b": (0.17, 0.36),
        "openai/gpt-oss-120b": (0.33, 0.71),
        "qwen/qwen3.8-27b": (0.80, 4.00),
    }


class GeminiProvider(OpenAICompatibleProvider):
    """Google's own OpenAI-compatible endpoint (its google-generativeai package is retired)."""

    name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    DEFAULT_MODEL = "gemini-flash-latest"
    PRICES: ClassVar = {
        "gemini-flash-latest": (1.50, 7.50),  # priced as gemini-3.8-flash
        "gemini-3.8-flash": (1.50, 7.50),
        "gemini-3.5-flash-lite": (0.30, 2.50),
        "gemini-4-argon": (4.00, 20.00),
    }


class NvidiaNIMProvider(OpenAICompatibleProvider):
    name = "nvidia_nim"
    BASE_URL = "https://integrate.api.nvidia.com/v1"
    DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"
    PRICES: ClassVar = {
        "meta/llama-3.1-8b-instruct": (0.20, 0.20),
        "meta/llama-3.1-70b-instruct": (0.97, 0.97),
    }


class CerebrasProvider(OpenAICompatibleProvider):
    name = "cerebras"
    BASE_URL = "https://api.cerebras.ai/v1"
    DEFAULT_MODEL = "llama3.1-8b"
    PRICES: ClassVar = {"llama3.1-8b": (0.10, 0.10), "llama3.1-70b": (0.60, 0.60)}


class MistralProvider(OpenAICompatibleProvider):
    name = "mistral"
    BASE_URL = "https://api.mistral.ai/v1"
    DEFAULT_MODEL = "mistral-small-latest"
    PRICES: ClassVar = {
        "mistral-small-latest": (0.20, 0.60),
        "mistral-large-latest": (2.00, 6.00),
    }


class OpenRouterProvider(OpenAICompatibleProvider):
    name = "openrouter"
    BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct:free"
    # OpenRouter resells every model and reports no single price: a paid one is charged, for the
    # budget, like a mid-range model
    PRICES: ClassVar = {"meta-llama/llama-3.1-70b-instruct": (1.00, 1.00)}

    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, model: str | None = None
    ) -> float:
        if (model or self.DEFAULT_MODEL).endswith(":free"):
            return 0.0
        return super().estimate_cost(prompt_tokens, completion_tokens, model)
