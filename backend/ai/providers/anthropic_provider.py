"""Anthropic's Claude models, through the official SDK."""

from __future__ import annotations

from typing import Any, ClassVar

from anthropic import AsyncAnthropic

from ai.providers.base import HostedProvider, reported_usage

TIMEOUT_SECONDS = 120.0
# Current models think before they answer, and that counts towards max_tokens: a small limit
# would be spent before any text.
MIN_MAX_TOKENS = 4096


class AnthropicProvider(HostedProvider):
    name = "anthropic"
    DEFAULT_MODEL = "claude-haiku-5-5"
    PRICES: ClassVar = {
        "claude-haiku-5-5": (0.10, 0.50),
        "claude-haiku-4-5": (1.00, 5.00),
        "claude-sonnet-5-6": (2.00, 10.00),
        "claude-opus-5-6": (4.00, 20.00),
        "claude-fable-5-2": (8.00, 40.00),
    }

    def __init__(self, api_key: str, http_client: Any = None) -> None:
        self._client = AsyncAnthropic(
            api_key=api_key, timeout=TIMEOUT_SECONDS, http_client=http_client
        )

    async def complete(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,  # not sent: current models refuse it
    ) -> str:
        kwargs: dict[str, Any] = {"system": system} if system else {}
        response = await self._client.messages.create(
            model=model or self.DEFAULT_MODEL,
            max_tokens=max(max_tokens, MIN_MAX_TOKENS),
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        reported_usage.set((response.usage.input_tokens, response.usage.output_tokens))
        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason == "refusal" or not text:
            raise RuntimeError(f"no answer (stop reason: {response.stop_reason})")
        return text
