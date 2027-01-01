"""What the providers share: the parsed JSON answer, prices and the token counts of a call."""

from __future__ import annotations

import json
from contextvars import ContextVar
from typing import Any, ClassVar

from ml.core.interfaces import AIProvider, ModelInfo

__all__ = ["AIProvider", "HostedProvider", "ModelInfo", "estimate_tokens", "reported_usage"]

# (tokens in, tokens out) of the call just made, when the provider reports them. The gateway
# clears it before a call and reads it after, in the same task.
reported_usage: ContextVar[tuple[int, int] | None] = ContextVar("reported_usage", default=None)


def estimate_tokens(text: str) -> int:
    """About four characters per token: used when the provider does not report a count."""
    return (len(text) + 3) // 4


class HostedProvider(AIProvider):
    """A hosted API with a price list. Subclasses implement ``complete``."""

    name: ClassVar[str]
    DEFAULT_MODEL: ClassVar[str]
    # model -> USD per MILLION tokens (in, out), from the provider's price page
    PRICES: ClassVar[dict[str, tuple[float, float]]]

    async def complete_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str = "",
        model: str | None = None,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        raw = await self.complete(
            prompt,
            system=f"{system}\n\nRespond ONLY with valid JSON matching this schema: "
            f"{json.dumps(schema)}",
            model=model,
            max_tokens=max_tokens,
            temperature=0.1,
        )
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        return json.loads(text)  # a parse failure raises; the gateway records the fallback

    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, model: str | None = None
    ) -> float:
        """An unlisted model is charged at the provider's highest listed price, so that a money
        limit errs on the safe side."""
        worst = tuple(max(p[i] for p in self.PRICES.values()) for i in (0, 1))
        price_in, price_out = self.PRICES.get(model or self.DEFAULT_MODEL, worst)
        return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6

    async def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(name, self.name, 0, price_in / 1000, price_out / 1000, is_free=price_out == 0)
            for name, (price_in, price_out) in self.PRICES.items()
        ]

    async def health_check(self) -> bool:
        try:
            await self.complete("ping", max_tokens=1024)  # a reasoning model thinks first
            return True
        except Exception:  # noqa: BLE001 - health check: any client error means unhealthy
            return False
