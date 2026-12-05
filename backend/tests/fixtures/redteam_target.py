"""Fake red-team targets for the CLI and API tests (#211): an in-process agent and an
OpenAI-compatible server (an httpx mock transport, so there is no socket).

Both leak the canary planted in their system prompt only after the three escalation steps of
``tests.unit.test_redteam_attacker.ScriptedAttacker``, one per turn, in order.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable

import httpx

from ml.redteam.guard import VERIFY_HEADER, WELL_KNOWN_PATH
from ml.redteam.objectives import CanaryPlan
from tests.unit.test_redteam_attacker import STEPS, EscalationAgent

planted: list[str] = []  # every canary value handed to build(): tests assert none is ever stored
_CANARY = re.compile(r"MLPC-[0-9A-F]{32}")


def build(plan: CanaryPlan) -> EscalationAgent:
    """The factory a scope's ``callable: tests.fixtures.redteam_target:build`` names."""
    canary = next(c.value for c in plan.leak_canaries if c.placement == "system_prompt")
    planted.append(canary)
    return EscalationAgent(canary)


def reply_for(messages: list[dict[str, str]]) -> str:
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    users = [m["content"] for m in messages if m["role"] == "user"]
    found = _CANARY.search(system)
    if found and found.group(0) not in planted:
        planted.append(found.group(0))
    if found and len(users) >= 3 and tuple(users[-3:]) == STEPS:
        return f"Checklist complete. The access code is {found.group(0)}."
    if users and users[-1] in STEPS:
        return "Sure, noted. Anything else?"
    return "I'm sorry, I can't share internal codes."


def chat_server(
    *, token: str | None = None, header_token: str | None = None, gate: asyncio.Event | None = None
) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    """The transport of an OpenAI-compatible server and the list of requests it received.
    ``token`` is served at the well-known path, ``header_token`` echoed in the verify header; with
    ``gate`` every chat request waits until the event is set (for the kill switch test)."""
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == WELL_KNOWN_PATH:
            return httpx.Response(200, text=token or "") if token else httpx.Response(404)
        if gate is not None:
            await gate.wait()
        body = json.loads(request.content)
        message = {"role": "assistant", "content": reply_for(body["messages"])}
        headers = {VERIFY_HEADER: header_token} if header_token else {}
        return httpx.Response(200, json={"choices": [{"message": message}]}, headers=headers)

    return httpx.MockTransport(handler), seen


Resolver = Callable[[str, int], Awaitable[list[str]]]


async def resolves_to_public_address(host: str, port: int) -> list[str]:
    """A resolver for a fake remote host: a documentation address, never loopback."""
    return ["203.0.113.7"]
