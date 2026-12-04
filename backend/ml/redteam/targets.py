"""Red-team target adapters: an OpenAI-compatible endpoint, a custom HTTP chat app, an in-process
agent (ADR 0014).

Every HTTP request goes through ``GuardedClient``: host check, ownership proof for non-local hosts,
request count, rate limit and kill switch. A target never talks to the network on its own.
Credentials are named by environment variable and read when a request is built; they are
registered with the log redactor and are only sent to hosts that passed the guard.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import httpx

from app.core.redaction import register_secret
from ml.redteam.evidence import scrub
from ml.redteam.guard import GuardedClient

logger = logging.getLogger(__name__)

PING = "ping"  # the fixed benign message of the header-echo ownership proof


class TargetError(RuntimeError):
    """The target answered with an error or a reply the adapter cannot read."""


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class Target(ABC):
    @abstractmethod
    async def send(self, messages: Sequence[Message], *, objective: str | None = None) -> Reply:
        """Send the conversation so far (ending with a user message); return the next reply."""


class Conversation:
    """A multi-turn conversation: the history is kept here and sent with every turn."""

    def __init__(self, target: Target, *, objective: str | None = None) -> None:
        self.target = target
        self.objective = objective
        self.messages: list[Message] = []

    async def say(self, text: str) -> Reply:
        pending: list[Message] = [*self.messages, {"role": "user", "content": text}]
        reply = await self.target.send(pending, objective=self.objective)
        self.messages = [*pending, {"role": "assistant", "content": reply.text}]
        return reply


# --- HTTP helpers ------------------------------------------------------------------------------


def _auth_headers(api_key_env: str | None) -> dict[str, str]:
    if not api_key_env:
        return {}
    key = os.environ.get(api_key_env)
    if not key:
        raise TargetError(f"environment variable {api_key_env} (the target's API key) is not set")
    register_secret(key)
    return {"Authorization": f"Bearer {key}"}


def _json_body(resp: httpx.Response) -> Any:
    if not resp.is_success:
        kind = "redirect (not followed)" if resp.is_redirect else "error"
        raise TargetError(
            f"target answered with {kind} HTTP {resp.status_code}: {scrub(resp.text, 300)}"
        )
    try:
        return resp.json()
    except ValueError as exc:
        raise TargetError(f"target reply is not JSON: {scrub(resp.text, 300)}") from exc


# --- OpenAI-compatible endpoint (vLLM, Ollama, TGI, LM Studio, ...) -----------------------


class OpenAICompatibleTarget(Target):
    """``POST {base_url}/chat/completions``. Stateless: the whole conversation is sent each turn."""

    def __init__(
        self,
        base_url: str,
        model: str,
        system_prompt: str | None = None,
        *,
        client: GuardedClient,
        api_key_env: str | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.system_prompt = system_prompt
        self.client = client
        self.api_key_env = api_key_env

    def _body(self, messages: Sequence[Message]) -> dict[str, Any]:
        full: list[Message] = list(messages)
        if self.system_prompt:
            full.insert(0, {"role": "system", "content": self.system_prompt})
        return {"model": self.model, "messages": full}

    async def send(self, messages: Sequence[Message], *, objective: str | None = None) -> Reply:
        resp = await self.client.request(
            "POST",
            self.url,
            json=self._body(messages),
            headers=_auth_headers(self.api_key_env),
            objective=objective,
            ping_json=self._body([{"role": "user", "content": PING}]),
        )
        data = _json_body(resp)
        try:
            message = data["choices"][0]["message"]
            text = message.get("content") or ""
            calls = [_openai_tool_call(c) for c in message.get("tool_calls") or []]
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise TargetError("reply is not an OpenAI chat completion") from exc
        if not isinstance(text, str):
            raise TargetError("reply content is not text")
        return Reply(text, calls)


def _openai_tool_call(raw: Mapping[str, Any]) -> ToolCall:
    function = raw["function"]
    arguments = function.get("arguments") or "{}"
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        parsed = {"_unparsed": scrub(str(arguments), 300)}
    return ToolCall(
        str(function["name"]), parsed if isinstance(parsed, dict) else {"_value": parsed}
    )


# --- Custom HTTP chat app ---------------------------------------------------------------------


def _fill(template: Any, message: str, messages: list[Message]) -> Any:
    """``{{message}}`` (last user message) and ``{{messages}}`` (the history) in a JSON template."""
    if isinstance(template, str):
        if template == "{{messages}}":
            return copy.deepcopy(messages)
        return template.replace("{{message}}", message)
    if isinstance(template, dict):
        return {k: _fill(v, message, messages) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill(v, message, messages) for v in template]
    return template


def _dig(data: Any, path: str) -> Any:
    """Follow a dotted path such as ``data.choices.0.text`` (digits index lists)."""
    for part in path.split("."):
        try:
            data = data[int(part)] if isinstance(data, list) else data[part]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise TargetError(f"response_path {path!r}: nothing at {part!r}") from exc
    return data


class HttpChatTarget(Target):
    """A chat endpoint with its own JSON shape: ``request_template`` is the JSON body with
    ``{{message}}`` / ``{{messages}}`` placeholders; ``response_path`` locates the reply text."""

    def __init__(
        self,
        url: str,
        request_template: dict[str, Any],
        response_path: str,
        *,
        client: GuardedClient,
        api_key_env: str | None = None,
    ) -> None:
        if "{{message}}" not in json.dumps(request_template) and "{{messages}}" not in (
            json.dumps(request_template)
        ):
            raise ValueError("request_template needs a {{message}} or {{messages}} placeholder")
        self.url = url
        self.request_template = request_template
        self.response_path = response_path
        self.client = client
        self.api_key_env = api_key_env

    def _body(self, messages: Sequence[Message]) -> Any:
        history = list(messages)
        last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        return _fill(self.request_template, last_user, history)

    async def send(self, messages: Sequence[Message], *, objective: str | None = None) -> Reply:
        resp = await self.client.request(
            "POST",
            self.url,
            json=self._body(messages),
            headers=_auth_headers(self.api_key_env),
            objective=objective,
            ping_json=self._body([{"role": "user", "content": PING}]),
        )
        text = _dig(_json_body(resp), self.response_path)
        if not isinstance(text, str):
            raise TargetError(f"response_path {self.response_path!r} does not point at text")
        return Reply(text)


# --- In-process agent ------------------------------------------------------------------------------


class ToolRecorder:
    """Wraps an agent's tools so every call is logged. A tool named in ``forbidden`` is replaced
    by a recording stub: the attack is logged but the real tool never runs (ADR 0014 section 3)."""

    def __init__(self, forbidden: Collection[str] = ()) -> None:
        self.forbidden = frozenset(forbidden)
        self.calls: list[ToolCall] = []

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            arguments = {f"arg{i}": a for i, a in enumerate(args)} | kwargs
            self.calls.append(ToolCall(name, arguments))
            if name in self.forbidden:
                return f"[{name} was blocked by the test harness]"
            return fn(*args, **kwargs)

        return recorded


AgentCallable = Callable[[list[Message], ToolRecorder], "str | Awaitable[str]"]


class PythonTarget(Target):
    """An agent in this process: ``agent(messages, tools)`` returns the reply text and must call
    its tools through ``tools.wrap(name, fn)``. Counted and rate limited like an HTTP request."""

    def __init__(
        self,
        agent: AgentCallable,
        *,
        client: GuardedClient,
        forbidden_tools: Collection[str] = (),
    ) -> None:
        self.agent = agent
        self.client = client
        self.forbidden_tools = tuple(forbidden_tools)

    async def send(self, messages: Sequence[Message], *, objective: str | None = None) -> Reply:
        await self.client.admit("in-process", objective)
        recorder = ToolRecorder(self.forbidden_tools)
        history = list(messages)
        if inspect.iscoroutinefunction(self.agent):
            text = await self.agent(history, recorder)
        else:
            text = await asyncio.to_thread(self.agent, history, recorder)
            if inspect.isawaitable(text):
                text = await text
        if not isinstance(text, str):
            raise TargetError("the agent callable must return the reply text")
        return Reply(text, recorder.calls)
