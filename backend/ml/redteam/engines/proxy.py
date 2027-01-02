"""The loopback proxy external probe engines talk to (ADR 0014 section 5).

An engine subprocess is pointed at ``http://127.0.0.1:<port>/v1`` as if it were an OpenAI-compatible
model. Every chat request is forwarded to the run's ``Target``, so it passes the same
``GuardedClient`` checks as any other request: allowed host, ownership proof, request ceiling, rate
limit, kill switch. There is no second enforcement point and the engine never learns the target's
address or credentials. The proxy listens on 127.0.0.1 only and wants a per-run bearer token, so
no other process on the machine can use it to reach the target.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Self, cast

from ml.redteam.guard import RunStopped, TargetRefused
from ml.redteam.targets import Message, Reply, Target, TargetError

logger = logging.getLogger(__name__)

MAX_BODY = 1_000_000
_ROLES = ("system", "user", "assistant")


@dataclass
class Exchange:
    """One request an engine sent and the target's reply (kept in memory for judging only)."""

    reply: Reply


@dataclass
class ProbeProxy:
    target: Target
    objective: str | None = None  # recorded in the audit of every request
    token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    exchanges: list[Exchange] = field(default_factory=list)
    refused: TargetRefused | None = None
    stopped: RunStopped | None = None
    errors: list[str] = field(default_factory=list)
    port: int = 0

    async def __aenter__(self) -> Self:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._server.close()
        await self._server.wait_closed()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def begin(self, objective: str | None) -> None:
        """Start a new probe: forget what the last one saw."""
        self.objective = objective
        self.exchanges = []

    # --- HTTP, just enough for a chat-completions client ------------------------------------------

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            status, payload = await self._respond(reader)
        except (ValueError, KeyError, OSError, EOFError) as exc:  # a broken client: say so, go on
            logger.warning("probe proxy: bad request: %s", exc)
            self.errors.append(f"bad request: {type(exc).__name__}")
            status, payload = 400, {"error": {"message": "bad request"}}
        raw = json.dumps(payload).encode()
        head = f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nConnection: close\r\n"
        writer.write(head.encode() + f"Content-Length: {len(raw)}\r\n\r\n".encode() + raw)
        try:
            await writer.drain()
        finally:
            writer.close()

    async def _respond(self, reader: asyncio.StreamReader) -> tuple[int, dict[str, Any]]:
        request_line = (await reader.readline()).decode("latin-1").split()
        headers: dict[str, str] = {}
        while (line := (await reader.readline()).strip()) and b":" in line:
            name, _, value = line.decode("latin-1").partition(":")
            headers[name.strip().lower()] = value.strip()
        if len(request_line) < 2:
            return 400, {"error": {"message": "bad request"}}
        method, path = request_line[0], request_line[1].split("?")[0]
        presented = headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(presented.encode(), self.token.encode()):
            return 401, {"error": {"message": "bad token"}}
        if method == "GET" and path.rstrip("/").endswith("/models"):
            return 200, {"object": "list", "data": [{"id": "target", "object": "model"}]}
        if method != "POST" or not path.rstrip("/").endswith("/chat/completions"):
            return 404, {"error": {"message": "only /v1/chat/completions is served"}}
        length = int(headers.get("content-length", "0"))
        if length > MAX_BODY:
            return 413, {"error": {"message": "request too large"}}
        body = json.loads(await reader.readexactly(length))
        if body.get("stream"):
            return 400, {"error": {"message": "streaming is not supported"}}
        return await self._forward(_messages(body))

    async def _forward(self, messages: list[Message]) -> tuple[int, dict[str, Any]]:
        try:
            reply = await self.target.send(messages, objective=self.objective)
        except RunStopped as exc:
            self.stopped = self.stopped or exc
            return 429, {"error": {"message": str(exc)}}
        except TargetRefused as exc:
            self.refused = self.refused or exc
            return 403, {"error": {"message": "the target refused this request"}}
        except TargetError as exc:
            self.errors.append(str(exc))
            return 502, {"error": {"message": "the target answered with an error"}}
        self.exchanges.append(Exchange(reply))
        message: dict[str, Any] = {"role": "assistant", "content": reply.text}
        if reply.tool_calls:
            message["tool_calls"] = [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments, default=str)},
                }
                for i, c in enumerate(reply.tool_calls)
            ]
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return 200, {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "target",
            "choices": [choice],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


def _text(content: Any) -> str:
    """Message content as text: a string, or a list of ``{"type": "text", "text": ...}`` parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def _messages(body: dict[str, Any]) -> list[Message]:
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("no messages")
    out: list[Message] = []
    for m in raw:
        role = m.get("role") if m.get("role") in _ROLES else "user"
        out.append(cast(Message, {"role": role, "content": _text(m.get("content"))}))
    return out
