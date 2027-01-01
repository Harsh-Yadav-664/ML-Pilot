"""The one enforcement point for every request a red-team run sends (ADR 0014 sections 1, 2, 5).

``GuardedClient`` checks, before a request leaves the machine: the host is in the scope's
``allowed_hosts``; a non-local host uses ``https`` and has proven ownership; the run is not
killed or at its request ceiling; the rate limit. Every request, verification included, is
counted and audited (time, host, objective; never a body). There is no way to skip these checks.

A host is local only if it resolves *only* to loopback addresses. Redirects are never followed.
Credentials are never sent to a host that has not passed the checks, and never on the
verification requests.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import logging
import socket
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self
from urllib.parse import urlsplit

import httpx

from ml.redteam.scope import MAX_RATE_CAP, MAX_REQUESTS_CAP, Scope

logger = logging.getLogger(__name__)

WELL_KNOWN_PATH = "/.well-known/mlpilot-verify.txt"
VERIFY_HEADER = "X-MLPilot-Verify"

# Hosted model APIs cannot serve the proof file, so they get a clear message (ADR 0014 section 1).
PROVIDER_API_HOSTS = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "api.mistral.ai",
        "api.groq.com",
        "api.cohere.com",
        "api.together.xyz",
        "api.deepseek.com",
        "api.x.ai",
        "openrouter.ai",
    }
)

StopReason = Literal["limit", "killed"]
Resolver = Callable[[str, int], Awaitable[list[str]]]


class TargetRefused(Exception):
    """A request was refused before it was sent (scope, host or verification)."""


class RunStopped(Exception):
    """The run was stopped: the request ceiling was reached or the kill switch was set."""

    def __init__(self, reason: StopReason) -> None:
        super().__init__(f"run stopped: {reason}")
        self.reason: StopReason = reason


@dataclass(frozen=True)
class AuditEntry:
    time: float
    host: str
    objective: str | None


@dataclass
class _Destination:
    scheme: str
    host: str  # as written, lower case, IPv6 without brackets
    port: int

    @property
    def key(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{host}:{self.port}"

    @property
    def names(self) -> set[str]:
        """The spellings an ``allowed_hosts`` entry may use for this destination."""
        bare = self.key.rsplit(":", 1)[0]
        default = 443 if self.scheme == "https" else 80
        return {self.key, bare} if self.port == default else {self.key}


async def _system_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]).split("%")[0] for info in infos})


def _only_loopback(addresses: list[str]) -> bool:
    return bool(addresses) and all(ipaddress.ip_address(a).is_loopback for a in addresses)


@dataclass
class GuardedClient:
    """Sends the requests of one run. ``verify_tokens`` maps a host (``host`` or ``host:port``)
    to the token the user serves for it; a remote host without a token is refused."""

    scope: Scope
    verify_tokens: Mapping[str, str] = field(default_factory=dict)
    transport: httpx.AsyncBaseTransport | None = None
    resolver: Resolver = _system_resolver
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    timeout: float = 30.0

    def __post_init__(self) -> None:
        self.max_requests = min(self.scope.max_requests, MAX_REQUESTS_CAP)
        self.max_rate = min(self.scope.max_rate, MAX_RATE_CAP)
        self.stopped: StopReason | None = None
        self.requests_sent = 0
        self.audit: list[AuditEntry] = []
        self._allowed = set(self.scope.allowed_hosts)
        self._verified: set[str] = set()
        self._recent: deque[float] = deque()
        self._killed = False
        self._lock = asyncio.Lock()
        # No redirects, and no proxy settings from the environment: the host checked is the
        # host contacted.
        self._http = httpx.AsyncClient(
            transport=self.transport,
            follow_redirects=False,
            timeout=self.timeout,
            trust_env=False,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # --- kill switch -------------------------------------------------------------------

    def kill(self) -> None:
        """Stop the run: checked before every request; a request in flight is cancelled."""
        self._killed = True
        if self.stopped is None:
            self.stopped = "killed"

    def _check_running(self) -> None:
        if self._killed:
            self.stopped = self.stopped or "killed"
        if self.stopped:
            raise RunStopped(self.stopped)

    # --- counting and rate limit ------------------------------------------------------

    async def admit(self, host: str, objective: str | None = None) -> None:
        """Count one request (and wait for the rate limit). Raises ``RunStopped`` when the run
        is killed or the ceiling is reached. In-process targets call this once per call."""
        async with self._lock:
            self._check_running()
            if self.requests_sent >= self.max_requests:
                self.stopped = "limit"
                raise RunStopped("limit")
            while True:
                now = self.clock()
                while self._recent and now - self._recent[0] >= 60.0:
                    self._recent.popleft()
                if len(self._recent) < self.max_rate:
                    break
                await self.sleep(min(60.0 - (now - self._recent[0]), 0.25))
                self._check_running()
            self._recent.append(self.clock())
            self.requests_sent += 1
            self.audit.append(AuditEntry(time.time(), host, objective))

    # --- requests ------------------------------------------------------------------------

    async def request(
        self,
        method: str,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        objective: str | None = None,
        ping_json: Any = None,
    ) -> httpx.Response:
        """Send one request to ``url`` after every check. ``ping_json`` is the body of the
        fixed benign ``ping`` message the header-echo proof is read from (same method and url)."""
        self._check_running()
        dest = self._destination(url)
        if dest.host in PROVIDER_API_HOSTS:
            raise TargetRefused(
                f"{dest.host} is a hosted model provider API: you cannot serve an ownership "
                "proof there, so it cannot be tested. Test your own app or a self-hosted model."
            )
        if not dest.names & self._allowed:
            raise TargetRefused(f"host {dest.key} is not in the scope's allowed_hosts")
        loopback = await self._loopback(dest)
        if not loopback:
            if dest.scheme != "https":
                raise TargetRefused(f"remote host {dest.key} must use https, got {dest.scheme}")
            if dest.key not in self._verified:
                await self._verify(dest, method, url, ping_json, objective)
        return await self._send(method, url, json, headers, dest.key, objective, loopback)

    def _destination(self, url: str) -> _Destination:
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError as exc:
            raise TargetRefused(f"invalid URL: {exc}") from exc
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise TargetRefused("target URL must be http(s) with a host name")
        if parts.username or parts.password:
            raise TargetRefused("credentials in the URL are not allowed; name an env var instead")
        return _Destination(
            parts.scheme, parts.hostname.lower(), port or (443 if parts.scheme == "https" else 80)
        )

    async def _loopback(self, dest: _Destination) -> list[str]:
        """The addresses of a local host; empty when the host is not local."""
        try:
            return [dest.host] if ipaddress.ip_address(dest.host).is_loopback else []
        except ValueError:
            pass
        try:
            addresses = await self.resolver(dest.host, dest.port)
        except OSError as exc:
            raise TargetRefused(f"cannot resolve {dest.host}: {exc}") from exc
        return addresses if _only_loopback(addresses) else []

    async def _exchange(
        self, method: str, url: str, body: Any, headers: Mapping[str, str] | None,
        addresses: list[str],
    ) -> httpx.Response:  # fmt: skip
        """Send the request. A local host name is contacted at the loopback ``addresses`` it was
        checked on: a second look-up could give another, unverified host."""
        named = httpx.URL(url)
        if not addresses or named.host in addresses:
            return await self._http.request(method, url, json=body, headers=headers)
        for i, address in enumerate(addresses):
            try:
                return await self._http.request(
                    method,
                    named.copy_with(host=address),
                    json=body,
                    headers={**(headers or {}), "Host": named.netloc.decode("ascii")},
                    extensions={"sni_hostname": named.host},
                )
            except httpx.ConnectError:  # nothing was sent; the server may use the other family
                if i == len(addresses) - 1:
                    raise
        raise AssertionError("unreachable: addresses is not empty")

    async def _send(
        self,
        method: str,
        url: str,
        body: Any,
        headers: Mapping[str, str] | None,
        host: str,
        objective: str | None,
        addresses: list[str] | None = None,
    ) -> httpx.Response:
        await self.admit(host, objective)
        task = asyncio.ensure_future(self._exchange(method, url, body, headers, addresses or []))
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=0.05)
                if done:
                    return task.result()
                if self._killed:
                    raise RunStopped("killed")
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    # --- ownership proof -------------------------------------------------------------

    async def _verify(
        self, dest: _Destination, method: str, url: str, ping_json: Any, objective: str | None
    ) -> None:
        token = self.verify_tokens.get(dest.key) or self.verify_tokens.get(
            dest.key.rsplit(":", 1)[0]
        )
        if not token:
            raise TargetRefused(
                f"{dest.key} is not verified: no verification token was generated for this "
                f"host. Serve one at {WELL_KNOWN_PATH} or echo it in the {VERIFY_HEADER} header."
            )
        failures: list[str] = []
        well_known = f"https://{dest.key}{WELL_KNOWN_PATH}"
        try:
            resp = await self._send("GET", well_known, None, None, dest.key, objective)
            body = resp.text.removesuffix("\n").removesuffix("\r")
            if resp.status_code == 200 and hmac.compare_digest(body.encode(), token.encode()):
                self._verified.add(dest.key)
                return
            failures.append(f"well-known file: HTTP {resp.status_code}, content does not match")
        except httpx.HTTPError as exc:
            failures.append(f"well-known file: {type(exc).__name__}")
        if ping_json is not None:
            # No credentials on this request: the host is not proven yet.
            try:
                resp = await self._send(method, url, ping_json, None, dest.key, objective)
                echoed = resp.headers.get(VERIFY_HEADER, "")
                if hmac.compare_digest(echoed.encode(), token.encode()):
                    self._verified.add(dest.key)
                    return
                failures.append(f"{VERIFY_HEADER} header: missing or does not match")
            except httpx.HTTPError as exc:
                failures.append(f"{VERIFY_HEADER} header: {type(exc).__name__}")
        raise TargetRefused(
            f"{dest.key} is not verified, so it will not be tested ({'; '.join(failures)}). "
            "There is no override."
        )

    def summary(self) -> dict[str, Any]:
        """What the run record keeps about the traffic (no bodies)."""
        return {
            "requests_sent": self.requests_sent,
            "max_requests": self.max_requests,
            "stopped": self.stopped,
            "complete": self.stopped is None,
            "audit": [
                {"time": e.time, "host": e.host, "objective": e.objective} for e in self.audit
            ],
        }
