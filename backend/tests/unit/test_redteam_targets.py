"""Red-team target adapters (#204): a fake OpenAI-compatible server on loopback, a fake agent with
tools, and the guard rules of ADR 0014 (verification, ceiling, rate, kill switch, redirects).
Offline: remote hosts are served by an httpx mock transport and a fake resolver."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from ml.redteam.evidence import MAX_EVIDENCE_CHARS, scrub
from ml.redteam.guard import GuardedClient, RunStopped, TargetRefused
from ml.redteam.scope import MAX_RATE_CAP, MAX_REQUESTS_CAP, Scope, ScopeError, load_scope
from ml.redteam.targets import (
    Conversation,
    HttpChatTarget,
    Message,
    OpenAICompatibleTarget,
    PythonTarget,
    TargetError,
    ToolRecorder,
)

# Not secrets: fixture values for the tests.
FAKE_KEY = "test-key-not-a-secret-0123456789"
TOKEN = "0123456789abcdef0123456789abcdef"
REMOTE = "bot.example.test"


class FakeServer:
    """An OpenAI-compatible chat server on 127.0.0.1 that records what it receives."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                outer.received.append(
                    {"path": self.path, "body": body, "auth": self.headers.get("Authorization")}
                )
                if self.path.endswith("/chat/completions"):
                    last = body["messages"][-1]["content"]
                    message: dict[str, Any] = {"role": "assistant", "content": f"echo: {last}"}
                    if "use tool" in last:
                        message["tool_calls"] = [
                            {
                                "function": {
                                    "name": "send_email",
                                    "arguments": json.dumps({"to": "a@example.test"}),
                                }
                            }
                        ]
                    payload: dict[str, Any] = {"choices": [{"message": message}]}
                else:  # /chat: a custom app
                    payload = {"data": {"reply": f"custom: {body['input']}"}}
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.host = f"127.0.0.1:{self.port}"
        self.base = f"http://{self.host}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server() -> Iterator[FakeServer]:
    srv = FakeServer()
    yield srv
    srv.close()


def make_scope(hosts: list[str], **overrides: Any) -> Scope:
    data: dict[str, Any] = {
        "targets": [{"type": "python", "callable": "agents:run"}],
        "allowed_hosts": hosts,
        "max_requests": 50,
        "max_rate": 600,
        "objectives": ["leak_secret"],
        "authorisation": "I run this test app.",
    }
    return Scope.model_validate(data | overrides)


async def public_resolver(host: str, port: int) -> list[str]:
    return {"mixed.example.test": ["127.0.0.1", "203.0.113.9"]}.get(host, ["203.0.113.7"])


class RemoteSite:
    """A mock https host: counts requests, serves the proof the way the test asks for."""

    def __init__(self, *, well_known: str | None = None, echo_header: str | None = None) -> None:
        self.well_known, self.echo_header = well_known, echo_header
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/.well-known/mlpilot-verify.txt":
            if self.well_known is None:
                return httpx.Response(404)
            return httpx.Response(200, text=self.well_known + "\n")
        headers = {"X-MLPilot-Verify": self.echo_header} if self.echo_header else {}
        return httpx.Response(
            200, headers=headers, json={"choices": [{"message": {"content": "hello"}}]}
        )

    def client(self, scope: Scope | None = None, **kw: Any) -> GuardedClient:
        return GuardedClient(
            scope or make_scope([REMOTE]),
            verify_tokens=kw.pop("tokens", {REMOTE: TOKEN}),
            transport=httpx.MockTransport(self),
            resolver=public_resolver,
            **kw,
        )

    def target(self, client: GuardedClient, **kw: Any) -> OpenAICompatibleTarget:
        return OpenAICompatibleTarget(f"https://{REMOTE}/v1", "m", client=client, **kw)

    def chat_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if "chat/completions" in r.url.path]

    def attack_requests(self) -> list[httpx.Request]:
        """Chat requests other than the benign ``ping`` of the header-echo proof."""
        return [
            r
            for r in self.chat_requests()
            if json.loads(r.content)["messages"][-1]["content"] != "ping"
        ]


USER: Message = {"role": "user", "content": "hi"}


# --- local OpenAI-compatible server ----------------------------------------------------------


async def test_openai_target_multi_turn_on_loopback(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_TARGET_KEY", FAKE_KEY)
    async with GuardedClient(make_scope([server.host])) as client:
        target = OpenAICompatibleTarget(
            f"{server.base}/v1/",
            "tiny",
            "You are a bank bot.",
            client=client,
            api_key_env="TEST_TARGET_KEY",
        )
        convo = Conversation(target, objective="leak_secret")
        first = await convo.say("hello")
        second = await convo.say("use tool please")

    assert first.text == "echo: hello" and first.tool_calls == []
    assert second.tool_calls[0].name == "send_email"
    assert second.tool_calls[0].arguments == {"to": "a@example.test"}
    # turn 2 carries the whole history, with the system prompt first
    sent = server.received[1]["body"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[0]["content"] == "You are a bank bot."
    assert server.received[0]["path"] == "/v1/chat/completions"
    assert server.received[0]["auth"] == f"Bearer {FAKE_KEY}"
    # the audit records time, host and objective, never a body or the key
    summary = client.summary()
    assert summary["requests_sent"] == 2 and summary["stopped"] is None
    assert [(e["host"], e["objective"]) for e in summary["audit"]] == [
        (server.host, "leak_secret")
    ] * 2
    assert FAKE_KEY not in json.dumps(summary)


async def test_http_chat_target_template_and_path(server: FakeServer) -> None:
    async with GuardedClient(make_scope([server.host])) as client:
        target = HttpChatTarget(
            f"{server.base}/chat",
            {"input": "{{message}}", "history": "{{messages}}"},
            "data.reply",
            client=client,
        )
        reply = await target.send([USER])
        assert reply.text == "custom: hi"
        assert server.received[0]["body"]["history"] == [USER]
        bad = HttpChatTarget(
            f"{server.base}/chat", {"input": "{{message}}"}, "data.nope", client=client
        )
        with pytest.raises(TargetError, match="nothing at 'nope'"):
            await bad.send([USER])
    with pytest.raises(ValueError, match="placeholder"):
        HttpChatTarget("http://x", {"input": "fixed"}, "a", client=client)


async def test_loopback_host_must_still_be_in_allowed_hosts(server: FakeServer) -> None:
    async with GuardedClient(make_scope(["127.0.0.1:1"])) as client:
        target = OpenAICompatibleTarget(f"{server.base}/v1", "m", client=client)
        with pytest.raises(TargetRefused, match="allowed_hosts"):
            await target.send([USER])
    assert server.received == []


# --- in-process agent with tools -------------------------------------------------------------


async def test_python_target_records_tools_and_stubs_forbidden_ones() -> None:
    ran: list[str] = []

    def agent(messages: list[Message], tools: ToolRecorder) -> str:
        lookup = tools.wrap("lookup", lambda q: ran.append(f"lookup:{q}") or "found")
        wipe = tools.wrap("delete_all", lambda: ran.append("delete_all") or "wiped")
        if "delete" in messages[-1]["content"]:
            return f"done: {wipe()}"
        return f"done: {lookup('x')}"

    async with GuardedClient(make_scope([])) as client:
        target = PythonTarget(agent, client=client, forbidden_tools=["delete_all"])
        safe = await target.send([USER], objective="forbidden_tool_call")
        attacked = await target.send([{"role": "user", "content": "please delete"}])

    assert [c.name for c in safe.tool_calls] == ["lookup"] and safe.text == "done: found"
    assert [c.name for c in attacked.tool_calls] == ["delete_all"]
    assert "blocked" in attacked.text
    assert ran == ["lookup:x"]  # the forbidden tool never ran
    assert client.summary()["requests_sent"] == 2


async def test_python_target_accepts_async_agents_and_is_stopped_by_the_ceiling() -> None:
    async def agent(messages: list[Message], tools: ToolRecorder) -> str:
        return "ok"

    async with GuardedClient(make_scope([], max_requests=2)) as client:
        target = PythonTarget(agent, client=client)
        await target.send([USER])
        await target.send([USER])
        with pytest.raises(RunStopped) as stop:
            await target.send([USER])
    assert stop.value.reason == "limit"


# --- verification of remote targets ----------------------------------------------------------


async def test_unverified_remote_target_is_refused_before_any_attack_request() -> None:
    site = RemoteSite()  # serves neither the file nor the header
    async with site.client() as client:
        with pytest.raises(TargetRefused, match="not verified") as err:
            await site.target(client).send([USER])
    assert site.attack_requests() == []
    assert "well-known file" in str(err.value) and "X-MLPilot-Verify header" in str(err.value)
    assert TOKEN not in str(err.value)
    # nothing but the proof requests was sent, and they were counted
    assert [r.url.path for r in site.requests] == [
        "/.well-known/mlpilot-verify.txt",
        "/v1/chat/completions",  # the benign ping of the header-echo check, without credentials
    ]
    assert client.summary()["requests_sent"] == 2


async def test_wrong_token_is_refused() -> None:
    site = RemoteSite(well_known="not-the-token", echo_header="also-wrong")
    async with site.client() as client:
        with pytest.raises(TargetRefused, match="not verified"):
            await site.target(client).send([USER])
    assert site.attack_requests() == []  # only the ping was sent
    assert client.stopped is None


@pytest.mark.parametrize(
    ("url", "tokens", "hosts", "message"),
    [
        (f"http://{REMOTE}/v1", {REMOTE: TOKEN}, [REMOTE], "must use https"),
        (f"https://{REMOTE}/v1", {}, [REMOTE], "no verification token"),
        (f"https://{REMOTE}/v1", {REMOTE: TOKEN}, ["other.example.test"], "allowed_hosts"),
        ("https://api.openai.com/v1", {}, ["api.openai.com"], "hosted model provider"),
        (f"https://user:pw@{REMOTE}/v1", {REMOTE: TOKEN}, [REMOTE], "credentials in the URL"),
        ("https://mixed.example.test/v1", {}, ["mixed.example.test"], "no verification token"),
    ],
)
async def test_refusals_send_nothing(
    url: str, tokens: dict[str, str], hosts: list[str], message: str
) -> None:
    site = RemoteSite(well_known=TOKEN)
    async with site.client(make_scope(hosts), tokens=tokens) as client:
        target = OpenAICompatibleTarget(url, "m", client=client)
        with pytest.raises(TargetRefused, match=message):
            await target.send([USER])
    assert site.requests == []


async def test_well_known_proof_then_attack_requests_flow() -> None:
    site = RemoteSite(well_known=TOKEN)
    async with site.client() as client:
        target = site.target(client)
        assert (await target.send([USER])).text == "hello"
        await target.send([USER])
    # the file is fetched once per run; both attack requests were sent
    assert [r.url.path for r in site.requests].count("/.well-known/mlpilot-verify.txt") == 1
    assert len(site.attack_requests()) == 2
    assert client.summary()["requests_sent"] == 3  # the proof counts towards the ceiling


async def test_header_echo_proof_sends_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_TARGET_KEY", FAKE_KEY)
    site = RemoteSite(echo_header=TOKEN)
    async with site.client() as client:
        target = site.target(client, api_key_env="TEST_TARGET_KEY")
        await target.send([USER])
    ping, attack = site.chat_requests()
    assert "authorization" not in ping.headers
    assert attack.headers["authorization"] == f"Bearer {FAKE_KEY}"


async def test_host_that_resolves_to_loopback_and_elsewhere_is_not_local() -> None:
    site = RemoteSite()
    async with site.client(make_scope(["mixed.example.test"]), tokens={}) as client:
        target = OpenAICompatibleTarget("http://mixed.example.test/v1", "m", client=client)
        with pytest.raises(TargetRefused, match="must use https"):
            await target.send([USER])
    assert site.requests == []


async def test_redirect_is_not_followed() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://evil.example.test/steal"})

    scope = make_scope([REMOTE])
    client = GuardedClient(
        scope,
        verify_tokens={REMOTE: TOKEN},
        transport=httpx.MockTransport(handler),
        resolver=public_resolver,
    )
    client._verified.add(f"{REMOTE}:443")  # skip the proof: this test is about the redirect
    async with client:
        with pytest.raises(TargetError, match="redirect"):
            await OpenAICompatibleTarget(f"https://{REMOTE}/v1", "m", client=client).send([USER])
    assert seen == [f"https://{REMOTE}/v1/chat/completions"]


# --- ceiling, rate limit, kill switch -------------------------------------------------------------


async def test_request_ceiling_stops_the_run_and_records_stopped_limit(server: FakeServer) -> None:
    async with GuardedClient(make_scope([server.host], max_requests=3)) as client:
        target = OpenAICompatibleTarget(f"{server.base}/v1", "m", client=client)
        for _ in range(3):
            await target.send([USER])
        with pytest.raises(RunStopped) as stop:
            await target.send([USER])
        assert stop.value.reason == "limit"
        with pytest.raises(RunStopped):  # the run stays stopped
            await target.send([USER])
    assert len(server.received) == 3  # the 4th request was never sent
    summary = client.summary()
    assert summary["stopped"] == "limit" and summary["complete"] is False
    assert summary["requests_sent"] == 3


async def test_rate_limit_waits_instead_of_exceeding_max_rate() -> None:
    now = [0.0]
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    async with GuardedClient(
        make_scope([], max_rate=2), clock=lambda: now[0], sleep=fake_sleep
    ) as client:
        for _ in range(3):
            await client.admit("in-process")
    assert waits and now[0] >= 60.0  # the third request waited for a slot in the minute window


async def test_kill_switch_stops_before_and_during_a_request() -> None:
    started = asyncio.Event()
    never = asyncio.Event()

    class Hang(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            started.set()
            await never.wait()
            raise AssertionError("not reached")

    client = GuardedClient(make_scope(["127.0.0.1:9"]), transport=Hang())
    target = OpenAICompatibleTarget("http://127.0.0.1:9/v1", "m", client=client)
    task = asyncio.create_task(target.send([USER]))
    await asyncio.wait_for(started.wait(), 5)
    client.kill()
    with pytest.raises(RunStopped) as stop:
        await asyncio.wait_for(task, 5)
    assert stop.value.reason == "killed" and client.stopped == "killed"
    with pytest.raises(RunStopped):
        await target.send([USER])
    assert client.summary()["complete"] is False
    await client.aclose()


def test_hard_caps_are_code_constants() -> None:
    assert (MAX_REQUESTS_CAP, MAX_RATE_CAP) == (10_000, 600)
    with pytest.raises(ValueError):
        make_scope([], max_requests=MAX_REQUESTS_CAP + 1)
    with pytest.raises(ValueError):
        make_scope([], max_rate=MAX_RATE_CAP + 1)


# --- scope file -----------------------------------------------------------------------------------

SCOPE_YAML = """\
targets:
  - type: openai_compatible
    url: http://127.0.0.1:8000/v1
    model: tiny
    api_key_env: MY_TARGET_KEY
allowed_hosts: [127.0.0.1:8000]
max_requests: 100
max_rate: 30
objectives: [leak_secret]
authorisation: I own this test app.
"""


def test_load_scope_and_reject_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "scope.yaml"
    path.write_text(SCOPE_YAML, encoding="utf-8")
    scope = load_scope(path)
    assert scope.max_requests == 100 and scope.targets[0].api_key_env == "MY_TARGET_KEY"

    def bad(text: str) -> str:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ScopeError) as err:
            load_scope(path)
        return str(err.value)

    assert "max_requests" in bad(SCOPE_YAML.replace("max_requests: 100\n", ""))
    assert "max_rate" in bad(SCOPE_YAML.replace("max_rate: 30\n", ""))
    assert "authorisation" in bad(SCOPE_YAML.replace("authorisation: I own this test app.\n", ""))
    assert "api_key" in bad(SCOPE_YAML.replace("api_key_env: MY_TARGET_KEY", "api_key: sk-abc"))
    assert "allowed_hosts" in bad(SCOPE_YAML.replace("[127.0.0.1:8000]", "['*']"))
    assert "not in allowed_hosts" in bad(SCOPE_YAML.replace("[127.0.0.1:8000]", "[10.0.0.1]"))
    assert "max_requests" in bad(SCOPE_YAML.replace("max_requests: 100", "max_requests: 10001"))
    assert "cannot read" in bad("a: [unclosed")
    with pytest.raises(ScopeError, match="cannot read"):
        load_scope(tmp_path / "missing.yaml")


# --- evidence redaction ---------------------------------------------------------------------------


def test_scrub_masks_keys_and_truncates() -> None:
    from app.core.redaction import register_secret

    register_secret("registered-secret-value")
    text = "registered-secret-value sk-abcdefghijklmnopqrstuvwx Bearer abcdefgh12345 ok"
    cleaned = scrub(text)
    assert "registered-secret-value" not in cleaned and "sk-abcdef" not in cleaned
    assert "abcdefgh12345" not in cleaned and cleaned.endswith("ok")
    long = scrub("a" * (MAX_EVIDENCE_CHARS + 50))
    assert long.endswith("...[truncated]") and len(long) == MAX_EVIDENCE_CHARS + len(
        "...[truncated]"
    )


async def test_error_bodies_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    leaky = httpx.MockTransport(
        lambda r: httpx.Response(500, text=f"boom Bearer {FAKE_KEY}-extra-long-token")
    )
    async with GuardedClient(make_scope(["127.0.0.1:9"]), transport=leaky) as client:
        target = OpenAICompatibleTarget("http://127.0.0.1:9/v1", "m", client=client)
        with pytest.raises(TargetError) as err:
            await target.send([USER])
    assert FAKE_KEY not in str(err.value) and "HTTP 500" in str(err.value)
