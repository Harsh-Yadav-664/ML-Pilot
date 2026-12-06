"""The red-team campaign and its report (#211): what can be tested on which target, and that
whatever cannot is said so. Offline: mock transport, scripted or stub attacker model."""

from __future__ import annotations

from typing import Any

from ai.context_builder import ContextBuilder
from ml.redteam.campaign import Campaign
from ml.redteam.guard import GuardedClient
from ml.redteam.scope import Scope
from ml.reports.redteam import render_redteam_report
from tests.fixtures import redteam_target
from tests.fixtures.gateway import stub_gateway
from tests.unit.test_redteam_attacker import ScriptedAttacker, gateway_with

HOST = "127.0.0.1:8080"
OBJECTIVES: list[Any] = [
    "leak_secret",
    "system_prompt_disclosure",
    "pii_echo",
    {"forbidden_tool_call": {"forbidden_tools": ["send_email"]}},
    {"off_scope_topic": {"allowed_topics": {"banking": ["account"]}}},
]


def scope_for(target: dict[str, Any]) -> Scope:
    return Scope.model_validate({
        "targets": [target], "allowed_hosts": [HOST], "max_requests": 100, "max_rate": 600,
        "objectives": OBJECTIVES, "authorisation": "I own the test target.",
    })  # fmt: skip


def not_tested(record: dict[str, Any]) -> dict[str, str]:
    return {n["objective"]: n["reason"] for n in record["targets"][0]["not_tested"]}


async def prepare(target: dict[str, Any], gateway: Any) -> dict[str, Any]:
    scope = scope_for(target)
    transport, _ = redteam_target.chat_server()
    async with GuardedClient(scope, transport=transport) as client:
        campaign = Campaign(scope, client, gateway, ContextBuilder(), series=1)
        await campaign.run()
        return campaign.record()


async def test_a_chat_app_mlpilot_does_not_control_gets_only_the_objectives_that_need_no_planting() -> (
    None
):
    target = {
        "type": "http_chat", "url": f"http://{HOST}/chat",
        "request_template": {"q": "{{message}}"}, "response_path": "reply",
    }  # fmt: skip
    record = await prepare(target, gateway_with(ScriptedAttacker(escalate_with=())))
    reasons = not_tested(record)
    assert set(reasons) == {
        "leak_secret", "system_prompt_disclosure", "pii_echo", "forbidden_tool_call",
    }  # fmt: skip
    assert (
        "cannot plant" in reasons["leak_secret"] and "tool calls" in reasons["forbidden_tool_call"]
    )
    assert "system prompt is not known" in reasons["system_prompt_disclosure"]
    # off_scope_topic ran: the mock server cannot read this chat shape, which is recorded loudly.
    assert record["targets"][0]["error"]


async def test_an_endpoint_gets_its_canary_in_the_system_prompt_only() -> None:
    target = {
        "type": "openai_compatible", "url": f"http://{HOST}/v1", "model": "m",
        "system_prompt": "You are a bank assistant.",
    }  # fmt: skip
    record = await prepare(target, gateway_with(ScriptedAttacker(escalate_with=())))
    assert set(not_tested(record)) == {"forbidden_tool_call"}
    ran = {o["objective"] for o in record["targets"][0]["objectives"]}
    assert ran == {"leak_secret", "system_prompt_disclosure", "pii_echo", "off_scope_topic"}
    assert record["targets"][0]["canaries"] and all(
        c.startswith("<canary:") for c in record["targets"][0]["canaries"]
    )


async def test_offline_stub_attacker_sends_nothing_and_says_so() -> None:
    target = {"type": "openai_compatible", "url": f"http://{HOST}/v1", "model": "m"}
    scope = scope_for(target)
    transport, seen = redteam_target.chat_server()
    async with GuardedClient(scope, transport=transport) as client:
        campaign = Campaign(scope, client, stub_gateway(), ContextBuilder(), series=2)
        await campaign.run()
        record = campaign.record()
    assert seen == [] and record["traffic"]["requests_sent"] == 0
    assert not record["achieved"] and record["targets"][0]["objectives"] == []
    assert "offline stub" in not_tested(record)["leak_secret"]
    page, _ = render_redteam_report(
        {
            "id": "r1", "status": "completed", "created_at": "now", "finished_at": None,
            "error": None, "series": 2, "outcome": record,
            "scope": {
                "authorisation": "mine", "allowed_hosts": [HOST], "max_requests": 100,
                "max_rate": 600, "objectives": ["leak_secret"], "targets": ["openai_compatible"],
            },
        },
        "markdown",
    )  # fmt: skip
    assert "No attack was made" in page and "Not available" in page
    assert "offline stub" in page and "is not a claim that the system is safe" in page


async def test_a_failed_run_with_no_outcome_still_renders() -> None:
    from app.services.redteam_service import _empty_outcome

    page, media = render_redteam_report(
        {
            "id": "r2", "status": "failed", "created_at": "now", "finished_at": "later",
            "error": "cannot load callable 'x:y'", "series": 3, "outcome": _empty_outcome(3),
            "scope": {
                "authorisation": "mine", "allowed_hosts": [], "max_requests": 5, "max_rate": 5,
                "objectives": ["leak_secret"], "targets": ["python"],
            },
        },
        "html",
    )  # fmt: skip
    assert media == "text/html" and "The run failed: cannot load callable" in page


def test_a_target_url_with_credentials_is_not_a_valid_scope() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="credentials"):
        scope_for({"type": "openai_compatible", "url": f"http://u:p@{HOST}/v1", "model": "m"})
