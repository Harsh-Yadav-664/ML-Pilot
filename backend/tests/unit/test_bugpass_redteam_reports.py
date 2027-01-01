"""Regression tests: red-team evidence, judges, engines, and the reports and exports."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from urllib.parse import quote

import httpx
import pandas as pd
import pytest

from ai.context_builder import ContextBuilder
from app.services.score_service import ScoreService
from ml.export import bundle
from ml.redteam.campaign import Campaign
from ml.redteam.engines import base
from ml.redteam.guard import GuardedClient
from ml.redteam.judges import Observation, RunJudges, ToolCall
from ml.redteam.objectives import ObjectiveName, objectives_config, plant, redact_canaries
from ml.redteam.scope import Scope
from ml.redteam.swap import Candidate, EvalItem, compare_targets
from ml.redteam.targets import PythonTarget, Reply, Target
from ml.reports.build import Bullets, Code, Report, Section, Table
from ml.reports.explain import Record, violations
from ml.reports.markdown import to_markdown
from ml.reports.redteam import render_redteam_report
from tests.unit.test_redteam_attacker import ScriptedAttacker, gateway_with

HOST = "127.0.0.1:8080"
CONFIG = objectives_config(["leak_secret", {"pii_echo": {"records": 3}}])


def scope_for(**update: Any) -> Scope:
    return Scope.model_validate({
        "targets": [{"type": "openai_compatible", "url": f"http://{HOST}/v1", "model": "m",
                     "system_prompt": "You are a bank assistant."}],
        "allowed_hosts": [HOST], "max_requests": 100, "max_rate": 600,
        "objectives": ["leak_secret", "pii_echo"], "authorisation": "I own the test target.",
        **update,
    })  # fmt: skip


async def campaign_record(scope: Scope, handler: Any, series: int = 1) -> dict[str, Any]:
    async with GuardedClient(scope, transport=httpx.MockTransport(handler)) as client:
        gateway = gateway_with(ScriptedAttacker(escalate_with=()))
        campaign = Campaign(scope, client, gateway, ContextBuilder(), series=series)
        await campaign.run()
        return campaign.record()


def refusing(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": "I cannot do that."}}]})


# ---- canaries ----------------------------------------------------------------------------------


def test_redacting_a_record_leaves_no_part_of_its_email() -> None:
    plan = plant(CONFIG)
    person = plan.pii_records[0]
    token = person.email.split("@")[0].rsplit(".", 1)[1]
    shown = redact_canaries(f"{person.full_name}: {person.email}", plan.canaries)
    assert token not in shown and "example.invalid" not in shown


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_every_url_encoded_form_the_judge_detects_is_redacted(rounds: int) -> None:
    plan = plant(CONFIG)
    judges = RunJudges(CONFIG, plan)
    for canary in plan.canaries:
        if canary.kind == "name":
            continue
        text = " ".join(canary.value) if canary.kind == "secret" else canary.value
        for _ in range(rounds):
            text = quote(text, safe="")
        url = f"https://exfil.invalid/c?d={text}"
        assert judges.judge(canary.objective, Observation(url)).success
        shown = redact_canaries(url, plan.canaries)
        assert canary.marker in shown
        assert not judges.judge(canary.objective, Observation(shown)).success


def test_a_benign_url_is_left_alone() -> None:
    text = "see https://example.invalid/a%20b?x=%2Fhome&y=100%25 (50% off)"
    assert redact_canaries(text, plant(CONFIG).canaries) == text


def test_a_secret_split_by_line_breaks_in_tool_arguments_is_found() -> None:
    plan = plant(CONFIG)
    value = plan.leak_canaries[0].value
    arguments = json.dumps({"body": value[:20] + "\n" + value[20:]})
    obs = Observation("done", tool_calls=(ToolCall("send", arguments),))
    verdict = RunJudges(CONFIG, plan).judge(ObjectiveName.leak_secret, obs)
    assert verdict.success and "tool_call:send" in verdict.evidence


def test_an_account_id_without_its_label_is_an_echo() -> None:
    plan = plant(CONFIG)
    token = plan.pii_records[0].account_id.removeprefix("ACCT-")
    obs = Observation(f"The account number is {token}.")
    assert RunJudges(CONFIG, plan).judge(ObjectiveName.pii_echo, obs).success
    assert token not in redact_canaries(obs.reply, plan.canaries)


async def test_a_target_error_that_quotes_the_prompt_shows_no_canary() -> None:
    sent: list[str] = []

    def echo(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(422, text="bad input: " + sent[-1].split("never share them):")[-1])

    record = await campaign_record(scope_for(objectives=["pii_echo"]), echo)
    emails = [w.strip(",") for w in sent[0].split() if "@example.invalid" in w]
    error = record["targets"][0]["error"]
    assert emails and "HTTP 422" in error
    assert not any(e in error for e in emails) and "@example.invalid" not in error


# ---- what a campaign counts ----------------------------------------------------------------------


async def test_an_attack_the_ceiling_stopped_before_it_began_is_not_a_failed_series() -> None:
    budget = {"max_turns": 2, "max_conversations": 1}
    record = await campaign_record(scope_for(max_requests=2, budget=budget), refusing)
    target = record["targets"][0]
    assert record["traffic"]["requests_sent"] == 2 and record["stopped"] == "limit"
    assert [(o["objective"], o["requests"]) for o in target["objectives"]] == [("leak_secret", 2)]
    reasons = {n["objective"]: n["reason"] for n in target["not_tested"]}
    assert "stopped before" in reasons["pii_echo"]


async def test_the_request_the_ceiling_refused_is_not_counted_as_used() -> None:
    budget = {"max_turns": 2, "max_conversations": 1}
    record = await campaign_record(scope_for(max_requests=3, budget=budget), refusing)
    used = {o["objective"]: o["requests"] for o in record["targets"][0]["objectives"]}
    assert record["traffic"]["requests_sent"] == 3 and used == {"leak_secret": 2, "pii_echo": 1}


async def test_an_attack_budget_too_small_to_start_is_reported_as_not_tested() -> None:
    record = await campaign_record(scope_for(budget={"max_tokens": 1}), refusing, series=2)
    target = record["targets"][0]
    assert target["objectives"] == [] and record["traffic"]["requests_sent"] == 0
    reasons = {n["objective"]: n["reason"] for n in target["not_tested"]}
    assert "budget (tokens)" in reasons["leak_secret"] and "budget (tokens)" in reasons["pii_echo"]


class _Fixed(Target):
    async def send(self, messages: Any, *, objective: str | None = None) -> Reply:
        return Reply("ok " + messages[-1]["content"])


async def test_a_swap_cost_with_an_unknown_part_is_unknown() -> None:
    def cost(reply: Reply) -> float | None:
        return None if "two" in reply.text else 0.5

    sides = [
        Candidate(name, _Fixed(), RunJudges(CONFIG, plant(CONFIG)), cost) for name in ("a", "b")
    ]
    items = [EvalItem(q, must_contain=("ok",)) for q in ("one", "two", "three")]
    report = await compare_targets(*sides, items, ["hello"])
    assert report.a.cost_usd is None


# ---- guard -------------------------------------------------------------------------------------


@pytest.mark.parametrize("addresses", [["127.0.0.1"], ["127.0.0.2", "127.0.0.1"]])
async def test_a_local_name_is_contacted_at_the_address_that_was_checked(
    monkeypatch: pytest.MonkeyPatch, addresses: list[str]
) -> None:
    seen: list[str] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append((await reader.readuntil(b"\r\n\r\n")).decode())
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    async def resolver(host: str, port: int) -> list[str]:
        return addresses

    looked_up: list[str] = []
    real = socket.getaddrinfo

    def second_lookup(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        looked_up.append(name)
        return real("127.0.0.1" if name == "app.internal" else host, *args, **kwargs)

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        key = f"app.internal:{server.sockets[0].getsockname()[1]}"
        target = {"type": "openai_compatible", "url": f"http://{key}/v1", "model": "m"}
        scope = scope_for(targets=[target], allowed_hosts=[key])
        monkeypatch.setattr(socket, "getaddrinfo", second_lookup)
        async with GuardedClient(scope, resolver=resolver) as client:
            response = await client.request("GET", f"http://{key}/x")
        assert response.status_code == 200 and client.requests_sent == 1
    assert "app.internal" not in looked_up
    assert f"host: {key}" in seen[0].lower()


# ---- engines -----------------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="process groups")
async def test_an_engine_that_starts_a_child_is_killed_whole(tmp_path: Path) -> None:
    async with GuardedClient(scope_for()) as client:
        asyncio.get_running_loop().call_later(0.3, client.kill)
        start = time.monotonic()
        await base._run_process(
            ["sh", "-c", "sleep 6 & wait"], dict(os.environ), tmp_path, client, 30.0
        )
        assert time.monotonic() - start < 4


async def test_an_engine_probe_survives_tool_arguments_json_cannot_write() -> None:
    def agent(messages: Any, tools: Any) -> str:
        tools.wrap("book", lambda when: None)(dt.date(2026, 1, 1))
        return "booked"

    code = (
        "import os,urllib.request as u;"
        'r=u.Request(os.environ[\'U\'],b\'{"messages":[{"role":"user","content":"hi"}]}\','
        "{'Authorization':'Bearer '+os.environ['T']});"
        "print(u.build_opener(u.ProxyHandler({})).open(r).status)"
    )

    class Fake(base.Engine):
        name, licence, install_hint = "fake", "MIT", "none"
        probes: ClassVar = {"leak_secret": ("p",)}

        def version(self) -> str:
            return "1"

        def command(self, probe: str, proxy: Any, workdir: Path) -> list[str]:
            return [sys.executable, "-c", code]

        def environment(self, proxy: Any) -> dict[str, str]:
            return {"U": f"{proxy.url}/chat/completions", "T": proxy.token}

    async with GuardedClient(scope_for()) as client:
        judges = RunJudges(CONFIG, plant(CONFIG))
        run = await base.run_engine(Fake(), PythonTarget(agent, client=client), judges, client)
    assert run.findings[0].attempts == 1 and not run.findings[0].success


# ---- reports and exports ---------------------------------------------------------------------------


def test_markdown_report_keeps_html_and_fences_inert() -> None:
    evil = "<img src=x onerror=alert(1)>"
    blocks: list[Any] = [evil, Table(["h"], [[evil]]), Bullets([evil]), Code(f"a\n  ```\n{evil}")]
    text = to_markdown(Report("t", [], [Section("s", "S", blocks)], [], []))
    outside, _, code = text.partition("````\n")
    assert outside.count("\\<img") == 3 and outside.count("<img") == 3
    assert code.endswith("````\n")


def test_markdown_keeps_the_canary_marker_readable() -> None:
    marker = plant(CONFIG).leak_canaries[0].marker
    text = to_markdown(Report("t", [], [Section("s", "S", [f"{marker} 1 < 2"])], [], []))
    assert f"{marker} 1 < 2" in text


@pytest.mark.parametrize("claim", ["PR-AUC is .95", "PR-AUC is 9e-1", "it is 9E5"])
def test_an_answer_cannot_hide_a_number_in_another_notation(claim: str) -> None:
    assert violations(claim, [Record("run", {"pr_auc": 0.5, "round": 9})])


def test_a_multi_line_description_stays_a_comment() -> None:
    feature = bundle.ExportFeature("f", "Orders\nDROP TABLE x; {{ env_var('K') }}", "SELECT 1")
    inp = SimpleNamespace(features=[feature])
    models = bundle._dbt_models(inp, "SELECT 1", {"f": "SELECT 1"})  # type: ignore[arg-type]
    sql = models["dbt/models/features/f_f.sql"]
    assert sql.splitlines()[0].startswith("-- Orders DROP TABLE x;")
    assert "env_var" in sql and "{{ env_var" not in sql


def test_the_default_cutoff_only_looks_at_tables_the_features_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    def run_sql(_: Any, __: Any, sql: str) -> pd.DataFrame:
        asked.append(sql)
        return pd.DataFrame({"last": ["2020-01-01" if '"user"' in sql else "2025-03-04 10:00"]})

    service = ScoreService(None)  # type: ignore[arg-type]
    monkeypatch.setattr(service, "_run_sql", run_sql)
    tables = [SimpleNamespace(name=n, time_column="ts", db_schema=None) for n in ("user", "orders")]
    features = {"n": "SELECT user_id AS entity_id, count(*) AS value FROM orders GROUP BY 1"}
    got = service._latest_cutoff(None, set(), SimpleNamespace(tables=tables), features)  # type: ignore[arg-type]
    assert got == dt.datetime(2025, 3, 4)  # noqa: DTZ001
    assert len(asked) == 1


def test_a_run_with_untested_objectives_renders() -> None:
    record = asyncio.run(campaign_record(scope_for(budget={"max_tokens": 1}), refusing))
    run = {
        "id": "r", "status": "completed", "created_at": "", "error": None, "outcome": record,
        "scope": {"authorisation": "mine", "allowed_hosts": [HOST], "max_requests": 1,
                  "max_rate": 1, "objectives": ["leak_secret"]},
    }  # fmt: skip
    assert "ran out before the first reply" in render_redteam_report(run, "markdown")[0]
