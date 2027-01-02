"""Bad input, secrets and privacy at the edges of the HTTP API."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from cryptography.fernet import Fernet

from ai.context_builder import (
    ColumnContext,
    ContextBuilder,
    DatasetContext,
    PrivacyLevel,
    PrivacyPolicy,
    TableContext,
)
from ai.providers.ollama_provider import OllamaProvider
from ai.providers.openai_compatible import GroqProvider
from app.api.v1 import jobs
from app.core.logging import setup_logging
from app.core.redaction import redact, register_secret
from app.core.secrets import KEY_VAR
from app.db import session as db_session
from app.db.models import Experiment, Job, JobEvent
from tests.fixtures.api import API, create_project


@pytest.mark.parametrize("field", ["name", "status"])
async def test_a_project_field_that_must_have_a_value_refuses_null(
    client: httpx.AsyncClient, field: str
) -> None:
    project = await create_project(client)
    refused = await client.patch(f"{API}/projects/{project}", json={field: None})
    assert refused.status_code == 422 and field in refused.text
    kept = (await client.get(f"{API}/projects/{project}")).json()
    assert kept["name"] == "Test project" and kept["status"] == "active"


@pytest.mark.parametrize(
    "address",
    ["http://[::1", "http://localhost:abc", "http://localhost:99999", "http://:hunter22@localhost"],
)
async def test_an_unusable_model_address_is_refused(
    client: httpx.AsyncClient, address: str
) -> None:
    refused = await client.put(f"{API}/llm", json={"mode": "local", "base_url": address})
    assert refused.status_code == 422 and "hunter22" not in refused.text
    assert (await client.get(f"{API}/llm")).json()["mode"] is None


@pytest.mark.parametrize("answer", ["<html>not Ollama</html>", "[]", '{"models": null}'])
async def test_a_server_that_is_not_ollama_is_not_healthy(answer: str) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=answer))
    assert await OllamaProvider(transport=transport).health_check() is False


async def test_a_reasoning_model_has_room_to_answer_the_key_test() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        enough = json.loads(request.content)["max_tokens"] >= 200  # it thinks before it answers
        choice = {
            "index": 0,
            "finish_reason": "stop" if enough else "length",
            "message": {"role": "assistant", "content": "pong" if enough else ""},
        }
        body = {"id": "1", "object": "chat.completion", "created": 1, "model": "m"}
        return httpx.Response(200, json={**body, "choices": [choice]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    assert await GroqProvider("not-a-real-key", http_client=http).health_check() is True


async def test_an_audit_endpoint_that_is_not_a_url_is_refused(client: httpx.AsyncClient) -> None:
    project = await create_project(client)
    refused = await client.post(
        f"{API}/projects/{project}/audits/",
        data={"target": "y", "endpoint": "http://[::1"},
        files={"data": ("d.csv", b"y,x\n1,2\n0,3\n")},
    )
    assert refused.status_code == 422 and "URL" in refused.json()["detail"]


async def test_a_very_long_file_name_can_be_uploaded(client: httpx.AsyncClient) -> None:
    project = await create_project(client)
    name = "a" * 250 + ".csv"
    loaded = await client.post(
        f"{API}/projects/{project}/datasets/upload", files={"file": (name, b"a,b\n1,2\n")}
    )
    assert loaded.status_code == 200 and loaded.json()["filename"] == name


async def _add(*rows: Any) -> None:
    async with db_session.AsyncSessionLocal() as db:
        for row in rows:
            db.add(row)
            await db.flush()
        await db.commit()


async def test_a_huge_offset_is_an_empty_page(client: httpx.AsyncClient) -> None:
    project, job = await create_project(client), str(uuid.uuid4())
    await _add(Job(id=job, project_id=project, kind="experiment", status="succeeded"))
    for url in (f"llm-calls?offset={'9' * 25}", f"jobs/{job}/events?after={'9' * 25}"):
        page = await client.get(f"{API}/projects/{project}/{url}")
        assert page.status_code == 200 and page.json() == [], url


async def test_the_events_of_a_run_logged_to_mlflow_can_be_read(client: httpx.AsyncClient) -> None:
    project, job = await create_project(client), str(uuid.uuid4())
    await _add(
        Job(id=job, project_id=project, kind="experiment", status="succeeded"),
        JobEvent(job_id=job, seq=1, type="mlflow", payload={"status": "logged"}),
    )
    read = await client.get(f"{API}/projects/{project}/jobs/{job}/events")
    assert read.status_code == 200 and read.json()[0]["type"] == "mlflow"


async def test_the_stream_sends_what_a_job_wrote_as_it_finished(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, job = await create_project(client), str(uuid.uuid4())
    await _add(Job(id=job, project_id=project, kind="experiment", status="running"))
    read, finished = jobs._events, False

    async def finish_after_the_read(*args: Any) -> list[JobEvent]:
        nonlocal finished
        events = await read(*args)
        if not finished:
            finished = True
            async with db_session.AsyncSessionLocal() as db:
                row = await db.get(Job, job)
                assert row is not None
                row.status = "succeeded"
                db.add(JobEvent(job_id=job, seq=1, type="run_finished", payload={}))
                await db.commit()
        return events

    monkeypatch.setattr(jobs, "_events", finish_after_the_read)
    monkeypatch.setattr(jobs, "STREAM_POLL_SECONDS", 0.01)
    stream = await client.get(f"{API}/projects/{project}/jobs/{job}/events/stream")
    assert stream.text.index("event: run_finished") < stream.text.index("event: end")


async def test_a_failed_experiments_error_text_is_not_sent_to_the_model(
    client: httpx.AsyncClient,
) -> None:
    project = await create_project(client)
    await _add(
        Experiment(
            id=str(uuid.uuid4()),
            project_id=project,
            dataset_version="v",
            hypothesis="h",
            change_description="c",
            model_name="m",
            status="failed",
            decision_reason="could not convert string to float: 'Alice Smith'",
        )
    )
    ask = f"{API}/projects/{project}/chat/ask"
    answer = (await client.post(ask, json={"query": "What failed?"})).json()
    assert "Alice" not in answer["grounding_context"] and "failed" in answer["grounding_context"]
    await client.put(f"{API}/projects/{project}/privacy", json={"level": "allow_sample_values"})
    answer = (await client.post(ask, json={"query": "What failed?"})).json()
    assert "Alice" in answer["grounding_context"]


async def test_never_send_covers_a_table_in_a_named_schema(client: httpx.AsyncClient) -> None:
    project = await create_project(client)
    url = f"{API}/projects/{project}/privacy"
    assert (await client.put(url, json={"never_send": ["users.email"]})).status_code == 200
    policy = PrivacyPolicy(never_send=frozenset((await client.get(url)).json()["never_send"]))
    table = TableContext("sales.users", [ColumnContext("email"), ColumnContext("plan")])
    sent = ContextBuilder(policy).prompt("t").dataset(DatasetContext([table])).build()
    assert "email" not in sent.text and "plan" in sent.text


def test_schema_only_leaves_out_the_numbers_in_a_profiles_warnings() -> None:
    data = DatasetContext([TableContext("t", [ColumnContext("a")])], notes=["12 duplicate rows"])
    policy = PrivacyPolicy(PrivacyLevel.schema_only)
    assert "12" not in ContextBuilder(policy).prompt("t").dataset(data).build().text
    assert "12 duplicate" in ContextBuilder().prompt("t").dataset(data).build().text


def test_a_secret_is_masked_however_it_is_spelled() -> None:
    secret = 'p@ss/w"rd é+1'
    register_secret(secret)
    for spelled in (
        quote(secret),
        quote(secret, safe=""),
        json.dumps(secret),
        json.dumps(secret, ensure_ascii=False),
    ):
        assert "rd" not in redact(f"failed for {spelled}"), spelled


def test_a_url_password_with_an_at_sign_is_masked_whole() -> None:
    assert redact("postgres://me:one@two@db:5432/x") == "postgres://me:***@db:5432/x"


def test_the_address_of_a_request_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        setup_logging("INFO")
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)
    transport = httpx.MockTransport(lambda _: httpx.Response(200))
    with caplog.at_level(logging.INFO), httpx.Client(transport=transport) as http:
        http.post("http://model.test/predict?token=tok-4471")
    assert "tok-4471" not in caplog.text


async def test_a_key_that_can_no_longer_be_decrypted_says_so(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_VAR, Fernet.generate_key().decode())
    body = {"mode": "key", "provider": "openai", "api_key": "not-a-real-key"}
    assert (await client.put(f"{API}/llm", json=body)).status_code == 200
    project = await create_project(client)
    monkeypatch.setenv(KEY_VAR, Fernet.generate_key().decode())
    for url, sent in (
        (f"{API}/llm/test", None),
        (f"{API}/projects/{project}/chat/ask", {"query": "?"}),
    ):
        refused = await client.post(url, json=sent)
        assert refused.status_code == 409 and KEY_VAR in refused.json()["detail"], url
