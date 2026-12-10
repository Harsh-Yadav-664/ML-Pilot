"""Works without any LLM, and without leaking a key (#214)."""

from __future__ import annotations

import logging
import socket

import numpy as np
import pandas as pd
import pytest

from ai.gateway import PROVIDER_FACTORIES, AIGateway
from ml.audit import AuditInput, run_audit
from tests.fixtures.gateway import StubOnlySettings

KEY = "sk-test-not-a-real-key-7f3a9c1e5b2d"


def _no_network(*_: object, **__: object) -> None:
    raise AssertionError("the audit tried to use the network")


def test_a_full_audit_runs_with_no_llm_and_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    for _, (setting, _, _) in PROVIDER_FACTORIES.items():
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)

    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = (df["x1"] + rng.normal(0, 1, n) > 0).astype(int)
    df["score"] = 1 / (1 + np.exp(-df["x1"]))
    inp = AuditInput(
        data=df[["x1", "x2", "y"]],
        target="y",
        predictions=df["score"],
        train=df[["x1", "x2", "y"]].iloc[:200],
    )
    run = run_audit(inp)  # every registered check, no provider, sockets blocked
    assert run.llm is None
    assert {f.status for f in run.findings} <= {"found", "clear", "not_available"} and run.findings


def test_a_configured_key_never_appears_in_logs_or_the_gateway_repr(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Settings(StubOnlySettings):
        ANTHROPIC_API_KEY = KEY

    with caplog.at_level(logging.DEBUG):
        gateway = AIGateway(config=Settings())
    assert "anthropic" in gateway.list_providers()
    shown = caplog.text + repr(gateway) + str(gateway.list_providers())
    assert KEY not in shown
