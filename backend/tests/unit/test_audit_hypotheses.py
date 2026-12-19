from unittest.mock import AsyncMock

import pandas as pd
import pytest

from ai.context_builder import ContextBuilder, PrivacyLevel, PrivacyPolicy
from ml.audit.hypotheses import review_hypotheses
from ml.audit.types import AuditInput
from tests.fixtures.gateway import stub_gateway


def sample() -> AuditInput:
    return AuditInput(
        data=pd.DataFrame(
            {
                "outcome": [0, 1] * 60,
                "alias": ["PRIVATE_ALPHA", "PRIVATE_BETA"] * 60,
                "prior_outcome": [1, 0, 0, 1] * 30,
                "secret_id": ["NEVER_SEND"] * 120,
                "region": ["HIDDEN"] * 120,
            }
        ),
        target="outcome",
        sensitive_columns=("region",),
    )


async def test_exact_action_and_logged_prompt(monkeypatch, caplog):
    gateway = stub_gateway()
    prompts = []
    gateway.prompt_hooks.append(prompts.append)
    actions = [
        {"action": "check_target_copy", "column": c}
        for c in ["alias", "prior_outcome", "secret_id", "alias"]
    ]
    actions.extend(
        [
            {"action": "arbitrary", "column": "alias"},
            {"action": "check_target_copy", "column": "alias", "code": "invalid"},
            {"action": "check_time_order", "column": "alias"},
        ]
    )
    monkeypatch.setattr(
        gateway.providers["stub"],
        "complete_structured",
        AsyncMock(return_value={"hypotheses": actions}),
    )
    context = ContextBuilder(PrivacyPolicy(never_send=frozenset({"customers.secret_id"})))
    result = await review_hypotheses(sample(), gateway, context)
    assert len(result.findings) == 1 and result.rejected == 5
    f = result.findings[0]
    assert f.column == "alias" and f.repro and f.evidence["source"] == "llm_hypothesis"
    assert f.evidence["prompt_id"] == result.prompt_id == prompts[0].prompt_id
    assert result.unavailable == ["alias: no prediction time supplied"]
    assert "Rejected malformed audit action" in caplog.text
    logged = prompts[0].prompt + prompts[0].system
    assert "alias" in logged and "nulls" in logged
    for value in ("PRIVATE_ALPHA", "PRIVATE_BETA", "NEVER_SEND", "secret_id", "region", "HIDDEN"):
        assert value not in logged


async def test_stub_and_schema_only():
    gateway = stub_gateway()
    prompts = []
    gateway.prompt_hooks.append(prompts.append)
    result = await review_hypotheses(
        sample(), gateway, ContextBuilder(PrivacyPolicy(level=PrivacyLevel.schema_only))
    )
    assert not result.findings and result.cost_usd == 0 and result.provider == "stub"
    assert "nulls" not in prompts[0].prompt and "Fixed alerts" not in prompts[0].prompt


@pytest.mark.parametrize(
    "raw", [{}, {"hypotheses": [{}] * 9}, {"hypotheses": [], "code": "invalid"}]
)
async def test_bad_batch(monkeypatch, raw):
    gateway = stub_gateway()
    monkeypatch.setattr(
        gateway.providers["stub"], "complete_structured", AsyncMock(return_value=raw)
    )
    result = await review_hypotheses(sample(), gateway, ContextBuilder())
    assert not result.findings and result.rejected == 1


async def test_missingness_is_not_time_evidence(monkeypatch):
    gateway = stub_gateway()
    actions = [
        {"action": a, "column": "receipt"} for a in ("check_time_order", "check_class_missingness")
    ]
    monkeypatch.setattr(
        gateway.providers["stub"],
        "complete_structured",
        AsyncMock(return_value={"hypotheses": actions}),
    )
    df = pd.DataFrame(
        {
            "t": pd.date_range("2000-01-01", periods=200),
            "y": [0, 1] * 100,
            "receipt": [None, 5] * 100,
        }
    )
    result = await review_hypotheses(
        AuditInput(data=df, target="y", time_column="t"), gateway, ContextBuilder()
    )
    assert [f.evidence["action"] for f in result.findings] == ["check_class_missingness"]
    assert result.unavailable == ["receipt: need two readable date columns"]


async def test_dates_and_unavailable_slice(monkeypatch):
    gateway = stub_gateway()
    actions = [{"action": a, "column": "received"} for a in ("check_time_order", "check_slice")]
    monkeypatch.setattr(
        gateway.providers["stub"],
        "complete_structured",
        AsyncMock(return_value={"hypotheses": actions}),
    )
    clock = pd.date_range("2000-01-01", periods=200)
    df = pd.DataFrame({"t": clock, "y": [0, 1] * 100, "received": clock + pd.Timedelta(days=1)})
    result = await review_hypotheses(
        AuditInput(data=df, target="y", time_column="t"), gateway, ContextBuilder()
    )
    assert len(result.findings) == 1 and result.findings[0].evidence["share_after"] == 1
    assert len(result.unavailable) == 1 and "prediction" in result.unavailable[0]
