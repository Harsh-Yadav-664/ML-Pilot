import json
from dataclasses import replace

import pandas as pd
import pytest
from typer.testing import CliRunner

from ml.audit import AuditInput, ClaimedMetric, agent
from ml.audit.checks.availability import with_availability
from mlpilot.cli import app


def case():
    data = pd.DataFrame({"age": [1, 1, 2, 2] * 40, "label": [0, 1] * 80})
    return AuditInput(
        data=data,
        target="label",
        predictions=pd.Series([0, 1, 0, 0] * 40),
        claimed_metric=ClaimedMetric(name="accuracy", value=0.75),
    )


def test_next_step_depends_on_measurement():
    x = with_availability(case(), ["age"], "age=after")
    match = agent.investigate(x)
    assert [s["tool"] for s in match["trace"]] == [agent.CLAIM, agent.TIMING]
    changed = agent.investigate(replace(x, claimed_metric=ClaimedMetric(name="accuracy", value=1)))
    assert [s["tool"] for s in changed["trace"]] == [agent.CLAIM, agent.MISUSE, agent.TIMING]
    assert match["outcome"] == changed["outcome"] == "blocked"
    assert changed["executions"] == 6 and all(s["verified"] for s in changed["trace"])


def test_absence_and_budgets():
    result = agent.investigate(case(), budget=2)
    assert result["outcome"] == "abstain" and result["requests"][-1] == "Tool budget exhausted."
    assert len(result["trace"]) == 2 and result["cost_usd"] == 0
    for value in [0, 9]:
        with pytest.raises(ValueError):
            agent.investigate(case(), budget=value)
    with pytest.raises(ValueError):
        agent.investigate(case(), hint="outside_menu")


def test_replay_divergence(monkeypatch):
    real = agent.run_audit
    calls = []

    def changed(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs).model_copy(update={"seed": len(calls)})

    monkeypatch.setattr(agent, "run_audit", changed)
    with pytest.raises(RuntimeError, match="Non-reproducible"):
        agent.investigate(case())


def test_copy_stops_and_no_arbitrary_model():
    x = case()
    x.data["code"] = x.data.label
    assert agent.investigate(x)["outcome"] == "blocked"
    with pytest.raises(ValueError):
        agent.investigate(replace(x, predictions=None))


def test_cli(tmp_path):
    x = case()
    path = tmp_path / "data.csv"
    x.data.assign(prob=x.predictions).to_csv(path, index=False)
    args = [
        "investigate",
        str(path),
        "label",
        "prob",
        "accuracy=0.75",
        "--features",
        "age",
        "--availability",
        "age=after",
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["outcome"] == "blocked"
    args[1] = str(tmp_path / "none.pkl")
    assert CliRunner().invoke(app, args).exit_code != 0
