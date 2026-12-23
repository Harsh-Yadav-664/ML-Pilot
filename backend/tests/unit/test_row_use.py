import json
from dataclasses import replace

import pandas as pd
import pytest
from typer.testing import CliRunner

from ml.audit import AuditInput, ClaimedMetric
from ml.audit.agent import CLAIM, USAGE, investigate
from ml.audit.types import RowUse
from mlpilot.cli import app


def sample():
    return AuditInput(
        data=pd.DataFrame({"x": [2, 3, 2, 3] * 30, "label": [1, 1, 0, 0] * 30}),
        target="label",
        predictions=pd.Series([1, 1, 1, 0] * 30),
        claimed_metric=ClaimedMetric(name="accuracy", value=0.75),
    )


IDS = tuple(f"private-{i}" for i in range(120))


@pytest.mark.parametrize("stage", ["preprocessing", "threshold"])
def test_log_changes_route_and_proof_without_disclosing_ids(stage):
    inp = sample()
    log = {"preprocessing": ("prior-1",), "threshold": ("prior-2",)}
    control = investigate(replace(inp, row_use=RowUse(IDS, **log)), budget=2)
    assert [s["status"] for s in control["trace"][1]["observations"]] == ["clear", "clear"]
    log[stage] = IDS[:3]
    case = replace(inp, row_use=RowUse(IDS, **log))
    hit = investigate(case)
    assert [s["tool"] for s in hit["trace"]] == [CLAIM, USAGE]
    assert hit["outcome"] == "blocked" and hit["executions"] == 4
    assert hit["hashes"]["row_use"] != control["hashes"]["row_use"]
    assert hit["trace"][1]["proof_sha256"] == investigate(case)["trace"][1]["proof_sha256"]
    assert "private-" not in json.dumps(hit)
    assert any(s["evidence"].get("shared_rows") == 3 for s in hit["trace"][1]["observations"])


def test_partial_log_and_malformed_ids():
    inp = replace(sample(), row_use=RowUse(IDS, threshold=("other",)))
    result = investigate(inp, budget=2)
    assert result["outcome"] == "abstain"
    assert any("preprocessing" in m for m in result["requests"])
    assert USAGE in investigate(inp, budget=1)["not_run"]
    for ids in (("a", "a"), ("",), (" a",), ("a",) * 50001):
        with pytest.raises(ValueError):
            RowUse(ids, threshold=("ok",))
    with pytest.raises(ValueError):
        replace(sample(), row_use=RowUse(("a",), threshold=("ok",)))
    with pytest.raises(ValueError):
        RowUse(IDS)


def test_cli_matches_exact_text_and_rejects_unknown_stages(tmp_path):
    data, log = tmp_path / "score.csv", tmp_path / "use.csv"
    inp = sample()
    inp.data.assign(score=inp.predictions, key=["001", *IDS[1:]]).to_csv(data, index=False)
    args = [
        "investigate",
        str(data),
        "label",
        "score",
        "accuracy=0.75",
        "--row-use",
        str(log),
        "--row-id",
        "key",
        "--budget",
        "2",
    ]
    for key, status in [("1", "clear"), ("001", "found")]:
        log.write_text(f"row_id,stage\n{key},threshold\n")
        res = CliRunner().invoke(app, args)
        assert res.exit_code == 0, res.output
        result = json.loads(res.output)
        assert result["trace"][1]["observations"][1]["status"] == status
    log.write_text("row_id,stage\nprivate-name,unrecognized\n")
    res = CliRunner().invoke(app, args)
    assert res.exit_code and "private-name" not in res.output
    assert CliRunner().invoke(app, args[:7]).exit_code
