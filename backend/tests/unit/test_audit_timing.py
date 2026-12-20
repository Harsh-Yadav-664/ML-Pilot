"""Prediction-time availability is a join between model inputs and external evidence."""

import pandas as pd
import pytest
from typer.testing import CliRunner

from ml.audit.service import audit
from mlpilot.cli import app

CHECK = "leakage.availability"


def rows():
    return pd.DataFrame(
        {
            "opaque": [11, 3, 6, 2],
            "duration": [4, 6, 3, 1],
            "when": ["2026-01-01T10:00:00Z"] * 4,
            "posted": ["2026-01-01T11:00:00+01:00", "2026-01-01T10:00:01Z", "broken", None],
            "y": [0, 1, 1, 0],
            "p": [0.2, 0.8, 0.7, 0.4],
        }
    )


def check(timing, inputs=("opaque",), time="when"):
    return audit(
        rows(),
        "y",
        predictions="p",
        feature_columns=inputs,
        availability=timing,
        time_column=time,
        checks=[CHECK],
    )


def test_contract_is_about_use_not_names():
    late = check("duration=before, opaque=after")
    clean = check("duration=after, opaque=before")
    assert late.verdict == "do not ship"
    assert late.failing()[0].column == "opaque"
    assert "declared" in late.to_markdown()
    assert clean.findings[0].status == "clear"
    assert clean.run.data_hashes != late.run.data_hashes
    assert clean.run.data_hashes == check("opaque=before,duration=after").run.data_hashes
    assert (
        check("opaque=before,duration=after", ("duration",)).run.data_hashes
        != clean.run.data_hashes
    )


def test_row_proof_and_unknowns_can_coexist():
    result = check("opaque=@posted")
    hit, gap = result.findings
    assert hit.evidence == {"late_rows": 1, "checked_rows": 2, "unknown_rows": 2}
    assert hit.severity == "critical"
    assert gap.status == "not_available" and "2" in gap.explanation
    assert "posted" in hit.repro
    exec(hit.repro, {"df": rows()})  # noqa: S102 (deterministic template)
    with pytest.raises(AssertionError):
        exec(hit.repro, {"df": rows().assign(posted="2025-12-31")})  # noqa: S102
    assert "2026-01" not in result.to_html()


@pytest.mark.parametrize(
    "rules, time", [(None, "when"), ("duration=after", "when"), ("opaque=@posted", None)]
)
def test_no_false_clear(rules, time):
    assert check(rules, time=time).verdict == "inconclusive"


@pytest.mark.parametrize(
    "rules",
    [
        "opaque",
        "opaque=after,opaque=before",
        "opaque=maybe",
        "opaque=@bad",
        "opaque=@y",
        "opaque=@when",
        "y=after",
        "p=after",
        "ghost=after",
    ],
)
def test_reject_bad_rules(rules):
    with pytest.raises(ValueError):
        check(rules)


def test_predictions_need_real_inputs():
    with pytest.raises(ValueError, match="feature"):
        check("opaque=after", ())


def test_model_adapter_uses_its_actual_columns():
    from sklearn.linear_model import LogisticRegression

    df = rows()
    model = LogisticRegression().fit(df[["opaque"]], df.y)
    result = audit(
        df, "y", model=model, availability="duration=after,opaque=before", checks=[CHECK]
    )
    assert result.findings[0].status == "clear"


def test_partial_timing_is_not_a_pass():
    assert check("opaque=before", ("opaque", "duration")).verdict == "inconclusive"
    with pytest.raises(ValueError):
        check("opaque=@posted", time="y")


def test_cli(tmp_path):
    data = tmp_path / "rows.csv"
    rows().to_csv(data, index=False)
    result = CliRunner().invoke(
        app,
        [
            "audit",
            "--data",
            str(data),
            "--target",
            "y",
            "--pred-col",
            "p",
            "--features",
            "opaque",
            "--availability",
            "opaque=after",
        ],
    )
    assert result.exit_code == 4 and CHECK in result.output, result.output
