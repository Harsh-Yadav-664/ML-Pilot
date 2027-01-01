"""Files and labels as people really have them: what is read, and what an audit says about it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.audit.adapters import AdapterError
from ml.audit.service import audit, parse_claim
from ml.data.engine import DuckDBSource, EngineError, arrow_to_pandas, read_file
from ml.models.lgbm import LGBMClassifier
from ml.validation.splits import time_values

N = 600
RNG = np.random.default_rng(0)
X = RNG.normal(size=N)
Y = (X + RNG.normal(size=N) > 0).astype(int)
P = 1 / (1 + np.exp(-2 * X))


def _scored(**changes) -> pd.DataFrame:
    return pd.DataFrame({"x": X, "y": Y, "p": P}).assign(**changes)


def _claim(result):
    return next(f for f in result.findings if f.check_id == "evaluation.claimed_metric")


# --- a verdict needs the model to have been looked at --------------------------------------------


@pytest.mark.parametrize(
    "data",
    [_scored(y=1), _scored(p="maybe"), _scored().head(1)],
    ids=["one class", "unknown labels", "one row"],
)
def test_a_model_that_could_not_be_judged_is_not_called_trustworthy(data):
    assert audit(data, "y", predictions="p", claim="auc=0.9").verdict == "inconclusive"


def test_a_claim_that_could_not_be_checked_is_not_called_trustworthy():
    result = audit(_scored(), "y", predictions="p", claim="my_kpi=3", checks=None)
    assert _claim(result).status == "not_available"
    assert result.verdict != "trustworthy"


def test_a_sound_claim_is_still_trustworthy():
    ran = ["evaluation.claimed_metric", "leakage.duplicate_rows"]
    result = audit(_scored(), "y", predictions="p", claim="auc=0.85", checks=ran)
    assert _claim(result).status == "clear" and result.verdict == "trustworthy"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_scored().head(0), "no rows"),
        (_scored(y=np.where(np.arange(N) < 5, np.nan, Y)), "5 of 600 rows have no label"),
        (_scored(p=np.where(np.arange(N) < 5, np.nan, P)), "5 of 600 rows have a missing"),
        (_scored(p=np.where(np.arange(N) < 5, np.inf, P)), "5 of 600 rows have a missing"),
    ],
)
def test_rows_that_cannot_be_scored_are_refused(data, message):
    with pytest.raises(AdapterError, match=message):
        audit(data, "y", predictions="p")


# --- labels and scores ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "labels", [(0, 1), (1, 2), (-1, 1), (False, True), ("No", "Yes"), ("no", "YES"), ("a", "b")]
)
@pytest.mark.parametrize("score", [P, X * 5, P * 100], ids=["probability", "logit", "percent"])
def test_auc_does_not_depend_on_how_labels_and_scores_are_written(labels, score):
    data = _scored(y=pd.Series(Y).map(dict(enumerate(labels))), p=score)
    evidence = _claim(audit(data, "y", predictions="p", claim="auc=0.8")).evidence
    plain = _claim(audit(_scored(), "y", predictions="p", claim="auc=0.8")).evidence
    assert evidence["honest_value"] == pytest.approx(plain["honest_value"])


def test_a_score_for_the_first_label_is_read_that_way_and_says_so():
    data = _scored(y=np.where(Y, "bad", "good"))  # p is P(bad), but "good" sorts last
    finding = _claim(audit(data, "y", predictions="p", claim="auc=0.85"))
    assert finding.status == "clear" and "probability of 'bad'" in finding.explanation


def test_slices_work_with_text_and_boolean_labels():
    found = [
        sorted(
            f.evidence["filter"]
            for f in audit(d, "y", predictions="p", checks=["slices.discovery"]).findings
        )
        for d in (_scored(), _scored(y=Y.astype(bool)), _scored(y=np.where(Y, "Yes", "No")))
    ]
    assert found[0] and found[0] == found[1] == found[2]


def test_percent_claims_and_impossible_claims():
    assert parse_claim("auc=91%").value == pytest.approx(0.91)
    assert parse_claim("rmse=91").value == 91
    with pytest.raises(ValueError, match="between 0 and 1"):
        parse_claim("auc=91")


# --- files ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "latin-1", "utf-16"])
@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_csv_files_as_excel_writes_them(tmp_path, encoding, sep):
    frame = pd.DataFrame({"city": ["Zürich", "Köln"], "n": [1, 2]})
    frame.to_csv(tmp_path / "t.csv", index=False, encoding=encoding, sep=sep)
    pd.testing.assert_frame_equal(
        arrow_to_pandas(read_file(tmp_path / "t.csv").read_all()), frame, check_dtype=False
    )


def test_a_comma_file_keeps_its_semicolons(tmp_path):
    (tmp_path / "t.csv").write_text("a;b,c\n1;2,3\n")
    assert read_file(tmp_path / "t.csv").read_all().column_names == ["a;b", "c"]


def test_day_first_dates_keep_their_order():
    days = pd.Series(pd.date_range("2024-01-01", periods=60))
    read = time_values(days.dt.strftime("%d/%m/%Y"), "day")
    assert read.tolist() == days.tolist()


def test_the_fingerprint_sees_a_change_made_to_equal_rows():
    def fingerprint(value: int) -> str:
        source = DuckDBSource()
        source.register_arrow(pd.DataFrame({"a": [value, value]}).pipe(_arrow), "t")
        return source.fingerprint()

    assert fingerprint(1) != fingerprint(2)


def _arrow(frame: pd.DataFrame):
    import pyarrow as pa

    return pa.Table.from_pandas(frame)


def test_lightgbm_takes_any_column_names():
    frame = pd.DataFrame({"Rate [%]": X, "a b": X, "a_b": -X, 'q":{': X})
    plain = frame.set_axis(list("wxyz"), axis=1)
    odd = LGBMClassifier(verbose=-1, n_estimators=5).fit(frame, Y, eval_set=[(frame, Y)])
    same = LGBMClassifier(verbose=-1, n_estimators=5).fit(plain, Y)
    np.testing.assert_allclose(odd.predict_proba(frame), same.predict_proba(plain))


@pytest.mark.parametrize(
    "text",
    ["a,b\n" + "1,2\n" * 50 + "3,4,5\n", "a,b\n" + "1,2\n" * 50 + "3\n", "My title\na,b\n1,2\n"],
)
def test_a_malformed_line_is_an_error_not_lost_rows(tmp_path, text):
    path = tmp_path / "d.csv"
    path.write_text(text)
    with pytest.raises(EngineError, match="readable CSV"):
        read_file(path)


@pytest.mark.parametrize("text", ["a,b\n'x,1\ny',2\n", "\n\na,b\n#x,1\ny,2\n"])
def test_stray_quotes_hashes_and_blank_lines_lose_no_rows(tmp_path, text):
    path = tmp_path / "d.csv"
    path.write_text(text)
    table = read_file(path).read_all()
    assert (table.column_names, table.num_rows) == (["a", "b"], 2)
