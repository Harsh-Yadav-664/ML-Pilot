from ml.audit.runner import frame_hash
from ml.audit.types import AuditFinding

from benchmarks.audit.run import case, matches


def test_disjoint_and_ordered():
    for seed in (100, 102):
        a = case("clean", seed)
        assert a.train is not None
        assert a.train.cutoff.max() < a.data.cutoff.min()
        assert set(a.train.entity).isdisjoint(a.data.entity)
        assert "event_history" in a.train and "signal" not in a.train
        assert frame_hash(a.data) == frame_hash(case("clean", seed).data)


def test_specificity():
    f = AuditFinding(
        check_id="leakage.target_copy",
        severity="high",
        status="found",
        title="copy",
        explanation="copy",
        column="other",
        repro="assert df.other.equals(df.event)",
    )
    assert matches("clean", f)
    assert not matches("copy", f)
    assert not matches("proxy", f)
    assert matches("copy", f.model_copy(update={"column": "signal"}))


def test_injections():
    a = case("duplicates", 100)
    assert a.train is not None and len(set(a.train.entity) & set(a.data.entity)) == 30
    b = case("random_time", 100)
    assert b.train is not None and b.train.cutoff.max() > b.data.cutoff.min()
    c = case("future", 100).data
    assert (c.recorded_at.dropna() > c.loc[c.recorded_at.notna(), "cutoff"]).all()
