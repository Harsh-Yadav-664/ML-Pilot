import numpy as np
import pandas as pd
import pytest

from ml.audit.repair_gate import locked_repair


def cohort(n):
    rng = np.random.default_rng(n)
    x = rng.normal(size=500)
    y = (abs(x) > 0.65).astype(int)
    return pd.DataFrame(
        {
            "clock": np.arange(500) + 500 * n,
            "entity": np.arange(500) // 5 + 100 * n,
            "signal": x,
            "covariate": rng.normal(size=500),
            "y": y,
            "late": y,
        }
    )


def gate(callback, approve=(), validation=None, minimum_auc=0.7):
    return locked_repair(
        cohort(0),
        cohort(1) if validation is None else validation,
        callback,
        target="y",
        time="clock",
        group="entity",
        availability={"signal": "before", "covariate": "before", "late": "after"},
        approve=approve,
        minimum_auc=minimum_auc,
    )


def unopened():
    pytest.fail("final cohort was opened")


def test_manual_before_locked_repair():
    assert gate(unopened)["status"] == "awaiting approval"
    assert gate(unopened, ("signal",))["status"] == "awaiting approval"
    calls = []

    def load():
        calls.append(1)
        return cohort(2).drop(columns="late")

    report = gate(load, ("late",))
    assert calls == [1] and report["kept"] == ["signal", "covariate"]
    assert report["paired_auc_delta_ci"][0] > 0 and report["final_auc"] > 0.95
    assert set(report["reaudit"].values()) == {"clear"}


def test_validation_regression_does_not_touch_final():
    val = cohort(1)
    val.y = 1 - val.y
    assert gate(unopened, ("late",), val)["status"] == "validation gate failed"


def test_time_and_entity_guards():
    for column in ("clock", "entity"):
        val = cohort(1)
        val[column] = cohort(0)[column]
        with pytest.raises(ValueError, match="strictly later"):
            gate(unopened, ("late",), val)
    with pytest.raises(ValueError, match="strictly later"):
        gate(lambda: cohort(0), ("late",))
