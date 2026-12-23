import numpy as np
import pandas as pd
import pytest
from replay import CASES, design, split


@pytest.mark.parametrize("name", CASES)
def test_design(name: str):
    raw = pd.DataFrame(
        {
            "duration": [11, 3] * 50,
            "y": [0, 1] * 50,
            "previous": 0,
            "campaign": 1,
            "balance": 12,
            "pdays": -1,
            "month": "jan",
            "education": "primary",
            "job": "unknown",
        }
    )
    a, b = split(name, raw.y)
    assert len(a) == 80 and len(b) == 20 and not set(a) & set(b)
    if name in ("aghasalim", "weztcy"):
        assert max(a) < min(b)
    for included in (True, False):
        x, prep, _ = design(name, raw, included, 1.0)
        assert "y" not in x and ("duration" in x) == included
        matrix = prep.fit_transform(x.iloc[a])
        assert matrix.shape[0] == 80
        assert np.array_equal(split(name, raw.y)[1], b)
        if not included:
            changed = design(name, raw.assign(duration=99), False, 1.0)[0]
            pd.testing.assert_frame_equal(x, changed)
