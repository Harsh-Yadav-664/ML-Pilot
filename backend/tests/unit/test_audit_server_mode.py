"""The audit service in server mode (#195): a pickle or joblib model file is refused, unread."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml.audit.adapters import AdapterError
from ml.audit.service import audit


def test_server_mode_refuses_a_joblib_file_before_reading_it(tmp_path: Path) -> None:
    model = tmp_path / "m.joblib"
    model.write_bytes(b"not a pickle: it must never be loaded")
    df = pd.DataFrame({"a": [0.1, 0.2, 0.3, 0.4], "y": [0, 1, 0, 1]})
    with pytest.raises(AdapterError, match="arbitrary code"):
        audit(df, "y", model=model, feature_columns=["a"], server_mode=True)
