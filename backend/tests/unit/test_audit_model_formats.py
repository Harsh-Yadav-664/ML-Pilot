"""ONNX and skops model files (#183): loaded in-process without running code.

The libraries are an optional extra (`requirements-audit.txt`); CI installs it in its own step
and runs this file, so these tests are skipped only where the extra is not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.audit.adapters import AdapterError, OnnxModel, SkopsModel, from_model, load_model_file

FEATURES = ["a", "b", "c"]


@pytest.fixture(scope="module")
def fitted() -> tuple[pd.DataFrame, Any]:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(150, 3)), columns=FEATURES)
    df["y"] = (df["a"] - df["c"] + rng.normal(0, 0.5, len(df)) > 0).astype(int)
    return df, make_pipeline(StandardScaler(), LogisticRegression()).fit(df[FEATURES], df["y"])


def test_skops_model_matches_the_model(fitted: tuple[pd.DataFrame, Any], tmp_path: Path) -> None:
    sio = pytest.importorskip("skops.io")
    df, model = fitted
    sio.dump(model, tmp_path / "m.skops")
    loaded = load_model_file(tmp_path / "m.skops")  # allowed in server mode: no code runs
    assert isinstance(loaded, SkopsModel) and loaded.feature_columns == FEATURES
    inp = from_model(df, "y", loaded)
    assert np.array_equal(inp.predictions.to_numpy(), model.predict(df[FEATURES]))
    assert np.array_equal(loaded.predict_proba(df), model.predict_proba(df[FEATURES]))


def test_skops_untrusted_types_are_refused(tmp_path: Path) -> None:
    sio = pytest.importorskip("skops.io")
    import operator

    from sklearn.preprocessing import FunctionTransformer

    sio.dump(FunctionTransformer(operator.neg), tmp_path / "f.skops")
    with pytest.raises(AdapterError, match=r"does not trust by default: \['_operator.neg'\]"):
        load_model_file(tmp_path / "f.skops", feature_columns=FEATURES)
    with pytest.raises(AdapterError, match="refused in server mode"):
        load_model_file(tmp_path / "f.skops", trusted_types=["_operator.neg"])


def test_onnx_model_matches_the_model(fitted: tuple[pd.DataFrame, Any], tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    skl2onnx = pytest.importorskip("skl2onnx")
    df, model = fitted
    X = df[FEATURES].to_numpy()
    onx = skl2onnx.to_onnx(model, X[:1], options={id(model[-1]): {"zipmap": False}})
    (tmp_path / "m.onnx").write_bytes(onx.SerializeToString())
    loaded = load_model_file(tmp_path / "m.onnx", feature_columns=FEATURES)
    assert isinstance(loaded, OnnxModel)
    inp = from_model(df, "y", loaded)
    assert np.array_equal(inp.predictions.to_numpy(), model.predict(df[FEATURES]))
    # onnxruntime's float64 kernels sum in another order: equal to within 1e-12, not bit for bit
    np.testing.assert_allclose(
        loaded.predict_proba(df), model.predict_proba(df[FEATURES]), rtol=0, atol=1e-12
    )
    with pytest.raises(AdapterError, match="one input tensor"):
        OnnxModel(tmp_path / "m.onnx")
