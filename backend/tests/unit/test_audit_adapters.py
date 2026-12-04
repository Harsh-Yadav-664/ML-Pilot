"""Audit input adapters (#183): predictions, in-process model, HTTP endpoint, sandboxed files.

Every adapter must give exactly the predictions of calling the model directly. Pickle files are
untrusted code: refused in server mode, and in the sandbox they can neither write files, start
processes nor open sockets. Network tests use loopback servers only.
"""

from __future__ import annotations

import json
import os
import pickle
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.audit import run_audit
from ml.audit.adapters import (
    AdapterError,
    HttpModel,
    InProcessModel,
    SandboxedModel,
    SandboxError,
    SandboxLimits,
    SqlSource,
    from_model,
    from_predictions,
    load_model_file,
)

BACKEND = Path(__file__).resolve().parents[2]
FEATURES = ["a", "b", "c"]


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(120, 3)), columns=FEATURES)
    df["c"] = df["c"].round(3)
    df["id"] = range(len(df))
    df["y"] = ((df["a"] + 0.5 * df["b"] + rng.normal(0, 0.5, len(df))) > 0).astype(int)
    return df


@pytest.fixture(scope="module")
def model(table: pd.DataFrame) -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(table[FEATURES], table["y"])


@pytest.fixture(scope="module")
def expected(model: Any, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return model.predict(table[FEATURES]), model.predict_proba(table[FEATURES])


# ---------------------------------------------------------------- predictions only


def test_predictions_from_frame_csv_parquet_and_sql(
    table: pd.DataFrame, expected: tuple[np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    labels, proba = expected
    scored = table.assign(pred=labels, p0=proba[:, 0], p1=proba[:, 1])
    scored.to_csv(tmp_path / "s.csv", index=False)
    scored.to_parquet(tmp_path / "s.parquet", index=False)
    with sqlite3.connect(tmp_path / "s.db") as con:
        scored.to_sql("scored", con, index=False)
    sql = SqlSource(f"sqlite:///{(tmp_path / 's.db').as_posix()}", "SELECT * FROM scored")
    for source in (scored, tmp_path / "s.csv", str(tmp_path / "s.parquet"), sql):
        inp = from_predictions(source, "y", "pred")
        assert inp.model is None and "pred" not in inp.data.columns
        assert np.array_equal(inp.predictions.to_numpy(), labels)
    inp = from_predictions(tmp_path / "s.parquet", "y", ["p0", "p1"])
    assert np.array_equal(inp.predictions.to_numpy(), proba)  # exact floats, every digit


def test_predictions_without_a_model_make_model_checks_not_available(
    table: pd.DataFrame, expected: tuple[np.ndarray, np.ndarray]
) -> None:
    from ml.audit import AuditCheck, CheckRegistry

    registry = CheckRegistry()

    @registry.register
    class NeedsModel(AuditCheck):
        id = "test.needs_model"
        title = "needs a model"
        needs_model = True

    inp = from_predictions(table.assign(pred=expected[0]), "y", "pred")
    (finding,) = run_audit(inp, registry=registry).findings
    assert finding.status == "not_available" and "a model" in str(finding.not_available_reason)


def test_predictions_input_errors_are_loud(table: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(AdapterError, match="not in the table"):
        from_predictions(table, "y", "nope")
    with pytest.raises(AdapterError, match="only CSV"):
        from_predictions(tmp_path / "x.xlsx", "y", "pred")
    secret = "sqlite:///" + (tmp_path / "missing" / "x.db").as_posix()
    with pytest.raises(AdapterError) as err:
        from_predictions(SqlSource(secret, "DELETE FROM t"), "y", "pred")
    assert secret not in str(err.value)


# ---------------------------------------------------------------- in-process model


def test_in_process_model_matches_the_model(
    model: Any, table: pd.DataFrame, expected: tuple[np.ndarray, np.ndarray]
) -> None:
    inp = from_model(table, "y", model)  # features from feature_names_in_
    assert isinstance(inp.model, InProcessModel) and inp.model.feature_columns == FEATURES
    assert np.array_equal(inp.predictions.to_numpy(), expected[0])
    assert np.array_equal(inp.model.predict(table), expected[0])
    assert np.array_equal(inp.model.predict_proba(table), expected[1])
    assert run_audit(inp).rows == len(table)
    with pytest.raises(AdapterError, match="target column"):
        from_model(table, "y", model, feature_columns=["a", "y"])
    with pytest.raises(AdapterError, match="no predict"):
        from_model(table, "y", object())


# ---------------------------------------------------------------- HTTP endpoint


class _Server:
    def __init__(self, model: Any, delay: float = 0.0) -> None:
        self.received: list[list[dict[str, Any]]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                rows = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["rows"]
                server.received.append(rows)
                time.sleep(delay)
                X = pd.DataFrame(rows)
                body = json.dumps(
                    {
                        "predictions": model.predict(X).tolist(),
                        "proba": model.predict_proba(X).tolist(),
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/predict"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server(model: Any) -> Iterator[_Server]:
    s = _Server(model)
    yield s
    s.close()


def test_http_endpoint_matches_the_model_and_sends_only_features(
    model: Any,
    server: _Server, table: pd.DataFrame, expected: tuple[np.ndarray, np.ndarray]
) -> None:
    endpoint = HttpModel(
        server.url,
        FEATURES,
        batch_size=50,
        proba_key="proba",
        client=httpx.Client(trust_env=False),
    )
    inp = from_model(table, "y", endpoint)
    assert np.array_equal(inp.predictions.to_numpy(), expected[0])
    # The server scores each 50-row batch; BLAS rounding can depend on the batch's shape, so
    # compare with the model called on the same batches.
    batches = [table[FEATURES].iloc[i : i + 50] for i in range(0, len(table), 50)]
    direct = np.vstack([model.predict_proba(b) for b in batches])
    assert np.array_equal(endpoint.predict_proba(table), direct)
    assert [len(b) for b in server.received[:3]] == [50, 50, 20]  # batches
    assert all(set(row) == set(FEATURES) for batch in server.received for row in batch)
    assert endpoint.failures == []


def test_http_rate_limit_spaces_requests(server: _Server, table: pd.DataFrame) -> None:
    endpoint = HttpModel(
        server.url,
        FEATURES,
        batch_size=40,
        max_requests_per_second=10,
        client=httpx.Client(trust_env=False),
    )
    start = time.monotonic()
    endpoint.predict(table)  # 3 requests: at least 2 waits of 0.1 s
    assert time.monotonic() - start >= 0.2


def test_http_timeout_is_a_recorded_failure_not_empty_results(
    model: Any, table: pd.DataFrame
) -> None:
    slow = _Server(model, delay=2.0)
    try:
        endpoint = HttpModel(
            slow.url + "?key=secret",
            FEATURES,
            timeout_s=0.3,
            headers={"Authorization": "Bearer secret"},
            client=httpx.Client(trust_env=False),
        )
        with pytest.raises(AdapterError, match="did not answer within 0.3 s"):
            from_model(table, "y", endpoint)
    finally:
        slow.close()
    (failure,) = endpoint.failures
    assert failure.batch == 0 and failure.rows == len(table)
    assert "did not answer" in failure.reason and "secret" not in failure.reason


def test_http_bad_replies_fail_loudly(table: pd.DataFrame) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        rows = json.loads(request.content)["rows"]
        if len(rows) > 10:
            return httpx.Response(200, json={"predictions": [0] * (len(rows) - 1)})
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(reply))
    with pytest.raises(AdapterError, match="unusable reply"):
        HttpModel("http://127.0.0.1:9/p", FEATURES, client=client).predict(table)
    with pytest.raises(AdapterError, match="HTTP 500"):
        HttpModel("http://127.0.0.1:9/p", FEATURES, batch_size=5, client=client).predict(table)
    with pytest.raises(AdapterError, match="http"):
        HttpModel("file:///etc/passwd", FEATURES)


# ---------------------------------------------------------------- model files: the sandbox


@pytest.fixture(scope="module")
def model_files(model: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("models")
    with open(d / "m.pkl", "wb") as fh:
        pickle.dump(model, fh)
    joblib.dump(model, d / "m.joblib")
    return {"pkl": d / "m.pkl", "joblib": d / "m.joblib"}


@pytest.mark.parametrize("kind", ["pkl", "joblib"])
def test_sandboxed_model_matches_the_model(
    kind: str,
    model_files: dict[str, Path],
    table: pd.DataFrame,
    expected: tuple[np.ndarray, np.ndarray],
) -> None:
    with load_model_file(model_files[kind], server_mode=False) as sandboxed:
        assert isinstance(sandboxed, SandboxedModel)
        assert sandboxed.layers["audit_hook"] is True
        if sys.platform == "win32":
            assert sandboxed.layers["job_object"] is True
        else:  # the namespace depends on the kernel; whether it applied is always reported
            assert sandboxed.layers["rlimits"] is True and "network_namespace" in sandboxed.layers
        assert sandboxed.feature_columns == FEATURES and sandboxed.classes == [0, 1]
        inp = from_model(table, "y", sandboxed)
        assert np.array_equal(inp.predictions.to_numpy(), expected[0])
        assert np.array_equal(sandboxed.predict_proba(table), expected[1])  # bit for bit
    with pytest.raises(SandboxError, match="stopped"):
        sandboxed.predict(table)


def test_sandbox_round_trips_column_types() -> None:
    from ml.audit.adapters import _column
    from ml.audit.sandbox_worker import _frame  # safe: plain code, never a model

    frame = pd.DataFrame(
        {
            "i": [1, 2, 3],
            "f": [0.1, float("nan"), 1e300],
            "s": ["x", None, "z"],
            "b": [True, False, True],
            "n": pd.array([1, None, 3], dtype="Int64"),
            "k": pd.Categorical(["u", "v", "u"], categories=["v", "u"]),
            "t": pd.to_datetime(
                ["2024-01-01 00:00", None, "2024-03-01 12:00:00.5"], format="ISO8601"
            ),
        }
    )
    wire = json.loads(json.dumps([_column(c, frame[c]) for c in frame]))
    pd.testing.assert_frame_equal(_frame(wire), frame)


class _WritesFile:
    def __init__(self, path: Path) -> None:
        self.path = str(path)

    def __reduce__(self) -> tuple[Any, ...]:
        return (open, (self.path, "w"))


class _RunsCommand:
    def __init__(self, path: Path) -> None:
        self.path = str(path)

    def __reduce__(self) -> tuple[Any, ...]:
        return (os.system, (f'echo pwned > "{self.path}"',))


class _Connects:
    def __init__(self, port: int) -> None:
        self.port = port

    def __reduce__(self) -> tuple[Any, ...]:
        return (socket.create_connection, (("127.0.0.1", self.port), 2))


class _Sleeps:
    def __reduce__(self) -> tuple[Any, ...]:
        return (time.sleep, (60,))


def _dump(obj: object, path: Path) -> Path:
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)
    return path


@pytest.mark.parametrize("payload", [_WritesFile, _RunsCommand])
def test_malicious_pickle_is_refused_in_server_mode_and_contained_in_the_sandbox(
    payload: type, tmp_path: Path
) -> None:
    marker = tmp_path / "pwned.txt"
    for suffix in (".pkl", ".joblib"):
        path = _dump(payload(marker), tmp_path / f"evil{suffix}")
        with pytest.raises(AdapterError, match="run arbitrary code"):
            load_model_file(path, feature_columns=FEATURES)  # server mode is the default
        assert not marker.exists()
    with pytest.raises(SandboxError, match="blocked in the MLPilot sandbox"):
        load_model_file(path, server_mode=False, feature_columns=FEATURES)
    assert not marker.exists()


def test_malicious_pickle_cannot_reach_the_network_in_the_sandbox(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        path = _dump(_Connects(listener.getsockname()[1]), tmp_path / "evil.pkl")
        with pytest.raises(SandboxError, match="blocked in the MLPilot sandbox: socket"):
            load_model_file(path, server_mode=False, feature_columns=FEATURES)
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()  # nobody connected


def test_admin_can_allow_sandboxed_loading_in_server_mode(
    model_files: dict[str, Path], table: pd.DataFrame, expected: tuple[np.ndarray, np.ndarray]
) -> None:
    with load_model_file(model_files["pkl"], allow_unsafe_in_server=True) as m:
        assert np.array_equal(m.predict(table), expected[0])


def test_sandbox_time_limit_stops_the_process(tmp_path: Path) -> None:
    path = _dump(_Sleeps(), tmp_path / "slow.pkl")
    start = time.monotonic()
    with pytest.raises(SandboxError, match="did not answer within 3"):
        SandboxedModel(path, FEATURES, SandboxLimits(timeout_s=3))
    assert time.monotonic() - start < 30


class _Allocates:
    def __reduce__(self) -> tuple[Any, ...]:
        return (bytearray, (3 * 2**30,))


def test_sandbox_memory_limit(tmp_path: Path) -> None:
    path = _dump(_Allocates(), tmp_path / "big.pkl")
    with pytest.raises(SandboxError, match="MemoryError"):
        SandboxedModel(path, FEATURES, SandboxLimits(memory_mb=2048))


class _ReadsEnv:
    def __reduce__(self) -> tuple[Any, ...]:
        return (eval, ("int(__import__('os').environ['OPENAI_API_KEY'])",))


def test_sandbox_environment_has_no_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    path = _dump(_ReadsEnv(), tmp_path / "env.pkl")
    with pytest.raises(SandboxError) as err:  # KeyError: the variable is not there
        load_model_file(path, server_mode=False, feature_columns=FEATURES)
    assert "KeyError" in str(err.value) and "sk-test" not in str(err.value)


def test_unknown_model_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(AdapterError, match="must be .onnx"):
        load_model_file(tmp_path / "m.h5", server_mode=False)


def test_adapters_import_no_server_code() -> None:
    code = (
        "import sys, ml.audit.adapters; "
        "bad = {'fastapi', 'sqlalchemy', 'app'} & set(sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], cwd=BACKEND, check=True)
