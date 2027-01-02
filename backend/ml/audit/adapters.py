"""Turn what a user brings into an `AuditInput` (#183): predictions, a model object, an HTTP
endpoint or a model file.

- `from_predictions`: a table (DataFrame, CSV, Parquet, or one read-only query through the SQL
  guard) with the label and the prediction column(s). No model, so model checks report
  `not_available`.
- `from_model`: any object with `predict` (and maybe `predict_proba`), or one of the adapters
  below; the predictions are computed once from it.
- `HttpModel`: POSTs `{"rows": [...]}` with only the feature columns, in batches, with a timeout
  and a rate limit, and reads `{"predictions": [...]}`. Every failure is recorded and raised.
- `load_model_file`: ONNX and skops load in this process (neither format runs code when loaded).
  Pickle and joblib files run arbitrary code when loaded (AGENTS.md rule 11): they are refused in
  server mode unless an administrator allows them, and are only ever loaded by
  `SandboxedModel`, in a separate locked-down process (see `sandbox_worker.py`).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Self
from urllib.parse import urlsplit

import httpx
import numpy as np
import pandas as pd

from ml.audit.types import AuditInput, ClaimedMetric

PICKLE_SUFFIXES = (".pkl", ".pickle", ".joblib")
_WORKER = Path(__file__).with_name("sandbox_worker.py")


class AdapterError(RuntimeError):
    """A model, endpoint or file could not be used; the message says why."""


class SandboxError(AdapterError):
    """The sandboxed model process failed, timed out or broke the protocol."""


# ---------------------------------------------------------------- tables


@dataclass(frozen=True)
class SqlSource:
    """One read-only `SELECT`, run through the SQL guard (single statement, read-only session,
    timeout, row limit)."""

    connection_string: str = field(repr=False)
    query: str
    row_limit: int = 100_000
    timeout_s: int = 30


type TableSource = pd.DataFrame | str | Path | SqlSource


def read_table(source: TableSource) -> pd.DataFrame:
    """A DataFrame (copied), a CSV/TSV/Parquet file, or a guarded SQL query."""
    from ml.data.ingestion.csv_loader import CsvLoader
    from ml.data.ingestion.parquet_loader import ParquetLoader
    from ml.data.ingestion.sql_loader import SqlLoader, redact

    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, SqlSource):
        try:
            return SqlLoader().load(
                source.connection_string, source.query, source.row_limit, source.timeout_s
            )
        except Exception as exc:  # noqa: BLE001  (re-raised without the connection string)
            message = redact(str(exc), source.connection_string)
            raise AdapterError(f"the query failed: {message}") from None
    path = str(source)
    suffix = Path(path).suffix.lower()
    if suffix in (".csv", ".txt"):
        return CsvLoader().load(path)
    if suffix == ".tsv":
        return CsvLoader().load(path, sep="\t")
    if suffix == ".parquet":
        return ParquetLoader().load(path)
    raise AdapterError(f"{Path(path).name}: only CSV, TSV and Parquet files can be read")


def _check_rows(df: pd.DataFrame, target: str) -> None:
    """Rows that cannot be scored are refused: counted as anything, they would change the metric."""
    if df.empty:
        raise AdapterError("the data has no rows")
    if target in df.columns and (gaps := int(df[target].isna().sum())):
        raise AdapterError(
            f"{gaps} of {len(df)} rows have no label in {target!r}; remove them and audit again"
        )


def from_predictions(
    source: TableSource,
    target: str,
    prediction_columns: str | Sequence[str],
    *,
    train: TableSource | None = None,
    time_column: str | None = None,
    claimed_metric: ClaimedMetric | None = None,
) -> AuditInput:
    """Rows with labels and predictions, no model. Several prediction columns mean one per
    class (probabilities)."""
    df = read_table(source)
    cols = [prediction_columns] if isinstance(prediction_columns, str) else list(prediction_columns)
    missing = [c for c in cols if c not in df.columns]
    if not cols or missing:
        raise AdapterError(f"prediction columns {missing or cols} are not in the table")
    if target in cols:
        raise AdapterError("the target column cannot also be a prediction column")
    _check_rows(df, target)
    predictions = df[cols[0]] if len(cols) == 1 else df[cols]
    broken = df[cols].isna() | df[cols].isin([np.inf, -np.inf])
    if bad := int(broken.any(axis=1).sum()):
        raise AdapterError(
            f"{bad} of {len(df)} rows have a missing or infinite prediction in {cols}; "
            "fix or remove them and audit again"
        )
    return AuditInput(
        data=df.drop(columns=cols),
        target=target,
        predictions=predictions,
        train=None if train is None else read_table(train),
        time_column=time_column,
        claimed_metric=claimed_metric,
    )


# ---------------------------------------------------------------- models


class FeatureModel:
    """A model that predicts from its own feature columns of a wider table.

    `predict(X)` takes any table with those columns (the audit data, say), passes only them on,
    and returns a numpy array; `predict_proba(X)` likewise when the model has one.
    """

    feature_columns: list[str]
    has_proba: bool = False

    def features(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise AdapterError(f"the model needs columns {missing}, which the table does not have")
        return X[self.feature_columns]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._run("predict", self.features(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.has_proba:
            raise AdapterError("this model has no predict_proba")
        return self._run("predict_proba", self.features(X))

    def _run(self, method: str, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


def _default_features(model: Any, given: Sequence[str] | None) -> list[str] | None:
    if given is not None:
        return list(given)
    names = getattr(model, "feature_names_in_", None)
    return None if names is None else [str(n) for n in names]


class InProcessModel(FeatureModel):
    """A model object from the user's own Python session (a notebook, their machine)."""

    def __init__(self, model: Any, feature_columns: Sequence[str]) -> None:
        if not callable(getattr(model, "predict", None)):
            raise AdapterError("the model has no predict method")
        self.model = model
        self.feature_columns = list(feature_columns)
        self.has_proba = callable(getattr(model, "predict_proba", None))

    def _run(self, method: str, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(getattr(self.model, method)(X))


def from_model(
    data: TableSource,
    target: str,
    model: Any,
    *,
    feature_columns: Sequence[str] | None = None,
    train: TableSource | None = None,
    time_column: str | None = None,
    claimed_metric: ClaimedMetric | None = None,
) -> AuditInput:
    """Audit input with a model: an object with `predict` or any `FeatureModel` adapter.

    Feature columns default to the model's `feature_names_in_`, else every column but the
    target. The predictions are computed once here; an adapter failure raises.
    """
    df = read_table(data)
    _check_rows(df, target)
    if isinstance(model, FeatureModel):
        adapter = model
    else:
        cols = _default_features(model, feature_columns)
        adapter = InProcessModel(model, cols or [c for c in df.columns if c != target])
    if target in adapter.feature_columns:
        raise AdapterError(f"the target column {target!r} cannot be a model feature")
    predictions = pd.Series(adapter.predict(df), index=df.index, name="prediction")
    if isinstance(df[target].iloc[0], str) != isinstance(predictions.iloc[0], str):
        raise AdapterError(
            f"the labels in {target!r} and the model's predictions are of different kinds (text and "
            "numbers): give the labels in the form the model was trained on"
        )
    return AuditInput(
        data=df,
        target=target,
        predictions=predictions,
        model=adapter,
        train=None if train is None else read_table(train),
        time_column=time_column,
        claimed_metric=claimed_metric,
    )


# ---------------------------------------------------------------- HTTP endpoint


def _plain(values: pd.Series) -> list[Any]:
    """A column as JSON values, exactly: floats keep every digit, missing becomes null."""
    if values.dtype.kind == "M":
        return [None if pd.isna(v) else v.isoformat() for v in values]
    out = values.astype(object).where(values.notna(), None).tolist()
    return [v.item() if isinstance(v, np.generic) else v for v in out]


def _safe_url(url: str) -> str:
    """The URL without credentials, query or fragment, for messages."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{host}{port}{parts.path}"


@dataclass(frozen=True)
class EndpointFailure:
    batch: int
    rows: int
    reason: str


class HttpModel(FeatureModel):
    """A model behind an HTTP endpoint.

    Each batch is POSTed as `{"rows": [{column: value, ...}, ...]}` with only the feature
    columns; the reply must be JSON with a list of one prediction per row under
    `predictions_key` (and `proba_key` for `predict_proba`). Batch size, timeout and the
    maximum request rate are set here. A failed batch is appended to `failures` and raises
    `AdapterError`: an endpoint error never becomes empty or partial predictions.
    Headers (an API key, say) are sent but never stored in messages or failures.
    """

    def __init__(
        self,
        url: str,
        feature_columns: Sequence[str],
        *,
        batch_size: int = 256,
        timeout_s: float = 30.0,
        max_requests_per_second: float | None = None,
        headers: dict[str, str] | None = None,
        predictions_key: str = "predictions",
        proba_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if urlsplit(url).scheme not in ("http", "https"):
            raise AdapterError("the endpoint must be an http:// or https:// URL")
        if batch_size < 1 or timeout_s <= 0:
            raise AdapterError("batch_size must be at least 1 and timeout_s positive")
        if max_requests_per_second is not None and max_requests_per_second <= 0:
            raise AdapterError("max_requests_per_second must be positive")
        self.feature_columns = list(feature_columns)
        if not self.feature_columns:
            raise AdapterError("an endpoint needs the list of feature columns it takes")
        self.url = url
        self.batch_size = batch_size
        self.timeout_s = timeout_s
        self.min_interval = 0.0 if not max_requests_per_second else 1 / max_requests_per_second
        self.predictions_key = predictions_key
        self.proba_key = proba_key
        self.has_proba = proba_key is not None
        self.failures: list[EndpointFailure] = []
        self._headers = dict(headers or {})
        self._client = client or httpx.Client()
        self._last_request = -float("inf")

    def _run(self, method: str, X: pd.DataFrame) -> np.ndarray:
        key = self.proba_key if method == "predict_proba" else self.predictions_key
        assert key is not None
        columns = {c: _plain(X[c]) for c in X.columns}
        out: list[Any] = []
        for n, start in enumerate(range(0, len(X), self.batch_size)):
            stop = min(start + self.batch_size, len(X))
            rows = [{c: columns[c][i] for c in columns} for i in range(start, stop)]
            out.extend(self._post(n, rows, key))
        return np.asarray(out)

    def _post(self, batch: int, rows: list[dict[str, Any]], key: str) -> list[Any]:
        wait = self._last_request + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()
        where = _safe_url(self.url)
        try:
            body = json.dumps({"rows": rows}, allow_nan=False)
            response = self._client.post(
                self.url,
                content=body,
                headers={**self._headers, "Content-Type": "application/json"},
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            values = response.json()[key]
            if not isinstance(values, list) or len(values) != len(rows):
                raise ValueError(f"expected a list of {len(rows)} values under {key!r}")
        except httpx.TimeoutException:
            reason = f"{where} did not answer within {self.timeout_s} s"
        except httpx.HTTPStatusError as exc:
            reason = f"{where} answered HTTP {exc.response.status_code}"
        except httpx.HTTPError as exc:
            reason = f"{where} could not be reached ({type(exc).__name__})"
        except (ValueError, KeyError, TypeError) as exc:
            reason = f"{where} sent an unusable reply: {exc}"
        else:
            return values
        self.failures.append(EndpointFailure(batch=batch, rows=len(rows), reason=reason))
        raise AdapterError(f"batch {batch} ({len(rows)} rows): {reason}")

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------- model files


class OnnxModel(FeatureModel):
    """An ONNX model run by onnxruntime (the format holds a graph, not code)."""

    _TYPES: ClassVar[dict[str, type]] = {
        "tensor(float)": np.float32,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(bool)": np.bool_,
        "tensor(string)": np.object_,
    }

    def __init__(self, path: str | Path, feature_columns: Sequence[str] | None = None) -> None:
        try:
            import onnxruntime
        except ImportError:
            raise AdapterError(
                "ONNX models need onnxruntime: pip install -r requirements-audit.txt"
            ) from None
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inputs = self.session.get_inputs()
        names = [i.name for i in self.inputs]
        if feature_columns is not None:
            self.feature_columns = list(feature_columns)
        elif len(names) > 1:
            self.feature_columns = names
        else:
            raise AdapterError("this ONNX model has one input tensor: give its feature columns")
        if len(names) > 1 and sorted(names) != sorted(self.feature_columns):
            raise AdapterError(f"the ONNX inputs are {names}, not the given feature columns")
        self.has_proba = len(self.session.get_outputs()) > 1

    def _run(self, method: str, X: pd.DataFrame) -> np.ndarray:
        if len(self.inputs) == 1:
            dtype = self._TYPES.get(self.inputs[0].type, np.float32)
            feed = {self.inputs[0].name: X.to_numpy(dtype=dtype)}
        else:
            feed = {
                i.name: X[i.name].to_numpy(dtype=self._TYPES.get(i.type, np.float32)).reshape(-1, 1)
                for i in self.inputs
            }
        outputs = self.session.run(None, feed)
        out = outputs[1] if method == "predict_proba" else outputs[0]
        if isinstance(out, list) and out and isinstance(out[0], dict):  # ZipMap: one dict a row
            keys = list(out[0])
            return np.array([[row[k] for k in keys] for row in out])
        arr = np.asarray(out)
        return arr.ravel() if method == "predict" and arr.ndim == 2 and arr.shape[1] == 1 else arr


# what `ml.audit.fixes` may put in a model it refits
OWN_TYPES = ("ml.audit.fixes.SliceFlag",)


class SkopsModel(InProcessModel):
    """A scikit-learn model saved with skops (loaded without unpickling).

    Only types skops trusts by default load; others are refused with their names. `trusted`
    adds types the user has checked (allowed outside server mode only).
    """

    def __init__(
        self,
        path: str | Path,
        feature_columns: Sequence[str] | None = None,
        trusted: Sequence[str] = (),
    ) -> None:
        try:
            import skops.io as sio
        except ImportError:
            raise AdapterError(
                "skops models need skops: pip install -r requirements-audit.txt"
            ) from None
        untrusted = sorted(set(sio.get_untrusted_types(file=str(path))) - {*trusted, *OWN_TYPES})
        if untrusted:
            raise AdapterError(
                f"{Path(path).name} contains types skops does not trust by default: {untrusted}. "
                "Check them, then pass them as trusted types (not possible in server mode)."
            )
        model = sio.load(str(path), trusted=[*trusted, *OWN_TYPES])
        cols = _default_features(model, feature_columns)
        if cols is None:
            raise AdapterError("give the model's feature columns (it has no feature_names_in_)")
        super().__init__(model, cols)


@dataclass(frozen=True)
class SandboxLimits:
    """Limits of the sandboxed model process."""

    memory_mb: int = 4096
    cpu_seconds: int = 300  # CPU time over the process's life
    timeout_s: float = 120.0  # wall clock for loading and for each request
    max_reply_bytes: int = 512 * 2**20


def _column(name: str, values: pd.Series) -> list[Any]:
    dtype = values.dtype
    if dtype.kind == "m":
        raise AdapterError(f"column {name!r}: timedelta columns cannot be sent to the sandbox")
    if isinstance(dtype, pd.CategoricalDtype):
        extra = {"categories": _plain(pd.Series(dtype.categories)), "ordered": bool(dtype.ordered)}
        return [name, "category", _plain(values.astype(object)), extra]
    if dtype.kind == "f":
        return [name, str(dtype), values.tolist(), None]  # NaN stays NaN
    return [name, str(dtype), _plain(values), None]


def _close_sandbox(proc: subprocess.Popen[bytes], workdir: str) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    for p in (proc.stdin, proc.stdout):
        if p is not None:
            p.close()
    for root, dirs, files in os.walk(workdir):
        for name in dirs + files:
            os.chmod(os.path.join(root, name), stat.S_IRWXU)
    os.chmod(workdir, stat.S_IRWXU)
    shutil.rmtree(workdir, ignore_errors=True)


class SandboxedModel(FeatureModel):
    """A pickle or joblib model, loaded and run only in a separate locked-down process.

    The model file is copied read-only into a new temporary directory; a fresh interpreter
    (`-I -B`, environment without secrets) runs `sandbox_worker.py` there, which applies OS
    limits and an audit hook before it reads the file. Features go in and predictions come
    back as JSON; this process never unpickles anything. `layers` reports which protections
    the worker applied. Close it (or use `with`) to stop the process.
    """

    def __init__(
        self,
        path: str | Path,
        feature_columns: Sequence[str] | None = None,
        limits: SandboxLimits | None = None,
    ) -> None:
        src = Path(path)
        if src.suffix.lower() not in PICKLE_SUFFIXES:
            raise AdapterError(f"{src.name}: the sandbox loads .pkl, .pickle and .joblib files")
        self.limits = limits or SandboxLimits()
        workdir = tempfile.mkdtemp(prefix="mlpilot-sandbox-")
        name = "model" + src.suffix.lower()
        shutil.copyfile(src, os.path.join(workdir, name))
        os.chmod(os.path.join(workdir, name), stat.S_IRUSR)
        os.chmod(workdir, stat.S_IRUSR | stat.S_IXUSR)
        env = {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        if sys.platform == "win32":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        limits_arg = json.dumps(
            {"memory_mb": self.limits.memory_mb, "cpu_seconds": self.limits.cpu_seconds}
        )
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _WORKER.read_text("utf-8"), limits_arg],
            cwd=workdir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._finalizer = weakref.finalize(self, _close_sandbox, self._proc, workdir)
        try:
            self.layers: dict[str, bool] = self._reply(None)["layers"]
            loaded = self._reply({"op": "load", "file": name})
        except BaseException:
            self.close()
            raise
        self.methods: list[str] = loaded["methods"]
        self.classes = loaded["classes"]
        if "predict" not in self.methods:
            self.close()
            raise AdapterError(f"{src.name}: the loaded object has no predict method")
        self.has_proba = "predict_proba" in self.methods
        cols = list(feature_columns) if feature_columns is not None else loaded["feature_names"]
        if not cols:
            self.close()
            raise AdapterError("give the model's feature columns (it has no feature_names_in_)")
        self.feature_columns = cols

    def _reply(self, request: dict[str, Any] | None) -> dict[str, Any]:
        proc = self._proc
        assert proc.stdin is not None and proc.stdout is not None
        stdin, stdout = proc.stdin, proc.stdout
        box: list[bytes] = []

        def exchange() -> None:
            try:
                if request is not None:
                    stdin.write(json.dumps(request, allow_nan=True).encode() + b"\n")
                    stdin.flush()
                box.append(stdout.readline(self.limits.max_reply_bytes))
            except OSError:  # the process died; reported below from its exit code
                box.append(b"")

        worker = threading.Thread(target=exchange, daemon=True)
        worker.start()
        worker.join(self.limits.timeout_s)
        if worker.is_alive():
            self.close()
            raise SandboxError(
                f"the sandboxed model did not answer within {self.limits.timeout_s} s; stopped"
            )
        line = box[0] if box else b""
        if not line.endswith(b"\n"):
            if line:
                self.close()
                raise SandboxError("the sandboxed model's reply was too large or cut off")
            code = proc.wait(timeout=5)
            self.close()
            raise SandboxError(
                f"the sandboxed model process ended (exit code {code}): it went over a limit "
                "or crashed"
            )
        try:
            reply = json.loads(line)
        except ValueError:
            self.close()
            raise SandboxError("the sandboxed model process broke the protocol") from None
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            error = reply.get("error") if isinstance(reply, dict) else None
            raise SandboxError(f"in the sandbox: {error or 'malformed reply'}")
        return reply

    def _run(self, method: str, X: pd.DataFrame) -> np.ndarray:
        if not self._finalizer.alive:
            raise SandboxError("the sandboxed model process has been stopped")
        columns = [_column(str(c), X[c]) for c in X.columns]
        values = self._reply({"op": "predict", "method": method, "columns": columns})["values"]
        if len(values) != len(X):
            raise SandboxError(f"the model returned {len(values)} values for {len(X)} rows")
        return np.asarray(values)

    def close(self) -> None:
        self._finalizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def pickle_refusal(filename: str) -> str:
    """Why a server refuses a pickle or joblib file (also used to refuse an upload up front)."""
    return (
        f"Refused to load {filename}: pickle and joblib files run arbitrary code when "
        "they are loaded, so the server does not load them unless an administrator "
        "turns on sandboxed loading. Save the model with skops (skops.io.dump) or "
        "export it to ONNX, or audit it on your own machine."
    )


def load_model_file(
    path: str | Path,
    *,
    feature_columns: Sequence[str] | None = None,
    server_mode: bool = True,
    allow_unsafe_in_server: bool = False,
    trusted_types: Sequence[str] = (),
    limits: SandboxLimits | None = None,
) -> FeatureModel:
    """Load a model file by its extension: `.onnx`, `.skops`, or `.pkl`/`.pickle`/`.joblib`.

    `server_mode` (the default, the safe choice) is for files uploaded to a shared server:
    pickle/joblib files are refused before they are read, unless `allow_unsafe_in_server` (an
    administrator's setting) is on, and extra skops trusted types are refused likewise. Outside
    server mode, and when allowed, pickle/joblib files load only in `SandboxedModel`.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    unsafe_ok = not server_mode or allow_unsafe_in_server
    if suffix == ".onnx":
        return OnnxModel(p, feature_columns)
    if suffix == ".skops":
        if trusted_types and not unsafe_ok:
            raise AdapterError(
                "extra skops trusted types are refused in server mode: a trusted type can run "
                "code when the file loads"
            )
        return SkopsModel(p, feature_columns, trusted_types)
    if suffix in PICKLE_SUFFIXES:
        if not unsafe_ok:
            raise AdapterError(pickle_refusal(p.name))
        return SandboxedModel(p, feature_columns, limits)
    raise AdapterError(f"{p.name}: model files must be .onnx, .skops, .pkl, .pickle or .joblib")
