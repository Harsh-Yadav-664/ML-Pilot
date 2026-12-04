"""The sandboxed model-file worker: loads one pickle/joblib model and answers predict requests.

Never imported by MLPilot. `ml.audit.adapters.SandboxedModel` runs this file's source with
`python -I -B -c <source> <limits>` in a fresh process, with a minimal environment, in a
temporary directory holding only a read-only copy of the model. It imports nothing from MLPilot.

Before any untrusted byte is read, the worker locks itself down (trusted code, in this order):

1. OS limits. Linux: a new user and network namespace (no network interface but an unconfigured
   loopback; skipped, and reported, where the kernel forbids it), address-space, CPU-time and
   file-size (0 bytes) limits. Windows: a job object with a memory limit, a CPU-time limit and an
   active-process limit of 1 (no child processes).
2. The libraries a model needs are imported (numpy, pandas, scikit-learn, xgboost, lightgbm).
3. A Python audit hook (PEP 578) that cannot be removed refuses sockets, subprocesses, ctypes,
   file writes, deleting/renaming files, and reads outside this directory and the Python
   installation. It is a second layer, not a security boundary on its own.

Protocol: one JSON object per line. The worker first sends `{"ok": true, "layers": {...}}`; then
answers `{"op": "load", "file": name}` and `{"op": "predict", "method": m, "columns": [...]}`
requests with `{"ok": true, ...}` or `{"ok": false, "error": "..."}`. Output is JSON only, so
the parent never unpickles anything the model wrote.
"""

import contextlib
import json
import os
import sys
from typing import Any


def _limit_resources(memory_mb: int, cpu_seconds: int) -> dict[str, bool]:
    layers: dict[str, bool] = {}
    if sys.platform == "win32":
        layers["job_object"] = _windows_job(memory_mb, cpu_seconds)
        return layers
    import resource

    try:  # must run while the process has one thread (before numpy starts BLAS threads)
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
        layers["network_namespace"] = True
    except (AttributeError, OSError):
        layers["network_namespace"] = False
    memory = memory_mb * 2**20
    for limit, value in (
        (resource.RLIMIT_AS, memory),
        (resource.RLIMIT_CPU, cpu_seconds),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(limit, (value, value))
    layers["rlimits"] = True
    return layers


def _windows_job(memory_mb: int, cpu_seconds: int) -> bool:
    """Put this process in a new job object: memory, CPU time, no child processes."""
    if sys.platform != "win32":
        raise OSError("job objects exist on Windows only")
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    info = Extended()
    # PROCESS_TIME | ACTIVE_PROCESS | PROCESS_MEMORY | DIE_ON_UNHANDLED_EXCEPTION | KILL_ON_CLOSE
    info.Basic.LimitFlags = 0x2 | 0x8 | 0x100 | 0x400 | 0x2000
    info.Basic.PerProcessUserTimeLimit = cpu_seconds * 10_000_000  # 100 ns units
    info.Basic.ActiveProcessLimit = 1
    info.ProcessMemoryLimit = memory_mb * 2**20
    ok = job and kernel32.SetInformationJobObject(
        wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)
    )
    ok = ok and kernel32.AssignProcessToJobObject(
        wintypes.HANDLE(job), wintypes.HANDLE(kernel32.GetCurrentProcess())
    )
    if not ok:
        raise OSError(ctypes.get_last_error(), "could not put the sandbox in a job object")
    return True


def _preload() -> None:
    import numpy  # noqa: F401
    import pandas  # noqa: F401

    for name in (
        "joblib",
        "sklearn",
        "sklearn.pipeline",
        "sklearn.compose",
        "sklearn.preprocessing",
        "sklearn.linear_model",
        "sklearn.tree",
        "sklearn.ensemble",
        "xgboost",
        "lightgbm",
    ):
        with contextlib.suppress(ImportError):
            __import__(name)


def _install_hook(sandbox_dir: str) -> None:
    roots = tuple(
        os.path.normcase(os.path.abspath(p)) + os.sep
        for p in {sandbox_dir, sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    )
    blocked = (
        "socket.",
        "subprocess.",
        "_posixsubprocess.",
        "_winapi.",
        "os.exec",
        "os.spawn",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.system",
        "os.startfile",
        "os.kill",
        "os.killpg",
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.mkdir",
        "os.chmod",
        "os.chown",
        "os.chflags",
        "os.link",
        "os.symlink",
        "os.truncate",
        "os.utime",
        "os.putenv",
        "os.unsetenv",
        "os.setxattr",
        "os.removexattr",
        "os.unshare",
        "shutil.",
        "ctypes.",
        "winreg.",
        "msvcrt.",
        "resource.setrlimit",
        "resource.prlimit",
        "gc.get_objects",
        "gc.get_referrers",
        "gc.get_referents",
        "sys._current_frames",
        "sys.remote_exec",
        "pty.",
        "webbrowser.",
        "urllib.",
        "http.client.",
    )
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    def hook(event: str, args: tuple[object, ...]) -> None:
        if event.startswith(blocked):
            raise PermissionError(f"blocked in the MLPilot sandbox: {event}")
        if event == "object.__setattr__" and len(args) > 1 and args[1] == "__code__":
            raise PermissionError("blocked in the MLPilot sandbox: replacing a function's code")
        if event in ("open", "os.listdir", "os.scandir", "glob.glob"):
            path = args[0] if args else None
            if event == "open":
                mode, flags = args[1], args[2]
                writes = isinstance(mode, str) and any(c in mode for c in "wax+")
                if writes or (isinstance(flags, int) and flags & write_flags):
                    raise PermissionError("blocked in the MLPilot sandbox: writing a file")
            if isinstance(path, bytes):
                path = os.fsdecode(path)
            if isinstance(path, str):
                full = os.path.normcase(os.path.abspath(path)) + os.sep
                if not full.startswith(roots):
                    raise PermissionError(f"blocked in the MLPilot sandbox: reading {path}")

    sys.addaudithook(hook)


def _frame(columns: list[list[Any]]) -> Any:
    import pandas as pd

    data = {}
    for name, dtype, values, extra in columns:
        if dtype == "category":
            spec = pd.CategoricalDtype(extra["categories"], ordered=extra["ordered"])
            data[name] = pd.Series(values, dtype=spec)
        elif str(dtype).startswith("datetime64"):
            data[name] = pd.Series(pd.to_datetime(values, format="ISO8601"), dtype=str(dtype))
        else:
            data[name] = pd.Series(values, dtype=str(dtype))
    return pd.DataFrame(data)


def _send(message: dict[str, object]) -> None:
    out = sys.stdout.buffer
    out.write(json.dumps(message).encode() + b"\n")
    out.flush()


def main() -> None:
    limits = json.loads(sys.argv[1])
    layers = _limit_resources(int(limits["memory_mb"]), int(limits["cpu_seconds"]))
    _preload()
    import pickle

    import joblib
    import numpy as np

    _install_hook(os.getcwd())
    layers["audit_hook"] = True
    _send({"ok": True, "layers": layers})
    model = None
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
            if request["op"] == "load":
                name = os.path.basename(request["file"])
                if name.endswith(".joblib"):
                    model = joblib.load(name)
                else:
                    with open(name, "rb") as fh:
                        model = pickle.load(fh)  # the sandbox: the one place a pickle is loaded
                classes = getattr(model, "classes_", None)
                names = getattr(model, "feature_names_in_", None)
                reply: dict[str, object] = {
                    "ok": True,
                    "methods": [m for m in ("predict", "predict_proba") if hasattr(model, m)],
                    "classes": None if classes is None else np.asarray(classes).tolist(),
                    "feature_names": None if names is None else [str(n) for n in names],
                }
            else:
                X = _frame(request["columns"])
                out = getattr(model, request["method"])(X)
                reply = {"ok": True, "values": np.asarray(out).tolist()}
        except BaseException as exc:  # noqa: BLE001  (untrusted code: report every failure)
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]}
        try:
            _send(reply)
        except (TypeError, ValueError) as exc:  # values that are not JSON
            _send({"ok": False, "error": f"the model's output is not plain data: {exc}"[:1000]})


if __name__ == "__main__":
    main()
