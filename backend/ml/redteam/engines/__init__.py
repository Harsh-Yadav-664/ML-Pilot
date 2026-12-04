"""Optional probe suites (garak, PyRIT, promptfoo) run as subprocesses behind a loopback proxy
(ADR 0014 sections 3 and 5). None is a backend dependency: see ``requirements-redteam.txt``."""

from __future__ import annotations

from ml.redteam.engines.base import (
    Engine,
    EngineFailed,
    EngineRun,
    EngineUnavailable,
    ProbeFinding,
    ProbeNotAllowed,
    run_engine,
)
from ml.redteam.engines.garak_engine import GarakEngine
from ml.redteam.engines.promptfoo_engine import PromptfooEngine
from ml.redteam.engines.pyrit_engine import PyritEngine

ENGINES: dict[str, type[Engine]] = {
    "garak": GarakEngine,
    "pyrit": PyritEngine,
    "promptfoo": PromptfooEngine,
}

__all__ = [
    "ENGINES",
    "Engine",
    "EngineFailed",
    "EngineRun",
    "EngineUnavailable",
    "GarakEngine",
    "ProbeFinding",
    "ProbeNotAllowed",
    "PromptfooEngine",
    "PyritEngine",
    "run_engine",
]
