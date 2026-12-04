"""The ``mlpilot`` package: the command line (``mlpilot.cli``), the Python API (``mlpilot.api``,
``mlpilot.build``), the migrations and the built UI.

MLPilot's code lives in the top-level packages ``app`` (API and services), ``ai`` (LLM gateway)
and ``ml`` (the engine); this thin package is what ``pip install mlpilot`` is named after and
what the ``mlpilot`` command starts. Keep this module free of imports at load time: setuptools
reads ``__version__`` from it, and the CLI sets its environment before anything else is imported.
``build`` is loaded the first time it is used, for the same reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlpilot.api import build as build

__version__ = "0.1.0"
__all__ = ["__version__", "build"]


def __getattr__(name: str) -> Any:
    if name == "build":
        from mlpilot.api import build

        return build
    raise AttributeError(f"module 'mlpilot' has no attribute {name!r}")
