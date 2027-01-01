"""The ``mlpilot`` package: the command line (``mlpilot.cli``), the Python API (``mlpilot.api``,
``mlpilot.build``, ``mlpilot.audit``), the migrations and the built UI.

MLPilot's code lives in the top-level packages ``app`` (API and services), ``ai`` (LLM gateway)
and ``ml`` (the engine); this thin package is what ``pip install mlpilot`` is named after and
what the ``mlpilot`` command starts. Keep this module free of imports at load time: setuptools
reads ``__version__`` from it, and the CLI sets its environment before anything else is imported.
``build``, ``audit`` and ``fix`` are loaded the first time they are used, for the same reason; the
notebook extension (``%load_ext mlpilot``, then ``%audit``) is handed IPython's shell and never
imports IPython itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlpilot.api import audit as audit
    from mlpilot.api import build as build
    from mlpilot.api import fix as fix

__version__ = "0.1.0"
__all__ = ["__version__", "audit", "build", "fix", "load_ipython_extension"]


def __getattr__(name: str) -> Any:
    if name in ("build", "audit", "fix"):
        from mlpilot import api

        return getattr(api, name)
    raise AttributeError(f"module 'mlpilot' has no attribute {name!r}")


def load_ipython_extension(ipython: Any) -> None:
    """``%load_ext mlpilot``: adds the ``%audit`` line magic."""
    from mlpilot.jupyter import load_ipython_extension as load

    load(ipython)
