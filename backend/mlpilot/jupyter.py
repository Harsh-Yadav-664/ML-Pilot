"""``%audit`` for notebooks (#191): ``%load_ext mlpilot``, then

    %audit model X_test y_test
    %audit model X_test y_test X_train y_train --time date --claim auc=0.91

The names are variables of the notebook. It is ``mlpilot.audit`` on them: same service, same
checks, same report; the result is returned, so a notebook shows it as the report. IPython is not
imported here: it hands the shell to ``load_ipython_extension``.
"""

from __future__ import annotations

import argparse
import shlex
from typing import Any

USAGE = "%audit model X_test y_test [X_train y_train] [--time column] [--claim auc=0.91]"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # a notebook gets an exception, not SystemExit
        raise ValueError(f"{message}. Usage: {USAGE}")


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="%audit", add_help=False)
    for name in ("model", "X_test", "y_test"):
        p.add_argument(name)
    p.add_argument("X_train", nargs="?")
    p.add_argument("y_train", nargs="?")
    p.add_argument("--time", help="the column of event times")
    p.add_argument("--claim", help="the metric the owner reports, like auc=0.91")
    return p


def load_ipython_extension(ipython: Any) -> None:
    def audit(line: str) -> Any:
        from mlpilot.api import audit as run

        args = _parser().parse_args(shlex.split(line))
        model, X_test, y_test, X_train, y_train = (
            None if name is None else ipython.ev(name)
            for name in (args.model, args.X_test, args.y_test, args.X_train, args.y_train)
        )
        return run(model, X_test, y_test, X_train, y_train, time=args.time, claim=args.claim)

    audit.__doc__ = f"Audit a model: {USAGE}"
    ipython.register_magic_function(audit, magic_kind="line", magic_name="audit")
