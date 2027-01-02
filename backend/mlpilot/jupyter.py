"""``%audit`` for notebooks (#191): ``%load_ext mlpilot``, then

    %audit model X_test y_test
    %audit model X_test y_test X_train y_train --time date --claim auc=0.91

The names are variables of the notebook. It is ``mlpilot.audit`` on them: same service, same
checks, same report; the result is returned, so a notebook shows it as the report. IPython is not
imported here: it hands the shell to ``load_ipython_extension``.
"""

from __future__ import annotations

import argparse
from typing import Any

USAGE = "%audit model X_test y_test [X_train y_train] [--time column] [--claim auc=0.91]"


def _split(line: str) -> list[str]:
    """Words of the line; spaces inside brackets or quotes do not split, so ``df[["a", "b"]]``
    is one word and keeps its quotes. Quotes around a whole word are removed."""
    words, word, depth, quote = [], "", 0, ""
    for ch in line + " ":
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch.isspace() and depth <= 0:
            if word:
                whole = len(word) > 1 and word[0] == word[-1] and word[0] in "'\""
                words.append(word[1:-1] if whole else word)
            word = ""
            continue
        word += ch
    if quote or word.strip():
        raise ValueError(f"a quote or bracket is not closed. Usage: {USAGE}")
    return words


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
    p.add_argument("--id", help="the column of the person, account or device")
    p.add_argument("--claim", help="the metric the owner reports, like auc=0.91")
    return p


def load_ipython_extension(ipython: Any) -> None:
    def audit(line: str) -> Any:
        from mlpilot.api import audit as run

        args = _parser().parse_args(_split(line))
        model, X_test, y_test, X_train, y_train = (
            None if name is None else ipython.ev(name)
            for name in (args.model, args.X_test, args.y_test, args.X_train, args.y_train)
        )
        return run(
            model, X_test, y_test, X_train, y_train, time=args.time, id=args.id, claim=args.claim
        )

    audit.__doc__ = f"Audit a model: {USAGE}"
    ipython.register_magic_function(audit, magic_kind="line", magic_name="audit")
