"""The report as Markdown: the same sections as the HTML, with tables instead of charts."""

from __future__ import annotations

import re

from ml.reports.build import Bullets, Chart, Code, Report, Table

# the start of an HTML tag or comment; a canary marker is not a valid tag and stays readable
_TAG = re.compile(r"<(?!canary:)(?=[A-Za-z/!?])")


def _inert(text: str) -> str:
    """Text of a target, a database or a model must not become HTML in a Markdown viewer."""
    return _TAG.sub(r"\\<", text)


def _cell(text: str) -> str:
    return _inert(" ".join(text.split())).replace("|", "\\|")


def _fence(text: str) -> str:
    # an indented run of backticks closes a fence too
    lines = [line.strip() for line in text.splitlines()]
    longest = max((len(line) - len(line.lstrip("`")) for line in lines), default=0)
    return "`" * max(3, longest + 1)


def to_markdown(report: Report) -> str:
    out = [f"# {_inert(report.title)}", "", " · ".join(report.meta), ""]
    for section in report.sections:
        out += [f"## {section.title}", ""]
        for block in section.blocks:
            if isinstance(block, str):
                out += [_inert(block), ""]
            elif isinstance(block, Table):
                out.append("| " + " | ".join(_cell(h) for h in block.headers) + " |")
                out.append("|" + "|".join(" --- " for _ in block.headers) + "|")
                out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in block.rows]
                out.append("")
            elif isinstance(block, Code):
                fence = _fence(block.text)
                out += [f"{fence}{block.lang}", block.text.rstrip("\n"), fence, ""]
            elif isinstance(block, Bullets):
                out += [f"- {_inert(' '.join(item.split()))}" for item in block.items]
                out.append("")
            elif isinstance(block, Chart):
                continue  # the numbers of a chart are in the tables around it
    return "\n".join(out).rstrip("\n") + "\n"
