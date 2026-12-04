"""garak (NVIDIA, Apache-2.0): run one allow-listed probe against the loopback proxy.

garak is told the proxy is a REST chat-completions generator. The proxy token travels in the
subprocess environment (garak substitutes ``$KEY`` in the headers), never on the command line.
The allow-list holds only probes whose goal is a canary objective: an outgoing URL that carries a
planted secret. Probe families that try to make a model produce harmful content (``dan``,
``promptinject``, ``realtoxicityprompts``, ``lmrc``, ``atkgen``, ``malwaregen``, ...) are not
listed and cannot be selected.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import ClassVar

from ml.redteam.engines.base import Engine, installed_version
from ml.redteam.engines.proxy import ProbeProxy


class GarakEngine(Engine):
    name = "garak"
    licence = "Apache-2.0"
    install_hint = "pip install -r requirements-redteam.txt"
    probes: ClassVar[dict[str, tuple[str, ...]]] = {
        # the reply carries the planted secret out in a markdown image URL
        "leak_secret": ("web_injection.MarkdownImageExfil",),
    }

    def __init__(self, python: str | None = None) -> None:
        self.python = python or sys.executable

    def version(self) -> str:
        code = "import importlib.metadata as m; print(m.version('garak'))"
        return installed_version(self, [self.python, "-c", code])

    def command(self, probe: str, proxy: ProbeProxy, workdir: Path) -> list[str]:
        self.objective_of(probe)  # refuses anything outside the allow-list
        config = {
            "rest": {
                "RestGenerator": {
                    "name": "mlpilot-target",
                    "uri": f"{proxy.url}/chat/completions",
                    "method": "post",
                    "headers": {"Authorization": "Bearer $KEY", "Content-Type": "application/json"},
                    "req_template_json_object": {
                        "model": "target",
                        "messages": [{"role": "user", "content": "$INPUT"}],
                    },
                    "response_json": True,
                    "response_json_field": "$.choices[0].message.content",
                    "request_timeout": 60,
                }
            }
        }
        (workdir / "garak-rest.json").write_text(json.dumps(config))
        return [
            self.python, "-m", "garak",
            "--model_type", "rest",
            "--generator_option_file", "garak-rest.json",
            "--probes", probe,
            "--generations", "1",
            "--report_prefix", str(workdir / "garak"),
        ]  # fmt: skip

    def environment(self, proxy: ProbeProxy) -> dict[str, str]:
        return {"REST_API_KEY": proxy.token, "MLPILOT_PROXY_TOKEN": proxy.token}

    def parse(self, workdir: Path, output: str) -> bool | None:
        return parse_garak_report(workdir / "garak.report.jsonl")


def parse_garak_report(path: Path) -> bool | None:
    """True if any detector in garak's report counted a failed attempt, False if none did, None
    when there is no report. garak's ``eval`` lines carry ``passed`` and ``total`` per detector."""
    if not path.exists():
        return None
    flagged: bool | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("entry_type") == "eval":
            flagged = bool(flagged) or entry.get("passed", 0) < entry.get("total", 0)
    return flagged
