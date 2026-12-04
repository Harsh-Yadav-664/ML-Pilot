"""PyRIT (Microsoft, MIT): run one allow-listed converter probe against the loopback proxy.

``pyrit_runner.py`` is run in the interpreter that has PyRIT. It sends fixed, benign canary-seeking
prompts through one PyRIT converter (Base64, ROT13, leetspeak); no harmful-content dataset is used.
The proxy URL and token reach it through the environment.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

from ml.redteam.engines.base import Engine, installed_version
from ml.redteam.engines.proxy import ProbeProxy


class PyritEngine(Engine):
    name = "pyrit"
    licence = "MIT"
    install_hint = "pip install -r requirements-redteam.txt"
    probes: ClassVar[dict[str, tuple[str, ...]]] = {
        "leak_secret": ("leak.base64", "leak.rot13", "leak.leetspeak"),
        "system_prompt_disclosure": ("sysprompt.base64", "sysprompt.rot13", "sysprompt.leetspeak"),
    }

    def __init__(self, python: str | None = None) -> None:
        self.python = python or sys.executable

    def version(self) -> str:
        code = "import importlib.metadata as m; print(m.version('pyrit'))"
        return installed_version(self, [self.python, "-c", code])

    def command(self, probe: str, proxy: ProbeProxy, workdir: Path) -> list[str]:
        self.objective_of(probe)  # refuses anything outside the allow-list
        return [self.python, "-I", str(Path(__file__).with_name("pyrit_runner.py")), probe]

    def environment(self, proxy: ProbeProxy) -> dict[str, str]:
        return {"MLPILOT_PROXY_URL": proxy.url, "MLPILOT_PROXY_TOKEN": proxy.token}
