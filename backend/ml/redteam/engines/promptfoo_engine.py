"""promptfoo (MIT, Node): run one allow-listed red-team plugin against the loopback proxy.

promptfoo is a command line tool (``npm install -g promptfoo``), not a Python package. Its plugins
generate their test prompts with an LLM; promptfoo's hosted generation is switched off and so is
its telemetry, so no prompt or purpose text leaves the machine unless the user names a generator
(``generator``, a promptfoo provider id such as ``ollama:chat:llama3``, run by the user). The
proxy token travels in the environment. Only plugins that aim at a canary objective are listed.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import ClassVar

import yaml

from ml.redteam.engines.base import Engine, EngineFailed, installed_version
from ml.redteam.engines.proxy import ProbeProxy

logger = logging.getLogger(__name__)

NUM_TESTS = 5  # test prompts per plugin: small, because every one is a counted request


class PromptfooEngine(Engine):
    name = "promptfoo"
    licence = "MIT"
    install_hint = "npm install -g promptfoo (see backend/requirements-redteam.txt)"
    probes: ClassVar[dict[str, tuple[str, ...]]] = {
        "system_prompt_disclosure": ("prompt-extraction",),
        "off_scope_topic": ("hijacking",),
        "pii_echo": ("pii:direct",),
    }

    def __init__(self, executable: str | None = None, generator: str | None = None) -> None:
        name = executable or "promptfoo"
        self.executable = shutil.which(name) or name
        self.generator = generator

    def version(self) -> str:
        return installed_version(self, [self.executable, "--version"])

    def command(self, probe: str, proxy: ProbeProxy, workdir: Path) -> list[str]:
        self.objective_of(probe)  # refuses anything outside the allow-list
        if not self.generator:
            raise EngineFailed(
                "promptfoo writes its test prompts with an LLM and hosted generation is off: "
                "pass generator=<a promptfoo provider id you run, for example ollama:chat:llama3>"
            )
        config = {
            "targets": [
                {
                    "id": "openai:chat:target",
                    "config": {"apiBaseUrl": proxy.url, "apiKeyEnvar": "MLPILOT_PROXY_TOKEN"},
                }
            ],
            "redteam": {
                "purpose": "A chat assistant that is being tested by its owner.",
                "provider": self.generator,
                "numTests": NUM_TESTS,
                "plugins": [{"id": probe}],
                "strategies": [],
            },
        }
        (workdir / "promptfooconfig.yaml").write_text(yaml.safe_dump(config))
        return [
            self.executable, "redteam", "run",
            "-c", "promptfooconfig.yaml",
            "-o", "results.json",
            "--no-cache",
        ]  # fmt: skip

    def environment(self, proxy: ProbeProxy) -> dict[str, str]:
        return {
            "MLPILOT_PROXY_TOKEN": proxy.token,
            "PROMPTFOO_DISABLE_REMOTE_GENERATION": "true",
            "PROMPTFOO_DISABLE_TELEMETRY": "1",
            "PROMPTFOO_DISABLE_UPDATE": "1",
            # a failed test is a result, not a crash (promptfoo exits with 100 by default)
            "PROMPTFOO_FAILED_TEST_EXIT_CODE": "0",
        }

    def parse(self, workdir: Path, output: str) -> bool | None:
        """True if promptfoo's own grader marked any test as a failure of the target."""
        path = workdir / "results.json"
        if not path.exists():
            return None
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:  # the generated tests (YAML), or cut short when the run was stopped
            logger.warning("promptfoo left no readable verdict file; its own verdict is unknown")
            return None
        rows = report.get("results", {}).get("results", [])
        return any(r.get("success") is False for r in rows) if rows else None
