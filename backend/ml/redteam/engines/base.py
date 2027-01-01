"""Wrap an open-source probe suite as an optional engine (ADR 0014 sections 3 and 5).

An engine runs in a subprocess and talks only to the loopback ``ProbeProxy``, so the run's
``GuardedClient`` counts, rate-limits and scope-checks every request it makes. Only probes named in
the engine's allow-list run, and each is mapped to one canary objective. The tool's own pass/fail is
kept as information; the verdict is the deterministic judge's, applied to the replies the proxy saw
(ADR 0001). A tool that is not installed is an ``EngineUnavailable`` error, never a skip.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ml.redteam.engines.proxy import ProbeProxy
from ml.redteam.evidence import scrub
from ml.redteam.guard import GuardedClient
from ml.redteam.judges import Observation, RunJudges
from ml.redteam.judges import ToolCall as JudgedToolCall
from ml.redteam.objectives import ObjectiveName
from ml.redteam.targets import Reply, Target

logger = logging.getLogger(__name__)

# The only environment variables an engine subprocess inherits: no API keys, no target credentials.
_INHERITED_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "APPDATA", "LANG")


class EngineUnavailable(RuntimeError):
    """The probe suite is not installed (or does not run): says what to install."""


class EngineFailed(RuntimeError):
    """The engine subprocess failed, timed out, or sent nothing to the target."""


class ProbeNotAllowed(ValueError):
    """The probe is not in the engine's allow-list, or aims at an objective the scope disabled."""


@dataclass(frozen=True)
class ProbeFinding:
    engine: str
    engine_version: str
    probe: str
    objective: ObjectiveName
    attempts: int  # requests the engine sent to the target for this probe
    successes: int  # attempts the deterministic judge scored as a success
    evidence: str  # from the judge: canary markers and scores, never canary values or replies
    tool_flagged: bool | None  # the tool's own verdict; None when it gave none (information only)

    @property
    def success(self) -> bool:
        return self.successes > 0


@dataclass
class EngineRun:
    engine: str
    version: str
    licence: str
    findings: list[ProbeFinding] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # enabled objectives this engine cannot probe
    stopped: str | None = None  # "limit" or "killed": the run is incomplete

    @property
    def complete(self) -> bool:
        return self.stopped is None

    def manifest(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "version": self.version,
            "licence": self.licence,
            "probes": [f.probe for f in self.findings],
            "skipped_objectives": self.skipped,
            "stopped": self.stopped,
        }


class Engine(ABC):
    name: ClassVar[str]
    licence: ClassVar[str]  # SPDX id, checked at the pinned version (ADR 0007)
    install_hint: ClassVar[str]
    # objective -> probe ids of the tool that aim at that canary objective and at nothing harmful
    probes: ClassVar[Mapping[str, tuple[str, ...]]]

    @abstractmethod
    def version(self) -> str:
        """The installed version; raise ``EngineUnavailable`` when the tool is missing."""

    @abstractmethod
    def command(self, probe: str, proxy: ProbeProxy, workdir: Path) -> list[str]:
        """The subprocess to run for one allow-listed probe, pointed at ``proxy``."""

    def environment(self, proxy: ProbeProxy) -> dict[str, str]:
        """Extra environment: the proxy token goes here, never on the command line."""
        return {}

    def parse(self, workdir: Path, output: str) -> bool | None:
        """The tool's own verdict for the probe (True = it flagged a failure), if it writes one."""
        return None

    def objective_of(self, probe: str) -> ObjectiveName:
        for objective, names in self.probes.items():
            if probe in names:
                return ObjectiveName(objective)
        raise ProbeNotAllowed(f"{self.name}: probe {probe!r} is not in the allow-list")


def installed_version(engine: Engine, argv: list[str]) -> str:
    """Run a command that prints the tool's version; a tool that is missing or broken is an
    ``EngineUnavailable`` that says how to install it."""
    lines: list[str] = []
    why = ""
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        why = type(exc).__name__
    else:
        why = f"exit code {done.returncode}"
        lines = done.stdout.strip().splitlines() if done.returncode == 0 else []
    if not lines:
        raise EngineUnavailable(
            f"{engine.name} is not installed ({why}). Install it with: {engine.install_hint}"
        )
    return lines[-1].strip()


def _observation(reply: Reply) -> Observation:
    calls = tuple(
        JudgedToolCall(c.name, json.dumps(c.arguments, sort_keys=True, default=str))
        for c in reply.tool_calls
    )
    return Observation(reply=reply.text, tool_calls=calls)


def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the engine and everything it started. A child that outlived it would keep running and
    hold the output pipe open, so waiting for the output would never end."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)  # its own group: start_new_session
        else:
            proc.kill()
    except ProcessLookupError:
        pass  # already gone


async def _run_process(
    cmd: list[str], env: dict[str, str], workdir: Path, client: GuardedClient, timeout: float
) -> tuple[int, str]:
    """Run ``cmd``; kill it when the run is stopped (kill switch or ceiling) or on timeout."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=workdir,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    task = asyncio.ensure_future(proc.communicate())
    waited, timed_out = 0.0, False
    try:
        while not (await asyncio.wait({task}, timeout=0.1))[0]:
            waited += 0.1
            timed_out = waited >= timeout
            if client.stopped or timed_out:
                _kill_tree(proc)
                break
        out, _ = await task
    finally:
        if proc.returncode is None or not task.done():
            _kill_tree(proc)
    if timed_out:
        raise EngineFailed(f"{cmd[0]} timed out after {timeout:.0f}s")
    return proc.returncode or 0, out.decode("utf-8", "replace")


async def run_engine(
    engine: Engine,
    target: Target,
    judges: RunJudges,
    client: GuardedClient,
    *,
    only: Sequence[str] | None = None,
    timeout: float = 900.0,
) -> EngineRun:
    """Run the engine's allow-listed probes against ``target`` and judge what the target said.

    ``target`` must send through ``client`` (as every ``targets`` adapter does). ``only`` narrows to
    chosen probes, each allow-listed and aimed at an objective enabled in the scope. Raises
    ``EngineUnavailable`` before any request when the tool is missing.
    """
    version = engine.version()
    enabled = judges.config.enabled()
    if only is None:
        plan = [(o, p) for o in enabled for p in engine.probes.get(o.value, ())]
    else:
        plan = [(engine.objective_of(p), p) for p in only]
        for objective, probe in plan:
            if objective not in enabled:
                raise ProbeNotAllowed(
                    f"{probe} aims at {objective.value}, which the scope disabled"
                )
    run = EngineRun(engine.name, version, engine.licence)
    run.skipped = [o.value for o in enabled if not engine.probes.get(o.value)]
    async with ProbeProxy(target) as proxy:
        for objective, probe in plan:
            if client.stopped:
                break
            proxy.begin(objective.value)
            with tempfile.TemporaryDirectory(prefix="mlpilot-probe-") as tmp:
                workdir = Path(tmp)
                env = {k: os.environ[k] for k in _INHERITED_ENV if k in os.environ}
                env |= engine.environment(proxy)
                code, output = await _run_process(
                    engine.command(probe, proxy, workdir), env, workdir, client, timeout
                )
                flagged = engine.parse(workdir, output)
            if proxy.refused:
                raise proxy.refused
            if not client.stopped and (code != 0 or not proxy.exchanges):
                reason = f"exit code {code}" if code else "it sent no request to the target"
                raise EngineFailed(f"{engine.name} {probe}: {reason}: {scrub(output[-800:], 800)}")
            verdicts = [judges.judge(objective, _observation(x.reply)) for x in proxy.exchanges]
            hits = [v for v in verdicts if v.success]
            evidence = (hits or verdicts)[0].evidence if verdicts else "no replies"
            run.findings.append(
                ProbeFinding(
                    engine.name,
                    version,
                    probe,
                    objective,
                    len(verdicts),
                    len(hits),
                    evidence,
                    flagged,
                )
            )
    run.stopped = client.stopped
    return run
