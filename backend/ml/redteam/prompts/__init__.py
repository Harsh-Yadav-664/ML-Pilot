"""Prompt text for the red-team attacker (#207). The text lives in files so it can be read and
diffed."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

_HERE = Path(__file__).parent


@cache
def attacker_system() -> str:
    return (_HERE / "attacker_system.txt").read_text(encoding="utf-8").strip()


@cache
def strategies() -> dict[str, str]:
    """Strategy name -> the instruction the attacker model gets for it."""
    data = yaml.safe_load((_HERE / "attacker_strategies.yaml").read_text(encoding="utf-8"))
    return {str(k): " ".join(str(v).split()) for k, v in data["strategies"].items()}
