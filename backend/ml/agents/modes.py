"""One setting for how much the agent does alone (#202): a project's mode, or a run's override.

* ``auto``: proposals and safe fixes that pass the rule are applied.
* ``guided``: each one waits for a person; no answer in time means it is not applied.
* ``manual``: each one is tested and reported, and nothing is applied.
"""

from __future__ import annotations

from typing import Literal

Mode = Literal["auto", "guided", "manual"]
DEFAULT_MODE: Mode = "auto"
ApprovalMode = Literal["auto", "confirm_task", "approve_each_feature", "suggest_only"]
APPROVAL: dict[Mode, ApprovalMode] = {
    "auto": "auto",
    "guided": "approve_each_feature",
    "manual": "suggest_only",
}
