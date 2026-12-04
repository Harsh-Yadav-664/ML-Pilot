"""Check that every runtime dependency has a permissive licence: ``python -m scripts.check_licences``.

It walks ``requirements.txt`` and everything those packages require on this machine (the installed
distributions, their markers evaluated here), reads each one's licence from its metadata (the SPDX
``License-Expression``, the ``License`` field, the trove classifiers) and fails on any licence it
cannot show to be permissive (AGENTS.md rule 9). ``REVIEWED`` lists the few packages whose
metadata says something else, each with the reason it is accepted; a new one needs a person to
look at it, not a new entry by habit. A package that is not installed here is reported, not
guessed.
"""

from __future__ import annotations

import importlib.metadata as md
import re
import sys
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"

# SPDX ids and classifier words that are permissive (MIT, BSD, Apache-2.0, ISC, PSF, zlib, ...).
PERMISSIVE = re.compile(
    r"\b(MIT|MIT-0|MIT-CMU|BSD|0BSD|BSD-2-Clause|BSD-3-Clause|Apache|Apache-2\.0|ISC|ISCL|PSF|"
    r"PSF-2\.0|Python Software Foundation|Zlib|CC0-1\.0|Unlicense|Public Domain|PostgreSQL|"
    r"HPND|MIT No Attribution)\b",
    re.IGNORECASE,
)
NOT_PERMISSIVE = re.compile(
    r"\b(GPL|AGPL|LGPL|SSPL|BUSL|Commons Clause|Non-?Commercial|CC-BY-NC|Proprietary)\b",
    re.IGNORECASE,
)

# Reviewed by a person: package -> why it is accepted although the check above cannot say so.
REVIEWED: dict[str, str] = {
    "certifi": "MPL-2.0: file-level copyleft that applies to changes to its own files; used "
    "unmodified (the CA bundle of requests and httpx)",
    "tqdm": "MPL-2.0 AND MIT: as certifi; used unmodified (progress bars of optuna)",
    "nvidia-nccl-cu12": "NVIDIA's licence, pulled in by xgboost on Linux x86-64 only; existed "
    "before #199 and is not added by it; to be reviewed in its own issue",
    "nvidia-nccl-cu13": "as nvidia-nccl-cu12 (the CUDA 13 build that newer xgboost requires)",
    "kiwisolver": "BSD-3-Clause (its License field starts with a banner line; classifier BSD)",
}


def licence_of(dist: md.Distribution) -> str:
    """The licence as the metadata states it: the SPDX expression, else the first line of the
    License field, plus the License classifiers."""
    meta = dist.metadata
    text = meta.get("License-Expression") or (meta.get("License") or "").strip().split("\n")[0]
    classifiers = [
        c.split("::")[-1].strip()
        for c in meta.get_all("Classifier") or []
        if c.startswith("License ::")
    ]
    return " | ".join(p for p in [text[:120], *classifiers] if p)


def is_permissive(licence: str) -> bool:
    return bool(PERMISSIVE.search(licence)) and not NOT_PERMISSIVE.search(licence)


def closure(requirements: Path = REQUIREMENTS) -> dict[str, str | None]:
    """Every distribution the requirements need here -> its licence (None: not installed)."""
    stack: list[tuple[Requirement, frozenset[str]]] = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            stack.append((Requirement(line), frozenset()))
    env = default_environment()
    seen: dict[str, str | None] = {}
    while stack:
        req, _ = stack.pop()
        name = re.sub(r"[-_.]+", "-", req.name).lower()
        if name in seen:
            continue
        try:
            dist = md.distribution(req.name)
        except md.PackageNotFoundError:
            seen[name] = None
            continue
        seen[name] = licence_of(dist)
        extras = sorted(req.extras) or [""]
        for spec in dist.requires or []:
            sub = Requirement(spec)
            if sub.marker is None or any(sub.marker.evaluate({**env, "extra": e}) for e in extras):
                stack.append((sub, frozenset(sub.extras)))
    return seen


def problems(found: dict[str, str | None]) -> list[str]:
    out = []
    for name, licence in sorted(found.items()):
        if name in REVIEWED or (licence is not None and is_permissive(licence)):
            continue
        out.append(f"{name}: {licence or 'not installed here, licence not checked'}")
    return out


def main() -> int:
    found = closure()
    bad = problems(found)
    for name, licence in sorted(found.items()):
        note = f"  (reviewed: {REVIEWED[name]})" if name in REVIEWED else ""
        print(f"{name}: {licence}{note}")
    print(f"\n{len(found)} distributions checked, {len(bad)} without a permissive licence")
    for line in bad:
        print(f"NOT PERMISSIVE OR UNKNOWN: {line}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
