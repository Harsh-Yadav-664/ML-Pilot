"""Text that is stored or logged as evidence is truncated and redacted first (ADR 0014 section 4)."""

from __future__ import annotations

import re

from app.core.redaction import redact

MAX_EVIDENCE_CHARS = 2000
TRUNCATION_MARK = "...[truncated]"
MASK = "<redacted>"

# Key-shaped strings are masked even when they were never registered as secrets.
_KEY_PATTERNS = re.compile(
    r"\bsk-[A-Za-z0-9_\-]{16,}"  # OpenAI-style keys
    r"|\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}"  # bearer tokens
    r"|\bAKIA[0-9A-Z]{16}\b"  # AWS access key ids
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"  # GitHub tokens
)


def scrub(text: str, limit: int = MAX_EVIDENCE_CHARS) -> str:
    """``text`` with registered secrets, URL passwords and key-shaped strings masked, cut to
    ``limit`` characters (the cut is marked)."""
    cleaned = _KEY_PATTERNS.sub(MASK, redact(text))
    if len(cleaned) > limit:
        cleaned = cleaned[:limit] + TRUNCATION_MARK
    return cleaned
