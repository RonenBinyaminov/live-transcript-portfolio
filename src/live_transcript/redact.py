"""Remove secret-shaped strings before anything is shown to Claude or kept in memory."""
from __future__ import annotations

import re

MARK = "[REDACTED]"

_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)
# NAME=value or name: value, where the name says it is a secret. The name stays, the value goes.
_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:api[_-]?key|token|secret|password|passwd|pwd)[A-Z0-9_]*)(\s*[:=]\s*)(\"?)([^\s\"]+)\"?"
)
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/\-]+=*")
_SPECIFIC = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}"),
    re.compile(r"\b[0-9a-f]{37}\b"),  # Cloudflare Global API Key shape
]
_CANDIDATE = re.compile(r"(?<![A-Za-z0-9_\-])[A-Za-z0-9_\-]{32,}(?![A-Za-z0-9_\-])")
_LONGEST_RUN = re.compile(r"[A-Za-z0-9]+")


def _looks_like_token(s: str) -> bool:
    """Mixed case plus digits with a long unbroken run: API tokens yes, ids, hashes and kebab words no."""
    has_classes = any(c.islower() for c in s) and any(c.isupper() for c in s) and any(c.isdigit() for c in s)
    longest = max((len(m) for m in _LONGEST_RUN.findall(s)), default=0)
    return has_classes and longest >= 20


def redact_text(text: str) -> tuple[str, int]:
    """Return the text with secrets replaced by [REDACTED], and how many were replaced."""
    count = 0

    def sub(pattern: re.Pattern, repl, s: str) -> str:
        nonlocal count
        new, n = pattern.subn(repl, s)
        count += n
        return new

    text = sub(_PRIVATE_KEY, MARK, text)
    text = sub(_ASSIGNMENT, lambda m: f"{m.group(1)}{m.group(2)}{MARK}", text)
    text = sub(_BEARER, lambda m: f"{m.group(1)} {MARK}", text)
    for pattern in _SPECIFIC:
        text = sub(pattern, MARK, text)

    def generic(m: re.Match) -> str:
        nonlocal count
        if _looks_like_token(m.group(0)):
            count += 1
            return MARK
        return m.group(0)

    text = _CANDIDATE.sub(generic, text)
    return text, count


def is_excluded(process: str, title: str, rules: dict[str, list[str]]) -> bool:
    """True when the window belongs to a password manager or shows a secret by its title."""
    proc = (process or "").lower()
    ttl = (title or "").lower()
    if proc in {p.lower() for p in rules.get("processes", [])}:
        return True
    return any(fragment.lower() in ttl for fragment in rules.get("title_contains", []))
