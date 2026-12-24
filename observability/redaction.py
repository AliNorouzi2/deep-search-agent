"""Redaction of secrets before anything is persisted."""
from __future__ import annotations

import re
from typing import Any, Iterable, List, Pattern

REDACTED = "[REDACTED]"

_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|apikey|secret|password|passwd|pwd|token|authorization|auth|cookie|session[_-]?id|credential)",
    re.IGNORECASE,
)

_DEFAULT_PATTERNS = [
    # Authorization headers / bearer tokens
    r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*",
    # key=value / key: value pairs for sensitive names (query strings, headers, env dumps)
    r"(?i)\b(api[_-]?key|x-api-key|apikey|access[_-]?token|refresh[_-]?token|token|secret|password|passwd|pwd)\b(\s*[:=]\s*|\"\s*:\s*\")[^\s&,;\"']+",
    # OpenAI-style keys, GitHub tokens, AWS access keys, Slack tokens, JWTs
    r"\bsk-[A-Za-z0-9_\-]{16,}",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
]


class Redactor:
    def __init__(self, extra_patterns: Iterable[str] = ()):
        self.patterns: List[Pattern] = [re.compile(p) for p in _DEFAULT_PATTERNS]
        for p in extra_patterns:
            try:
                self.patterns.append(re.compile(p))
            except re.error:
                # an invalid user pattern must never break monitoring
                continue

    def text(self, value: Any, max_chars: int | None = None) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            value = str(value)
        for pat in self.patterns:
            if pat.groups >= 2:
                value = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", value)
            else:
                value = pat.sub(REDACTED, value)
        if max_chars is not None and len(value) > max_chars:
            value = value[:max_chars] + f"... [truncated {len(value) - max_chars} chars]"
        return value

    def mapping(self, data: Any, depth: int = 0) -> Any:
        """Recursively redact dict/list structures (by key name and by value)."""
        if depth > 6:
            return "[depth limit]"
        if isinstance(data, dict):
            out = {}
            for k, v in data.items():
                if isinstance(k, str) and _SENSITIVE_KEY.search(k):
                    out[k] = REDACTED
                else:
                    out[k] = self.mapping(v, depth + 1)
            return out
        if isinstance(data, (list, tuple)):
            return [self.mapping(v, depth + 1) for v in data]
        if isinstance(data, str):
            return self.text(data, max_chars=500)
        if isinstance(data, (int, float, bool)) or data is None:
            return data
        return self.text(repr(data), max_chars=200)
