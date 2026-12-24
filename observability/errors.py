"""Error classification, fingerprinting (grouping) and safe stack capture."""
from __future__ import annotations

import hashlib
import os
import re
import traceback
from typing import Optional, Tuple

from .redaction import Redactor
from .schemas import Status

_TIMEOUT_NAMES = ("timeout", "timedout", "timed_out")
_CANCEL_NAMES = ("cancel",)


def classify_exception(exc: BaseException) -> str:
    """Map an exception to an execution status."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
        return Status.CANCELLED
    for cls in type(exc).__mro__:
        lname = cls.__name__.lower()
        if any(t in lname for t in _TIMEOUT_NAMES):
            return Status.TIMED_OUT
        if any(c in lname for c in _CANCEL_NAMES):
            return Status.CANCELLED
    if isinstance(exc, TimeoutError):
        return Status.TIMED_OUT
    return Status.FAILED


def qualified_type(exc: BaseException) -> str:
    t = type(exc)
    mod = t.__module__
    return t.__name__ if mod in ("builtins", "__main__") else f"{mod}.{t.__name__}"


_NORMALIZERS = [
    (re.compile(r"https?://\S+"), "<url>"),
    (re.compile(r"[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}"), "<uuid>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<hex>"),
    (re.compile(r"([A-Za-z]:)?[\\/][^\s'\"]+"), "<path>"),
    (re.compile(r"'[^']*'|\"[^\"]*\""), "<str>"),
    (re.compile(r"\d+(\.\d+)?"), "<n>"),
]


def normalize_message(message: str) -> str:
    out = message or ""
    for pat, repl in _NORMALIZERS:
        out = pat.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()[:300]


def _top_project_frame(exc: BaseException) -> str:
    tb = exc.__traceback__
    frames = traceback.extract_tb(tb) if tb else []
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chosen = None
    for fr in frames:
        path = os.path.abspath(fr.filename)
        if path.startswith(project_root) and f"{os.sep}observability{os.sep}" not in path:
            chosen = fr  # deepest frame inside the project
    if chosen is None and frames:
        chosen = frames[-1]
    if chosen is None:
        return ""
    return f"{os.path.basename(chosen.filename)}:{chosen.name}"


def fingerprint(exc: BaseException, agent_name: Optional[str], operation: Optional[str]) -> str:
    key = "|".join([
        qualified_type(exc), agent_name or "", operation or "",
        normalize_message(str(exc)), _top_project_frame(exc),
    ])
    return hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:16]


def safe_stack(exc: BaseException, redactor: Redactor, max_chars: int) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    text = redactor.text(text)
    if len(text) > max_chars:  # keep the end, where the failing frame is
        text = "... [truncated]\n" + text[-max_chars:]
    return text


def safe_message(exc: BaseException, redactor: Redactor, max_chars: int = 1000) -> str:
    return redactor.text(str(exc), max_chars=max_chars)
