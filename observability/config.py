"""Runtime configuration for the observability layer.

Every setting can be overridden with an environment variable (or a `.env`
entry, since the app already calls `load_dotenv()`), so monitoring can be
tuned without touching code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class ObservabilityConfig:
    # Master switch. When False every API becomes a cheap no-op.
    enabled: bool = True
    # SQLite database file (created on first use).
    db_path: str = "monitoring/observability.db"
    # Raw rows (spans, llm calls, events, errors) older than this are deleted.
    # Hourly aggregates in `metrics_hourly` are kept for `rollup_retention_days`.
    retention_days: int = 30
    rollup_retention_days: int = 365
    # Run retention cleanup at most this often (seconds), from the writer thread.
    cleanup_interval_s: int = 6 * 3600
    # Background writer batching.
    flush_interval_s: float = 0.5
    batch_size: int = 200
    queue_max_size: int = 10_000
    # Prompts / responses are NOT stored unless explicitly enabled.
    store_payloads: bool = False
    payload_max_chars: int = 2_000
    # Character-based token estimation, used only when the provider returns
    # no usage. Always flagged as estimated. Off by default.
    estimate_tokens: bool = False
    chars_per_token: float = 4.0
    # Extra regexes (comma separated) whose matches are redacted.
    extra_redact_patterns: List[str] = field(default_factory=list)
    # Max characters kept from a stack trace.
    max_stack_chars: int = 8_000
    # Optional per-1K-token prices for cost estimation: {"provider/model": (in, out)}
    # Local providers (Ollama) cost 0 by default.
    prices_per_1k: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "ObservabilityConfig":
        extra = os.getenv("OBS_REDACT_PATTERNS", "")
        return cls(
            enabled=_env_bool("OBS_ENABLED", True),
            db_path=os.getenv("OBS_DB_PATH", "monitoring/observability.db"),
            retention_days=_env_int("OBS_RETENTION_DAYS", 30),
            rollup_retention_days=_env_int("OBS_ROLLUP_RETENTION_DAYS", 365),
            cleanup_interval_s=_env_int("OBS_CLEANUP_INTERVAL_S", 6 * 3600),
            flush_interval_s=_env_float("OBS_FLUSH_INTERVAL_S", 0.5),
            batch_size=_env_int("OBS_BATCH_SIZE", 200),
            queue_max_size=_env_int("OBS_QUEUE_MAX_SIZE", 10_000),
            store_payloads=_env_bool("OBS_STORE_PAYLOADS", False),
            payload_max_chars=_env_int("OBS_PAYLOAD_MAX_CHARS", 2_000),
            estimate_tokens=_env_bool("OBS_ESTIMATE_TOKENS", False),
            chars_per_token=_env_float("OBS_CHARS_PER_TOKEN", 4.0),
            extra_redact_patterns=[p for p in (s.strip() for s in extra.split(",")) if p],
            max_stack_chars=_env_int("OBS_MAX_STACK_CHARS", 8_000),
        )


_config: Optional[ObservabilityConfig] = None


def get_config() -> ObservabilityConfig:
    global _config
    if _config is None:
        _config = ObservabilityConfig.from_env()
    return _config


def set_config(config: ObservabilityConfig) -> None:
    global _config
    _config = config
