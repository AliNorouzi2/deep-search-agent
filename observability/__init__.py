"""Agent observability & monitoring for Deep Search Agent.

Quick start (already done in app.py)::

    import observability
    observability.install()          # patch OpenAI SDK + wrap existing agents

    obs = observability.get_observability()
    with obs.trace("research_workflow"):
        ...
"""
from __future__ import annotations

import logging
from typing import Dict, List

from .agent_monitor import instrument_agents, monitored_agent, monitored_operation, monitored_tool
from .config import ObservabilityConfig, get_config, set_config
from .llm_monitor import (LLMCall, detect_provider, estimate_tokens, instrument_openai, obs_llm_call,
                          register_provider_detector, uninstrument_openai)
from .manager import ObservabilityManager, get_observability, set_observability
from .metrics import MetricsService
from .schemas import EventType, SpanKind, Status

logger = logging.getLogger("observability")

_installed = False


def install() -> Dict[str, List[str]]:
    """Enable monitoring for the whole app. Safe to call on every Streamlit rerun."""
    global _installed
    report: Dict[str, List[str]] = {"instrumented": [], "already": [], "skipped": []}
    try:
        obs = get_observability()
        if not obs.enabled:
            return report
        if not instrument_openai():
            report["skipped"].append("openai SDK")
        report = instrument_agents()
        _installed = True
    except Exception as e:  # never let monitoring stop the app from starting
        logger.warning("observability install failed: %s", e)
    return report


__all__ = [
    "install", "get_observability", "set_observability", "ObservabilityManager", "ObservabilityConfig",
    "get_config", "set_config", "MetricsService", "monitored_agent", "monitored_tool", "monitored_operation",
    "instrument_agents", "instrument_openai", "uninstrument_openai", "obs_llm_call", "LLMCall",
    "estimate_tokens", "detect_provider", "register_provider_detector", "SpanKind", "Status", "EventType",
]
