"""Agent instrumentation.

Existing agents are instrumented by wrapping their methods at start-up
(`instrument_agents()`), so no business logic is rewritten. New agents can
use the `@monitored_agent` / `@monitored_tool` decorators directly.

Only *metadata* about arguments and results is recorded (types, lengths,
counts, a few allow-listed scalar parameters) - never document text,
prompts or user questions.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .schemas import SpanKind

logger = logging.getLogger("observability.agents")

_SAFE_STR_PARAMS = {"source", "mode", "model", "provider", "lang", "from_code", "to_code"}
_INSTRUMENTED_ATTR = "__obs_instrumented__"


def _describe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return f"str[{len(value)}]"
    if isinstance(value, (list, tuple, set)):
        return f"{type(value).__name__}[{len(value)}]"
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    return type(value).__name__


def summarize_call(fn: Callable, args: tuple, kwargs: dict) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        for name, value in bound.arguments.items():
            if name in ("self", "cls"):
                continue
            if isinstance(value, str) and name in _SAFE_STR_PARAMS and len(value) <= 64:
                attrs[f"arg.{name}"] = value
            else:
                attrs[f"arg.{name}"] = _describe(value)
    except Exception:
        pass
    return attrs


def summarize_result(result: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"result": _describe(result)}
    if isinstance(result, (list, tuple)):
        out["result_count"] = len(result)
        # analyses / downloads report per-item errors instead of raising
        errs = sum(1 for r in result if isinstance(r, dict) and r.get("error"))
        if errs:
            out["result_item_errors"] = errs
    elif isinstance(result, dict) and isinstance(result.get("mode"), str):
        out["result_mode"] = result["mode"]
    return out


def _wrap(fn: Callable, kind: str, agent_name: Optional[str], operation: str, span_name: Optional[str]) -> Callable:
    from .manager import get_observability, SpanContext

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        obs = get_observability()
        if not obs.enabled:
            return fn(*args, **kwargs)
        try:
            attrs = summarize_call(fn, args, kwargs)
        except Exception:
            attrs = {}
        name = span_name or (f"{agent_name}.{operation}" if agent_name else operation)
        ctx = SpanContext(obs, name, kind, agent_name if kind == SpanKind.AGENT else None, operation, attrs)
        with ctx as span:
            result = fn(*args, **kwargs)
            try:
                for k, v in summarize_result(result).items():
                    span.set_attribute(k, v)
            except Exception:
                pass
            return result

    setattr(wrapper, _INSTRUMENTED_ATTR, True)
    return wrapper


def monitored_agent(agent_name: str, operation: Optional[str] = None) -> Callable:
    """Decorator for new agent methods/functions."""
    def deco(fn):
        return _wrap(fn, SpanKind.AGENT, agent_name, operation or fn.__name__, None)
    return deco


def monitored_tool(name: str) -> Callable:
    def deco(fn):
        return _wrap(fn, SpanKind.TOOL, None, name, name)
    return deco


def monitored_operation(name: str) -> Callable:
    def deco(fn):
        return _wrap(fn, SpanKind.OPERATION, None, name, name)
    return deco


@dataclass(frozen=True)
class Target:
    module: str
    cls: str
    method: str
    kind: str
    agent_name: Optional[str] = None
    operation: Optional[str] = None
    span_name: Optional[str] = None


# The real execution paths of this repository (see app.py).
DEFAULT_TARGETS: List[Target] = [
    # --- research workflow: planning & retrieval
    Target("agents.Planner", "Planner", "select_source", SpanKind.AGENT, "Planner"),
    Target("agents.key_word", "KeywordExtractor", "extract_keywords", SpanKind.AGENT, "KeywordExtractor"),
    Target("agents.key_word", "KeywordExtractor", "filter_relevant_papers", SpanKind.AGENT, "RelevanceFilter"),
    Target("agents.Document_collector", "DocumentCollector", "search_by_keywords", SpanKind.AGENT, "DocumentCollector", "search_papers"),
    Target("agents.Document_collector", "DocumentCollector", "download_papers", SpanKind.AGENT, "DocumentCollector", "download_pdfs"),
    Target("agents.Document_collector", "DocumentCollector", "search_by_source", SpanKind.OPERATION, operation="search_by_source"),
    Target("agents.Document_collector", "DocumentCollector", "search_arxiv", SpanKind.TOOL, operation="arxiv.search", span_name="arxiv.search"),
    Target("agents.Document_collector", "DocumentCollector", "search_semantic_scholar", SpanKind.TOOL, operation="semantic_scholar.search", span_name="semantic_scholar.search"),
    Target("agents.Document_collector", "DocumentCollector", "search_pubmed", SpanKind.TOOL, operation="pubmed.search", span_name="pubmed.search"),
    # --- paper analysis
    Target("agents.User_docs", "UserDocs", "analyze_pdfs", SpanKind.AGENT, "PaperAnalyzer"),
    Target("agents.User_docs", "UserDocs", "_analyze_single_pdf", SpanKind.OPERATION, operation="analyze_pdf"),
    Target("agents.User_docs", "UserDocs", "_extract_text_from_pdf", SpanKind.TOOL, operation="pdf.extract_text", span_name="pdf.extract_text"),
    Target("agents.User_docs", "UserDocs", "_extract_document", SpanKind.TOOL, operation="document_intelligence.extract", span_name="document_intelligence.extract"),
    Target("agents.Document_collector", "DocumentCollector", "process_documents", SpanKind.AGENT, "DocumentCollector", "process_documents"),
    Target("agents.File_analyser", "Docs", "process", SpanKind.AGENT, "FileAnalyser", "summarize_documents"),
    Target("agents.File_analyser", "Docs", "summarize_document", SpanKind.OPERATION, operation="summarize_document"),
    Target("agents.File_analyser", "Docs", "synthesize", SpanKind.AGENT, "FileAnalyser"),
    Target("agents.File_analyser", "Docs", "generate_title", SpanKind.AGENT, "TitleGenerator"),
    # --- writing & conversation
    Target("agents.Output_design", "OutputDesigner", "generate_article", SpanKind.AGENT, "OutputDesigner"),
    Target("agents.text_input", "IntentClassifier", "classify_intent", SpanKind.AGENT, "IntentClassifier"),
    Target("agents.AI_ask", "AIAsk", "respond", SpanKind.AGENT, "AIAsk"),
    # --- post-processing tools
    Target("agents.translator", "Translator", "translate_to_persian", SpanKind.AGENT, "Translator"),
    Target("agents.upload_manager", "UploadManager", "archive", SpanKind.TOOL, operation="files.archive", span_name="files.archive"),
    Target("gtts", "gTTS", "write_to_fp", SpanKind.TOOL, operation="gtts.synthesize", span_name="gtts.synthesize"),
]


def instrument_class_method(cls: Any, method: str, kind: str, agent_name: Optional[str] = None,
                            operation: Optional[str] = None, span_name: Optional[str] = None) -> bool:
    original = cls.__dict__.get(method)
    if original is None or getattr(original, _INSTRUMENTED_ATTR, False):
        return False
    if isinstance(original, (staticmethod, classmethod)):
        return False
    setattr(cls, method, _wrap(original, kind, agent_name, operation or method, span_name))
    return True


def instrument_agents(targets: Optional[List[Target]] = None) -> Dict[str, List[str]]:
    """Wrap every target method. Missing optional modules (e.g. argostranslate
    not installed) are skipped. Idempotent."""
    report: Dict[str, List[str]] = {"instrumented": [], "already": [], "skipped": []}
    for t in targets or DEFAULT_TARGETS:
        label = f"{t.module}.{t.cls}.{t.method}"
        try:
            mod = importlib.import_module(t.module)
            cls = getattr(mod, t.cls)
            if getattr(cls.__dict__.get(t.method), _INSTRUMENTED_ATTR, False):
                report["already"].append(label)
            elif instrument_class_method(cls, t.method, t.kind, t.agent_name, t.operation, t.span_name):
                report["instrumented"].append(label)
            else:
                report["skipped"].append(label)
        except Exception as e:
            report["skipped"].append(f"{label} ({type(e).__name__})")
    if report["skipped"]:
        logger.info("observability: skipped instrumentation for %s", report["skipped"])
    return report
