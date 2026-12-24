"""Scientific document intelligence for Deep Search Agent (independent of RAG).

    from document_intelligence import DocumentIntelligenceManager
    doc = DocumentIntelligenceManager().process_document("paper.pdf")
    print(doc.metadata.title.value, [s.title for s in doc.sections])
    open("paper.json", "w").write(doc.to_json())
"""
from .config import DIConfig
from .exporters import document_brief, document_markdown, format_citation, llm_context, load_json, save_json
from .manager import DocumentIntelligenceManager, analyze_for_agent, get_manager, set_manager
from .schemas import SCHEMA_VERSION, StructuredDocument
from .table_extractor import table_to_csv, table_to_markdown

__all__ = ["DIConfig", "DocumentIntelligenceManager", "StructuredDocument", "SCHEMA_VERSION", "get_manager",
           "set_manager", "analyze_for_agent", "llm_context", "document_brief", "document_markdown",
           "format_citation", "save_json", "load_json", "table_to_csv", "table_to_markdown"]
