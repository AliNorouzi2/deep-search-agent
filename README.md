<div align="center">

# 🤖 AI Agent Deep Search

### A multi-agent research assistant that turns one question into a fully-written, source-backed research article — powered entirely by local LLMs.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.63-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Offline Translation](https://img.shields.io/badge/Translation-Offline%20(Argos)-4CAF50?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

![Lines of Code](https://img.shields.io/badge/Lines%20of%20Code-2%2C400%2B-informational?style=flat-square)
![Agents](https://img.shields.io/badge/AI%20Agents-11-informational?style=flat-square)
![Data Sources](https://img.shields.io/badge/Data%20Sources-arXiv%20%7C%20Semantic%20Scholar%20%7C%20PubMed-informational?style=flat-square)

</div>



## 💡 Why This Exists

Reading, filtering, and synthesizing academic papers is slow. **AI Agent Deep Search** automates the whole pipeline — from *"what should I read?"* to *"here's a fully-written article, with sources, that answers your question."*

It's built as a small **society of specialized agents** rather than one giant prompt: each agent does exactly one job well, hands its output to the next, and the whole thing is orchestrated by a Streamlit chat interface that feels like talking to a research partner — not filling out a form.

---

## ✨ What It Does

Given a single question (in **any language**), the system will:

1. 🧭 **Route** the topic to the best academic source (arXiv for CS/AI/Math, PubMed for medicine, Semantic Scholar for everything else)
2. 🔑 **Translate & extract** clean English search keywords
3. 🌐 **Search, filter, and download** real, verified PDFs (not broken HTML redirects)
4. 📄 **Analyze** every document — yours and the ones it found — chapter by chapter
5. ✍️ **Write** a complete article: Introduction → Body → Conclusion → References
6. 💬 **Keep talking** — ask it to go deeper, simplify, or challenge a follow-up like a real conversation
7. 🔊 **Read it aloud**, or 🌍 **translate it to Persian**, fully offline, on demand

All of this is saved to a **persistent history** that survives page refreshes.

---

## 🏗️ Architecture

```mermaid
graph TD
    U[👤 User Question] --> IC[🧠 Intent Classifier]
    IC -->|New Topic| PL[🧭 Planner]
    IC -->|Follow-up| AA[💬 AI Ask Agent]

    PL --> KW[🔑 Keyword Extractor]
    KW --> DC[🌐 Document Collector]
    DC -->|arXiv| SRC1[(arXiv API)]
    DC -->|Semantic Scholar| SRC2[(Semantic Scholar)]
    DC -->|PubMed| SRC3[(PubMed / NCBI)]

    DC --> FILTER[🎯 Relevance Filter]
    FILTER --> DL[⬇️ PDF Downloader]

    UP[📎 User-Uploaded PDFs] --> UD[📄 Document Analyzer]
    DL --> UD

    UD --> FA[📝 File Analyser<br/>per-document summaries]
    FA --> OD[✍️ Output Designer<br/>Intro / Body / Conclusion]
    OD --> ART[📰 Final Article]

    AA --> ART

    ART --> TTS[🔊 Text-to-Speech]
    ART --> TR[🌍 Persian Translator]
    ART --> HIST[💾 History Store<br/>browser local storage]

    style U fill:#FF4B4B,color:#fff
    style ART fill:#4CAF50,color:#fff
    style HIST fill:#2196F3,color:#fff
```

---

## 🔄 How a Request Flows Through the System

The system doesn't blindly restart research on every message — it first decides whether you're **continuing** a conversation or **starting** a new one:

```mermaid
sequenceDiagram
    participant User
    participant App as Streamlit App
    participant IC as Intent Classifier
    participant Pipeline as Research Pipeline
    participant AI_Ask as AI Ask Agent

    User->>App: "AI in healthcare"
    App->>IC: classify(new message, no history)
    IC-->>App: new_analysis
    App->>Pipeline: Plan → Search → Analyze → Write
    Pipeline-->>App: Full article + sources
    App-->>User: Article + suggested follow-up

    User->>App: "explain more"
    App->>IC: classify(new message, previous topic)
    IC-->>App: follow_up
    App->>AI_Ask: respond using EXISTING context
    AI_Ask-->>App: Answer or revised article
    App-->>User: Answer (no new search, no re-download)
```

This routing is why a two-word reply like *"explain more"* doesn't trigger a brand-new, expensive research cycle.

---

## 🧩 Tech Stack

| Layer | Technology |
|---|---|
| **UI / Frontend** | [Streamlit](https://streamlit.io/) — custom CSS + injected JS for a fixed chat bar, floating panels, and auto-scroll |
| **LLM Runtime** | [Ollama](https://ollama.com/), fully local (`llama3.2`, `qwen2.5`, etc.) via the OpenAI-compatible SDK |
| **Academic Search** | arXiv API · Semantic Scholar Graph API · PubMed (NCBI E-utilities) |
| **PDF Parsing** | `pypdf` |
| **Translation (EN → FA)** | [Argos Translate](https://www.argosopentech.com/) — 100% offline, no API calls |
| **Text-to-Speech** | `gTTS` |
| **Markdown / RTL Rendering** | `markdown` + custom right-to-left CSS |
| **Persistence** | `streamlit-local-storage` — chat history lives in the browser |
| **Config** | `python-dotenv` |

---

## 📊 Project Stats

| Metric | Value |
|---|---|
| 🗓️ Development time | 9 days |
| 🧵 Lines of code | **2,400+** (Python + CSS) |
| 🤖 Specialized agents | **11** |
| 🔁 Local test/debug runs | **1,700+** |
| 🌐 Academic sources integrated | 3 (arXiv, Semantic Scholar, PubMed) |
| 🗣️ Languages supported (input) | Any — auto-translated to English for search |

---

## 📁 Project Structure

```
ai-agent-deep-search/
├── app.py                        # Streamlit UI orchestration & pipeline wiring
├── config.py                     # Effort-level settings (Low / Medium / High)
├── session_state_init.py         # Centralized Streamlit session-state defaults
│
├── agents/
│   ├── Planner.py                 # Chooses the best paper source for the topic
│   ├── key_word.py                 # Extracts English keywords + filters for relevance
│   ├── Document_collector.py       # Searches & downloads verified PDFs
│   ├── User_docs.py                # Extracts text from PDFs, runs per-doc analysis
│   ├── File_analyser.py            # Summarizes documents
│   ├── Output_design.py            # Writes the final article (Intro/Body/Conclusion)
│   ├── text_input.py               # Classifies: new topic vs. follow-up
│   ├── AI_ask.py                    # Answers follow-ups using existing context
│   ├── translator.py               # Offline EN → FA translation (Argos)
│   ├── history_store.py            # Reads/writes chat history to local storage
│   └── upload_manager.py           # Handles user PDF uploads (dedupe, limits, cleanup)
│
├── document_intelligence/        # structured understanding of scientific PDFs (no RAG, no LLM needed)
├── observability/                # tracing, LLM monitoring, metrics, Monitoring page
├── tests/                        # observability + end-to-end tests
│
├── ui/
│   └── components.py               # Chat bubbles, scroll button, RTL renderer
│
└── static/
    └── style.css                   # Fixed chat bar, floating panels, custom buttons
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.12+
- [Ollama](https://ollama.com/) running locally with at least one model pulled:
  ```bash
  ollama pull llama3.2
  ```

### 2. Install dependencies
```bash
pip install streamlit streamlit-option-menu streamlit-local-storage openai requests python-dotenv pypdf gTTS markdown argostranslate pandas pymupdf pydantic
```

### 3. Run it
```bash
streamlit run app.py
```

---

## ⚙️ Configuration

Create a `.env` file in the project root:

```env
SEMANTIC_SCHOLAR_API_KEY=your_key_here
```

Get a free key at [semanticscholar.org/product/api](https://www.semanticscholar.org/product/api). If it's missing, expired, or rate-limited, the app **automatically falls back to arXiv** — no crash, no manual intervention.

---

## 🎛️ Feature Highlights

- ⚡ **Effort levels** — Low / Medium / High control how deep and long each analysis goes
- 🌐 **Web search toggle** — restrict the agent to only your uploaded PDFs if you prefer
- 📎 **Multi-file upload** — up to 5 PDFs, auto-deduplicated by filename
- 🧠 **Context-aware follow-ups** — the intent classifier tells "explain more" apart from "new topic," so it never re-downloads papers unnecessarily
- 🗂️ **Persistent history sidebar** — revisit or delete past conversations, stored client-side
- 🔊 **Listen** to any result · 🌍 **Translate** it to Persian with proper RTL typography
- 🛡️ **Resilient by design** — PDF-link validation, redirect handling, and automatic source fallback keep the pipeline from breaking on bad data

---

## 📡 Observability & Monitoring

Every research run is traced end to end — agents, tool calls (arXiv / Semantic Scholar / PubMed search, PDF parsing, archiving, TTS) and every Ollama request — and persisted to a local SQLite database. A **Monitoring** page in the sidebar shows what actually happened: no sample data, nothing invented.

### Architecture

```
observability/
├── __init__.py        # install(): patch the OpenAI SDK + wrap existing agents (idempotent)
├── config.py          # OBS_* environment settings
├── manager.py         # ObservabilityManager: traces, agent/tool spans, events, errors
├── tracer.py          # contextvars-based span context (per thread / task, no global trace)
├── llm_monitor.py     # provider-agnostic LLMCall + OpenAI-SDK (Ollama) instrumentation
├── agent_monitor.py   # wraps existing agent methods; @monitored_agent / @monitored_tool
├── errors.py          # status classification, error fingerprinting, safe stack traces
├── redaction.py       # secret redaction (keys, tokens, passwords, custom regexes)
├── collector.py       # non-blocking queue + one background writer thread (batched)
├── storage.py         # SQLite (WAL), versioned schema, retention + hourly roll-ups
├── metrics.py         # execution / LLM / reliability metrics, percentiles, anomalies
├── exporters.py       # trace JSON, metrics CSV, OpenTelemetry OTLP/JSON
└── dashboard.py       # Streamlit Monitoring page
```

```mermaid
graph LR
    A[Agents / app threads] -- spans, LLM calls, events --> Q[(in-memory queue)]
    Q -- batched transactions --> W[obs-writer thread] --> DB[(SQLite WAL<br/>monitoring/observability.db)]
    DB --> M[MetricsService] --> D[Monitoring page]
```

* **No agent was rewritten.** `observability.install()` (called in `app.py`) wraps the real agent methods at start-up and patches `openai`'s `chat.completions.create`, which every agent uses to reach Ollama.
* The two background-thread entry points in `app.py` (`run_new_analysis`, `run_follow_up`) run inside their own trace (`research_workflow`, `follow_up_workflow`). Because those functions report failures through `boxes["analysis_error"]` instead of raising, the trace is marked *failed* from that box — the existing error handling is unchanged.
* Work started from the UI thread (intent classification, archiving, translation, text-to-speech) gets its own independent trace.
* The current span lives in a `contextvars.ContextVar`, so concurrent sessions/threads never mix traces. A new thread starts empty; use `obs.wrap_workflow(fn, name)` to give it a trace or `obs.propagate(fn)` to continue the caller's trace.
* Agents only `put` records on a queue. If the database is locked, full or broken, records are dropped and counted — the research workflow never waits on or fails because of monitoring.

### Trace structure

```
research_workflow                      [workflow]
├── Planner.select_source              [agent]
│   └── llm.ollama                     [llm]
├── KeywordExtractor.extract_keywords  [agent]
├── DocumentCollector.search_papers    [agent]
│   └── search_by_source               [operation]
│       ├── semantic_scholar.search    [tool]  ✗ (e.g. 403 → falls back)
│       └── arxiv.search               [tool]
├── RelevanceFilter.filter_relevant_papers [agent] → llm.ollama × N
├── DocumentCollector.download_pdfs    [agent]
├── PaperAnalyzer.analyze_pdfs         [agent]
│   └── analyze_pdf                    [operation] → pdf.extract_text [tool], llm.ollama
├── FileAnalyser.summarize_documents   [agent] → summarize_document → llm.ollama
├── OutputDesigner.generate_article    [agent]
└── TitleGenerator.generate_title      [agent]
```

Each span stores trace id, span id, parent span id, agent, operation, start/end, duration, status (`running`, `completed`, `failed`, `cancelled`, `timed_out`), error type/message and a few safe attributes (argument types and lengths, result counts — never document text or the user's question).

### What is measured

| Group | Metrics |
|---|---|
| Executions | total, successful, failed, success/failure rate, average, median, P95 duration (flagged when < 20 samples), per-agent breakdown |
| LLM | requests, successes, failures, average/median/P95 latency, time to first token (streaming calls only), input/output/total tokens, average tokens per request, model distribution, estimated cost |
| Reliability | retries, timeouts, cancellations, error distribution, agent failure distribution, tool failure distribution |
| Diagnostics | grouped errors with stack traces, bottleneck (largest self-time span) per trace, slow-span anomalies (> mean + 3σ of the same operation) |

**Token counts are never invented.** They come from the `usage` block Ollama returns (`token_source = actual`). If a response has no usage, tokens are stored as `NULL`. Optional estimation (`OBS_ESTIMATE_TOKENS=true`, ~4 chars/token) is stored with `token_source = estimated` and always reported separately from measured tokens.

**Retries are measured**, not guessed: an httpx request hook counts the real HTTP attempts the OpenAI SDK makes (it retries twice by default), so `retry_count = attempts - 1`.

### Enabling & using it

Monitoring is on by default. Run the app as usual (`streamlit run app.py`) and pick **Monitoring** at the top of the sidebar. Sections: Overview · Executions (filter by agent, status, date, trace id) · Trace Explorer (waterfall + span details + JSON / OTLP export) · LLM Analytics · Errors (groups, stack traces, *Open trace*) · History (volume, success rate, latency, tokens, errors over time; CSV export).

Configuration (environment or `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `OBS_ENABLED` | `true` | master switch (false = every hook is a no-op) |
| `OBS_DB_PATH` | `monitoring/observability.db` | SQLite file (git-ignored) |
| `OBS_RETENTION_DAYS` | `30` | raw traces/spans/LLM calls/events/errors kept this long |
| `OBS_ROLLUP_RETENTION_DAYS` | `365` | hourly aggregates kept after raw data expires |
| `OBS_CLEANUP_INTERVAL_S` | `21600` | how often retention runs (in the writer thread) |
| `OBS_STORE_PAYLOADS` | `false` | store prompts/responses (redacted, truncated) |
| `OBS_PAYLOAD_MAX_CHARS` | `2000` | truncation when payloads are stored |
| `OBS_ESTIMATE_TOKENS` | `false` | estimate tokens when the model reports none (flagged) |
| `OBS_REDACT_PATTERNS` | – | extra comma-separated regexes to redact |
| `OBS_FLUSH_INTERVAL_S`, `OBS_BATCH_SIZE`, `OBS_QUEUE_MAX_SIZE` | `0.5`, `200`, `10000` | writer batching |

### Privacy & redaction

* Prompts, responses, PDF text and the user's question are **not stored** by default; only sizes and counts.
* Before anything is written, values are passed through a redactor: API keys (`api_key=`, `x-api-key`, `sk-…`, GitHub/AWS/Slack tokens), bearer tokens/JWTs, passwords, and any attribute whose name looks sensitive. Error messages and stack traces are redacted too. Add your own patterns with `OBS_REDACT_PATTERNS`.

### Instrumenting new code

```python
from observability import get_observability, monitored_agent, monitored_tool, obs_llm_call

obs = get_observability()

class CitationAgent:
    @monitored_agent("CitationAgent", "build_citations")
    def run(self, papers):
        with obs.tool("crossref.lookup"):
            ...                                   # external call
        return self.client.chat.completions.create(...)   # recorded automatically

# Another provider (not the OpenAI SDK):
with obs_llm_call(provider="my-provider", model="m1", prompt_text=prompt) as call:
    resp = my_client.generate(prompt)
    call.set_response_text(resp.text)
    call.set_usage(input_tokens=resp.in_tok, output_tokens=resp.out_tok)  # only if the API reports them

# A background thread with its own trace:
threading.Thread(target=obs.wrap_workflow(job, "nightly_refresh")).start()
```

### Tests

```bash
pip install pytest
python -m pytest tests -q
```

The suite (97 tests: 52 observability, 45 document intelligence) uses a deterministic fake Ollama server on `localhost:11434` and mocked arXiv/PDF responses — no model download, no API key, no network. It includes an end-to-end run of the real `app.py` through Streamlit's `AppTest`.

---

## 📄 Document Intelligence

Scientific PDFs are no longer flattened into one string. `document_intelligence/` turns each PDF into a validated, traceable structure — pages, text blocks, paragraphs, sections, metadata, tables, figures, references, in-text citations and a quality report — that every agent can reuse. It needs **no LLM, no network and no GPU**, and it is **not** a RAG system (no embeddings, no vector store, no retrieval).

### Architecture

```
document_intelligence/
├── manager.py             # DocumentIntelligenceManager.process_document(path) — pipeline, caching, stage isolation
├── schemas.py             # Pydantic models: StructuredDocument, Page, TextBlock, Section, Table, Figure, Reference …
├── parser.py              # PyMuPDF access, defensive open (encrypted / truncated / not-a-PDF), lazy per-page reads
├── extractor.py           # blocks, de-hyphenation, 2-column reading order, running headers/footers, paragraphs
├── structure_analyzer.py  # section detection: rules + typography (+ optional local LLM for ambiguous lines)
├── metadata_extractor.py  # title, authors, affiliations, abstract, keywords, DOI, arXiv id, year, venue …
├── table_extractor.py     # PyMuPDF find_tables(): header, rows, merged cells, caption, bbox, quality
├── figure_extractor.py    # embedded images, merged image tiles, rendered vector charts, caption linking
├── reference_extractor.py # bibliography splitting/parsing + [1] / (Smith et al., 2023) citation linking
├── ocr.py                 # optional page-level OCR (Tesseract CLI)
├── quality_analyzer.py    # measured facts vs. heuristic judgements, explained overall score
├── exporters.py           # JSON, Markdown, CSV/Markdown tables, LLM-ready section-aware text, agent brief
├── config.py              # DI_* settings
└── ui.py                  # Streamlit "Documents" page
```

```mermaid
graph LR
    PDF --> P[parser] --> X[layout & text] --> HF[headers/footers]
    HF --> T[tables] --> F[figures] --> S[sections] --> PG[paragraphs]
    PG --> M[metadata] --> R[references & citations] --> Q[quality] --> J[(document.json)]
    X -. no text on page .-> O[OCR, optional]
```

Every stage runs in isolation: if one fails, the error is recorded in `processing.errors`, the others still run and the result is marked `partial`. A file that cannot be opened at all returns a document with `quality.status = "failed"` instead of raising.

### What is extracted

| Area | Details |
|---|---|
| Text | page-by-page text with original page numbers and PDF page labels, blocks with bounding boxes, font size/name/bold, reading order, column, paragraphs (merged across columns/pages when a sentence continues), hyphenation repair, ligature cleanup |
| Layout | two-column detection and left-then-right ordering, repeated headers/footers and page numbers removed (kept in `removed_header_footer`), rotated margin stamps ignored |
| Structure | title; Abstract, Keywords, Introduction, Background, Related Work, Literature Review, Methodology, Materials and Methods, Experimental Setup, Experiments, Results, Discussion, Limitations, Future Work, Conclusion, Acknowledgements, References, Appendix — in many naming conventions; numbered (`2.3`), Roman (`IV.`) and appendix (`A.1`) headings; nesting, page ranges, missing/unusual sections |
| Metadata | every field has `value`, `method`, `confidence`, `inferred`, `page`; DOI normalised; arXiv id; year from copyright/venue line/arXiv id/PDF date (in that order, with decreasing confidence); missing values stay `null` |
| Tables | header, body rows, merged cells, caption, number, bbox, quality score with its formula and issues; captions without detectable structure are reported as `structure_preserved: false` instead of being passed off as tables |
| Figures | embedded images (tiles of one figure are merged), captioned vector charts rendered to PNG, captions linked to graphics, size, bbox, stable ids, saved under `doc_intel_cache/<document_id>/figures/`; no description unless a vision model is configured |
| References | numbered (`[1]`, `1.`) and author-year lists (incl. hanging indent), authors, year, title, venue, DOI, URL, arXiv id, page, `parse_confidence`, `verified: false` |
| Citations | `[1]`, `[2, 3]`, `[4–6]`, `(Smith et al., 2023; Lee, 2020)`, `Smith and Jones (2022)`; linked to bibliography entries; unresolved targets are listed |
| OCR | only pages without native text; text marked `source: "ocr"` with confidence; low-confidence and failed OCR are reported, never treated as an empty page |
| Quality | `measured` (counts and ratios), `heuristic` (section coverage, reading-order risk, text cleanliness — each with `how`), `components`, `overall` = unweighted mean of the available components with `overall_basis` |

### Usage

```python
from document_intelligence import DocumentIntelligenceManager, llm_context

manager = DocumentIntelligenceManager()
doc = manager.process_document("papers/bert.pdf")

doc.metadata.title.value          # 'BERT: Pre-training of Deep Bidirectional Transformers ...'
doc.metadata.authors.value        # ['Jacob Devlin', 'Ming-Wei Chang', 'Kenton Lee', 'Kristina Toutanova']
[(s.number, s.title, s.page_start) for s in doc.sections]
doc.tables[0].header, doc.tables[0].rows
doc.references[0].title, doc.citations[0].reference_ids
doc.quality.status, doc.quality.warnings

open("bert.json", "w").write(doc.to_json())          # StructuredDocument.from_json(...) reads it back
prompt_text = llm_context(doc, max_chars=15000)      # section-aware text for an LLM
```

Shortened output:

```json
{
  "schema_version": "1.0",
  "document_id": "5692a5514787a8c6",
  "page_count": 16,
  "metadata": {
    "title": {"value": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
              "method": "layout:largest_font_page1", "confidence": 0.8, "inferred": false, "page": 1},
    "arxiv_id": {"value": "1810.04805v2", "method": "regex:arxiv_id", "confidence": 0.95},
    "year": {"value": 2018, "method": "derived:arxiv_id_yymm", "confidence": 0.7, "inferred": true}
  },
  "sections": [{"id": "sec-7", "title": "Conclusion", "type": "conclusion", "number": "6", "level": 1,
                "page_start": 9, "page_end": 9,
                "provenance": {"source_file": ".../bert.pdf", "page": 9, "bbox": [307.3, 587.8, 382.3, 599.8],
                               "method": "heading:numbered+known_name+larger_font+bold", "confidence": 1.0}}],
  "tables": [{"id": "tab-p6-1", "page": 6, "caption": "Table 1: GLUE Test results ...",
              "header": ["System", "MNLI-(m/mm)", "QQP", "QNLI", "SST-2", "CoLA"], "quality": {"score": 0.99}}],
  "references": [{"id": "ref-39", "authors": ["Pranav Rajpurkar", "Jian Zhang"], "year": 2016,
                  "title": "Squad: 100,000+ questions for machine comprehension of text", "page": 11,
                  "parse_confidence": 1.0, "verified": false}],
  "quality": {"status": "complete", "overall": 0.989,
              "overall_basis": "unweighted mean of: citation_resolution, metadata_completeness, ..."}
}
```

### How the agents use it

* **UserDocs** — `_analyze_single_pdf` now sends the model `llm_context(doc)`: title/authors/year, abstract, then each section (headers, footers and the bibliography removed, small tables as Markdown, every section kept inside the effort budget instead of cutting off the end). Each result gets an extra `document` brief (title, authors, year, DOI, sections, quality). If anything fails, it falls back to the original pypdf extraction — existing keys and behaviour are unchanged.
* **DocumentCollector** — `process_documents(file_paths)` hands downloaded PDFs to the system and returns briefs (with the path of the full JSON).
* **OutputDesigner** — references are built from extracted metadata (`Authors et al. Title. Venue. Year. DOI/arXiv`) instead of local file names; source labels in the article prompt use titles.
* **app.py** — PDF URLs are matched to downloaded files by title (pairing by position mislabelled sources when a download failed); the *Documents* page is in the sidebar.
* Results are cached in `doc_intel_cache/<sha256 prefix>/document.json`, so follow-up questions on the same papers do not parse them again. Any other component can load that JSON with `load_json()` without touching the PDF.

### Streamlit page

Sidebar → **Documents**: upload one or more PDFs → **Process**. Work runs in a background thread with a live progress bar; the page never touches `st.session_state` from that thread. For each document: Overview (metadata with method/confidence, warnings), Sections, Pages (text per page with source and OCR confidence), Tables (CSV/Markdown download), Figures, References & citations, Quality, Export (JSON, Markdown).

### Optional dependencies and configuration

* Required: `pymupdf`, `pydantic` (`pip install pymupdf pydantic`).
* OCR (optional): install Tesseract — Ubuntu `sudo apt install tesseract-ocr`, macOS `brew install tesseract`, Windows: the UB-Mannheim installer, then add it to `PATH`. Extra languages: e.g. `tesseract-ocr-fas` and `DI_OCR_LANG=eng+fas`.
* Optional local LLM for ambiguous headings: `DI_LLM_HEADINGS=true` (used only for lines whose rule score is ambiguous, max 15 calls per document).
* Optional figure descriptions: `DI_VISION_MODEL=moondream` (or another small Ollama vision model that fits 4 GB VRAM). Without it, figures are saved with metadata only.

| Variable | Default | Meaning |
|---|---|---|
| `DI_CACHE_DIR` | `doc_intel_cache` | JSON + figures per document |
| `DI_USE_CACHE` | `true` | reuse results (keyed by file hash, pipeline version and settings) |
| `DI_OCR` | `auto` | `auto` (use Tesseract if installed), `on`, `off` |
| `DI_OCR_LANG` / `DI_OCR_DPI` | `eng` / `300` | Tesseract language(s) and render resolution |
| `DI_OCR_MIN_CONFIDENCE` | `60` | mean word confidence below this → `ocr_low_quality` |
| `DI_EXTRACT_TABLES` / `DI_TABLES_ALL_PAGES` | `true` / `false` | tables; by default only pages with a “Table N” caption are scanned (≈0.5–1 s per page) |
| `DI_EXTRACT_FIGURES` / `DI_RENDER_VECTOR_FIGURES` | `true` / `true` | figures; render captioned vector charts |
| `DI_MAX_PAGES` | – | process only the first N pages (reported as partial) |

### Known limitations

* Heuristic, not learned: unusual layouts (three columns, sidebars, rotated pages, heavy math) can break reading order; affected pages are flagged under `reading_order_risk`.
* Tables: only ruled (line-drawn) tables are reliably detected; borderless tables are reported as caption-only. Multi-level headers are flattened into one header row.
* Author lines are parsed from layout (confidence 0.6, `inferred: true`); venue/volume/issue are often missing in preprints and stay empty.
* References are parsed, never verified. Unusual citation styles (superscript numbers) are not detected.
* Equations are kept as extracted text; no LaTeX reconstruction.
* OCR quality depends on Tesseract and scan quality; no layout analysis beyond Tesseract's own on scanned pages.

---

## 🗺️ Roadmap

- [ ] Chart/visualization generation for quantitative findings
- [ ] Multi-user support with server-side persistence
- [ ] Support for more academic databases (CORE, CrossRef)
- [ ] Export to PDF / Word

---

## More on [![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/Z1xgwmBGUxI) 
https://youtu.be/Z1xgwmBGUxI
 
---

<div align="center">

<img width="1888" height="860" alt="image" src="https://github.com/user-attachments/assets/3e15c709-9146-4b94-8378-414ca8c5c4d7" />


Built solo, end-to-end — from the first `st.text_input` to a full multi-agent research pipeline.

⭐ If this project is useful to you, consider giving it a star!

</div>
