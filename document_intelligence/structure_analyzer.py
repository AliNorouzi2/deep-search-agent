"""Scientific section detection (hybrid: rules + typography + optional LLM).

1. Rules: numbered headings ("2.3 Experimental Setup", "IV. RESULTS",
   "A.1 Proofs") and known section names in many naming conventions.
2. Typography: font size relative to body text, bold, ALL CAPS, short line.
3. Optional local LLM, ONLY for candidates whose score is ambiguous.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .extractor import body_font_size
from .schemas import Paragraph, Provenance, Section, TextBlock

logger = logging.getLogger(__name__)

# canonical type -> patterns on the normalised heading text (number removed, lower case)
SECTION_TYPES: List[Tuple[str, str]] = [
    ("abstract", r"abstract|summary of the paper"),
    ("keywords", r"key ?words|index terms"),
    ("introduction", r"introduction|intro|overview"),
    ("background", r"background|preliminar(y|ies)|problem (statement|formulation|definition|setting)|motivation|notation"),
    ("related_work", r"related (work|works|research|literature)|prior (work|art)|previous (work|studies)"),
    ("literature_review", r"literature (review|survey)|state[ -]of[ -]the[ -]art|survey of .*"),
    ("materials_and_methods", r"materials? and methods?"),
    ("methodology", r"methods?|methodology|approach|our (method|approach|model|framework)|proposed (method|approach|framework|model|system)|model|framework|system (design|overview|architecture)|architecture|algorithm"),
    ("experimental_setup", r"experimental (setup|settings?|design|details|protocol)|experiment(al)? setup|implementation( details)?|setup|datasets?( and metrics)?|evaluation (setup|protocol|metrics)|benchmarks?"),
    ("experiments", r"experiments?|evaluation|empirical (evaluation|study|results)|experimental (results|evaluation|study)"),
    ("results", r"results?( and (analysis|discussion))?|main results|findings|analysis|ablation( stud(y|ies))?|case stud(y|ies)"),
    ("discussion", r"discussion|general discussion"),
    ("limitations", r"limitations?|threats to validity"),
    ("future_work", r"future (work|directions|research)"),
    ("conclusion", r"conclusions?|concluding remarks|conclusions? and future (work|directions)|summary( and conclusions?)?|final remarks"),
    ("acknowledgements", r"acknowledge?ments?|funding|declaration of .*"),
    ("references", r"references|bibliography|works cited|literature cited|reference list"),
    ("appendix", r"appendix( [a-z0-9]+)?|appendix (for|to) .*|appendices|supplementary (material|materials|information)"),
]
_TYPE_RES = [(t, re.compile(rf"^(?:{p})$")) for t, p in SECTION_TYPES]

NUMBERED_RE = re.compile(r"^(?P<num>(?:\d{1,2}\.){0,4}\d{1,2})\.?\s+(?P<title>[A-Z][^\n]{1,110})$")
ROMAN_RE = re.compile(r"^(?P<num>[IVX]{1,5})\.\s+(?P<title>[A-Z][^\n]{1,110})$")
APPENDIX_NUM_RE = re.compile(r"^(?P<num>[A-H](?:\.\d{1,2}){0,3})\.?\s+(?P<title>[A-Z][^\n]{1,110})$")
INLINE_LABEL_RE = re.compile(r"^(abstract|keywords|key words|index terms)\s*[—–:\-.]\s*\S", re.IGNORECASE)

EXPECTED_CORE = ["abstract", "introduction", "conclusion", "references"]
EXPECTED_ANY = [("methodology", "materials_and_methods", "experimental_setup", "experiments", "background"),
                ("results", "experiments", "discussion")]

ACCEPT = 0.55
AMBIGUOUS = 0.35


def canonical_type(title: str) -> str:
    norm = title.lower().strip()
    norm = re.sub(r"[:.\s]+$", "", norm)
    norm = re.sub(r"\s+", " ", norm)
    for t, rx in _TYPE_RES:
        if rx.match(norm):
            return t
    return "other"


@dataclass
class Candidate:
    block: TextBlock
    title: str
    number: Optional[str]
    numbering: Optional[str]     # arabic | roman | appendix
    score: float
    signals: List[str]
    type: str


class HeadingClassifier:
    """Interface for optional LLM help on ambiguous headings."""
    name = "none"

    def is_heading(self, text: str, context: str) -> Optional[bool]:
        return None


class OllamaHeadingClassifier(HeadingClassifier):
    """Asks a local model (OpenAI-compatible Ollama endpoint) yes/no. Used at
    most `max_calls` times per document and only for ambiguous candidates."""

    def __init__(self, base_url: str, model: str, max_calls: int = 15):
        self.base_url, self.model, self.max_calls = base_url, model, max_calls
        self.calls = 0
        self._client = None
        self.name = f"ollama:{model}"

    def is_heading(self, text: str, context: str) -> Optional[bool]:
        if self.calls >= self.max_calls:
            return None
        self.calls += 1
        try:
            if self._client is None:
                from openai import OpenAI
                self._client = OpenAI(base_url=self.base_url, api_key="ollama", max_retries=0, timeout=20)
            r = self._client.chat.completions.create(
                model=self.model, max_tokens=3,
                messages=[{"role": "system", "content": "Answer only 'yes' or 'no'. Is the given line a section "
                                                        "heading of a scientific paper (not a sentence, figure label or table row)?"},
                          {"role": "user", "content": f"Line: {text}\nNext text: {context[:200]}"}])
            ans = (r.choices[0].message.content or "").strip().lower()
            return ans.startswith("y") if ans[:1] in ("y", "n") else None
        except Exception as e:
            logger.info("LLM heading classifier unavailable: %s", e)
            self.calls = self.max_calls  # stop trying for this document
            return None


def _is_title_case(s: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]*", s)]
    if not words:
        return False
    small = {"a", "an", "and", "of", "the", "for", "in", "on", "to", "with", "via", "vs", "at", "by", "from"}
    caps = sum(1 for w in words if w[0].isupper() or w.lower() in small)
    return caps / len(words) >= 0.8


def score_block(b: TextBlock, body_size: Optional[float], body_bold: bool) -> Optional[Candidate]:
    text = b.text.strip()
    if b.role != "body" or not text or len(text) > 130:
        return None
    words = text.split()
    if len(words) > 15:
        return None
    if b.font_size and (b.bbox[3] - b.bbox[1]) > 3.2 * b.font_size:   # more than ~2 lines: a paragraph
        return None
    digits = sum(c.isdigit() for c in text)
    letters = sum(c.isalpha() for c in text)
    if letters < 3 or digits > letters:                                 # table rows, numbers
        return None

    signals, score, number, numbering, title = [], 0.0, None, None, text
    for rx, kind in ((NUMBERED_RE, "arabic"), (ROMAN_RE, "roman"), (APPENDIX_NUM_RE, "appendix")):
        m = rx.match(text)
        if m:
            number, numbering, title = m.group("num"), kind, m.group("title").strip()
            break
    if numbering == "appendix" and not (b.bold or (body_size and b.font_size and b.font_size > body_size + 0.5)):
        number, numbering, title = None, None, text     # "A Survey ..." sentence starts, not appendix numbers
    if number:
        top = number.split(".")[0]
        if numbering == "arabic" and int(top) > 30:
            return None
        score += 0.4; signals.append("numbered")
    ctype = canonical_type(title)
    if ctype != "other":
        score += 0.4; signals.append("known_name")
        if not number and len(words) <= 4 and not text.endswith((".", ",")):
            score += 0.2; signals.append("standalone_name")   # a block that is only "Abstract" / "References"
    if body_size and b.font_size and b.font_size >= body_size + 0.9:
        score += 0.3; signals.append("larger_font")
    if b.bold and not body_bold:
        score += 0.25; signals.append("bold")
    if title.isupper() and len(title) > 3:
        score += 0.15; signals.append("all_caps")
    if number and len(words) <= 9 and _is_title_case(title):
        score += 0.15; signals.append("title_case")
    # penalties: sentence-like
    if text.endswith((".", ",", ";")) and not (number and len(words) <= 6) and ctype == "other":
        score -= 0.4
    if title[:1].islower():
        score -= 0.5
    if CAPTION_LIKE.match(text):
        return None
    if score < AMBIGUOUS:
        return None
    return Candidate(block=b, title=title.rstrip(":. "), number=number, numbering=numbering,
                     score=round(min(score, 1.0), 3), signals=signals, type=ctype)


CAPTION_LIKE = re.compile(r"^(fig\.?|figure|table|algorithm|listing|eq\.?)\s*\d", re.IGNORECASE)


def detect_title(blocks_p1: List[TextBlock], page_height: float, body_size: Optional[float]) -> List[TextBlock]:
    """Largest-font text in the top half of page 1 (merged across lines)."""
    cands = [b for b in blocks_p1 if b.role == "body" and b.font_size and b.bbox[1] < 0.5 * page_height
             and len(b.text) >= 8 and not INLINE_LABEL_RE.match(b.text)]
    if not cands:
        return []
    biggest = max(b.font_size for b in cands)
    if body_size and biggest < body_size + 1.5:
        # manuscripts: title in body size but bold, as the first block of the page
        first = min(cands, key=lambda b: b.bbox[1])
        if (first.bold and first.bbox[1] < 0.3 * page_height and len(first.text.split()) >= 3
                and canonical_type(first.text) == "other" and not NUMBERED_RE.match(first.text)):
            return [first]
        return []
    title = [b for b in cands if abs(b.font_size - biggest) < 0.6]
    title.sort(key=lambda b: b.bbox[1])
    # keep only the first contiguous group
    group = [title[0]]
    for b in title[1:]:
        if b.bbox[1] - group[-1].bbox[3] < 2.0 * biggest:
            group.append(b)
        else:
            break
    return group


class StructureAnalyzer:
    def __init__(self, classifier: Optional[HeadingClassifier] = None):
        self.classifier = classifier or HeadingClassifier()
        self.llm_used = False

    def analyze(self, blocks: List[TextBlock], page_heights: Dict[int, float], source_file: str
                ) -> Tuple[List[Section], List[TextBlock]]:
        """Mark heading/title blocks and return sections (without paragraphs yet)."""
        body_size = body_font_size(blocks)
        body_blocks = [b for b in blocks if b.role == "body"]
        bold_chars = sum(len(b.text) for b in body_blocks if b.bold)
        body_bold = bold_chars > 0.5 * max(1, sum(len(b.text) for b in body_blocks))

        p1 = [b for b in blocks if b.page == min(page_heights or {1: 0})]
        title_blocks = detect_title(p1, page_heights.get(p1[0].page, 792) if p1 else 792, body_size)
        for b in title_blocks:
            b.role = "title"

        candidates: List[Candidate] = []
        for i, b in enumerate(blocks):
            c = score_block(b, body_size, body_bold)
            if c is None:
                continue
            if c.score < ACCEPT:
                nxt = next((x.text for x in blocks[i + 1:i + 3] if x.role == "body"), "")
                verdict = self.classifier.is_heading(b.text, nxt)
                if verdict is None:
                    continue
                self.llm_used = True
                if not verdict:
                    continue
                c.signals.append("llm")
            candidates.append(c)

        # front matter: unnumbered, unknown "headings" on page 1 above the abstract /
        # introduction are author lines or affiliations set in bold, not sections
        first_page = min(page_heights or {1: 0})
        anchors = [c.block.bbox[1] for c in candidates if c.block.page == first_page
                   and (c.type in ("abstract", "introduction") or c.number)]
        anchors += [b.bbox[1] for b in blocks if b.page == first_page and INLINE_LABEL_RE.match(b.text)]
        if anchors:
            top = min(anchors)
            candidates = [c for c in candidates if not (c.block.page == first_page and not c.number
                                                       and c.type == "other" and c.block.bbox[1] < top)]
        # a heading set over several lines arrives as consecutive blocks with the same style
        merged: List[Candidate] = []
        for c in candidates:
            p = merged[-1] if merged else None
            if (p and not c.number and c.block.page == p.block.page and c.type == "other"
                    and abs((c.block.font_size or 0) - (p.block.font_size or 0)) < 0.3 and c.block.bold == p.block.bold
                    and 0 <= c.block.bbox[1] - p.block.bbox[3] < (c.block.font_size or 10) * 0.9
                    and p.block.reading_order + 1 == c.block.reading_order):
                p.title = f"{p.title} {c.title}"
                p.type = canonical_type(p.title)
                c.block.role = "heading"            # absorbed into the previous heading
                continue
            merged.append(c)
        candidates = merged

        # inline labels ("Abstract— We present ...") become sections without a heading block
        inline: Dict[str, str] = {}
        for b in blocks:
            if b.role == "body" and INLINE_LABEL_RE.match(b.text):
                label = INLINE_LABEL_RE.match(b.text).group(1)
                inline[b.id] = label

        sections: List[Section] = []
        level_of_size: Dict[float, int] = {}
        unnumbered_sizes = sorted({round(c.block.font_size or 0, 1) for c in candidates if not c.number}, reverse=True)
        for idx, s in enumerate(unnumbered_sizes):
            level_of_size[s] = idx + 1
        numbered_top_size = None
        tops = [c.block.font_size for c in candidates if c.number and "." not in c.number and c.block.font_size]
        if tops:
            numbered_top_size = max(set(tops), key=tops.count)

        stack: List[Section] = []
        cand_by_block = {c.block.id: c for c in candidates}
        for b in blocks:
            c = cand_by_block.get(b.id)
            if c is None and b.id not in inline:
                continue
            if c is None:
                label = inline[b.id]
                title, number, level, signals, conf, ctype = label.title(), None, 1, ["inline_label"], 0.8, canonical_type(label)
            else:
                b.role = "heading"
                title, number, signals, conf, ctype = c.title, c.number, c.signals, c.score, c.type
                if c.numbering in ("arabic", "appendix"):
                    level = number.count(".") + 1
                elif c.numbering == "roman":
                    level = 1
                elif ctype != "other":
                    level = 1            # known unnumbered sections (Abstract, References...) are top level
                else:
                    level = min(level_of_size.get(round(b.font_size or 0, 1), 1), 3)
                    if numbered_top_size and (b.font_size or 0) < numbered_top_size - 0.6:
                        level = max(level, 2)
            while stack and stack[-1].level >= level:
                stack.pop()
            sec = Section(
                id=f"sec-{len(sections) + 1}", title=title, type=ctype, number=number, level=level,
                parent_id=stack[-1].id if stack else None, page_start=b.page, page_end=b.page,
                detection=signals, confidence=conf,
                provenance=Provenance(source_file=source_file, page=b.page, bbox=b.bbox,
                                      method="heading:" + "+".join(signals), confidence=conf),
            )
            sections.append(sec)
            stack.append(sec)
        return sections, title_blocks


def assign_paragraphs(blocks: List[TextBlock], paragraphs: List[Paragraph], sections: List[Section]) -> None:
    """Attach paragraphs to the section that precedes them in reading order and
    compute each section's page range (including its subsections)."""
    heading_at: Dict[str, Section] = {}
    by_page_bbox = {(s.page_start, tuple(s.provenance.bbox or [])): s for s in sections}
    block_to_para = {bid: p for p in paragraphs for bid in p.block_ids}
    current: Optional[Section] = None
    last_page: Dict[str, int] = {}
    for b in blocks:
        key = (b.page, tuple(b.bbox))
        sec = by_page_bbox.get(key)
        if sec is not None:
            current = sec
            # inline-label sections own their own block
            if "inline_label" not in sec.detection:
                continue
        if current is None:
            continue
        if b.role in ("body", "caption"):
            last_page[current.id] = max(last_page.get(current.id, current.page_start), b.page)
        p = block_to_para.get(b.id)
        if p is not None and p.section_id is None:
            p.section_id = current.id
            current.paragraph_ids.append(p.id)
    # page_end: last content page before the next section at the same or higher level
    for i, s in enumerate(sections):
        end = last_page.get(s.id, s.page_start)
        for later in sections[i + 1:]:
            if later.level <= s.level:
                break
            end = max(end, last_page.get(later.id, later.page_start))
        s.page_end = max(s.page_start, end)


def missing_sections(sections: List[Section]) -> List[str]:
    found = {s.type for s in sections}
    missing = [t for t in EXPECTED_CORE if t not in found]
    for group in EXPECTED_ANY:
        if not found.intersection(group):
            missing.append("/".join(group[:2]))
    return missing
