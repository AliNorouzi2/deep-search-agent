"""Bibliography parsing and in-text citation linking.

References are parsed heuristically; `parse_confidence` reflects how many
fields could be identified and `verified` is always False (no lookups, no
downloads)."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .metadata_extractor import find_arxiv_id, find_dois
from .schemas import Citation, Paragraph, Reference, Section, TextBlock

NUM_LABEL_RE = re.compile(r"(?:^|(?<=\s))\[(\d{1,3})\]\s+")
NUM_DOT_RE = re.compile(r"(?:^|(?<=\s))(\d{1,3})\.\s+(?=[A-Z])")
URL_RE = re.compile(r"https?://[^\s<>\"]+")
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})[a-z]?\b")
PAREN_YEAR_RE = re.compile(r"\(((?:19|20)\d{2})[a-z]?\)")
AUTHOR_YEAR_START = re.compile(r"(?<=[.)])\s+(?=[A-Z][A-Za-z'\-]+,\s+(?:[A-Z]\.|[A-Z][a-z]+)[^()]{0,200}?\((?:19|20)\d{2}[a-z]?\))")

NUMERIC_CIT_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*)\]")
PAREN_CIT_RE = re.compile(r"\(([^()]{3,200}?(?:19|20)\d{2}[a-z]?[^()]{0,120}?)\)")
AY_PART_RE = re.compile(r"([A-Z][a-z][A-Za-z'\-]*)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]+)?,?\s+((?:19|20)\d{2})[a-z]?")
NARRATIVE_RE = re.compile(r"\b([A-Z][a-z][A-Za-z'\-]*)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]+)?\s+\(((?:19|20)\d{2})[a-z]?\)")
NOT_NAMES = {"In", "The", "This", "Table", "Figure", "Fig", "Section", "See", "Eq", "And", "Our", "We", "As", "For", "From"}


def _expand(numbers: str) -> List[int]:
    out: List[int] = []
    for part in re.split(r"\s*[,;]\s*", numbers):
        m = re.match(r"(\d+)\s*[–-]\s*(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if 0 < b - a <= 50:
                out.extend(range(a, b + 1))
        elif part.strip().isdigit():
            out.append(int(part))
    return out


def _split_authors(seg: str) -> List[str]:
    seg = seg.strip().rstrip(".")
    pairs = re.findall(r"([A-Z][A-Za-z'\-]+),\s*((?:[A-Z]\.\s*-?)*[A-Z]\b\.?)", seg)
    if len(pairs) >= 1 and re.match(r"^[A-Z][A-Za-z'\-]+,\s*[A-Z]\.", seg):
        return [f"{(i.strip() if i.strip().endswith('.') else i.strip() + '.')} {s}".strip() for s, i in pairs]
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+|\s*&\s*", seg)
    names = [p.strip() for p in parts if p.strip() and len(p.split()) <= 5 and re.search(r"[A-Z]", p)]
    names = [n for n in names if n.lower() not in ("et al", "et al.")]
    return names


def parse_reference(raw: str) -> Dict:
    out: Dict = {"authors": [], "year": None, "title": None, "venue": None, "doi": None, "url": None, "arxiv_id": None}
    dois = find_dois(raw)
    out["doi"] = dois[0] if dois else None
    url = URL_RE.search(raw)
    if url:
        out["url"] = url.group(0).rstrip(".,;)")
    ax = find_arxiv_id(raw)
    if ax:
        out["arxiv_id"] = ax[0] + ax[1]
    text = URL_RE.sub("", raw)
    text = re.sub(r"\bdoi:\s*\S+", "", text, flags=re.I)
    text = re.sub(r"\s+([,.;])", r"\1", text)
    text = re.sub(r"([.,;])(?:\s*[.,;])+", r"\1", text).strip()
    py = PAREN_YEAR_RE.search(text)
    acl = re.match(r"^(?P<a>.+?)\.\s+(?P<y>(?:19|20)\d{2})[a-z]?\.\s+(?P<rest>.+)$", text)
    if acl and not py and len(acl.group("a")) < 400:  # ACL/NAACL: Authors. 2018. Title. Venue.
        out["year"] = int(acl.group("y"))
        out["authors"] = _split_authors(acl.group("a"))
        sentences = [s.strip() for s in re.split(r"(?<=[a-z0-9)\]?])\.\s+(?=[A-Z]|arXiv|In\b)", acl.group("rest")) if s.strip()]
        if sentences:
            out["title"] = sentences[0].rstrip(".")
        if len(sentences) > 1:
            out["venue"] = re.sub(r"^In:?\s+", "", sentences[1]).split(", pages")[0].rstrip(".") or None
        return out
    if py:                                            # author-year style: Authors (2020). Title. Venue.
        out["year"] = int(py.group(1))
        out["authors"] = _split_authors(text[:py.start()])
        rest = text[py.end():].lstrip(" .,:")
        sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+(?=[A-Z\"“])", rest) if s.strip()]
        if sentences:
            out["title"] = sentences[0].rstrip(".")
        if len(sentences) > 1:
            out["venue"] = re.sub(r"^In:?\s+", "", sentences[1]).rstrip(".")
    else:
        q = re.search(r"[\"“]([^\"”]{5,300})[\"”]", text)
        years = YEAR_RE.findall(text)
        if years:
            out["year"] = int(years[-1])
        if q:                                         # IEEE: A. B, "Title," Venue, year.
            out["title"] = q.group(1).strip().rstrip(",.")
            out["authors"] = _split_authors(text[:q.start()].rstrip(", "))
            after = text[q.end():].strip(" ,.")
            venue = re.split(r",\s*(?:vol\.|no\.|pp\.|(?:19|20)\d{2})", after)[0].strip(" ,.")
            out["venue"] = re.sub(r"^In:?\s+", "", venue) or None
        else:                                         # ACM/NeurIPS: Authors. Title. Venue, year.
            sentences = [s.strip() for s in re.split(r"(?<=[a-z0-9)\]])\.\s+(?=[A-Z]|arXiv)", text) if s.strip()]
            if sentences:
                out["authors"] = _split_authors(sentences[0])
            if len(sentences) > 1:
                title = re.sub(r",?\s*(?:19|20)\d{2}[a-z]?\.?$", "", sentences[1]).rstrip(" .,")
                out["title"] = title or None
            if len(sentences) > 2:
                venue = re.sub(r"^In:?\s+", "", sentences[2])
                venue = re.sub(r",?\s*(?:19|20)\d{2}.*$", "", venue).strip(" ,.")
                out["venue"] = venue or None
    if out["venue"] and (out["venue"].startswith("arXiv") or out["venue"].startswith("http")):
        out["venue"] = out["venue"].split(",")[0]
    return out


def _confidence(p: Dict) -> float:
    got = [bool(p["authors"]), bool(p["year"]), bool(p["title"]), bool(p["venue"] or p["doi"] or p["url"] or p["arxiv_id"])]
    return round(sum(got) / 4, 2)


class ReferenceExtractor:
    @staticmethod
    def _hanging_indent_entries(paras: List[Paragraph], blocks: List[TextBlock],
                                line_info: Dict[str, List[Tuple[float, str]]]) -> List[Tuple[str, int]]:
        """Split an unnumbered bibliography on hanging indents: an entry's first
        line starts at the column's left edge, its continuation lines are indented."""
        bmap = {b.id: b for b in blocks}
        lines: List[Tuple[float, str, int, int]] = []   # x0, text, page, column
        for p in paras:
            for bid in p.block_ids:
                b = bmap.get(bid)
                if b is None:
                    continue
                for x0, t in line_info.get(bid) or [(b.bbox[0], b.text)]:
                    lines.append((x0, t, b.page, b.column or 0))
        if not lines:
            return []
        left: Dict[Tuple[int, int], float] = {}
        for x0, _, pg, col in lines:
            left[(pg, col)] = min(left.get((pg, col), 1e9), x0)
        indented = sum(1 for x0, _, pg, col in lines if x0 > left[(pg, col)] + 3)
        if indented < max(2, len(lines) // 5):
            return []                                       # no hanging-indent layout
        entries: List[List] = []
        for x0, t, pg, col in lines:
            if x0 <= left[(pg, col)] + 3 or not entries:
                entries.append([t, pg])
            else:
                prev = entries[-1][0]
                entries[-1][0] = (prev[:-1] + t) if prev.endswith("-") and t[:1].islower() else f"{prev} {t}"
        return [(e[0], e[1]) for e in entries]

    def extract(self, sections: List[Section], paragraphs: List[Paragraph], blocks: List[TextBlock],
                line_info: Optional[Dict[str, List[Tuple[float, str]]]] = None
                ) -> Tuple[List[Reference], Optional[str]]:
        """Returns (references, style)."""
        ref_secs = [s for s in sections if s.type == "references"]
        if not ref_secs:
            return [], None
        sec = ref_secs[-1]
        ids = {sec.id}
        for s in sections:
            if s.parent_id in ids:
                ids.add(s.id)
        # stop at the first following top-level non-reference section (appendix etc.)
        paras = [p for p in paragraphs if p.section_id in ids]
        if not paras:
            return [], None
        # concatenate with offsets -> page lookup
        chunks, offsets, pos = [], [], 0
        for p in paras:
            chunks.append(p.text); offsets.append((pos, p.pages[0])); pos += len(p.text) + 1
        text = "\n".join(chunks)

        def page_at(i: int) -> int:
            pg = offsets[0][1]
            for start, page in offsets:
                if start <= i:
                    pg = page
                else:
                    break
            return pg

        entries: List[Tuple[Optional[int], Optional[str], str, int]] = []
        style = None
        bracket = list(NUM_LABEL_RE.finditer(text))
        dotted = list(NUM_DOT_RE.finditer(text))
        if len(bracket) >= 2:
            style = "numeric_bracket"
            for i, m in enumerate(bracket):
                end = bracket[i + 1].start() if i + 1 < len(bracket) else len(text)
                entries.append((int(m.group(1)), f"[{m.group(1)}]", text[m.end():end].strip(), page_at(m.start())))
        elif len(dotted) >= 3 and [int(m.group(1)) for m in dotted[:3]] == [1, 2, 3]:
            style = "numeric_dot"
            seq, expected = [], 1
            for m in dotted:                         # keep only the increasing label sequence
                if int(m.group(1)) == expected:
                    seq.append(m); expected += 1
            for i, m in enumerate(seq):
                end = seq[i + 1].start() if i + 1 < len(seq) else len(text)
                entries.append((int(m.group(1)), f"{m.group(1)}.", text[m.end():end].strip(), page_at(m.start())))
        else:
            style = "author_year"
            hang = self._hanging_indent_entries(paras, blocks, line_info or {})
            if hang:
                style = "author_year_hanging_indent"
                entries = [(None, None, t, pg) for t, pg in hang if len(t.strip()) > 20]
            for p in ([] if hang else paras):
                parts = AUTHOR_YEAR_START.split(p.text)
                for part in parts:
                    if len(part.strip()) > 20:
                        entries.append((None, None, part.strip(), p.pages[0]))
        refs: List[Reference] = []
        for i, (num, label, raw, page) in enumerate(entries, 1):
            raw = re.sub(r"\s+", " ", raw).strip()
            if not raw:
                continue
            parsed = parse_reference(raw)
            refs.append(Reference(id=f"ref-{num if num is not None else i}", number=num, label=label, raw_text=raw,
                                  page=page, parse_confidence=_confidence(parsed), verified=False, **parsed))
        return refs, style


def _first_surname(ref: Reference) -> Optional[str]:
    if ref.authors:
        name = ref.authors[0].replace(",", " ").split()
        # "Smith J." / "J. Smith" / "John Smith"
        cands = [t for t in name if len(t) > 2 and not t.endswith(".")]
        if cands:
            return cands[-1] if not re.match(r"^[A-Z][a-z'\-]+,", ref.authors[0]) else cands[0]
    m = re.match(r"([A-Z][A-Za-z'\-]+)", ref.raw_text)
    return m.group(1) if m else None


class CitationExtractor:
    def extract(self, paragraphs: List[Paragraph], sections: List[Section], references: List[Reference],
                blocks: List[TextBlock]) -> List[Citation]:
        skip_types = {"references", "acknowledgements"}
        skip_ids = {s.id for s in sections if s.type in skip_types}
        by_num = {r.number: r for r in references if r.number is not None}
        block_by_id = {b.id: b for b in blocks}
        cits: List[Citation] = []

        def page_for(p: Paragraph, snippet: str) -> int:
            for bid in p.block_ids:
                b = block_by_id.get(bid)
                if b is not None and snippet in b.text:
                    return b.page
            return p.pages[0]

        def resolve_ay(name: str, year: int) -> Optional[Reference]:
            for r in references:
                if r.year == year and ((_first_surname(r) or "").lower() == name.lower() or name in r.raw_text[:80]):
                    return r
            return None

        for p in paragraphs:
            if p.section_id in skip_ids:
                continue
            for m in NUMERIC_CIT_RE.finditer(p.text):
                nums = _expand(m.group(1))
                if not nums:
                    continue
                res, unres = [], []
                for n in nums:
                    (res if n in by_num else unres).append(n)
                cits.append(Citation(id=f"cit-{len(cits) + 1}", text=m.group(0), style="numeric",
                                     page=page_for(p, m.group(0)), paragraph_id=p.id, targets=[str(n) for n in nums],
                                     reference_ids=[by_num[n].id for n in res], unresolved=[str(n) for n in unres]))
            spans = []
            for m in PAREN_CIT_RE.finditer(p.text):
                parts = [AY_PART_RE.search(x) for x in m.group(1).split(";")]
                parts = [x for x in parts if x and x.group(1) not in NOT_NAMES]
                if not parts:
                    continue
                spans.append((m.start(), m.end()))
                targets, rids, unres = [], [], []
                for x in parts:
                    key = f"{x.group(1)} {x.group(2)}"
                    targets.append(key)
                    r = resolve_ay(x.group(1), int(x.group(2)))
                    (rids.append(r.id) if r else unres.append(key))
                cits.append(Citation(id=f"cit-{len(cits) + 1}", text=m.group(0), style="author_year",
                                     page=page_for(p, m.group(0)), paragraph_id=p.id, targets=targets,
                                     reference_ids=rids, unresolved=unres))
            for m in NARRATIVE_RE.finditer(p.text):
                if m.group(1) in NOT_NAMES or any(a <= m.start(2) < b for a, b in spans):
                    continue
                key = f"{m.group(1)} {m.group(2)}"
                r = resolve_ay(m.group(1), int(m.group(2)))
                cits.append(Citation(id=f"cit-{len(cits) + 1}", text=m.group(0), style="author_year",
                                     page=page_for(p, m.group(0)), paragraph_id=p.id, targets=[key],
                                     reference_ids=[r.id] if r else [], unresolved=[] if r else [key]))
        return cits
