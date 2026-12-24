"""Bibliographic metadata from the PDF /Info dictionary and page content.

Every field records how it was obtained, a confidence and whether it was
inferred. Nothing is invented: a value we cannot find stays None.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from .schemas import DocumentMetadata, Field_, Section, TextBlock

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>{}|\\^`\[\]]+)", re.IGNORECASE)
ARXIV_NEW_RE = re.compile(r"\barxiv\s*[:/]?\s*(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
ARXIV_OLD_RE = re.compile(r"\barxiv\s*:\s*([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
AFFIL_WORDS = re.compile(r"\b(universit|institut|department|dept\.|school of|college|laborator|lab\b|centre|center|research|inc\.|corporation|academy|faculty|hospital|google|microsoft|meta|deepmind|openai)", re.IGNORECASE)
KEYWORDS_RE = re.compile(r"^(?:keywords|key words|index terms)\s*[—–:\-.]?\s*(.+)$", re.IGNORECASE | re.DOTALL)
VOL_RE = re.compile(r"\bvol(?:ume)?\.?\s*(\d{1,4})", re.IGNORECASE)
ISSUE_RE = re.compile(r"\b(?:no|issue|number)\.?\s*(\d{1,4})\b", re.IGNORECASE)
PAGES_RE = re.compile(r"\bpp?\.\s*(\d{1,5}\s*[-–]\s*\d{1,5})", re.IGNORECASE)
VENUE_RES = [
    re.compile(r"((?:Proceedings of|Proc\. of)\s+[^\n.]{5,120})"),
    re.compile(r"(Published (?:as a conference paper )?(?:at|in)\s+[^\n.]{3,80})", re.IGNORECASE),
    re.compile(r"((?:Accepted|Presented) (?:at|to|in)\s+[^\n.]{3,80})", re.IGNORECASE),
    re.compile(r"\b((?:NeurIPS|ICML|ICLR|ACL|EMNLP|NAACL|CVPR|ICCV|ECCV|AAAI|IJCAI|KDD|SIGIR|WWW|CHI)\s*(?:19|20)\d{2})\b"),
    re.compile(r"((?:Journal of|Transactions on|Annals of)\s+[A-Z][^\n.,;]{3,80})"),
]
PUBLISHERS = ["IEEE", "ACM", "Springer", "Elsevier", "Wiley", "Nature Publishing", "Oxford University Press",
              "Cambridge University Press", "MIT Press", "Taylor & Francis", "SAGE", "MDPI", "Frontiers",
              "PLOS", "Association for Computational Linguistics", "AAAI Press", "PMLR", "arXiv"]
STOPWORDS = {
    "en": {"the", "and", "of", "to", "in", "is", "that", "for", "with", "we", "this", "are", "on"},
    "de": {"der", "die", "und", "das", "ist", "nicht", "mit", "von", "für", "wir", "ein", "eine"},
    "fr": {"le", "la", "les", "et", "des", "est", "une", "pour", "dans", "nous", "que", "du"},
    "es": {"el", "la", "los", "las", "y", "de", "que", "en", "para", "una", "es", "por"},
}
JUNK_TITLES = re.compile(r"^(microsoft word|untitled|document\d*|\s*$|.*\.(docx?|tex|dvi|pdf)$)", re.IGNORECASE)


def normalize_doi(raw: str) -> Optional[str]:
    if not raw:
        return None
    d = raw.strip()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", d, flags=re.IGNORECASE)
    d = d.rstrip(".,;:)]}'\"")
    if d.count("(") < d.count(")"):
        d = d.rstrip(")")
    m = re.match(r"^10\.\d{4,9}/\S+$", d)
    return d.lower() if m else None


def find_dois(text: str) -> List[str]:
    out = []
    for m in DOI_RE.finditer(text or ""):
        d = normalize_doi(m.group(1))
        if d and d not in out:
            out.append(d)
    return out


def find_arxiv_id(text: str) -> Optional[Tuple[str, str]]:
    for rx in (ARXIV_NEW_RE, ARXIV_URL_RE, ARXIV_OLD_RE):
        m = rx.search(text or "")
        if m:
            return m.group(1), (m.group(2) or "")
    return None


def detect_language(text: str) -> Tuple[Optional[str], float]:
    if not text:
        return None, 0.0
    persian = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    letters = sum(1 for c in text if c.isalpha()) or 1
    if persian / letters > 0.3:
        return "fa", round(min(1.0, persian / letters), 2)
    words = re.findall(r"[a-zA-Zäöüßéèàçñ]+", text.lower())[:3000]
    if len(words) < 20:
        return None, 0.0
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in STOPWORDS.items()}
    lang, hits = max(scores.items(), key=lambda kv: kv[1])
    ratio = hits / len(words)
    if ratio < 0.05:
        return None, 0.0
    second = sorted(scores.values())[-2]
    return lang, round(min(1.0, (hits - second) / max(hits, 1) + 0.3), 2)


def _split_authors(line: str) -> List[str]:
    line = EMAIL_RE.sub("", line)
    line = re.sub(r"[\d*†‡§¶∗]+", " ", line)          # affiliation markers
    parts = re.split(r",|;|\band\b|&", line)
    names = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" .")
        if not p:
            continue
        tokens = p.split()
        if 2 <= len(tokens) <= 4 and all(t[:1].isupper() for t in tokens if t.lower() not in ("de", "van", "von", "der", "da", "di", "le")):
            names.append(p)
    return names


class MetadataExtractor:
    def extract(self, pdf_meta: Dict[str, str], blocks: List[TextBlock], sections: List[Section],
                section_text: Dict[str, str], title_blocks: List[TextBlock], full_text: str,
                line_info: Optional[Dict[str, List[Tuple[float, str]]]] = None) -> DocumentMetadata:
        line_info = line_info or {}
        md = DocumentMetadata(pdf_metadata={k: str(v) for k, v in pdf_meta.items()})
        first_page = min((b.page for b in blocks), default=1)
        p1 = [b for b in blocks if b.page == first_page]
        p1_text = "\n".join(b.text for b in p1)
        front = "\n".join(b.text for b in blocks if b.page <= first_page + 1)

        # ---------------------------------------------------------- title
        if title_blocks:
            t = " ".join(b.text for b in title_blocks)
            sizes = [b.font_size for b in blocks if b.role == "body" and b.font_size]
            body_size_hint = max(set(sizes), key=sizes.count) if sizes else None
            plain = body_size_hint and (title_blocks[0].font_size or 0) < body_size_hint + 1.5
            md.title = Field_[str](value=t, method="layout:first_bold_block_page1" if plain else "layout:largest_font_page1",
                                   confidence=0.55 if plain else 0.8, inferred=bool(plain), page=title_blocks[0].page)
            pdf_t = (pdf_meta.get("title") or "").strip()
            if pdf_t and not JUNK_TITLES.match(pdf_t) and pdf_t.lower()[:30] == t.lower()[:30]:
                md.title.confidence = 0.95
                md.title.method += "+pdf_metadata"
        elif (pdf_meta.get("title") or "").strip() and not JUNK_TITLES.match(pdf_meta["title"].strip()):
            md.title = Field_[str](value=pdf_meta["title"].strip(), method="pdf_metadata", confidence=0.6)

        # -------------------------------------------- authors / affiliations
        authors, affils, a_method = [], [], None
        if title_blocks:
            tb_bottom = max(b.bbox[3] for b in title_blocks)
            stop_y = None
            for b in p1:
                if b.role == "heading" or (b.role == "body" and re.match(r"^\s*abstract", b.text, re.I)):
                    if b.bbox[1] > tb_bottom:
                        stop_y = b.bbox[1] if stop_y is None else min(stop_y, b.bbox[1])
            between = [b for b in p1 if b.role == "body" and b.bbox[1] >= tb_bottom - 5
                       and (stop_y is None or b.bbox[1] < stop_y)]
            between.sort(key=lambda b: (round(b.bbox[1] / 4), b.bbox[0]))   # author grids: row by row
            for b in between[:40]:
                if DOI_RE.search(b.text) or ARXIV_NEW_RE.search(b.text) or KEYWORDS_RE.match(b.text):
                    continue
                lines = [t for _, t in line_info.get(b.id, [])] or [b.text]
                if len(lines) == 1 and re.search(r",|\band\b|&", b.text) and not (AFFIL_WORDS.search(b.text) or EMAIL_RE.search(b.text)):
                    authors.extend(_split_authors(b.text))   # "A, B and C" on one line
                    continue
                affil_block = any(AFFIL_WORDS.search(l) or "@" in l or re.match(r"^[\d*†‡]", l) for l in lines)
                for line in lines:                            # one name / affiliation / e-mail per line
                    if EMAIL_RE.search(line) or "@" in line:
                        continue
                    if AFFIL_WORDS.search(line):
                        affils.append(line.strip(" ,;"))
                    elif not affil_block:                     # never take names from an affiliation block
                        authors.extend(_split_authors(line))
            a_method = "layout:between_title_and_abstract"
        if authors:
            md.authors = Field_[List[str]](value=list(dict.fromkeys(authors)), method=a_method, confidence=0.6,
                                           inferred=True, page=first_page)
            pdf_auth = pdf_meta.get("author") or ""
            if pdf_auth and authors[0].split()[-1].lower() in pdf_auth.lower():
                md.authors.confidence = 0.85
                md.authors.method += "+pdf_metadata"
        elif (pdf_meta.get("author") or "").strip():
            names = [a.strip() for a in re.split(r";|,| and ", pdf_meta["author"]) if a.strip()]
            md.authors = Field_[List[str]](value=names, method="pdf_metadata", confidence=0.6)
        if affils:
            md.affiliations = Field_[List[str]](value=list(dict.fromkeys(affils)), method="layout:affiliation_keywords",
                                                confidence=0.6, inferred=True, page=first_page)

        # -------------------------------------------------------- abstract
        abs_secs = [s for s in sections if s.type == "abstract"]
        if abs_secs and section_text.get(abs_secs[0].id):
            text = section_text[abs_secs[0].id]
            text = re.sub(r"^\s*abstract\s*[—–:\-.]?\s*", "", text, flags=re.I)
            md.abstract = Field_[str](value=text.strip(), method="section:abstract", confidence=0.9,
                                      page=abs_secs[0].page_start)
        else:
            for b in p1:
                m = re.match(r"^\s*abstract\s*[—–:\-.]?\s*(.{80,})", b.text, re.I | re.S)
                if m:
                    md.abstract = Field_[str](value=m.group(1).strip(), method="regex:abstract_label", confidence=0.8, page=b.page)
                    break

        # -------------------------------------------------------- keywords
        for b in blocks:
            if b.page > first_page + 1:
                break
            m = KEYWORDS_RE.match(b.text.strip())
            if m:
                kws = [k.strip(" .") for k in re.split(r"[;,·•]|\s—\s", m.group(1)) if k.strip(" .")]
                if kws:
                    md.keywords = Field_[List[str]](value=kws, method="regex:keywords_label", confidence=0.9, page=b.page)
                break
        if md.keywords.value is None and (pdf_meta.get("keywords") or "").strip():
            kws = [k.strip() for k in re.split(r"[;,]", pdf_meta["keywords"]) if k.strip()]
            md.keywords = Field_[List[str]](value=kws, method="pdf_metadata", confidence=0.7)

        # ------------------------------------------------------- DOI / arXiv
        dois = find_dois(front)
        if dois:
            md.doi = Field_[str](value=dois[0], method="regex:doi_first_pages", confidence=0.9, raw=dois[0])
        elif find_dois(pdf_meta.get("subject", "") + " " + pdf_meta.get("keywords", "")):
            d = find_dois(pdf_meta.get("subject", "") + " " + pdf_meta.get("keywords", ""))[0]
            md.doi = Field_[str](value=d, method="pdf_metadata", confidence=0.8)
        ax = find_arxiv_id(front)
        if ax:
            md.arxiv_id = Field_[str](value=ax[0] + ax[1], method="regex:arxiv_id", confidence=0.95)

        # ------------------------------------------------------------- year
        year_field = None
        m = re.search(r"(?:©|\(c\)|copyright)\s*((?:19|20)\d{2})", front, re.I)
        if m:
            year_field = Field_[int](value=int(m.group(1)), method="regex:copyright", confidence=0.85)
        if year_field is None:
            for rx in VENUE_RES:
                vm = rx.search(front)
                if vm and YEAR_RE.search(vm.group(1)):
                    year_field = Field_[int](value=int(YEAR_RE.search(vm.group(1)).group(1)), method="regex:venue_line",
                                             confidence=0.75)
                    break
        if year_field is None and ax and re.match(r"\d{4}\.", ax[0]):
            yy = int(ax[0][:2])
            year_field = Field_[int](value=2000 + yy, method="derived:arxiv_id_yymm", confidence=0.7, inferred=True)
        if year_field is None:
            cd = pdf_meta.get("creationDate") or ""
            cm = re.match(r"D:((?:19|20)\d{2})", cd)
            if cm:
                year_field = Field_[int](value=int(cm.group(1)), method="pdf_metadata:creationDate",
                                         confidence=0.3, inferred=True, raw=cd)
        if year_field:
            md.year = year_field

        # --------------------------------------------------- venue & numbers
        header_like = " \n".join(b.text for b in blocks if b.page <= first_page + 1 and b.role in ("header", "footer", "body", "other"))
        for rx in VENUE_RES:
            vm = rx.search(header_like)
            if vm:
                venue = re.sub(r"^(Published (?:as a conference paper )?(?:at|in)|Accepted (?:at|to|in)|Presented (?:at|to|in))\s+",
                               "", vm.group(1).strip(), flags=re.I)
                md.venue = Field_[str](value=venue.strip(" ,."), method="regex:venue_patterns", confidence=0.6, inferred=True)
                break
        if md.venue.value is None and ax:
            md.venue = Field_[str](value="arXiv preprint", method="derived:arxiv_id", confidence=0.7, inferred=True)
        for fld, rx in (("volume", VOL_RE), ("issue", ISSUE_RE), ("page_range", PAGES_RE)):
            m = rx.search(p1_text)
            if m:
                setattr(md, fld, Field_[str](value=m.group(1).replace(" ", ""), method=f"regex:{fld}", confidence=0.6))
        for pub in PUBLISHERS:
            if re.search(rf"\b{re.escape(pub)}\b", p1_text):
                md.publisher = Field_[str](value=pub, method="regex:publisher_names_page1", confidence=0.5, inferred=True)
                break

        # ---------------------------------------------------------- language
        lang, conf = detect_language(full_text[:20000])
        if lang:
            md.language = Field_[str](value=lang, method="stopword_heuristic", confidence=conf, inferred=True)
        return md


def metadata_completeness(md: DocumentMetadata) -> Tuple[float, List[str], List[str]]:
    core = ["title", "authors", "abstract", "year", "doi_or_arxiv"]
    present, missing = [], []
    for f in core:
        ok = (md.doi.value or md.arxiv_id.value) if f == "doi_or_arxiv" else getattr(md, f).value
        (present if ok else missing).append(f)
    return len(present) / len(core), present, missing
