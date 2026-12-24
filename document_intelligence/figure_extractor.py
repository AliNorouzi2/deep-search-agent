"""Figures: embedded raster images, captioned vector charts (rendered to PNG)
and their captions. No semantic description is produced unless an optional
multimodal model is configured."""
from __future__ import annotations

import base64
import logging
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

from .parser import RawImage
from .schemas import Figure, Provenance, TextBlock

logger = logging.getLogger(__name__)
FIG_CAPTION_RE = re.compile(r"^\s*(fig\.?|figure)\s*([0-9]+[a-z]?|[IVXL]+)\s*[:.\-–]?", re.IGNORECASE)


def _overlaps(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


class ImageDescriber:
    """Optional multimodal interface. The default returns None: an image is
    preserved with its metadata, never described from guesswork."""
    model: Optional[str] = None

    def describe(self, image_path: str, caption: Optional[str]) -> Optional[str]:
        return None


class OllamaVisionDescriber(ImageDescriber):
    """Uses a local vision model via Ollama's OpenAI-compatible API, e.g. a
    small model such as `moondream` or `llava-phi3` that fits in 4 GB VRAM."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1"):
        self.model, self.base_url, self._client = model, base_url, None

    def describe(self, image_path: str, caption: Optional[str]) -> Optional[str]:
        try:
            if self._client is None:
                from openai import OpenAI
                self._client = OpenAI(base_url=self.base_url, api_key="ollama", max_retries=0, timeout=60)
            b64 = base64.b64encode(open(image_path, "rb").read()).decode()
            r = self._client.chat.completions.create(
                model=self.model, max_tokens=200,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "Describe this scientific figure factually in 2-3 sentences. "
                                             f"Caption: {caption or 'none'}. Say 'unclear' if you cannot tell."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}])
            return (r.choices[0].message.content or "").strip() or None
        except Exception as e:
            logger.info("vision model unavailable: %s", e)
            return None


class FigureExtractor:
    def __init__(self, out_dir: str, min_px: int = 64, render_vector: bool = True,
                 describer: Optional[ImageDescriber] = None):
        self.out_dir = out_dir
        self.min_px = min_px
        self.render_vector = render_vector
        self.describer = describer or ImageDescriber()

    def decorative_xrefs(self, images_by_page: Dict[int, List[RawImage]]) -> set:
        """Images repeated on >= 3 pages (logos, watermarks) are not figures."""
        c = Counter()
        for imgs in images_by_page.values():
            c.update({i.xref for i in imgs})
        return {x for x, n in c.items() if n >= 3}

    def extract_page(self, doc, page, page_number: int, images: Sequence[RawImage], captions: List[TextBlock],
                     avoid_rects: List[List[float]], source_file: str, skip_xrefs: set, start_index: int = 0
                     ) -> List[Figure]:
        import pymupdf
        figs: List[Figure] = []
        fig_caps = sorted([c for c in captions if FIG_CAPTION_RE.match(c.text)], key=lambda c: c.bbox[1])
        os.makedirs(self.out_dir, exist_ok=True)
        # ---- raster images; fragments of one figure (tiles, sub-images) are merged
        singles, clusters = self._cluster_images([i for i in images if i.xref not in skip_xrefs])
        for cl in clusters:
            u = [min(i.bbox[0] for i in cl), min(i.bbox[1] for i in cl), max(i.bbox[2] for i in cl), max(i.bbox[3] for i in cl)]
            if (u[2] - u[0]) < 30 or (u[3] - u[1]) < 30:
                continue
            idx = start_index + len(figs) + 1
            fid = f"fig-p{page_number}-{idx}"
            path = os.path.join(self.out_dir, f"{fid}-cluster.png")
            bbox = [round(v, 2) for v in u]
            try:
                pix = page.get_pixmap(clip=pymupdf.Rect(*u) & page.rect, dpi=150)
                pix.save(path)
                w, h = pix.width, pix.height
            except Exception as e:
                logger.info("could not render image cluster on page %s: %s", page_number, e)
                path, w, h = None, None, None
            figs.append(Figure(id=fid, page=page_number, bbox=bbox, kind="raster", image_path=path, width_px=w,
                               height_px=h, provenance=Provenance(source_file=source_file, page=page_number, bbox=bbox,
                                                                  method=f"embedded_images_merged({len(cl)})+render")))
        for k, img in enumerate(singles):
            if img.width < self.min_px or img.height < self.min_px:
                continue
            if img.bbox and ((img.bbox[2] - img.bbox[0]) < 20 or (img.bbox[3] - img.bbox[1]) < 20):
                continue
            idx = start_index + len(figs) + 1
            fid = f"fig-p{page_number}-{idx}"
            path = os.path.join(self.out_dir, f"{fid}-x{img.xref}.png")
            try:
                if not os.path.exists(path):
                    pix = pymupdf.Pixmap(doc, img.xref)
                    if pix.n - pix.alpha >= 4:          # CMYK -> RGB
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                    pix.save(path)
            except Exception as e:
                logger.info("could not save image xref %s: %s", img.xref, e)
                path = None
            figs.append(Figure(id=fid, page=page_number, bbox=img.bbox, kind="raster", image_path=path,
                               width_px=img.width, height_px=img.height,
                               provenance=Provenance(source_file=source_file, page=page_number, bbox=img.bbox,
                                                     method="embedded_image")))
        # ---- link captions to images (nearest image above, else below)
        used = set()
        for cap in fig_caps:
            best, best_d, how = None, 1e9, None
            for f in figs:
                if f.id in used or f.bbox is None:
                    continue
                if f.bbox[3] <= cap.bbox[1] + 5:
                    d, h = cap.bbox[1] - f.bbox[3], "nearest_above"
                elif f.bbox[1] >= cap.bbox[3] - 5:
                    d, h = f.bbox[1] - cap.bbox[3] + 15, "nearest_below"
                else:
                    continue
                if d < best_d and d < 160:
                    best, best_d, how = f, d, h
            if best is not None:
                used.add(best.id)
                m = FIG_CAPTION_RE.match(cap.text)
                best.caption, best.number, best.caption_link = cap.text, m.group(2), how
                continue
            # ---- captioned figure drawn with vector graphics
            fig = self._vector_figure(page, page_number, cap, fig_caps, figs, avoid_rects, source_file,
                                      start_index + len(figs) + 1)
            figs.append(fig)
        # ---- optional semantic description (only with a configured model)
        for f in figs:
            if f.image_path and self.describer.model:
                f.description = self.describer.describe(f.image_path, f.caption)
                f.description_model = self.describer.model if f.description else None
        return figs

    @staticmethod
    def _cluster_images(images: Sequence[RawImage], gap: float = 12.0):
        """Group images whose boxes touch or lie within `gap` points."""
        placed = [i for i in images if i.bbox]
        groups: List[List[RawImage]] = []
        for img in placed:
            g_hit = [g for g in groups if any(
                not (img.bbox[2] + gap < o.bbox[0] or o.bbox[2] + gap < img.bbox[0] or
                     img.bbox[3] + gap < o.bbox[1] or o.bbox[3] + gap < img.bbox[1]) for o in g)]
            merged = [img]
            for g in g_hit:
                merged.extend(g); groups.remove(g)
            groups.append(merged)
        singles = [g[0] for g in groups if len(g) == 1] + [i for i in images if not i.bbox]
        clusters = [g for g in groups if len(g) > 1]
        return singles, clusters

    def _vector_figure(self, page, page_number, cap, all_caps, figs, avoid, source_file, idx) -> Figure:
        import pymupdf
        m = FIG_CAPTION_RE.match(cap.text)
        fid = f"fig-p{page_number}-{idx}"
        base = dict(id=fid, page=page_number, caption=cap.text, number=m.group(2))
        if self.render_vector:
            try:
                prev_bottom = max([c.bbox[3] for c in all_caps if c.bbox[3] < cap.bbox[1]] + [0])
                top_limit = max(prev_bottom, cap.bbox[1] - 380)
                blockers = avoid + [f.bbox for f in figs if f.bbox]
                rects = []
                for r in page.cluster_drawings():
                    rb = [r.x0, r.y0, r.x1, r.y1]
                    if rb[3] <= cap.bbox[1] + 2 and rb[1] >= top_limit and (rb[2] - rb[0]) > 20 \
                            and not any(_overlaps(rb, a) for a in blockers):
                        rects.append(rb)
                if rects:
                    # grow upwards from the drawing nearest the caption; stop at a vertical gap
                    rects.sort(key=lambda r: -r[3])
                    u = list(rects[0])
                    for r in rects[1:]:
                        if r[3] >= u[1] - 30:
                            u = [min(u[0], r[0]), min(u[1], r[1]), max(u[2], r[2]), max(u[3], r[3])]
                    if cap.bbox[1] - u[3] > 60:      # nearest drawing too far from the caption
                        rects = []
                if rects:
                    if (u[2] - u[0]) >= 40 and (u[3] - u[1]) >= 30:
                        clip = pymupdf.Rect(u[0] - 4, u[1] - 4, u[2] + 4, u[3] + 4) & page.rect
                        path = os.path.join(self.out_dir, f"{fid}-vector.png")
                        pix = page.get_pixmap(clip=clip, dpi=150)
                        pix.save(path)
                        bbox = [round(v, 2) for v in clip]
                        return Figure(**base, bbox=bbox, kind="vector_render", image_path=path,
                                      width_px=pix.width, height_px=pix.height, caption_link="drawings_above_caption",
                                      provenance=Provenance(source_file=source_file, page=page_number, bbox=bbox,
                                                            method="cluster_drawings+render", confidence=0.6))
            except Exception as e:
                logger.info("vector figure rendering failed on page %s: %s", page_number, e)
        return Figure(**base, bbox=None, kind="caption_only", caption_link="no_graphic_found",
                      provenance=Provenance(source_file=source_file, page=page_number, bbox=cap.bbox,
                                            method="caption_only"))
