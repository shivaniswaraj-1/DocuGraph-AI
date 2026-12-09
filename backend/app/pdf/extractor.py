"""PDF extraction engine (PyMuPDF primary, pdfplumber for table regions).

Usage::

    from app.pdf.extractor import extract_document
    document = extract_document("paper.pdf")

Pipeline per document:
1. Validate and open the PDF (rejects non-PDF, empty and password-protected input).
2. For every page, analyse the text layer (scanned-page detection).
3. Pages with usable text -> line extraction with typography from PyMuPDF.
   Pages that need OCR -> optional OCR engine, otherwise reported, not faked.
4. Layout preprocessing (alignment, indentation, spacing) per page.
5. Optional table-region detection with pdfplumber.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from app.pdf.errors import EncryptedPDFError, InvalidPDFError, PDFExtractionError
from app.pdf.fonts import font_family, normalize_font_name, resolve_font_size, span_attributes
from app.pdf.layout import compute_page_layout
from app.pdf.ocr import OCREngine
from app.pdf.scanned import ScanThresholds, analyze_page
from app.pdf.schemas import BBox, ExtractedDocument, PageInfo, PageTextStatus, TextLine
from app.pdf.tables import detect_table_bboxes, mark_lines_in_tables

logger = logging.getLogger(__name__)

# "dict" output without embedded image bytes (we only need text here).
_TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES

# Row-fragment merging thresholds, chosen from measurements on real PDFs
# (BERT, ResNet, NIST AI RMF, Think Python): within one PyMuPDF block,
# justified word gaps and "section number + title" gaps are < 1.5 em, while
# table cells, author rows and right-aligned page numbers are wider.
MAX_FRAGMENT_GAP_EM = 1.5
BASELINE_TOLERANCE_EM = 0.2


@dataclass(frozen=True)
class ExtractionConfig:
    detect_tables: bool = True
    scan_thresholds: ScanThresholds = field(default_factory=ScanThresholds)
    ocr_engine: OCREngine | None = None
    max_pages: int | None = None  # safety limit; None = no limit


def _load_bytes(source: str | Path | bytes) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "<bytes>"
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    return path.read_bytes(), path.name


def _open_pdf(data: bytes) -> pymupdf.Document:
    if not data:
        raise InvalidPDFError("Input is empty")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several internal exception types
        raise InvalidPDFError(f"Not a readable PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise EncryptedPDFError("PDF is password protected")
    if doc.page_count == 0:
        doc.close()
        raise InvalidPDFError("PDF has no pages")
    return doc


def _line_bbox(raw_line: Mapping[str, Any], spans: list[Mapping[str, Any]]) -> BBox | None:
    for candidate in [raw_line.get("bbox"), *[s.get("bbox") for s in spans]]:
        try:
            return BBox.from_sequence(candidate)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    return None


def _build_line(
    raw_line: Mapping[str, Any],
    *,
    page_number: int,
    block_number: int,
    line_number: int,
    reading_index: int,
) -> TextLine | None:
    """Convert one PyMuPDF line dict into a TextLine (None if it has no text)."""
    all_spans = raw_line.get("spans") or []
    text = " ".join("".join(s.get("text", "") for s in all_spans).split())
    spans = [s for s in all_spans if (s.get("text") or "").strip()]
    if not text or not spans:
        return None
    bbox = _line_bbox(raw_line, spans)
    if bbox is None:
        logger.debug("Skipping line with invalid bbox on page %s", page_number)
        return None

    weights = [len("".join(s["text"].split())) for s in spans]
    total = sum(weights)
    dominant = spans[max(range(len(spans)), key=weights.__getitem__)]
    attrs = [span_attributes(s) for s in spans]
    bold_chars = sum(w for w, a in zip(weights, attrs) if a[0])
    italic_chars = sum(w for w, a in zip(weights, attrs) if a[1])
    mono_chars = sum(w for w, a in zip(weights, attrs) if a[2])

    direction = raw_line.get("dir") or (1.0, 0.0)
    raw_font = dominant.get("font")
    return TextLine(
        line_id=f"p{page_number}-b{block_number}-l{line_number}",
        page_number=page_number,
        block_number=block_number,
        line_number=line_number,
        reading_index=reading_index,
        text=text,
        bbox=bbox,
        font_size=resolve_font_size(dominant.get("size"), fallback=bbox.height),
        font_name=normalize_font_name(raw_font),
        font_family=font_family(raw_font),
        is_bold=bold_chars * 2 >= total,
        is_italic=italic_chars * 2 >= total,
        is_monospace=mono_chars * 2 >= total,
        span_count=len(spans),
        is_horizontal=abs(float(direction[1])) < 1e-3 and float(direction[0]) > 0,
    )


def _baseline(raw_line: Mapping[str, Any]) -> float | None:
    """Baseline y of the first non-blank span (robust to superscripts)."""
    for span in raw_line.get("spans") or []:
        if (span.get("text") or "").strip():
            origin = span.get("origin")
            if origin is not None:
                return float(origin[1])
    bbox = raw_line.get("bbox")
    return float(bbox[3]) if bbox else None


def _line_font_size(raw_line: Mapping[str, Any]) -> float:
    sizes = [float(s.get("size") or 0) for s in raw_line.get("spans") or [] if (s.get("text") or "").strip()]
    return max(sizes, default=0.0)


def _center_in_tables(bbox: Sequence[float], tables: Sequence[BBox]) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return any(t.contains_point(cx, cy, tolerance=1.0) for t in tables)


def _is_row_fragment(left: Mapping[str, Any], right: Mapping[str, Any], tables: Sequence[BBox]) -> bool:
    """True when ``right`` continues ``left`` on the same visual line."""
    lb, rb = left.get("bbox"), right.get("bbox")
    if not lb or not rb or left.get("dir", (1, 0)) != right.get("dir", (1, 0)):
        return False
    size = max(_line_font_size(left), _line_font_size(right))
    base_l, base_r = _baseline(left), _baseline(right)
    if size <= 0 or base_l is None or base_r is None:
        return False
    if abs(base_l - base_r) > BASELINE_TOLERANCE_EM * size:
        return False
    gap = rb[0] - lb[2]
    if not -0.5 <= gap < MAX_FRAGMENT_GAP_EM * size:
        return False
    return not (_center_in_tables(lb, tables) or _center_in_tables(rb, tables))


def merge_row_fragments(raw_lines: Sequence[Mapping[str, Any]], tables: Sequence[BBox] = ()) -> list[dict[str, Any]]:
    """Merge consecutive PyMuPDF lines of one block that form one visual line.

    PyMuPDF splits a visual line wherever justification stretches a word gap
    (e.g. "The | LATEX | source | for ..." in a LaTeX book, or
    "powerful. | It obtains ..." in a two-column paper). Fragments are
    merged with a single space when they share a baseline and are separated
    by < MAX_FRAGMENT_GAP_EM. Lines inside table regions are never merged,
    so table cells stay separate.
    """
    merged: list[dict[str, Any]] = []
    for raw in raw_lines:
        if not "".join(s.get("text", "") for s in raw.get("spans") or []).strip():
            continue
        if merged and _is_row_fragment(merged[-1], raw, tables):
            prev = merged[-1]
            pb, rb = prev["bbox"], raw["bbox"]
            prev["bbox"] = (min(pb[0], rb[0]), min(pb[1], rb[1]), max(pb[2], rb[2]), max(pb[3], rb[3]))
            prev["spans"] = [*prev["spans"], {"text": " "}, *raw["spans"]]
        else:
            merged.append({**raw, "spans": list(raw.get("spans") or [])})
    return merged


def extract_page_lines(page: pymupdf.Page, page_number: int, tables: Sequence[BBox] = ()) -> list[TextLine]:
    """Extract text lines (in PyMuPDF's native reading order) from one page."""
    page_dict = page.get_text("dict", flags=_TEXT_FLAGS)
    lines: list[TextLine] = []
    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        block_number = int(block.get("number", 0))
        for line_number, raw_line in enumerate(merge_row_fragments(block.get("lines", []), tables)):
            line = _build_line(
                raw_line,
                page_number=page_number,
                block_number=block_number,
                line_number=line_number,
                reading_index=len(lines),
            )
            if line is not None:
                lines.append(line)
    return lines


def _run_ocr(engine: OCREngine, page: pymupdf.Page, page_number: int) -> list[TextLine]:
    try:
        lines = engine.recognize(page, page_number)
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(f"OCR engine '{engine.name}' failed on page {page_number}: {exc}") from exc
    for index, line in enumerate(lines):
        line.source = "ocr"
        line.page_number = page_number
        line.reading_index = index
    return lines


def extract_document(
    source: str | Path | bytes,
    *,
    source_name: str | None = None,
    config: ExtractionConfig | None = None,
) -> ExtractedDocument:
    """Extract all pages of a PDF into an :class:`ExtractedDocument`."""
    config = config or ExtractionConfig()
    data, default_name = _load_bytes(source)
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    pages: list[PageInfo] = []
    lines_by_page: dict[int, list[TextLine]] = {}

    with _open_pdf(data) as doc:
        page_total = doc.page_count
        if config.max_pages is not None and page_total > config.max_pages:
            raise InvalidPDFError(f"PDF has {page_total} pages; limit is {config.max_pages}")

        analyses = [analyze_page(doc[i], config.scan_thresholds) for i in range(page_total)]
        # Tables first: fragment merging and layout both treat table text separately.
        tables_by_page: dict[int, list[BBox]] = {}
        if config.detect_tables:
            text_pages = {i + 1 for i, a in enumerate(analyses) if a.status == PageTextStatus.TEXT}
            tables_by_page = detect_table_bboxes(data, text_pages)

        for index in range(page_total):
            page = doc[index]
            page_number = index + 1
            analysis = analyses[index]
            tables = tables_by_page.get(page_number, [])
            lines: list[TextLine] = []
            ocr_applied = False

            if analysis.status == PageTextStatus.TEXT:
                lines = extract_page_lines(page, page_number, tables)
                mark_lines_in_tables(lines, tables)
            elif analysis.status == PageTextStatus.NEEDS_OCR:
                if config.ocr_engine is not None:
                    lines = _run_ocr(config.ocr_engine, page, page_number)
                    ocr_applied = True
                else:
                    logger.info("Page %s needs OCR; no OCR engine configured", page_number)

            lines_by_page[page_number] = lines
            pages.append(
                PageInfo(
                    page_number=page_number,
                    width=page.rect.width,
                    height=page.rect.height,
                    rotation=page.rotation,
                    text_status=analysis.status,
                    char_count=analysis.char_count,
                    garbage_ratio=analysis.garbage_ratio,
                    image_coverage=analysis.image_coverage,
                    ocr_applied=ocr_applied,
                    line_count=len(lines),
                    table_bboxes=tables if lines else [],
                )
            )

    all_lines: list[TextLine] = []
    for page_info in pages:
        page_lines = lines_by_page[page_info.page_number]
        compute_page_layout(page_lines, page_info.width)
        all_lines.extend(page_lines)

    return ExtractedDocument(
        doc_id=doc_id,
        source_name=source_name or default_name,
        page_count=len(pages),
        pages=pages,
        lines=all_lines,
    )
