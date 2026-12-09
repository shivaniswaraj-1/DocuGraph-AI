"""Feature extraction pipeline: ExtractedDocument -> feature table.

Usage::

    from app.pdf.extractor import extract_document
    from app.features.pipeline import build_feature_frame

    frame = build_feature_frame(extract_document("paper.pdf"))

One row per text line, columns in the order of ``app.features.schema.ALL_COLUMNS``.

Missing-value policy (no NaNs are produced):
* no previous/next line on the page -> neighbour font size = own size,
  difference = 0, ``has_prev_line``/``has_next_line`` = 0
* no line above/below in the same column -> spacing = distance to the page
  edge, ``has_line_above``/``has_line_below`` = 0
* zero denominators (no body size, zero page size) -> neutral defaults
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import pandas as pd

from app.features.schema import ALL_COLUMNS, FEATURE_COLUMNS, validate_feature_frame
from app.features.stats import (
    DocumentStats,
    RepetitionFeatures,
    compute_document_stats,
    compute_repetition,
    style_key,
)
from app.features.text import compute_text_features
from app.pdf.schemas import Alignment, ExtractedDocument, PageInfo, TextLine


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if not denominator or not math.isfinite(denominator):
        return default
    result = numerator / denominator
    return result if math.isfinite(result) else default


def _typography(line: TextLine, stats: DocumentStats) -> dict[str, float]:
    family = line.font_family.lower()
    return {
        "font_size": line.font_size,
        "font_size_rel_mean": safe_div(line.font_size, stats.mean_font_size, 1.0),
        "font_size_rel_body": safe_div(line.font_size, stats.body_font_size, 1.0),
        "font_size_percentile": stats.font_size_percentile(line.font_size),
        "is_bold": float(line.is_bold),
        "is_italic": float(line.is_italic),
        "is_monospace": float(line.is_monospace),
        "font_family_is_body": float(family == stats.body_font_family),
        "font_family_frequency": safe_div(stats.family_counts.get(family, 0), stats.line_count),
    }


def _spatial(line: TextLine, page: PageInfo, index: int, page_line_count: int, body_size: float) -> dict[str, float]:
    w, h, b = page.width, page.height, line.bbox
    return {
        "x0_norm": safe_div(b.x0, w),
        "y0_norm": safe_div(b.y0, h),
        "x_center_norm": safe_div(b.x_center, w),
        "y_center_norm": safe_div(b.y_center, h),
        "dist_left_norm": safe_div(b.x0, w),
        "dist_right_norm": safe_div(w - b.x1, w),
        "dist_top_norm": safe_div(b.y0, h),
        "dist_bottom_norm": safe_div(h - b.y1, h),
        "width_pt": b.width,
        "height_pt": b.height,
        "width_norm": safe_div(b.width, w),
        "height_norm": safe_div(b.height, h),
        "align_left": float(line.alignment == Alignment.LEFT),
        "align_center": float(line.alignment == Alignment.CENTER),
        "align_right": float(line.alignment == Alignment.RIGHT),
        "indent_pt": line.indent_pt,
        "indent_rel": safe_div(line.indent_pt, body_size or line.font_size),
        "indentation_level": float(line.indentation_level),
        "page_position_rank": safe_div(index, page_line_count - 1),
        "is_horizontal": float(line.is_horizontal),
    }


def _contextual(
    line: TextLine,
    page: PageInfo,
    prev_line: TextLine | None,
    next_line: TextLine | None,
    stats: DocumentStats,
    repetition: RepetitionFeatures,
) -> dict[str, float]:
    prev_size = prev_line.font_size if prev_line else line.font_size
    next_size = next_line.font_size if next_line else line.font_size
    before = line.space_before if line.space_before is not None else max(0.0, line.bbox.y0)
    after = line.space_after if line.space_after is not None else max(0.0, page.height - line.bbox.y1)
    scale = stats.body_font_size or line.font_size
    return {
        "prev_font_size": prev_size,
        "next_font_size": next_size,
        "font_size_diff_prev": line.font_size - prev_size,
        "font_size_diff_next": line.font_size - next_size,
        "has_prev_line": float(prev_line is not None),
        "has_next_line": float(next_line is not None),
        "space_before_pt": before,
        "space_after_pt": after,
        "space_before_rel": safe_div(before, scale),
        "space_after_rel": safe_div(after, scale),
        "has_line_above": float(line.space_before is not None),
        "has_line_below": float(line.space_after is not None),
        "repeated_text_ratio": repetition.repeated_text_ratio,
        "repeated_same_position_ratio": repetition.repeated_same_position_ratio,
        "font_style_frequency": safe_div(stats.style_counts.get(style_key(line), 0), stats.line_count),
        "is_first_line_on_page": float(prev_line is None),
        "is_last_line_on_page": float(next_line is None),
        "in_table": float(line.in_table),
    }


def _metadata(document: ExtractedDocument, line: TextLine) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "line_id": line.line_id,
        "page_number": line.page_number,
        "block_number": line.block_number,
        "line_number": line.line_number,
        "reading_index": line.reading_index,
        "text": line.text,
        "font_name": line.font_name,
        "font_family": line.font_family,
        "alignment": line.alignment.value,
        "source": line.source,
        "x0": line.bbox.x0,
        "y0": line.bbox.y0,
        "x1": line.bbox.x1,
        "y1": line.bbox.y1,
    }


def build_feature_rows(document: ExtractedDocument) -> list[dict[str, Any]]:
    """One dict per line, containing metadata + all feature columns."""
    lines: Sequence[TextLine] = document.lines
    stats = compute_document_stats(lines)
    repetition = compute_repetition(lines, {p.page_number: p.height for p in document.pages})

    by_page: dict[int, list[TextLine]] = defaultdict(list)
    for line in lines:
        by_page[line.page_number].append(line)

    rows: list[dict[str, Any]] = []
    for page_number in sorted(by_page):
        page = document.page(page_number)
        page_lines = sorted(by_page[page_number], key=lambda ln: ln.reading_index)
        for i, line in enumerate(page_lines):
            prev_line = page_lines[i - 1] if i > 0 else None
            next_line = page_lines[i + 1] if i + 1 < len(page_lines) else None
            row = _metadata(document, line)
            row.update(_typography(line, stats))
            row.update(_spatial(line, page, i, len(page_lines), stats.body_font_size))
            row.update(compute_text_features(line.text))
            row.update(_contextual(line, page, prev_line, next_line, stats, repetition[line.line_id]))
            rows.append(row)
    return rows


def build_feature_frame(document: ExtractedDocument) -> pd.DataFrame:
    """Feature table with validated columns and float64 feature dtypes."""
    frame = pd.DataFrame(build_feature_rows(document), columns=list(ALL_COLUMNS))
    frame[list(FEATURE_COLUMNS)] = frame[list(FEATURE_COLUMNS)].astype("float64")
    validate_feature_frame(frame)
    return frame
