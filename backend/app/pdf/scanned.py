"""Scanned-page detection: decide whether a page has a usable text layer.

A page is classified from three measurements:

* ``char_count``     - non-whitespace characters in the embedded text layer
* ``garbage_ratio``  - share of those characters that are unusable
  (U+FFFD replacement chars, private-use / control / unassigned code points),
  which typically indicates a broken font encoding
* ``image_coverage`` - share of the page area covered by raster images

Invisible OCR text layers (common in "searchable" scans) count as usable text,
so such pages are NOT sent to OCR again.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import pymupdf

from app.pdf.schemas import PageTextStatus

_UNUSABLE_CATEGORIES = {"Co", "Cn", "Cc", "Cs"}


@dataclass(frozen=True)
class ScanThresholds:
    """Tunable thresholds for scanned-page detection."""

    min_chars: int = 20
    max_garbage_ratio: float = 0.3
    min_image_coverage: float = 0.3


@dataclass(frozen=True)
class PageTextAnalysis:
    char_count: int
    garbage_ratio: float
    image_coverage: float
    status: PageTextStatus


def garbage_ratio(text: str) -> float:
    """Fraction of non-whitespace characters that are unusable."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    bad = sum(1 for c in chars if c == "�" or unicodedata.category(c) in _UNUSABLE_CATEGORIES)
    return bad / len(chars)


def classify_page(
    char_count: int,
    garbage: float,
    image_coverage: float,
    thresholds: ScanThresholds = ScanThresholds(),
) -> PageTextStatus:
    """Pure decision rule (kept separate so it can be unit-tested directly)."""
    text_unusable = char_count < thresholds.min_chars or garbage > thresholds.max_garbage_ratio
    if image_coverage >= thresholds.min_image_coverage and text_unusable:
        return PageTextStatus.NEEDS_OCR
    if char_count == 0:
        return PageTextStatus.EMPTY
    if garbage > thresholds.max_garbage_ratio:
        return PageTextStatus.NEEDS_OCR
    # A few clean characters and no big image (e.g. a "Part II" divider page).
    return PageTextStatus.TEXT


def image_coverage(page: pymupdf.Page) -> float:
    """Approximate share of the page covered by images (capped at 1.0).

    Overlapping images are summed, so the value is an upper bound.
    """
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return 0.0
    covered = 0.0
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) & page_rect
        if not rect.is_empty:
            covered += rect.width * rect.height
    return min(1.0, covered / page_area)


def analyze_page(page: pymupdf.Page, thresholds: ScanThresholds = ScanThresholds()) -> PageTextAnalysis:
    text = page.get_text("text")
    chars = sum(1 for c in text if not c.isspace())
    garbage = garbage_ratio(text)
    coverage = image_coverage(page)
    status = classify_page(chars, garbage, coverage, thresholds)
    return PageTextAnalysis(chars, garbage, coverage, status)
