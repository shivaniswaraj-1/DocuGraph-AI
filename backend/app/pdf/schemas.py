"""Typed output schema of the PDF extraction stage.

Coordinates follow PyMuPDF conventions: points (1/72 inch), origin at the
top-left corner of the page, y growing downwards. Page numbers are 1-based.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PageTextStatus(StrEnum):
    """Whether a page has a usable text layer."""

    TEXT = "text"  # usable embedded text layer
    NEEDS_OCR = "needs_ocr"  # image-based / unusable text: OCR required
    EMPTY = "empty"  # no text and no significant images


class Alignment(StrEnum):
    """Horizontal alignment of a line relative to its text column."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class BBox(BaseModel):
    """Axis-aligned bounding box in PDF points."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _validate(self) -> BBox:
        coords = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(v) for v in coords):
            raise ValueError("BBox coordinates must be finite numbers")
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("BBox requires x0 <= x1 and y0 <= y1")
        return self

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> BBox:
        x0, y0, x1, y1 = (float(v) for v in values)
        return cls(x0=x0, y0=y0, x1=x1, y1=y1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def x_center(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2

    def horizontal_overlap(self, other: BBox) -> float:
        """Width (pt) of the horizontal overlap with ``other``; 0 if disjoint."""
        return max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))

    def contains_point(self, x: float, y: float, tolerance: float = 0.0) -> bool:
        return (
            self.x0 - tolerance <= x <= self.x1 + tolerance
            and self.y0 - tolerance <= y <= self.y1 + tolerance
        )


class TextLine(BaseModel):
    """One visual line of text with its typography and layout attributes.

    Typography is taken from the line's *dominant* span (the span with the most
    non-whitespace characters); bold/italic are true when at least half of
    the line's characters are bold/italic.
    """

    line_id: str
    page_number: int = Field(ge=1)
    block_number: int = Field(ge=0)
    line_number: int = Field(ge=0, description="Index of the line inside its block")
    reading_index: int = Field(ge=0, description="Extraction order within the page")
    text: str
    bbox: BBox
    font_size: float = Field(gt=0)
    font_name: str
    font_family: str
    is_bold: bool
    is_italic: bool
    is_monospace: bool
    span_count: int = Field(ge=1)
    is_horizontal: bool = True
    source: Literal["text_layer", "ocr"] = "text_layer"

    # Filled by the layout preprocessing step (app.pdf.layout).
    alignment: Alignment = Alignment.LEFT
    indent_pt: float = 0.0
    indentation_level: int = 0
    space_before: float | None = None  # gap (pt) to nearest line above in same column
    space_after: float | None = None  # gap (pt) to nearest line below in same column
    in_table: bool = False


class PageInfo(BaseModel):
    """Page-level metadata, including scanned-page analysis."""

    page_number: int = Field(ge=1)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    rotation: int = 0
    text_status: PageTextStatus
    char_count: int = Field(ge=0, description="Non-whitespace characters in text layer")
    garbage_ratio: float = Field(ge=0, le=1)
    image_coverage: float = Field(ge=0, le=1)
    ocr_applied: bool = False
    line_count: int = Field(ge=0, default=0)
    table_bboxes: list[BBox] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    """Complete result of extracting one PDF."""

    doc_id: str
    source_name: str
    page_count: int = Field(ge=0)
    pages: list[PageInfo]
    lines: list[TextLine]

    @property
    def pages_needing_ocr(self) -> list[int]:
        """Pages that need OCR and have not had it applied."""
        return [
            p.page_number
            for p in self.pages
            if p.text_status == PageTextStatus.NEEDS_OCR and not p.ocr_applied
        ]

    def lines_on_page(self, page_number: int) -> list[TextLine]:
        return [line for line in self.lines if line.page_number == page_number]

    def page(self, page_number: int) -> PageInfo:
        return self.pages[page_number - 1]
