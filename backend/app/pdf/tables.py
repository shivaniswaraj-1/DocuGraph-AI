"""Table region detection using pdfplumber (complements PyMuPDF extraction).

PyMuPDF provides text and typography; pdfplumber is used only to locate table
regions so that lines inside tables can be flagged (``TextLine.in_table``).

Known limitation: pdfplumber's default strategy detects *ruled* tables (with
drawn cell borders). Borderless tables are generally not detected. Rotated
pages are skipped.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Collection, Iterable

import pdfplumber

from app.pdf.schemas import BBox, TextLine

logger = logging.getLogger(__name__)


def detect_table_bboxes(pdf_bytes: bytes, page_numbers: Collection[int]) -> dict[int, list[BBox]]:
    """Return ``{page_number: [table bbox, ...]}`` for the requested pages.

    Table detection is auxiliary: failures are logged and yield no tables
    rather than aborting the whole extraction.
    """
    result: dict[int, list[BBox]] = {}
    if not page_numbers:
        return result
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for number in sorted(page_numbers):
                if not 1 <= number <= len(pdf.pages):
                    continue
                page = pdf.pages[number - 1]
                if (page.rotation or 0) % 360:
                    continue
                # Convert to page-relative coords (matches PyMuPDF page.rect origin).
                offset_x, offset_y = float(page.bbox[0]), float(page.bbox[1])
                boxes = []
                for table in page.find_tables():
                    x0, top, x1, bottom = table.bbox
                    boxes.append(
                        BBox(x0=x0 - offset_x, y0=top - offset_y, x1=x1 - offset_x, y1=bottom - offset_y)
                    )
                if boxes:
                    result[number] = boxes
    except Exception:  # noqa: BLE001 - auxiliary step, must not break extraction
        logger.warning("Table detection failed; continuing without table regions", exc_info=True)
    return result


def mark_lines_in_tables(lines: Iterable[TextLine], tables: list[BBox], tolerance: float = 1.0) -> None:
    """Set ``in_table`` on lines whose centre lies inside a table region."""
    for line in lines:
        cx, cy = line.bbox.x_center, line.bbox.y_center
        line.in_table = any(t.contains_point(cx, cy, tolerance) for t in tables)
