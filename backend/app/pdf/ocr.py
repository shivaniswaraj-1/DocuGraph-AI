"""OCR fallback interface.

No OCR engine is integrated yet (Tesseract / PaddleOCR come in a later phase).
This module only defines the contract an engine must satisfy, so that it can
be plugged into :func:`app.pdf.extractor.extract_document` without changing
the extractor.

Pages flagged ``needs_ocr`` are reported with ``ocr_applied=False`` and no
lines until a real engine is supplied.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pymupdf

from app.pdf.errors import OCRNotAvailableError
from app.pdf.schemas import TextLine


@runtime_checkable
class OCREngine(Protocol):
    """Contract for OCR engines.

    ``recognize`` receives the PyMuPDF page (engines typically render it with
    ``page.get_pixmap(dpi=300)``) and must return lines in page coordinates
    (points, top-left origin) with ``source="ocr"`` and ``page_number`` set.
    """

    name: str

    def recognize(self, page: pymupdf.Page, page_number: int) -> list[TextLine]: ...


class UnavailableOCREngine:
    """Placeholder that fails loudly instead of returning fake text."""

    name = "unavailable"

    def recognize(self, page: pymupdf.Page, page_number: int) -> list[TextLine]:
        raise OCRNotAvailableError(
            f"Page {page_number} needs OCR, but no OCR engine is installed/configured."
        )
