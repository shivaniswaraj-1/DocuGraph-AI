"""Helpers that generate small test PDFs programmatically with PyMuPDF.

Fonts used are the PDF base-14 fonts:
helv = Helvetica, hebo = Helvetica-Bold, heit = Helvetica-Oblique,
tiro = Times-Roman, cour = Courier.
"""

from __future__ import annotations

import pymupdf

A4 = (595.0, 842.0)
LETTER = (612.0, 792.0)

LOREM = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor "
    "incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud "
    "exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. "
)


def new_page(doc: pymupdf.Document, size: tuple[float, float] = A4) -> pymupdf.Page:
    return doc.new_page(width=size[0], height=size[1])


def add_text(page: pymupdf.Page, x: float, y: float, text: str, *, size: float = 11, font: str = "helv", **kw) -> None:
    """Insert text with its baseline at (x, y)."""
    page.insert_text((x, y), text, fontname=font, fontsize=size, **kw)


def add_centered(page: pymupdf.Page, y: float, text: str, *, size: float = 11, font: str = "helv") -> None:
    width = pymupdf.get_text_length(text, fontname=font, fontsize=size)
    add_text(page, (page.rect.width - width) / 2, y, text, size=size, font=font)


def add_right_aligned(page: pymupdf.Page, right_x: float, y: float, text: str, *, size: float = 11, font: str = "helv") -> None:
    width = pymupdf.get_text_length(text, fontname=font, fontsize=size)
    add_text(page, right_x - width, y, text, size=size, font=font)


def add_paragraph(page: pymupdf.Page, rect: tuple[float, float, float, float], text: str, *, size: float = 11, font: str = "helv") -> None:
    """Justified paragraph wrapped inside ``rect``."""
    rc = page.insert_textbox(pymupdf.Rect(rect), text, fontname=font, fontsize=size, align=pymupdf.TEXT_ALIGN_JUSTIFY)
    assert rc >= 0, "paragraph text does not fit in the rectangle"


def add_image(page: pymupdf.Page, rect: tuple[float, float, float, float] | None = None) -> None:
    """Insert a plain grey raster image (simulates a scanned page)."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80), False)
    pix.clear_with(200)
    # keep_proportion=False: stretch to fill the rect exactly, like a page scan.
    page.insert_image(pymupdf.Rect(rect) if rect else page.rect, pixmap=pix, keep_proportion=False)


def add_ruled_table(page: pymupdf.Page, x: float, y: float, rows: int, cols: int, cell_w: float = 100, cell_h: float = 20) -> pymupdf.Rect:
    """Table with drawn cell borders and text 'r{row}c{col}' in each cell."""
    for r in range(rows):
        for c in range(cols):
            cell = pymupdf.Rect(x + c * cell_w, y + r * cell_h, x + (c + 1) * cell_w, y + (r + 1) * cell_h)
            page.draw_rect(cell, color=(0, 0, 0), width=0.8)
            add_text(page, cell.x0 + 4, cell.y1 - 6, f"r{r}c{c}", size=9)
    return pymupdf.Rect(x, y, x + cols * cell_w, y + rows * cell_h)


def to_bytes(doc: pymupdf.Document) -> bytes:
    data = doc.tobytes()
    doc.close()
    return data
