import pymupdf
import pytest

from app.pdf.errors import EncryptedPDFError, InvalidPDFError, OCRNotAvailableError
from app.pdf.extractor import ExtractionConfig, extract_document
from app.pdf.ocr import OCREngine, UnavailableOCREngine
from app.pdf.schemas import BBox, PageTextStatus, TextLine
from tests.pdf_factory import (
    A4,
    LETTER,
    LOREM,
    add_image,
    add_paragraph,
    add_ruled_table,
    add_text,
    new_page,
    to_bytes,
)


def _by_text(document) -> dict[str, TextLine]:
    return {line.text: line for line in document.lines}


# --------------------------------------------------------------------- fonts
@pytest.fixture
def font_variety_pdf() -> bytes:
    doc = pymupdf.open()
    page = new_page(doc)
    add_text(page, 72, 80, "Annual Report", size=24, font="hebo")
    add_text(page, 72, 120, "Introduction", size=14, font="hebo")
    add_text(page, 72, 145, "Regular body sentence.", size=11, font="helv")
    add_text(page, 72, 165, "Figure 1: An italic caption", size=9, font="heit")
    add_text(page, 72, 185, "Serif text line", size=11, font="tiro")
    add_text(page, 72, 205, "print('mono')", size=10, font="cour")
    return to_bytes(doc)


def test_typography_is_extracted_correctly(font_variety_pdf):
    lines = _by_text(extract_document(font_variety_pdf))
    expected = {
        # text: (size, family, bold, italic, mono)
        "Annual Report": (24.0, "Helvetica", True, False, False),
        "Introduction": (14.0, "Helvetica", True, False, False),
        "Regular body sentence.": (11.0, "Helvetica", False, False, False),
        "Figure 1: An italic caption": (9.0, "Helvetica", False, True, False),
        "Serif text line": (11.0, "Times", False, False, False),
        "print('mono')": (10.0, "Courier", False, False, True),
    }
    assert set(lines) == set(expected)
    for text, (size, family, bold, italic, mono) in expected.items():
        line = lines[text]
        assert line.font_size == size, text
        assert line.font_family == family, text
        assert (line.is_bold, line.is_italic, line.is_monospace) == (bold, italic, mono), text


def test_line_metadata_and_bbox(font_variety_pdf):
    document = extract_document(font_variety_pdf)
    title = _by_text(document)["Annual Report"]
    assert title.page_number == 1
    assert title.line_id == f"p1-b{title.block_number}-l{title.line_number}"
    assert title.bbox.x0 == pytest.approx(72.0, abs=0.5)
    # baseline at y=80: the bbox must straddle it. PyMuPDF line height is
    # (ascender - descender) * size = (1.07 + 0.307) * 24 ~= 33.05 for Helvetica-Bold.
    assert title.bbox.y0 < 80 < title.bbox.y1
    assert title.bbox.height == pytest.approx((1.07 + 0.307) * 24, abs=0.1)
    assert title.span_count == 1 and title.is_horizontal and title.source == "text_layer"
    assert [ln.reading_index for ln in document.lines] == list(range(len(document.lines)))


# --------------------------------------------------------------- multi-page
def test_multiple_pages_dimensions_and_empty_page():
    doc = pymupdf.open()
    add_text(new_page(doc, A4), 72, 100, "First page text that is long enough.")
    new_page(doc, A4)  # empty page
    add_text(new_page(doc, LETTER), 72, 100, "Third page text that is long enough.")
    document = extract_document(to_bytes(doc))

    assert document.page_count == 3
    assert [p.text_status for p in document.pages] == [
        PageTextStatus.TEXT,
        PageTextStatus.EMPTY,
        PageTextStatus.TEXT,
    ]
    assert (document.pages[0].width, document.pages[0].height) == A4
    assert (document.pages[2].width, document.pages[2].height) == LETTER
    assert document.pages[1].line_count == 0
    assert {ln.page_number for ln in document.lines} == {1, 3}
    assert document.lines_on_page(3)[0].text == "Third page text that is long enough."
    assert document.pages_needing_ocr == []


def test_doc_id_is_deterministic_and_source_name_from_path(tmp_path, font_variety_pdf):
    path = tmp_path / "sample.pdf"
    path.write_bytes(font_variety_pdf)
    a = extract_document(path)
    b = extract_document(font_variety_pdf)
    assert a.doc_id == b.doc_id and len(a.doc_id) == 16
    assert a.source_name == "sample.pdf"
    assert b.source_name == "<bytes>"


# ------------------------------------------------------------ invalid input
def test_not_a_pdf_raises():
    with pytest.raises(InvalidPDFError):
        extract_document(b"this is definitely not a pdf")


def test_empty_bytes_raises():
    with pytest.raises(InvalidPDFError):
        extract_document(b"")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_document(tmp_path / "missing.pdf")


def test_encrypted_pdf_raises():
    doc = pymupdf.open()
    add_text(new_page(doc), 72, 100, "Secret content here for testing.")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    doc.close()
    with pytest.raises(EncryptedPDFError):
        extract_document(data)


def test_max_pages_limit():
    doc = pymupdf.open()
    for _ in range(3):
        add_text(new_page(doc), 72, 100, "Some page text that is long enough.")
    with pytest.raises(InvalidPDFError):
        extract_document(to_bytes(doc), config=ExtractionConfig(max_pages=2))


# ------------------------------------------------------------- scanned/OCR
@pytest.fixture
def mixed_scan_pdf() -> bytes:
    doc = pymupdf.open()
    add_text(new_page(doc), 72, 100, "Digital page with a real text layer.")
    add_image(new_page(doc))  # scanned page, no text
    add_text(new_page(doc), 72, 100, "Another digital page with text.")
    return to_bytes(doc)


def test_scanned_page_reported_not_faked(mixed_scan_pdf):
    document = extract_document(mixed_scan_pdf)
    assert document.pages[1].text_status == PageTextStatus.NEEDS_OCR
    assert document.pages[1].ocr_applied is False
    assert document.lines_on_page(2) == []
    assert document.pages_needing_ocr == [2]


class RecordingOCREngine:
    """Test double that records calls. Not a real OCR engine."""

    name = "recording-test-double"

    def __init__(self) -> None:
        self.calls: list[int] = []

    def recognize(self, page: pymupdf.Page, page_number: int) -> list[TextLine]:
        self.calls.append(page_number)
        return [
            TextLine(
                line_id=f"p{page_number}-ocr-0",
                page_number=page_number,
                block_number=0,
                line_number=0,
                reading_index=0,
                text="stub ocr line",
                bbox=BBox(x0=72, y0=90, x1=200, y1=104),
                font_size=12,
                font_name="unknown",
                font_family="unknown",
                is_bold=False,
                is_italic=False,
                is_monospace=False,
                span_count=1,
            )
        ]


def test_ocr_engine_called_only_for_pages_needing_ocr(mixed_scan_pdf):
    engine = RecordingOCREngine()
    assert isinstance(engine, OCREngine)
    document = extract_document(mixed_scan_pdf, config=ExtractionConfig(ocr_engine=engine))
    assert engine.calls == [2]
    assert document.pages[1].ocr_applied is True
    assert [ln.source for ln in document.lines_on_page(2)] == ["ocr"]
    assert all(ln.source == "text_layer" for ln in document.lines_on_page(1))
    assert document.pages_needing_ocr == []


def test_unavailable_ocr_engine_fails_loudly(mixed_scan_pdf):
    with pytest.raises(OCRNotAvailableError):
        extract_document(mixed_scan_pdf, config=ExtractionConfig(ocr_engine=UnavailableOCREngine()))


# -------------------------------------------------------------------- tables
@pytest.fixture
def table_pdf() -> bytes:
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 72, 523, 140), LOREM)
    add_ruled_table(page, 72, 200, rows=3, cols=3)
    return to_bytes(doc)


def test_ruled_table_detected_and_lines_flagged(table_pdf):
    document = extract_document(table_pdf)
    tables = document.pages[0].table_bboxes
    assert len(tables) == 1
    t = tables[0]
    assert (t.x0, t.y0, t.x1, t.y1) == pytest.approx((72, 200, 372, 260), abs=1.0)
    cells = [ln for ln in document.lines if ln.text.startswith("r") and ln.text[1:2].isdigit()]
    assert len(cells) == 9 and all(ln.in_table for ln in cells)
    assert not any(ln.in_table for ln in document.lines if ln not in cells)


def test_table_detection_can_be_disabled(table_pdf):
    document = extract_document(table_pdf, config=ExtractionConfig(detect_tables=False))
    assert document.pages[0].table_bboxes == []
    assert not any(ln.in_table for ln in document.lines)


# ------------------------------------------------------------------- spacing
def test_space_before_and_after_match_bboxes():
    doc = pymupdf.open()
    page = new_page(doc)
    add_text(page, 72, 100, "First line of text")
    add_text(page, 72, 130, "Second line of text")
    add_text(page, 72, 145, "Third line of text")
    first, second, third = extract_document(to_bytes(doc)).lines

    assert first.space_before is None  # nothing above
    assert second.space_before == pytest.approx(second.bbox.y0 - first.bbox.y1, abs=0.01)
    assert first.space_after == pytest.approx(second.space_before, abs=0.01)
    # Tight leading: 11pt lines 15pt apart have bboxes that overlap slightly,
    # so the gap is clamped to 0 rather than reported as negative.
    assert third.bbox.y0 < second.bbox.y1
    assert third.space_before == 0.0
    assert second.space_before > third.space_before  # bigger visual gap is measured as bigger
    assert third.space_after is None
