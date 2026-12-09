import pymupdf
import pytest

from app.pdf.scanned import analyze_page, classify_page, garbage_ratio
from app.pdf.schemas import PageTextStatus
from tests.pdf_factory import LOREM, add_image, add_text, new_page


@pytest.mark.parametrize(
    ("chars", "garbage", "coverage", "expected"),
    [
        (500, 0.0, 0.0, PageTextStatus.TEXT),
        (500, 0.0, 1.0, PageTextStatus.TEXT),  # searchable scan: image + good text layer
        (0, 0.0, 1.0, PageTextStatus.NEEDS_OCR),  # pure scan
        (5, 0.0, 0.9, PageTextStatus.NEEDS_OCR),  # scan with a few stray chars
        (500, 0.8, 1.0, PageTextStatus.NEEDS_OCR),  # scan with garbage text layer
        (500, 0.8, 0.0, PageTextStatus.NEEDS_OCR),  # broken font encoding
        (0, 0.0, 0.0, PageTextStatus.EMPTY),
        (0, 0.0, 0.1, PageTextStatus.EMPTY),  # small logo only
        (9, 0.0, 0.0, PageTextStatus.TEXT),  # short divider page, e.g. "Part II"
    ],
)
def test_classify_page(chars, garbage, coverage, expected):
    assert classify_page(chars, garbage, coverage) == expected


def test_garbage_ratio():
    assert garbage_ratio("") == 0.0
    assert garbage_ratio("hello") == 0.0
    assert garbage_ratio("ab��") == pytest.approx(0.5)
    assert garbage_ratio("a") == pytest.approx(0.5)  # private-use glyph
    assert garbage_ratio("a b \n�") == pytest.approx(1 / 3)  # whitespace ignored


def _analyze(build) -> object:
    doc = pymupdf.open()
    page = new_page(doc)
    build(page)
    result = analyze_page(page)
    doc.close()
    return result


def test_digital_text_page():
    result = _analyze(lambda p: add_text(p, 72, 100, LOREM[:80]))
    assert result.status == PageTextStatus.TEXT
    assert result.char_count == len("".join(LOREM[:80].split()))
    assert result.image_coverage == 0.0


def test_blank_page_is_empty():
    result = _analyze(lambda p: None)
    assert result.status == PageTextStatus.EMPTY
    assert result.char_count == 0


def test_full_page_image_needs_ocr():
    result = _analyze(add_image)
    assert result.status == PageTextStatus.NEEDS_OCR
    assert result.image_coverage == pytest.approx(1.0)


def test_quarter_page_image_coverage():
    result = _analyze(lambda p: add_image(p, (0, 0, p.rect.width / 2, p.rect.height / 2)))
    assert result.image_coverage == pytest.approx(0.25, abs=0.01)
    assert result.status == PageTextStatus.EMPTY  # 25% < 30% threshold, no text


def test_searchable_scan_with_invisible_text_layer_is_not_ocr():
    def build(page):
        add_image(page)
        add_text(page, 72, 100, LOREM[:80], render_mode=3)  # invisible OCR-style text

    result = _analyze(build)
    assert result.status == PageTextStatus.TEXT
    assert result.image_coverage == pytest.approx(1.0)
