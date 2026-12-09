import pymupdf
import pytest

from app.pdf.extractor import extract_document
from app.pdf.layout import classify_alignment
from app.pdf.schemas import Alignment
from tests.pdf_factory import LOREM, add_centered, add_paragraph, add_right_aligned, add_text, new_page, to_bytes


@pytest.mark.parametrize(
    ("left", "right", "width", "expected"),
    [
        (0, 0, 450, Alignment.LEFT),  # full-width / justified
        (0, 200, 250, Alignment.LEFT),  # ragged right
        (150, 150, 150, Alignment.CENTER),
        (150, 160, 140, Alignment.CENTER),  # within tolerance
        (300, 0, 150, Alignment.RIGHT),  # page / equation number
        (30, 200, 220, Alignment.LEFT),  # indented line
        # Regressions from real PDFs (ResNet p12, BERT p14): justified paragraph
        # first line indented ~1 em, flush right -> LEFT, not CENTER or RIGHT.
        (12, 0, 224, Alignment.LEFT),
        (10.9, 0, 207, Alignment.LEFT),
    ],
)
def test_classify_alignment(left, right, width, expected):
    assert classify_alignment(left, right, tolerance=6.0, line_width=width) == expected


def test_alignment_single_column():
    doc = pymupdf.open()
    page = new_page(doc)
    add_centered(page, 60, "Centered Title", size=20, font="hebo")
    add_right_aligned(page, 523, 90, "9 December 2026", size=10)
    add_paragraph(page, (72, 110, 523, 260), LOREM * 2)
    lines = extract_document(to_bytes(doc)).lines

    by_text = {ln.text: ln for ln in lines}
    assert by_text["Centered Title"].alignment == Alignment.CENTER
    assert by_text["9 December 2026"].alignment == Alignment.RIGHT
    body = [ln for ln in lines if ln.font_size == 11]
    assert len(body) >= 4
    assert all(ln.alignment == Alignment.LEFT for ln in body)


@pytest.fixture
def two_column_page_lines():
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 60, 523, 130), LOREM)  # full-width "abstract"
    add_paragraph(page, (72, 150, 290, 450), LOREM * 2)  # left column
    add_paragraph(page, (305, 150, 523, 450), LOREM * 2)  # right column
    lines = extract_document(to_bytes(doc)).lines
    left = sorted((ln for ln in lines if ln.bbox.y0 > 145 and ln.bbox.x1 < 300), key=lambda ln: ln.bbox.y0)
    right = sorted((ln for ln in lines if ln.bbox.y0 > 145 and ln.bbox.x0 > 300), key=lambda ln: ln.bbox.y0)
    return left, right


def test_two_column_lines_extracted(two_column_page_lines):
    left, right = two_column_page_lines
    assert len(left) >= 5 and len(right) >= 5
    assert len(left) == len(right)  # same text, same width


def test_two_column_alignment_is_column_relative(two_column_page_lines):
    left, right = two_column_page_lines
    # Without column awareness, right-column lines would look right-aligned/indented.
    assert all(ln.alignment == Alignment.LEFT for ln in left + right)
    assert all(ln.indentation_level == 0 for ln in left)


def test_two_column_spacing_stays_inside_column(two_column_page_lines):
    left, right = two_column_page_lines
    for column in (left, right):
        for above, line in zip(column, column[1:]):
            assert line.space_before == pytest.approx(line.bbox.y0 - above.bbox.y1, abs=0.01)
        assert column[-1].space_after is None


def test_indentation_levels():
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 60, 523, 120), LOREM)
    add_text(page, 90, 140, "- first item")
    add_text(page, 90, 156, "- second item")
    add_text(page, 108, 172, "- nested item a")
    add_text(page, 108, 188, "- nested item b")
    add_paragraph(page, (72, 200, 523, 260), LOREM)
    lines = extract_document(to_bytes(doc)).lines
    levels = {ln.text: ln.indentation_level for ln in lines if ln.text.startswith("- ")}
    assert levels == {"- first item": 1, "- second item": 1, "- nested item a": 2, "- nested item b": 2}
    body = [ln for ln in lines if not ln.text.startswith("- ")]
    assert all(ln.indentation_level == 0 for ln in body)
    first = next(ln for ln in lines if ln.text == "- first item")
    assert first.indent_pt == pytest.approx(18.0, abs=0.5)
