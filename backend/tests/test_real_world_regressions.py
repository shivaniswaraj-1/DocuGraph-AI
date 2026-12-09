"""Regression tests for defects found while validating real-world PDFs.

The original PDFs are not redistributable (arXiv licence) and live in the
git-ignored data folder, so each test reproduces the *measured geometry* of
the real case synthetically. Source of every case is noted in its docstring.
"""

import pymupdf
import pytest

from app.pdf.extractor import extract_document, merge_row_fragments
from app.pdf.schemas import Alignment, BBox
from tests.pdf_factory import LOREM, add_paragraph, add_text, new_page, to_bytes

LETTER = (612.0, 792.0)


def _raw(text, x0, x1, *, baseline=248.0, size=9.0, top=239.6, bottom=248.5):
    """Minimal PyMuPDF 'line' dict."""
    return {
        "bbox": (x0, top, x1, bottom),
        "dir": (1.0, 0.0),
        "spans": [{"text": text, "size": size, "font": "URWPalladioL-Roma", "flags": 4, "origin": (x0, baseline)}],
    }


def _merged_texts(raw_lines, tables=()):
    return [" ".join("".join(s["text"] for s in ln["spans"]).split()) for ln in merge_row_fragments(raw_lines, tables)]


# ------------------------------------------------------------ fragment merge
def test_justified_word_fragments_are_merged():
    """Think Python p4: 'The LATEX source for this book ...' came out one word
    per line (word gaps ~10 pt = 1.1 em at 9 pt)."""
    words = [("The", 86.4, 101.4), ("LATEX", 111.5, 132.2), ("source", 142.3, 168.1), ("for", 178.2, 189.7), ("this", 199.8, 214.3)]
    raw = [_raw(t, a, b) for t, a, b in words]
    raw[1]["bbox"] = (111.5, 239.6, 132.2, 250.6)  # superscript 'A' enlarges bbox
    assert _merged_texts(raw) == ["The LATEX source for this"]


def test_merged_bbox_is_union_of_fragments():
    merged = merge_row_fragments([_raw("The", 86.4, 101.4), _raw("LATEX", 111.5, 132.2)])
    assert len(merged) == 1
    assert merged[0]["bbox"] == (86.4, 239.6, 132.2, 248.5)


def test_sentence_split_in_justified_column_is_merged():
    """BERT p1: 'powerful.' | 'It obtains new state-of-the-art re-' (gap 8 pt at 10 pt)."""
    raw = [_raw("powerful.", 89.0, 127.2, size=10, baseline=449.0), _raw("It obtains new state-of-the-art re-", 135.2, 273.3, size=10, baseline=449.0)]
    assert _merged_texts(raw) == ["powerful. It obtains new state-of-the-art re-"]


def test_author_row_is_not_merged():
    """ResNet p1: author names on one row are 27 pt (2.2 em) apart: keep separate."""
    raw = [_raw("Kaiming He", 136.4, 195.2, size=12), _raw("Xiangyu Zhang", 222.1, 296.8, size=12)]
    assert _merged_texts(raw) == ["Kaiming He", "Xiangyu Zhang"]


def test_different_baselines_are_not_merged():
    raw = [_raw("first line", 86.4, 140.0, baseline=248.0), _raw("next line", 150.0, 200.0, baseline=259.0)]
    assert _merged_texts(raw) == ["first line", "next line"]


def test_table_cells_are_not_merged():
    """BERT p6 table cells ('Answering' | 'Dataset', ~1 em apart) must stay separate
    when they lie inside a detected table region."""
    raw = [_raw("Answering", 100.0, 140.0), _raw("Dataset", 149.0, 180.0)]
    table = [BBox(x0=90, y0=230, x1=300, y1=260)]
    assert _merged_texts(raw, table) == ["Answering", "Dataset"]
    assert _merged_texts(raw) == ["Answering Dataset"]  # same gap outside a table merges


def test_blank_fragments_are_dropped():
    assert _merged_texts([_raw("   ", 80, 85), _raw("word", 86.4, 101.4)]) == ["word"]


# ------------------------------------------------------------------- layout
def _two_column_letter_page(page):
    add_paragraph(page, (50, 150, 290, 500), LOREM * 3, size=10)
    add_paragraph(page, (310, 150, 545, 500), LOREM * 3, size=10)


def test_title_centred_over_columns_but_not_on_page_is_center():
    """ResNet p1: title centred over the text block (x_center 297.6) while the
    letter page centre is 306 -> was RIGHT."""
    doc = pymupdf.open()
    page = new_page(doc, LETTER)
    _two_column_letter_page(page)
    title = "Deep Residual Learning for Image Recognition"
    width = pymupdf.get_text_length(title, fontname="hebo", fontsize=14)
    add_text(page, (50 + 545) / 2 - width / 2, 110, title, size=14, font="hebo")
    line = next(ln for ln in extract_document(to_bytes(doc)).lines if ln.text == title)
    assert abs(line.bbox.x_center - 306) > 6  # genuinely off the page centre
    assert line.alignment == Alignment.CENTER


def test_indented_first_line_of_justified_paragraph_is_left():
    """ResNet p12 / BERT p14: paragraph start indented ~1 em, flush right -> was CENTER."""
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 72, 523, 200), LOREM * 2)
    words, text = LOREM.split(), ""
    while pymupdf.get_text_length(text + " " + words[0], fontsize=11) < 440:
        text = (text + " " + words.pop(0)).strip()
    width = pymupdf.get_text_length(text, fontsize=11)
    add_text(page, 523 - width, 230, text)  # flush right, left gap = 451 - width
    add_paragraph(page, (72, 235, 523, 330), LOREM * 2)
    line = next(ln for ln in extract_document(to_bytes(doc)).lines if ln.text == text)
    assert 6 < line.bbox.x0 - 72 < 25
    assert line.alignment == Alignment.LEFT


def test_column_edge_not_hijacked_by_nearby_table_column_or_full_width_caption():
    """BERT p6: right-column body at x0=307.3, borderless-table numbers at
    x0=308.8 and a full-width caption at x0=72 -> body was RIGHT with indent 235 pt."""
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 60, 523, 115), LOREM)  # full-width caption (2+ lines at x0=72)
    for i, value in enumerate(["93.2", "90.4", "91.3"]):  # number column 1.5 pt right of body edge
        add_text(page, 308.8, 130 + 12 * i, value, size=10)
    add_paragraph(page, (307.3, 170, 525.5, 400), LOREM * 2, size=10.9)
    body = [ln for ln in extract_document(to_bytes(doc)).lines if ln.bbox.y0 > 165 and ln.bbox.x0 > 300]
    assert len(body) >= 5
    assert all(ln.alignment == Alignment.LEFT for ln in body)
    assert all(ln.indent_pt < 3 for ln in body)
    assert all(ln.indentation_level == 0 for ln in body)


def test_long_toc_entry_on_shared_edge_is_left():
    """NIST AI RMF p4: '1.1 Understanding and Addressing Risks, ...' (longest
    entry at the subsection edge x0=107.6) was CENTER."""
    doc = pymupdf.open()
    page = new_page(doc)
    entries = [
        (90.0, "1 Framing Risk"),
        (107.6, "1.1 Understanding and Addressing Risks, Impacts, and Harms"),
        (107.6, "1.2 Challenges"),
        (107.6, "1.3 Trustworthiness"),
        (90.0, "2 Audience"),
    ]
    for i, (x, text) in enumerate(entries):
        y = 150 + 15 * i
        add_text(page, x, y, text, size=10)
        add_text(page, 516, y, str(4 + i), size=10)
    lines = {ln.text: ln for ln in extract_document(to_bytes(doc)).lines}
    assert lines["1.1 Understanding and Addressing Risks, Impacts, and Harms"].alignment == Alignment.LEFT
    assert lines["1.1 Understanding and Addressing Risks, Impacts, and Harms"].indentation_level == 1
    assert all(lines[t].alignment == Alignment.LEFT for _, t in entries)


def test_column_start_does_not_chain_across_gutter_through_table_columns():
    """BERT p7: a borderless full-width table with columns < 4 em apart let the
    indentation walk chain from the right column (x0=307) to x0=72 -> level 10."""
    doc = pymupdf.open()
    page = new_page(doc)
    for row in range(3):  # borderless table: columns every 30 pt across the page
        for col, x in enumerate(range(72, 523, 30)):
            add_text(page, x, 70 + 12 * row, f"{row}{col}", size=9)
    add_paragraph(page, (72, 120, 290, 400), LOREM * 2, size=10)
    add_paragraph(page, (307.3, 120, 525.5, 400), LOREM * 2, size=10)
    right = [ln for ln in extract_document(to_bytes(doc)).lines if ln.bbox.y0 > 115 and ln.bbox.x0 > 300]
    assert len(right) >= 5
    assert all(ln.indentation_level == 0 for ln in right)
    assert all(ln.indent_pt < 3 for ln in right)


def test_table_lines_have_no_indentation_level():
    """ResNet p5: cells of a detected table got levels up to 10 from column edges."""
    from tests.pdf_factory import add_ruled_table

    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 60, 523, 120), LOREM)
    add_ruled_table(page, 72, 150, rows=3, cols=4, cell_w=40)
    cells = [ln for ln in extract_document(to_bytes(doc)).lines if ln.in_table]
    assert len(cells) == 12
    assert all(ln.indentation_level == 0 for ln in cells)


@pytest.mark.parametrize("size", [9.0, 11.0])
def test_nested_list_indentation_still_chains(size):
    """Guard for the column-start walk: nested indents (18 pt steps) must still count."""
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 60, 523, 120), LOREM, size=size)
    for i, x in enumerate([90, 90, 108, 108, 126, 126]):
        add_text(page, x, 140 + 14 * i, f"- item {i}", size=size)
    levels = {ln.text: ln.indentation_level for ln in extract_document(to_bytes(doc)).lines if ln.text.startswith("- ")}
    assert levels == {"- item 0": 1, "- item 1": 1, "- item 2": 2, "- item 3": 2, "- item 4": 3, "- item 5": 3}
