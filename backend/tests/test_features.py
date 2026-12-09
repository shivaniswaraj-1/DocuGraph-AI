import math

import numpy as np
import pymupdf
import pytest

from app.features.pipeline import build_feature_frame, safe_div
from app.features.schema import ALL_COLUMNS, FEATURE_COLUMNS
from app.features.stats import compute_document_stats, normalize_for_repetition
from app.pdf.extractor import extract_document
from tests.pdf_factory import LOREM, add_centered, add_paragraph, add_ruled_table, add_text, new_page, to_bytes


def _row(frame, text):
    rows = frame[frame["text"] == text]
    assert len(rows) == 1, f"expected exactly one row for {text!r}"
    return rows.iloc[0]


@pytest.fixture
def article_frame():
    doc = pymupdf.open()
    page = new_page(doc)
    add_text(page, 72, 70, "Annual Report", size=22, font="hebo")
    add_text(page, 72, 110, "1.2 Background", size=14, font="hebo")
    add_paragraph(page, (72, 120, 523, 260), LOREM * 2, size=11)
    return build_feature_frame(extract_document(to_bytes(doc)))


def test_schema_columns_and_finite_values(article_frame):
    assert tuple(article_frame.columns) == ALL_COLUMNS
    values = article_frame[list(FEATURE_COLUMNS)].to_numpy()
    assert values.dtype == np.float64
    assert np.isfinite(values).all()


def test_typography_relative_sizes(article_frame):
    f = article_frame
    body = f[f["font_size"] == 11]
    title = _row(f, "Annual Report")

    weights = f["text"].map(lambda t: sum(1 for c in t if not c.isspace()))
    expected_mean = (f["font_size"] * weights).sum() / weights.sum()

    assert title["font_size_rel_body"] == pytest.approx(22 / 11)
    assert title["font_size_rel_mean"] == pytest.approx(22 / expected_mean)
    assert (body["font_size_rel_body"] == 1.0).all()
    # title is the unique largest font: every other line is strictly smaller
    assert title["font_size_percentile"] == pytest.approx((len(f) - 1) / len(f))
    assert (body["font_size_percentile"] == 0.0).all()
    assert title["is_bold"] == 1.0 and (body["is_bold"] == 0.0).all()


def test_font_style_and_family_frequency(article_frame):
    f = article_frame
    n = len(f)
    body_count = int((f["font_size"] == 11).sum())
    body_row = f[f["font_size"] == 11].iloc[0]
    assert body_row["font_style_frequency"] == pytest.approx(body_count / n)
    assert _row(f, "Annual Report")["font_style_frequency"] == pytest.approx(1 / n)
    assert (f["font_family_frequency"] == 1.0).all()  # everything is Helvetica
    assert (f["font_family_is_body"] == 1.0).all()


def test_spatial_features_are_normalized(article_frame):
    title = _row(article_frame, "Annual Report")
    assert title["x0_norm"] == pytest.approx(72 / 595)
    assert title["dist_right_norm"] == pytest.approx((595 - title["x1"]) / 595)
    assert title["dist_bottom_norm"] == pytest.approx((842 - title["y1"]) / 842)
    assert title["width_pt"] == pytest.approx(title["x1"] - title["x0"])
    assert title["align_left"] == 1.0 and title["align_center"] == 0.0


def test_textual_features_from_pdf(article_frame):
    heading = _row(article_frame, "1.2 Background")
    assert heading["starts_with_numbering"] == 1.0
    assert heading["numbering_depth"] == 2.0
    assert heading["word_count"] == 2.0


def test_contextual_neighbour_features(article_frame):
    f = article_frame.sort_values("reading_index")
    title, heading, first_body = f.iloc[0], f.iloc[1], f.iloc[2]
    assert title["text"] == "Annual Report" and heading["text"] == "1.2 Background"

    assert title["has_prev_line"] == 0.0 and title["prev_font_size"] == 22.0
    assert title["is_first_line_on_page"] == 1.0
    assert heading["prev_font_size"] == 22.0 and heading["next_font_size"] == 11.0
    assert heading["font_size_diff_prev"] == pytest.approx(14 - 22)
    assert heading["font_size_diff_next"] == pytest.approx(14 - 11)
    assert f.iloc[-1]["is_last_line_on_page"] == 1.0 and f.iloc[-1]["has_next_line"] == 0.0

    expected_gap = first_body["y0"] - heading["y1"]
    assert first_body["space_before_pt"] == pytest.approx(expected_gap, abs=0.01)
    assert first_body["space_before_rel"] == pytest.approx(expected_gap / 11, abs=0.01)
    # nothing above the title -> spacing falls back to distance from the top edge
    assert title["has_line_above"] == 0.0
    assert title["space_before_pt"] == pytest.approx(title["y0"])


def test_repeated_headers_and_footers():
    doc = pymupdf.open()
    for i, word in enumerate(["Alpha", "Bravo", "Charlie"], start=1):
        page = new_page(doc)
        add_text(page, 72, 40, "ACME Annual Report", size=9)
        add_text(page, 72, 120, f"{word} body content is unique on this page.")
        add_centered(page, 815, f"Page {i}", size=9)
    f = build_feature_frame(extract_document(to_bytes(doc)))

    headers = f[f["text"] == "ACME Annual Report"]
    footers = f[f["text"].str.startswith("Page ")]
    body = f[f["text"].str.contains("body content")]
    assert len(headers) == len(footers) == len(body) == 3
    for group in (headers, footers):
        assert (group["repeated_text_ratio"] == 1.0).all()
        assert (group["repeated_same_position_ratio"] == 1.0).all()
    assert (body["repeated_text_ratio"] == 0.0).all()
    assert (footers["align_center"] == 1.0).all()


def test_repetition_is_zero_for_single_page():
    doc = pymupdf.open()
    add_text(new_page(doc), 72, 40, "Only page header text")
    f = build_feature_frame(extract_document(to_bytes(doc)))
    assert (f["repeated_text_ratio"] == 0.0).all()


def test_table_flag_propagates_to_features():
    doc = pymupdf.open()
    page = new_page(doc)
    add_paragraph(page, (72, 72, 523, 140), LOREM)
    add_ruled_table(page, 72, 200, rows=2, cols=2)
    f = build_feature_frame(extract_document(to_bytes(doc)))
    cells = f[f["text"].str.match(r"^r\dc\d$")]
    assert len(cells) == 4 and (cells["in_table"] == 1.0).all()
    assert (f.loc[~f.index.isin(cells.index), "in_table"] == 0.0).all()


def test_document_without_text_gives_empty_frame():
    doc = pymupdf.open()
    new_page(doc)
    f = build_feature_frame(extract_document(to_bytes(doc)))
    assert f.empty
    assert tuple(f.columns) == ALL_COLUMNS


def test_stats_on_no_lines_are_safe():
    stats = compute_document_stats([])
    assert stats.body_font_size == 0.0 and stats.mean_font_size == 0.0
    assert stats.font_size_percentile(12.0) == 0.0


@pytest.mark.parametrize(
    ("num", "den", "default", "expected"),
    [(1, 2, 0.0, 0.5), (1, 0, 0.0, 0.0), (1, 0, 1.0, 1.0), (1, math.nan, 0.0, 0.0), (1, math.inf, 7.0, 7.0)],
)
def test_safe_div(num, den, default, expected):
    assert safe_div(num, den, default) == expected


def test_normalize_for_repetition():
    assert normalize_for_repetition("Page 3") == normalize_for_repetition("page  12")
    assert normalize_for_repetition("  ACME   Report ") == "acme report"
