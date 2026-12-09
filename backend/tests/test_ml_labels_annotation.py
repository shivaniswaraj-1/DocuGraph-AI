import pandas as pd
import pymupdf
import pytest

from app.ml.annotation import (
    ANNOTATION_COLUMNS,
    AnnotationError,
    export_template,
    load_labelled_features,
    parse_page_ranges,
    read_annotation_csv,
)
from app.ml.labels import LABEL_NAMES, InvalidLabelError, StructureLabel, parse_label
from app.features.schema import FEATURE_COLUMNS
from tests.pdf_factory import LOREM, add_paragraph, add_text, new_page, to_bytes


# -------------------------------------------------------------------- labels
def test_label_schema_matches_specification():
    assert LABEL_NAMES == (
        "BODY_TEXT", "DOCUMENT_TITLE", "HEADING_H1", "HEADING_H2", "HEADING_H3",
        "HEADER", "FOOTER", "CAPTION", "LIST_ITEM",
    )  # fmt: skip
    assert [int(label) for label in StructureLabel] == list(range(9))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("HEADING_H1", StructureLabel.HEADING_H1),
        ("heading_h1", StructureLabel.HEADING_H1),
        ("  caption ", StructureLabel.CAPTION),
        ("8", StructureLabel.LIST_ITEM),
        (0, StructureLabel.BODY_TEXT),
        (StructureLabel.FOOTER, StructureLabel.FOOTER),
    ],
)
def test_parse_label_valid(value, expected):
    assert parse_label(value) is expected


@pytest.mark.parametrize("value", ["", "  ", "HEADING", "9", -1, 12, True, "h1"])
def test_parse_label_invalid(value):
    with pytest.raises(InvalidLabelError):
        parse_label(value)


def test_parse_page_ranges():
    assert parse_page_ranges("1-3,7") == {1, 2, 3, 7}
    assert parse_page_ranges(None) is None
    with pytest.raises(ValueError):
        parse_page_ranges("3-1")


# ---------------------------------------------------------------- annotation
@pytest.fixture
def pdf_dir(tmp_path):
    folder = tmp_path / "raw_pdfs"
    folder.mkdir()
    doc = pymupdf.open()
    page = new_page(doc)
    add_text(page, 72, 80, "A Study of Things", size=20, font="hebo")
    add_text(page, 72, 120, "1 Introduction", size=14, font="hebo")
    add_paragraph(page, (72, 130, 523, 220), LOREM)
    add_text(new_page(doc), 72, 100, "Second page body text line here.")
    (folder / "doc.pdf").write_bytes(to_bytes(doc))
    return folder


def _export(pdf_dir, tmp_path, **kw):
    out = tmp_path / "annotations" / "doc.csv"
    path, rows = export_template(pdf_dir / "doc.pdf", pdf_dir, out, **kw)
    return path, rows


def test_export_template_columns_and_empty_labels(pdf_dir, tmp_path):
    path, rows = _export(pdf_dir, tmp_path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert tuple(frame.columns) == ANNOTATION_COLUMNS
    assert len(frame) == rows > 3
    assert (frame["label"] == "").all() and (frame["suggested_label"] == "").all()
    assert frame["source_file"].unique().tolist() == ["doc.pdf"]


def test_export_page_subset(pdf_dir, tmp_path):
    path, _ = _export(pdf_dir, tmp_path, pages={2})
    assert read_annotation_csv(path)["page_number"].unique().tolist() == ["2"]


def test_export_refuses_to_overwrite_existing_labels(pdf_dir, tmp_path):
    _export(pdf_dir, tmp_path)
    with pytest.raises(FileExistsError):
        _export(pdf_dir, tmp_path)


def test_export_requires_pdf_inside_pdf_dir(pdf_dir, tmp_path):
    outside = tmp_path / "elsewhere.pdf"
    outside.write_bytes((pdf_dir / "doc.pdf").read_bytes())
    with pytest.raises(AnnotationError):
        export_template(outside, pdf_dir, tmp_path / "x.csv")


def _label(path, mapping):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for text, label in mapping.items():
        frame.loc[frame["text"] == text, "label"] = label
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame


def test_labelled_rows_are_joined_with_recomputed_features(pdf_dir, tmp_path):
    path, rows = _export(pdf_dir, tmp_path)
    _label(path, {"A Study of Things": "DOCUMENT_TITLE", "1 Introduction": "2"})
    frame, stats = load_labelled_features(path, pdf_dir, "human")
    assert stats.total_rows == rows and stats.labelled_rows == 2
    assert stats.label_counts == {"DOCUMENT_TITLE": 1, "HEADING_H1": 1}
    assert set(FEATURE_COLUMNS).issubset(frame.columns)
    assert dict(zip(frame["text"], frame["label"])) == {"A Study of Things": 1, "1 Introduction": 2}
    assert (frame["label_origin"] == "human").all()
    title = frame[frame["text"] == "A Study of Things"].iloc[0]
    assert title["font_size"] == 20.0 and title["is_bold"] == 1.0  # real features, not CSV hints


def test_unlabelled_file_gives_empty_frame(pdf_dir, tmp_path):
    path, _ = _export(pdf_dir, tmp_path)
    frame, stats = load_labelled_features(path, pdf_dir, "human")
    assert frame.empty and stats.labelled_rows == 0


def test_invalid_label_is_reported_with_row(pdf_dir, tmp_path):
    path, _ = _export(pdf_dir, tmp_path)
    _label(path, {"1 Introduction": "SECTION"})
    with pytest.raises(AnnotationError, match="invalid label"):
        read_annotation_csv(path)


def test_stale_annotation_text_is_rejected(pdf_dir, tmp_path):
    path, _ = _export(pdf_dir, tmp_path)
    frame = _label(path, {"1 Introduction": "HEADING_H1"})
    frame.loc[frame["text"] == "1 Introduction", "text"] = "1 Intro (edited)"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    with pytest.raises(AnnotationError, match="text mismatch"):
        load_labelled_features(path, pdf_dir, "human")


def test_changed_pdf_is_rejected(pdf_dir, tmp_path):
    path, _ = _export(pdf_dir, tmp_path)
    _label(path, {"1 Introduction": "HEADING_H1"})
    doc = pymupdf.open(pdf_dir / "doc.pdf")
    add_text(doc[0], 72, 700, "Added later")
    (pdf_dir / "doc.pdf").write_bytes(to_bytes(doc))
    with pytest.raises(AnnotationError, match="doc_id mismatch"):
        load_labelled_features(path, pdf_dir, "human")


def test_path_traversal_in_source_file_is_rejected(pdf_dir, tmp_path):
    path, _ = _export(pdf_dir, tmp_path)
    frame = _label(path, {"1 Introduction": "HEADING_H1"})
    frame["source_file"] = "../../secret.pdf"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    with pytest.raises(AnnotationError, match="escapes"):
        load_labelled_features(path, pdf_dir, "human")
