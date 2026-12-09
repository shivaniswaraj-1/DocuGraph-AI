"""Annotation files: export templates, validate labels, join labels to features.

An annotation file is a UTF-8 CSV with one row per extracted text line of ONE
PDF. Labels are stored with ``line_id`` + ``text``; features are always
recomputed from the PDF at training time, so stored labels never drift from
the current feature pipeline. If the PDF or the extractor changed, the
``text``/``line_id`` check fails loudly instead of silently mislabelling.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

from app.features.pipeline import build_feature_frame
from app.features.schema import FEATURE_COLUMNS
from app.ml.inference import predict_frame
from app.ml.labels import LABEL_NAMES, InvalidLabelError, parse_label
from app.ml.model import ModelBundle
from app.pdf.extractor import extract_document
from app.pdf.schemas import ExtractedDocument

Origin = Literal["human", "synthetic"]

ANNOTATION_COLUMNS: tuple[str, ...] = (
    "doc_id",
    "source_file",
    "line_id",
    "page_number",
    "text",
    "font_size",
    "is_bold",
    "alignment",
    "x0",
    "y0",
    "suggested_label",
    "suggested_confidence",
    "label",
    "notes",
)
REQUIRED_COLUMNS = ("doc_id", "source_file", "line_id", "page_number", "text", "label")
CSV_ENCODING = "utf-8-sig"  # BOM so Excel recognises UTF-8


class AnnotationError(ValueError):
    pass


@dataclass(frozen=True)
class AnnotationStats:
    file: str
    doc_id: str
    source_file: str
    origin: Origin
    total_rows: int
    labelled_rows: int
    label_counts: dict[str, int] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return self.labelled_rows / self.total_rows if self.total_rows else 0.0


def _normalize(text: str) -> str:
    return " ".join(str(text).split())


def parse_page_ranges(spec: str | None) -> set[int] | None:
    """``"1-3,7"`` -> {1, 2, 3, 7}; None/empty -> None (all pages)."""
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = (int(x) for x in part.split("-", 1))
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: {part}")
            pages.update(range(start, end + 1))
        elif part:
            if int(part) < 1:
                raise ValueError(f"Invalid page number: {part}")
            pages.add(int(part))
    return pages


def build_annotation_frame(
    document: ExtractedDocument,
    source_file: str,
    *,
    pages: Collection[int] | None = None,
    bundle: ModelBundle | None = None,
) -> pd.DataFrame:
    """One template row per extracted line; ``label`` left empty for a human."""
    features = build_feature_frame(document)
    if pages is not None:
        features = features[features["page_number"].isin(set(pages))].reset_index(drop=True)
    frame = pd.DataFrame(
        {
            "doc_id": document.doc_id,
            "source_file": source_file,
            "line_id": features["line_id"],
            "page_number": features["page_number"],
            "text": features["text"],
            "font_size": features["font_size"].round(2),
            "is_bold": features["is_bold"].astype(int),
            "alignment": features["alignment"],
            "x0": features["x0"].round(1),
            "y0": features["y0"].round(1),
            "suggested_label": "",
            "suggested_confidence": "",
            "label": "",
            "notes": "",
        },
        columns=list(ANNOTATION_COLUMNS),
    )
    if bundle is not None and not features.empty:
        predictions = predict_frame(bundle, features)
        frame["suggested_label"] = predictions["predicted_label"].to_numpy()
        frame["suggested_confidence"] = predictions["confidence"].round(3).to_numpy()
    return frame


def write_annotation_csv(frame: pd.DataFrame, path: str | Path, *, overwrite: bool = False) -> Path:
    """Write a template. Refuses to overwrite: the file may hold human work."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing annotation file (may contain labels): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding=CSV_ENCODING)
    return path


def read_annotation_csv(path: str | Path) -> pd.DataFrame:
    """Read and validate an annotation file; adds a nullable ``label_id`` column."""
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=CSV_ENCODING)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise AnnotationError(f"{path.name}: missing columns {missing}")
    if frame.empty:
        raise AnnotationError(f"{path.name}: file has no rows")
    if frame["doc_id"].nunique() != 1 or frame["source_file"].nunique() != 1:
        raise AnnotationError(f"{path.name}: one annotation file must describe exactly one PDF")
    duplicated = frame["line_id"][frame["line_id"].duplicated()].unique().tolist()
    if duplicated:
        raise AnnotationError(f"{path.name}: duplicate line_id values {duplicated[:5]}")

    label_ids: list[int | None] = []
    errors: list[str] = []
    for row_number, (line_id, raw) in enumerate(zip(frame["line_id"], frame["label"]), start=2):
        if not str(raw).strip():
            label_ids.append(None)
            continue
        try:
            label_ids.append(int(parse_label(raw)))
        except InvalidLabelError as exc:
            label_ids.append(None)
            errors.append(f"row {row_number} ({line_id}): {exc}")
    if errors:
        raise AnnotationError(f"{path.name}: {len(errors)} invalid label(s): " + "; ".join(errors[:10]))
    frame["label_id"] = pd.array(label_ids, dtype="Int64")
    return frame


def _resolve_pdf(pdf_dir: Path, source_file: str) -> Path:
    root = pdf_dir.resolve()
    pdf_path = (root / source_file).resolve()
    if not pdf_path.is_relative_to(root):
        raise AnnotationError(f"source_file escapes the PDF folder: {source_file}")
    if not pdf_path.is_file():
        raise AnnotationError(f"PDF not found for annotation: {pdf_path}")
    return pdf_path


def load_labelled_features(
    csv_path: str | Path, pdf_dir: str | Path, origin: Origin
) -> tuple[pd.DataFrame, AnnotationStats]:
    """Recompute features from the PDF and attach the human/synthetic labels.

    Returns only labelled rows: all FEATURE_COLUMNS + metadata + ``label``,
    ``label_origin`` and ``source_file``.
    """
    csv_path = Path(csv_path)
    annotations = read_annotation_csv(csv_path)
    doc_id = annotations["doc_id"].iloc[0]
    source_file = annotations["source_file"].iloc[0]
    document = extract_document(_resolve_pdf(Path(pdf_dir), source_file))
    if document.doc_id != doc_id:
        raise AnnotationError(f"{csv_path.name}: PDF content changed since export (doc_id mismatch); re-export the template")

    labelled = annotations[annotations["label_id"].notna()][["line_id", "text", "label_id"]]
    counts = Counter(LABEL_NAMES[int(i)] for i in labelled["label_id"])
    stats = AnnotationStats(csv_path.name, doc_id, source_file, origin, len(annotations), len(labelled), dict(counts))
    if labelled.empty:
        return pd.DataFrame(), stats

    features = build_feature_frame(document)
    merged = labelled.rename(columns={"text": "annotated_text"}).merge(features, on="line_id", how="left", indicator=True)
    stale = merged[(merged["_merge"] == "left_only")]
    changed = merged[(merged["_merge"] == "both") & (merged["annotated_text"].map(_normalize) != merged["text"].map(_normalize))]
    if len(stale) or len(changed):
        examples = (stale["line_id"].tolist() + changed["line_id"].tolist())[:5]
        raise AnnotationError(
            f"{csv_path.name}: {len(stale)} line_id(s) no longer extracted and {len(changed)} text mismatch(es) "
            f"(e.g. {examples}); the extractor changed since export, so re-export the template"
        )
    result = merged.drop(columns=["_merge", "annotated_text"]).rename(columns={"label_id": "label"})
    result["label"] = result["label"].astype("int64")
    result["label_origin"] = origin
    result["source_file"] = source_file
    assert set(FEATURE_COLUMNS).issubset(result.columns)
    return result, stats


def export_template(
    pdf_path: str | Path,
    pdf_dir: str | Path,
    out_csv: str | Path,
    *,
    pages: Collection[int] | None = None,
    bundle: ModelBundle | None = None,
    overwrite: bool = False,
) -> tuple[Path, int]:
    """Extract ``pdf_path`` (which must live inside ``pdf_dir``) and write a template."""
    root = Path(pdf_dir).resolve()
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_relative_to(root):
        raise AnnotationError(f"Copy the PDF into {root} first, so the annotation can find it later")
    frame = build_annotation_frame(
        extract_document(pdf_path), pdf_path.relative_to(root).as_posix(), pages=pages, bundle=bundle
    )
    return write_annotation_csv(frame, out_csv, overwrite=overwrite), len(frame)
