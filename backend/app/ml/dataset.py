"""Dataset assembly and document-level train/validation/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.annotation import AnnotationError, AnnotationStats, Origin, load_labelled_features

BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BACKEND_DIR / "data"


class InsufficientDataError(ValueError):
    pass


@dataclass(frozen=True)
class AnnotationSource:
    annotations_dir: Path
    pdf_dir: Path
    origin: Origin


def default_sources(data_dir: Path = DATA_DIR) -> dict[str, AnnotationSource]:
    return {
        "human": AnnotationSource(data_dir / "annotations", data_dir / "raw_pdfs", "human"),
        "synthetic": AnnotationSource(data_dir / "synthetic" / "labels", data_dir / "synthetic" / "pdfs", "synthetic"),
    }


def build_dataset(sources: list[AnnotationSource]) -> tuple[pd.DataFrame, list[AnnotationStats]]:
    """Load every annotation CSV of the given sources (labelled rows only)."""
    frames: list[pd.DataFrame] = []
    stats: list[AnnotationStats] = []
    for source in sources:
        if not source.annotations_dir.is_dir():
            continue
        for csv_path in sorted(source.annotations_dir.glob("*.csv")):
            frame, file_stats = load_labelled_features(csv_path, source.pdf_dir, source.origin)
            stats.append(file_stats)
            if not frame.empty:
                frames.append(frame)

    seen: dict[str, str] = {}
    for s in stats:
        if s.labelled_rows and s.doc_id in seen:
            raise AnnotationError(
                f"The same PDF is annotated twice ({seen[s.doc_id]} and {s.file}); this would leak across splits"
            )
        seen.setdefault(s.doc_id, s.file)
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return data, stats


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def documents(self) -> dict[str, set[str]]:
        return {name: set(part["doc_id"]) for name, part in self.parts().items()}

    def parts(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def split_by_document(
    frame: pd.DataFrame,
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    min_documents: int = 3,
) -> DatasetSplit:
    """Split by ``doc_id`` so no document contributes lines to two splits.

    Each label origin (human / synthetic) is split separately, so both are
    represented in every split; an origin with fewer than ``min_documents``
    labelled documents raises InsufficientDataError rather than silently
    producing an empty evaluation set.
    """
    if frame.empty:
        raise InsufficientDataError("No labelled data")
    assignment: dict[str, str] = {}
    rng = np.random.default_rng(seed)
    for origin in sorted(frame["label_origin"].unique()):
        docs = np.array(sorted(frame.loc[frame["label_origin"] == origin, "doc_id"].unique()))
        if len(docs) < min_documents:
            raise InsufficientDataError(
                f"Only {len(docs)} labelled '{origin}' document(s); at least {min_documents} are needed "
                "for a document-level train/validation/test split"
            )
        docs = docs[rng.permutation(len(docs))]
        n_test = max(1, round(len(docs) * test_fraction))
        n_val = max(1, round(len(docs) * validation_fraction))
        n_val = min(n_val, len(docs) - n_test - 1)
        for i, doc in enumerate(docs):
            assignment[doc] = "test" if i < n_test else "validation" if i < n_test + n_val else "train"

    split_of = frame["doc_id"].map(assignment)
    result = DatasetSplit(
        train=frame[split_of == "train"].reset_index(drop=True),
        validation=frame[split_of == "validation"].reset_index(drop=True),
        test=frame[split_of == "test"].reset_index(drop=True),
    )
    docs = result.documents()
    if docs["train"] & docs["validation"] or docs["train"] & docs["test"] or docs["validation"] & docs["test"]:
        raise AssertionError("Document leakage between splits")  # defensive; should be impossible
    return result
