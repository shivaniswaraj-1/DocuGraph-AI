"""Random Forest baseline: training, evaluation and the training report.

No hyperparameter search is performed on purpose: with little (or only
synthetic) labelled data, tuning would overfit the validation documents.
The fixed configuration below is a conventional, documented baseline.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from app.features.schema import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from app.ml.dataset import DatasetSplit, split_by_document
from app.ml.inference import predict_frame
from app.ml.labels import LABEL_NAMES, NUM_LABELS
from app.ml.model import ModelBundle, save_model

SYNTHETIC_ONLY_WARNING = (
    "SYNTHETIC-ONLY EVALUATION: these metrics show the pipeline works and the model learns the synthetic "
    "generator's layout rules. They are NOT an estimate of accuracy on real documents."
)


@dataclass(frozen=True)
class TrainingConfig:
    n_estimators: int = 300
    max_depth: int | None = None
    min_samples_leaf: int = 1
    max_features: str = "sqrt"
    class_weight: str | None = "balanced_subsample"  # counter class imbalance (BODY_TEXT dominates)
    random_state: int = 42
    n_jobs: int = -1


def _xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return frame[list(FEATURE_COLUMNS)].to_numpy(dtype="float64"), frame["label"].to_numpy(dtype="int64")


def _composition(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "documents": int(frame["doc_id"].nunique()) if not frame.empty else 0,
        "lines": int(len(frame)),
        "documents_by_origin": {k: int(v) for k, v in frame.groupby("label_origin")["doc_id"].nunique().items()} if not frame.empty else {},
        "label_counts": {LABEL_NAMES[k]: int(v) for k, v in sorted(Counter(frame["label"]).items())} if not frame.empty else {},
    }


def train_random_forest(train: pd.DataFrame, config: TrainingConfig = TrainingConfig()) -> ModelBundle:
    if train.empty:
        raise ValueError("Training set is empty")
    X, y = _xy(train)
    estimator = RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        class_weight=config.class_weight,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    ).fit(X, y)
    metadata = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "config": asdict(config),
        "training_data": _composition(train),
    }
    return ModelBundle(estimator=estimator, metadata=metadata)


def evaluate(bundle: ModelBundle, frame: pd.DataFrame) -> dict[str, Any]:
    """Accuracy, macro F1, per-class precision/recall/F1/support, confusion matrix.

    Macro F1 averages over the classes that occur in this evaluation set
    (listed in ``macro_f1_labels``); classes with zero support are shown
    in ``per_class`` but cannot be evaluated.
    """
    if frame.empty:
        return {"lines": 0, "documents": 0, "note": "empty evaluation set"}
    y_true = frame["label"].to_numpy(dtype="int64")
    y_pred = predict_frame(bundle, frame)["predicted_label_id"].to_numpy(dtype="int64")
    all_labels = list(range(NUM_LABELS))
    present = sorted(set(y_true.tolist()))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, zero_division=0
    )
    return {
        "lines": int(len(frame)),
        "documents": int(frame["doc_id"].nunique()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "macro_f1_labels": [LABEL_NAMES[i] for i in present],
        "per_class": {
            LABEL_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in all_labels
        },
        "confusion_matrix": {
            "labels": list(LABEL_NAMES),
            "rows_are": "true label",
            "columns_are": "predicted label",
            "matrix": confusion_matrix(y_true, y_pred, labels=all_labels).tolist(),
        },
    }


def evaluation_scope(split: DatasetSplit) -> list[str]:
    """Plain-language caveats that must accompany the metrics."""
    human_test_docs = split.test.loc[split.test["label_origin"] == "human", "doc_id"].nunique()
    notes = []
    if human_test_docs == 0:
        notes.append(SYNTHETIC_ONLY_WARNING)
    elif human_test_docs < 10:
        notes.append(
            f"Only {human_test_docs} human-labelled test document(s): real-world metrics have very high variance "
            "and must not be treated as reliable."
        )
    notes.append("Validation set is reported for information only; no hyperparameters were tuned on it.")
    return notes


def run_training(
    frame: pd.DataFrame,
    model_path: str | Path,
    *,
    config: TrainingConfig = TrainingConfig(),
    seed: int = 42,
) -> dict[str, Any]:
    """Split by document, train, evaluate, save model + JSON report."""
    split = split_by_document(frame, seed=seed)
    bundle = train_random_forest(split.train, config)

    importances = sorted(
        zip(FEATURE_COLUMNS, bundle.estimator.feature_importances_), key=lambda kv: kv[1], reverse=True
    )
    report: dict[str, Any] = {
        "evaluation_scope": evaluation_scope(split),
        "split": {"seed": seed, **{name: _composition(part) for name, part in split.parts().items()}},
        "validation": evaluate(bundle, split.validation),
        "test": evaluate(bundle, split.test),
        "test_by_origin": {
            origin: evaluate(bundle, split.test[split.test["label_origin"] == origin])
            for origin in sorted(split.test["label_origin"].unique())
        },
        "top_feature_importances": {name: round(float(v), 4) for name, v in importances[:15]},
        "model": {"path": str(model_path), **bundle.metadata},
    }
    bundle.metadata["evaluation_scope"] = report["evaluation_scope"]
    bundle.metadata["test_macro_f1"] = report["test"].get("macro_f1")
    save_model(bundle, model_path)
    Path(model_path).with_suffix(".metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_report(report: dict[str, Any]) -> str:
    """Human-readable summary of a training report."""
    out: list[str] = []
    out += [f"!! {note}" for note in report["evaluation_scope"]]
    for name in ("train", "validation", "test"):
        part = report["split"][name]
        out.append(f"{name:<10} docs={part['documents']:<4} lines={part['lines']:<6} by origin={part['documents_by_origin']}")
    for name in ("validation", "test"):
        m = report[name]
        if "accuracy" in m:
            out.append(f"\n[{name}] accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  ({m['lines']} lines, {m['documents']} docs)")
    test = report["test"]
    if "per_class" in test:
        out.append(f"\n{'class':<15}{'precision':>10}{'recall':>8}{'f1':>8}{'support':>9}")
        for label, s in test["per_class"].items():
            out.append(f"{label:<15}{s['precision']:>10.3f}{s['recall']:>8.3f}{s['f1']:>8.3f}{s['support']:>9}")
        cm = test["confusion_matrix"]
        short = [n.replace("HEADING_", "H").replace("DOCUMENT_", "")[:6] for n in cm["labels"]]
        out.append("\nconfusion matrix (rows=true, cols=predicted)")
        out.append(" " * 8 + "".join(f"{s:>7}" for s in short))
        for s, row in zip(short, cm["matrix"]):
            out.append(f"{s:<8}" + "".join(f"{v:>7}" for v in row))
    return "\n".join(out)
