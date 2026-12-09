"""Model bundle: estimator + the exact feature/label contract it was trained with.

Saved with joblib (pickle). **Only load model files you created or trust**:
unpickling can execute code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier

from app.features.schema import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from app.ml.labels import LABEL_NAMES

MODEL_FORMAT_VERSION = 1


class ModelCompatibilityError(ValueError):
    """The saved model does not match the current feature/label schema."""


@dataclass
class ModelBundle:
    estimator: RandomForestClassifier
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    label_names: tuple[str, ...] = LABEL_NAMES
    metadata: dict[str, Any] = field(default_factory=dict)


def save_model(bundle: ModelBundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": MODEL_FORMAT_VERSION,
        "estimator": bundle.estimator,
        "feature_columns": list(bundle.feature_columns),
        "feature_schema_version": bundle.feature_schema_version,
        "label_names": list(bundle.label_names),
        "metadata": bundle.metadata,
    }
    joblib.dump(payload, path, compress=3)
    return path


def load_model(path: str | Path) -> ModelBundle:
    """Load a bundle and verify it matches the current feature and label schema."""
    payload = joblib.load(Path(path))
    if not isinstance(payload, dict) or payload.get("format_version") != MODEL_FORMAT_VERSION:
        raise ModelCompatibilityError(f"Unsupported model file format: {path}")
    if payload["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ModelCompatibilityError(
            f"Model uses feature schema {payload['feature_schema_version']}, "
            f"current is {FEATURE_SCHEMA_VERSION}; retrain the model"
        )
    if tuple(payload["feature_columns"]) != FEATURE_COLUMNS:
        raise ModelCompatibilityError("Model feature columns differ from the current schema; retrain the model")
    if tuple(payload["label_names"]) != LABEL_NAMES:
        raise ModelCompatibilityError("Model label set differs from the current label schema")
    return ModelBundle(
        estimator=payload["estimator"],
        feature_columns=tuple(payload["feature_columns"]),
        feature_schema_version=payload["feature_schema_version"],
        label_names=tuple(payload["label_names"]),
        metadata=payload.get("metadata", {}),
    )
