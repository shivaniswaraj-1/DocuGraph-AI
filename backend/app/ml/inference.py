"""Inference: predict a structure label + confidence for every text line."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.features.pipeline import build_feature_frame
from app.ml.model import ModelBundle, ModelCompatibilityError
from app.pdf.schemas import ExtractedDocument

PREDICTION_COLUMNS = ("line_id", "predicted_label_id", "predicted_label", "confidence")


def predict_frame(bundle: ModelBundle, features: pd.DataFrame) -> pd.DataFrame:
    """Predict for a feature frame produced by ``build_feature_frame``.

    ``confidence`` is the Random Forest's highest class probability (share of
    trees voting for that class). It is not a calibrated probability.
    """
    missing = [c for c in bundle.feature_columns if c not in features.columns]
    if missing:
        raise ModelCompatibilityError(f"Feature frame is missing model columns: {missing[:5]}")
    if features.empty:
        return pd.DataFrame(columns=list(PREDICTION_COLUMNS))

    X = features[list(bundle.feature_columns)].to_numpy(dtype="float64")
    if not np.isfinite(X).all():
        raise ValueError("Feature frame contains non-finite values")
    proba = bundle.estimator.predict_proba(X)
    best = proba.argmax(axis=1)
    label_ids = bundle.estimator.classes_[best].astype(int)
    return pd.DataFrame(
        {
            "line_id": features["line_id"].to_numpy(),
            "predicted_label_id": label_ids,
            "predicted_label": [bundle.label_names[i] for i in label_ids],
            "confidence": proba[np.arange(len(best)), best],
        }
    )


def predict_document(bundle: ModelBundle, document: ExtractedDocument) -> pd.DataFrame:
    """Predictions joined with page number and text for an extracted document."""
    features = build_feature_frame(document)
    predictions = predict_frame(bundle, features)
    if features.empty:
        return predictions.assign(page_number=pd.Series(dtype="int64"), text=pd.Series(dtype="object"))
    return features[["line_id", "page_number", "text"]].merge(predictions, on="line_id", how="left")
