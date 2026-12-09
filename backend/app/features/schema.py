"""Feature schema: the fixed, ordered list of model input columns.

Any change to the columns must bump FEATURE_SCHEMA_VERSION, because trained
models (Step 6) depend on this exact order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_SCHEMA_VERSION = "1.0"

TYPOGRAPHY_FEATURES: tuple[str, ...] = (
    "font_size",
    "font_size_rel_mean",
    "font_size_rel_body",
    "font_size_percentile",
    "is_bold",
    "is_italic",
    "is_monospace",
    "font_family_is_body",
    "font_family_frequency",
)

SPATIAL_FEATURES: tuple[str, ...] = (
    "x0_norm",
    "y0_norm",
    "x_center_norm",
    "y_center_norm",
    "dist_left_norm",
    "dist_right_norm",
    "dist_top_norm",
    "dist_bottom_norm",
    "width_pt",
    "height_pt",
    "width_norm",
    "height_norm",
    "align_left",
    "align_center",
    "align_right",
    "indent_pt",
    "indent_rel",
    "indentation_level",
    "page_position_rank",
    "is_horizontal",
)

TEXTUAL_FEATURES: tuple[str, ...] = (
    "char_count",
    "word_count",
    "uppercase_ratio",
    "title_case_ratio",
    "digit_ratio",
    "punctuation_ratio",
    "ends_with_period",
    "starts_with_numbering",
    "numbering_depth",
    "numbering_is_word_prefix",
    "numbering_is_roman",
    "numbering_is_letter",
    "starts_with_bullet",
)

CONTEXTUAL_FEATURES: tuple[str, ...] = (
    "prev_font_size",
    "next_font_size",
    "font_size_diff_prev",
    "font_size_diff_next",
    "has_prev_line",
    "has_next_line",
    "space_before_pt",
    "space_after_pt",
    "space_before_rel",
    "space_after_rel",
    "has_line_above",
    "has_line_below",
    "repeated_text_ratio",
    "repeated_same_position_ratio",
    "font_style_frequency",
    "is_first_line_on_page",
    "is_last_line_on_page",
    "in_table",
)

FEATURE_COLUMNS: tuple[str, ...] = (
    TYPOGRAPHY_FEATURES + SPATIAL_FEATURES + TEXTUAL_FEATURES + CONTEXTUAL_FEATURES
)

# Identification / provenance columns (not model inputs).
METADATA_COLUMNS: tuple[str, ...] = (
    "doc_id",
    "line_id",
    "page_number",
    "block_number",
    "line_number",
    "reading_index",
    "text",
    "font_name",
    "font_family",
    "alignment",
    "source",
    "x0",
    "y0",
    "x1",
    "y1",
)

ALL_COLUMNS: tuple[str, ...] = METADATA_COLUMNS + FEATURE_COLUMNS


class FeatureValidationError(ValueError):
    pass


def validate_feature_frame(frame: pd.DataFrame) -> None:
    """Ensure exact column order and finite numeric feature values."""
    if tuple(frame.columns) != ALL_COLUMNS:
        raise FeatureValidationError("Feature frame columns do not match the schema")
    if frame.empty:
        return
    values = frame[list(FEATURE_COLUMNS)].to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        bad = [c for c in FEATURE_COLUMNS if not np.isfinite(frame[c].to_numpy(dtype="float64")).all()]
        raise FeatureValidationError(f"Non-finite feature values in: {bad}")
