"""Label schema for document-structure classification (one label per text line)."""

from __future__ import annotations

from enum import IntEnum
from typing import Any


class StructureLabel(IntEnum):
    BODY_TEXT = 0
    DOCUMENT_TITLE = 1
    HEADING_H1 = 2
    HEADING_H2 = 3
    HEADING_H3 = 4
    HEADER = 5
    FOOTER = 6
    CAPTION = 7
    LIST_ITEM = 8


LABEL_NAMES: tuple[str, ...] = tuple(label.name for label in StructureLabel)
NUM_LABELS = len(LABEL_NAMES)


class InvalidLabelError(ValueError):
    pass


def parse_label(value: Any) -> StructureLabel:
    """Parse a label given as enum, integer id, numeric string or name.

    Names are case-insensitive (``"heading_h1"`` works). Empty values are
    rejected here; callers decide whether an empty cell means "unlabelled".
    """
    if isinstance(value, StructureLabel):
        return value
    if isinstance(value, bool):  # bool is an int subclass; never a valid label
        raise InvalidLabelError(f"Invalid label: {value!r}")
    if isinstance(value, int):
        try:
            return StructureLabel(value)
        except ValueError as exc:
            raise InvalidLabelError(f"Label id out of range 0-{NUM_LABELS - 1}: {value}") from exc
    text = str(value).strip()
    if not text:
        raise InvalidLabelError("Empty label")
    if text.isdigit():
        return parse_label(int(text))
    try:
        return StructureLabel[text.upper()]
    except KeyError as exc:
        raise InvalidLabelError(f"Unknown label {text!r}; expected one of {', '.join(LABEL_NAMES)}") from exc
