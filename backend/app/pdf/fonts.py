"""Font metadata normalisation.

PDF font names are messy: subset prefixes (``ABCDEF+Arial-BoldMT``), style
suffixes, and producer-specific naming (LaTeX ``CMBX10``, ``NimbusRomNo9L-Medi``).
These helpers turn raw span metadata into stable, comparable attributes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

# PyMuPDF span flag bits (verified against pymupdf 2.2 constants).
FLAG_ITALIC = 2
FLAG_MONOSPACED = 8
FLAG_BOLD = 16

UNKNOWN_FONT = "unknown"

_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
_FAMILY_SPLIT = re.compile(r"[-,]")
_TRAILING_VENDOR_SUFFIX = re.compile(r"(PSMT|MT|PS)$")
_BOLD_TOKENS = ("bold", "black", "heavy")
_ITALIC_TOKENS = ("italic", "oblique")
_NIMBUS_ITALIC_SUFFIX = re.compile(r"Ital$")  # e.g. NimbusRomNo9L-ReguItal (case-sensitive)
_MONO_TOKENS = ("mono", "courier", "consol", "typewriter")
# TeX Computer Modern / Latin Modern style names: cmbx10 = bold, cmti10 = italic.
_TEX_BOLD = re.compile(r"^(cm|lm|sf)?(bx|b)\d", re.IGNORECASE)
_TEX_ITALIC = re.compile(r"^(cm|lm)(ti|sl|mi)\d", re.IGNORECASE)
_TEX_MONO = re.compile(r"^(cm|lm)tt\d", re.IGNORECASE)


def normalize_font_name(raw_name: str | None) -> str:
    """Strip the 6-letter subset prefix; return ``'unknown'`` for empty names."""
    name = (raw_name or "").strip()
    name = _SUBSET_PREFIX.sub("", name)
    return name or UNKNOWN_FONT


def font_family(raw_name: str | None) -> str:
    """Best-effort family name, e.g. ``'Arial-BoldMT'`` -> ``'Arial'``."""
    name = normalize_font_name(raw_name)
    if name == UNKNOWN_FONT:
        return UNKNOWN_FONT
    family = _FAMILY_SPLIT.split(name, maxsplit=1)[0]
    stripped = _TRAILING_VENDOR_SUFFIX.sub("", family)
    return stripped or family or UNKNOWN_FONT


def _name_has(name: str, tokens: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in tokens)


def is_bold_font(raw_name: str | None, flags: int = 0) -> bool:
    name = normalize_font_name(raw_name)
    if flags & FLAG_BOLD or _name_has(name, _BOLD_TOKENS) or _TEX_BOLD.match(name):
        return True
    # URW Nimbus clones (common in arXiv papers) use "Medi" for bold.
    lowered = name.lower()
    return "nimbus" in lowered and "medi" in lowered


def is_italic_font(raw_name: str | None, flags: int = 0) -> bool:
    name = normalize_font_name(raw_name)
    return bool(
        flags & FLAG_ITALIC
        or _name_has(name, _ITALIC_TOKENS)
        or _NIMBUS_ITALIC_SUFFIX.search(name)
        or _TEX_ITALIC.match(name)
    )


def is_monospace_font(raw_name: str | None, flags: int = 0) -> bool:
    name = normalize_font_name(raw_name)
    return bool(flags & FLAG_MONOSPACED or _name_has(name, _MONO_TOKENS) or _TEX_MONO.match(name))


def resolve_font_size(raw_size: Any, fallback: float) -> float:
    """Return a positive, finite font size, falling back when metadata is broken.

    ``fallback`` is typically the line's bbox height. The final result is
    always > 0 so that downstream ratios never divide by zero.
    """
    try:
        size = float(raw_size)
    except (TypeError, ValueError):
        size = math.nan
    if not math.isfinite(size) or size <= 0:
        size = fallback if math.isfinite(fallback) and fallback > 0 else 1.0
    return round(size, 2)


def span_attributes(span: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    """(bold, italic, monospace) for a PyMuPDF span dict."""
    name = span.get("font")
    flags = int(span.get("flags") or 0)
    return is_bold_font(name, flags), is_italic_font(name, flags), is_monospace_font(name, flags)
