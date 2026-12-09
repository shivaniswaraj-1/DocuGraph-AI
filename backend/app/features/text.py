"""Textual features computed from a single line's text (pure functions)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum


class NumberingKind(StrEnum):
    NONE = "none"
    NUMERIC = "numeric"  # 1.  1.2  1.2.3  (1)  2)  "1 Introduction"
    WORD_PREFIX = "word_prefix"  # Chapter 1, Section 2.3, Part II, Appendix A, § 4
    ROMAN = "roman"  # I.  iv)  (ii)
    LETTER = "letter"  # A.  b)  (c)


@dataclass(frozen=True)
class NumberingInfo:
    kind: NumberingKind
    depth: int  # 1.2.3 -> 3; 0 when no numbering


NO_NUMBERING = NumberingInfo(NumberingKind.NONE, 0)

_WORD_PREFIX = re.compile(
    r"^(?:(?:chapter|part|appendix|section)\s+|(?:sec\.|§)\s*)"
    r"(\d{1,3}(?:\.\d{1,3})*|[ivxlcdm]+\b|[a-z]\b)",
    re.IGNORECASE,
)
_NUMERIC = re.compile(r"^(\()?(\d{1,3}(?:\.\d{1,3}){0,5})(\.|\))?(?:\s+(\S+)|$)")
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}  # fmt: skip
_ROMAN = re.compile(r"^(\()?([ivx]{1,6}|[IVX]{1,6})([.)])(?:\s+\S|$)")
_VALID_ROMAN = re.compile(r"^x{0,3}(ix|iv|v?i{0,3})$")  # 1..39
_LETTER = re.compile(r"^(\()?([A-Za-z])([.)])(?:\s+\S|$)")
# Unicode bullets may touch the text; ASCII-like markers need a following space.
_BULLET = re.compile(r"^(?:[•◦▪▫‣⁃●○■□►▸➢✓✔·]\s*\S|[-–—*]\s+\S)")


def detect_numbering(text: str) -> NumberingInfo:
    """Detect section/list numbering at the start of ``text``.

    Bare numbers followed by a lowercase word or a month name without a
    terminator (``"3 apples"``, ``"1.5 million"``, ``"9 December 2026"``) are
    *not* treated as numbering.
    """
    stripped = text.strip()
    if not stripped:
        return NO_NUMBERING

    if m := _WORD_PREFIX.match(stripped):
        token = m.group(1)
        depth = token.count(".") + 1 if token[0].isdigit() else 1
        return NumberingInfo(NumberingKind.WORD_PREFIX, depth)

    if m := _NUMERIC.match(stripped):
        open_paren, number, terminator, next_word = m.groups()
        paren_ok = not open_paren or terminator == ")"
        bare_ok = next_word is None or (
            next_word[0].isupper() and next_word.lower().strip(".,") not in _MONTHS
        )
        if paren_ok and (terminator or bare_ok):
            return NumberingInfo(NumberingKind.NUMERIC, number.count(".") + 1)

    if m := _ROMAN.match(stripped):
        open_paren, numeral, terminator = m.groups()
        if (not open_paren or terminator == ")") and _VALID_ROMAN.match(numeral.lower()):
            return NumberingInfo(NumberingKind.ROMAN, 1)

    if m := _LETTER.match(stripped):
        open_paren, _, terminator = m.groups()
        if not open_paren or terminator == ")":
            return NumberingInfo(NumberingKind.LETTER, 1)

    return NO_NUMBERING


def starts_with_bullet(text: str) -> bool:
    return bool(_BULLET.match(text.strip()))


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def compute_text_features(text: str) -> dict[str, float]:
    """All textual features for one line. Safe for empty strings."""
    non_space = [c for c in text if not c.isspace()]
    letters = [c for c in non_space if c.isalpha()]
    words = text.split()
    alpha_words = [w for w in words if any(c.isalpha() for c in w)]
    title_words = sum(1 for w in alpha_words if next(c for c in w if c.isalpha()).isupper())
    numbering = detect_numbering(text)
    stripped = text.rstrip()

    return {
        "char_count": float(len(text)),
        "word_count": float(len(words)),
        "uppercase_ratio": _ratio(sum(c.isupper() for c in letters), len(letters)),
        "title_case_ratio": _ratio(title_words, len(alpha_words)),
        "digit_ratio": _ratio(sum(c.isdigit() for c in non_space), len(non_space)),
        "punctuation_ratio": _ratio(
            sum(unicodedata.category(c).startswith("P") for c in non_space), len(non_space)
        ),
        "ends_with_period": float(stripped.endswith(".")),
        "starts_with_numbering": float(numbering.kind != NumberingKind.NONE),
        "numbering_depth": float(numbering.depth),
        "numbering_is_word_prefix": float(numbering.kind == NumberingKind.WORD_PREFIX),
        "numbering_is_roman": float(numbering.kind == NumberingKind.ROMAN),
        "numbering_is_letter": float(numbering.kind == NumberingKind.LETTER),
        "starts_with_bullet": float(starts_with_bullet(text)),
    }
