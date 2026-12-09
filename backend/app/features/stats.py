"""Document-level statistics that line features are measured against."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.pdf.schemas import TextLine

StyleKey = tuple[str, float, bool, bool]

# Lines whose vertical centres differ by <= this share of the page height
# count as "the same position" for header/footer repetition.
SAME_POSITION_TOLERANCE = 0.03


def _char_weight(line: TextLine) -> int:
    return max(1, sum(1 for c in line.text if not c.isspace()))


def _size_bucket(size: float) -> float:
    return round(size * 2) / 2  # 0.5 pt buckets


def style_key(line: TextLine) -> StyleKey:
    return (line.font_family.lower(), _size_bucket(line.font_size), line.is_bold, line.is_italic)


def normalize_for_repetition(text: str) -> str:
    """Lowercase, replace digit runs with '#', collapse whitespace.

    ``"Page 3"`` and ``"Page 12"`` both become ``"page #"``.
    """
    return " ".join(re.sub(r"\d+", "#", text.lower()).split())


@dataclass(frozen=True)
class DocumentStats:
    line_count: int
    text_page_count: int
    mean_font_size: float  # character-weighted
    body_font_size: float  # character-weighted mode (0.5 pt buckets)
    body_font_family: str
    sorted_font_sizes: tuple[float, ...]
    style_counts: dict[StyleKey, int] = field(default_factory=dict)
    family_counts: dict[str, int] = field(default_factory=dict)

    def font_size_percentile(self, size: float) -> float:
        """Share of document lines with a strictly smaller font size (0..1)."""
        if not self.sorted_font_sizes:
            return 0.0
        return bisect_left(self.sorted_font_sizes, size) / len(self.sorted_font_sizes)


def compute_document_stats(lines: Sequence[TextLine]) -> DocumentStats:
    if not lines:
        return DocumentStats(0, 0, 0.0, 0.0, "", ())

    weights = [_char_weight(ln) for ln in lines]
    total_weight = sum(weights)
    mean_size = sum(ln.font_size * w for ln, w in zip(lines, weights)) / total_weight

    size_weight: Counter[float] = Counter()
    for ln, w in zip(lines, weights):
        size_weight[_size_bucket(ln.font_size)] += w
    # Highest weight wins; ties go to the smaller size (body text is rarely the largest).
    body_size = max(size_weight.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    family_weight: Counter[str] = Counter()
    for ln, w in zip(lines, weights):
        if _size_bucket(ln.font_size) == body_size:
            family_weight[ln.font_family.lower()] += w
    body_family = family_weight.most_common(1)[0][0] if family_weight else ""

    return DocumentStats(
        line_count=len(lines),
        text_page_count=len({ln.page_number for ln in lines}),
        mean_font_size=mean_size,
        body_font_size=body_size,
        body_font_family=body_family,
        sorted_font_sizes=tuple(sorted(ln.font_size for ln in lines)),
        style_counts=dict(Counter(style_key(ln) for ln in lines)),
        family_counts=dict(Counter(ln.font_family.lower() for ln in lines)),
    )


@dataclass(frozen=True)
class RepetitionFeatures:
    repeated_text_ratio: float  # share of OTHER text pages containing the same text
    repeated_same_position_ratio: float  # ... at roughly the same vertical position


def compute_repetition(
    lines: Sequence[TextLine], page_heights: dict[int, float]
) -> dict[str, RepetitionFeatures]:
    """Repeated-text features per ``line_id`` (header/footer signal)."""
    occurrences: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for ln in lines:
        height = page_heights.get(ln.page_number) or 1.0
        occurrences[normalize_for_repetition(ln.text)].append((ln.page_number, ln.bbox.y_center / height))

    other_pages = len({ln.page_number for ln in lines}) - 1
    result: dict[str, RepetitionFeatures] = {}
    for ln in lines:
        key = normalize_for_repetition(ln.text)
        height = page_heights.get(ln.page_number) or 1.0
        y_norm = ln.bbox.y_center / height
        pages_any: set[int] = set()
        pages_same: set[int] = set()
        for page, other_y in occurrences[key]:
            if page == ln.page_number:
                continue
            pages_any.add(page)
            if abs(other_y - y_norm) <= SAME_POSITION_TOLERANCE:
                pages_same.add(page)
        result[ln.line_id] = RepetitionFeatures(
            repeated_text_ratio=len(pages_any) / other_pages if other_pages > 0 else 0.0,
            repeated_same_position_ratio=len(pages_same) / other_pages if other_pages > 0 else 0.0,
        )
    return result
