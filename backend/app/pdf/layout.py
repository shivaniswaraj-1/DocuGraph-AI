"""Layout preprocessing: alignment, indentation and line spacing per page.

All computations are *column-aware*: a line is only compared with lines that
overlap it horizontally, so the two columns of a two-column page do not
interfere with each other's spacing or alignment.

Column reference for a line L
-----------------------------
Candidate lines overlap L horizontally and start at or left of L. Their left
edges (x0) are clustered (2 pt tolerance). A cluster with >= 2 lines is a
"strong" left edge (a column start or an indentation level).

* column left  = nearest strong left edge at or left of L
  (or the leftmost candidate edge when no strong edge exists, e.g. title pages)
* column right = right-most x1 among lines that start at that edge
* alignment    = comparison of L's left/right gaps to that column
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from app.pdf.schemas import Alignment, TextLine

CLUSTER_TOLERANCE_PT = 2.0
MAX_INDENTATION_LEVEL = 10


@dataclass
class _EdgeCluster:
    position: float
    members: list[TextLine] = field(default_factory=list)


def alignment_tolerance(page_width: float) -> float:
    return max(3.0, 0.01 * page_width)


# A right-flush line counts as RIGHT only when its left gap exceeds this share
# of the column width; smaller left gaps are first-line/list indents of
# justified text (real-PDF finding: indented paragraph starts were RIGHT/CENTER).
RIGHT_ALIGN_MIN_LEFT_GAP_SHARE = 0.25


def classify_alignment(left_gap: float, right_gap: float, tolerance: float, line_width: float) -> Alignment:
    """Classify alignment from the gaps (pt) to the column edges.

    * touching the left edge (incl. justified text)       -> LEFT
    * clear space on BOTH sides, roughly balanced          -> CENTER
    * right-flush with a large left gap (page/eq. numbers) -> RIGHT
    * anything else (indented paragraph start, list item)  -> LEFT
    """
    if left_gap <= tolerance:
        return Alignment.LEFT
    balanced = abs(left_gap - right_gap) <= max(2 * tolerance, 0.1 * (left_gap + right_gap))
    if balanced and min(left_gap, right_gap) > tolerance:
        return Alignment.CENTER
    column_width = left_gap + max(line_width, 0.0) + right_gap
    if right_gap <= tolerance and left_gap > RIGHT_ALIGN_MIN_LEFT_GAP_SHARE * column_width:
        return Alignment.RIGHT
    return Alignment.LEFT


def _cluster_left_edges(lines: Sequence[TextLine]) -> list[_EdgeCluster]:
    clusters: list[_EdgeCluster] = []
    for line in sorted(lines, key=lambda ln: ln.bbox.x0):
        if clusters and line.bbox.x0 - clusters[-1].position <= CLUSTER_TOLERANCE_PT:
            clusters[-1].members.append(line)
        else:
            clusters.append(_EdgeCluster(position=line.bbox.x0, members=[line]))
    return clusters


# Largest step between consecutive indentation levels. A larger jump to the
# left is a column gutter, not an indent (real-PDF finding: right-column lines
# under a full-width caption got indent_pt ~235 pt measured from the left column).
MAX_INDENT_STEP_EM = 4.0


def _column_start(edge: float, strong: Sequence[_EdgeCluster], font_size: float) -> float:
    """Walk left from ``edge`` through strong edges at most one indent step apart."""
    max_step = MAX_INDENT_STEP_EM * font_size
    base = edge
    while True:
        nearer = [c.position for c in strong if base - max_step <= c.position < base - CLUSTER_TOLERANCE_PT]
        if not nearer:
            return base
        base = min(nearer)


def _apply_alignment_and_indent(
    line: TextLine,
    page_lines: Sequence[TextLine],
    tol: float,
    page_width: float,
    region_strong: Sequence[_EdgeCluster],
) -> None:
    candidates = [
        m
        for m in page_lines
        if m is not line
        and m.bbox.horizontal_overlap(line.bbox) > 0
        and m.bbox.x0 <= line.bbox.x0 + tol
    ]
    candidates.append(line)
    clusters = _cluster_left_edges(candidates)
    strong = [c for c in clusters if len(c.members) >= 2]
    own = next(c for c in clusters if any(m is line for m in c.members))
    # Prefer the line's own edge when it is shared; otherwise the nearest strong
    # edge to its left. (Real-PDF finding: picking the nearest strong edge
    # within tolerance could select a table column starting 1.5 pt to the right.)
    strong_left = [c for c in strong if c.position <= line.bbox.x0 + CLUSTER_TOLERANCE_PT]
    if len(own.members) >= 2:
        chosen = own
    elif strong_left:
        chosen = max(strong_left, key=lambda c: c.position)
    else:
        chosen = min(clusters, key=lambda c: c.position)

    column_right = max((m.bbox.x1 for m in chosen.members if m is not line), default=None)
    # Only lines that do NOT sit on a shared left edge can be cross-column
    # spanners. (Real-PDF finding: a long TOC entry on a shared edge was
    # measured against its parent level and became CENTER.)
    starts_on_shared_edge = chosen is own and len(own.members) >= 2
    if not starts_on_shared_edge and column_right is not None and line.bbox.x1 > column_right + tol:
        # The line extends beyond its column (e.g. a title centred over two
        # columns): measure it against all horizontally overlapping text,
        # otherwise its right gap is forced to 0 and it looks right-aligned.
        overlapping = [m for m in page_lines if m.bbox.horizontal_overlap(line.bbox) > 0]
        ref_x0 = min(m.bbox.x0 for m in overlapping)
        ref_x1 = max(m.bbox.x1 for m in overlapping)
    else:
        ref_x0 = chosen.position
        ref_x1 = max(m.bbox.x1 for m in [*chosen.members, line])
    left_gap = max(0.0, line.bbox.x0 - ref_x0)
    line.alignment = classify_alignment(left_gap, max(0.0, ref_x1 - line.bbox.x1), tol, line.bbox.width)
    # Fallback for sparse pages, where few/short lines give a weak column
    # reference (no left edge shared by >= 2 lines, or the line is not at that
    # edge): a line centred on the page is CENTER (e.g. footers, cover titles).
    weak_reference = not strong or left_gap > tol
    if (
        line.alignment != Alignment.CENTER
        and weak_reference
        and abs(line.bbox.x_center - page_width / 2) <= tol
    ):
        line.alignment = Alignment.CENTER

    _apply_indentation(line, chosen.position, strong, region_strong)


def _apply_indentation(
    line: TextLine,
    start_edge: float,
    overlapping_strong: Sequence[_EdgeCluster],
    region_strong: Sequence[_EdgeCluster],
) -> None:
    """Indentation relative to the start of the line's column.

    * Column start: walk left through shared edges of lines that OVERLAP this
      line, at most MAX_INDENT_STEP_EM per step. Overlap keeps the walk inside
      the column (real-PDF finding, BERT p7: a region-wide walk chained across
      the gutter through borderless-table columns).
    * Level count: shared edges anywhere in the region between the column
      start and the line (short nested entries such as "- item" often do not
      overlap their parent level).
    * Table text has no indentation hierarchy -> level 0 (ResNet p5).
    """
    base = _column_start(start_edge, overlapping_strong, line.font_size)
    line.indent_pt = round(max(0.0, line.bbox.x0 - base), 2)
    if line.alignment != Alignment.LEFT or line.in_table:
        line.indentation_level = 0
        return
    own = next((c for c in region_strong if any(m is line for m in c.members)), None)
    if own is not None:  # the line sits on a shared edge: count edges up to it
        levels = {c.position for c in region_strong if base + CLUSTER_TOLERANCE_PT < c.position <= own.position}
    else:  # unique edge: count shared edges strictly left of it, plus itself
        levels = {
            c.position
            for c in region_strong
            if base + CLUSTER_TOLERANCE_PT < c.position < line.bbox.x0 - CLUSTER_TOLERANCE_PT
        }
        if line.bbox.x0 > base + CLUSTER_TOLERANCE_PT:
            levels.add(line.bbox.x0)
    line.indentation_level = min(len(levels), MAX_INDENTATION_LEVEL)


def _apply_vertical_spacing(line: TextLine, page_lines: Sequence[TextLine]) -> None:
    above: TextLine | None = None
    below: TextLine | None = None
    for m in page_lines:
        if m is line or m.bbox.horizontal_overlap(line.bbox) <= 0:
            continue
        min_half_height = 0.5 * min(m.bbox.height, line.bbox.height)
        if m.bbox.y_center < line.bbox.y_center - min_half_height and m.bbox.y1 <= line.bbox.y_center:
            if above is None or m.bbox.y1 > above.bbox.y1:
                above = m
        elif m.bbox.y_center > line.bbox.y_center + min_half_height and m.bbox.y0 >= line.bbox.y_center:
            if below is None or m.bbox.y0 < below.bbox.y0:
                below = m
    line.space_before = None if above is None else round(max(0.0, line.bbox.y0 - above.bbox.y1), 2)
    line.space_after = None if below is None else round(max(0.0, below.bbox.y0 - line.bbox.y1), 2)


def compute_page_layout(page_lines: Sequence[TextLine], page_width: float) -> None:
    """Fill alignment, indentation and spacing fields of every line (in place).

    Alignment/indentation: table text and running text are handled
    independently (lines are only compared with lines that have the same
    ``in_table`` value), so table cells do not create spurious indentation
    levels for body text. Vertical spacing uses all lines, because a table
    above a line is real visual context. Run table detection *before* this.
    """
    tol = alignment_tolerance(page_width)
    for region in (
        [ln for ln in page_lines if not ln.in_table],
        [ln for ln in page_lines if ln.in_table],
    ):
        region_strong = [c for c in _cluster_left_edges(region) if len(c.members) >= 2]
        for line in region:
            _apply_alignment_and_indent(line, region, tol, page_width, region_strong)
    for line in page_lines:
        _apply_vertical_spacing(line, page_lines)
