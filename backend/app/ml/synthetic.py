"""SYNTHETIC starter data: programmatically generated PDFs with exact labels.

Purpose: exercise the training pipeline end to end and give a first model
something to learn before real documents are annotated. The generator places
every line itself, so labels are exact *for the generator* — but its layouts
are templated and far simpler than real documents.

Metrics measured on synthetic data show that the pipeline works and that the
model can learn the generator's rules. They are NOT an estimate of
real-world accuracy.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import pymupdf

from app.ml.annotation import build_annotation_frame, write_annotation_csv
from app.ml.labels import StructureLabel
from app.pdf.extractor import extract_document
from app.pdf.schemas import ExtractedDocument

GENERATOR_VERSION = "1.0"
SYNTHETIC_NOTICE = (
    "SYNTHETIC starter data generated programmatically. Labels are exact for the generator, "
    "but layouts are templated: metrics on this data are NOT real-world performance."
)

# Base-14 fonts: (regular, bold, italic)
_FAMILIES = {"helvetica": ("helv", "hebo", "heit"), "times": ("tiro", "tibo", "tiit")}
_WORDS = (
    "model data system results method analysis network training process value table layer "
    "document structure section approach performance evaluation feature input output error "
    "baseline sample design study framework function parameter algorithm memory signal risk "
    "control quality pipeline example measure response task image language text graph policy "
    "the of and to in for with on by from that this which these are is was were be can may "
    "we our it as an a at more than each both between under over using based shows improves "
    "reduces increases provides describes proposed observed reported large small simple robust "
    "efficient accurate stable general specific final initial standard common typical overall"
).split()
_RUNNING_HEADERS = ("Technical Report", "Journal of Applied Systems", "Draft – Internal Review", "Proceedings of the Workshop")
_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")


@dataclass(frozen=True)
class SyntheticStyle:
    page_size: tuple[float, float]
    margin: float
    two_column: bool
    gutter: float
    body_fonts: tuple[str, str, str]
    heading_fonts: tuple[str, str, str]
    body_size: float
    leading: float
    justify: bool
    paragraph_indent: float
    title_size: float
    title_center: bool
    heading_sizes: tuple[float, float, float]
    h3_italic: bool
    numbering: str  # decimal | decimal_dot | roman | none
    header_text: str | None
    header_align: str
    header_on_first_page: bool
    footer_format: str | None
    footer_align: str
    caption_italic: bool
    caption_size: float


@dataclass(frozen=True)
class PlacedLine:
    page_number: int
    text: str
    x0: float
    x1: float
    baseline: float
    size: float
    label: StructureLabel


@dataclass(frozen=True)
class SyntheticDocument:
    seed: int
    pdf_bytes: bytes
    placed: tuple[PlacedLine, ...]
    style: SyntheticStyle


def random_style(rng: random.Random) -> SyntheticStyle:
    body = rng.choice([9.0, 9.5, 10.0, 10.5, 11.0, 12.0])
    body_family = rng.choice(sorted(_FAMILIES))
    heading_family = body_family if rng.random() < 0.6 else rng.choice(sorted(_FAMILIES))
    return SyntheticStyle(
        page_size=rng.choice([(595.0, 842.0), (612.0, 792.0)]),
        margin=round(rng.uniform(50, 80), 1),
        two_column=rng.random() < 0.4,
        gutter=round(rng.uniform(14, 24), 1),
        body_fonts=_FAMILIES[body_family],
        heading_fonts=_FAMILIES[heading_family],
        body_size=body,
        leading=round(rng.uniform(1.15, 1.4), 2),
        justify=rng.random() < 0.6,
        paragraph_indent=rng.choice([0.0, 0.0, body, body * 1.5]),
        title_size=body + rng.choice([6, 8, 10, 12]),
        title_center=rng.random() < 0.7,
        heading_sizes=(body + rng.choice([3, 4, 5, 6]), body + rng.choice([1.5, 2, 2.5]), body + rng.choice([0, 0.5, 1])),
        h3_italic=rng.random() < 0.4,
        numbering=rng.choice(["decimal", "decimal_dot", "roman", "none"]),
        header_text=rng.choice(_RUNNING_HEADERS) if rng.random() < 0.7 else None,
        header_align=rng.choice(["left", "center", "right"]),
        header_on_first_page=rng.random() < 0.3,
        footer_format=rng.choice(["{n}", "Page {n}", "- {n} -", "{n} of {N}"]) if rng.random() < 0.8 else None,
        footer_align=rng.choice(["center", "right"]),
        caption_italic=rng.random() < 0.5,
        caption_size=max(7.0, body - rng.choice([0, 1, 1.5, 2])),
    )


def _sentence(rng: random.Random, lo: int = 6, hi: int = 18) -> str:
    words = [rng.choice(_WORDS) for _ in range(rng.randint(lo, hi))]
    if rng.random() < 0.2:
        words.insert(rng.randrange(len(words)), str(rng.randint(2, 999)))
    text = " ".join(words)
    return text[0].upper() + text[1:] + "."


def _title_words(rng: random.Random, lo: int, hi: int) -> str:
    words = [rng.choice(_WORDS) for _ in range(rng.randint(lo, hi))]
    return " ".join(w.capitalize() if i == 0 or len(w) > 3 else w for i, w in enumerate(words))


_FONT_CACHE: dict[str, pymupdf.Font] = {}


def _font(name: str) -> pymupdf.Font:
    if name not in _FONT_CACHE:
        _FONT_CACHE[name] = pymupdf.Font(name)
    return _FONT_CACHE[name]


@lru_cache(maxsize=50_000)
def _width(text: str, font: str, size: float) -> float:
    return _font(font).text_length(text, fontsize=size)


def wrap_text(text: str, font: str, size: float, width: float, first_width: float | None = None) -> list[str]:
    """Greedy word wrap; ``first_width`` allows a first-line indent.

    Base-14 widths are additive (no kerning), so word widths are summed
    instead of re-measuring the growing line.
    """
    space = _width(" ", font, size)
    lines: list[str] = []
    current: list[str] = []
    current_width = 0.0
    for word in text.split():
        limit = first_width if (first_width is not None and not lines) else width
        word_width = _width(word, font, size)
        candidate_width = current_width + (space if current else 0.0) + word_width
        if current and candidate_width > limit:
            lines.append(" ".join(current))
            current, current_width = [word], word_width
        else:
            current.append(word)
            current_width = candidate_width
    if current:
        lines.append(" ".join(current))
    return lines


class _Layout:
    """Minimal flow layout: columns, pages, and a record of every placed line."""

    def __init__(self, style: SyntheticStyle) -> None:
        self.s = style
        self.doc = pymupdf.open()
        self.width, self.height = style.page_size
        self.placed: list[PlacedLine] = []
        # One TextWriter per page: page.insert_text() rescans the whole content
        # stream on every call (O(n^2) per page); a writer is flushed once.
        self.writers: list[pymupdf.TextWriter] = []
        self.page: pymupdf.Page | None = None
        self.page_number = 0
        self.content_top = style.margin
        self.content_bottom = self.height - style.margin
        self._new_page()

    @property
    def columns(self) -> list[tuple[float, float]]:
        m, full = self.s.margin, self.width - 2 * self.s.margin
        if not self.s.two_column:
            return [(m, full)]
        col = (full - self.s.gutter) / 2
        return [(m, col), (m + col + self.s.gutter, col)]

    @property
    def column(self) -> tuple[float, float]:
        return self.columns[self.col]

    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=self.width, height=self.height)
        self.writers.append(pymupdf.TextWriter(self.page.rect))
        self.page_number += 1
        self.col = 0
        self.column_top = self.content_top
        self.y = self.column_top

    def next_column(self) -> None:
        if self.col + 1 < len(self.columns):
            self.col += 1
            self.y = self.column_top
        else:
            self._new_page()

    def ensure(self, height: float) -> None:
        if self.y + height > self.content_bottom and self.y > self.column_top:
            self.next_column()

    def write(self, page_number: int, x: float, baseline: float, text: str, font: str, size: float) -> None:
        self.writers[page_number - 1].append((x, baseline), text, font=_font(font), fontsize=size)

    def flush(self) -> None:
        for page, writer in zip(self.doc, self.writers):
            writer.write_text(page)

    def line(
        self,
        text: str,
        x: float,
        size: float,
        font: str,
        label: StructureLabel,
        *,
        justify_width: float | None = None,
        marker: tuple[str, float] | None = None,
    ) -> None:
        baseline = self.y + size * 0.9
        x_start = x
        if marker is not None:
            marker_text, marker_x = marker
            self.write(self.page_number, marker_x, baseline, marker_text, font, size)
            x_start = marker_x
        words = text.split()
        if justify_width and len(words) > 1:
            widths = [_width(w, font, size) for w in words]
            gap = (justify_width - sum(widths)) / (len(words) - 1)
            cursor = x
            for word, w in zip(words, widths):
                self.write(self.page_number, cursor, baseline, word, font, size)
                cursor += w + gap
            x1 = x + justify_width
        else:
            self.write(self.page_number, x, baseline, text, font, size)
            x1 = x + _width(text, font, size)
        full_text = f"{marker[0]} {text}" if marker else text
        self.placed.append(PlacedLine(self.page_number, full_text, x_start, x1, baseline, size, label))
        self.y += size * self.s.leading


def _number(style: SyntheticStyle, counters: list[int], level: int) -> str:
    parts = counters[:level]
    if style.numbering == "none":
        return ""
    if style.numbering == "roman":
        return [f"{_ROMAN[(parts[0] - 1) % len(_ROMAN)]}.", f"{chr(64 + min(parts[-1], 26))}.", f"{parts[-1]})"][level - 1]
    dotted = ".".join(str(p) for p in parts)
    return dotted + ("." if style.numbering == "decimal_dot" else "")


def _title(L: _Layout, rng: random.Random) -> None:
    s = L.s
    font, width = s.heading_fonts[1], L.width - 2 * s.margin
    for text in wrap_text(_title_words(rng, 4, 11), font, s.title_size, width * 0.85):
        x = s.margin + (width - _width(text, font, s.title_size)) / 2 if s.title_center else s.margin
        L.line(text, x, s.title_size, font, StructureLabel.DOCUMENT_TITLE)
    L.y += s.body_size * rng.uniform(1.5, 3.0)
    L.column_top = L.y  # columns on page 1 start below the full-width title


def _heading(L: _Layout, rng: random.Random, level: int, number: str) -> None:
    s = L.s
    size = s.heading_sizes[level - 1]
    font = s.body_fonts[2] if (level == 3 and s.h3_italic) else s.heading_fonts[1]
    label = (StructureLabel.HEADING_H1, StructureLabel.HEADING_H2, StructureLabel.HEADING_H3)[level - 1]
    text = f"{number} {_title_words(rng, 1, 5)}".strip()
    L.y += size * rng.uniform(0.6, 1.2)
    _, width = L.column
    lines = wrap_text(text, font, size, width)
    L.ensure(len(lines) * size * s.leading + 2 * s.body_size * s.leading)  # keep with next line
    for text_line in lines:
        L.ensure(size * s.leading)
        L.line(text_line, L.column[0], size, font, label)
    L.y += size * 0.3


def _paragraph(L: _Layout, rng: random.Random, indent: float) -> None:
    s = L.s
    font, size = s.body_fonts[0], s.body_size
    _, width = L.column
    text = " ".join(_sentence(rng) for _ in range(rng.randint(2, 5)))
    lines = wrap_text(text, font, size, width, first_width=width - indent)
    for i, text_line in enumerate(lines):
        L.ensure(size * s.leading)
        x, width = L.column
        offset = indent if i == 0 else 0.0
        justify = width - offset if (s.justify and i < len(lines) - 1) else None
        L.line(text_line, x + offset, size, font, StructureLabel.BODY_TEXT, justify_width=justify)
    if not indent:
        L.y += size * 0.5


def _list(L: _Layout, rng: random.Random) -> None:
    s = L.s
    font, size = s.body_fonts[0], s.body_size
    kind = rng.choice(["•", "–", "1.", "(a)"])
    indent = rng.uniform(8, 22)
    L.y += size * 0.3
    for k in range(rng.randint(2, 5)):
        marker = {"1.": f"{k + 1}.", "(a)": f"({chr(97 + k)})"}.get(kind, kind)
        _, width = L.column
        marker_offset = indent + _width(marker, font, size) + rng.uniform(4, 6)
        lines = wrap_text(_sentence(rng, 4, 22), font, size, width - marker_offset)
        for i, text_line in enumerate(lines):
            L.ensure(size * s.leading)
            x, _ = L.column
            L.line(
                text_line,
                x + marker_offset,
                size,
                font,
                StructureLabel.LIST_ITEM,
                marker=(marker, x + indent) if i == 0 else None,
            )
    L.y += size * 0.5


def _figure(L: _Layout, rng: random.Random, figure_no: int, table_no: int) -> tuple[int, int]:
    s = L.s
    font = s.body_fonts[2] if s.caption_italic else s.body_fonts[0]
    size = s.caption_size
    is_table = rng.random() < 0.3
    if is_table:
        table_no += 1
        prefix = rng.choice([f"Table {table_no}:", f"Table {table_no}."])
    else:
        figure_no += 1
        prefix = rng.choice([f"Figure {figure_no}:", f"Fig. {figure_no}.", f"Figure {figure_no}."])
    _, width = L.column
    caption = wrap_text(f"{prefix} {_sentence(rng, 5, 25)}", font, size, width)
    box_h = rng.uniform(50, 120)
    L.ensure(box_h + (len(caption) + 2) * size * s.leading)
    x, width = L.column
    box_w = width * rng.uniform(0.6, 1.0)

    def draw_box() -> None:
        rect = pymupdf.Rect(x + (width - box_w) / 2, L.y, x + (width + box_w) / 2, L.y + box_h)
        L.page.draw_rect(rect, color=(0.6, 0.6, 0.6), fill=(0.9, 0.9, 0.9))
        L.y += box_h + size * 0.6

    L.y += size * 0.5
    if not is_table:
        draw_box()
    centre = len(caption) == 1 and rng.random() < 0.5
    for text_line in caption:
        cx = x + (width - _width(text_line, font, size)) / 2 if centre else x
        L.line(text_line, cx, size, font, StructureLabel.CAPTION)
    if is_table:
        L.y += size * 0.3
        draw_box()
    L.y += size * 0.5
    return figure_no, table_no


def _running_heads(L: _Layout, rng: random.Random) -> None:
    s = L.s
    total = L.doc.page_count
    header_size, footer_size = rng.choice([8.0, 8.5, 9.0]), rng.choice([8.0, 9.0, 10.0])
    left, right = s.margin, L.width - s.margin

    def aligned_x(text: str, align: str, font: str, size: float) -> float:
        w = _width(text, font, size)
        return {"left": left, "center": (L.width - w) / 2, "right": right - w}[align]

    for page_number in range(1, total + 1):
        if s.header_text and (page_number > 1 or s.header_on_first_page):
            font = s.body_fonts[2]
            x = aligned_x(s.header_text, s.header_align, font, header_size)
            baseline = s.margin * 0.55
            L.write(page_number, x, baseline, s.header_text, font, header_size)
            L.placed.append(PlacedLine(page_number, s.header_text, x, x + _width(s.header_text, font, header_size), baseline, header_size, StructureLabel.HEADER))
        if s.footer_format:
            text = s.footer_format.format(n=page_number, N=total)
            font = s.body_fonts[0]
            x = aligned_x(text, s.footer_align, font, footer_size)
            baseline = L.height - s.margin * 0.45
            L.write(page_number, x, baseline, text, font, footer_size)
            L.placed.append(PlacedLine(page_number, text, x, x + _width(text, font, footer_size), baseline, footer_size, StructureLabel.FOOTER))


def generate_document(seed: int) -> SyntheticDocument:
    """Generate one synthetic document (deterministic for a given seed)."""
    rng = random.Random(seed)
    style = random_style(rng)
    L = _Layout(style)
    _title(L, rng)
    target_pages = rng.randint(2, 4)
    figure_no = table_no = 0
    counters = [0, 0, 0]

    def blocks(n: int) -> None:
        nonlocal figure_no, table_no
        first = True
        for _ in range(n):
            choice = rng.random()
            if first or choice < 0.6:
                _paragraph(L, rng, 0.0 if first else style.paragraph_indent)
            elif choice < 0.8:
                _list(L, rng)
            else:
                figure_no, table_no = _figure(L, rng, figure_no, table_no)
            first = False

    while L.page_number <= target_pages and counters[0] < 12:
        counters[:] = [counters[0] + 1, 0, 0]
        _heading(L, rng, 1, _number(style, counters, 1))
        blocks(rng.randint(1, 3))
        for _ in range(rng.randint(0, 3)):
            counters[1] += 1
            counters[2] = 0
            _heading(L, rng, 2, _number(style, counters, 2))
            blocks(rng.randint(1, 2))
            for _ in range(rng.choice([0, 0, 1, 2])):
                counters[2] += 1
                _heading(L, rng, 3, _number(style, counters, 3))
                blocks(rng.randint(1, 2))
    _running_heads(L, rng)
    L.flush()
    pdf_bytes = L.doc.tobytes()
    L.doc.close()
    return SyntheticDocument(seed, pdf_bytes, tuple(L.placed), style)


@dataclass(frozen=True)
class LabelAssignment:
    labels: dict[str, StructureLabel]
    unmatched: list[str]  # extracted lines with no generator line underneath
    ambiguous: list[str]  # extracted lines overlapping generator lines with different labels


def assign_labels(document: ExtractedDocument, placed: Sequence[PlacedLine]) -> LabelAssignment:
    """Map each extracted line to the generator line on the same baseline."""
    by_page: dict[int, list[PlacedLine]] = defaultdict(list)
    for item in placed:
        by_page[item.page_number].append(item)
    labels: dict[str, StructureLabel] = {}
    unmatched: list[str] = []
    ambiguous: list[str] = []
    for line in document.lines:
        candidates = []
        for item in by_page[line.page_number]:
            if not line.bbox.y0 - 1 <= item.baseline <= line.bbox.y1 + 1:
                continue
            overlap = min(line.bbox.x1, item.x1) - max(line.bbox.x0, item.x0)
            if overlap > 0:
                candidates.append((overlap, item))
        if not candidates:
            unmatched.append(line.line_id)
            continue
        if len({item.label for _, item in candidates}) > 1:
            ambiguous.append(line.line_id)
        labels[line.line_id] = max(candidates, key=lambda c: c[0])[1].label
    return LabelAssignment(labels, unmatched, ambiguous)


def build_synthetic_corpus(out_dir: str | Path, n_docs: int, seed: int, *, overwrite: bool = False) -> dict:
    """Write ``pdfs/*.pdf`` + ``labels/*.csv`` + ``manifest.json`` under ``out_dir``.

    Unmatched or ambiguous lines are written with an EMPTY label (excluded
    from training) and counted in the manifest; they are never guessed.
    """
    out_dir = Path(out_dir)
    pdf_dir, label_dir = out_dir / "pdfs", out_dir / "labels"
    if (out_dir / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"Synthetic corpus already exists in {out_dir}; pass overwrite=True to regenerate")
    for folder in (pdf_dir, label_dir):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("synthetic_*.*"):
            old.unlink()

    totals: Counter[str] = Counter()
    unmatched = ambiguous = lines = 0
    for i in range(n_docs):
        synthetic = generate_document(seed * 100_000 + i)
        name = f"synthetic_{i:04d}"
        pdf_path = pdf_dir / f"{name}.pdf"
        pdf_path.write_bytes(synthetic.pdf_bytes)
        document = extract_document(pdf_path)
        assignment = assign_labels(document, synthetic.placed)
        frame = build_annotation_frame(document, pdf_path.name)
        excluded = set(assignment.unmatched) | set(assignment.ambiguous)
        frame["label"] = [
            "" if lid in excluded else assignment.labels[lid].name for lid in frame["line_id"]
        ]
        frame["notes"] = ["synthetic" if lid not in excluded else "synthetic: unmatched/ambiguous" for lid in frame["line_id"]]
        write_annotation_csv(frame, label_dir / f"{name}.csv", overwrite=True)
        totals.update(label for label in frame["label"] if label)
        unmatched += len(assignment.unmatched)
        ambiguous += len(assignment.ambiguous)
        lines += len(frame)

    manifest = {
        "notice": SYNTHETIC_NOTICE,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "documents": n_docs,
        "lines": lines,
        "unmatched_lines": unmatched,
        "ambiguous_lines": ambiguous,
        "label_counts": dict(sorted(totals.items())),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def style_summary(style: SyntheticStyle) -> dict:
    return asdict(style)
