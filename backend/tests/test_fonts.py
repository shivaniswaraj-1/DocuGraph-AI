import math

import pytest

from app.pdf.fonts import (
    UNKNOWN_FONT,
    font_family,
    is_bold_font,
    is_italic_font,
    is_monospace_font,
    normalize_font_name,
    resolve_font_size,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ABCDEF+Arial-BoldMT", "Arial-BoldMT"),
        ("Helvetica", "Helvetica"),
        ("", UNKNOWN_FONT),
        (None, UNKNOWN_FONT),
        ("   ", UNKNOWN_FONT),
    ],
)
def test_normalize_font_name(raw, expected):
    assert normalize_font_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ABCDEF+Arial-BoldMT", "Arial"),
        ("TimesNewRomanPS-BoldItalicMT", "TimesNewRoman"),
        ("Helvetica-Oblique", "Helvetica"),
        ("Arial,Bold", "Arial"),
        ("Times-Roman", "Times"),
        ("CMR10", "CMR10"),
        ("", UNKNOWN_FONT),
    ],
)
def test_font_family(raw, expected):
    assert font_family(raw) == expected


@pytest.mark.parametrize(
    ("name", "flags", "bold", "italic", "mono"),
    [
        ("Helvetica", 0, False, False, False),
        ("Helvetica", 16, True, False, False),  # bold flag only
        ("Helvetica", 2, False, True, False),  # italic flag only
        ("Arial-BoldMT", 0, True, False, False),
        ("Arial-BlackItalic", 0, True, True, False),
        ("Helvetica-Oblique", 0, False, True, False),
        ("Courier", 0, False, False, True),
        ("CMBX10", 0, True, False, False),  # LaTeX bold
        ("CMTI10", 0, False, True, False),  # LaTeX italic
        ("CMTT10", 0, False, False, True),  # LaTeX typewriter
        ("CMR10", 0, False, False, False),
        ("NimbusRomNo9L-Medi", 0, True, False, False),
        ("NimbusRomNo9L-ReguItal", 0, False, True, False),
        ("DigitalSans", 0, False, False, False),  # 'ital' inside a word is not italic
    ],
)
def test_style_detection(name, flags, bold, italic, mono):
    assert is_bold_font(name, flags) is bold
    assert is_italic_font(name, flags) is italic
    assert is_monospace_font(name, flags) is mono


@pytest.mark.parametrize(
    ("raw", "fallback", "expected"),
    [
        (11.0, 13.0, 11.0),
        (10.123, 13.0, 10.12),
        (0, 13.0, 13.0),  # zero size -> bbox-height fallback
        (-4, 13.0, 13.0),
        (math.nan, 13.0, 13.0),
        ("garbage", 13.0, 13.0),
        (None, 0.0, 1.0),  # both broken -> 1.0, never zero
    ],
)
def test_resolve_font_size(raw, fallback, expected):
    assert resolve_font_size(raw, fallback) == expected
