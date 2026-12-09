import pytest

from app.features.text import NumberingKind, compute_text_features, detect_numbering, starts_with_bullet


@pytest.mark.parametrize(
    ("text", "kind", "depth"),
    [
        ("1. Introduction", NumberingKind.NUMERIC, 1),
        ("1 Introduction", NumberingKind.NUMERIC, 1),
        ("1.1 Background", NumberingKind.NUMERIC, 2),
        ("2.3.4 Details", NumberingKind.NUMERIC, 3),
        ("1.2. Related Work", NumberingKind.NUMERIC, 2),
        ("1. the first item", NumberingKind.NUMERIC, 1),
        ("(1) item", NumberingKind.NUMERIC, 1),
        ("2) item", NumberingKind.NUMERIC, 1),
        ("3.1", NumberingKind.NUMERIC, 2),  # number alone on its line
        ("Chapter 1", NumberingKind.WORD_PREFIX, 1),
        ("CHAPTER 12 Results", NumberingKind.WORD_PREFIX, 1),
        ("Section 2.3 Methods", NumberingKind.WORD_PREFIX, 2),
        ("Appendix A", NumberingKind.WORD_PREFIX, 1),
        ("Part II", NumberingKind.WORD_PREFIX, 1),
        ("§ 4 Scope", NumberingKind.WORD_PREFIX, 1),
        ("I. Introduction", NumberingKind.ROMAN, 1),
        ("iv) fourth", NumberingKind.ROMAN, 1),
        ("(ii) second", NumberingKind.ROMAN, 1),
        ("A. Overview", NumberingKind.LETTER, 1),
        ("(b) option", NumberingKind.LETTER, 1),
    ],
)
def test_detect_numbering_positive(text, kind, depth):
    info = detect_numbering(text)
    assert info.kind == kind
    assert info.depth == depth


@pytest.mark.parametrize(
    "text",
    [
        "3 apples were eaten",  # number + lowercase word
        "1.5 million people",  # decimal number
        "2024 was a good year",  # 4-digit year
        "9 December 2026",  # date
        "12:30 meeting",
        "3.14159 is pi",
        "sections are listed below",  # 'section' must be followed by space + number
        "Part of the system",
        "Introduction",
        "(1 unclosed",
        "",
        "   ",
    ],
)
def test_detect_numbering_negative(text):
    assert detect_numbering(text).kind == NumberingKind.NONE
    assert detect_numbering(text).depth == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("• item", True),
        ("•item", True),
        ("- item", True),
        ("* item", True),
        ("– item", True),
        ("-5 degrees", False),
        ("Normal text", False),
        ("", False),
    ],
)
def test_starts_with_bullet(text, expected):
    assert starts_with_bullet(text) is expected


def test_ratios_are_exact():
    f = compute_text_features("ABC def")
    assert f["char_count"] == 7
    assert f["word_count"] == 2
    assert f["uppercase_ratio"] == pytest.approx(3 / 6)
    assert f["title_case_ratio"] == pytest.approx(1 / 2)
    assert f["digit_ratio"] == 0.0
    assert f["punctuation_ratio"] == 0.0
    assert f["ends_with_period"] == 0.0


def test_digit_and_punctuation_ratio_ignore_whitespace():
    f = compute_text_features("AB12 a,b.")
    # non-space chars: A B 1 2 a , b .  -> 8
    assert f["digit_ratio"] == pytest.approx(2 / 8)
    assert f["punctuation_ratio"] == pytest.approx(2 / 8)
    assert f["ends_with_period"] == 1.0


def test_title_case_ignores_non_alpha_tokens():
    f = compute_text_features("1.2 Machine learning Basics")
    assert f["title_case_ratio"] == pytest.approx(2 / 3)
    assert f["starts_with_numbering"] == 1.0
    assert f["numbering_depth"] == 2.0


def test_empty_text_is_safe():
    f = compute_text_features("")
    assert all(v == 0.0 for v in f.values())


def test_numbering_one_hot_columns():
    assert compute_text_features("Chapter 3")["numbering_is_word_prefix"] == 1.0
    assert compute_text_features("II. Methods")["numbering_is_roman"] == 1.0
    assert compute_text_features("B. Results")["numbering_is_letter"] == 1.0
    plain = compute_text_features("Plain text")
    assert plain["numbering_is_word_prefix"] == plain["numbering_is_roman"] == plain["numbering_is_letter"] == 0.0
