"""Text cleaning: what is normalised, and what must survive untouched."""

import time

import pytest

from rag_engine.ingestion.cleaning import clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("a\r\nb\rc", "a\nb\nc", id="windows-and-mac-newlines"),
        pytest.param("a\u2028b\u2029c\x0cd\x85e", "a\nb\nc\nd\ne", id="unicode-line-separators"),
        pytest.param("a \t  b", "a b", id="horizontal-whitespace-runs"),
        pytest.param("a\u00a0b\u2009c", "a b c", id="exotic-spaces"),
        pytest.param("  a  \n  b  ", "a\nb", id="line-edges-trimmed"),
        pytest.param("a\n\n\n\n\nb", "a\n\nb", id="blank-line-runs"),
        pytest.param("a\n \n\t\nb", "a\n\nb", id="whitespace-only-lines-are-blank"),
        pytest.param("e\u0301", "\u00e9", id="composed-to-nfc"),
        pytest.param("e\ufb03cient \ufb01le", "efficient file", id="typographic-ligatures"),
        pytest.param("a\x00b\x07c", "abc", id="nul-and-control-chars"),
        pytest.param("\ufeffa\u200bb\u2060c", "abc", id="invisible-chars"),
        pytest.param("user\u202ename\u200e", "username", id="bidirectional-controls"),
        pytest.param("hi\U000e0049\U000e0047", "hi", id="invisible-tag-chars-used-to-hide-prompts"),
        pytest.param("a\ud800b", "a\ufffdb", id="lone-surrogate"),
        pytest.param("co\u00adoperate", "cooperate", id="soft-hyphen-inside-word"),
        pytest.param("inter\u00ad\nnational", "international", id="soft-hyphen-at-line-end"),
        pytest.param(" \n\t ", "", id="only-whitespace"),
    ],
)
def test_normalises(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("x\u00b2 + H\u2082O \u2122 \u00bd", id="super-and-subscripts"),
        pytest.param("\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645", id="persian-zwnj"),
        pytest.param("\U0001f469\u200d\U0001f4bb", id="emoji-zwj-sequence"),
        pytest.param("ERR_CONN-42 <b>&amp;</b> C++ a_b", id="technical-tokens"),
        pytest.param("\u65e5\u672c\u8a9e\u306e\u6587\u66f8", id="cjk"),
        pytest.param("first para\n\nsecond para", id="paragraph-breaks"),
    ],
)
def test_preserves_meaningful_characters(text):
    assert clean_text(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("inter-\nnational law", "international law", id="split-word"),
        pytest.param("inter- \n  national", "international", id="spaces-around-the-break"),
        pytest.param("a co-\nop-\neration", "a cooperation", id="word-split-over-three-lines"),
        pytest.param("state-of-the-\nart", "state-of-the-\nart", id="existing-compound-kept"),
        pytest.param("GPT-\n4 model", "GPT-\n4 model", id="digit-after-break-kept"),
        pytest.param("Anglo-\nSaxon", "Anglo-\nSaxon", id="capital-after-break-kept"),
        pytest.param("yes -\nno", "yes -\nno", id="dash-is-not-a-hyphen"),
        pytest.param("inter-\n\nnational", "inter-\n\nnational", id="never-across-paragraphs"),
    ],
)
def test_rejoins_words_hyphenated_at_line_ends_when_asked(raw, expected):
    assert clean_text(raw, join_hyphenated=True) == expected


def test_line_end_hyphens_are_kept_by_default():
    assert clean_text("inter-\nnational") == "inter-\nnational"


@pytest.mark.parametrize(
    "raw",
    [
        "a-\nb-c-\nd",
        "co-\nop-\neration",
        "x \u00a0\u00ad\n\n\n y\u200b \ufb01-\nle",
        "e\u200b\u0301",
        "\ufeff \r\n\r\r \x00 z",
        "a\u00ad \n b",
        "a-\u200b\nb",
    ],
)
def test_cleaning_twice_changes_nothing_more(raw):
    once = clean_text(raw, join_hyphenated=True)
    assert clean_text(once, join_hyphenated=True) == once


@pytest.mark.parametrize(
    "raw", ["-" * 1_000_000, "a" * 1_000_000, " " * 1_000_000, "a-\n" * 300_000]
)
def test_hostile_repetition_is_cleaned_in_linear_time(raw):
    started = time.perf_counter()
    clean_text(raw, join_hyphenated=True)
    assert time.perf_counter() - started < 5
