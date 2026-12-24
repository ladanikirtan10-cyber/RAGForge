"""Rule-based sentence splitting."""

import re

from rag_engine.chunking.models import Span

# A sentence end is one of:
#   a paragraph break
#   closing punctuation (and any quotes or brackets after it) followed by space
#   full-width punctuation, which is not followed by space
_BOUNDARY = re.compile(r"\n\n+|[.!?\u2026][\"'\u201d\u2019)\]]{0,3}\s+|[\u3002\uff01\uff1f]\s*")
_LAST_WORD = re.compile(r"(\S{1,20})$")
_ABBREVIATIONS = frozenset(
    """
    dr mr mrs ms prof st no nos fig figs eq sec vol pp vs etc al approx dept inc ltd co corp
    jan feb mar apr jun jul aug sep sept oct nov dec e.g i.e cf ca
    """.split()  # noqa: SIM905
)


def split_sentences(text: str) -> list[Span]:
    """Divide ``text`` into sentences.

    The spans are contiguous and cover the whole text: the space after a sentence belongs to it.
    """
    spans: list[Span] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if match.group().startswith("\n") or _ends_sentence(text, match):
            spans.append((start, match.end()))
            start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _ends_sentence(text: str, match: re.Match[str]) -> bool:
    if match.group()[0] in "\u3002\uff01\uff1f":
        return True
    if text[match.end() : match.end() + 1].islower():
        return False
    if match.group()[0] != ".":
        return True
    word_match = _LAST_WORD.search(text, max(0, match.start() - 20), match.start())
    word = word_match.group(1).lstrip("([\"'") if word_match else ""
    is_initial = len(word) == 1 and word.isupper()
    return not is_initial and word.lower() not in _ABBREVIATIONS
