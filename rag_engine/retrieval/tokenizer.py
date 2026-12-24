"""Splits text into the terms that keyword search matches."""

import re
import unicodedata

# Letters and digits, possibly joined by single internal punctuation: "e-104", "foo.bar", "3.5".
_WORD = re.compile(r"[^\W_]+(?:[-._'\u2019/][^\W_]+)*")
_PART = re.compile(r"[-._/]")
_UNSPACED = re.compile(r"([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+)")

STOP_WORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have how i if in into
    is it its may me my no not of on or our should so than that the their them then there these
    they this those to was we were what when where which who whom why will with would you your
    """.split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    """Return the lower-case terms of ``text``, in order.

    Compound terms give themselves and their parts: "NR-104" becomes ``nr-104``, ``nr`` and
    ``104``. The whole code is rare, so an exact match on it scores highly, while a search for
    "104" still finds it. Single letters are left out, or "E-104" would match "E-221".

    Chinese and Japanese text, which has no spaces, becomes overlapping pairs of characters.
    """
    terms: list[str] = []
    for word in _WORD.findall(unicodedata.normalize("NFKC", text).casefold()):
        for piece in filter(None, _UNSPACED.split(word)):
            if _UNSPACED.fullmatch(piece):
                pairs = [piece[i : i + 2] for i in range(len(piece) - 1)]
                terms.extend(pairs or [piece])
                continue
            terms.append(piece)
            parts = _PART.split(piece)
            if len(parts) > 1:
                terms.extend(part for part in parts if len(part) > 1 or part.isdigit())
    return terms
