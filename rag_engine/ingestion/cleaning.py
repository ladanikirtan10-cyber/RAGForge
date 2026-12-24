"""Normalises extracted text so that chunking, search and storage see consistent input.

Cleaning is conservative: it repairs extraction artefacts but never rewrites content. In
particular it uses Unicode NFC rather than NFKC, because NFKC would turn "x²" into "x2".

Every step runs in time linear in the input, since the text comes from untrusted files.
Applying :func:`clean_text` to its own output changes nothing.
"""

import re
import unicodedata

_SOFT_HYPHEN = "\u00ad"

_NEWLINES = re.compile(r"\r\n|[\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_SOFT_HYPHEN_BREAK = re.compile(rf"{_SOFT_HYPHEN}[^\S\n]*\n[^\S\n]*(?=\w)")
_LONE_SURROGATES = re.compile(r"[\ud800-\udfff]")
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_BLANK_LINE_RUN = re.compile(r"\n{3,}")

# U+200C and U+200D are deliberately absent: they carry meaning in Persian, Indic scripts
# and emoji sequences.
_INVISIBLE_RANGES = (
    (0x00, 0x08),  # C0 controls, except tab and newline (PostgreSQL rejects NUL in text)
    (0x0E, 0x1B),
    (0x7F, 0x84),  # DEL and C1 controls, except NEL, which is handled as a newline
    (0x86, 0x9F),
    (0xAD, 0xAD),  # soft hyphen
    (0x200B, 0x200B),  # zero-width space
    (0x200E, 0x200F),  # bidirectional marks and overrides
    (0x202A, 0x202E),
    (0x2060, 0x2060),  # word joiner
    (0x2066, 0x2069),
    (0xFEFF, 0xFEFF),  # byte-order mark
    (0xE0000, 0xE007F),  # tag characters: can smuggle instructions no reader can see
)
_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
_CHARACTER_MAP: dict[int, str | None] = {
    **{code: None for first, last in _INVISIBLE_RANGES for code in range(first, last + 1)},
    **{ord(ligature): letters for ligature, letters in _LIGATURES.items()},
}


def clean_text(text: str, *, join_hyphenated: bool = False) -> str:
    r"""Return ``text`` with extraction artefacts repaired.

    Args:
        text: Raw text from a parser.
        join_hyphenated: Rejoin words split by a hyphen at a line end ("inter-\nnational").
            Meant for formats that store laid-out lines, such as PDF. In other formats a
            hyphen at a line end was typed by the author.

    Returns:
        Text with ``\n`` newlines, single spaces, trimmed lines and at most one blank line
        between paragraphs.
    """
    text = _NEWLINES.sub("\n", text)
    text = _SOFT_HYPHEN_BREAK.sub("", text)
    text = _LONE_SURROGATES.sub("\ufffd", text)
    text = unicodedata.normalize("NFC", text.translate(_CHARACTER_MAP))
    text = _HORIZONTAL_SPACE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = _join_hyphenated_lines(lines) if join_hyphenated else "\n".join(lines)
    return _BLANK_LINE_RUN.sub("\n\n", text).strip()


def _join_hyphenated_lines(lines: list[str]) -> str:
    """Join lines with newlines, dropping hyphens that only mark a split word."""
    parts: list[str] = []
    for index, line in enumerate(lines):
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if _splits_a_word(line, following):
            parts.append(line[:-1])
        else:
            parts.append(line)
            parts.append("\n")
    return "".join(parts)


def _splits_a_word(line: str, following: str) -> bool:
    r"""Decide whether the hyphen ending ``line`` was added by line breaking.

    A fragment that already contains a hyphen ("state-of-the-") is taken as a real compound,
    and so is one followed by a digit or a capital ("GPT-4", "Anglo-Saxon"). A compound with
    a single hyphen ("well-\nknown") cannot be told apart without a dictionary and is joined.
    """
    if not line.endswith("-") or not following[:1].islower():
        return False
    fragment = line[:-1].rsplit(" ", 1)[-1]
    return fragment.isalpha() and fragment[-1].islower()
