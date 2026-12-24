"""Data types passed between ingestion steps and on to chunking."""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

AttributeValue = str | int | bool | list[str]


class DocumentFormat(StrEnum):
    """Supported formats. The value is also the file extension, without its dot."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    CSV = "csv"


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    """What the file says about itself. Every value is untrusted and may be absent."""

    title: str | None = None
    author: str | None = None
    subject: str | None = None
    created_at: datetime | None = None
    modified_at: datetime | None = None
    page_count: int | None = None
    attributes: Mapping[str, AttributeValue] = field(default_factory=dict)
    """Format-specific facts, such as a CSV's column names or a text file's encoding."""


@dataclass(frozen=True, slots=True)
class RawSegment:
    """Uncleaned text of one page, or of the whole file for formats without pages."""

    text: str
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class RawDocument:
    """What a parser returns."""

    segments: list[RawSegment]
    metadata: DocumentMetadata
    warnings: list[str] = field(default_factory=list)
    has_laid_out_lines: bool = False
    """Whether line ends come from page layout rather than from the author."""


@dataclass(frozen=True, slots=True)
class TextSegment:
    """The span ``[char_start, char_end)`` that one page occupies in the document text."""

    char_start: int
    char_end: int
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class IngestedDocument:
    """A document ready for chunking.

    ``text`` is the single source for character offsets: everything downstream (chunks,
    citations, evaluation evidence) points into it.
    """

    document_id: str
    filename: str
    format: DocumentFormat
    size_bytes: int
    sha256: str
    text: str
    segments: tuple[TextSegment, ...]
    metadata: DocumentMetadata
    warnings: tuple[str, ...] = ()

    @property
    def word_count(self) -> int:
        """Number of whitespace-separated words."""
        return len(self.text.split())

    def page_at(self, offset: int) -> int | None:
        """Return the page holding the character at ``offset``, or None without pages.

        The blank line separating two pages counts as part of the earlier one.

        Raises:
            IndexError: If ``offset`` is outside the text.
        """
        if not 0 <= offset < len(self.text):
            raise IndexError(f"Offset {offset} is outside a text of {len(self.text)} characters.")
        index = bisect_right(self.segments, offset, key=lambda segment: segment.char_start) - 1
        return self.segments[index].page_number
