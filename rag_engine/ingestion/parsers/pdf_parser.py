"""PDF parsing, one segment per page so that answers can cite page numbers."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, TypeVar

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import (
    CorruptDocumentError,
    FileTooLargeError,
    PasswordProtectedError,
)
from rag_engine.ingestion.models import DocumentMetadata, RawDocument, RawSegment
from rag_engine.ingestion.parsers.dates import as_utc

logger = logging.getLogger(__name__)

T = TypeVar("T")


def parse_pdf(path: Path, config: IngestionConfig) -> RawDocument:
    """Read the text layer of a PDF.

    Damaged pages are skipped with a warning, so one of them does not cost the user the rest
    of the document. Pages without text (blank or scanned) are listed in a warning as well.

    Raises:
        PasswordProtectedError: If the file needs a password to be read.
        CorruptDocumentError: If the file, or every page in it, is unreadable.
        FileTooLargeError: If a page or character limit is exceeded.
    """
    with path.open("rb") as file:
        reader, page_count = _open(file, config)
        segments: list[RawSegment] = []
        damaged: list[int] = []
        without_text: list[int] = []
        length = 0
        for number in range(1, page_count + 1):
            try:
                text = reader.pages[number - 1].extract_text()
            except Exception:  # broken pages raise many unrelated types
                logger.warning("pdf_page_unreadable", extra={"page": number}, exc_info=True)
                damaged.append(number)
                continue
            if not text.strip():
                without_text.append(number)
                continue
            length += len(text)
            config.check_characters(length)
            segments.append(RawSegment(text, page_number=number))
        if damaged and len(damaged) == page_count:
            raise CorruptDocumentError("No page of the PDF can be read.")
        metadata = _read_metadata(reader, page_count)

    warnings: list[str] = []
    if damaged:
        verb = "is damaged and was" if len(damaged) == 1 else "are damaged and were"
        warnings.append(f"{_name_pages(damaged).capitalize()} {verb} skipped.")
    if without_text:
        warnings.append(f"No text could be extracted from {_name_pages(without_text)}.")
    return RawDocument(segments, metadata, warnings, has_laid_out_lines=True)


def _open(file: BinaryIO, config: IngestionConfig) -> tuple[PdfReader, int]:
    try:
        reader = PdfReader(file)
        # Files that only restrict printing or copying open with an empty password.
        if reader.is_encrypted and not reader.decrypt(""):
            raise PasswordProtectedError("The PDF is password-protected.")
        page_count = len(reader.pages)
    except PasswordProtectedError:
        raise
    except (FileNotDecryptedError, NotImplementedError) as error:
        raise PasswordProtectedError("The PDF uses protection that cannot be opened.") from error
    except Exception as error:  # broken files raise many unrelated types
        raise CorruptDocumentError("The PDF is damaged and cannot be read.") from error
    if page_count > config.max_pages:
        raise FileTooLargeError(
            f"The PDF has {page_count:,} pages; the limit is {config.max_pages:,}."
        )
    return reader, page_count


def _read_metadata(reader: PdfReader, page_count: int) -> DocumentMetadata:
    info = _attempt(lambda: reader.metadata)
    if info is None:
        return DocumentMetadata(page_count=page_count)
    return DocumentMetadata(
        title=_attempt(lambda: info.title) or None,
        author=_attempt(lambda: info.author) or None,
        subject=_attempt(lambda: info.subject) or None,
        created_at=as_utc(_attempt(lambda: info.creation_date)),
        modified_at=as_utc(_attempt(lambda: info.modification_date)),
        page_count=page_count,
    )


def _attempt(read: Callable[[], T | None]) -> T | None:
    """Read one optional metadata value, treating a malformed one as absent."""
    try:
        return read()
    except Exception:
        logger.info("pdf_metadata_unreadable", exc_info=True)
        return None


def _name_pages(numbers: list[int]) -> str:
    """Return "page 4" or "pages 4, 7, 9", shortened for long lists."""
    shown = ", ".join(str(number) for number in numbers[:10])
    more = f" and {len(numbers) - 10} more" if len(numbers) > 10 else ""
    return f"page{'s' if len(numbers) > 1 else ''} {shown}{more}"
