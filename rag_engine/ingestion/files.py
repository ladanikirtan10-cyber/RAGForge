"""Checks a file before anything parses it: name, size, real format and hash."""

import hashlib
import unicodedata
from pathlib import Path

from rag_engine.ingestion.errors import (
    ContentMismatchError,
    EmptyDocumentError,
    FileTooLargeError,
    SourceFileError,
    UnsupportedFormatError,
)
from rag_engine.ingestion.models import DocumentFormat

_SNIFF_BYTES = 4096
_PDF_HEADER_WINDOW = 1024  # readers accept a header anywhere in the first 1024 bytes
_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")
_WIDE_TEXT_BOMS = (b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff")


def safe_filename(name: str) -> str:
    """Reduce an untrusted filename to its last path component, without control characters.

    Raises:
        SourceFileError: If nothing usable remains.
    """
    last = name.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = "".join(char for char in last if unicodedata.category(char)[0] != "C").strip()
    if cleaned in {"", ".", ".."}:
        raise SourceFileError("The file has no usable name.")
    return cleaned


def check_file(path: Path, *, max_bytes: int) -> int:
    """Return the size of ``path`` after checking that it is a file worth opening.

    Raises:
        SourceFileError: If it is missing or not a regular file.
        EmptyDocumentError: If it has no bytes.
        FileTooLargeError: If it is larger than ``max_bytes``.
    """
    if not path.is_file():
        raise SourceFileError("The file does not exist or is not a regular file.")
    size = path.stat().st_size
    if size == 0:
        raise EmptyDocumentError("The file is empty (0 bytes).")
    if size > max_bytes:
        raise FileTooLargeError(f"The file has {size:,} bytes; the limit is {max_bytes:,}.")
    return size


def detect_format(path: Path, filename: str) -> DocumentFormat:
    """Return the format claimed by ``filename``, after checking that the content agrees.

    Args:
        path: Where the bytes are. Its own name is ignored, because uploads are stored under
            generated names.
        filename: The name the user gave the file.

    Raises:
        UnsupportedFormatError: If the extension is not supported.
        ContentMismatchError: If the first bytes contradict the extension.
    """
    extension = Path(filename).suffix.lower().removeprefix(".")
    try:
        claimed = DocumentFormat(extension)
    except ValueError:
        supported = ", ".join(f".{fmt}" for fmt in DocumentFormat)
        found = f"'.{extension}' files are" if extension else "Files without an extension are"
        raise UnsupportedFormatError(f"{found} not supported. Use one of: {supported}.") from None

    with path.open("rb") as file:
        head = file.read(_SNIFF_BYTES)
    if claimed is DocumentFormat.DOCX and head.startswith(_OLE_MAGIC):
        raise ContentMismatchError(
            "The file is password-protected or a legacy .doc file. Save it as an unprotected .docx."
        )
    if not _content_matches(claimed, head):
        raise ContentMismatchError(f"The content of the file is not {claimed.upper()}.")
    return claimed


def _content_matches(claimed: DocumentFormat, head: bytes) -> bool:
    if claimed is DocumentFormat.PDF:
        return b"%PDF-" in head[:_PDF_HEADER_WINDOW]
    if claimed is DocumentFormat.DOCX:
        return head.startswith(_ZIP_MAGIC)
    if head.startswith(_WIDE_TEXT_BOMS):
        return True
    return b"\x00" not in head and not head.startswith((b"%PDF-", _ZIP_MAGIC, _OLE_MAGIC))


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file as hex, reading it in blocks."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
