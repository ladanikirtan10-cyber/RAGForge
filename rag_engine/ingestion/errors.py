"""Errors raised while ingesting a document.

Each class carries a stable ``code``. Callers store the code with the failed document and map
it to an HTTP status, so messages can be reworded without breaking either.
"""

from typing import ClassVar


class IngestionError(Exception):
    """Base class for every expected ingestion failure."""

    code: ClassVar[str] = "ingestion_error"


class SourceFileError(IngestionError):
    """The file is missing, unreadable, not a regular file, or has an unusable name."""

    code = "source_file_error"


class UnsupportedFormatError(IngestionError):
    """The file extension is not one RAGForge can read."""

    code = "unsupported_format"


class ContentMismatchError(IngestionError):
    """The file content contradicts its extension."""

    code = "content_mismatch"


class FileTooLargeError(IngestionError):
    """The file, or what it expands to, exceeds a configured limit."""

    code = "file_too_large"


class CorruptDocumentError(IngestionError):
    """The file claims a supported format but cannot be parsed as one."""

    code = "corrupt_document"


class PasswordProtectedError(IngestionError):
    """The file cannot be read without a password."""

    code = "password_protected"


class EmptyDocumentError(IngestionError):
    """The file holds no extractable text."""

    code = "empty_document"


class DuplicateDocumentError(IngestionError):
    """A file with identical bytes has already been ingested.

    Attributes:
        existing_document_id: The document that already holds this content.
    """

    code = "duplicate_document"

    def __init__(self, existing_document_id: str) -> None:
        super().__init__(f"This file was already ingested as document {existing_document_id}.")
        self.existing_document_id = existing_document_id
