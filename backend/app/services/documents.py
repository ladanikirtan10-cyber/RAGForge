"""Receives, lists and removes documents."""

import shutil
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.core.errors import AppError
from backend.app.database.session import Sessions
from backend.app.models import Document, DocumentFile, DocumentStatus
from backend.app.services.indexing import file_path
from rag_engine.ingestion import DocumentFormat
from rag_engine.ingestion.errors import ContentMismatchError, FileTooLargeError
from rag_engine.ingestion.files import check_file, detect_format, safe_filename, sha256_of

_BLOCK = 1024 * 1024
_GENERIC = {"", "application/octet-stream", "binary/octet-stream"}
_MIME_TYPES = {
    DocumentFormat.PDF: {"application/pdf", "application/x-pdf"},
    DocumentFormat.DOCX: {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
    },
    DocumentFormat.TXT: {"text/plain", "text/markdown"},
    # Windows reports CSV files as Excel files.
    DocumentFormat.CSV: {"text/csv", "text/plain", "application/csv", "application/vnd.ms-excel"},
}


def store_upload(
    settings: Settings,
    sessions: Sessions,
    knowledge_base_id: uuid.UUID,
    file: BinaryIO,
    filename: str,
    content_type: str | None,
) -> Document:
    """Check an upload, keep the file, and record it as ``pending``.

    The first bytes, the extension and the declared type must agree. The file is stored under a
    generated name.

    Raises:
        IngestionError: If the file is not acceptable.
        AppError: If the knowledge base already holds the same content.
    """
    name = safe_filename(filename)
    incoming = settings.storage_dir / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    temporary = incoming / uuid.uuid4().hex
    try:
        _receive(file, temporary, settings.ingestion.max_file_bytes)
        size = check_file(temporary, max_bytes=settings.ingestion.max_file_bytes)
        document_format = detect_format(temporary, name)
        _check_mime(content_type, document_format)
        document = Document(
            id=uuid.uuid4(),
            knowledge_base_id=knowledge_base_id,
            filename=name,
            format=document_format.value,
            size_bytes=size,
            sha256=sha256_of(temporary),
            status=DocumentStatus.PENDING,
        )
        target = None if settings.stateless else file_path(settings, document)
        _record(sessions, document, temporary, target)
        return document
    finally:
        temporary.unlink(missing_ok=True)


def _receive(file: BinaryIO, target: Path, max_bytes: int) -> None:
    written = 0
    with target.open("wb") as output:
        while block := file.read(_BLOCK):
            written += len(block)
            if written > max_bytes:
                raise FileTooLargeError(f"The file is larger than {max_bytes // _BLOCK} MB.")
            output.write(block)


def _check_mime(content_type: str | None, document_format: DocumentFormat) -> None:
    declared = (content_type or "").partition(";")[0].strip().lower()
    if declared not in _GENERIC | _MIME_TYPES[document_format]:
        raise ContentMismatchError(
            f"The file is declared as {declared}, which does not fit .{document_format}."
        )


def _record(sessions: Sessions, document: Document, source: Path, target: Path | None) -> None:
    """Insert the row and keep the file, or do neither. Without a target, the database keeps it."""
    try:
        with sessions.begin() as session:
            session.add(document)
            session.flush()  # the unique constraint decides between simultaneous uploads
            if target:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
            else:
                session.add(DocumentFile(document_id=document.id, content=source.read_bytes()))
    except IntegrityError as error:
        with sessions() as session:
            existing = session.scalar(
                select(Document.id).where(
                    Document.knowledge_base_id == document.knowledge_base_id,
                    Document.sha256 == document.sha256,
                )
            )
        if existing is None:  # the knowledge base was deleted
            raise AppError(404, "not_found", "Knowledge base not found.") from error
        raise AppError(
            409,
            "duplicate_document",
            "The knowledge base already contains this file.",
            details={"document_id": str(existing)},
        ) from error
    except BaseException:
        if target:
            target.unlink(missing_ok=True)
        raise


def delete_file(settings: Settings, document: Document) -> None:
    """Delete the stored file of a document."""
    file_path(settings, document).unlink(missing_ok=True)


def delete_folder(settings: Settings, knowledge_base_id: uuid.UUID) -> None:
    """Delete the stored files of a knowledge base."""
    folder = settings.documents_dir / str(knowledge_base_id)
    if folder.exists():
        shutil.rmtree(folder)
