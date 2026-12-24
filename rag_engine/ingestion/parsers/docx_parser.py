"""DOCX parsing.

python-docx opens the package; the text is collected here from the document XML. The library's
own paragraph and table views silently leave out tracked insertions, content controls and text
boxes, and lost text cannot be retrieved later.

DOCX does not store page numbers (they depend on the renderer), so none are reported.
"""

import zipfile
from collections.abc import Iterator
from pathlib import Path

import docx
from docx.document import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml.ns import qn
from docx.oxml.xmlchemy import BaseOxmlElement

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import CorruptDocumentError, FileTooLargeError
from rag_engine.ingestion.models import DocumentMetadata, RawDocument, RawSegment
from rag_engine.ingestion.parsers.dates import as_utc

_PARAGRAPH = qn("w:p")
_TABLE = qn("w:tbl")
_ROW = qn("w:tr")
_CELL = qn("w:tc")
_TEXT = qn("w:t")
_TEXT_BOX = qn("w:txbxContent")
_CHARACTERS = {
    qn("w:tab"): "\t",
    qn("w:br"): "\n",
    qn("w:cr"): "\n",
    qn("w:noBreakHyphen"): "-",
}
_SKIPPED = {
    qn("w:pPr"),  # properties; also where tab *stops* live, which share a tag with tabs
    qn("w:rPr"),
    qn("w:del"),  # tracked changes are read as if accepted
    qn("w:moveFrom"),
    # Legacy copy of a text box that is already read from its modern form.
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback",
}


def parse_docx(path: Path, config: IngestionConfig) -> RawDocument:
    """Read a DOCX body, including tables, as one segment."""
    _check_expanded_size(path, config)
    try:
        document = docx.Document(str(path))
        body = document.element.body
    except Exception as error:  # the library raises many unrelated types for broken files
        raise CorruptDocumentError("The file is not a readable Word document.") from error
    if body is None:
        raise CorruptDocumentError("The Word document has no body.")

    blocks: list[str] = []
    length = 0
    for block in _blocks(body):
        length += len(block) + 2
        config.check_characters(length)
        blocks.append(block)
    return RawDocument(
        segments=[RawSegment("\n\n".join(blocks))] if blocks else [],
        metadata=_read_metadata(document),
    )


def _check_expanded_size(path: Path, config: IngestionConfig) -> None:
    """Refuse a zip bomb using the declared sizes, before anything is unpacked.

    A member that lies about its size is caught by zipfile, which never yields more than declared.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            expanded = sum(member.file_size for member in archive.infolist())
    except zipfile.BadZipFile as error:
        raise CorruptDocumentError("The Word document is truncated or damaged.") from error
    if expanded > config.max_expanded_bytes:
        raise FileTooLargeError(
            f"The document unpacks to {expanded:,} bytes; "
            f"the limit is {config.max_expanded_bytes:,}."
        )


def _blocks(parent: BaseOxmlElement) -> Iterator[str]:
    """Yield each non-blank paragraph and table below ``parent``, in document order."""
    for child in parent.iterchildren():
        if child.tag in _SKIPPED:
            continue
        if child.tag == _PARAGRAPH:
            text = _inline_text(child)
        elif child.tag == _TABLE:
            text = "\n".join(_table_rows(child))
        else:
            yield from _blocks(child)  # content controls and other wrappers
            continue
        if text.strip():
            yield text


def _table_rows(table: BaseOxmlElement) -> Iterator[str]:
    """Yield each non-blank row as its cells joined with " | ".

    A cell merged across columns is one element here, so it is read once.
    """
    for row in table.iter(_ROW):
        if next(row.iterancestors(_TABLE)) is not table:
            continue  # belongs to a nested table, which is read as part of its cell
        cells = [
            " ".join(" ".join(_blocks(cell)).split())
            for cell in row.iter(_CELL)
            if next(cell.iterancestors(_ROW)) is row
        ]
        if any(cells):
            yield " | ".join(cells)


def _inline_text(element: BaseOxmlElement) -> str:
    """Return the visible text below a paragraph or one of its parts."""
    parts: list[str] = []
    for child in element.iterchildren():
        if child.tag in _SKIPPED:
            continue
        if child.tag == _TEXT:
            parts.append(child.text or "")
        elif child.tag in _CHARACTERS:
            parts.append(_CHARACTERS[child.tag])
        elif child.tag == _TEXT_BOX:
            parts.append("\n" + "\n".join(_blocks(child)) + "\n")
        else:
            parts.append(_inline_text(child))
    return "".join(parts)


def _read_metadata(document: Document) -> DocumentMetadata:
    try:
        document.part.package.part_related_by(RELATIONSHIP_TYPE.CORE_PROPERTIES)
    except KeyError:
        # python-docx would invent properties here, dated now.
        return DocumentMetadata()
    properties = document.core_properties
    return DocumentMetadata(
        title=properties.title or None,
        author=properties.author or None,
        subject=properties.subject or None,
        created_at=as_utc(properties.created),
        modified_at=as_utc(properties.modified),
    )
