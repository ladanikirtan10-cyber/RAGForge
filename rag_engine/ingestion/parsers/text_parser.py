"""Plain-text parsing and the character decoding shared with CSV."""

import codecs
from pathlib import Path
from typing import NamedTuple

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import CorruptDocumentError
from rag_engine.ingestion.models import DocumentMetadata, RawDocument, RawSegment

# UTF-32-LE starts with the UTF-16-LE mark, so it has to be tried first.
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class DecodedText(NamedTuple):
    """Text, the encoding it was read with, and any doubts about that choice."""

    text: str
    encoding: str
    warnings: list[str]


def read_text(path: Path, config: IngestionConfig) -> DecodedText:
    """Decode a file by its byte-order mark, else as UTF-8, else as Windows-1252.

    The last step is a guess, so it is reported as a warning.

    Raises:
        CorruptDocumentError: If no encoding fits.
        FileTooLargeError: If the text exceeds the character limit.
    """
    data = path.read_bytes()
    marked = next((name for mark, name in _BYTE_ORDER_MARKS if data.startswith(mark)), None)
    warnings: list[str] = []
    encoding = marked or "utf-8"
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError as error:
        if marked:
            raise CorruptDocumentError(f"The file is not valid {marked}.") from error
        encoding = "cp1252"
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            raise CorruptDocumentError(
                "The text encoding is not recognised. Save the file as UTF-8."
            ) from error
        warnings.append(
            "The file is not UTF-8 and was read as Windows-1252. "
            "Save it as UTF-8 if characters look wrong."
        )
    config.check_characters(len(text))
    return DecodedText(text, encoding, warnings)


def parse_text(path: Path, config: IngestionConfig) -> RawDocument:
    """Read a plain-text file as one segment."""
    decoded = read_text(path, config)
    return RawDocument(
        segments=[RawSegment(decoded.text)],
        metadata=DocumentMetadata(attributes={"encoding": decoded.encoding}),
        warnings=decoded.warnings,
    )
