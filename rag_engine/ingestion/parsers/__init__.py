"""One parser per format, looked up by :data:`PARSERS`."""

from collections.abc import Callable, Mapping
from pathlib import Path

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.models import DocumentFormat, RawDocument
from rag_engine.ingestion.parsers.csv_parser import parse_csv
from rag_engine.ingestion.parsers.docx_parser import parse_docx
from rag_engine.ingestion.parsers.pdf_parser import parse_pdf
from rag_engine.ingestion.parsers.text_parser import parse_text

Parser = Callable[[Path, IngestionConfig], RawDocument]

PARSERS: Mapping[DocumentFormat, Parser] = {
    DocumentFormat.PDF: parse_pdf,
    DocumentFormat.DOCX: parse_docx,
    DocumentFormat.TXT: parse_text,
    DocumentFormat.CSV: parse_csv,
}

__all__ = ["PARSERS", "Parser"]
