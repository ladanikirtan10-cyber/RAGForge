"""Document ingestion: validation, text extraction and cleaning."""

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import IngestionError
from rag_engine.ingestion.models import (
    DocumentFormat,
    DocumentMetadata,
    IngestedDocument,
    TextSegment,
)
from rag_engine.ingestion.service import DocumentIngestor, IngestionOutcome

__all__ = [
    "DocumentFormat",
    "DocumentIngestor",
    "DocumentMetadata",
    "IngestedDocument",
    "IngestionConfig",
    "IngestionError",
    "IngestionOutcome",
    "TextSegment",
]
