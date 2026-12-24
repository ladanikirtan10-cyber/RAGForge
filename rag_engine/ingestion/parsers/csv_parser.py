"""CSV parsing.

Each row becomes one line that repeats its column names ("name: Ada | role: Engineer"), so a
row still makes sense when a chunk holds it without the header.
"""

import csv
import io
from collections import Counter
from itertools import islice
from pathlib import Path

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import CorruptDocumentError
from rag_engine.ingestion.models import DocumentMetadata, RawDocument, RawSegment
from rag_engine.ingestion.parsers.text_parser import read_text

_DELIMITERS = (",", ";", "\t", "|")
_SAMPLE_CHARACTERS = 65_536
_SAMPLE_ROWS = 50


def parse_csv(path: Path, config: IngestionConfig) -> RawDocument:
    """Read a CSV file whose first non-empty row holds the column names."""
    decoded = read_text(path, config)
    delimiter = _detect_delimiter(decoded.text[:_SAMPLE_CHARACTERS])
    reader = csv.reader(io.StringIO(decoded.text, newline=""), delimiter=delimiter)
    lines: list[str] = []
    header: list[str] = []
    length = 0
    try:
        for row in reader:
            cells = [" ".join(cell.split()) for cell in row]
            if not any(cells):
                continue
            if not header:
                header = cells
                continue
            line = _render_row(header, cells)
            length += len(line) + 1
            config.check_characters(length)
            lines.append(line)
    except csv.Error as error:
        raise CorruptDocumentError(
            f"The CSV cannot be read near line {reader.line_num}: {error}."
        ) from error

    return RawDocument(
        segments=[RawSegment("\n".join(lines))] if lines else [],
        metadata=DocumentMetadata(
            attributes={
                "encoding": decoded.encoding,
                "delimiter": delimiter,
                "columns": [_column_name(header, index) for index in range(len(header))],
                "row_count": len(lines),
            }
        ),
        warnings=decoded.warnings,
    )


def _render_row(header: list[str], cells: list[str]) -> str:
    return " | ".join(
        f"{_column_name(header, index)}: {cell}" for index, cell in enumerate(cells) if cell
    )


def _column_name(header: list[str], index: int) -> str:
    """Return a column's name, numbering those the header leaves blank or does not reach."""
    return (header[index] if index < len(header) else "") or f"column {index + 1}"


def _detect_delimiter(sample: str) -> str:
    """Pick the delimiter that splits the sampled rows into the most uniform columns.

    ``csv.Sniffer`` is not used: it fails on single-column files and is confused by
    delimiters that also occur inside values.
    """
    best, best_score = ",", (0.0, 1)
    for delimiter in _DELIMITERS:
        reader = csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
        try:
            widths = Counter(len(row) for row in islice(reader, _SAMPLE_ROWS) if row)
        except csv.Error:
            continue  # the full read reports the problem, with its line number
        if not widths:
            continue
        width, rows = widths.most_common(1)[0]
        score = (rows / widths.total(), width)
        if width > 1 and score > best_score:
            best, best_score = delimiter, score
    return best
