"""Ingest files or folders and report what was extracted. Nothing is stored.

Examples:
    python scripts/ingest.py samples/
    python scripts/ingest.py report.pdf --show-text
    python scripts/ingest.py samples/ --json
"""

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from pathlib import Path

from rag_engine.ingestion import (
    DocumentFormat,
    DocumentIngestor,
    IngestedDocument,
    IngestionConfig,
    IngestionOutcome,
)


def main() -> int:
    """Run the command. Returns 0 on success, 1 if a file failed, 2 on incorrect usage."""
    parser = argparse.ArgumentParser(description="Extract and clean text from documents.")
    parser.add_argument("paths", nargs="+", type=Path, help="files, or folders to search")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print one JSON object per file")
    output.add_argument("--show-text", action="store_true", help="print the extracted text")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    try:
        config = IngestionConfig.from_env()
    except ValueError as error:
        parser.error(str(error))
    files = list(_find_files(arguments.paths))
    if not files:
        parser.error("No supported files found.")

    failed = 0
    for outcome in DocumentIngestor(config).ingest_many(files):
        failed += outcome.error is not None
        if arguments.json:
            print(json.dumps(_describe(outcome), ensure_ascii=False))
        else:
            _print(outcome, show_text=arguments.show_text)
    if not arguments.json:
        print(f"{len(files) - failed} of {len(files)} files ingested.")
    return 1 if failed else 0


def _find_files(paths: Iterable[Path]) -> Iterable[Path]:
    """Yield named files as they are, and supported files found below named folders."""
    extensions = {f".{document_format}" for document_format in DocumentFormat}
    for path in paths:
        if path.is_dir():
            found = (p for p in path.rglob("*") if p.is_file())
            yield from sorted(p for p in found if p.suffix.lower() in extensions)
        else:
            yield path


def _describe(outcome: IngestionOutcome) -> dict[str, object]:
    """Return a JSON-ready summary of one outcome."""
    if outcome.document is None:
        return {
            "filename": outcome.filename,
            "status": "failed",
            "error_code": outcome.error.code if outcome.error else None,
            "error": str(outcome.error),
        }
    document = outcome.document
    metadata = document.metadata
    return {
        "filename": document.filename,
        "status": "completed",
        "document_id": document.document_id,
        "format": document.format.value,
        "size_bytes": document.size_bytes,
        "sha256": document.sha256,
        "characters": len(document.text),
        "words": document.word_count,
        "pages": metadata.page_count,
        "title": metadata.title,
        "author": metadata.author,
        "created_at": metadata.created_at.isoformat() if metadata.created_at else None,
        "attributes": dict(metadata.attributes),
        "warnings": list(document.warnings),
    }


def _print(outcome: IngestionOutcome, *, show_text: bool) -> None:
    if outcome.document is None:
        code = outcome.error.code if outcome.error else "unknown"
        print(f"FAIL  {outcome.filename}  [{code}] {outcome.error}")
        return
    document = outcome.document
    pages = document.metadata.page_count
    print(
        f"OK    {document.filename}  {document.format.upper()}  "
        f"{f'{pages} pages  ' if pages else ''}"
        f"{document.word_count:,} words  sha256 {document.sha256[:12]}"
    )
    for warning in document.warnings:
        print(f"      warning: {warning}")
    if show_text:
        _print_text(document)


def _print_text(document: IngestedDocument) -> None:
    for segment in document.segments:
        if segment.page_number is not None:
            print(f"--- page {segment.page_number} ---")
        print(document.text[segment.char_start : segment.char_end])
    print()


if __name__ == "__main__":
    sys.exit(main())
