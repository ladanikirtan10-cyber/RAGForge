"""Limits that keep one hostile or oversized file from exhausting the process."""

import os
from collections.abc import Mapping
from dataclasses import dataclass

from rag_engine.ingestion.errors import FileTooLargeError

_MEBIBYTE = 1024 * 1024


@dataclass(frozen=True, slots=True)
class IngestionConfig:
    """Ingestion limits.

    Attributes:
        max_file_bytes: Largest file accepted.
        max_expanded_bytes: Largest unpacked size of a compressed container (DOCX).
        max_pages: Most pages accepted in a PDF.
        max_characters: Most characters extracted from one document.
    """

    max_file_bytes: int = 50 * _MEBIBYTE
    max_expanded_bytes: int = 500 * _MEBIBYTE
    max_pages: int = 5_000
    max_characters: int = 20_000_000

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "IngestionConfig":
        """Build a configuration from ``RAGFORGE_MAX_*`` variables, using defaults for the rest.

        Raises:
            ValueError: If a variable is set to anything but a positive whole number.
        """
        defaults = cls()

        def read(name: str, default: int, unit: int = 1) -> int:
            raw = environ.get(name)
            if raw is None:
                return default
            if not raw.isascii() or not raw.isdigit() or int(raw) == 0:
                raise ValueError(f"{name} must be a positive whole number, not {raw!r}.")
            return int(raw) * unit

        return cls(
            max_file_bytes=read("RAGFORGE_MAX_FILE_MB", defaults.max_file_bytes, _MEBIBYTE),
            max_expanded_bytes=read(
                "RAGFORGE_MAX_EXPANDED_MB", defaults.max_expanded_bytes, _MEBIBYTE
            ),
            max_pages=read("RAGFORGE_MAX_PAGES", defaults.max_pages),
            max_characters=read("RAGFORGE_MAX_CHARACTERS", defaults.max_characters),
        )

    def check_characters(self, count: int) -> None:
        """Raise FileTooLargeError if ``count`` extracted characters exceed the limit."""
        if count > self.max_characters:
            raise FileTooLargeError(
                f"The document holds more than {self.max_characters:,} characters of text."
            )
