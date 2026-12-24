"""Chunking settings and the chunk itself."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

Span = tuple[int, int]
"""A half-open ``(start, end)`` range of character offsets in the document text."""

EmbedTexts = Callable[[Sequence[str]], NDArray[np.float32]]
"""Embeds texts as the unit-length rows of a matrix."""

MIN_CHUNK_SIZE = 20
MAX_CHUNK_SIZE = 20_000


class ChunkingStrategy(StrEnum):
    """How a document is divided."""

    FIXED = "fixed"
    SLIDING = "sliding"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


_WITH_OVERLAP = {ChunkingStrategy.SLIDING, ChunkingStrategy.RECURSIVE}


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Validated chunking settings.

    Attributes:
        strategy: The algorithm.
        chunk_size: Most characters in one chunk.
        overlap: Most characters a chunk repeats from the one before it.
        breakpoint_percentile: Semantic chunking only. A topic change is a drop in similarity
            larger than this percentage of all drops in the document, so lower means more chunks.
    """

    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = 800
    overlap: int = 0
    breakpoint_percentile: int = 85

    def __post_init__(self) -> None:
        if not MIN_CHUNK_SIZE <= self.chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"Chunk size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE:,} characters."
            )
        if self.overlap < 0:
            raise ValueError("Overlap cannot be negative.")
        if self.overlap and self.strategy not in _WITH_OVERLAP:
            raise ValueError(
                f"{self.strategy.capitalize()} chunking has no overlap. "
                "Set it to 0, or use sliding or recursive chunking."
            )
        if self.overlap > self.chunk_size // 2:
            raise ValueError("Overlap cannot be more than half the chunk size.")
        if not 1 <= self.breakpoint_percentile <= 99:
            raise ValueError("The breakpoint percentile must be between 1 and 99.")

    @property
    def fingerprint(self) -> str:
        """A text form that differs whenever the settings could give different chunks."""
        parts = [self.strategy.value, str(self.chunk_size), str(self.overlap)]
        if self.strategy is ChunkingStrategy.SEMANTIC:
            parts.append(str(self.breakpoint_percentile))
        return ":".join(parts)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A passage of a document. ``text`` is exactly ``document.text[char_start:char_end]``."""

    chunk_id: str
    document_id: str
    knowledge_base_id: str
    index: int
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    strategy: ChunkingStrategy
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
