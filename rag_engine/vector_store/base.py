"""The vector store interface, so that another index can replace the NumPy one."""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class VectorStoreError(Exception):
    """Vectors or IDs that the index cannot accept."""


class IndexCorruptError(VectorStoreError):
    """An index file that is damaged or not an index at all. Rebuild it from the chunks."""


@dataclass(frozen=True, slots=True, eq=False)
class VectorEntry:
    """One vector and the chunk, document and knowledge base it belongs to."""

    chunk_id: str
    document_id: str
    knowledge_base_id: str
    vector: NDArray[np.floating[Any]]


@dataclass(frozen=True, slots=True)
class VectorHit:
    """A search result. ``score`` is the cosine similarity, from -1 to 1."""

    chunk_id: str
    document_id: str
    score: float


@dataclass(frozen=True, slots=True)
class SearchFilter:
    """Restricts an operation. None means no restriction; an empty collection matches nothing."""

    knowledge_base_id: str | None = None
    document_ids: Collection[str] | None = None


class VectorStore(Protocol):
    """What retrieval and indexing need from a vector index."""

    @property
    def dimension(self) -> int:
        """Length of the stored vectors."""

    @property
    def model_id(self) -> str:
        """The embedding model the vectors come from."""

    def __len__(self) -> int: ...

    def add(self, entries: Sequence[VectorEntry]) -> None:
        """Add new vectors. Either all are added or none."""

    def update(self, entries: Sequence[VectorEntry]) -> None:
        """Replace existing vectors."""

    def get(self, chunk_id: str) -> VectorEntry | None:
        """Return one stored vector."""

    def chunk_ids(self) -> list[str]:
        """Return the IDs of all stored vectors."""

    def delete(self, chunk_ids: Iterable[str]) -> int:
        """Delete vectors, ignoring unknown IDs. Returns how many were deleted."""

    def delete_where(self, search_filter: SearchFilter) -> int:
        """Delete everything the filter matches. Returns how many were deleted."""

    def search(
        self,
        query: NDArray[np.floating[Any]],
        top_k: int,
        search_filter: SearchFilter | None = None,
    ) -> list[VectorHit]:
        """Return the most similar vectors, best first."""

    def save(self, path: Path) -> None:
        """Write the index to a file, replacing it in one step."""
