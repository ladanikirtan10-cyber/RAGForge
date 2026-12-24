"""A vector index on NumPy arrays: exact search, metadata filters and safe persistence."""

import hashlib
import json
import os
import tempfile
import threading
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rag_engine.vector_store.base import (
    IndexCorruptError,
    SearchFilter,
    VectorEntry,
    VectorHit,
    VectorStoreError,
)

_FORMAT_VERSION = 1
_INITIAL_CAPACITY = 256


def cosine_similarity(a: NDArray[np.floating[Any]], b: NDArray[np.floating[Any]]) -> float:
    """Return ``a · b / (|a| |b|)``: 1 for the same direction, 0 for perpendicular vectors.

    Raises:
        VectorStoreError: If the vectors differ in length or either has no direction.
    """
    if a.shape != b.shape:
        raise VectorStoreError(f"Vectors of shapes {a.shape} and {b.shape} cannot be compared.")
    return float(_unit(a) @ _unit(b))


def _unit(vector: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    values = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise VectorStoreError("A vector must be finite and not all zeros.")
    result: NDArray[np.float64] = values / norm
    return result


class NumpyVectorStore:
    """Exact nearest-neighbour search over one float32 matrix.

    Rows are normalised when added, so a search is a single matrix-vector product: O(n · d) time,
    with no approximation. Capacity doubles when full. A deleted row is filled with the last one,
    which keeps the matrix dense without moving everything else.

    Safe to use from several threads of one process.
    """

    def __init__(self, dimension: int, model_id: str) -> None:
        if dimension < 1:
            raise ValueError("Dimension must be at least 1.")
        self._dimension = dimension
        self._model_id = model_id
        self._matrix: NDArray[np.float32] = np.empty((_INITIAL_CAPACITY, dimension), np.float32)
        self._chunk_ids: list[str] = []
        self._document_ids: list[str] = []
        self._knowledge_base_ids: list[str] = []
        self._rows: dict[str, int] = {}
        self._rows_by_document: dict[str, set[int]] = {}
        self._lock = threading.RLock()

    @property
    def dimension(self) -> int:
        """Length of the stored vectors."""
        return self._dimension

    @property
    def model_id(self) -> str:
        """The embedding model the vectors come from."""
        return self._model_id

    def __len__(self) -> int:
        return len(self._chunk_ids)

    def add(self, entries: Sequence[VectorEntry]) -> None:
        """Add new vectors. Either all are added or none.

        Raises:
            VectorStoreError: If an ID exists or repeats, or a vector has the wrong length, is
                zero or is not finite.
        """
        vectors = [self._check(entry.vector) for entry in entries]
        with self._lock:
            new_ids = {entry.chunk_id for entry in entries}
            if len(new_ids) != len(entries) or not new_ids.isdisjoint(self._rows):
                raise VectorStoreError("Chunk IDs must be new and unique.")
            self._reserve(len(self) + len(entries))
            for entry, vector in zip(entries, vectors, strict=True):
                row = len(self)
                self._matrix[row] = vector
                self._chunk_ids.append(entry.chunk_id)
                self._document_ids.append(entry.document_id)
                self._knowledge_base_ids.append(entry.knowledge_base_id)
                self._rows[entry.chunk_id] = row
                self._rows_by_document.setdefault(entry.document_id, set()).add(row)

    def update(self, entries: Sequence[VectorEntry]) -> None:
        """Replace existing vectors and their metadata.

        Raises:
            VectorStoreError: If an ID is unknown or a vector is not acceptable.
        """
        for entry in entries:
            self._check(entry.vector)
        with self._lock:
            unknown = [entry.chunk_id for entry in entries if entry.chunk_id not in self._rows]
            if unknown:
                raise VectorStoreError(f"Unknown chunk IDs: {', '.join(unknown[:5])}.")
            self.delete(entry.chunk_id for entry in entries)
            self.add(entries)

    def get(self, chunk_id: str) -> VectorEntry | None:
        """Return a copy of one stored (normalised) vector, or None."""
        with self._lock:
            row = self._rows.get(chunk_id)
            if row is None:
                return None
            return VectorEntry(
                chunk_id,
                self._document_ids[row],
                self._knowledge_base_ids[row],
                self._matrix[row].copy(),
            )

    def chunk_ids(self) -> list[str]:
        """Return the IDs of all stored vectors."""
        with self._lock:
            return list(self._chunk_ids)

    def delete(self, chunk_ids: Iterable[str]) -> int:
        """Delete vectors, ignoring unknown IDs. Returns how many were deleted."""
        with self._lock:
            return sum(self._delete_one(chunk_id) for chunk_id in list(chunk_ids))

    def delete_where(self, search_filter: SearchFilter) -> int:
        """Delete everything the filter matches. Returns how many were deleted."""
        with self._lock:
            rows = self._matching_rows(search_filter)
            doomed = self._chunk_ids if rows is None else [self._chunk_ids[row] for row in rows]
            return self.delete(doomed)

    def search(
        self,
        query: NDArray[np.floating[Any]],
        top_k: int,
        search_filter: SearchFilter | None = None,
    ) -> list[VectorHit]:
        """Return the ``top_k`` vectors most similar to ``query``, best first.

        The filter is applied before scoring, so it never reduces the number of results below
        what matches. Equal scores are ordered by chunk ID.

        Raises:
            ValueError: If ``top_k`` is below 1.
            VectorStoreError: If the query vector is not acceptable.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        unit_query = self._check(query)
        with self._lock:
            rows = self._matching_rows(search_filter or SearchFilter())
            if rows is None:
                scores = self._matrix[: len(self)] @ unit_query
                rows = np.arange(len(self))
            else:
                scores = self._matrix[rows] @ unit_query
            if len(scores) > top_k:
                # Selecting is O(n), sorting everything O(n log n). Ties with the last place are
                # kept, so that the ID decides between them rather than chance.
                threshold = np.partition(scores, len(scores) - top_k)[len(scores) - top_k]
                kept = np.flatnonzero(scores >= threshold)
                scores, rows = scores[kept], rows[kept]
            hits = [
                VectorHit(self._chunk_ids[row], self._document_ids[row], float(score))
                for row, score in zip(rows, scores, strict=True)
            ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return hits[:top_k]

    def save(self, path: Path) -> None:
        """Write the index to ``path``.

        The file is completed under a temporary name and then renamed over the old one, so a
        crash leaves either the old index or the new one, never a partial file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            arrays: dict[str, Any] = {
                "vectors": self._matrix[: len(self)].copy(),
                "chunk_ids": np.array(self._chunk_ids, dtype=np.str_),
                "document_ids": np.array(self._document_ids, dtype=np.str_),
                "knowledge_base_ids": np.array(self._knowledge_base_ids, dtype=np.str_),
            }
        header = {
            "format": _FORMAT_VERSION,
            "model_id": self._model_id,
            "dimension": self._dimension,
            "checksum": _checksum(arrays),
        }
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        try:
            with os.fdopen(descriptor, "wb") as file:
                np.savez(file, header=np.array(json.dumps(header)), **arrays)
                file.flush()
                os.fsync(file.fileno())
            Path(temporary).replace(path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path, *, model_id: str) -> "NumpyVectorStore":
        """Read an index written by :meth:`save`.

        Args:
            path: The index file.
            model_id: The model whose vectors are expected.

        Raises:
            IndexCorruptError: If the file is damaged.
            VectorStoreError: If the vectors come from another model.
        """
        names = ("vectors", "chunk_ids", "document_ids", "knowledge_base_ids")
        try:
            with path.open("rb") as file, np.load(file, allow_pickle=False) as archive:
                header = json.loads(str(archive["header"]))
                arrays = {name: archive[name] for name in names}
            intact = header["format"] == _FORMAT_VERSION and header["checksum"] == _checksum(arrays)
        except (KeyError, ValueError, EOFError, OSError, zipfile.BadZipFile) as error:
            if isinstance(error, FileNotFoundError):
                raise
            raise IndexCorruptError(f"{path.name} is not a readable index.") from error
        if not intact:
            raise IndexCorruptError(f"{path.name} is damaged or has an unknown version.")
        if header["model_id"] != model_id:
            raise VectorStoreError(
                f"The index was built with {header['model_id']}, not {model_id}. Rebuild it."
            )
        store = cls(header["dimension"], model_id)
        columns = [arrays[name].tolist() for name in names[1:]]
        store.add(
            [
                VectorEntry(chunk, document, knowledge_base, vector)
                for chunk, document, knowledge_base, vector in zip(
                    *columns, arrays["vectors"], strict=True
                )
            ]
        )
        return store

    def _check(self, vector: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
        if vector.shape != (self._dimension,):
            raise VectorStoreError(
                f"Expected a vector of dimension {self._dimension}, got shape {vector.shape}."
            )
        return _unit(vector).astype(np.float32)

    def _reserve(self, count: int) -> None:
        if count > len(self._matrix):
            grown = np.empty((max(count, 2 * len(self._matrix)), self._dimension), np.float32)
            grown[: len(self)] = self._matrix[: len(self)]
            self._matrix = grown

    def _delete_one(self, chunk_id: str) -> bool:
        row = self._rows.pop(chunk_id, None)
        if row is None:
            return False
        last = len(self) - 1
        self._forget_row(row)
        if row != last:
            self._forget_row(last)
            self._matrix[row] = self._matrix[last]
            for column in (self._chunk_ids, self._document_ids, self._knowledge_base_ids):
                column[row] = column[last]
            self._rows[self._chunk_ids[row]] = row
            self._rows_by_document.setdefault(self._document_ids[row], set()).add(row)
        for column in (self._chunk_ids, self._document_ids, self._knowledge_base_ids):
            column.pop()
        return True

    def _forget_row(self, row: int) -> None:
        document_id = self._document_ids[row]
        rows = self._rows_by_document[document_id]
        rows.discard(row)
        if not rows:
            del self._rows_by_document[document_id]

    def _matching_rows(self, search_filter: SearchFilter) -> NDArray[np.intp] | None:
        """Return the rows a filter matches, or None if it matches all of them."""
        knowledge_base_id = search_filter.knowledge_base_id
        if search_filter.document_ids is None:
            if knowledge_base_id is None:
                return None
            # A document belongs to one knowledge base, so one of its rows speaks for all.
            documents: Iterable[str] = [
                document_id
                for document_id, rows in self._rows_by_document.items()
                if self._knowledge_base_ids[next(iter(rows))] == knowledge_base_id
            ]
        else:
            documents = set(search_filter.document_ids)
        rows = sorted(
            row
            for document_id in documents
            for row in self._rows_by_document.get(document_id, ())
            if knowledge_base_id in (None, self._knowledge_base_ids[row])
        )
        return np.array(rows, dtype=np.intp)


def _checksum(arrays: dict[str, NDArray[Any]]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}:{array.dtype}:{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()
