"""Decides which retrieved chunks are relevant to a benchmark question."""

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping

from evaluation.datasets import BenchmarkQuestion, DatasetError
from rag_engine.chunking import Chunk

_ENOUGH = 0.5  # share of the quote, or of the chunk if that is shorter, that must overlap

Covers = Callable[[Chunk], set[str]]
"""Returns the relevant units that a chunk covers."""


class RelevanceLabels:
    """Matches a dataset's labels to the chunks of a knowledge base.

    Args:
        chunks: Every indexed chunk.
        source_names: Document names by ID. Datasets may use either.
    """

    def __init__(self, chunks: Iterable[Chunk], source_names: Mapping[str, str]) -> None:
        self._chunks_of: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            self._chunks_of[chunk.document_id].append(chunk)
        self._chunk_ids = {c.chunk_id for group in self._chunks_of.values() for c in group}
        self._ids_by_name = {name: document_id for document_id, name in source_names.items()}
        self._texts: dict[str, str] = {}

    def for_question(self, question: BenchmarkQuestion) -> tuple[Covers, int]:
        """Return a function that finds covered units, and how many units there are.

        Raises:
            DatasetError: If a label points at something that is not indexed. Scoring it as "not
                found" would blame retrieval for a mistake in the dataset.
        """
        if question.evidence:
            places = {
                f"evidence {number}": self._locate(question, quote.document, quote.text)
                for number, quote in enumerate(question.evidence, start=1)
            }
            return lambda chunk: {u for u, spans in places.items() if _covers(chunk, spans)}, len(
                places
            )
        if question.relevant_chunk_ids:
            wanted = set(question.relevant_chunk_ids)
            if unknown := wanted - self._chunk_ids:
                raise DatasetError(
                    f"Question {question.question_id}: chunk {min(unknown)} is not indexed. "
                    "Chunk IDs change with the chunking settings; quotes do not."
                )
            return lambda chunk: {chunk.chunk_id} & wanted, len(wanted)
        documents = {self._document_id(question, name) for name in question.relevant_documents}
        return lambda chunk: {chunk.document_id} & documents, len(documents)

    def _document_id(self, question: BenchmarkQuestion, name: str) -> str:
        document_id = self._ids_by_name.get(name, name)
        if document_id not in self._chunks_of:
            raise DatasetError(
                f"Question {question.question_id}: the document {name!r} is not indexed."
            )
        return document_id

    def _locate(
        self, question: BenchmarkQuestion, name: str, quote: str
    ) -> list[tuple[str, int, int]]:
        """Return every place in the document where the quote stands, whatever its spacing."""
        document_id = self._document_id(question, name)
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        places = [
            (document_id, match.start(), match.end())
            for match in re.finditer(pattern, self._text(document_id), re.IGNORECASE)
        ]
        if not places:
            raise DatasetError(
                f"Question {question.question_id}: {name!r} does not contain {quote[:60]!r}."
            )
        return places

    def _text(self, document_id: str) -> str:
        """Rebuild the document from its chunks. Only whitespace lies between chunks."""
        if document_id not in self._texts:
            chunks = self._chunks_of[document_id]
            letters = [" "] * max(chunk.char_end for chunk in chunks)
            for chunk in chunks:
                letters[chunk.char_start : chunk.char_end] = chunk.text
            self._texts[document_id] = "".join(letters)
        return self._texts[document_id]


def _covers(chunk: Chunk, places: list[tuple[str, int, int]]) -> bool:
    for document_id, start, end in places:
        if chunk.document_id == document_id:
            shared = min(chunk.char_end, end) - max(chunk.char_start, start)
            if shared >= _ENOUGH * min(end - start, chunk.char_end - chunk.char_start):
                return True
    return False
