"""The chunking algorithms.

Each takes the document text and returns spans in reading order. Working on spans rather than
strings means a chunk can always be traced to its exact place in the document.
"""

import re
from collections.abc import Iterable, Iterator

import numpy as np
from numpy.typing import NDArray

from rag_engine.chunking.models import EmbedTexts, Span
from rag_engine.chunking.sentences import split_sentences

_WHITESPACE = re.compile(r"\s")


def sliding_window(text: str, size: int, overlap: int) -> Iterator[Span]:
    """Move a window of ``size`` characters over the text, stepping by ``size - overlap``.

    Both edges are moved to word boundaries. Words longer than the window are cut. With no
    overlap this is fixed-size chunking.
    """
    start = previous_end = 0
    while start < len(text):
        end = _last_boundary(text, start, start + size)
        if not text[previous_end:end].strip():
            # The overlap leaves no room for the long word ahead, so go on without overlap.
            start = previous_end
            end = _last_boundary(text, start, start + size)
        yield start, end
        previous_end = end
        if end >= len(text):
            return
        start = max(_first_boundary(text, end - overlap, end), start + 1)


def recursive(text: str, size: int, overlap: int) -> Iterator[Span]:
    """Split at the largest natural boundary that gives small enough pieces.

    Tries paragraphs, then lines, then sentences, then words. Neighbouring pieces are merged
    again while they fit. With overlap, pieces are kept ``overlap`` characters shorter and each
    is then extended backwards over the end of its predecessor, so none exceeds ``size``.
    """
    previous: Span | None = None
    for start, end in _split_recursively(text, 0, len(text), size - overlap, level=0):
        visible_end = start + len(text[start:end].rstrip())
        if visible_end == start:
            continue
        if overlap and previous:
            earliest = max(previous[1] - overlap, visible_end - size, previous[0] + 1)
            yield min(_first_boundary(text, earliest, start), start), end
        else:
            yield start, end
        previous = start, visible_end


def _split_recursively(text: str, start: int, end: int, size: int, level: int) -> Iterator[Span]:
    if end - start <= size:
        yield start, end
        return
    if level == len(_LEVELS):
        for piece_start, piece_end in sliding_window(text[start:end], size, 0):
            yield start + piece_start, start + piece_end
        return
    merged: Span | None = None
    for piece_start, piece_end in _LEVELS[level](text, start, end):
        if merged and piece_end - merged[0] <= size:
            merged = merged[0], piece_end
            continue
        if merged:
            yield merged
            merged = None
        if piece_end - piece_start <= size:
            merged = piece_start, piece_end
        else:
            yield from _split_recursively(text, piece_start, piece_end, size, level + 1)
    if merged:
        yield merged


def _split_after(separator: str, text: str, start: int, end: int) -> Iterator[Span]:
    """Divide ``[start, end)`` after each separator."""
    while (found := text.find(separator, start, end)) != -1:
        yield start, found + len(separator)
        start = found + len(separator)
    if start < end:
        yield start, end


def _sentences_within(text: str, start: int, end: int) -> Iterator[Span]:
    for sentence_start, sentence_end in split_sentences(text[start:end]):
        yield start + sentence_start, start + sentence_end


_LEVELS = (
    lambda text, start, end: _split_after("\n\n", text, start, end),
    lambda text, start, end: _split_after("\n", text, start, end),
    _sentences_within,
)


def semantic(text: str, size: int, percentile: int, embed: EmbedTexts) -> Iterator[Span]:
    """Break the text where its topic changes.

    1. Split into sentences and embed each one.
    2. At every gap, compare the average of the two sentences before it with the average of the
       two after it. Averaging keeps one unusual sentence from looking like a new topic.
    3. Break at gaps whose distance (1 - cosine similarity) exceeds the given percentile of all
       gaps in this document, and wherever a chunk would exceed ``size``.
    """
    sentences = [
        piece
        for start, end in split_sentences(text)
        for piece in _split_recursively(text, start, end, size, level=0)
    ]
    if len(sentences) < 2:
        yield from sentences
        return
    distances = _topic_distances(embed([_visible(text[start:end]) for start, end in sentences]))
    threshold = float(np.percentile(distances, percentile))
    start, end = sentences[0]
    for distance, (next_start, next_end) in zip(distances, sentences[1:], strict=True):
        if distance > threshold or next_end - start > size:
            yield start, end
            start = next_start
        end = next_end
    yield start, end


def _topic_distances(vectors: NDArray[np.float32], window: int = 2) -> NDArray[np.float64]:
    """Return the distance across each of the ``len(vectors) - 1`` gaps."""
    distances = np.empty(len(vectors) - 1)
    for gap in range(1, len(vectors)):
        before = vectors[max(0, gap - window) : gap].mean(axis=0)
        after = vectors[gap : gap + window].mean(axis=0)
        norms = float(np.linalg.norm(before) * np.linalg.norm(after))
        distances[gap - 1] = 1 - float(before @ after) / norms if norms else 1.0
    return distances


def _visible(text: str) -> str:
    """Return text an embedder accepts even if the piece is only whitespace."""
    return text.strip() or "."


def trim(text: str, spans: Iterable[Span]) -> Iterator[Span]:
    """Drop whitespace at the edges of each span, and spans with nothing else."""
    for start, end in spans:
        piece = text[start:end]
        left = len(piece) - len(piece.lstrip())
        right = len(piece.rstrip())
        if left < right:
            yield start + left, start + right


def _last_boundary(text: str, start: int, limit: int) -> int:
    """Return the last word boundary in ``(start, limit]``, or ``limit`` inside a long word."""
    if limit >= len(text):
        return len(text)
    for position in range(limit, start, -1):
        if text[position].isspace() or text[position - 1].isspace():
            return position
    return limit


def _first_boundary(text: str, position: int, limit: int) -> int:
    """Return the first word start in ``[position, limit)``, or ``position`` inside a long word."""
    if position <= 0 or position >= limit or text[position - 1].isspace():
        return max(position, 0)
    space = _WHITESPACE.search(text, position, limit)
    return space.end() if space else position
