"""Chooses which passages the language model gets to see."""

import html
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from rag_engine.chunking.models import Chunk
from rag_engine.generation.injection import withhold_commands
from rag_engine.reranking.service import RankedPassage
from rag_engine.retrieval.tokenizer import tokenize

CountTokens = Callable[[Sequence[str]], Sequence[int]]

_SAME_PLACE = 0.7  # share of the shorter passage that also lies in the other one
_SAME_WORDS = 0.9  # Jaccard similarity of the two sets of words
_IDENTIFIER = re.compile(r"\b(?=[\w-]*[A-Za-z])(?=[\w-]*\d)\w+(?:-\w+)*\b")
_PASSAGE_TAG = re.compile(r"<(?=\s*/?\s*passage)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ContextConfig:
    """Context limits.

    Attributes:
        max_tokens: Token budget for all passages together.
        min_rerank_score: Passages the cross-encoder scores lower are left out. The default comes
            from measurements on the sample documents: answerable questions scored above -4, most
            unanswerable ones below -5.5.
        min_similarity: Used instead when there was no reranking. Cosine similarity separates
            relevant from irrelevant far less clearly, so this only removes unrelated text.
    """

    max_tokens: int = 2000
    min_rerank_score: float = -5.0
    min_similarity: float = 0.2

    def __post_init__(self) -> None:
        if self.max_tokens < 50:
            raise ValueError("The context budget must be at least 50 tokens.")


@dataclass(frozen=True, slots=True)
class ContextPassage:
    """A passage given to the model. The model cites it by ``label``."""

    label: int
    ranked: RankedPassage
    source_name: str

    @property
    def chunk(self) -> Chunk:
        """The passage itself."""
        return self.ranked.chunk


@dataclass(frozen=True, slots=True)
class ExcludedPassage:
    """A passage left out, because it was ``irrelevant``, ``duplicate`` or ``over_budget``."""

    chunk_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """The text for the prompt, and what it was made from."""

    text: str
    passages: list[ContextPassage]
    excluded: list[ExcludedPassage]
    token_count: int


def build_context(
    ranked: Sequence[RankedPassage],
    config: ContextConfig,
    count_tokens: CountTokens,
    source_names: Mapping[str, str],
) -> BuiltContext:
    """Select passages in rank order until the budget is used.

    A passage that does not fit is skipped, not cut: half a sentence of evidence misleads. Smaller
    ones after it may still fit.

    Args:
        ranked: Passages, best first.
        config: Limits.
        count_tokens: Counts the tokens of each text.
        source_names: Document names by ID, shown to the model and the reader.
    """
    passages: list[ContextPassage] = []
    texts: list[str] = []
    excluded: list[ExcludedPassage] = []
    used = 0
    for item in ranked:
        reason = None
        if not _is_relevant(item, config):
            reason = "irrelevant"
        elif any(_repeats(item.chunk, kept.chunk) for kept in passages):
            reason = "duplicate"
        else:
            label = len(passages) + 1
            source_name = source_names.get(item.chunk.document_id, "unknown document")
            text = _render(label, item.chunk, source_name)
            cost = count_tokens([text])[0]
            if used + cost > config.max_tokens:
                reason = "over_budget"
            else:
                passages.append(ContextPassage(label, item, source_name))
                texts.append(text)
                used += cost
        if reason:
            excluded.append(ExcludedPassage(item.chunk.chunk_id, reason))
    return BuiltContext("\n\n".join(texts), passages, excluded, used)


def unknown_identifiers(question: str, context: BuiltContext) -> list[str]:
    """Return codes in the question ("E-500", "NR7") that no passage in the context mentions.

    Passages about similar codes look relevant to every search method, and small models then
    answer about the wrong one. Hyphens, spaces and case are ignored, so "E104" matches "E-104".
    """
    evidence = _compact(" ".join(passage.chunk.text for passage in context.passages))
    return [code for code in _IDENTIFIER.findall(question) if _compact(code) not in evidence]


def _compact(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _is_relevant(item: RankedPassage, config: ContextConfig) -> bool:
    """Judge by an absolute score. RRF scores are not one: they only reflect rank."""
    if item.rerank_score is not None:
        return item.rerank_score >= config.min_rerank_score
    if item.retrieved.vector_score is not None:
        return item.retrieved.vector_score >= config.min_similarity
    return True  # found by its words alone


def _repeats(chunk: Chunk, other: Chunk) -> bool:
    if chunk.document_id == other.document_id:
        shared = min(chunk.char_end, other.char_end) - max(chunk.char_start, other.char_start)
        if shared >= _SAME_PLACE * min(len(chunk.text), len(other.text)):
            return True
    words, other_words = set(tokenize(chunk.text)), set(tokenize(other.text))
    union = words | other_words
    return bool(union) and len(words & other_words) / len(union) >= _SAME_WORDS


def _render(label: int, chunk: Chunk, source_name: str) -> str:
    """Wrap a passage in tags that its own text cannot open or close, without planted commands."""
    page = f' page="{chunk.page_start}"' if chunk.page_start is not None else ""
    text = _PASSAGE_TAG.sub("&lt;", withhold_commands(chunk.text))
    return f'<passage id="{label}" source="{html.escape(source_name)}"{page}>\n{text}\n</passage>'
