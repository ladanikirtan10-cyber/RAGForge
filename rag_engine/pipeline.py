"""The complete RAG pipeline: index files, search them, and answer questions."""

import re
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from rag_engine.chunking import Chunk, ChunkingConfig, chunk_document
from rag_engine.embeddings import Embedder
from rag_engine.generation.citations import Citation, check_citations
from rag_engine.generation.context import (
    BuiltContext,
    ContextConfig,
    build_context,
    unknown_identifiers,
)
from rag_engine.generation.llm import ChatMessage, GenerationConfig, LanguageModel
from rag_engine.generation.prompts import (
    INSUFFICIENT_EVIDENCE,
    answer_messages,
    is_refusal,
    rewrite_messages,
)
from rag_engine.ingestion import DocumentIngestor, IngestedDocument
from rag_engine.reranking import PassageScorer, RankedPassage, rerank, without_reranking
from rag_engine.retrieval import RetrievalConfig, Retriever, tokenize
from rag_engine.retrieval.tokenizer import STOP_WORDS

_HISTORY_MESSAGES = 6
_LONGEST_REWRITE = 500
# Measured with docs/SECURITY.md: full answers scored 0.4 or more, hijacked replies -7.8 or less.
_MIN_ANSWER_SCORE = -6.0
_REWRITE_LABEL = re.compile(r"^(?:(?:last|rewritten) )?question:\s*", re.IGNORECASE)
_LABEL = re.compile(r"\s*\[\d+\]")


class AnswerStatus(StrEnum):
    """How far an answer can be trusted."""

    ANSWERED = "answered"
    """Cites at least one passage it was given."""
    UNVERIFIED = "unverified"
    """The model cited nothing, or its reply does not seem to answer the question."""
    """Cites nothing valid, so the reader cannot check it."""
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    """The documents do not hold the answer."""


@dataclass(frozen=True, slots=True)
class RAGConfig:
    """Settings for one question.

    Attributes:
        retrieval: Search settings. ``top_k`` is the number of passages after reranking.
        rerank: Whether to rerank.
        rerank_candidates: How many retrieved passages the reranker reads.
        context: Context limits.
        generation: Model settings.
    """

    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    rerank: bool = True
    rerank_candidates: int = 20
    context: ContextConfig = field(default_factory=ContextConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """An ingested document and its chunks.

    ``truncated_chunks`` counts chunks longer than the embedding model reads. The end of those can
    be found by keyword search only.
    """

    document: IngestedDocument
    chunks: list[Chunk]
    truncated_chunks: int


@dataclass(frozen=True, slots=True)
class SearchTrace:
    """What retrieval found.

    Attributes:
        candidates: Every passage retrieved, in final order, with its original rank.
        ranked: The first ``top_k`` of them.
        timings_ms: Time per stage.
    """

    candidates: list[RankedPassage]
    ranked: list[RankedPassage]
    timings_ms: dict[str, float]


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    """An answer, and the evidence behind it.

    ``text`` was written by the model. Everything in ``context`` was taken from the documents.
    """

    text: str
    status: AnswerStatus
    citations: list[Citation]
    invalid_labels: list[int]
    search_query: str
    trace: SearchTrace
    context: BuiltContext
    timings_ms: dict[str, float]


class RAGPipeline:
    """Connects the parts. Holds no state of its own besides them.

    Args:
        retriever: Holds the indexes.
        embedder: The model behind the retriever; also used to count tokens.
        scorer: The reranking model.
        llm: The language model.
        ingestor: Reads files.
    """

    def __init__(
        self,
        retriever: Retriever,
        embedder: Embedder,
        scorer: PassageScorer,
        llm: LanguageModel,
        ingestor: DocumentIngestor | None = None,
    ) -> None:
        self.retriever = retriever
        self._embedder = embedder
        self._scorer = scorer
        self._llm = llm
        self._ingestor = ingestor or DocumentIngestor()

    def index_file(
        self,
        path: Path,
        knowledge_base_id: str,
        *,
        document_id: str | None = None,
        filename: str | None = None,
        chunking: ChunkingConfig | None = None,
    ) -> IndexedDocument:
        """Ingest, chunk and index one file.

        Raises:
            IngestionError: If the file cannot be ingested.
            EmbeddingError: If the chunks cannot be embedded.
        """
        document = self._ingestor.ingest(path, filename=filename, document_id=document_id)
        indexed = self.chunk(document, knowledge_base_id, chunking or ChunkingConfig())
        self.retriever.index(indexed.chunks)
        return indexed

    def chunk(
        self, document: IngestedDocument, knowledge_base_id: str, config: ChunkingConfig
    ) -> IndexedDocument:
        """Chunk a document without indexing it."""
        chunks = chunk_document(
            document,
            config,
            knowledge_base_id=knowledge_base_id,
            embed=self._embedder.embed_documents,
        )
        lengths = self._embedder.count_tokens([chunk.text for chunk in chunks])
        too_long = sum(length > self._embedder.max_tokens for length in lengths)
        return IndexedDocument(document, chunks, too_long)

    def search(
        self,
        query: str,
        knowledge_base_id: str,
        config: RAGConfig,
        *,
        document_ids: Collection[str] | None = None,
    ) -> SearchTrace:
        """Retrieve passages and, if enabled, rerank them."""
        timings: dict[str, float] = {}
        wanted = config.retrieval
        if config.rerank:
            depth = max(config.rerank_candidates, wanted.top_k)
            wanted = RetrievalConfig(
                mode=wanted.mode,
                top_k=depth,
                candidate_k=max(wanted.candidate_k, depth),
                rrf_k=wanted.rrf_k,
            )
        with _timed(timings, "retrieval"):
            found = self.retriever.retrieve(
                query, knowledge_base_id, wanted, document_ids=document_ids
            )
        if config.rerank:
            with _timed(timings, "reranking"):
                candidates = rerank(query, found, self._scorer, top_n=len(found))
        else:
            candidates = without_reranking(found, top_n=len(found))
        return SearchTrace(candidates, candidates[: config.retrieval.top_k], timings)

    def answer(
        self,
        question: str,
        knowledge_base_id: str,
        config: RAGConfig,
        *,
        source_names: Mapping[str, str],
        history: Sequence[ChatMessage] = (),
        document_ids: Collection[str] | None = None,
    ) -> RAGAnswer:
        """Answer a question from the documents of one knowledge base.

        Args:
            question: The user's question.
            knowledge_base_id: Where to look for evidence.
            config: All settings.
            source_names: Document names by ID.
            history: Earlier messages, oldest first. Used to understand follow-ups, never as
                evidence.
            document_ids: Use only these documents.

        Raises:
            LLMError: If the language model fails.
            EmbeddingError: If the question cannot be embedded.
            RerankingError: If reranking is enabled and fails.
        """
        for event in self.stream_answer(
            question,
            knowledge_base_id,
            config,
            source_names=source_names,
            history=history,
            document_ids=document_ids,
        ):
            if isinstance(event, RAGAnswer):
                return event
        raise RuntimeError("The answer stream ended without a result.")

    def stream_answer(
        self,
        question: str,
        knowledge_base_id: str,
        config: RAGConfig,
        *,
        source_names: Mapping[str, str],
        history: Sequence[ChatMessage] = (),
        document_ids: Collection[str] | None = None,
    ) -> Iterator[str | RAGAnswer]:
        """Yield the answer as it is written, then the final :class:`RAGAnswer`.

        Citations can only be checked once the answer is complete, so the final text replaces the
        streamed pieces. Takes the same arguments as :meth:`answer`.
        """
        # Labels in earlier answers belong to earlier passages. A model would repeat them.
        recent = [
            ChatMessage(message.role, _LABEL.sub("", message.content))
            for message in history[-_HISTORY_MESSAGES:]
        ]
        timings: dict[str, float] = {}
        search_query = question
        if recent:
            with _timed(timings, "rewriting"):
                search_query = self._rewrite(question, recent, config.generation)
        trace = self.search(search_query, knowledge_base_id, config, document_ids=document_ids)
        timings.update(trace.timings_ms)
        with _timed(timings, "context"):
            context = build_context(
                trace.ranked, config.context, self._embedder.count_tokens, source_names
            )

        def result(
            text: str,
            status: AnswerStatus,
            citations: Sequence[Citation] = (),
            invalid: Sequence[int] = (),
        ) -> RAGAnswer:
            return RAGAnswer(
                text=text,
                status=status,
                citations=list(citations),
                invalid_labels=list(invalid),
                search_query=search_query,
                trace=trace,
                context=context,
                timings_ms=timings,
            )

        if not context.passages or unknown_identifiers(search_query, context):
            yield result(INSUFFICIENT_EVIDENCE, AnswerStatus.INSUFFICIENT_EVIDENCE)
            return

        pieces: list[str] = []
        with _timed(timings, "generation"):
            messages = answer_messages(question, context, recent)
            for piece in self._llm.stream(messages, config.generation):
                pieces.append(piece)
                yield piece
        checked = check_citations("".join(pieces), context)
        if not _LABEL.sub("", checked.text) or is_refusal(checked.text):
            yield result(INSUFFICIENT_EVIDENCE, AnswerStatus.INSUFFICIENT_EVIDENCE)
            return
        with _timed(timings, "checking"):
            on_topic = self._answers(search_query, checked.text)
        verified = checked.citations and on_topic
        status = AnswerStatus.ANSWERED if verified else AnswerStatus.UNVERIFIED
        yield result(checked.text, status, checked.citations, checked.invalid_labels)

    def _answers(self, question: str, reply: str) -> bool:
        """Whether a reply is about the question at all, in the judgement of the cross-encoder.

        A document can talk a model into saying something else. This notices it however the
        document words that, but it also doubts correct replies of a word or two.
        """
        [score] = self._scorer.score(question, [_LABEL.sub("", reply)])
        return score >= _MIN_ANSWER_SCORE

    def _rewrite(
        self, question: str, history: Sequence[ChatMessage], config: GenerationConfig
    ) -> str:
        """Turn a follow-up into a question that can be searched for on its own."""
        reply = self._llm.generate(rewrite_messages(question, history), config)
        rewritten = _REWRITE_LABEL.sub("", reply.strip()).strip('" ')
        if not 0 < len(rewritten) <= _LONGEST_REWRITE:
            return question
        # Small models sometimes return an earlier question. A real rewrite keeps the words.
        words = set(tokenize(question)) - STOP_WORDS
        kept = words & set(tokenize(rewritten))
        return rewritten if 2 * len(kept) >= len(words) else question


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = time.perf_counter()
    yield
    timings[stage] = round((time.perf_counter() - started) * 1000, 2)
