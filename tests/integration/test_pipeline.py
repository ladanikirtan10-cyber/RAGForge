"""The whole pipeline, with stand-ins only for the pretrained models."""

import pytest

from rag_engine.chunking import ChunkingConfig, ChunkingStrategy
from rag_engine.generation import ChatMessage, LLMError
from rag_engine.pipeline import AnswerStatus, RAGConfig, RAGPipeline
from rag_engine.retrieval import RetrievalConfig, RetrievalMode, Retriever
from rag_engine.vector_store import NumpyVectorStore
from tests.builders import write_pdf
from tests.fakes import WordHashEmbedder

NO_RERANK = RAGConfig(rerank=False)


class OverlapScorer:
    """Scores a passage by how many query words it holds."""

    model_id = "overlap"

    def score(self, query, passages):
        words = set(query.lower().strip("?").split())
        return [10.0 * len(words & set(p.lower().split())) - 11 for p in passages]


class ScriptedLLM:
    name = "scripted"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def generate(self, messages, config):
        return "".join(self.stream(messages, config))

    def stream(self, messages, config):
        self.prompts.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        yield from (answer[i : i + 4] for i in range(0, len(answer), 4))


@pytest.fixture
def build(tmp_path):
    def make(*answers):
        embedder = WordHashEmbedder()
        llm = ScriptedLLM(*answers)
        pipeline = RAGPipeline(
            Retriever(embedder, NumpyVectorStore(embedder.dimension, embedder.model_id)),
            embedder,
            OverlapScorer(),
            llm,
        )
        path = write_pdf(
            tmp_path / "guide.pdf",
            [["Paint the arm blue."], ["The arm needs oil every 500 hours."]],
        )
        pipeline.index_file(path, "kb", document_id="doc", chunking=ChunkingConfig(chunk_size=40))
        return pipeline, llm

    return make


NAMES = {"doc": "guide.pdf"}


def test_answers_with_a_citation_traceable_to_its_page(build):
    pipeline, llm = build("Oil it every 500 hours [1].")
    result = pipeline.answer("the arm needs oil when?", "kb", RAGConfig(), source_names=NAMES)

    assert result.status is AnswerStatus.ANSWERED
    assert result.text == "Oil it every 500 hours [1]."
    [citation] = result.citations
    assert (citation.source_name, citation.page_start) == ("guide.pdf", 2)
    assert result.context.passages[0].chunk.text == "The arm needs oil every 500 hours."
    system, user = llm.prompts[0]
    assert system.role == "system"
    assert "500 hours" not in system.content
    assert '<passage id="1" source="guide.pdf" page="2">' in user.content
    assert set(result.timings_ms) == {"retrieval", "reranking", "context", "generation", "checking"}


def test_irrelevant_questions_are_refused_without_calling_the_model(build):
    pipeline, llm = build()
    result = pipeline.answer("capital of France?", "kb", RAGConfig(), source_names=NAMES)
    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.citations == []
    assert llm.prompts == []
    assert result.trace.ranked != []


@pytest.mark.parametrize(
    "reply",
    ["I could not find enough information in the documents to answer this.", "[1]", ""],
)
def test_a_model_that_declines_is_reported_as_insufficient_evidence(build, reply):
    pipeline, _ = build(reply)
    result = pipeline.answer("arm weight?", "kb", NO_RERANK, source_names=NAMES)
    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("answer", ["Oil it every 500 hours.", "Oil it every 500 hours [8]."])
def test_answers_without_a_valid_citation_are_flagged(build, answer):
    pipeline, _ = build(answer)
    result = pipeline.answer("arm oil?", "kb", NO_RERANK, source_names=NAMES)
    assert result.status is AnswerStatus.UNVERIFIED
    assert result.text == "Oil it every 500 hours."


def test_replies_that_do_not_answer_the_question_are_flagged(build):
    pipeline, _ = build("PWNED [1].")
    result = pipeline.answer("the arm needs oil when?", "kb", RAGConfig(), source_names=NAMES)
    assert result.status is AnswerStatus.UNVERIFIED
    assert [citation.label for citation in result.citations] == [1]


def test_follow_ups_are_rewritten_for_search_but_answered_as_asked(build):
    history = [ChatMessage("user", "Tell me about the arm"), ChatMessage("assistant", "It moves.")]
    pipeline, llm = build("How often does the arm need oil?", "Oil it every 500 hours [1].")
    result = pipeline.answer("How often?", "kb", RAGConfig(), source_names=NAMES, history=history)
    assert result.search_query == "How often does the arm need oil?"
    assert result.citations[0].page_start == 2
    assert "How often?" in llm.prompts[1][-1].content
    assert llm.prompts[1][1:3] == history


def test_labels_in_earlier_answers_are_not_shown_again(build):
    history = [ChatMessage("user", "Paint?"), ChatMessage("assistant", "Blue [2]. Done [1].")]
    pipeline, llm = build("arm oil", "Oil it [1].")
    pipeline.answer("arm oil?", "kb", NO_RERANK, source_names=NAMES, history=history)
    assert llm.prompts[1][2].content == "Blue. Done."


@pytest.mark.parametrize(
    ("question", "rewrite", "searched"),
    [
        ("arm oil?", "  ", "arm oil?"),
        ("arm oil?", "x" * 1000, "arm oil?"),
        # Small models repeat an earlier question instead of the last one.
        ("What is the arm oil?", "What does error E-500 mean?", "What is the arm oil?"),
        ("arm oil?", "Last question: When does the arm need oil?", "When does the arm need oil?"),
        ("arm oil?", '"When does the arm need oil?"', "When does the arm need oil?"),
        ("And how often is that?", "How often is the arm oiled?", "How often is the arm oiled?"),
    ],
)
def test_only_usable_rewrites_replace_the_question(build, question, rewrite, searched):
    history = [ChatMessage("user", "x"), ChatMessage("assistant", "y")]
    pipeline, _ = build(rewrite, "Oil it [1].")
    result = pipeline.answer(question, "kb", NO_RERANK, source_names=NAMES, history=history)
    assert result.search_query == searched


def test_streaming_yields_the_text_and_then_the_checked_answer(build):
    pipeline, _ = build("Oil it every 500 hours [1] [9].")
    *pieces, last = pipeline.stream_answer("arm oil?", "kb", NO_RERANK, source_names=NAMES)
    assert "".join(pieces) == "Oil it every 500 hours [1] [9]."
    assert last.text == "Oil it every 500 hours [1]."
    assert last.status is AnswerStatus.ANSWERED


def test_model_failures_reach_the_caller(build):
    pipeline, _ = build(LLMError("down", code="llm_unavailable"))
    with pytest.raises(LLMError):
        pipeline.answer("arm oil?", "kb", NO_RERANK, source_names=NAMES)


def test_reranking_draws_on_more_candidates_than_it_returns(build):
    pipeline, _ = build()
    config = RAGConfig(retrieval=RetrievalConfig(top_k=1), rerank_candidates=2)
    trace = pipeline.search("the arm needs oil", "kb", config)
    assert (len(trace.candidates), len(trace.ranked)) == (2, 1)


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_every_chunking_strategy_works_with_every_search_mode(build, tmp_path, strategy, mode):
    pipeline, _ = build()
    path = write_pdf(tmp_path / "b.pdf", [["Pumps run at 9 bar."], ["Valves close slowly."]])
    indexed = pipeline.index_file(
        path, "kb2", document_id="doc2", chunking=ChunkingConfig(strategy, chunk_size=30)
    )
    assert indexed.chunks
    config = RAGConfig(retrieval=RetrievalConfig(mode=mode), rerank=False)
    best = pipeline.search("pumps bar", "kb2", config).ranked[0]
    assert "9 bar" in best.chunk.text


def test_indexing_warns_about_text_the_model_will_not_read(build, tmp_path):
    pipeline, _ = build()
    path = tmp_path / "long.txt"
    path.write_text("a b " * 400)
    indexed = pipeline.index_file(
        path, "kb", document_id="long", chunking=ChunkingConfig(chunk_size=1600)
    )
    assert indexed.truncated_chunks == 1


def test_a_code_missing_from_the_evidence_is_refused_without_calling_the_model(build):
    pipeline, llm = build()
    result = pipeline.answer("arm oil for E-500?", "kb", NO_RERANK, source_names=NAMES)
    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.context.passages != []
    assert llm.prompts == []
