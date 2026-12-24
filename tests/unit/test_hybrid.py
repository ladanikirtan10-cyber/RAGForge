import pytest

from rag_engine.chunking import ChunkingConfig, ChunkingStrategy, chunk_document
from rag_engine.ingestion import DocumentFormat, DocumentMetadata, IngestedDocument, TextSegment
from rag_engine.retrieval import RetrievalConfig, RetrievalMode, Retriever, reciprocal_rank_fusion
from rag_engine.vector_store import NumpyVectorStore
from tests.fakes import WordHashEmbedder

VECTOR, BM25, HYBRID = RetrievalMode.VECTOR, RetrievalMode.BM25, RetrievalMode.HYBRID


def test_rrf_adds_reciprocal_ranks():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60)
    assert fused == pytest.approx({"a": 1 / 61 + 1 / 62, "c": 1 / 63 + 1 / 61, "b": 1 / 62})
    assert list(fused) == ["a", "c", "b"]


def test_rrf_smoothing_decides_between_one_top_rank_and_two_middling_ones():
    rankings = [["top", "x", "both"], ["y", "z", "both"]]
    assert next(iter(reciprocal_rank_fusion(rankings, k=0))) in {"top", "y"}
    assert next(iter(reciprocal_rank_fusion(rankings, k=60))) == "both"


def test_rrf_edge_cases():
    assert reciprocal_rank_fusion([], k=60) == {}
    assert reciprocal_rank_fusion([[], ["a"]], k=60) == {"a": 1 / 61}
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a", "a"]], k=60)


def chunks_of(text, document_id, knowledge_base_id="kb"):
    document = IngestedDocument(
        document_id=document_id,
        filename="f",
        format=DocumentFormat.TXT,
        size_bytes=1,
        sha256="0" * 64,
        text=text,
        segments=(TextSegment(0, len(text)),),
        metadata=DocumentMetadata(),
    )
    config = ChunkingConfig(ChunkingStrategy.RECURSIVE, chunk_size=60)
    return chunk_document(document, config, knowledge_base_id=knowledge_base_id)


@pytest.fixture
def retriever():
    embedder = WordHashEmbedder()
    retriever = Retriever(embedder, NumpyVectorStore(embedder.dimension, embedder.model_id))
    retriever.index(
        chunks_of(
            "Robot arm oil is changed monthly.\n\nPaint the robot arm blue once per year or so.",
            "maintenance",
        )
    )
    retriever.index(
        chunks_of(
            "Error E-104 means overheating of a joint.\n\nMeals cost 45 euros "
            "on every working day.",
            "codes",
        )
    )
    retriever.index(chunks_of("Robot arm oil secrets of another customer.", "secret", "kb-other"))
    return retriever


def search(retriever, query, mode, **options):
    return retriever.retrieve(query, "kb", RetrievalConfig(mode=mode, **options))


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_every_mode_finds_the_passage_and_never_another_knowledge_base(retriever, mode):
    results = search(retriever, "robot arm oil", mode)
    assert results[0].chunk.text == "Robot arm oil is changed monthly."
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert all(r.chunk.knowledge_base_id == "kb" for r in results)
    assert len({r.chunk.chunk_id for r in results}) == len(results)


def test_each_mode_reports_only_its_own_scores(retriever):
    vector = search(retriever, "robot oil", VECTOR)[0]
    assert vector.vector_score is not None
    assert (vector.bm25_score, vector.rrf_score, vector.score) == (None, None, vector.vector_score)
    keyword = search(retriever, "robot oil", BM25)[0]
    assert (keyword.vector_score, keyword.rrf_score) == (None, None)
    assert keyword.score == keyword.bm25_score
    assert set(keyword.term_scores) == {"robot", "oil"}


def test_hybrid_results_show_where_their_score_comes_from(retriever):
    best = search(retriever, "robot arm oil", HYBRID, rrf_k=10)[0]
    assert (best.vector_rank, best.bm25_rank) == (1, 1)
    assert best.score == best.rrf_score == pytest.approx(2 / 11)
    assert best.explanation == ("Vector rank 1 (1/(10+1)) + BM25 rank 1 (1/(10+1)) = 0.1818")
    only_vector = next(r for r in search(retriever, "E-104", HYBRID) if r.bm25_rank is None)
    assert "not found by BM25" in only_vector.explanation


def test_top_k_document_filter_and_candidate_depth(retriever):
    assert len(search(retriever, "robot arm", VECTOR, top_k=1)) == 1
    only = retriever.retrieve("robot", "kb", RetrievalConfig(mode=HYBRID), document_ids=["codes"])
    assert {r.chunk.document_id for r in only} == {"codes"}
    with pytest.raises(ValueError):
        RetrievalConfig(top_k=10, candidate_k=5)
    with pytest.raises(ValueError):
        RetrievalConfig(top_k=0)


def test_unknown_knowledge_base_and_blank_query(retriever):
    assert retriever.retrieve("robot", "nope", RetrievalConfig()) == []
    with pytest.raises(ValueError):
        retriever.retrieve("  ", "kb", RetrievalConfig())


def test_reindexing_replaces_and_removal_forgets(retriever):
    retriever.index(chunks_of("Completely new content about turbines.", "codes"))
    for mode in RetrievalMode:
        texts = [r.chunk.text for r in search(retriever, "turbines overheating E-104", mode)]
        assert texts[0] == "Completely new content about turbines."
        assert not any("E-104" in text for text in texts)
    retriever.remove_document("codes", "kb")
    retriever.remove_knowledge_base("kb-other")
    assert search(retriever, "turbines", BM25) == []
    assert retriever.retrieve("robot", "kb-other", RetrievalConfig(mode=VECTOR)) == []


def test_keyword_index_is_rebuilt_from_chunks_when_vectors_were_loaded(retriever, tmp_path):
    retriever.save(tmp_path / "i.npz")
    embedder = WordHashEmbedder()
    chunks = [*retriever.chunks("kb"), *retriever.chunks("kb-other")]
    restored = Retriever.restore(embedder, tmp_path / "i.npz", chunks)
    for mode in RetrievalMode:
        before, after = (search(r, "robot arm oil", mode) for r in (retriever, restored))
        assert [(r.chunk.chunk_id, r.score) for r in after] == [
            (r.chunk.chunk_id, r.score) for r in before
        ]


def test_restore_embeds_missing_chunks_and_drops_ghosts(retriever, tmp_path):
    retriever.save(tmp_path / "i.npz")
    extra = chunks_of("Hydraulic pump pressure limits.", "late")
    chunks = [c for c in retriever.chunks("kb") if c.document_id != "codes"] + extra
    restored = Retriever.restore(WordHashEmbedder(), tmp_path / "i.npz", chunks)
    assert search(restored, "hydraulic pump", VECTOR)[0].chunk.document_id == "late"
    found = search(restored, "E-104 overheating meals", VECTOR)
    assert {r.chunk.document_id for r in found} == {"maintenance", "late"}
    assert retriever.retrieve("robot", "kb-other", RetrievalConfig()) != []


@pytest.mark.parametrize("content", [None, b"garbage"])
def test_restore_rebuilds_an_index_that_is_missing_or_damaged(retriever, tmp_path, content):
    path = tmp_path / "i.npz"
    if content:
        path.write_bytes(content)
    restored = Retriever.restore(WordHashEmbedder(), path, retriever.chunks("kb"))
    assert search(restored, "robot arm oil", VECTOR)[0].chunk.document_id == "maintenance"
