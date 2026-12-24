import pytest

from rag_engine.reranking import CrossEncoderScorer, RerankingError, rerank, without_reranking
from tests.factories import make_candidate, make_chunk


class FixedScorer:
    model_id = "fixed"

    def __init__(self, scores):
        self.scores = scores
        self.seen = None

    def score(self, query, passages):
        self.seen = (query, list(passages))
        return self.scores


CANDIDATES = [make_candidate(n, make_chunk(name, name)) for n, name in enumerate("abc", 1)]


def test_orders_by_score_and_records_both_positions():
    scorer = FixedScorer([0.1, -2.0, 5.0])
    ranked = rerank("q", CANDIDATES, scorer, top_n=2)
    assert scorer.seen == ("q", ["a", "b", "c"])
    assert [(p.chunk.chunk_id, p.original_rank, p.final_rank, p.rerank_score) for p in ranked] == [
        ("c", 3, 1, 5.0),
        ("a", 1, 2, 0.1),
    ]


def test_equal_scores_keep_the_retrieval_order():
    ranked = rerank("q", CANDIDATES, FixedScorer([1, 1, 1]), top_n=3)
    assert [p.original_rank for p in ranked] == [1, 2, 3]


def test_disabled_reranking_keeps_order_and_has_no_score():
    ranked = without_reranking(CANDIDATES, top_n=2)
    assert [(p.original_rank, p.final_rank, p.rerank_score) for p in ranked] == [
        (1, 1, None),
        (2, 2, None),
    ]


def test_no_candidates_need_no_model():
    assert rerank("q", [], FixedScorer(None), top_n=3) == []


@pytest.mark.parametrize("scores", [[1, 2], [1, 2, float("nan")]])
def test_unusable_scores_are_an_error(scores):
    with pytest.raises(RerankingError):
        rerank("q", CANDIDATES, FixedScorer(scores), top_n=3)


def test_missing_model_is_reported():
    def loader(name):
        raise OSError("no network")

    with pytest.raises(RerankingError, match="could not be loaded"):
        CrossEncoderScorer("m", loader=loader).score("q", ["x"])


@pytest.mark.model
def test_real_cross_encoder_moves_the_answer_to_the_top():
    texts = [
        "The robot arm is painted blue and weighs 40 kg.",
        "Robots are popular in many factories.",
        "Apply oil to the arm every 500 operating hours.",
    ]
    candidates = [make_candidate(n, make_chunk(str(n), t)) for n, t in enumerate(texts, 1)]
    ranked = rerank("How often must the arm be oiled?", candidates, CrossEncoderScorer(), top_n=3)
    assert ranked[0].original_rank == 3
    assert ranked[0].rerank_score > 0 > ranked[-1].rerank_score
