"""Metrics against values worked out by hand."""

import math

import pytest

from evaluation.metrics import (
    citation_correctness,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latency,
)

# What each ranked result covers of the relevant units {"a", "b", "c"}.
RANKING = [set(), {"a"}, set(), {"b"}, {"a"}]


@pytest.mark.parametrize(("k", "expected"), [(1, 0), (2, 1 / 2), (4, 2 / 4), (5, 3 / 5), (10, 0.3)])
def test_precision_is_the_share_of_the_first_k_that_is_relevant(k, expected):
    assert precision_at_k(RANKING, k) == pytest.approx(expected)


@pytest.mark.parametrize(("k", "expected"), [(1, 0), (2, 1 / 3), (4, 2 / 3), (5, 2 / 3)])
def test_recall_is_the_share_of_relevant_units_found(k, expected):
    assert recall_at_k(RANKING, 3, k) == pytest.approx(expected)


def test_reciprocal_rank_uses_the_first_relevant_result():
    assert reciprocal_rank(RANKING) == 1 / 2
    assert reciprocal_rank([{"a"}]) == 1
    assert reciprocal_rank([set(), set()]) == 0
    assert reciprocal_rank([]) == 0


def test_ndcg_discounts_by_position_and_counts_each_unit_once():
    gained = 1 / math.log2(3) + 1 / math.log2(5)  # "a" at rank 2, "b" at rank 4
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKING, 3, 5) == pytest.approx(gained / ideal)
    assert ndcg_at_k([{"a"}, {"b"}, {"c"}], 3, 5) == pytest.approx(1)
    assert ndcg_at_k([{"a"}, {"a"}], 1, 2) == pytest.approx(1)
    # One passage that covers everything is at least as good as the ideal order.
    assert ndcg_at_k([{"a", "b", "c"}], 3, 5) == 1


def test_metrics_need_something_relevant_and_a_positive_k():
    with pytest.raises(ValueError):
        recall_at_k(RANKING, 0, 5)
    with pytest.raises(ValueError):
        ndcg_at_k(RANKING, 0, 5)
    with pytest.raises(ValueError):
        precision_at_k(RANKING, 0)


def test_citation_correctness():
    assert citation_correctness([{"a"}, set()]) == 1 / 2
    assert citation_correctness([]) == 0


def test_latency_summary():
    summary = summarize_latency([10, 20, 30, 40, 100])
    assert (summary.mean_ms, summary.median_ms, summary.p95_ms) == pytest.approx((40, 30, 88))
    with pytest.raises(ValueError):
        summarize_latency([])
