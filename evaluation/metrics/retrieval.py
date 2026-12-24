"""Ranking metrics, implemented from their definitions.

A ranking is given as one set per result: the relevant units that this result covers. A unit is a
piece of evidence, a document or a chunk, depending on how the benchmark is labelled. With
overlapping chunks two results can cover the same unit; both are relevant, but it is found once.
"""

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet


def precision_at_k(ranking: Sequence[AbstractSet[str]], k: int) -> float:
    """Return the share of the first ``k`` positions that hold a relevant result.

    Positions left empty by a short ranking count as not relevant.
    """
    _check_k(k)
    return sum(bool(covered) for covered in ranking[:k]) / k


def recall_at_k(ranking: Sequence[AbstractSet[str]], relevant_count: int, k: int) -> float:
    """Return the share of all relevant units covered by the first ``k`` results."""
    _check_k(k)
    _check_relevant(relevant_count)
    return len(set().union(*ranking[:k])) / relevant_count


def reciprocal_rank(ranking: Sequence[AbstractSet[str]]) -> float:
    """Return 1 / rank of the first relevant result, or 0. Its mean over questions is the MRR."""
    for rank, covered in enumerate(ranking, start=1):
        if covered:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[AbstractSet[str]], relevant_count: int, k: int) -> float:
    """Return the normalised discounted cumulative gain of the first ``k`` results.

    DCG = Σ gain(i) / log2(i + 1), divided by the DCG of an ideal ranking that covers one new unit
    at each position. The gain is the number of units that no earlier result covered, so returning
    the same evidence twice is not rewarded. A result that covers several units at once can beat
    that ideal, hence the cap at 1.
    """
    _check_k(k)
    _check_relevant(relevant_count)
    seen: set[str] = set()
    gained = 0.0
    for rank, covered in enumerate(ranking[:k], start=1):
        new = covered - seen
        gained += len(new) / math.log2(rank + 1)
        seen |= new
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(relevant_count, k) + 1))
    return min(gained / ideal, 1.0)


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1.")


def _check_relevant(count: int) -> None:
    if count < 1:
        raise ValueError("The metric is undefined for a question with nothing relevant.")
