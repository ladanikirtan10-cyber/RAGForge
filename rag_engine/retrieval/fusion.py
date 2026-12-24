"""Combines rankings whose scores cannot be compared."""

from collections.abc import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Fuse rankings with ``RRF(d) = Σ 1 / (k + rank(d))``, where the first rank is 1.

    Cosine similarities and BM25 scores live on different scales, so adding them would need tuning
    for every corpus. RRF uses only positions. A larger ``k`` flattens the advantage of the top
    ranks, so that agreement between rankings counts for more.

    Args:
        rankings: Lists of IDs, best first. An ID missing from a list gets nothing from it.
        k: The smoothing parameter.

    Returns:
        Scores by ID, best first. Equal scores are ordered by ID.
    """
    if k < 0:
        raise ValueError("The RRF parameter k cannot be negative.")
    scores: dict[str, float] = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("A ranking cannot contain the same ID twice.")
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])))
