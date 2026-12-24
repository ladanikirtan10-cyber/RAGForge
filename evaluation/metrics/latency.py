"""Latency summaries."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Typical and slow cases of a set of timings, in milliseconds."""

    mean_ms: float
    median_ms: float
    p95_ms: float


def summarize_latency(samples_ms: Sequence[float]) -> LatencySummary:
    """Summarise timings.

    Raises:
        ValueError: If there are none.
    """
    if not samples_ms:
        raise ValueError("There are no timings to summarise.")
    return LatencySummary(
        mean_ms=float(np.mean(samples_ms)),
        median_ms=float(np.median(samples_ms)),
        p95_ms=float(np.percentile(samples_ms, 95)),
    )
