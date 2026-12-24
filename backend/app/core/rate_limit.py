"""Limits how often one user or address may call the API."""

import math
import threading
import time
from collections import deque

from backend.app.core.errors import AppError

_WINDOW = 60.0
_MANY_KEYS = 10_000


class RateLimiter:
    """A sliding window kept in memory, which is enough for the single API process."""

    def __init__(self) -> None:
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, per_minute: int) -> None:
        """Count a call.

        Raises:
            AppError: If ``key`` already made ``per_minute`` calls within the last minute.
        """
        now = time.monotonic()
        with self._lock:
            if len(self._calls) > _MANY_KEYS:
                self._calls = {k: c for k, c in self._calls.items() if c[-1] > now - _WINDOW}
            calls = self._calls.setdefault(key, deque())
            while calls and calls[0] <= now - _WINDOW:
                calls.popleft()
            if len(calls) >= per_minute:
                wait = max(1, math.ceil(calls[0] + _WINDOW - now))
                raise AppError(
                    429,
                    "rate_limited",
                    f"Too many requests. Try again in {wait} seconds.",
                    headers={"Retry-After": str(wait)},
                )
            calls.append(now)
