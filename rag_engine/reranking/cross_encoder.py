"""Relevance scores from a pretrained cross-encoder.

The model is pretrained (on MS MARCO search queries) and used as it is. Choosing the candidates,
ordering them and tracking their ranks happens in :mod:`rag_engine.reranking.service`.
"""

import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankingError(Exception):
    """The reranking model cannot be loaded, or gave unusable scores."""


class PassageScorer(Protocol):
    """Scores how well passages answer a query."""

    def score(self, query: str, passages: Sequence[str]) -> Sequence[float]:
        """Return one score per passage. Higher is more relevant."""


class CrossEncoderScorer:
    """A cross-encoder, loaded on first use.

    Scores are raw logits: roughly -11 for unrelated text, and above 0 for a clear answer.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        *,
        batch_size: int = 32,
        loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self._batch_size = batch_size
        self._loader = loader or _load_cross_encoder
        self._lock = threading.Lock()
        self._inference = threading.Lock()  # tokenizers cannot be shared between threads
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        """Whether the model is already in memory."""
        return self._model is not None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one logit per passage."""
        model = self._load()
        pairs = [(query, passage) for passage in passages]
        with self._inference:
            scores = model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False)
        return [float(score) for score in scores]

    def _load(self) -> Any:  # noqa: ANN401 - the library is untyped
        with self._lock:
            if self._model is None:
                try:
                    self._model = self._loader(self.model_name)
                except Exception as error:
                    raise RerankingError(
                        f"The reranking model {self.model_name!r} could not be loaded. "
                        "Check its name and the network connection."
                    ) from error
            return self._model


def _load_cross_encoder(name: str) -> Any:  # noqa: ANN401 - the library is untyped
    import torch
    from sentence_transformers import CrossEncoder

    # Some releases apply a sigmoid by default; thresholds here are defined on logits.
    return CrossEncoder(name, activation_fn=torch.nn.Identity())
