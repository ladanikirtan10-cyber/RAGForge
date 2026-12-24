"""Embedding orchestration around a pretrained sentence-transformers model.

The model itself is pretrained and downloaded, not trained here. This module handles loading it
once, batching, normalisation, dimension checks, query instructions and version tracking.
"""

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# BGE models are trained to see this before a query, but not before a passage.
_BGE_ENGLISH_QUERY = "Represent this sentence for searching relevant passages: "


class EmbeddingError(Exception):
    """The model cannot be loaded, or did not produce usable vectors."""


class Embedder(Protocol):
    """What the rest of the engine needs from an embedding model."""

    @property
    def model_id(self) -> str:
        """Model name and revision. Vectors are comparable only if this is equal."""

    @property
    def dimension(self) -> int:
        """Length of each vector."""

    @property
    def max_tokens(self) -> int:
        """Tokens the model reads; it ignores the rest of a longer text."""

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one unit-length row per text."""

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Return the unit-length vector of a search query."""

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return each text's length as the model counts it, before any truncation."""


Loader = Callable[[str], tuple[Any, str]]
"""Loads a model by name and returns it with its revision."""


def normalize_rows(matrix: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Scale every row to length 1, so that a dot product equals cosine similarity.

    Raises:
        EmbeddingError: If a row is zero or not finite, and so has no direction.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise EmbeddingError("The model produced a vector that is zero or not finite.")
    normalized: NDArray[np.float32] = (matrix / norms).astype(np.float32)
    return normalized


class EmbeddingEngine:
    """Embeds texts with one model, loaded on first use and then kept in memory.

    Args:
        model_name: A sentence-transformers model on Hugging Face, or a local folder.
        batch_size: Texts passed to the model at once.
        loader: Replaces how the model is loaded.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        batch_size: int = 64,
        loader: Loader | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")
        self.model_name = model_name
        self._batch_size = batch_size
        self._loader = loader or _load_sentence_transformer
        self._lock = threading.Lock()
        # Hugging Face tokenizers fail when two threads use one at the same time.
        self._inference = threading.Lock()
        self._loaded: tuple[Any, str] | None = None
        is_english_bge = "bge-" in model_name.lower() and "-en" in model_name.lower()
        self._query_prefix = _BGE_ENGLISH_QUERY if is_english_bge else ""

    @property
    def is_loaded(self) -> bool:
        """Whether the model is already in memory."""
        return self._loaded is not None

    @property
    def model_id(self) -> str:
        """Model name and revision, such as ``some/model@1a2b3c``."""
        return f"{self.model_name}@{self._load()[1]}"

    @property
    def dimension(self) -> int:
        """Length of each vector."""
        return int(self._load()[0].get_embedding_dimension())

    @property
    def max_tokens(self) -> int:
        """Tokens the model reads."""
        return int(self._load()[0].max_seq_length)

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one unit-length row per text, in input order.

        Raises:
            EmbeddingError: If a text is blank or the model fails.
        """
        if any(not text.strip() for text in texts):
            raise EmbeddingError("Blank text cannot be embedded.")
        model, dimension = self._load()[0], self.dimension
        result = np.empty((len(texts), dimension), dtype=np.float32)
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            with self._inference:  # per batch, so a search can slip in while a file is indexed
                vectors = np.asarray(
                    model.encode(batch, batch_size=self._batch_size, show_progress_bar=False)
                )
            if vectors.shape != (len(batch), dimension):
                raise EmbeddingError(
                    f"Expected vectors of dimension {dimension}, got shape {vectors.shape}."
                )
            result[start : start + len(batch)] = normalize_rows(vectors)
        return result

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Return the vector of a search query, adding the instruction some models expect."""
        if not text.strip():
            raise EmbeddingError("Blank text cannot be embedded.")
        vector: NDArray[np.float32] = self.embed_documents([self._query_prefix + text])[0]
        return vector

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return each text's token count, including the model's special tokens."""
        if not texts:
            return []
        tokenizer = self._load()[0].tokenizer
        with self._inference:
            encoded = tokenizer(list(texts), truncation=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def _load(self) -> tuple[Any, str]:
        if self._loaded is None:
            with self._lock:
                if self._loaded is None:
                    try:
                        self._loaded = self._loader(self.model_name)
                    except Exception as error:
                        raise EmbeddingError(
                            f"The embedding model {self.model_name!r} could not be loaded. "
                            "Check its name and the network connection."
                        ) from error
        return self._loaded


def _load_sentence_transformer(name: str) -> tuple[Any, str]:
    # Imported here because it pulls in PyTorch, which takes seconds to load.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name), _cached_revision(name)


def _cached_revision(name: str) -> str:
    """Return the commit of a downloaded model, or "local" for a model folder."""
    from huggingface_hub import try_to_load_from_cache

    if Path(name).exists():
        return "local"
    config = try_to_load_from_cache(name, "config.json")
    if not isinstance(config, str):
        raise EmbeddingError(f"The downloaded revision of {name!r} is unknown.")
    return Path(config).parent.name[:12]  # .../snapshots/<commit>/config.json
