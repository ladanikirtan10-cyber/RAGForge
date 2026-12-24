"""Deterministic stand-ins for the pretrained models, for tests about our own logic."""

import re
import zlib

import numpy as np


class WordHashEmbedder:
    """Embeds text as a normalised count of hashed words: shared words mean similar vectors."""

    model_id = "word-hash@1"
    max_tokens = 256

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension

    def embed_documents(self, texts):
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                matrix[row, zlib.crc32(word.encode()) % self.dimension] += 1
            if not matrix[row].any():
                matrix[row, 0] = 1
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def count_tokens(self, texts):
        return [len(text.split()) for text in texts]
