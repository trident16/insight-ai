"""Turn text into vectors so similar meanings end up close together."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from huggingface_hub import InferenceClient

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised float32 vector per text, shape (len(texts), dim)."""
        ...


class HuggingFaceEmbedder:
    """Embeds text with a sentence-transformers model through the Hugging Face Inference API."""

    def __init__(self, token: str | None, model: str = DEFAULT_EMBEDDING_MODEL,
                 batch_size: int = 32, client: InferenceClient | None = None):
        self.model = model
        self.batch_size = batch_size
        self._client = client or InferenceClient(token=token)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            output = np.asarray(self._client.feature_extraction(batch, model=self.model), dtype=np.float32)
            batches.append(_to_sentence_vectors(output, expected=len(batch)))
        return normalise(np.vstack(batches))


def normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so inner product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def _to_sentence_vectors(output: np.ndarray, expected: int) -> np.ndarray:
    """Some models return one vector per token; average them into one per text."""
    if output.ndim == 1:
        output = output.reshape(1, -1)
    elif output.ndim == 3:
        output = output.mean(axis=1)
    if output.shape[0] != expected:
        raise ValueError(f"Embedding API returned {output.shape[0]} vectors for {expected} texts")
    return output
