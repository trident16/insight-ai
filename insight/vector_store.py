"""In-memory vector index for finding the chunks most similar to a question."""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from insight.chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, from -1 (opposite) to 1 (same meaning)


class FaissVectorStore:
    """Exact nearest-neighbour search with FAISS.

    Vectors must be L2-normalised, so the inner product the index computes is
    cosine similarity. ``IndexFlatIP`` compares against every vector; that is
    fast enough for thousands of chunks and gives exact results.
    """

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({chunk.source for chunk in self._chunks})

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Got {len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        elif vectors.shape[1] != self._index.d:
            raise ValueError(f"Expected vectors of size {self._index.d}, got {vectors.shape[1]}")

        self._index.add(vectors)
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchResult]:
        if self._index is None or not self._chunks:
            return []

        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, positions = self._index.search(query, min(k, len(self._chunks)))
        return [
            SearchResult(chunk=self._chunks[position], score=float(score))
            for score, position in zip(scores[0], positions[0])
            if position != -1
        ]

    def clear(self) -> None:
        self._index = None
        self._chunks = []
