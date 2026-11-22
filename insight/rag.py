"""Retrieval-augmented generation: find relevant passages, then let the LLM answer from them.

    question ──embed──► vector ──search──► top-k chunks ──prompt──► LLM ──► answer + sources
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from insight.chunking import chunk_pages
from insight.embeddings import Embedder
from insight.llm import ChatModel, Message
from insight.loaders import load_document
from insight.prompts import NOT_FOUND_ANSWER, build_messages
from insight.vector_store import FaissVectorStore, SearchResult


class NoDocumentsError(RuntimeError):
    """A question was asked before any document was added."""


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.sources)

    @property
    def cited_sources(self) -> list[SearchResult]:
        """Sources the answer actually cites with [n]; all sources if it cites none."""
        numbers = {int(n) for n in re.findall(r"\[(\d+)\]", self.text)}
        cited = [s for i, s in enumerate(self.sources, start=1) if i in numbers]
        return cited or self.sources


class RagPipeline:
    def __init__(self, embedder: Embedder, llm: ChatModel, *, top_k: int = 4,
                 min_score: float = 0.25, chunk_size: int = 800, chunk_overlap: int = 150):
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.store = FaissVectorStore()

    @property
    def documents(self) -> list[str]:
        return self.store.sources

    def add_document(self, filename: str, data: bytes) -> int:
        """Index a document and return how many chunks it produced.

        A file with the same name that's already indexed is skipped (returns 0).
        """
        if filename in self.store.sources:
            return 0

        pages = load_document(filename, data)
        chunks = chunk_pages(pages, self.chunk_size, self.chunk_overlap, start_id=len(self.store))
        if chunks:
            self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        return len(chunks)

    def retrieve(self, question: str) -> list[SearchResult]:
        query_vector = self.embedder.embed([question])[0]
        results = self.store.search(query_vector, k=self.top_k)
        return [r for r in results if r.score >= self.min_score]

    def ask(self, question: str, history: list[Message] | None = None) -> Answer:
        if not question.strip():
            raise ValueError("Question is empty")
        if len(self.store) == 0:
            raise NoDocumentsError("Upload a document before asking questions")

        results = self.retrieve(_retrieval_query(question, history))
        if not results:
            # Nothing relevant: answer honestly instead of letting the model guess.
            return Answer(text=NOT_FOUND_ANSWER)

        text = self.llm.generate(build_messages(question, results, history))
        if text.strip() == NOT_FOUND_ANSWER:
            return Answer(text=NOT_FOUND_ANSWER)
        return Answer(text=text, sources=results)

    def clear(self) -> None:
        self.store.clear()


def _retrieval_query(question: str, history: list[Message] | None) -> str:
    """Follow-ups like "and what about Canada?" don't say what they're about on
    their own, so search with the previous question included."""
    previous = [m["content"] for m in history or [] if m.get("role") == "user"]
    return f"{previous[-1]}\n{question}" if previous else question
