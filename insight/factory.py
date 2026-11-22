"""Wire the real Hugging Face components together."""

from __future__ import annotations

from insight.config import Settings
from insight.embeddings import HuggingFaceEmbedder
from insight.llm import HuggingFaceChatModel
from insight.rag import RagPipeline


def build_pipeline(settings: Settings) -> RagPipeline:
    embedder = HuggingFaceEmbedder(token=settings.hf_token, model=settings.embedding_model)
    llm = HuggingFaceChatModel(
        token=settings.hf_token,
        model=settings.chat_model,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
    )
    return RagPipeline(
        embedder,
        llm,
        top_k=settings.top_k,
        min_score=settings.min_score,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
