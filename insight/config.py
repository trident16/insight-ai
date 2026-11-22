"""Settings, read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from insight.embeddings import DEFAULT_EMBEDDING_MODEL

DEFAULT_CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


@dataclass
class Settings:
    hf_token: str | None = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chat_model: str = DEFAULT_CHAT_MODEL
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    # Chunks less similar than this to the question are ignored. Too low lets
    # irrelevant text in; too high makes the app refuse answerable questions.
    min_score: float = 0.25
    max_tokens: int = 512
    temperature: float = 0.2

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        defaults = cls()
        return cls(
            hf_token=os.getenv("HF_TOKEN") or None,
            embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model),
            chat_model=os.getenv("CHAT_MODEL", defaults.chat_model),
            chunk_size=int(os.getenv("CHUNK_SIZE", defaults.chunk_size)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", defaults.chunk_overlap)),
            top_k=int(os.getenv("TOP_K", defaults.top_k)),
            min_score=float(os.getenv("MIN_SCORE", defaults.min_score)),
        )
