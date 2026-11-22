"""Split long text into overlapping chunks that fit in an embedding model.

Chunks try to end at a natural boundary (paragraph, then sentence, then
word) so that a single idea is not cut in half. Consecutive chunks overlap
so that an answer spanning a boundary can still be found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from insight.loaders import Page

# Preferred places to end a chunk, best first.
_BOUNDARIES = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    text: str
    page: int | None = None

    @property
    def citation(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split ``text`` into pieces of at most ``chunk_size`` characters.

    Each piece after the first starts ``overlap`` characters before the
    previous one ended.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    text = _normalise_whitespace(text)
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _best_break(text, start, end)

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break

        # Step back for overlap, but always move forward.
        start = max(end - overlap, start + 1)
        # Don't start a chunk in the middle of a word.
        while 0 < start < len(text) and not text[start - 1].isspace():
            start += 1
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int = 800, overlap: int = 150,
                start_id: int = 0) -> list[Chunk]:
    """Chunk every page, keeping its source and page number on each chunk."""
    chunks: list[Chunk] = []
    next_id = start_id
    for page in pages:
        for piece in split_text(page.text, chunk_size, overlap):
            chunks.append(Chunk(id=next_id, source=page.source, text=piece, page=page.page))
            next_id += 1
    return chunks


def _best_break(text: str, start: int, end: int) -> int:
    """Find the latest good boundary, ignoring the first quarter of the window
    so chunks don't become tiny."""
    minimum = start + (end - start) // 4
    for boundary in _BOUNDARIES:
        position = text.rfind(boundary, minimum, end)
        if position != -1:
            return position + len(boundary)
    return end


def _normalise_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
