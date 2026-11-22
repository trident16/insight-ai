"""Extract plain text from uploaded documents.

Each document becomes a list of :class:`Page` objects so answers can later
cite where the information came from (file name and, for PDFs, page number).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFileType(ValueError):
    """Raised when a file's extension is not one we can read."""


@dataclass(frozen=True)
class Page:
    source: str
    text: str
    page: int | None = None  # 1-based page number; None when the format has no pages


def load_document(filename: str, data: bytes) -> list[Page]:
    """Return the text of a document, split into pages where the format has them.

    Pages with no extractable text (for example scanned images) are skipped.
    """
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        pages = _load_pdf(filename, data)
    elif extension == ".docx":
        pages = _load_docx(filename, data)
    elif extension in {".txt", ".md"}:
        pages = [Page(source=filename, text=data.decode("utf-8", errors="replace"))]
    else:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileType(f"Can't read '{filename}'. Supported types: {supported}")

    return [p for p in pages if p.text.strip()]


def _load_pdf(filename: str, data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    return [
        Page(source=filename, text=page.extract_text() or "", page=number)
        for number, page in enumerate(reader.pages, start=1)
    ]


def _load_docx(filename: str, data: bytes) -> list[Page]:
    document = DocxDocument(io.BytesIO(data))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return [Page(source=filename, text="\n".join(parts))]
