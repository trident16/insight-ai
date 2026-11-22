import io

import pytest
from docx import Document as DocxDocument
from fpdf import FPDF

from insight.loaders import UnsupportedFileType, load_document


def make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 10, text)
    return bytes(pdf.output())


def make_docx(paragraphs: list[str]) -> bytes:
    document = DocxDocument()
    for text in paragraphs:
        document.add_paragraph(text)
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Plan"
    table.rows[0].cells[1].text = "Premium"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_pdf_keeps_page_numbers():
    pages = load_document("report.pdf", make_pdf(["First page text", "Second page text"]))

    assert [p.page for p in pages] == [1, 2]
    assert "First page" in pages[0].text
    assert "Second page" in pages[1].text
    assert all(p.source == "report.pdf" for p in pages)


def test_docx_includes_paragraphs_and_tables():
    pages = load_document("notes.docx", make_docx(["Hello from Word", "Second paragraph"]))

    assert len(pages) == 1
    assert pages[0].page is None
    assert "Hello from Word" in pages[0].text
    assert "Plan | Premium" in pages[0].text


def test_text_and_markdown_are_decoded():
    assert load_document("a.txt", b"plain text")[0].text == "plain text"
    assert load_document("b.MD", "# Título".encode())[0].text == "# Título"


def test_empty_documents_produce_no_pages():
    assert load_document("empty.txt", b"   \n ") == []


def test_unsupported_type_is_rejected():
    with pytest.raises(UnsupportedFileType, match="Supported types"):
        load_document("image.png", b"\x89PNG")
