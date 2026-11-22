import pytest

from insight.chunking import chunk_pages, split_text
from insight.loaders import Page


def test_short_text_is_a_single_chunk():
    assert split_text("Just one sentence.", chunk_size=100, overlap=10) == ["Just one sentence."]


def test_chunks_respect_size_limit():
    text = " ".join(f"word{i}" for i in range(500))

    chunks = split_text(text, chunk_size=200, overlap=40)

    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_overlap_so_nothing_is_lost():
    text = " ".join(f"word{i}" for i in range(300))

    chunks = split_text(text, chunk_size=200, overlap=50)

    words_in_chunks = set(" ".join(chunks).split())
    assert words_in_chunks == set(text.split())
    # The start of each chunk should repeat the end of the previous one.
    for previous, current in zip(chunks, chunks[1:]):
        assert current.split()[0] in previous.split()


def test_prefers_paragraph_and_sentence_boundaries():
    text = "First paragraph about dogs.\n\n" + "Second paragraph about cats. " * 5

    chunks = split_text(text, chunk_size=60, overlap=0)

    assert chunks[0] == "First paragraph about dogs."
    assert all(c.endswith(".") for c in chunks)


def test_does_not_split_words():
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"

    chunks = split_text(text, chunk_size=20, overlap=8)

    words = set(text.split())
    for chunk in chunks:
        assert set(chunk.split()) <= words


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)


def test_chunk_pages_keeps_metadata_and_unique_ids():
    pages = [Page("a.pdf", "Page one. " * 30, page=1), Page("a.pdf", "Page two. " * 30, page=2)]

    chunks = chunk_pages(pages, chunk_size=100, overlap=20, start_id=10)

    assert chunks[0].id == 10
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.page for c in chunks} == {1, 2}
    assert chunks[0].citation == "a.pdf, page 1"
