import numpy as np
import pytest

from insight.chunking import Chunk
from insight.vector_store import FaissVectorStore
from tests.fakes import FakeEmbedder

TEXTS = [
    "The refund policy allows returns within 30 days of purchase.",
    "Our office is open Monday to Friday from 9am to 5pm.",
    "Shipping to Canada takes five to seven business days.",
]


@pytest.fixture
def store_and_embedder():
    embedder = FakeEmbedder()
    store = FaissVectorStore()
    chunks = [Chunk(id=i, source="faq.txt", text=t) for i, t in enumerate(TEXTS)]
    store.add(chunks, embedder.embed(TEXTS))
    return store, embedder


def test_most_relevant_chunk_ranks_first(store_and_embedder):
    store, embedder = store_and_embedder

    results = store.search(embedder.embed(["How many days do I have for returns and a refund?"])[0], k=2)

    assert results[0].chunk.text.startswith("The refund policy")
    assert results[0].score > results[1].score


def test_k_larger_than_store_returns_everything(store_and_embedder):
    store, embedder = store_and_embedder

    assert len(store.search(embedder.embed(["office"])[0], k=10)) == 3


def test_empty_store_returns_no_results():
    assert FaissVectorStore().search(np.ones(4, dtype=np.float32)) == []


def test_mismatched_inputs_are_rejected(store_and_embedder):
    store, _ = store_and_embedder

    with pytest.raises(ValueError, match="chunks but"):
        store.add([Chunk(id=9, source="x", text="x")], np.ones((2, 256), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected vectors of size 256"):
        store.add([Chunk(id=9, source="x", text="x")], np.ones((1, 10), dtype=np.float32))


def test_clear_and_sources(store_and_embedder):
    store, _ = store_and_embedder
    assert store.sources == ["faq.txt"]

    store.clear()

    assert len(store) == 0
    assert store.sources == []
