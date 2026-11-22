import numpy as np
import pytest

from insight.embeddings import HuggingFaceEmbedder, normalise


class StubClient:
    """Mimics InferenceClient.feature_extraction."""

    def __init__(self, shape_per_text):
        self.shape_per_text = shape_per_text
        self.batches = []

    def feature_extraction(self, texts, model):
        self.batches.append(list(texts))
        rng = np.random.default_rng(len(self.batches))
        return rng.random((len(texts), *self.shape_per_text))


def test_vectors_are_normalised_and_batched():
    client = StubClient(shape_per_text=(8,))
    embedder = HuggingFaceEmbedder(token=None, batch_size=2, client=client)

    vectors = embedder.embed(["a", "b", "c", "d", "e"])

    assert vectors.shape == (5, 8)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert [len(b) for b in client.batches] == [2, 2, 1]


def test_token_level_output_is_mean_pooled():
    client = StubClient(shape_per_text=(5, 8))  # 5 tokens x 8 dims per text
    embedder = HuggingFaceEmbedder(token=None, client=client)

    assert embedder.embed(["a", "b"]).shape == (2, 8)


def test_wrong_number_of_vectors_is_an_error():
    class BadClient:
        def feature_extraction(self, texts, model):
            return np.ones((1, 4))

    with pytest.raises(ValueError, match="returned 1 vectors for 2 texts"):
        HuggingFaceEmbedder(token=None, client=BadClient()).embed(["a", "b"])


def test_normalise_leaves_zero_vectors_alone():
    result = normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))

    assert np.allclose(result[0], [0.6, 0.8])
    assert np.allclose(result[1], [0.0, 0.0])
