"""Test doubles so the tests run offline without a Hugging Face token."""

import re
import zlib

import numpy as np

from insight.embeddings import normalise


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        return normalise(vectors)


class FakeChatModel:
    """Records the messages it receives and returns a canned answer."""

    def __init__(self, answer: str = "The answer [1]."):
        self.answer = answer
        self.received = []

    def generate(self, messages):
        self.received.append(messages)
        return self.answer
