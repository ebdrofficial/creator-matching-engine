"""Text embedders. All return L2-normalised float32 vectors, so dot product == cosine."""

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


class FastEmbedder:
    """BGE-small (384-d) via ONNX Runtime: free, CPU-only, no PyTorch needed.

    BGE is trained asymmetrically: queries get an instruction prefix, documents don't.
    fastembed's query_embed/passage_embed handle that.
    """

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model)
        self.batch_size = batch_size
        self.dim = len(next(iter(self._model.embed(["x"]))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        vecs = self._model.passage_embed(texts, batch_size=self.batch_size)
        return _normalise(np.stack(list(vecs)))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.asarray(next(iter(self._model.query_embed(text)))))


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests: no model download."""

    def __init__(self, dim: int = 256):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return _normalise(np.stack([self._one(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._one(text))
