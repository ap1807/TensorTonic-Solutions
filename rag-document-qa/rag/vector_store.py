"""An in-memory vector store with cosine-similarity search and persistence.

Keeping the store in process (a numpy matrix of chunk vectors) is enough for
the document volumes a single-machine RAG demo handles, and it makes the
retrieval math transparent: because vectors are L2-normalized upstream, cosine
similarity is just a matrix-vector dot product.

The whole store — including the fitted embedder — is pickled to disk so an
index built once can be queried many times without re-ingesting.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder


@dataclass
class SearchResult:
    """A retrieved chunk paired with its similarity score to the query."""

    chunk: Chunk
    score: float


class VectorStore:
    """Holds chunks, their vectors, and the embedder that produced them."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: List[Chunk] = []
        # Shape: (num_chunks, embedding_dim). Empty until chunks are added.
        self._matrix: np.ndarray | None = None

    def add(self, chunks: List[Chunk]) -> None:
        """Embed and store a batch of chunks.

        The embedder is (re)fit on the full chunk set so corpus-dependent
        backends like TF-IDF compute correct vocabulary and IDF weights.
        """
        if not chunks:
            return
        self.chunks = list(chunks)
        texts = [chunk.text for chunk in self.chunks]
        self.embedder.fit(texts)
        self._matrix = self.embedder.embed(texts)

    def search(self, query: str, top_k: int = 4) -> List[SearchResult]:
        """Return the ``top_k`` chunks most similar to ``query``."""
        if self._matrix is None or not self.chunks:
            raise RuntimeError("Vector store is empty. Add documents before searching.")

        query_vec = self.embedder.embed([query])[0]
        # Normalized vectors -> dot product is cosine similarity.
        scores = self._matrix @ query_vec

        k = min(top_k, len(self.chunks))
        # argpartition finds the top-k cheaply, then we sort just those k.
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [
            SearchResult(chunk=self.chunks[i], score=float(scores[i]))
            for i in top_idx
        ]

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Pickle the store (chunks + matrix + embedder) to ``path``."""
        with open(path, "wb") as handle:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "matrix": self._matrix,
                    "embedder": self.embedder,
                },
                handle,
            )

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        """Rebuild a store previously written with :meth:`save`."""
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        store = cls(embedder=data["embedder"])
        store.chunks = data["chunks"]
        store._matrix = data["matrix"]
        return store
