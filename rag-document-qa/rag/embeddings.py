"""Embedding backends that turn text into vectors for similarity search.

Two interchangeable backends implement the same ``Embedder`` interface:

* ``TfidfEmbedder`` — the default. Pure scikit-learn, no model downloads, runs
  fully offline. It must see the whole corpus (``fit``) before it can embed,
  because the vocabulary and IDF weights are learned from the corpus.
* ``SentenceTransformerEmbedder`` — optional, semantic. Produces dense
  embeddings that capture meaning rather than surface word overlap, at the cost
  of a one-time model download. ``fit`` is a no-op.

All vectors are L2-normalized so a dot product equals cosine similarity, which
keeps the vector store simple and fast.
"""

from __future__ import annotations

from typing import List, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Common interface for every embedding backend."""

    name: str

    def fit(self, texts: List[str]) -> None:
        """Learn any corpus-level statistics (no-op for stateless backends)."""

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return an (len(texts), dim) array of L2-normalized row vectors."""


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving all-zero rows untouched."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class TfidfEmbedder:
    """TF-IDF vectorizer wrapped as an embedder.

    Lightweight and deterministic. Retrieval is based on term-overlap, which is
    a strong baseline for keyword-style questions and needs no network access.
    """

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Sublinear TF dampens the effect of very frequent terms; English stop
        # words are dropped so common filler doesn't dominate similarity.
        self._vectorizer = TfidfVectorizer(
            stop_words="english", sublinear_tf=True, ngram_range=(1, 2)
        )
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        self._vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(
                "TfidfEmbedder.embed() called before fit(). Ingest documents first."
            )
        dense = self._vectorizer.transform(texts).toarray().astype(np.float32)
        return _l2_normalize(dense)


class SentenceTransformerEmbedder:
    """Dense semantic embeddings via the optional sentence-transformers lib."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "The 'sentence-transformers' backend requires the package of the "
                "same name. Install it with: pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: List[str]) -> None:
        # Pretrained model — nothing to learn from the corpus.
        return None

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return vectors.astype(np.float32)


def build_embedder(name: str) -> Embedder:
    """Factory: map a config string to a concrete embedder instance."""
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder()
    raise ValueError(
        f"Unknown embedder '{name}'. Choose 'tfidf' or 'sentence-transformers'."
    )
