"""Tests for the embedder + vector store retrieval behavior."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunking import Chunk
from rag.embeddings import TfidfEmbedder
from rag.vector_store import VectorStore


def _store_with_chunks():
    chunks = [
        Chunk(text="Cats are small domesticated felines.", source="animals.txt", index=0),
        Chunk(text="Python is a popular programming language.", source="code.txt", index=1),
        Chunk(text="Dogs are loyal domesticated canines.", source="animals.txt", index=2),
    ]
    store = VectorStore(TfidfEmbedder())
    store.add(chunks)
    return store


def test_retrieval_ranks_relevant_chunk_first():
    store = _store_with_chunks()
    results = store.search("Tell me about domesticated dogs", top_k=2)
    assert len(results) == 2
    # The dog chunk should be the top hit for a dog query.
    assert "Dogs" in results[0].chunk.text
    # Scores are sorted descending.
    assert results[0].score >= results[1].score


def test_top_k_is_clamped_to_corpus_size():
    store = _store_with_chunks()
    results = store.search("programming", top_k=10)
    assert len(results) == 3  # only three chunks exist


def test_search_on_empty_store_raises():
    store = VectorStore(TfidfEmbedder())
    try:
        store.search("anything")
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_save_and_load_roundtrip(tmp_path):
    store = _store_with_chunks()
    path = os.path.join(tmp_path, "index.pkl")
    store.save(path)

    loaded = VectorStore.load(path)
    assert len(loaded) == 3
    results = loaded.search("programming language", top_k=1)
    assert "Python" in results[0].chunk.text
