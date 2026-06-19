"""The end-to-end RAG pipeline tying ingestion, retrieval, and generation.

``RAGPipeline`` is the single entry point used by the CLI and tests:

    pipeline = RAGPipeline()
    pipeline.ingest(["docs/"])      # load -> chunk -> embed -> store
    answer = pipeline.ask("...?")   # retrieve -> generate

The index can be saved and reloaded so ingestion happens once and questions can
be asked across many sessions.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import anthropic

from .chunking import chunk_documents
from .config import RAGConfig
from .document_loader import load_documents
from .embeddings import build_embedder
from .generator import Answer, generate_answer
from .vector_store import SearchResult, VectorStore


class RAGPipeline:
    """Orchestrates the full retrieve-and-generate flow over a document set."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        client: Optional[anthropic.Anthropic] = None,
    ) -> None:
        self.config = config or RAGConfig()
        # The client is created lazily on first use so ingestion (which needs no
        # API key) works even without ANTHROPIC_API_KEY set.
        self._client = client
        self.store: Optional[VectorStore] = None

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def ingest(self, paths: List[str]) -> int:
        """Build the searchable index from files and/or directories.

        Returns the number of chunks indexed.
        """
        documents = load_documents(paths)
        if not documents:
            raise ValueError("No supported documents found at the given paths.")

        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        embedder = build_embedder(self.config.embedder)
        self.store = VectorStore(embedder)
        self.store.add(chunks)
        return len(chunks)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist the current index to ``path``."""
        if self.store is None:
            raise RuntimeError("Nothing to save — ingest documents first.")
        self.store.save(path)

    def load(self, path: str) -> None:
        """Load a previously saved index from ``path``."""
        self.store = VectorStore.load(path)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def retrieve(self, question: str) -> List[SearchResult]:
        """Return the top-k chunks most relevant to ``question``."""
        if self.store is None:
            raise RuntimeError("No index loaded. Call ingest() or load() first.")
        return self.store.search(question, top_k=self.config.top_k)

    def ask(
        self, question: str, on_text: Optional[Callable[[str], None]] = None
    ) -> Answer:
        """Retrieve context for ``question`` and generate a grounded answer."""
        results = self.retrieve(question)
        if self._client is None:
            self._client = anthropic.Anthropic()
        return generate_answer(
            question,
            results,
            config=self.config,
            client=self._client,
            on_text=on_text,
        )
