"""A small, self-contained Retrieval-Augmented Generation (RAG) system.

Pipeline: load documents -> chunk -> embed -> store -> retrieve -> generate an
answer with Claude that is grounded in the retrieved passages and cites them.

The public surface is intentionally tiny; most users only need ``RAGPipeline``
and ``RAGConfig``.
"""

from .config import RAGConfig
from .generator import Answer
from .pipeline import RAGPipeline
from .vector_store import SearchResult

__all__ = ["RAGPipeline", "RAGConfig", "Answer", "SearchResult"]
