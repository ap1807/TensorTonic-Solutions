"""Central configuration for the RAG pipeline.

Values can be overridden via environment variables so the same code runs in
local development and CI without edits. Only the model and chunking knobs are
worth tuning for most use cases.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# The Anthropic model used for answer generation. Claude Opus 4.8 is the most
# capable Opus-tier model; it has a 1M-token context window which is ample for
# stuffing retrieved chunks into the prompt.
DEFAULT_MODEL = os.environ.get("RAG_MODEL", "claude-opus-4-8")

# Generation caps. Answers are short, so a modest max_tokens is plenty.
DEFAULT_MAX_TOKENS = int(os.environ.get("RAG_MAX_TOKENS", "2048"))


@dataclass
class RAGConfig:
    """Tunable settings for ingestion, retrieval, and generation."""

    model: str = DEFAULT_MODEL
    max_tokens: int = DEFAULT_MAX_TOKENS

    # Chunking: characters per chunk and overlap between consecutive chunks.
    # Overlap keeps sentences that straddle a boundary retrievable from either
    # side.
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval: how many chunks to feed Claude as context per question.
    top_k: int = 4

    # Which embedding backend to use: "tfidf" (default, offline) or
    # "sentence-transformers" (semantic, requires the optional dependency).
    embedder: str = "tfidf"
