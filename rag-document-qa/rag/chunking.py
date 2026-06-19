"""Split documents into overlapping chunks for retrieval.

Chunking matters a lot for RAG quality: chunks that are too large dilute the
relevance signal and waste context tokens; chunks that are too small lose the
surrounding context needed to answer. We use a paragraph-aware splitter that
packs paragraphs up to ``chunk_size`` characters and carries a small overlap
between consecutive chunks so ideas spanning a boundary stay retrievable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from .document_loader import Document


@dataclass
class Chunk:
    """A retrievable unit of text plus where it came from."""

    text: str
    source: str  # originating document path
    index: int  # position of this chunk within its document


def _split_paragraphs(text: str) -> List[str]:
    """Break text on blank lines, collapsing internal whitespace runs."""
    paragraphs = re.split(r"\n\s*\n", text)
    return [re.sub(r"\s+", " ", p).strip() for p in paragraphs if p.strip()]


def _hard_split(paragraph: str, chunk_size: int) -> List[str]:
    """Split a single oversized paragraph into <= chunk_size pieces.

    A paragraph longer than ``chunk_size`` (e.g. a wall-of-text PDF page) can't
    be packed whole, so we cut it on word boundaries.
    """
    words = paragraph.split(" ")
    pieces: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > chunk_size and current:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_document(
    document: Document, chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Chunk]:
    """Chunk one document into overlapping, paragraph-aligned pieces."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    # Normalize paragraphs, breaking any that exceed the chunk size up front so
    # the packing loop only ever deals with sub-chunk-size units.
    units: List[str] = []
    for paragraph in _split_paragraphs(document.text):
        if len(paragraph) > chunk_size:
            units.extend(_hard_split(paragraph, chunk_size))
        else:
            units.append(paragraph)

    chunks: List[Chunk] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) > chunk_size and current:
            chunks.append(current)
            # Start the next chunk with the tail of the current one so context
            # straddling the boundary is preserved.
            tail = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
        else:
            current = candidate
    if current.strip():
        chunks.append(current)

    return [
        Chunk(text=text, source=document.source, index=i)
        for i, text in enumerate(chunks)
    ]


def chunk_documents(
    documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Chunk]:
    """Chunk a list of documents into a single flat list of chunks."""
    all_chunks: List[Chunk] = []
    for document in documents:
        all_chunks.extend(chunk_document(document, chunk_size, chunk_overlap))
    return all_chunks
