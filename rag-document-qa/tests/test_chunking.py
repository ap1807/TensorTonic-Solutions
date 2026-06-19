"""Tests for the document chunking logic."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunking import chunk_document, chunk_documents
from rag.document_loader import Document


def test_short_document_is_single_chunk():
    doc = Document(source="a.txt", text="One short paragraph.")
    chunks = chunk_document(doc, chunk_size=1000, chunk_overlap=100)
    assert len(chunks) == 1
    assert chunks[0].text == "One short paragraph."
    assert chunks[0].source == "a.txt"
    assert chunks[0].index == 0


def test_long_document_is_split():
    # Five paragraphs of ~300 chars each, chunk_size 500 -> multiple chunks.
    paragraphs = ["word " * 60 for _ in range(5)]
    doc = Document(source="b.txt", text="\n\n".join(paragraphs))
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1
    # Chunk indices are contiguous starting at 0.
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # Each chunk stays within a reasonable bound of the configured size.
    for chunk in chunks:
        assert len(chunk.text) <= 500 + 50 + 100  # size + overlap + slack


def test_oversized_paragraph_is_hard_split():
    # A single paragraph far larger than chunk_size must still be broken up.
    giant = "token " * 1000  # ~6000 chars, no blank lines
    doc = Document(source="c.txt", text=giant)
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 500 + 100  # size + slack


def test_overlap_must_be_smaller_than_size():
    doc = Document(source="d.txt", text="text")
    try:
        chunk_document(doc, chunk_size=100, chunk_overlap=100)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_chunk_documents_flattens():
    docs = [
        Document(source="a.txt", text="alpha"),
        Document(source="b.txt", text="beta"),
    ]
    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=100)
    assert len(chunks) == 2
    assert {c.source for c in chunks} == {"a.txt", "b.txt"}
