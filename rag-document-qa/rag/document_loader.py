"""Load raw text from documents on disk.

Supported formats: plain text (.txt), Markdown (.md), and PDF (.pdf). Each
loaded document is returned as a ``Document`` carrying its text and the source
path, which later flows through chunking into per-chunk citations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


@dataclass
class Document:
    """A single source document and its full extracted text."""

    source: str  # path the text came from, used for citations
    text: str


def _load_pdf(path: str) -> str:
    """Extract text from a PDF, page by page.

    Imported lazily so the rest of the pipeline works even if ``pypdf`` is not
    installed and no PDFs are involved.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "Reading PDF files requires the 'pypdf' package. "
            "Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_text(path: str) -> str:
    """Read a UTF-8 text/Markdown file, tolerating stray decoding errors."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def load_document(path: str) -> Document:
    """Load a single document, dispatching on file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        text = _load_pdf(path)
    elif ext in SUPPORTED_EXTENSIONS:
        text = _load_text(path)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}' for {path}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return Document(source=path, text=text)


def load_documents(paths: List[str]) -> List[Document]:
    """Load a mix of files and directories into a flat list of documents.

    Directories are walked recursively; only files with a supported extension
    are picked up. Empty documents (e.g. an image-only PDF) are skipped with a
    note rather than failing the whole ingest.
    """
    documents: List[Document] = []
    for path in paths:
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                for name in sorted(files):
                    ext = os.path.splitext(name)[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        full = os.path.join(root, name)
                        documents.append(load_document(full))
        elif os.path.isfile(path):
            documents.append(load_document(path))
        else:
            raise FileNotFoundError(f"No such file or directory: {path}")

    non_empty = [doc for doc in documents if doc.text.strip()]
    skipped = len(documents) - len(non_empty)
    if skipped:
        print(f"[loader] Skipped {skipped} empty document(s) with no extractable text.")
    return non_empty
