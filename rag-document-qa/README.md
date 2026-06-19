# RAG Document Question & Answer System

A small, self-contained Retrieval-Augmented Generation (RAG) system that answers
questions about your own documents. It retrieves the most relevant passages from
a document collection and has **Claude** generate an answer grounded in — and
citing — those passages, instead of relying on the model's parametric memory.

## How it works

```
documents ──► load ──► chunk ──► embed ──► vector store
                                                │
question ──────────────────────────► embed ──► retrieve top-k
                                                │
                              retrieved passages + question
                                                │
                                                ▼
                                       Claude (grounded answer + citations)
```

Five stages, each in its own module under `rag/`:

| Stage | Module | What it does |
|-------|--------|--------------|
| Load | `document_loader.py` | Reads `.txt`, `.md`, and `.pdf` files (recursively from directories). |
| Chunk | `chunking.py` | Splits documents into overlapping, paragraph-aligned passages. |
| Embed | `embeddings.py` | Turns text into vectors. Default **TF-IDF** (offline); optional **sentence-transformers** (semantic). |
| Store / Retrieve | `vector_store.py` | In-memory cosine-similarity search; the index persists to disk. |
| Generate | `generator.py` | Calls Claude Opus 4.8 with the retrieved context and a grounding system prompt. |

`pipeline.py` wires them together behind a single `RAGPipeline` class.

## Why these choices

- **Grounded generation.** The system prompt instructs Claude to answer *only*
  from the retrieved passages, to say so when the documents don't contain the
  answer, and to cite passages by number — the core of what makes RAG reliable.
- **Offline by default.** The TF-IDF backend needs no model download and no
  network, so you can build and query an index with just the question-answering
  call hitting the API. Swap in semantic embeddings with one flag when you want
  paraphrase-level matching.
- **Adaptive thinking + streaming.** Generation uses Claude Opus 4.8 with
  adaptive thinking (the model decides how much to reason per question) and
  streams the response to avoid request timeouts and show tokens live.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...      # needed only for answering, not ingestion
```

For semantic embeddings, also `pip install sentence-transformers`.

## Usage

### Command line

```bash
# 1. Build an index from the bundled sample documents (no API key needed)
python cli.py ingest sample_docs/ --index index.pkl

# 2. Ask a one-off question
python cli.py ask "What are the five stages of a RAG pipeline?" --index index.pkl

# 3. Or start an interactive session
python cli.py chat --index index.pkl
```

Index your own documents by pointing `ingest` at files or folders:

```bash
python cli.py ingest ./my_docs report.pdf notes.md --index my_index.pkl
python cli.py ingest ./my_docs --embedder sentence-transformers --index my_index.pkl
```

Useful flags: `--top-k N` (passages to retrieve), `--chunk-size N`,
`--model <id>`, `--no-sources`.

### Web UI (localhost)

A small Flask app serves a browser interface for asking questions:

```bash
export ANTHROPIC_API_KEY=sk-...      # needed for the answer step
python server.py                     # → http://127.0.0.1:5000
```

On startup it indexes a documents directory (the bundled `sample_docs/`, or set
`RAG_DOCS`). Ingestion and retrieval run without an API key; a missing key is
reported in the UI rather than crashing the server. Configure with the
`RAG_DOCS`, `RAG_EMBEDDER`, `RAG_HOST`, and `RAG_PORT` environment variables.

### Programmatically

```python
from rag import RAGPipeline, RAGConfig

pipeline = RAGPipeline(config=RAGConfig(top_k=4))
pipeline.ingest(["sample_docs/"])

answer = pipeline.ask("What is cosine similarity?")
print(answer.text)
for src in answer.sources:
    print(src.chunk.source, src.score)
```

See `example.py` for a runnable version.

## Tests

The retrieval and chunking logic is covered by unit tests that run without an
API key:

```bash
python -m pytest tests/ -q
```

## Project layout

```
rag-document-qa/
├── rag/
│   ├── config.py            # tunable settings (model, chunking, top-k)
│   ├── document_loader.py   # load txt / md / pdf
│   ├── chunking.py          # overlapping paragraph-aware chunker
│   ├── embeddings.py        # TF-IDF and sentence-transformers backends
│   ├── vector_store.py      # cosine-similarity store + persistence
│   ├── generator.py         # Claude call: grounded, cited answers
│   └── pipeline.py          # end-to-end RAGPipeline
├── cli.py                   # ingest / ask / chat commands
├── server.py                # Flask web UI (run on localhost)
├── templates/index.html     # web UI page
├── example.py               # programmatic usage example
├── sample_docs/             # example documents to index
├── tests/                   # unit tests (no API key required)
└── requirements.txt
```
