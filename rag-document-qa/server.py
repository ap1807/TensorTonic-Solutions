"""A minimal Flask web UI for the RAG Document Q&A system.

Serves a single-page interface where you type a question and get a Claude-
generated answer grounded in the indexed documents, along with the retrieved
source passages.

Run it:
    export ANTHROPIC_API_KEY=sk-...        # needed for answer generation
    python server.py                        # serves http://127.0.0.1:5000

On startup the server builds an index from a documents directory (the bundled
``sample_docs/`` by default, or ``$RAG_DOCS``). Ingestion and retrieval work
without an API key; only the answer step calls Claude, and a missing key is
reported clearly in the response rather than crashing the server.
"""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from rag import RAGConfig, RAGPipeline

app = Flask(__name__)

# Where to read documents from, and which embedder to use, on startup.
DOCS_PATH = os.environ.get("RAG_DOCS", "sample_docs")
EMBEDDER = os.environ.get("RAG_EMBEDDER", "tfidf")

# Built once at startup and reused for every request.
pipeline = RAGPipeline(config=RAGConfig(embedder=EMBEDDER))


def _build_index() -> None:
    """Ingest the configured documents into the shared pipeline."""
    count = pipeline.ingest([DOCS_PATH])
    print(f"[server] Indexed {count} chunk(s) from '{DOCS_PATH}'.")


@app.route("/")
def index():
    """Serve the single-page UI."""
    return render_template("index.html", docs_path=DOCS_PATH)


@app.route("/ask", methods=["POST"])
def ask():
    """Answer a question and return the answer plus its sources as JSON."""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    # Retrieval always works (no API key required) — surface it even if
    # generation later fails so the user still sees the relevant passages.
    results = pipeline.retrieve(question)
    sources = [
        {
            "n": i,
            "source": r.chunk.source,
            "score": round(r.score, 3),
            "text": r.chunk.text,
        }
        for i, r in enumerate(results, start=1)
    ]

    try:
        answer = pipeline.ask(question)
        return jsonify({"answer": answer.text, "sources": sources})
    except Exception as exc:  # noqa: BLE001 - report any generation failure to the UI
        # Most common cause here is a missing/invalid ANTHROPIC_API_KEY.
        return jsonify(
            {
                "error": f"Answer generation failed: {exc}",
                "sources": sources,
            }
        )


if __name__ == "__main__":
    _build_index()
    host = os.environ.get("RAG_HOST", "127.0.0.1")
    port = int(os.environ.get("RAG_PORT", "5000"))
    print(f"[server] Open http://{host}:{port} in your browser.")
    app.run(host=host, port=port, debug=False)
