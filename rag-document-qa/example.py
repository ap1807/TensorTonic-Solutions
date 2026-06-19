"""Minimal end-to-end example of using the RAG pipeline programmatically.

Run with:
    export ANTHROPIC_API_KEY=sk-...
    python example.py

Ingestion (load -> chunk -> embed -> store) needs no API key; only the final
``ask`` call contacts Claude.
"""

from rag import RAGConfig, RAGPipeline


def main() -> None:
    # Configure the pipeline. Defaults are sensible; shown here for clarity.
    config = RAGConfig(embedder="tfidf", top_k=4)
    pipeline = RAGPipeline(config=config)

    # 1. Ingest the bundled sample documents.
    num_chunks = pipeline.ingest(["sample_docs/"])
    print(f"Indexed {num_chunks} chunks.\n")

    # 2. Ask a question. Tokens stream to stdout as they arrive.
    question = "What are the five stages of a RAG pipeline?"
    print(f"Q: {question}\nA: ", end="", flush=True)
    answer = pipeline.ask(question, on_text=lambda t: print(t, end="", flush=True))

    # 3. Inspect the sources that grounded the answer.
    print("\n\nSources used:")
    for i, result in enumerate(answer.sources, start=1):
        print(f"  [{i}] {result.chunk.source} (score {result.score:.3f})")


if __name__ == "__main__":
    main()
