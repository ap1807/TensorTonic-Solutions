"""Command-line interface for the RAG Document Q&A system.

Subcommands
-----------
    ingest   Build a searchable index from files/directories and save it.
    ask      Ask a single question against a saved index.
    chat     Interactive Q&A loop against a saved index.

Examples
--------
    # Build an index from the bundled sample documents
    python cli.py ingest sample_docs/ --index index.pkl

    # Ask a one-off question
    python cli.py ask "What is retrieval-augmented generation?" --index index.pkl

    # Start an interactive session
    python cli.py chat --index index.pkl

Set ANTHROPIC_API_KEY in your environment before running ``ask`` or ``chat``.
Ingestion needs no API key.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

from rag import RAGConfig, RAGPipeline
from rag.generator import Answer

DEFAULT_INDEX = "index.pkl"


def _config_from_args(args: argparse.Namespace) -> RAGConfig:
    """Build a RAGConfig, overriding defaults only for provided flags."""
    config = RAGConfig()
    if getattr(args, "embedder", None):
        config.embedder = args.embedder
    if getattr(args, "top_k", None):
        config.top_k = args.top_k
    if getattr(args, "chunk_size", None):
        config.chunk_size = args.chunk_size
    if getattr(args, "model", None):
        config.model = args.model
    return config


def _print_sources(answer: Answer) -> None:
    """Print the retrieved sources and their similarity scores."""
    if not answer.sources:
        return
    print("\n\nSources:")
    for i, result in enumerate(answer.sources, start=1):
        snippet = result.chunk.text.replace("\n", " ")
        if len(snippet) > 100:
            snippet = snippet[:100] + "..."
        print(f"  [{i}] {result.chunk.source} (score {result.score:.3f})")
        print(f"      {snippet}")


def cmd_ingest(args: argparse.Namespace) -> int:
    """Handle the `ingest` subcommand."""
    config = _config_from_args(args)
    pipeline = RAGPipeline(config=config)
    print(f"Ingesting from: {', '.join(args.paths)}")
    num_chunks = pipeline.ingest(args.paths)
    pipeline.save(args.index)
    print(
        f"Indexed {num_chunks} chunk(s) using the '{config.embedder}' embedder.\n"
        f"Saved index to: {args.index}"
    )
    return 0


def _load_pipeline(args: argparse.Namespace) -> RAGPipeline:
    """Load a saved index into a pipeline, or exit with a helpful error."""
    if not os.path.exists(args.index):
        print(
            f"Index '{args.index}' not found. Build one first with:\n"
            f"    python cli.py ingest <paths> --index {args.index}",
            file=sys.stderr,
        )
        sys.exit(1)
    config = _config_from_args(args)
    pipeline = RAGPipeline(config=config)
    pipeline.load(args.index)
    return pipeline


def cmd_ask(args: argparse.Namespace) -> int:
    """Handle the `ask` subcommand."""
    pipeline = _load_pipeline(args)
    print(f"Q: {args.question}\n")
    print("A: ", end="", flush=True)
    # Stream tokens to the terminal as they arrive.
    answer = pipeline.ask(args.question, on_text=lambda t: print(t, end="", flush=True))
    if not args.no_sources:
        _print_sources(answer)
    print()
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """Handle the `chat` subcommand — an interactive loop."""
    pipeline = _load_pipeline(args)
    print("RAG chat. Ask questions about your documents. Type 'exit' or Ctrl-D to quit.\n")
    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        print("\nA: ", end="", flush=True)
        answer = pipeline.ask(question, on_text=lambda t: print(t, end="", flush=True))
        if not args.no_sources:
            _print_sources(answer)
        print("\n")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse CLI."""
    parser = argparse.ArgumentParser(
        description="RAG Document Question & Answer system powered by Claude.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Shared flags for commands that read/write an index.
    def add_index_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--index", default=DEFAULT_INDEX, help="Path to the index file."
        )

    def add_retrieval_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--top-k", type=int, help="Number of chunks to retrieve.")
        p.add_argument("--model", help="Claude model ID for generation.")
        p.add_argument(
            "--no-sources", action="store_true", help="Hide retrieved sources."
        )

    p_ingest = sub.add_parser("ingest", help="Build and save an index.")
    p_ingest.add_argument("paths", nargs="+", help="Files or directories to index.")
    add_index_arg(p_ingest)
    p_ingest.add_argument(
        "--embedder",
        choices=["tfidf", "sentence-transformers"],
        help="Embedding backend (default: tfidf).",
    )
    p_ingest.add_argument("--chunk-size", type=int, help="Characters per chunk.")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a single question.")
    p_ask.add_argument("question", help="The question to answer.")
    add_index_arg(p_ask)
    add_retrieval_args(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Interactive question loop.")
    add_index_arg(p_chat)
    add_retrieval_args(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
