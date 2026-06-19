"""Answer generation with Claude, grounded in retrieved context.

This module owns the only LLM call in the pipeline. It builds a prompt from the
retrieved chunks, instructs Claude to answer *only* from that context and cite
the sources it used, and returns the answer alongside the chunks that informed
it.

Uses the official Anthropic SDK with Claude Opus 4.8 and adaptive thinking, so
the model decides how much to reason per question. Generation is streamed to
avoid request timeouts and to let callers display tokens as they arrive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import anthropic

from .config import RAGConfig
from .vector_store import SearchResult

# The system prompt is the guardrail that turns a general model into a
# document-grounded QA system: answer from context, admit ignorance, and cite.
SYSTEM_PROMPT = """You are a precise document question-answering assistant.

Answer the user's question using ONLY the information in the provided context \
passages. Follow these rules strictly:

1. Ground every claim in the context. Do not use outside knowledge or make \
assumptions beyond what the passages state.
2. If the context does not contain enough information to answer, say so plainly \
(e.g. "The provided documents don't contain this information.") rather than \
guessing.
3. Cite the passages you used with bracketed numbers like [1] or [2], matching \
the numbered passages in the context.
4. Be concise and direct. Lead with the answer, then supporting detail."""


@dataclass
class Answer:
    """A generated answer plus the sources retrieved to produce it."""

    text: str
    sources: List[SearchResult]


def _format_context(results: List[SearchResult]) -> str:
    """Render retrieved chunks as a numbered context block for the prompt."""
    blocks = []
    for i, result in enumerate(results, start=1):
        blocks.append(
            f"[{i}] (source: {result.chunk.source})\n{result.chunk.text}"
        )
    return "\n\n".join(blocks)


def _build_user_message(question: str, results: List[SearchResult]) -> str:
    """Assemble the user turn: context passages followed by the question."""
    context = _format_context(results)
    return (
        f"Context passages:\n\n{context}\n\n"
        f"---\n\nQuestion: {question}\n\n"
        "Answer using only the context above, citing passages by number."
    )


def generate_answer(
    question: str,
    results: List[SearchResult],
    config: Optional[RAGConfig] = None,
    client: Optional[anthropic.Anthropic] = None,
    on_text: Optional[Callable[[str], None]] = None,
) -> Answer:
    """Generate a grounded answer for ``question`` from retrieved ``results``.

    Args:
        question: The user's question.
        results: Retrieved chunks to use as context.
        config: Pipeline config (model, max_tokens). Defaults to ``RAGConfig()``.
        client: An Anthropic client. Created from the environment if omitted.
        on_text: Optional callback invoked with each streamed text delta, e.g.
            to print tokens to a terminal as they arrive.

    Returns:
        An :class:`Answer` with the full text and the sources used.
    """
    config = config or RAGConfig()
    client = client or anthropic.Anthropic()

    if not results:
        # Nothing retrieved — don't bother the model, and don't hallucinate.
        message = "The provided documents don't contain information to answer this question."
        if on_text:
            on_text(message)
        return Answer(text=message, sources=[])

    user_message = _build_user_message(question, results)

    # Stream the response: adaptive thinking can make a request long-running, and
    # streaming both sidesteps HTTP timeouts and enables live token display.
    text_parts: List[str] = []
    with client.messages.stream(
        model=config.model,
        max_tokens=config.max_tokens,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            text_parts.append(text)
            if on_text:
                on_text(text)

    return Answer(text="".join(text_parts), sources=results)
