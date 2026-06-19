# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation, or RAG, is a technique that combines a
pretrained large language model with an external knowledge source. Instead of
relying solely on the parameters learned during training, a RAG system first
retrieves relevant documents from a knowledge base and then conditions the
language model's generation on those documents.

## Why RAG?

Large language models have two well-known limitations. First, their knowledge is
frozen at training time, so they cannot answer questions about events or data
that appeared afterward. Second, they can hallucinate — producing fluent but
factually incorrect statements. RAG addresses both problems by grounding the
model's answer in retrieved source text, which can be updated independently of
the model and which provides verifiable citations.

## The RAG Pipeline

A typical RAG pipeline has five stages:

1. **Loading.** Source documents are read from files, databases, or web pages.
2. **Chunking.** Documents are split into smaller passages so that retrieval can
   pinpoint the most relevant span rather than returning an entire document.
3. **Embedding.** Each chunk is converted into a numeric vector that captures its
   meaning, and the vectors are stored in a vector index.
4. **Retrieval.** At query time, the question is embedded and the most similar
   chunks are fetched using a similarity metric such as cosine similarity.
5. **Generation.** The retrieved chunks are inserted into the model's prompt as
   context, and the model produces an answer grounded in that context.

## Chunking Strategies

Chunk size is an important tuning parameter. Chunks that are too large dilute the
relevance signal and waste context tokens, while chunks that are too small lose
the surrounding context needed to answer a question. A common approach is to use
overlapping chunks, where consecutive chunks share a small amount of text so that
information spanning a boundary remains retrievable from either side.
