# Serra - Embedding and Vector Database

Branch: feat/vector-search

## Tasks

- Install and verify Qwen3 Embedding.
- Implement embed_texts().
- Implement embed_query().
- Implement batch embedding.
- Configure persistent ChromaDB.
- Configure cosine distance.
- Implement index_chunks().
- Preserve chunk IDs, documents and metadata.
- Prevent duplicate records.
- Implement retrieve().
- Return results ordered by ascending distance.
- Handle empty collections and invalid queries.
- Test embedding and database operations.
- Support integration with the RAG pipeline.

## Owned Files

- src/embeddings/
- src/vectorstore/
- tests/embeddings/
- tests/vectorstore/

## Development

Use mock_chunks() from tests/fixtures/mock_data.py.

Use temporary databases for tests.

Use the same embedding model for documents
and user queries.

## Completion Criteria

The retrieval function must return relevant
RetrievedChunk objects with source metadata
and cosine distances.
