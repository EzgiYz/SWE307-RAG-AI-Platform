# Shared Data Contracts

All team members must use the shared data models defined in
`src/core/contracts.py`.

## Elif - Document Processing and UI

- convert_pdf(pdf_path: Path) -> ParsedDocument
- chunk_document(document: ParsedDocument,
  chunk_size: int = 1000,
  chunk_overlap: int = 150) -> list[TextChunk]

Files:
- src/documents/converter.py
- src/chunking/splitter.py
- app.py

The UI consumes RAGResponse and IngestionResult.

## Serra - Embedding and Vector Database

- embed_texts(texts: list[str]) -> list[list[float]]
- embed_query(query: str) -> list[float]
- index_chunks(chunks: list[TextChunk]) -> int
- retrieve(query: str, top_k: int = 5)
  -> list[RetrievedChunk]

Files:
- src/embeddings/qwen_embedder.py
- src/vectorstore/indexer.py
- src/vectorstore/retriever.py

## Ezgi - RAG and Integration

- generate_answer(prompt: str) -> str
- ingest_pdf(pdf_path: Path) -> IngestionResult
- ask(query: str, top_k: int = 5) -> RAGResponse

Files:
- src/generation/llm.py
- src/pipeline/ingest.py
- src/pipeline/rag.py

## Shared Rules

1. All text must use UTF-8.
2. Chunk IDs must be unique and deterministic.
3. Chunk text must not be empty.
4. Metadata values must be ChromaDB-compatible scalar values.
5. Preserve source and document IDs during indexing and retrieval.
6. Retrieval results use cosine distance, sorted ascending.
7. Document and query embeddings must use the same model.
8. Re-indexing must not create duplicate chunk IDs.
9. index_chunks returns the number of successfully upserted chunks.
10. Missing context must not produce invented regulation answers.
11. Page and article metadata must not be fabricated.
12. Unknown metadata fields should be omitted.
13. Module failures must not be silently ignored.
14. Shared contracts must not change without team coordination.
15. Mock data must be clearly separated from real regulation data.
