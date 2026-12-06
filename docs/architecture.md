# System Architecture

## Document Ingestion

1. Elif converts PDF files to ParsedDocument.
2. Elif splits documents into TextChunk objects.
3. Serra generates chunk embeddings using Qwen3.
4. Serra stores chunks and embeddings in ChromaDB.
5. Ezgi coordinates the process through ingest_pdf().

## Question Answering

1. Elif receives the query through Streamlit.
2. Ezgi calls the RAG pipeline.
3. Serra embeds the query using Qwen3.
4. Serra retrieves relevant chunks from ChromaDB.
5. Ezgi prepares the context and prompt.
6. Llama 3.2 generates a grounded answer.
7. Ezgi returns a RAGResponse.
8. Elif displays the answer and source references.

## File Ownership

### Ezgi

- src/core/
- src/generation/
- src/pipeline/
- tests/integration/
- tests/fixtures/
- tests/test_config.py
- tests/test_contracts.py
- main.py
- requirements.txt
- pytest.ini
- .github/
- Shared configuration files

### Serra

- src/embeddings/
- src/vectorstore/
- tests/embeddings/
- tests/vectorstore/

### Elif

- src/documents/
- src/chunking/
- tests/documents/
- tests/chunking/
- tests/ui/
- data/raw/
- app.py

## Integration Rules

All modules must follow docs/contracts.md.

Module-specific changes stay inside their assigned
directories.

Local configuration must use environment variables.

Generated databases, virtual environments, model
weights and private environment files must not be
committed.

Mock data must not be inserted into the production
collection.

Changes to shared contracts require team agreement.
