# Ezgi - RAG Architecture and Integration

Branch: feat/rag-core

## Tasks

- Prepare the shared repository and architecture.
- Maintain shared contracts and configuration.
- Install and configure Ollama.
- Integrate Llama 3.2.
- Implement prompt and context preparation.
- Implement generate_answer().
- Implement ingest_pdf().
- Implement ask().
- Handle missing context and service errors.
- Integrate document and vector database modules.
- Implement end-to-end tests.
- Coordinate pull requests and merges.
- Prepare the working system for the live demo.

## Owned Files

- src/core/
- src/generation/
- src/pipeline/
- tests/integration/
- tests/fixtures/
- main.py
- Shared configuration files

## Development

Use mock_retrieval() to develop without waiting
for Serra's retrieval module.

Use mock_document() and mock_chunks() when
testing pipeline orchestration.

## Completion Criteria

The pipeline must retrieve relevant regulation
content and generate a grounded answer using
Llama 3.2 with source references.
