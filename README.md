# SWE307 - RAG AI Platform

Sakarya University - Software Engineering
Big Data Project 4

A Retrieval-Augmented Generation (RAG) platform
for Sakarya University academic regulations.

## Team

| Member | Module | Branch |
|---|---|---|
| Ezgi | RAG, LLM and Integration | feat/rag-core |
| Serra | Embedding and VectorDB | feat/vector-search |
| Elif | Document Processing and UI | feat/document-app |

## Technologies

- Python 3.12
- Docling
- LangChain
- Qwen3 Embedding
- ChromaDB
- Ollama
- Llama 3.2
- Streamlit
- Pytest

## Architecture

Ingestion pipeline:

PDF -> Docling -> Markdown -> LangChain Chunking
-> Qwen3 Embedding -> ChromaDB

Query pipeline:

User Query -> Qwen3 Embedding -> ChromaDB Retrieval
-> Context -> Llama 3.2 -> Response

## Development

See the following files before starting:

- docs/setup.md
- docs/architecture.md
- docs/contracts.md
- docs/team/

## Git Workflow

- main: stable demo-ready version
- develop: integration branch
- feat/rag-core: Ezgi
- feat/vector-search: Serra
- feat/document-app: Elif

All feature branches must originate from develop.

Open pull requests targeting develop.
Do not push directly to main or develop.

Modify only the files assigned to your module.

Shared configuration and contracts must not be
changed without team coordination.

## Testing

Run shared tests:

    python -m pytest -v

## Current Status

- Project structure: ready
- Shared contracts: ready
- Mock fixtures: ready
- Shared tests: passing
- ChromaDB smoke test: passing
- Docling installation: pending
- Ollama and models: pending
- Production modules: under development

Synthetic fixtures are for testing only.
They are not official university regulations.
