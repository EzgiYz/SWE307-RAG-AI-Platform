# SWE307 - RAG AI Platform

Sakarya University — Department of Software Engineering

Big Data Project 4

## Overview

A locally running Retrieval-Augmented Generation (RAG)
platform designed to answer questions about Sakarya
University academic regulations.

The system processes PDF documents, generates vector
embeddings, retrieves relevant passages, and produces
context-based answers using Llama 3.2.

The application provides both a command-line interface
and a Streamlit web interface.

## Team and Responsibilities

| Member | Responsibilities | Branch |
|---|---|---|
| Ezgi | Project coordination, RAG orchestration, LLM integration, ingestion pipeline, CLI and integration testing | feat/rag-core |
| Serra | Qwen3 embeddings, ChromaDB, indexing and semantic retrieval | feat/vector-search |
| Elif | Docling PDF conversion, LangChain chunking and Streamlit interface | feat/document-app |

## System Architecture

### Document Ingestion

```mermaid
flowchart LR
    A[PDF Document] --> B[Docling]
    B --> C[Markdown]
    C --> D[LangChain Chunking]
    D --> E[Qwen3 Embedding]
    E --> F[ChromaDB]
```

### Question Answering

```mermaid
flowchart LR
    A[User Question] --> B[Qwen3 Embedding]
    B --> C[ChromaDB Retrieval]
    C --> D[Context Builder]
    D --> E[Llama 3.2]
    E --> F[Answer and Sources]
    F --> G[CLI or Streamlit]
```

## Technology Stack

| Technology | Validated Version |
|---|---|
| Python | 3.12.3 |
| Docling | 2.157.0 |
| LangChain | 1.5.2 |
| LangChain Text Splitters | 1.2.0 |
| ChromaDB | 1.5.9 |
| Ollama Python SDK | 0.6.5 |
| Llama | llama3.2:3b |
| Qwen3 Embedding | qwen3-embedding:0.6b |
| Streamlit | 1.68.0 |
| PyTorch | 2.15.0+cpu |
| Pytest | 9.2.0 |

## Features

- Local document processing and AI inference
- PDF-to-Markdown conversion
- Heading-aware document chunking
- Deterministic document and chunk identifiers
- Qwen3 document and query embeddings
- Persistent ChromaDB vector storage
- Cosine-distance semantic retrieval
- Duplicate prevention through upsert operations
- Context-based answer generation
- Source excerpts and available metadata
- Command-line and web interfaces
- Configurable PDF ingestion restrictions
- Automated unit and integration tests

## Quick Start

For complete installation instructions, see
[Development Environment Setup](docs/setup.md).

### Environment

```bash
source .venv/bin/activate
test -f .env || cp .env.example .env
```

### Required Models

```bash
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Ensure the Ollama server is running.

### System Status

```bash
python main.py status
```

### Document Ingestion

Place the regulation PDF inside data/raw.

```bash
python main.py ingest data/raw/sau_egitim_ogretim_yonetmeligi.pdf
```

### Command-Line Interface

```bash
python main.py ask "Mezuniyet için minimum GNO kaç olmalıdır?"
```

```bash
python main.py ask "AA harf notunun katsayısı kaçtır?" --top-k 5 --json
```

Interactive mode:

```bash
python main.py chat
```

### Streamlit Interface

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://localhost:8501 in your browser.

PDF uploads are disabled by default.

To enable PDF ingestion in the local demonstration:

```bash
ENABLE_PDF_INGESTION=true python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Only enable uploads in a trusted local environment.

## Configuration

| Variable | Default |
|---|---|
| OLLAMA_BASE_URL | http://localhost:11434 |
| LLM_MODEL | llama3.2:3b |
| EMBEDDING_MODEL | qwen3-embedding:0.6b |
| CHROMA_COLLECTION | sau_regulations |
| CHUNK_SIZE | 1000 |
| CHUNK_OVERLAP | 150 |
| TOP_K | 5 |
| ENABLE_PDF_INGESTION | false |
| PDF_MAX_PAGES | 200 |

The application uses a maximum PDF file size of 100 MiB.

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

Include real embedding model integration tests:

```bash
RUN_REAL_MODEL_TESTS=1 python -m pytest -q
```

Real model tests require a running Ollama server and
the required local models.

Check dependency compatibility:

```bash
python -m pip check
```

## Integration Validation

During local team integration:

- 247 automated tests passed.
- No automated test failures were observed.
- Real PDF conversion and vector indexing were validated.
- Persistent ChromaDB storage was validated.
- Repeated indexing of the same document was tested.
- Real Qwen3 and Llama 3.2 operations were tested.
- Streamlit was connected to the real RAG backend.

Validation was performed on Ubuntu 24.04 under WSL2
using an NVIDIA RTX 3050 GPU with 6 GB VRAM.

## Known Limitations

This platform is an academic RAG prototype, not an
official university information system.

- Llama 3.2 may generate inaccurate or incomplete answers.
- Retrieved passages may contain irrelevant information.
- Similar numerical values and regulatory exceptions
  can cause incorrect answers.
- Generated citations are not independently verified.
- Page and article metadata may be unavailable.
- Prompt instructions do not guarantee protection
  against all prompt injection attempts.
- Passing automated tests does not guarantee factual
  accuracy of generated answers.

Users should verify important academic decisions against
the original official regulation documents.

Synthetic test fixtures are not official regulations.

## Data Management

Raw documents, generated data, local vector databases,
environment files and downloaded models should remain
outside version control.

If the chunking algorithm or embedding model changes,
rebuild the document index in a clean collection.

Back up existing data before rebuilding an index.

## Git Workflow

- main: stable demonstration version
- develop: integration branch
- feat/rag-core: Ezgi
- feat/vector-search: Serra
- feat/document-app: Elif

Feature changes are integrated through pull requests.

Do not push directly to main or develop.

Shared contracts must not be changed without team
coordination.

## Additional Documentation

- [Environment Setup](docs/setup.md)
- [System Architecture](docs/architecture.md)
- [Shared Contracts](docs/contracts.md)
- [Team Responsibilities](docs/team/)

## Answer and Citation Validation

The RAG pipeline validates explicit citation syntax and
source-number boundaries. Invalid citations trigger at most
one correction attempt.

Answers without citations are preserved with an explicit
verification warning instead of fabricated source references.

The validation mechanism does not establish factual correctness
or eliminate hallucinations.

Validation results:

- 209 RAG Core automated tests passed.
- 304 combined automated tests passed with the evaluated
  vector search and document application revisions.
- 95 indexed regulation chunks.
- 1024-dimensional embeddings.

See [Grounding Evaluation](docs/grounding-evaluation.md)
for the experimental comparison and known limitations.
