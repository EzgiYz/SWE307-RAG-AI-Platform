"""Synthetic test fixtures for independent development."""

from pathlib import Path

from src.core.contracts import (
    ParsedDocument,
    TextChunk,
    RetrievedChunk,
    SourceReference,
    RAGResponse,
    IngestionResult,
)


FIXTURES_DIR = Path(__file__).resolve().parent


def mock_document() -> ParsedDocument:
    return ParsedDocument(
        document_id="mock_document_001",
        source="synthetic_test.pdf",
        markdown=(
            FIXTURES_DIR / "sample_document.md"
        ).read_text(encoding="utf-8"),
        metadata={
            "is_mock": True,
            "language": "en",
        },
    )


def mock_chunks() -> list[TextChunk]:
    texts = [
        (
            "The fictional Alpha program contains three modules. "
            "Students complete a sample project."
        ),
        (
            "The fictional Beta program uses weekly exercises. "
            "Projects are evaluated by a fictional committee."
        ),
        (
            "The fictional Gamma program requires "
            "a written application."
        ),
    ]

    articles = ["TEST A", "TEST B", "TEST C"]

    return [
        TextChunk(
            chunk_id=f"mock_chunk_{index:03d}",
            document_id="mock_document_001",
            text=text,
            source="synthetic_test.pdf",
            chunk_index=index,
            metadata={
                "article": articles[index],
                "is_mock": True,
            },
        )
        for index, text in enumerate(texts)
    ]


def mock_retrieval(
    query: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:

    chunks = mock_chunks()

    return [
        RetrievedChunk(
            chunk=chunk,
            distance=0.1 + index * 0.15,
        )
        for index, chunk in enumerate(chunks[:top_k])
    ]


def mock_rag_response(
    query: str,
    top_k: int = 5,
) -> RAGResponse:

    retrieved = mock_retrieval(query, top_k)

    sources = [
        SourceReference(
            chunk_id=item.chunk.chunk_id,
            source=item.chunk.source,
            excerpt=item.chunk.text,
            distance=item.distance,
            article=str(
                item.chunk.metadata.get("article", "")
            ),
        )
        for item in retrieved
    ]

    return RAGResponse(
        query=query,
        answer=(
            "[MOCK RESPONSE] This is a synthetic "
            "answer for user interface testing."
        ),
        sources=sources,
        has_context=bool(sources),
        elapsed_seconds=0.05,
    )


def mock_empty_response(query: str) -> RAGResponse:

    return RAGResponse(
        query=query,
        answer="No relevant context was found.",
        sources=[],
        has_context=False,
        elapsed_seconds=0.01,
    )


def mock_ingestion_result() -> IngestionResult:

    return IngestionResult(
        document_id="mock_document_001",
        source="synthetic_test.pdf",
        chunk_count=3,
        indexed_count=3,
        elapsed_seconds=0.1,
    )
