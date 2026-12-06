"""Tests for shared contracts and mock fixtures."""

from src.core.contracts import (
    ParsedDocument,
    TextChunk,
    RetrievedChunk,
    RAGResponse,
    IngestionResult,
)

from tests.fixtures.mock_data import (
    mock_document,
    mock_chunks,
    mock_retrieval,
    mock_rag_response,
    mock_empty_response,
    mock_ingestion_result,
)


def test_parsed_document():
    document = mock_document()

    assert isinstance(document, ParsedDocument)
    assert document.document_id
    assert document.markdown
    assert document.metadata["is_mock"] is True


def test_text_chunks():
    chunks = mock_chunks()

    assert len(chunks) == 3
    assert all(isinstance(c, TextChunk) for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_unique_chunk_ids():
    chunks = mock_chunks()
    ids = [chunk.chunk_id for chunk in chunks]

    assert len(ids) == len(set(ids))


def test_deterministic_chunk_ids():
    first = [c.chunk_id for c in mock_chunks()]
    second = [c.chunk_id for c in mock_chunks()]

    assert first == second


def test_document_id_consistency():
    document = mock_document()

    assert all(
        chunk.document_id == document.document_id
        for chunk in mock_chunks()
    )


def test_metadata_types():
    for chunk in mock_chunks():
        for value in chunk.metadata.values():
            assert isinstance(
                value,
                (str, int, float, bool),
            )


def test_retrieval_contract():
    results = mock_retrieval("Alpha program", top_k=2)

    assert len(results) == 2
    assert all(
        isinstance(result, RetrievedChunk)
        for result in results
    )


def test_retrieval_distance_order():
    results = mock_retrieval("Test query")
    distances = [result.distance for result in results]

    assert distances == sorted(distances)


def test_rag_response():
    response = mock_rag_response("Test question")

    assert isinstance(response, RAGResponse)
    assert response.answer
    assert response.has_context
    assert len(response.sources) == 3


def test_empty_context_response():
    response = mock_empty_response("Unknown question")

    assert response.has_context is False
    assert response.sources == []
    assert response.answer


def test_ingestion_result():
    result = mock_ingestion_result()

    assert isinstance(result, IngestionResult)
    assert result.chunk_count == 3
    assert result.indexed_count == 3
