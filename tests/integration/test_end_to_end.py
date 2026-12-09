"""Cross-module integration tests with isolated ChromaDB."""

from pathlib import Path
from unittest.mock import Mock, patch

import json

import chromadb
import pytest
import requests

from main import main

from src.core.contracts import (
    TextChunk,
    RetrievedChunk,
)

from src.pipeline.ingest import ingest_pdf
from src.pipeline.rag import ask, RAGError
from src.generation.prompts import NO_CONTEXT_ANSWER

from tests.fixtures.mock_data import (
    mock_document,
    mock_chunks,
)


@pytest.fixture
def test_database(tmp_path):
    """Create an isolated vector database."""

    client = chromadb.PersistentClient(
        path=str(tmp_path / "chroma")
    )

    collection = client.get_or_create_collection(
        name="integration_test",
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
    )

    yield collection

    client.delete_collection(
        name="integration_test"
    )


@pytest.fixture
def synthetic_pdf(tmp_path):
    """Header-only file for mocked PDF conversion."""

    path = tmp_path / "synthetic_test.pdf"

    path.write_bytes(
        b"%PDF-1.4\nSynthetic document\n%%EOF\n"
    )

    return path


def create_indexer(collection):
    """Index synthetic chunks into real ChromaDB."""

    def index_chunks(chunks):

        vectors = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]

        collection.upsert(
            ids=[
                chunk.chunk_id
                for chunk in chunks
            ],
            documents=[
                chunk.text
                for chunk in chunks
            ],
            embeddings=vectors[:len(chunks)],
            metadatas=[
                {
                    **chunk.metadata,
                    "document_id": chunk.document_id,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )

        return len(chunks)

    return index_chunks


def create_retriever(collection):
    """Query real ChromaDB with synthetic embeddings."""

    def retrieve(query, top_k):

        count = collection.count()

        if count == 0:
            return []

        result = collection.query(
            query_embeddings=[
                [1.0, 0.0, 0.0]
            ],
            n_results=min(top_k, count),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        retrieved = []

        for index, chunk_id in enumerate(
            result["ids"][0]
        ):
            metadata = dict(
                result["metadatas"][0][index]
            )

            chunk = TextChunk(
                chunk_id=chunk_id,
                document_id=metadata.pop(
                    "document_id"
                ),
                source=metadata.pop("source"),
                chunk_index=metadata.pop(
                    "chunk_index"
                ),
                text=result["documents"][0][index],
                metadata=metadata,
            )

            retrieved.append(
                RetrievedChunk(
                    chunk=chunk,
                    distance=result[
                        "distances"
                    ][0][index],
                )
            )

        return retrieved

    return retrieve


def ingest_synthetic_document(
    pdf_path,
    collection,
):
    """Use real ingestion orchestration."""

    with (
        patch(
            "src.pipeline.ingest._convert_pdf",
            return_value=mock_document(),
        ),
        patch(
            "src.pipeline.ingest._chunk_document",
            return_value=mock_chunks(),
        ),
        patch(
            "src.pipeline.ingest._index_chunks",
            side_effect=create_indexer(
                collection
            ),
        ),
    ):
        return ingest_pdf(pdf_path)


def mock_ollama_response():
    response = Mock()

    response.json.return_value = {
        "response": (
            "[MOCK] Alpha programı üç modülden "
            "oluşmaktadır. [Kaynak 1]"
        ),
        "done": True,
    }

    return response


def test_ingestion_to_real_vector_database(
    synthetic_pdf,
    test_database,
):
    result = ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    assert result.chunk_count == 3
    assert result.indexed_count == 3
    assert test_database.count() == 3


def test_repeated_ingestion_no_duplicates(
    synthetic_pdf,
    test_database,
):
    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    assert test_database.count() == 3


def test_full_ingestion_to_answer(
    synthetic_pdf,
    test_database,
):
    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    query = (
        "Alpha programı kaç modülden oluşur?"
    )

    with (
        patch(
            "src.pipeline.rag._retrieve",
            side_effect=create_retriever(
                test_database
            ),
        ),
        patch(
            "src.generation.llm.requests.post",
            return_value=mock_ollama_response(),
        ) as mock_http,
    ):
        response = ask(query, top_k=2)

    assert response.has_context is True
    assert len(response.sources) == 2

    assert (
        response.sources[0].chunk_id
        == "mock_chunk_000"
    )

    assert response.sources[0].article == "TEST A"
    assert response.sources[0].page is None

    assert "üç modülden" in response.answer

    payload = mock_http.call_args.kwargs["json"]

    assert query in payload["prompt"]
    assert "mock_chunk_000" in payload["prompt"]
    assert "three modules" in payload["prompt"]


def test_source_order_matches_prompt(
    synthetic_pdf,
    test_database,
):
    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    with (
        patch(
            "src.pipeline.rag._retrieve",
            side_effect=create_retriever(
                test_database
            ),
        ),
        patch(
            "src.generation.llm.requests.post",
            return_value=mock_ollama_response(),
        ) as mock_http,
    ):
        response = ask("Alpha", top_k=3)

    prompt = mock_http.call_args.kwargs[
        "json"
    ]["prompt"]

    positions = [
        prompt.index(source.chunk_id)
        for source in response.sources
    ]

    assert positions == sorted(positions)

    distances = [
        source.distance
        for source in response.sources
    ]

    assert distances == sorted(distances)


def test_empty_database_skips_generation(
    test_database,
):
    with (
        patch(
            "src.pipeline.rag._retrieve",
            side_effect=create_retriever(
                test_database
            ),
        ),
        patch(
            "src.generation.llm.requests.post",
        ) as mock_http,
    ):
        response = ask("Unknown question")

    assert response.has_context is False
    assert response.sources == []
    assert response.answer == NO_CONTEXT_ANSWER

    mock_http.assert_not_called()


def test_real_llm_connector_failure(
    synthetic_pdf,
    test_database,
):
    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    with (
        patch(
            "src.pipeline.rag._retrieve",
            side_effect=create_retriever(
                test_database
            ),
        ),
        patch(
            "src.generation.llm.requests.post",
            side_effect=(
                requests.exceptions.ConnectionError(
                    "Ollama unavailable"
                )
            ),
        ),
    ):
        with pytest.raises(
            RAGError,
            match="Cannot connect to Ollama",
        ):
            ask("Alpha")


def test_full_pipeline_cli_json(
    synthetic_pdf,
    test_database,
    capsys,
):
    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    with (
        patch(
            "src.pipeline.rag._retrieve",
            side_effect=create_retriever(
                test_database
            ),
        ),
        patch(
            "src.generation.llm.requests.post",
            return_value=mock_ollama_response(),
        ),
    ):
        code = main([
            "ask",
            "Alpha programı",
            "--top-k",
            "2",
            "--json",
        ])

    output = capsys.readouterr().out
    data = json.loads(output)

    assert code == 0
    assert data["has_context"] is True
    assert len(data["sources"]) == 2

    assert (
        data["sources"][0]["chunk_id"]
        == "mock_chunk_000"
    )


def test_full_pipeline_cli_service_error(
    synthetic_pdf,
    test_database,
    capsys,
):
    ingest_synthetic_document(
        synthetic_pdf,
        test_database,
    )

    with (
        patch(
            "src.pipeline.rag._retrieve",
            side_effect=create_retriever(
                test_database
            ),
        ),
        patch(
            "src.generation.llm.requests.post",
            side_effect=(
                requests.exceptions.Timeout(
                    "Request timed out"
                )
            ),
        ),
    ):
        code = main([
            "ask",
            "Alpha programı",
        ])

    output = capsys.readouterr().err

    assert code == 1
    assert "timed out" in output
