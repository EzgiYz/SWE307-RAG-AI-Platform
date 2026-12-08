"""Tests for ChromaDB indexing and retrieval."""

from dataclasses import replace

import pytest

from src.core.contracts import TextChunk
from src.vectorstore import chroma_store
from src.vectorstore import indexer
from src.vectorstore import retriever


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    monkeypatch.setattr(
        chroma_store,
        "settings",
        replace(
            chroma_store.settings,
            chroma_dir=tmp_path
        )
    )

    return chroma_store.get_collection()


@pytest.fixture
def chunks():
    return [
        TextChunk(
            chunk_id="chunk_1",
            document_id="doc_1",
            text="Exam regulations",
            source="test.pdf",
            chunk_index=0,
            metadata={"article": "Madde 1"},
        ),
        TextChunk(
            chunk_id="chunk_2",
            document_id="doc_1",
            text="Course registration",
            source="test.pdf",
            chunk_index=1,
            metadata={"article": "Madde 2"},
        ),
    ]


@pytest.fixture
def indexed_db(test_db, chunks, monkeypatch):
    monkeypatch.setattr(
        indexer,
        "embed_texts",
        lambda texts: [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )

    indexer.index_chunks(chunks)

    return test_db


def test_collection_creation(test_db):
    assert test_db.name == (
        chroma_store.settings.chroma_collection
    )
    assert test_db.count() == 0


def test_cosine_distance(test_db):
    assert (
        test_db.configuration["hnsw"]["space"]
        == "cosine"
    )


def test_empty_index():
    assert indexer.index_chunks([]) == 0


def test_index_chunks(indexed_db):
    assert indexed_db.count() == 2


def test_duplicate_prevention(indexed_db, chunks):
    indexer.index_chunks(chunks)

    assert indexed_db.count() == 2


def test_duplicate_input_ids(chunks):
    with pytest.raises(ValueError):
        indexer.index_chunks([chunks[0], chunks[0]])


def test_database_reopen(indexed_db):
    reopened = chroma_store.get_collection()

    assert reopened.count() == 2


def test_empty_retrieval(test_db):
    assert retriever.retrieve("Exam") == []


def test_blank_query():
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_invalid_top_k():
    with pytest.raises(ValueError):
        retriever.retrieve("Exam", top_k=0)


def test_retrieval(indexed_db, monkeypatch):
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda query: [1.0, 0.0, 0.0]
    )

    results = retriever.retrieve("Exam", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "chunk_1"
    assert results[0].distance < results[1].distance


def test_top_k_limit(indexed_db, monkeypatch):
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda query: [1.0, 0.0, 0.0]
    )

    results = retriever.retrieve("Exam", top_k=10)

    assert len(results) == 2


def test_metadata_preservation(indexed_db, monkeypatch):
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda query: [1.0, 0.0, 0.0]
    )

    result = retriever.retrieve("Exam", top_k=1)[0]

    assert result.chunk.source == "test.pdf"
    assert result.chunk.document_id == "doc_1"
    assert result.chunk.chunk_index == 0
    assert result.chunk.metadata["article"] == "Madde 1"


def test_model_mismatch(indexed_db, monkeypatch):
    monkeypatch.setattr(
        chroma_store,
        "settings",
        replace(
            chroma_store.settings,
            embedding_model="another-model",
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding model mismatch"
    ):
        chroma_store.get_collection()


def test_large_batch(test_db, monkeypatch):
    monkeypatch.setattr(
        indexer,
        "embed_texts",
        lambda texts: [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]
    )

    chunks = [
        TextChunk(
            chunk_id=f"batch_{i}",
            document_id="batch_doc",
            text=f"Sample text {i}",
            source="batch.pdf",
            chunk_index=i,
        )
        for i in range(205)
    ]

    assert indexer.index_chunks(chunks) == 205
    assert test_db.count() == 205
