"""Integration tests using real Qwen3 embeddings."""

import os
import subprocess
import sys
from dataclasses import replace

import pytest

from src.core.contracts import TextChunk
from src.embeddings.qwen_embedder import (
    embed_texts,
    embed_query,
)
from src.vectorstore import chroma_store
from src.vectorstore.indexer import index_chunks
from src.vectorstore.retriever import retrieve


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL_TESTS") != "1",
    reason="Requires local Ollama and Qwen3 model",
)


def test_real_embedding_dimensions():
    vectors = embed_texts([
        "Sınav yönetmeliği",
        "Ders kayıt işlemleri",
    ])

    query = embed_query("Sınavlar ne zaman?")

    assert len(vectors) == 2
    assert all(len(v) == 1024 for v in vectors)
    assert len(query) == 1024


def test_real_retrieval_and_persistence(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        chroma_store,
        "settings",
        replace(
            chroma_store.settings,
            chroma_dir=tmp_path,
        ),
    )

    chunks = [
        TextChunk(
            chunk_id="exam_1",
            document_id="doc_1",
            text="Bütünleme sınavları dönem sonunda yapılır.",
            source="test.pdf",
            chunk_index=0,
            metadata={"article": "Madde 1"},
        ),
        TextChunk(
            chunk_id="registration_1",
            document_id="doc_1",
            text="Ders kayıtları akademik takvime göre yapılır.",
            source="test.pdf",
            chunk_index=1,
            metadata={"article": "Madde 2"},
        ),
    ]

    assert index_chunks(chunks) == 2
    assert index_chunks(chunks) == 2
    assert chroma_store.count_chunks() == 2

    results = retrieve(
        "Bütünleme sınavı ne zaman yapılır?",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "exam_1"

    code = """
from pathlib import Path
from dataclasses import replace
import sys

from src.vectorstore import chroma_store
from src.vectorstore.retriever import retrieve

chroma_store.settings = replace(
    chroma_store.settings,
    chroma_dir=Path(sys.argv[1])
)

assert chroma_store.count_chunks() == 2

results = retrieve(
    "Bütünleme sınavı ne zaman yapılır?",
    top_k=1
)

assert results[0].chunk.chunk_id == "exam_1"

print("Persistence verified successfully.")
"""

    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stderr
