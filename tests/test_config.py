"""Tests for central application settings."""

import pytest

from src.core.config import Settings, settings


def test_data_directories():
    assert settings.raw_data_dir.is_dir()
    assert settings.processed_data_dir.is_dir()
    assert settings.chroma_dir.is_dir()


def test_model_configuration():
    assert settings.llm_model
    assert settings.embedding_model
    assert settings.ollama_base_url.startswith(
        ("http://", "https://")
    )


def test_chunk_configuration():
    assert settings.chunk_size > 0
    assert 0 <= settings.chunk_overlap < settings.chunk_size


def test_top_k_configuration():
    assert settings.top_k > 0


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        Settings(chunk_size=0)


def test_invalid_chunk_overlap():
    with pytest.raises(ValueError):
        Settings(
            chunk_size=100,
            chunk_overlap=100,
        )


def test_invalid_top_k():
    with pytest.raises(ValueError):
        Settings(top_k=0)
