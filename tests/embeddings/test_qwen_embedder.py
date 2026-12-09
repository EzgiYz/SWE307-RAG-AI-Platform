"""Unit tests for the Qwen3 embedding module."""

from unittest.mock import patch

import pytest
import requests

from src.embeddings.qwen_embedder import (
    embed_texts,
    embed_query,
)


def test_empty_text_list():
    assert embed_texts([]) == []


def test_blank_text():
    with pytest.raises(ValueError):
        embed_texts(["   "])


def test_blank_query():
    with pytest.raises(ValueError):
        embed_query("")


@patch("src.embeddings.qwen_embedder.requests.post")
def test_embedding_count(mock_post):
    mock_post.return_value.json.return_value = {
        "embeddings": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    }

    vectors = embed_texts(["First text", "Second text"])

    assert len(vectors) == 2
    assert all(len(v) == 3 for v in vectors)


@patch("src.embeddings.qwen_embedder.requests.post")
def test_embed_query(mock_post):
    mock_post.return_value.json.return_value = {
        "embeddings": [[0.1, 0.2, 0.3]]
    }

    assert embed_query("Exam regulations") == [
        0.1, 0.2, 0.3
    ]


@patch("src.embeddings.qwen_embedder.requests.post")
def test_connection_error(mock_post):
    mock_post.side_effect = requests.exceptions.ConnectionError(
        "Ollama unavailable"
    )

    with pytest.raises(RuntimeError):
        embed_texts(["Test text"])


@patch("src.embeddings.qwen_embedder.requests.post")
def test_invalid_dimensions(mock_post):
    mock_post.return_value.json.return_value = {
        "embeddings": [
            [0.1, 0.2],
            [0.3],
        ]
    }

    with pytest.raises(RuntimeError):
        embed_texts(["First", "Second"])


@patch("src.embeddings.qwen_embedder.requests.post")
def test_invalid_embedding_count(mock_post):
    mock_post.return_value.json.return_value = {
        "embeddings": [[0.1, 0.2]]
    }

    with pytest.raises(RuntimeError):
        embed_texts(["First", "Second"])


@patch("src.embeddings.qwen_embedder.requests.post")
def test_batch_processing(mock_post):
    def mock_response(url, json, timeout):
        from unittest.mock import Mock

        response = Mock()
        response.json.return_value = {
            "embeddings": [
                [0.1, 0.2, 0.3]
                for _ in json["input"]
            ]
        }
        return response

    mock_post.side_effect = mock_response

    vectors = embed_texts(
        [f"Text {i}" for i in range(35)]
    )

    assert len(vectors) == 35
    assert mock_post.call_count == 3
