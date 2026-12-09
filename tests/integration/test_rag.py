"""Tests for RAG orchestration."""

from unittest.mock import patch

import pytest

from src.core.contracts import (
    RAGResponse,
    SourceReference,
)

from src.generation.llm import LLMError
from src.generation.prompts import NO_CONTEXT_ANSWER

from src.pipeline.rag import ask, RAGError

from tests.fixtures.mock_data import mock_retrieval


RETRIEVAL_TARGET = "src.pipeline.rag._retrieve"
GENERATION_TARGET = "src.pipeline.rag.generate_answer"


def test_successful_rag_response():
    query = "How many modules does Alpha contain?"

    results = mock_retrieval(query)

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ) as mock_search,
        patch(
            GENERATION_TARGET,
            return_value="Alpha contains three modules. [Kaynak 1]",
        ) as mock_llm,
    ):
        response = ask(query)

    assert isinstance(response, RAGResponse)
    assert response.query == query

    assert response.answer == (
        "Alpha contains three modules. [Kaynak 1]"
    )

    assert response.has_context is True
    assert len(response.sources) == 3

    mock_search.assert_called_once_with(query, 5)
    mock_llm.assert_called_once()


def test_prompt_contains_retrieved_context():
    results = mock_retrieval("Alpha")

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ) as mock_llm,
    ):
        ask("Alpha")

    prompt = mock_llm.call_args.args[0]

    assert "Alpha" in prompt
    assert results[0].chunk.text in prompt
    assert "[Kaynak 1]" in prompt


def test_source_reference_contract():
    results = mock_retrieval("Test")

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ),
    ):
        response = ask("Test")

    assert all(
        isinstance(source, SourceReference)
        for source in response.sources
    )

    for source, item in zip(
        response.sources,
        results,
    ):
        assert source.chunk_id == item.chunk.chunk_id
        assert source.source == item.chunk.source
        assert source.excerpt == item.chunk.text
        assert source.distance == item.distance


def test_missing_context_skips_llm():
    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=[],
        ),
        patch(GENERATION_TARGET) as mock_llm,
    ):
        response = ask("Unknown question")

    assert response.has_context is False
    assert response.sources == []
    assert response.answer == NO_CONTEXT_ANSWER

    mock_llm.assert_not_called()


def test_empty_chunks_skip_llm():
    results = mock_retrieval("Test")

    for item in results:
        item.chunk.text = "   "

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(GENERATION_TARGET) as mock_llm,
    ):
        response = ask("Test")

    assert response.has_context is False
    assert response.sources == []

    mock_llm.assert_not_called()


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_invalid_query(query):
    with patch(RETRIEVAL_TARGET) as mock_search:

        with pytest.raises(ValueError):
            ask(query)

        mock_search.assert_not_called()


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True, "5"],
)
def test_invalid_top_k(top_k):
    with patch(RETRIEVAL_TARGET) as mock_search:

        with pytest.raises(ValueError):
            ask("Test", top_k=top_k)

        mock_search.assert_not_called()


def test_top_k_limits_sources():
    results = mock_retrieval("Test")

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ) as mock_search,
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ),
    ):
        response = ask("Test", top_k=2)

    assert len(response.sources) == 2

    mock_search.assert_called_once_with("Test", 2)


def test_duplicate_sources_removed():
    results = mock_retrieval("Test")
    results.append(results[0])

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ),
    ):
        response = ask("Test")

    ids = [
        source.chunk_id
        for source in response.sources
    ]

    assert len(ids) == 3
    assert len(ids) == len(set(ids))


def test_sources_sorted_by_distance():
    results = mock_retrieval("Test")
    results.reverse()

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ),
    ):
        response = ask("Test")

    distances = [
        source.distance
        for source in response.sources
    ]

    assert distances == sorted(distances)


def test_metadata_preserved():
    results = mock_retrieval("Test")

    results[0].chunk.metadata["page"] = 8

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ),
    ):
        response = ask("Test")

    assert response.sources[0].article == "TEST A"
    assert response.sources[0].page == 8


def test_missing_metadata_not_fabricated():
    results = mock_retrieval("Test")

    results[0].chunk.metadata = {}

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(
            GENERATION_TARGET,
            return_value="Test answer [Kaynak 1]",
        ),
    ):
        response = ask("Test")

    assert response.sources[0].article is None
    assert response.sources[0].page is None


def test_retrieval_error():
    with (
        patch(
            RETRIEVAL_TARGET,
            side_effect=RuntimeError(
                "Database unavailable"
            ),
        ),
        patch(GENERATION_TARGET) as mock_llm,
    ):
        with pytest.raises(
            RAGError,
            match="Document retrieval failed",
        ):
            ask("Test")

        mock_llm.assert_not_called()


def test_llm_error():
    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=mock_retrieval("Test"),
        ),
        patch(
            GENERATION_TARGET,
            side_effect=LLMError("Ollama unavailable"),
        ),
    ):
        with pytest.raises(
            RAGError,
            match="Answer generation failed",
        ):
            ask("Test")


def test_elapsed_time():
    with patch(
        RETRIEVAL_TARGET,
        return_value=[],
    ):
        response = ask("Test")

    assert response.elapsed_seconds >= 0


def test_query_whitespace_removed():
    with patch(
        RETRIEVAL_TARGET,
        return_value=[],
    ) as mock_search:
        response = ask("  Test question  ")

    assert response.query == "Test question"

    mock_search.assert_called_once_with(
        "Test question",
        5,
    )


def test_invalid_retrieval_result():
    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=["invalid result"],
        ),
        patch(GENERATION_TARGET) as mock_llm,
    ):
        with pytest.raises(
            RAGError,
            match="Invalid retrieval result",
        ):
            ask("Test")

        mock_llm.assert_not_called()


@pytest.mark.parametrize(
    "distance",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_distance(distance):
    results = mock_retrieval("Test")
    results[0].distance = distance

    with (
        patch(
            RETRIEVAL_TARGET,
            return_value=results,
        ),
        patch(GENERATION_TARGET) as mock_llm,
    ):
        with pytest.raises(
            RAGError,
            match="Invalid retrieval distance",
        ):
            ask("Test")

        mock_llm.assert_not_called()
