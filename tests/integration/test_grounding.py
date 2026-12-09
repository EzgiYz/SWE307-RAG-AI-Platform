"""Integration tests for bounded citation validation."""

from unittest.mock import patch

import pytest

from src.generation.prompts import NO_CONTEXT_ANSWER
from src.pipeline.rag import ask, UNVERIFIED_ANSWER

from tests.fixtures.mock_data import mock_retrieval


RETRIEVAL = "src.pipeline.rag._retrieve"
GENERATION = "src.pipeline.rag.generate_answer"

VALID_ANSWER = (
    "Alpha contains three modules. [Kaynak 1]"
)


def test_valid_answer_requires_one_generation():
    results = mock_retrieval("Alpha")

    with (
        patch(RETRIEVAL, return_value=results),
        patch(
            GENERATION,
            return_value=VALID_ANSWER,
        ) as llm,
    ):
        response = ask("Alpha")

    assert response.answer == VALID_ANSWER
    assert response.has_context is True
    assert response.sources

    llm.assert_called_once()


def test_missing_citation_is_corrected():
    results = mock_retrieval("Alpha")

    with (
        patch(RETRIEVAL, return_value=results),
        patch(
            GENERATION,
            side_effect=[
                "Alpha contains three modules.",
                VALID_ANSWER,
            ],
        ) as llm,
    ):
        response = ask("Alpha")

    assert response.answer == VALID_ANSWER
    assert llm.call_count == 2

    correction_prompt = llm.call_args_list[1].args[0]

    assert "DUZELTME TALIMATI" in correction_prompt


@pytest.mark.parametrize(
    "invalid_answer",
    [
        "An answer without citations.",
        "An answer [Kaynak 99]",
        "An answer [Kaynak 0]",
        "An answer [Kaynak -1]",
        "An answer [Kaynak 01]",
        "An answer [Kaynak A]",
        "[Kaynak 1]",
    ],
)
def test_invalid_answers_use_bounded_fallback(
    invalid_answer,
):
    results = mock_retrieval("Alpha")

    with (
        patch(RETRIEVAL, return_value=results),
        patch(
            GENERATION,
            return_value=invalid_answer,
        ) as llm,
    ):
        response = ask("Alpha")

    assert response.answer == UNVERIFIED_ANSWER
    assert response.has_context is True
    assert response.sources

    assert llm.call_count == 2


def test_invalid_citation_corrected_on_retry():
    results = mock_retrieval("Alpha")

    with (
        patch(RETRIEVAL, return_value=results),
        patch(
            GENERATION,
            side_effect=[
                "Alpha contains three modules. [Kaynak 99]",
                VALID_ANSWER,
            ],
        ) as llm,
    ):
        response = ask("Alpha")

    assert response.answer == VALID_ANSWER
    assert llm.call_count == 2


def test_model_abstention_does_not_trigger_retry():
    with (
        patch(
            RETRIEVAL,
            return_value=mock_retrieval("Unknown"),
        ),
        patch(
            GENERATION,
            return_value=NO_CONTEXT_ANSWER,
        ) as llm,
    ):
        response = ask("Unknown")

    assert response.answer == NO_CONTEXT_ANSWER

    llm.assert_called_once()


def test_correction_can_abstain():
    with (
        patch(
            RETRIEVAL,
            return_value=mock_retrieval("Unknown"),
        ),
        patch(
            GENERATION,
            side_effect=[
                "Unsupported answer.",
                NO_CONTEXT_ANSWER,
            ],
        ) as llm,
    ):
        response = ask("Unknown")

    assert response.answer == NO_CONTEXT_ANSWER
    assert llm.call_count == 2


def test_empty_retrieval_skips_generation():
    with (
        patch(RETRIEVAL, return_value=[]),
        patch(GENERATION) as llm,
    ):
        response = ask("Unknown")

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.has_context is False
    assert response.sources == []

    llm.assert_not_called()


def test_citations_use_actual_prepared_source_count():
    results = mock_retrieval("Alpha")

    with (
        patch(RETRIEVAL, return_value=results),
        patch(
            GENERATION,
            return_value="Answer [Kaynak 2]",
        ) as llm,
    ):
        response = ask("Alpha", top_k=1)

    assert response.answer == UNVERIFIED_ANSWER
    assert len(response.sources) == 1
    assert llm.call_count == 2


def test_source_order_remains_consistent():
    results = mock_retrieval("Alpha")

    unordered = list(reversed(results))

    with (
        patch(RETRIEVAL, return_value=unordered),
        patch(
            GENERATION,
            return_value=VALID_ANSWER,
        ),
    ):
        response = ask("Alpha")

    expected = sorted(
        results,
        key=lambda result: result.distance,
    )

    assert [
        source.chunk_id
        for source in response.sources
    ] == [
        result.chunk.chunk_id
        for result in expected
    ]


def test_structural_validation_is_not_semantic_validation():
    unsupported_answer = (
        "Alpha contains 500 modules. [Kaynak 1]"
    )

    with (
        patch(
            RETRIEVAL,
            return_value=mock_retrieval("Alpha"),
        ),
        patch(
            GENERATION,
            return_value=unsupported_answer,
        ) as llm,
    ):
        response = ask("Alpha")

    # A structurally valid citation is not proof
    # that the factual claim is supported.
    assert response.answer == unsupported_answer

    llm.assert_called_once()
