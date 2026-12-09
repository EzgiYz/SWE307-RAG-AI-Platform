"""Tests for structural answer and citation validation."""

import pytest

from src.generation.prompts import NO_CONTEXT_ANSWER
from src.generation.validation import validate_answer


@pytest.mark.parametrize(
    "answer",
    [
        "The program contains three modules. [Kaynak 1]",
        "Program üç modülden oluşmaktadır. [Kaynak 2]",
        "Birinci bilgi. [Kaynak 1]\nİkinci bilgi. [Kaynak 3]",
        "Açıklama [Kaynak 1] [Kaynak 2]",
    ],
)
def test_valid_citations(answer):
    result = validate_answer(answer, 3)

    assert result.is_valid
    assert result.reason == "citation_structure_valid"


def test_paraphrased_answer_is_structurally_accepted():
    result = validate_answer(
        "Programın modül sayısı üçtür. [Kaynak 1]",
        3,
    )

    assert result.is_valid
    assert result.cited_sources == (1,)


def test_multiple_citations_preserve_order():
    result = validate_answer(
        "Bilgi [Kaynak 3] [Kaynak 1] [Kaynak 3]",
        3,
    )

    assert result.is_valid
    assert result.cited_sources == (3, 1)


@pytest.mark.parametrize(
    "number",
    ["4", "99", "100000000000000000000"],
)
def test_out_of_range_citations(number):
    result = validate_answer(
        f"Test answer [Kaynak {number}]",
        3,
    )

    assert not result.is_valid
    assert result.reason == "citation_out_of_range"


@pytest.mark.parametrize(
    "citation",
    [
        "[Kaynak 0]",
        "[Kaynak -1]",
        "[Kaynak 01]",
        "[Kaynak A]",
        "[Kaynak 1",
        "[Kaynak]",
        "[kaynak 1]",
    ],
)
def test_malformed_citations(citation):
    result = validate_answer(
        f"Test answer {citation}",
        3,
    )

    assert not result.is_valid
    assert result.reason == "malformed_citation"


def test_valid_and_invalid_citations_together():
    result = validate_answer(
        "Test [Kaynak 1] [Kaynak 99]",
        3,
    )

    assert not result.is_valid


def test_missing_citation():
    result = validate_answer(
        "An answer without source references.",
        3,
    )

    assert not result.is_valid
    assert result.reason == "missing_citation"


@pytest.mark.parametrize("answer", ["", "  ", None, 123])
def test_invalid_answer(answer):
    result = validate_answer(answer, 3)

    assert not result.is_valid
    assert result.reason == "empty_or_invalid_answer"


def test_citation_without_answer():
    result = validate_answer("[Kaynak 1]", 3)

    assert not result.is_valid
    assert result.reason == "missing_answer_content"


def test_empty_source_list():
    result = validate_answer(
        "Test answer [Kaynak 1]",
        0,
    )

    assert not result.is_valid
    assert result.reason == "no_available_sources"


@pytest.mark.parametrize("source_count", [0, 3])
def test_model_abstention(source_count):
    result = validate_answer(
        NO_CONTEXT_ANSWER,
        source_count,
    )

    assert result.is_valid
    assert result.reason == "model_abstention"


@pytest.mark.parametrize(
    "source_count",
    [-1, True, 1.5, "3", None],
)
def test_invalid_source_count(source_count):
    with pytest.raises(ValueError):
        validate_answer("Test", source_count)


def test_validation_does_not_claim_factual_accuracy():
    result = validate_answer(
        "An unsupported factual claim. [Kaynak 1]",
        3,
    )

    assert result.is_valid
    assert result.reason == "citation_structure_valid"
