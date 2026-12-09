"""Tests for citation correction prompt construction."""

import pytest

from src.generation.prompts import (
    build_prompt,
    build_correction_prompt,
    NO_CONTEXT_ANSWER,
)

from tests.fixtures.mock_data import mock_retrieval


def test_correction_preserves_original_prompt():
    query = "How many modules does Alpha contain?"
    results = mock_retrieval(query)

    original = build_prompt(query, results)
    corrected = build_correction_prompt(query, results)

    assert corrected.startswith(original)
    assert len(corrected) > len(original)


def test_correction_contains_citation_instructions():
    results = mock_retrieval("Alpha")

    prompt = build_correction_prompt("Alpha", results)

    assert "DUZELTME TALIMATI" in prompt
    assert "[Kaynak N]" in prompt
    assert "DUZELTILMIS CEVAP:" in prompt


def test_correction_contains_abstention_instruction():
    results = mock_retrieval("Unknown")

    prompt = build_correction_prompt(
        "Unknown",
        results,
    )

    assert NO_CONTEXT_ANSWER in prompt


def test_correction_rejects_empty_context():
    with pytest.raises(ValueError):
        build_correction_prompt("Alpha", [])


def test_correction_rejects_empty_query():
    results = mock_retrieval("Alpha")

    with pytest.raises(ValueError):
        build_correction_prompt("", results)
