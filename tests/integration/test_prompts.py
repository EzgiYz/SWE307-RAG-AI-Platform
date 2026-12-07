"""Tests for prompt construction."""

import json

import pytest

from src.generation.prompts import (
    build_context,
    build_prompt,
    NO_CONTEXT_ANSWER,
)

from tests.fixtures.mock_data import mock_retrieval


def test_context_contains_all_chunks():
    results = mock_retrieval("Sample question")
    context = json.loads(build_context(results))

    assert len(context) == len(results)

    for item, source in zip(results, context):
        assert source["chunk_id"] == item.chunk.chunk_id
        assert source["text"] == item.chunk.text
        assert source["source"] == item.chunk.source


def test_source_numbering():
    results = mock_retrieval("Sample question")
    context = json.loads(build_context(results))

    assert context[0]["reference"] == "Kaynak 1"
    assert context[1]["reference"] == "Kaynak 2"
    assert context[2]["reference"] == "Kaynak 3"


def test_article_metadata_preserved():
    results = mock_retrieval("Test")
    context = json.loads(build_context(results))

    assert context[0]["article"] == "TEST A"


def test_page_metadata_preserved():
    results = mock_retrieval("Test")
    results[0].chunk.metadata["page"] = 7

    context = json.loads(build_context(results))

    assert context[0]["page"] == 7


def test_missing_metadata_not_fabricated():
    results = mock_retrieval("Test")

    for item in results:
        item.chunk.metadata = {}

    context = json.loads(build_context(results))

    for source in context:
        assert "article" not in source
        assert "page" not in source


def test_duplicate_chunks_removed():
    results = mock_retrieval("Test")
    results.append(results[0])

    context = json.loads(build_context(results))

    assert len(context) == 3


def test_empty_chunk_skipped():
    results = mock_retrieval("Test")
    results[0].chunk.text = "   "

    context = json.loads(build_context(results))

    assert len(context) == 2
    assert context[0]["reference"] == "Kaynak 1"


def test_empty_context():
    assert build_context([]) == ""


def test_prompt_contains_question():
    question = "Devam zorunluluğu nedir?"

    prompt = build_prompt(
        question,
        mock_retrieval(question),
    )

    assert question in prompt


def test_prompt_contains_context():
    results = mock_retrieval("Test")
    prompt = build_prompt("Test", results)

    for item in results:
        assert item.chunk.text in prompt


def test_turkish_characters_preserved():
    results = mock_retrieval("Test")

    results[0].chunk.text = (
        "Öğrenci, eğitim-öğretim sürecinde "
        "başarı koşullarını sağlamalıdır."
    )

    context = build_context(results)

    assert "Öğrenci" in context
    assert "eğitim-öğretim" in context


def test_grounding_instructions():
    prompt = build_prompt(
        "Test",
        mock_retrieval("Test"),
    )

    assert "uydurma" in prompt
    assert "Yalnızca" in prompt
    assert "[Kaynak 1]" in prompt


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_invalid_query(query):
    with pytest.raises(ValueError):
        build_prompt(
            query,
            mock_retrieval("Test"),
        )


def test_prompt_without_context():
    with pytest.raises(ValueError):
        build_prompt("Test", [])


def test_no_context_answer():
    assert NO_CONTEXT_ANSWER
    assert "yeterli bilgi bulunamadı" in NO_CONTEXT_ANSWER
