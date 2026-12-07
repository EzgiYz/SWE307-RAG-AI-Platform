"""Tests for the Ollama generation layer."""

from unittest.mock import Mock, patch

import pytest
import requests

from src.core.config import settings
from src.generation.llm import generate_answer, LLMError


PATCH_TARGET = "src.generation.llm.requests.post"


def test_successful_generation():
    mock_response = Mock()
    mock_response.json.return_value = {
        "response": "  Sample generated answer.  ",
        "done": True,
    }

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ) as mock_post:

        answer = generate_answer("Sample question")

        assert answer == "Sample generated answer."

        mock_post.assert_called_once()

        assert mock_post.call_args.args[0] == (
            f"{settings.ollama_base_url.rstrip('/')}"
            "/api/generate"
        )

        payload = mock_post.call_args.kwargs["json"]

        assert payload["model"] == settings.llm_model
        assert payload["prompt"] == "Sample question"
        assert payload["stream"] is False

        assert (
            mock_post.call_args.kwargs["timeout"]
            == settings.request_timeout
        )


@pytest.mark.parametrize(
    "prompt",
    ["", " ", "\n", None, 123],
)
def test_invalid_prompt(prompt):
    with patch(PATCH_TARGET) as mock_post:

        with pytest.raises(ValueError):
            generate_answer(prompt)

        mock_post.assert_not_called()


def test_connection_error():
    with patch(
        PATCH_TARGET,
        side_effect=requests.exceptions.ConnectionError,
    ):
        with pytest.raises(
            LLMError,
            match="Cannot connect",
        ):
            generate_answer("Test question")


def test_timeout():
    with patch(
        PATCH_TARGET,
        side_effect=requests.exceptions.Timeout,
    ):
        with pytest.raises(
            LLMError,
            match="timed out",
        ):
            generate_answer("Test question")


def test_model_not_found():
    mock_response = Mock()
    mock_response.status_code = 404

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError(
            "Not Found",
            response=mock_response,
        )
    )

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ):
        with pytest.raises(
            LLMError,
            match="was not found",
        ):
            generate_answer("Test question")


def test_server_error():
    mock_response = Mock()
    mock_response.status_code = 500

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError(
            "Internal Server Error",
            response=mock_response,
        )
    )

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ):
        with pytest.raises(
            LLMError,
            match="HTTP error",
        ):
            generate_answer("Test question")


def test_invalid_json():
    mock_response = Mock()
    mock_response.json.side_effect = ValueError(
        "Invalid JSON"
    )

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ):
        with pytest.raises(
            LLMError,
            match="invalid JSON",
        ):
            generate_answer("Test question")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"response": ""},
        {"response": "   "},
        {"response": None},
        {"response": 123},
    ],
)
def test_invalid_answer(payload):
    mock_response = Mock()
    mock_response.json.return_value = payload

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ):
        with pytest.raises(
            LLMError,
            match="empty or invalid answer",
        ):
            generate_answer("Test question")


def test_invalid_response_format():
    mock_response = Mock()
    mock_response.json.return_value = []

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ):
        with pytest.raises(
            LLMError,
            match="invalid response format",
        ):
            generate_answer("Test question")


def test_ollama_error_payload():
    mock_response = Mock()
    mock_response.json.return_value = {
        "error": "Model execution failed"
    }

    with patch(
        PATCH_TARGET,
        return_value=mock_response,
    ):
        with pytest.raises(
            LLMError,
            match="Model execution failed",
        ):
            generate_answer("Test question")
