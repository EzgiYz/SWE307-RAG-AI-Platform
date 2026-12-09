"""Tests for the command-line interface."""

import json

from unittest.mock import Mock, patch

import pytest
import requests

from main import main, build_parser

from src.core.config import settings

from tests.fixtures.mock_data import (
    mock_rag_response,
    mock_empty_response,
    mock_ingestion_result,
)


def test_parser_status():
    args = build_parser().parse_args(["status"])

    assert args.command == "status"


def test_parser_ingest():
    args = build_parser().parse_args(
        ["ingest", "sample.pdf"]
    )

    assert args.command == "ingest"
    assert args.pdf == "sample.pdf"


def test_parser_ask():
    args = build_parser().parse_args(
        ["ask", "Sample question"]
    )

    assert args.command == "ask"
    assert args.query == "Sample question"
    assert args.top_k == settings.top_k


def test_parser_custom_top_k():
    args = build_parser().parse_args(
        ["ask", "Test", "--top-k", "3"]
    )

    assert args.top_k == 3


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "abc", "1.5"],
)
def test_invalid_top_k(value):

    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            ["ask", "Test", "--top-k", value]
        )

    assert error.value.code == 2


def test_missing_command():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([])

    assert error.value.code == 2


def test_missing_question():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["ask"])

    assert error.value.code == 2


def test_ask_command(capsys):

    with patch(
        "main.ask",
        return_value=mock_rag_response("Test"),
    ) as mock_ask:

        result = main(["ask", "Test"])

    output = capsys.readouterr().out

    assert result == 0
    assert "ANSWER" in output
    assert "RETRIEVED SOURCES" in output
    assert "synthetic_test.pdf" in output
    assert "[Kaynak 1]" in output

    mock_ask.assert_called_once_with(
        "Test",
        top_k=settings.top_k,
    )


def test_ask_json_output(capsys):

    with patch(
        "main.ask",
        return_value=mock_rag_response("Test"),
    ):
        result = main(
            ["ask", "Test", "--json"]
        )

    output = capsys.readouterr().out

    data = json.loads(output)

    assert result == 0
    assert data["query"] == "Test"
    assert data["has_context"] is True
    assert len(data["sources"]) == 3


def test_ask_without_context(capsys):

    with patch(
        "main.ask",
        return_value=mock_empty_response("Test"),
    ):
        result = main(["ask", "Test"])

    output = capsys.readouterr().out

    assert result == 0
    assert "Context available: False" in output
    assert "RETRIEVED SOURCES" not in output


def test_ingest_command(capsys):

    with patch(
        "main.ingest_pdf",
        return_value=mock_ingestion_result(),
    ) as mock_ingest:

        result = main(
            ["ingest", "sample.pdf"]
        )

    output = capsys.readouterr().out

    assert result == 0
    assert "INGESTION RESULT" in output
    assert '"indexed_count": 3' in output

    mock_ingest.assert_called_once()

    assert mock_ingest.call_args.args[0].name == (
        "sample.pdf"
    )


def test_ingest_error(capsys):

    with patch(
        "main.ingest_pdf",
        side_effect=FileNotFoundError(
            "PDF unavailable"
        ),
    ):
        result = main(
            ["ingest", "missing.pdf"]
        )

    output = capsys.readouterr().err

    assert result == 1
    assert "[ERROR]" in output
    assert "PDF unavailable" in output


def test_ask_error(capsys):

    with patch(
        "main.ask",
        side_effect=RuntimeError(
            "Retrieval unavailable"
        ),
    ):
        result = main(
            ["ask", "Test"]
        )

    output = capsys.readouterr().err

    assert result == 1
    assert "Retrieval unavailable" in output


def test_chat_session(capsys):

    with (
        patch(
            "builtins.input",
            side_effect=[
                "Test question",
                "exit",
            ],
        ),
        patch(
            "main.ask",
            return_value=mock_rag_response(
                "Test question"
            ),
        ) as mock_ask,
    ):
        result = main(["chat"])

    output = capsys.readouterr().out

    assert result == 0
    assert "Session closed" in output

    mock_ask.assert_called_once_with(
        "Test question",
        top_k=settings.top_k,
    )


def test_chat_ignores_empty_input():

    with (
        patch(
            "builtins.input",
            side_effect=["", " ", "exit"],
        ),
        patch("main.ask") as mock_ask,
    ):
        result = main(["chat"])

    assert result == 0
    mock_ask.assert_not_called()


def test_chat_eof():

    with patch(
        "builtins.input",
        side_effect=EOFError,
    ):
        assert main(["chat"]) == 0


def test_chat_error_recovery(capsys):

    with (
        patch(
            "builtins.input",
            side_effect=[
                "First question",
                "Second question",
                "exit",
            ],
        ),
        patch(
            "main.ask",
            side_effect=[
                RuntimeError("Temporary failure"),
                mock_rag_response("Second question"),
            ],
        ) as mock_ask,
    ):
        result = main(["chat"])

    captured = capsys.readouterr()

    assert result == 0
    assert mock_ask.call_count == 2
    assert "Temporary failure" in captured.err
    assert "ANSWER" in captured.out


def test_status_all_models_ready(capsys):

    response = Mock()

    response.json.return_value = {
        "models": [
            {"name": settings.llm_model},
            {"name": settings.embedding_model},
        ]
    }

    with patch(
        "main.requests.get",
        return_value=response,
    ):
        result = main(["status"])

    output = capsys.readouterr().out

    assert result == 0
    assert "Ollama server reachable" in output


def test_status_missing_models(capsys):

    response = Mock()

    response.json.return_value = {
        "models": []
    }

    with patch(
        "main.requests.get",
        return_value=response,
    ):
        result = main(["status"])

    output = capsys.readouterr().out

    assert result == 1
    assert "[PENDING]" in output


def test_status_server_unavailable(capsys):

    with patch(
        "main.requests.get",
        side_effect=(
            requests.exceptions.ConnectionError(
                "Server unavailable"
            )
        ),
    ):
        result = main(["status"])

    output = capsys.readouterr().out

    assert result == 1
    assert "Ollama server unavailable" in output


def test_status_invalid_response(capsys):

    response = Mock()
    response.json.return_value = []

    with patch(
        "main.requests.get",
        return_value=response,
    ):
        result = main(["status"])

    assert result == 1


def test_keyboard_interrupt():

    with patch(
        "main.ask",
        side_effect=KeyboardInterrupt,
    ):
        result = main(
            ["ask", "Test"]
        )

    assert result == 130
