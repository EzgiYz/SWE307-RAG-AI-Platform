"""Exercise the question form using synthetic RAG responses."""

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src.core import config
from src.core.contracts import RAGResponse, SourceReference


APP_PATH = Path(__file__).resolve().parents[2] / "app.py"
QUESTION = "Deneme belgesinde hangi koşullar var?"
TEST_ANSWER = "Bu yanıt yalnızca arayüz testi için hazırlanmıştır."


@pytest.fixture
def backend(monkeypatch):
    module = ModuleType("src.pipeline.rag")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def submit_question(app, question):
    app.text_input[0].set_value(question)
    return app.button[0].click().run()


def test_answer_and_citations_survive_reruns(backend, monkeypatch):
    monkeypatch.setenv("ENABLE_PDF_INGESTION", "true")
    table_excerpt = (
        "| Belge | Süre |\n"
        "| --- | --- |\n"
        "| Başvuru formu | 5 gün |"
    )
    html_excerpt = "<strong>İkinci deneme alıntısı.</strong>"
    sources = [
        SourceReference("c", "test-c.pdf", table_excerpt, 0.3, "12", 7),
        SourceReference("a", "test-a.pdf", html_excerpt, 0.1, page=4),
        SourceReference("d", "test-d.pdf", "Üçüncü deneme alıntısı.", 0.4, article="3"),
        SourceReference("b", "test-b.pdf", "Dördüncü deneme alıntısı.", 0.2, article=" "),
    ]
    answer = f"{TEST_ANSWER} [Kaynak 1] [Kaynak 3]"
    backend.ask = Mock(return_value=RAGResponse(QUESTION, answer, sources, True))
    app = AppTest.from_file(str(APP_PATH)).run()
    app.text_input[0].set_value(QUESTION).run()
    backend.ask.assert_not_called()
    assert not app.warning

    submit_question(app, f"  {QUESTION}  ")

    backend.ask.assert_called_once_with(QUESTION, top_k=config.settings.top_k)
    assert not app.exception
    assert not app.error
    assert app.text[0].value == f"Submitted question: {QUESTION}"
    assert answer in [element.value for element in app.markdown]
    accuracy_warning = (
        "AI-generated answers may contain errors. "
        "Verify important information against official university regulations."
    )
    assert [warning.value for warning in app.warning] == [accuracy_warning]
    assert [heading.value for heading in app.subheader] == ["Answer", "Retrieved Sources"]
    assert [caption.value for caption in app.caption] == [
        "Retrieved sources provide context for the answer. "
        "They do not independently verify the factual accuracy of AI-generated answers.",
    ]
    expanders = app.main.expander
    assert [expander.label for expander in expanders] == [
        "Source 1",
        "Source 2",
        "Source 3",
        "Source 4",
    ]
    assert [expander.text[0].value for expander in expanders] == [
        "test-c.pdf · Article 12 · Page 7",
        "test-a.pdf · Page 4",
        "test-d.pdf · Article 3",
        "test-b.pdf",
    ]
    excerpts = [expander.markdown[0] for expander in expanders]
    assert [excerpt.value for excerpt in excerpts] == [
        table_excerpt,
        html_excerpt,
        "Üçüncü deneme alıntısı.",
        "Dördüncü deneme alıntısı.",
    ]
    assert all(not excerpt.proto.allow_html for excerpt in excerpts)

    app.run()
    app.file_uploader[0].upload("test.pdf", b"%PDF-1.7\ntest", "application/pdf").run()

    backend.ask.assert_called_once()
    assert answer in [element.value for element in app.markdown]
    assert [warning.value for warning in app.warning] == [accuracy_warning]
    first_source = app.main.expander[0]
    assert first_source.label == "Source 1"
    assert first_source.text[0].value == "test-c.pdf · Article 12 · Page 7"
    assert first_source.markdown[0].value == table_excerpt


def test_editing_question_keeps_the_previous_submitted_question_with_its_answer(
    backend, monkeypatch
):
    monkeypatch.delenv("ENABLE_PDF_INGESTION", raising=False)
    monkeypatch.setattr(config, "settings", replace(config.settings, top_k=3))
    edited_question = "Başvuru belgeleri nelerdir?"
    second_answer = "İkinci deneme yanıtı."
    sources = [SourceReference("a", "test.pdf", "Deneme alıntısı.", 0.1)]
    backend.ask = Mock(
        side_effect=[
            RAGResponse("Backend tarafından düzenlenen soru", TEST_ANSWER, sources, True),
            RAGResponse(edited_question, second_answer, sources, True),
        ]
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    submit_question(app, QUESTION)

    app.text_input[0].set_value(edited_question)
    assert app.text_input[0].value == edited_question
    assert app.text[0].value == f"Submitted question: {QUESTION}"
    # AppTest only sends draft form values to Streamlit on submission.
    app.run()

    backend.ask.assert_called_once_with(QUESTION, top_k=3)
    assert app.text[0].value == f"Submitted question: {QUESTION}"
    assert TEST_ANSWER in [element.value for element in app.markdown]

    submit_question(app, edited_question)

    assert backend.ask.call_count == 2
    backend.ask.assert_called_with(edited_question, top_k=3)
    assert app.text[0].value == f"Submitted question: {edited_question}"
    assert second_answer in [element.value for element in app.markdown]
    assert TEST_ANSWER not in [element.value for element in app.markdown]


@pytest.mark.parametrize("question", ["", " \t "])
def test_empty_questions_do_not_call_backend(backend, question):
    backend.ask = Mock()
    app = AppTest.from_file(str(APP_PATH)).run()

    submit_question(app, question)

    backend.ask.assert_not_called()
    assert app.warning[0].value == "Please enter a question."
    assert not app.error


@pytest.mark.parametrize(
    "response",
    [
        RAGResponse(
            QUESTION,
            TEST_ANSWER,
            [SourceReference("a", "test-a.pdf", "Deneme alıntısı.", 0.1)],
            has_context=False,
        ),
        RAGResponse(QUESTION, TEST_ANSWER, has_context=True),
    ],
)
def test_ungrounded_answer_is_suppressed(backend, response):
    backend.ask = Mock(return_value=response)
    app = AppTest.from_file(str(APP_PATH)).run()

    submit_question(app, QUESTION)

    assert not app.exception
    assert app.info[0].value == "No regulation sources were found for your question."
    assert TEST_ANSWER not in [element.value for element in app.markdown]
    assert not app.text
    assert not app.warning


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (None, "The question-answering service returned an invalid response."),
        (
            RAGResponse(
                QUESTION,
                " ",
                [SourceReference("a", "test-a.pdf", "Deneme alıntısı.", 0.1)],
                has_context=True,
            ),
            "Relevant sources were found, but an answer could not be generated.",
        ),
    ],
)
def test_unusable_responses_show_english_errors(backend, response, message):
    backend.ask = Mock(return_value=response)
    app = AppTest.from_file(str(APP_PATH)).run()

    submit_question(app, QUESTION)

    assert not app.exception
    assert [error.value for error in app.error] == [message]
    assert not app.main.expander


def test_missing_backend_is_reported_after_submission(backend):
    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.error

    submit_question(app, QUESTION)

    assert not app.exception
    assert app.error[0].value == "The question-answering service is currently unavailable."


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("private retrieval failure"), ConnectionError("private Ollama failure")],
)
def test_backend_errors_are_reported_in_english(backend, failure):
    backend.ask = Mock(side_effect=failure)
    app = AppTest.from_file(str(APP_PATH)).run()

    submit_question(app, QUESTION)
    app.run()

    backend.ask.assert_called_once()
    assert not app.exception
    assert app.error[0].value == (
        "An error occurred while retrieving sources or generating an answer with Ollama. "
        "Please try again."
    )
    assert not app.text
