"""Exercise the question form using synthetic RAG responses."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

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
    sources = [
        SourceReference("c", "test-c.pdf", "İlk deneme alıntısı.", 0.3, "12", 7),
        SourceReference("a", "test-a.pdf", "İkinci deneme alıntısı.", 0.1, page=4),
        SourceReference("d", "test-d.pdf", "Üçüncü deneme alıntısı.", 0.4, article="3"),
        SourceReference("b", "test-b.pdf", "Dördüncü deneme alıntısı.", 0.2, article=" "),
    ]
    answer = f"{TEST_ANSWER} [Kaynak 1] [Kaynak 3]"
    backend.ask = Mock(return_value=RAGResponse(QUESTION, answer, sources, True))
    app = AppTest.from_file(str(APP_PATH)).run()
    app.text_input[0].set_value(QUESTION).run()
    backend.ask.assert_not_called()

    submit_question(app, f"  {QUESTION}  ")

    backend.ask.assert_called_once_with(QUESTION, top_k=5)
    assert not app.exception
    assert not app.error
    rendered = [element.value for element in app.main if element.type in {"text", "markdown"}]
    assert rendered[rendered.index(answer) - 1 :] == [
        f"Gönderilen soru: {QUESTION}",
        answer,
        "**Kaynak 1**",
        "test-c.pdf · Madde 12 · Sayfa 7",
        "İlk deneme alıntısı.",
        "**Kaynak 2**",
        "test-a.pdf · Sayfa 4",
        "İkinci deneme alıntısı.",
        "**Kaynak 3**",
        "test-d.pdf · Madde 3",
        "Üçüncü deneme alıntısı.",
        "**Kaynak 4**",
        "test-b.pdf",
        "Dördüncü deneme alıntısı.",
    ]

    app.run()
    app.file_uploader[0].upload("test.pdf", b"%PDF-1.7\ntest", "application/pdf").run()

    backend.ask.assert_called_once()
    assert answer in [element.value for element in app.markdown]
    assert "test-c.pdf · Madde 12 · Sayfa 7" in [element.value for element in app.text]


def test_editing_question_keeps_the_previous_submitted_question_with_its_answer(
    backend, monkeypatch
):
    monkeypatch.delenv("ENABLE_PDF_INGESTION", raising=False)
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
    assert app.text[0].value == f"Gönderilen soru: {QUESTION}"
    # AppTest only sends draft form values to Streamlit on submission.
    app.run()

    backend.ask.assert_called_once_with(QUESTION, top_k=5)
    assert app.text[0].value == f"Gönderilen soru: {QUESTION}"
    assert TEST_ANSWER in [element.value for element in app.markdown]

    submit_question(app, edited_question)

    assert backend.ask.call_count == 2
    backend.ask.assert_called_with(edited_question, top_k=5)
    assert app.text[0].value == f"Gönderilen soru: {edited_question}"
    assert second_answer in [element.value for element in app.markdown]
    assert TEST_ANSWER not in [element.value for element in app.markdown]


@pytest.mark.parametrize("question", ["", " \t "])
def test_empty_questions_do_not_call_backend(backend, question):
    backend.ask = Mock()
    app = AppTest.from_file(str(APP_PATH)).run()

    submit_question(app, question)

    backend.ask.assert_not_called()
    assert app.warning[0].value == "Lütfen bir soru yazın."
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
    assert app.info[0].value == "Sorunuzla ilgili bir yönetmelik kaynağı bulunamadı."
    assert TEST_ANSWER not in [element.value for element in app.markdown]
    assert not app.text


def test_missing_backend_is_reported_after_submission(backend):
    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.error

    submit_question(app, QUESTION)

    assert not app.exception
    assert app.error[0].value == "Soru yanıtlama altyapısı şu anda kullanılamıyor."


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("private retrieval failure"), ConnectionError("private Ollama failure")],
)
def test_backend_errors_are_reported_in_turkish(backend, failure):
    backend.ask = Mock(side_effect=failure)
    app = AppTest.from_file(str(APP_PATH)).run()

    submit_question(app, QUESTION)
    app.run()

    backend.ask.assert_called_once()
    assert not app.exception
    assert app.error[0].value == (
        "Kaynak araması veya Ollama ile yanıt üretimi sırasında bir hata oluştu. "
        "Lütfen tekrar deneyin."
    )
    assert not app.text
