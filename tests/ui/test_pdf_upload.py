"""Exercise the PDF upload UI without running the ingestion backend."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from streamlit.runtime.uploaded_file_manager import UploadedFile
from streamlit.testing.v1 import AppTest

from src.core.contracts import IngestionResult


APP_PATH = Path(__file__).resolve().parents[2] / "app.py"
PDF_BYTES = b"%PDF-1.7\nmock upload"
RESTRICTED_MESSAGE = "PDF indexing is restricted in this environment."


@pytest.fixture
def backend(monkeypatch):
    module = ModuleType("src.pipeline.ingest")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.fixture
def select_pdf(monkeypatch):
    monkeypatch.setenv("ENABLE_PDF_INGESTION", "true")

    def upload(name="yonetmelik.pdf", content=PDF_BYTES):
        app = AppTest.from_file(str(APP_PATH)).run()
        app.file_uploader[0].upload(name, content, "application/pdf").run()
        return app

    return upload


def test_page_and_form_labels_are_in_english(select_pdf):
    filename = "yönetmelik.pdf"
    app = select_pdf(filename)

    assert not app.exception
    assert [title.value for title in app.title] == ["Sakarya University Regulation Assistant"]
    assert [element.value for element in app.main.markdown] == [
        "Ask a question about Sakarya University regulations."
    ]
    assert [heading.value for heading in app.main.header] == ["Upload a Regulation PDF"]
    assert [heading.value for heading in app.sidebar.header] == ["About the Project"]
    assert [element.value for element in app.sidebar.markdown] == [
        "SWE307 RAG AI Platform is a course project that makes university regulations easier to access."
    ]
    assert [field.label for field in app.text_input] == ["Your question"]
    assert app.text_input[0].proto.placeholder == "Enter your question"
    assert [button.label for button in app.button] == ["Ask", "Process PDF"]
    assert [uploader.label for uploader in app.file_uploader] == ["Select a regulation PDF"]
    assert [element.value for element in app.text] == [
        f"File name: {filename}",
        f"File size: {len(PDF_BYTES)} bytes",
    ]


@pytest.mark.parametrize("flag", [None, "false", "1"])
def test_ingestion_is_disabled_without_explicit_enablement(backend, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("ENABLE_PDF_INGESTION", raising=False)
    else:
        monkeypatch.setenv("ENABLE_PDF_INGESTION", flag)
    backend.ingest_pdf = Mock()

    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert [message.value for message in app.info] == [RESTRICTED_MESSAGE]
    assert not app.file_uploader
    assert [button.label for button in app.button] == ["Ask"]
    backend.ingest_pdf.assert_not_called()


def test_disabled_ingestion_ignores_stale_click_and_session_state(backend, monkeypatch, select_pdf):
    backend.ingest_pdf = Mock()
    app = select_pdf()
    app.button[1].click()
    app.session_state.pdf_ingestion_enabled = True
    app.session_state.pdf_ingestion_feedback = IngestionResult("old", "old.pdf", 3, 3)
    monkeypatch.setenv("ENABLE_PDF_INGESTION", "false")

    app.run()

    assert not app.exception
    assert app.info[0].value == RESTRICTED_MESSAGE
    assert not app.file_uploader
    assert not app.success
    assert "pdf_ingestion_feedback" not in app.session_state
    backend.ingest_pdf.assert_not_called()


def test_processing_entry_point_checks_the_flag_without_the_ui(backend, monkeypatch):
    monkeypatch.delenv("ENABLE_PDF_INGESTION", raising=False)
    backend.ingest_pdf = Mock()
    script = f"""
import runpy
from types import SimpleNamespace
import streamlit as st

process_pdf = runpy.run_path({str(APP_PATH)!r})["process_uploaded_pdf"]
upload = SimpleNamespace(name="test.pdf", getbuffer=lambda: memoryview({PDF_BYTES!r}))
st.text(process_pdf(upload))
"""

    app = AppTest.from_string(script).run()

    assert not app.exception
    assert app.text[0].value == RESTRICTED_MESSAGE
    backend.ingest_pdf.assert_not_called()


def test_ingestion_runs_on_click_and_feedback_survives_reruns(backend, select_pdf):
    def ingest(pdf_path):
        assert isinstance(pdf_path, Path)
        assert pdf_path.name == "yonetmelik.pdf"
        assert pdf_path.read_bytes() == PDF_BYTES
        return IngestionResult("id", pdf_path.name, 3, 3, 1.25)

    backend.ingest_pdf = Mock(side_effect=ingest)
    app = select_pdf("../../yonetmelik.pdf")
    backend.ingest_pdf.assert_not_called()

    app.button[1].click().run()

    backend.ingest_pdf.assert_called_once()
    pdf_path = backend.ingest_pdf.call_args.args[0]
    assert not pdf_path.parent.exists()
    assert not app.exception
    assert app.success[0].value == (
        "Text chunks indexed: 3. Processing time: 1.25 seconds."
    )

    app.run()
    backend.ingest_pdf.assert_called_once()
    assert len(app.success) == 1

    app.file_uploader[0].clear().upload(
        "yonetmelik.pdf", b"%PDF-1.7\nnew upload", "application/pdf"
    ).run()
    backend.ingest_pdf.assert_called_once()
    assert not app.success


def test_ingestion_unavailable_when_backend_has_no_function(backend, select_pdf):
    app = select_pdf()
    assert not app.error

    app.button[1].click().run()

    assert not app.exception
    assert not app.success
    assert app.error[0].value == "The document processing service is currently unavailable."


def test_ingestion_exception_cleans_up_file_and_shows_error(backend, select_pdf):
    backend.ingest_pdf = Mock(side_effect=RuntimeError("internal detail"))
    app = select_pdf()

    app.button[1].click().run()

    backend.ingest_pdf.assert_called_once()
    assert not backend.ingest_pdf.call_args.args[0].parent.exists()
    assert not app.exception
    assert not app.success
    assert app.error[0].value == "An error occurred while processing the PDF. Please try again."


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (None, "The document processing service returned an invalid result."),
        (IngestionResult("id", "yonetmelik.pdf", 3, 0), "No text chunks from the PDF could be indexed."),
        (IngestionResult("id", "yonetmelik.pdf", 3, 2), "Only 2 of 3 text chunks were indexed."),
    ],
)
def test_unsuccessful_results_show_no_success(backend, select_pdf, result, message):
    backend.ingest_pdf = Mock(return_value=result)
    app = select_pdf()

    app.button[1].click().run()

    assert not app.exception
    assert not app.success
    assert app.error[0].value == message


def test_empty_pdf_disables_processing(backend, select_pdf):
    backend.ingest_pdf = Mock()
    app = select_pdf(content=b"")

    assert app.button[1].proto.disabled
    assert app.error[0].value == "Empty PDF files are not accepted."
    backend.ingest_pdf.assert_not_called()


@pytest.mark.parametrize("extra_byte", [0, 1])
def test_pdf_size_limit_uses_mib(monkeypatch, select_pdf, extra_byte):
    original_init = UploadedFile.__init__

    def init_with_reported_size(uploaded_file, *args, **kwargs):
        original_init(uploaded_file, *args, **kwargs)
        uploaded_file.size = 100 * 1024 * 1024 + extra_byte

    monkeypatch.setattr(UploadedFile, "__init__", init_with_reported_size)
    app = select_pdf()

    assert app.button[1].proto.disabled == bool(extra_byte)
    if extra_byte:
        assert app.error[0].value == "The PDF must be 100 MiB or smaller."
    else:
        assert not app.error
