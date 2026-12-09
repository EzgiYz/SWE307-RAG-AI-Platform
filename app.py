import logging
import os
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from src.core.contracts import IngestionResult, RAGResponse


PAGE_TITLE = "Sakarya University Regulation Assistant"
MAX_PDF_SIZE_MIB = 100
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MIB * 1024 * 1024
BACKEND_UNAVAILABLE = "The document processing service is currently unavailable."
PDF_INGESTION_RESTRICTED = "PDF indexing is restricted in this environment."
RAG_UNAVAILABLE = "The question-answering service is currently unavailable."
logger = logging.getLogger(__name__)


def ask_question(query: str) -> RAGResponse | str:
    try:
        from src.core.config import settings
        from src.pipeline.rag import ask
    except Exception:
        logger.exception("Could not load the question-answer backend")
        return RAG_UNAVAILABLE

    try:
        response = ask(query, top_k=settings.top_k)
    except (ImportError, NotImplementedError):
        logger.exception("Question-answer backend is unavailable")
        return RAG_UNAVAILABLE
    except Exception:
        logger.exception("Question answering failed")
        return (
            "An error occurred while retrieving sources or generating an answer with Ollama. "
            "Please try again."
        )

    if not isinstance(response, RAGResponse):
        return "The question-answering service returned an invalid response."
    return response


def show_question_response(submitted_question: str, response: RAGResponse) -> None:
    if not response.has_context or not response.sources:
        st.info("No regulation sources were found for your question.")
        return
    if not response.answer.strip():
        st.error("Relevant sources were found, but an answer could not be generated.")
        return

    st.subheader("Answer")
    st.text(f"Submitted question: {submitted_question}")
    st.markdown(response.answer)
    st.warning(
        "AI-generated answers may contain errors. "
        "Verify important information against official university regulations."
    )
    st.subheader("Retrieved Sources")
    st.caption(
        "Retrieved sources provide context for the answer. "
        "They do not independently verify the factual accuracy of AI-generated answers."
    )
    for number, source in enumerate(response.sources, start=1):
        with st.expander(f"Source {number}"):
            details = [source.source]
            if source.article and source.article.strip():
                details.append(f"Article {source.article.strip()}")
            if source.page is not None:
                details.append(f"Page {source.page}")
            st.text(" · ".join(details))
            st.markdown(source.excerpt.strip(), unsafe_allow_html=False)


def pdf_ingestion_enabled() -> bool:
    # Deployment-level feature switch for trusted local development and demos.
    # This setting provides neither authentication nor per-user authorization.
    return os.getenv("ENABLE_PDF_INGESTION", "").strip().lower() == "true"


def process_uploaded_pdf(uploaded_pdf: UploadedFile) -> IngestionResult | str:
    if not pdf_ingestion_enabled():
        return PDF_INGESTION_RESTRICTED

    try:
        from src.pipeline.ingest import ingest_pdf
    except Exception:
        logger.exception("Could not load the PDF ingestion backend")
        return BACKEND_UNAVAILABLE

    # Preserve the filename used in source metadata without accepting any directory.
    filename = PureWindowsPath(uploaded_pdf.name).name
    if (
        Path(filename).suffix.lower() != ".pdf"
        or Path(filename).is_reserved()
        or ":" in filename
    ):
        filename = "belge.pdf"

    try:
        with TemporaryDirectory(prefix="regulation-pdf-") as directory:
            pdf_path = Path(directory) / filename
            with uploaded_pdf.getbuffer() as contents:
                pdf_path.write_bytes(contents)
            result = ingest_pdf(pdf_path)
    except (ImportError, ConnectionError, NotImplementedError):
        logger.exception("PDF ingestion backend is unavailable")
        return BACKEND_UNAVAILABLE
    except Exception:
        logger.exception("PDF ingestion failed")
        return "An error occurred while processing the PDF. Please try again."

    if not isinstance(result, IngestionResult):
        return "The document processing service returned an invalid result."
    if result.indexed_count <= 0:
        return "No text chunks from the PDF could be indexed."
    if result.indexed_count != result.chunk_count:
        return f"Only {result.indexed_count} of {result.chunk_count} text chunks were indexed."
    return result


def clear_pdf_feedback() -> None:
    st.session_state.pop("pdf_ingestion_feedback", None)


st.set_page_config(page_title=PAGE_TITLE)
st.title(PAGE_TITLE)
st.write("Ask a question about Sakarya University regulations.")

with st.sidebar:
    st.header("About the Project")
    st.write("SWE307 RAG AI Platform is a course project that makes university regulations easier to access.")

with st.form("question_form"):
    question = st.text_input("Your question", placeholder="Enter your question")
    submitted = st.form_submit_button("Ask")

if submitted:
    query = question.strip()
    if query:
        st.session_state.submitted_question = query
        st.session_state.question_feedback = ask_question(query)
    else:
        st.session_state.pop("submitted_question", None)
        st.session_state.pop("question_feedback", None)
        st.warning("Please enter a question.")

question_feedback = st.session_state.get("question_feedback")
if isinstance(question_feedback, RAGResponse):
    submitted_question = st.session_state.get("submitted_question", question_feedback.query)
    show_question_response(submitted_question, question_feedback)
elif question_feedback:
    st.error(question_feedback)

st.header("Upload a Regulation PDF")
if not pdf_ingestion_enabled():
    clear_pdf_feedback()
    st.info(PDF_INGESTION_RESTRICTED)
else:
    uploaded_pdf = st.file_uploader(
        "Select a regulation PDF",
        type=["pdf"],
        max_upload_size=MAX_PDF_SIZE_MIB,
        on_change=clear_pdf_feedback,
    )

    can_process_pdf = False
    if uploaded_pdf is not None:
        st.text(f"File name: {uploaded_pdf.name}")
        st.text(f"File size: {uploaded_pdf.size} bytes")

        if uploaded_pdf.size == 0:
            st.error("Empty PDF files are not accepted.")
        elif uploaded_pdf.size > MAX_PDF_SIZE_BYTES:
            st.error(f"The PDF must be {MAX_PDF_SIZE_MIB} MiB or smaller.")
        else:
            can_process_pdf = True

    process_clicked = st.button("Process PDF", disabled=not can_process_pdf)
    if process_clicked and can_process_pdf:
        st.session_state.pdf_ingestion_feedback = process_uploaded_pdf(uploaded_pdf)

    if can_process_pdf:
        feedback = st.session_state.get("pdf_ingestion_feedback")
        if isinstance(feedback, IngestionResult):
            st.success(
                f"Text chunks indexed: {feedback.indexed_count}. "
                f"Processing time: {feedback.elapsed_seconds:.2f} seconds."
            )
        elif feedback:
            st.error(feedback)
