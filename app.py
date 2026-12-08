import logging
import os
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from src.core.contracts import IngestionResult, RAGResponse


PAGE_TITLE = "Sakarya Üniversitesi Yönetmelik Asistanı"
MAX_PDF_SIZE_MIB = 100
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MIB * 1024 * 1024
BACKEND_UNAVAILABLE = "Belge işleme altyapısı şu anda kullanılamıyor."
PDF_INGESTION_RESTRICTED = "PDF dosyalarını dizine ekleme bu ortamda kısıtlıdır."
RAG_UNAVAILABLE = "Soru yanıtlama altyapısı şu anda kullanılamıyor."
logger = logging.getLogger(__name__)


def ask_question(query: str) -> RAGResponse | str:
    try:
        from src.pipeline.rag import ask
    except Exception:
        logger.exception("Could not load the question-answer backend")
        return RAG_UNAVAILABLE

    try:
        response = ask(query, top_k=5)
    except (ImportError, NotImplementedError):
        logger.exception("Question-answer backend is unavailable")
        return RAG_UNAVAILABLE
    except Exception:
        logger.exception("Question answering failed")
        return (
            "Kaynak araması veya Ollama ile yanıt üretimi sırasında bir hata oluştu. "
            "Lütfen tekrar deneyin."
        )

    if not isinstance(response, RAGResponse):
        return "Soru yanıtlama altyapısı geçerli bir yanıt döndürmedi."
    return response


def show_question_response(submitted_question: str, response: RAGResponse) -> None:
    if not response.has_context or not response.sources:
        st.info("Sorunuzla ilgili bir yönetmelik kaynağı bulunamadı.")
        return
    if not response.answer.strip():
        st.error("İlgili kaynaklar bulundu ancak bir yanıt oluşturulamadı.")
        return

    st.subheader("Yanıt")
    st.text(f"Gönderilen soru: {submitted_question}")
    st.markdown(response.answer)
    st.subheader("Kaynaklar")
    for number, source in enumerate(response.sources, start=1):
        with st.container(border=True):
            st.markdown(f"**Kaynak {number}**")
            details = [source.source]
            if source.article and source.article.strip():
                details.append(f"Madde {source.article.strip()}")
            if source.page is not None:
                details.append(f"Sayfa {source.page}")
            st.text(" · ".join(details))
            st.text(source.excerpt.strip())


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
        return "PDF işlenirken bir hata oluştu. Lütfen tekrar deneyin."

    if not isinstance(result, IngestionResult):
        return "Belge işleme altyapısı geçerli bir sonuç döndürmedi."
    if result.indexed_count <= 0:
        return "PDF'den hiçbir metin parçası dizine eklenemedi."
    if result.indexed_count != result.chunk_count:
        return f"Metin parçalarının tamamı dizine eklenemedi ({result.indexed_count}/{result.chunk_count})."
    return result


def clear_pdf_feedback() -> None:
    st.session_state.pop("pdf_ingestion_feedback", None)


st.set_page_config(page_title=PAGE_TITLE)
st.title(PAGE_TITLE)
st.write("Sakarya Üniversitesi yönetmelikleriyle ilgili sorunuzu aşağıya yazabilirsiniz.")

with st.sidebar:
    st.header("Proje Hakkında")
    st.write("SWE307 RAG AI Platform, üniversite yönetmeliklerine erişimi kolaylaştırmayı amaçlayan bir ders projesidir.")

with st.form("question_form"):
    question = st.text_input("Sorunuz")
    submitted = st.form_submit_button("Sor")

if submitted:
    query = question.strip()
    if query:
        st.session_state.submitted_question = query
        st.session_state.question_feedback = ask_question(query)
    else:
        st.session_state.pop("submitted_question", None)
        st.session_state.pop("question_feedback", None)
        st.warning("Lütfen bir soru yazın.")

question_feedback = st.session_state.get("question_feedback")
if isinstance(question_feedback, RAGResponse):
    submitted_question = st.session_state.get("submitted_question", question_feedback.query)
    show_question_response(submitted_question, question_feedback)
elif question_feedback:
    st.error(question_feedback)

st.header("Yönetmelik PDF Yükleme")
if not pdf_ingestion_enabled():
    clear_pdf_feedback()
    st.info(PDF_INGESTION_RESTRICTED)
else:
    uploaded_pdf = st.file_uploader(
        "Yönetmelik PDF dosyasını seçin",
        type=["pdf"],
        max_upload_size=MAX_PDF_SIZE_MIB,
        on_change=clear_pdf_feedback,
    )

    can_process_pdf = False
    if uploaded_pdf is not None:
        st.text(f"Dosya adı: {uploaded_pdf.name}")
        st.text(f"Dosya boyutu: {uploaded_pdf.size} bayt")

        if uploaded_pdf.size == 0:
            st.error("Boş PDF dosyaları kabul edilmez.")
        elif uploaded_pdf.size > MAX_PDF_SIZE_BYTES:
            st.error(f"PDF dosyasının boyutu {MAX_PDF_SIZE_MIB} MiB'ı aşamaz.")
        else:
            can_process_pdf = True

    process_clicked = st.button("PDF'yi İşle", disabled=not can_process_pdf)
    if process_clicked and can_process_pdf:
        st.session_state.pdf_ingestion_feedback = process_uploaded_pdf(uploaded_pdf)

    if can_process_pdf:
        feedback = st.session_state.get("pdf_ingestion_feedback")
        if isinstance(feedback, IngestionResult):
            st.success(
                f"Dizine eklenen metin parçası sayısı: {feedback.indexed_count}. "
                f"İşlem süresi: {feedback.elapsed_seconds:.2f} saniye."
            )
        elif feedback:
            st.error(feedback)
