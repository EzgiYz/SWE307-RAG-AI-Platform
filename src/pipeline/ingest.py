"""Document ingestion pipeline orchestration."""

from pathlib import Path
from time import perf_counter

from src.core.config import settings

from src.core.contracts import (
    ParsedDocument,
    TextChunk,
    IngestionResult,
)


class IngestionError(RuntimeError):
    """Raised when document ingestion fails."""


def _convert_pdf(
    pdf_path: Path,
) -> ParsedDocument:
    """Call the document conversion module."""

    try:
        from src.documents.converter import convert_pdf

    except ImportError as error:
        raise IngestionError(
            "PDF conversion module is not available."
        ) from error

    return convert_pdf(pdf_path)


def _chunk_document(
    document: ParsedDocument,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Call the document chunking module."""

    try:
        from src.chunking.splitter import chunk_document

    except ImportError as error:
        raise IngestionError(
            "Document chunking module is not available."
        ) from error

    return chunk_document(
        document,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def _index_chunks(
    chunks: list[TextChunk],
) -> int:
    """Call the vector indexing module."""

    try:
        from src.vectorstore.indexer import index_chunks

    except ImportError as error:
        raise IngestionError(
            "Vector indexing module is not available."
        ) from error

    return index_chunks(chunks)


def _validate_pdf(pdf_path: Path) -> Path:
    """Validate the input PDF file."""

    if not isinstance(pdf_path, (str, Path)):
        raise ValueError(
            "PDF path must be a string or Path."
        )

    path = Path(pdf_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            "PDF path must point to a file."
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    if path.stat().st_size == 0:
        raise ValueError(
            "PDF file is empty."
        )

    with path.open("rb") as file:
        header = file.read(5)

    if header != b"%PDF-":
        raise ValueError(
            "Invalid PDF file header."
        )

    return path


def _validate_document(
    document: ParsedDocument,
) -> None:
    """Validate the document conversion result."""

    if not isinstance(document, ParsedDocument):
        raise IngestionError(
            "Invalid parsed document."
        )

    if (
        not isinstance(document.document_id, str)
        or not document.document_id.strip()
    ):
        raise IngestionError(
            "Document ID is missing."
        )

    if (
        not isinstance(document.source, str)
        or not document.source.strip()
    ):
        raise IngestionError(
            "Document source is missing."
        )

    if (
        not isinstance(document.markdown, str)
        or not document.markdown.strip()
    ):
        raise IngestionError(
            "Converted document contains no text."
        )

    _validate_metadata(document.metadata)


def _validate_metadata(metadata: dict) -> None:
    """Ensure metadata follows shared contracts."""

    if not isinstance(metadata, dict):
        raise IngestionError(
            "Invalid metadata format."
        )

    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise IngestionError(
                "Invalid metadata key."
            )

        if not isinstance(
            value,
            (str, int, float, bool),
        ):
            raise IngestionError(
                f"Invalid metadata value: {key}"
            )


def _validate_chunks(
    chunks: list[TextChunk],
    document: ParsedDocument,
) -> None:
    """Validate chunks before indexing."""

    if not isinstance(chunks, list):
        raise IngestionError(
            "Invalid chunking result."
        )

    if not chunks:
        raise IngestionError(
            "No chunks were generated."
        )

    seen_ids = set()
    seen_indexes = set()

    for chunk in chunks:

        if not isinstance(chunk, TextChunk):
            raise IngestionError(
                "Invalid text chunk."
            )

        if (
            not isinstance(chunk.chunk_id, str)
            or not chunk.chunk_id.strip()
        ):
            raise IngestionError(
                "Chunk ID is missing."
            )

        if chunk.chunk_id in seen_ids:
            raise IngestionError(
                f"Duplicate chunk ID: {chunk.chunk_id}"
            )

        seen_ids.add(chunk.chunk_id)

        if chunk.document_id != document.document_id:
            raise IngestionError(
                "Chunk document ID mismatch."
            )

        if chunk.source != document.source:
            raise IngestionError(
                "Chunk source mismatch."
            )

        if (
            not isinstance(chunk.text, str)
            or not chunk.text.strip()
        ):
            raise IngestionError(
                "Chunk text is empty."
            )

        if (
            type(chunk.chunk_index) is not int
            or chunk.chunk_index < 0
        ):
            raise IngestionError(
                "Invalid chunk index."
            )

        if chunk.chunk_index in seen_indexes:
            raise IngestionError(
                "Duplicate chunk index."
            )

        seen_indexes.add(chunk.chunk_index)

        _validate_metadata(chunk.metadata)


def ingest_pdf(
    pdf_path: Path,
) -> IngestionResult:
    """Convert, chunk and index a PDF document."""

    started_at = perf_counter()

    path = _validate_pdf(pdf_path)

    # Stage 1: PDF conversion
    try:
        document = _convert_pdf(path)

        _validate_document(document)

    except Exception as error:
        raise IngestionError(
            f"PDF conversion failed: {error}"
        ) from error

    # Stage 2: Document chunking
    try:
        chunks = _chunk_document(
            document,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        _validate_chunks(
            chunks,
            document,
        )

    except Exception as error:
        raise IngestionError(
            f"Document chunking failed: {error}"
        ) from error

    # Stage 3: Vector indexing
    try:
        indexed_count = _index_chunks(chunks)

        if type(indexed_count) is not int:
            raise IngestionError(
                "Invalid indexed chunk count."
            )

        if indexed_count != len(chunks):
            raise IngestionError(
                "Incomplete indexing: "
                f"{indexed_count}/{len(chunks)} chunks."
            )

    except Exception as error:
        raise IngestionError(
            f"Vector indexing failed: {error}"
        ) from error

    return IngestionResult(
        document_id=document.document_id,
        source=document.source,
        chunk_count=len(chunks),
        indexed_count=indexed_count,
        elapsed_seconds=(
            perf_counter() - started_at
        ),
    )
