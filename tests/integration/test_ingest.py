"""Tests for document ingestion orchestration."""

from pathlib import Path
from unittest.mock import patch

import pytest

from src.core.config import settings
from src.core.contracts import IngestionResult

from src.pipeline.ingest import (
    ingest_pdf,
    IngestionError,
)

from tests.fixtures.mock_data import (
    mock_document,
    mock_chunks,
)


CONVERTER = "src.pipeline.ingest._convert_pdf"
CHUNKER = "src.pipeline.ingest._chunk_document"
INDEXER = "src.pipeline.ingest._index_chunks"


@pytest.fixture
def pdf_file(tmp_path):
    """Synthetic header-only file for mocked tests."""

    path = tmp_path / "synthetic_test.pdf"

    path.write_bytes(
        b"%PDF-1.4\nSynthetic test file\n%%EOF\n"
    )

    return path


def test_successful_ingestion(pdf_file):
    document = mock_document()
    chunks = mock_chunks()

    with (
        patch(
            CONVERTER,
            return_value=document,
        ) as converter,
        patch(
            CHUNKER,
            return_value=chunks,
        ) as chunker,
        patch(
            INDEXER,
            return_value=len(chunks),
        ) as indexer,
    ):
        result = ingest_pdf(pdf_file)

    assert isinstance(
        result,
        IngestionResult,
    )

    assert result.document_id == document.document_id
    assert result.source == document.source
    assert result.chunk_count == 3
    assert result.indexed_count == 3
    assert result.elapsed_seconds >= 0

    converter.assert_called_once_with(
        pdf_file.resolve()
    )

    chunker.assert_called_once_with(
        document,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    indexer.assert_called_once_with(chunks)


def test_missing_pdf(tmp_path):
    with patch(CONVERTER) as converter:

        with pytest.raises(FileNotFoundError):
            ingest_pdf(
                tmp_path / "missing.pdf"
            )

        converter.assert_not_called()


def test_directory_input(tmp_path):
    with pytest.raises(
        ValueError,
        match="point to a file",
    ):
        ingest_pdf(tmp_path)


def test_invalid_extension(tmp_path):
    path = tmp_path / "document.txt"
    path.write_text("Test")

    with pytest.raises(
        ValueError,
        match="Only PDF",
    ):
        ingest_pdf(path)


def test_empty_pdf(tmp_path):
    path = tmp_path / "empty.pdf"
    path.touch()

    with pytest.raises(
        ValueError,
        match="empty",
    ):
        ingest_pdf(path)


def test_invalid_pdf_header(tmp_path):
    path = tmp_path / "invalid.pdf"
    path.write_text("Not a PDF")

    with pytest.raises(
        ValueError,
        match="Invalid PDF file header",
    ):
        ingest_pdf(path)


@pytest.mark.parametrize(
    "value",
    [None, 123, []],
)
def test_invalid_pdf_path(value):
    with pytest.raises(ValueError):
        ingest_pdf(value)


def test_string_path_supported(pdf_file):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(
            CHUNKER,
            return_value=mock_chunks(),
        ),
        patch(
            INDEXER,
            return_value=3,
        ),
    ):
        result = ingest_pdf(str(pdf_file))

    assert result.indexed_count == 3


def test_conversion_failure(pdf_file):
    with (
        patch(
            CONVERTER,
            side_effect=RuntimeError(
                "Conversion unavailable"
            ),
        ),
        patch(CHUNKER) as chunker,
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="PDF conversion failed",
        ):
            ingest_pdf(pdf_file)

        chunker.assert_not_called()
        indexer.assert_not_called()


def test_invalid_document_result(pdf_file):
    with (
        patch(CONVERTER, return_value=None),
        patch(CHUNKER) as chunker,
    ):
        with pytest.raises(
            IngestionError,
            match="Invalid parsed document",
        ):
            ingest_pdf(pdf_file)

        chunker.assert_not_called()


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("document_id", "", "Document ID is missing"),
        ("source", "", "Document source is missing"),
        ("markdown", "", "contains no text"),
    ],
)
def test_invalid_document_fields(
    pdf_file,
    field,
    value,
    message,
):
    document = mock_document()
    setattr(document, field, value)

    with (
        patch(
            CONVERTER,
            return_value=document,
        ),
        patch(CHUNKER) as chunker,
    ):
        with pytest.raises(
            IngestionError,
            match=message,
        ):
            ingest_pdf(pdf_file)

        chunker.assert_not_called()


def test_chunking_failure(pdf_file):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(
            CHUNKER,
            side_effect=RuntimeError(
                "Chunking unavailable"
            ),
        ),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="Document chunking failed",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_empty_chunks(pdf_file):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(CHUNKER, return_value=[]),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="No chunks",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_invalid_chunking_result(pdf_file):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(CHUNKER, return_value=None),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="Invalid chunking result",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_invalid_chunk_type(pdf_file):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(
            CHUNKER,
            return_value=["invalid chunk"],
        ),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="Invalid text chunk",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_duplicate_chunk_ids(pdf_file):
    chunks = mock_chunks()
    chunks[1].chunk_id = chunks[0].chunk_id

    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(CHUNKER, return_value=chunks),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="Duplicate chunk ID",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("chunk_id", "", "Chunk ID is missing"),
        ("document_id", "wrong", "document ID mismatch"),
        ("source", "wrong.pdf", "source mismatch"),
        ("text", "   ", "Chunk text is empty"),
        ("chunk_index", -1, "Invalid chunk index"),
    ],
)
def test_invalid_chunk_fields(
    pdf_file,
    field,
    value,
    message,
):
    chunks = mock_chunks()
    setattr(chunks[0], field, value)

    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(CHUNKER, return_value=chunks),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match=message,
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_duplicate_chunk_index(pdf_file):
    chunks = mock_chunks()

    chunks[1].chunk_index = (
        chunks[0].chunk_index
    )

    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(CHUNKER, return_value=chunks),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="Duplicate chunk index",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_invalid_metadata(pdf_file):
    chunks = mock_chunks()
    chunks[0].metadata["invalid"] = ["list"]

    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(CHUNKER, return_value=chunks),
        patch(INDEXER) as indexer,
    ):
        with pytest.raises(
            IngestionError,
            match="Invalid metadata value",
        ):
            ingest_pdf(pdf_file)

        indexer.assert_not_called()


def test_indexing_failure(pdf_file):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(
            CHUNKER,
            return_value=mock_chunks(),
        ),
        patch(
            INDEXER,
            side_effect=RuntimeError(
                "Database unavailable"
            ),
        ),
    ):
        with pytest.raises(
            IngestionError,
            match="Vector indexing failed",
        ):
            ingest_pdf(pdf_file)


@pytest.mark.parametrize(
    "indexed_count",
    [0, 1, 2, -1, 4],
)
def test_incomplete_indexing(
    pdf_file,
    indexed_count,
):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(
            CHUNKER,
            return_value=mock_chunks(),
        ),
        patch(
            INDEXER,
            return_value=indexed_count,
        ),
    ):
        with pytest.raises(
            IngestionError,
            match="Incomplete indexing",
        ):
            ingest_pdf(pdf_file)


@pytest.mark.parametrize(
    "indexed_count",
    [None, True, "3", 3.0],
)
def test_invalid_indexed_count(
    pdf_file,
    indexed_count,
):
    with (
        patch(
            CONVERTER,
            return_value=mock_document(),
        ),
        patch(
            CHUNKER,
            return_value=mock_chunks(),
        ),
        patch(
            INDEXER,
            return_value=indexed_count,
        ),
    ):
        with pytest.raises(
            IngestionError,
            match="Invalid indexed chunk count",
        ):
            ingest_pdf(pdf_file)


def test_pipeline_execution_order(pdf_file):
    operations = []

    def convert(path):
        operations.append("convert")
        return mock_document()

    def chunk(document, **kwargs):
        operations.append("chunk")
        return mock_chunks()

    def index(chunks):
        operations.append("index")
        return len(chunks)

    with (
        patch(CONVERTER, side_effect=convert),
        patch(CHUNKER, side_effect=chunk),
        patch(INDEXER, side_effect=index),
    ):
        result = ingest_pdf(pdf_file)

    assert operations == [
        "convert",
        "chunk",
        "index",
    ]

    assert result.indexed_count == 3
