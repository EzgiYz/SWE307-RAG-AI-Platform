"""Focused tests for PDF conversion using a mocked Docling converter."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest
from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    InputFormat,
)
from docling.datamodel.document import ConversionResult, InputDocument

from src.documents import converter
from src.documents.converter import convert_pdf


PDF_BYTES = b"%PDF-1.7\nsynthetic PDF bytes for tests\n%%EOF\n"
MARKDOWN = "# Öğrenci İşleri\n\nMADDE 1 — Başvuru koşulları çığır açar."


class FakeDocument:
    def __init__(self, markdown: str) -> None:
        self.markdown = markdown

    def export_to_markdown(self) -> str:
        return self.markdown


class FakeConverter:
    def __init__(self, result: object) -> None:
        self.result = result
        self.sources: list[Path] = []
        self.options: dict[str, object] = {}

    def convert(self, source: Path, **options: object) -> object:
        self.sources.append(source)
        self.options = options
        return self.result


def write_pdf(tmp_path: Path, name: str = "regulation.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(PDF_BYTES)
    return path


def successful_result(markdown: str = MARKDOWN, page_count: int = 1) -> ConversionResult:
    return ConversionResult.model_construct(
        input=InputDocument.model_construct(page_count=page_count),
        status=ConversionStatus.SUCCESS,
        document=FakeDocument(markdown),
    )


def test_convert_pdf_returns_parsed_document_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PDF_MAX_PAGES", raising=False)
    pdf_path = write_pdf(tmp_path)
    fake_converter = FakeConverter(successful_result(page_count=200))
    converter_factory = Mock(return_value=fake_converter)
    monkeypatch.setattr(converter, "DocumentConverter", converter_factory)

    document = convert_pdf(pdf_path)

    assert document.source == "regulation.pdf"
    assert document.markdown == MARKDOWN
    assert document.document_id.startswith("sha256:")
    assert document.metadata == {
        "file_name": "regulation.pdf",
        "file_size_bytes": len(PDF_BYTES),
        "content_sha256": document.document_id.removeprefix("sha256:"),
        "file_type": "pdf",
    }
    assert fake_converter.sources == [pdf_path]
    assert fake_converter.options == {
        "raises_on_error": False,
        "max_num_pages": 200,
        "max_file_size": 100 * 1024 * 1024,
    }
    pdf_options = converter_factory.call_args.kwargs["format_options"][InputFormat.PDF]
    assert pdf_options.pipeline_options.document_timeout == 120


def test_content_sha256_hashes_the_complete_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda **_: FakeConverter(successful_result()),
    )
    pdf_path = write_pdf(tmp_path)

    document = convert_pdf(pdf_path)

    expected_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    assert document.metadata["content_sha256"] == expected_hash
    assert document.document_id == f"sha256:{expected_hash}"


def test_convert_pdf_preserves_turkish_unicode_and_headings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda **_: FakeConverter(successful_result()),
    )

    document = convert_pdf(write_pdf(tmp_path))

    assert "Öğrenci İşleri" in document.markdown
    assert "MADDE 1" in document.markdown
    assert "çığır" in document.markdown


def test_document_id_is_deterministic_for_same_pdf_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda **_: FakeConverter(successful_result()),
    )
    first_path = write_pdf(tmp_path, "first.pdf")
    second_path = tmp_path / "nested" / "second.pdf"
    second_path.parent.mkdir()
    second_path.write_bytes(PDF_BYTES)

    assert convert_pdf(first_path).document_id == convert_pdf(second_path).document_id


@pytest.mark.parametrize(
    ("name", "contents", "expected_exception"),
    [
        ("missing.pdf", None, FileNotFoundError),
        ("notes.txt", b"%PDF-1.7\n", ValueError),
        ("empty.pdf", b"", ValueError),
        ("corrupt.pdf", b"not a PDF", ValueError),
    ],
)
def test_invalid_pdf_inputs_are_rejected(
    tmp_path: Path,
    name: str,
    contents: bytes | None,
    expected_exception: type[Exception],
) -> None:
    path = tmp_path / name
    if contents is not None:
        path.write_bytes(contents)

    with pytest.raises(expected_exception):
        convert_pdf(path)


def test_docling_conversion_failure_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = successful_result()
    result.status = ConversionStatus.FAILURE
    result.errors = [
        ErrorItem(
            component_type=DoclingComponentType.PIPELINE,
            module_name="test",
            error_message="unable to parse page 1",
        )
    ]
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda **_: FakeConverter(result),
    )

    with pytest.raises(RuntimeError, match="unable to parse page 1"):
        convert_pdf(write_pdf(tmp_path))


@pytest.mark.parametrize("configured_limit, max_pages", [(None, 200), ("3", 3)])
def test_docling_rejects_documents_over_the_page_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_limit: str | None,
    max_pages: int,
) -> None:
    if configured_limit is None:
        monkeypatch.delenv("PDF_MAX_PAGES", raising=False)
    else:
        monkeypatch.setenv("PDF_MAX_PAGES", configured_limit)
    result = successful_result(page_count=max_pages + 1)
    result.status = ConversionStatus.FAILURE
    result.document = Mock()
    fake_converter = FakeConverter(result)
    monkeypatch.setattr(converter, "DocumentConverter", lambda **_: fake_converter)

    with pytest.raises(
        ValueError,
        match=rf"page count \({max_pages + 1}\) exceeds the configured limit \({max_pages}\)",
    ):
        convert_pdf(write_pdf(tmp_path))

    assert fake_converter.options["max_num_pages"] == max_pages
    result.document.export_to_markdown.assert_not_called()


@pytest.mark.parametrize("configured_limit", ["0", "-1", "two"])
def test_invalid_page_limit_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_limit: str,
) -> None:
    monkeypatch.setenv("PDF_MAX_PAGES", configured_limit)
    converter_factory = Mock()
    monkeypatch.setattr(converter, "DocumentConverter", converter_factory)

    with pytest.raises(ValueError, match="PDF_MAX_PAGES must be a positive integer"):
        convert_pdf(write_pdf(tmp_path))

    converter_factory.assert_not_called()


def test_docling_timeout_rejects_partial_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = successful_result()
    result.status = ConversionStatus.PARTIAL_SUCCESS
    result.document = Mock()
    result.errors = [
        ErrorItem(
            component_type=DoclingComponentType.PIPELINE,
            module_name="test",
            error_message="Pipeline stage timeout: processed 1/2 pages successfully.",
            category=FailureCategory.TIMEOUT,
        )
    ]
    monkeypatch.setattr(converter, "DocumentConverter", lambda **_: FakeConverter(result))

    with pytest.raises(TimeoutError, match="timed out.*120 seconds"):
        convert_pdf(write_pdf(tmp_path))

    result.document.export_to_markdown.assert_not_called()


def test_raised_docling_timeout_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = TimeoutError("internal timeout")
    fake_converter = Mock()
    fake_converter.convert.side_effect = failure
    monkeypatch.setattr(converter, "DocumentConverter", lambda **_: fake_converter)

    with pytest.raises(TimeoutError, match="timed out.*120 seconds") as error:
        convert_pdf(write_pdf(tmp_path))

    assert error.value.__cause__ is failure


@pytest.mark.parametrize(
    "markdown",
    [
        " \n\t ",
        "<!-- image -->",
        "\n<!-- image -->\n\n<!--\nimage\n-->\n",
        "<!-- image -->\n\n---",
    ],
)
def test_docling_markdown_without_readable_text_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    markdown: str,
) -> None:
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda **_: FakeConverter(successful_result(markdown)),
    )

    with pytest.raises(ValueError, match="no readable text"):
        convert_pdf(write_pdf(tmp_path))


def test_docling_markdown_preserves_regulation_text_and_image_placeholders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = (
        "# Öğrenci İşleri\n\n"
        "<!-- image -->\n\n"
        "**MADDE 1** — Öğrenciler başvurularını çevrim içi yapar."
    )
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda **_: FakeConverter(successful_result(markdown)),
    )

    document = convert_pdf(write_pdf(tmp_path))

    assert document.markdown == markdown
