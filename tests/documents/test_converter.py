"""Focused tests for PDF conversion using a mocked Docling converter."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from pathlib import Path

import pytest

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

    def convert(self, source: Path, **_: object) -> object:
        self.sources.append(source)
        return self.result


def write_pdf(tmp_path: Path, name: str = "regulation.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(PDF_BYTES)
    return path


def successful_result(markdown: str = MARKDOWN) -> SimpleNamespace:
    return SimpleNamespace(
        status="success",
        errors=[],
        document=FakeDocument(markdown),
    )


def test_convert_pdf_returns_parsed_document_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = write_pdf(tmp_path)
    fake_converter = FakeConverter(successful_result())
    monkeypatch.setattr(converter, "DocumentConverter", lambda: fake_converter)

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


def test_content_sha256_hashes_the_complete_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda: FakeConverter(successful_result()),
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
        lambda: FakeConverter(successful_result()),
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
        lambda: FakeConverter(successful_result()),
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
    result = SimpleNamespace(
        status="failure",
        errors=["unable to parse page 1"],
        document=None,
    )
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda: FakeConverter(result),
    )

    with pytest.raises(RuntimeError, match="unable to parse page 1"):
        convert_pdf(write_pdf(tmp_path))


def test_empty_docling_markdown_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        converter,
        "DocumentConverter",
        lambda: FakeConverter(successful_result("   ")),
    )

    with pytest.raises(ValueError, match="empty Markdown"):
        convert_pdf(write_pdf(tmp_path))
