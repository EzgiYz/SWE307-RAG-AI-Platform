"""Convert PDF documents to the shared :class:`ParsedDocument` contract."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from src.core.contracts import ParsedDocument


# Keep accidental uploads from consuming unbounded memory or converter work.
_MAX_PDF_SIZE_BYTES = 100 * 1024 * 1024
_DEFAULT_MAX_PDF_PAGES = 200
_PDF_TIMEOUT_SECONDS = 120
_PDF_SIGNATURE = b"%PDF-"
_HASH_CHUNK_SIZE = 1024 * 1024


def _validate_pdf_path(pdf_path: Path) -> tuple[Path, int]:
    """Validate a PDF path and check its signature without buffering it."""
    if not isinstance(pdf_path, Path):
        raise TypeError("pdf_path must be a pathlib.Path.")
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"PDF path is not a regular file: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: {pdf_path}")

    try:
        file_size = pdf_path.stat().st_size
        if file_size == 0:
            raise ValueError(f"PDF file is empty: {pdf_path}")
        if file_size > _MAX_PDF_SIZE_BYTES:
            raise ValueError(
                f"PDF file exceeds the {_MAX_PDF_SIZE_BYTES} byte limit: {pdf_path}"
            )
        with pdf_path.open("rb") as file_handle:
            signature = file_handle.read(len(_PDF_SIGNATURE))
    except OSError as exc:
        raise OSError(f"Could not read PDF file {pdf_path}: {exc}") from exc

    if signature != _PDF_SIGNATURE:
        raise ValueError(f"File does not have a valid PDF signature: {pdf_path}")
    return pdf_path, file_size


def _hash_pdf_content(pdf_path: Path) -> str:
    """Hash every byte of a validated PDF in bounded-size chunks."""
    digest = hashlib.sha256()
    try:
        with pdf_path.open("rb") as file_handle:
            for chunk in iter(
                lambda: file_handle.read(_HASH_CHUNK_SIZE),
                b"",
            ):
                digest.update(chunk)
    except OSError as exc:
        raise OSError(f"Could not hash PDF file {pdf_path}: {exc}") from exc
    return digest.hexdigest()


def _conversion_error(result: ConversionResult) -> str:
    """Extract useful details from Docling's structured errors."""
    if not result.errors:
        return "Docling returned a non-success status."
    return "; ".join(error.error_message for error in result.errors)


def convert_pdf(pdf_path: Path) -> ParsedDocument:
    """Convert one validated PDF into a Markdown-backed ``ParsedDocument``.

    The content hash is based on the exact PDF bytes, so the same document has
    the same ID regardless of its temporary upload path. ``source`` is only the
    filename, avoiding machine-specific absolute paths in downstream metadata.
    Set ``PDF_MAX_PAGES`` to override the default document limit of 200 pages.
    """
    validated_path, file_size = _validate_pdf_path(pdf_path)
    try:
        max_pages = int(os.getenv("PDF_MAX_PAGES", str(_DEFAULT_MAX_PDF_PAGES)))
    except ValueError as exc:
        raise ValueError("PDF_MAX_PAGES must be a positive integer.") from exc
    if max_pages <= 0:
        raise ValueError("PDF_MAX_PAGES must be a positive integer.")

    content_hash = _hash_pdf_content(validated_path)

    timeout_message = (
        f"Docling timed out processing PDF {validated_path} "
        f"(configured processing timeout: {_PDF_TIMEOUT_SECONDS} seconds)."
    )
    try:
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=PdfPipelineOptions(document_timeout=_PDF_TIMEOUT_SECONDS)
                )
            }
        )
        # max_num_pages rejects over-limit inputs before conversion. Keep the
        # full default page range so accepted documents are processed in full.
        result = converter.convert(
            validated_path,
            raises_on_error=False,
            max_num_pages=max_pages,
            max_file_size=_MAX_PDF_SIZE_BYTES,
        )
    except TimeoutError as exc:
        raise TimeoutError(timeout_message) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Docling failed to convert PDF {validated_path}: {exc}"
        ) from exc

    if result.input.page_count > max_pages:
        raise ValueError(
            f"PDF page count ({result.input.page_count}) exceeds the configured "
            f"limit ({max_pages}) for {validated_path}."
        )
    if result.has_timeout_errors():
        raise TimeoutError(timeout_message)
    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(
            f"Docling could not convert PDF {validated_path}: "
            f"{_conversion_error(result)}"
        )

    try:
        markdown = result.document.export_to_markdown()
    except Exception as exc:
        raise RuntimeError(
            f"Docling produced no readable Markdown for PDF {validated_path}: {exc}"
        ) from exc

    if not isinstance(markdown, str):
        raise RuntimeError(
            f"Docling returned invalid Markdown for PDF {validated_path}."
        )
    markdown = markdown.strip()
    # Docling exports image placeholders as HTML comments. Ignore them only
    # when checking for text so valid documents keep their Markdown structure.
    visible_markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    if not any(character.isalnum() for character in visible_markdown):
        raise ValueError(
            f"Docling conversion produced no readable text in Markdown for PDF {validated_path}."
        )

    return ParsedDocument(
        document_id=f"sha256:{content_hash}",
        source=validated_path.name,
        markdown=markdown,
        metadata={
            "file_name": validated_path.name,
            "file_size_bytes": file_size,
            "content_sha256": content_hash,
            "file_type": "pdf",
        },
    )
