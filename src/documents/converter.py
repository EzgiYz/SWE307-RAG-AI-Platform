"""Convert PDF documents to the shared :class:`ParsedDocument` contract."""

from __future__ import annotations

import hashlib
from pathlib import Path

from docling.document_converter import DocumentConverter

from src.core.contracts import ParsedDocument


# Keep accidental uploads from consuming unbounded memory or converter work.
_MAX_PDF_SIZE_BYTES = 100 * 1024 * 1024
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


def _conversion_error(result: object) -> str:
    """Extract useful Docling errors without depending on a versioned type."""
    errors = getattr(result, "errors", None) or []
    if not errors:
        return "Docling returned a non-success status."
    return "; ".join(str(error) for error in errors)


def convert_pdf(pdf_path: Path) -> ParsedDocument:
    """Convert one validated PDF into a Markdown-backed ``ParsedDocument``.

    The content hash is based on the exact PDF bytes, so the same document has
    the same ID regardless of its temporary upload path. ``source`` is only the
    filename, avoiding machine-specific absolute paths in downstream metadata.
    """
    validated_path, file_size = _validate_pdf_path(pdf_path)
    content_hash = _hash_pdf_content(validated_path)

    try:
        converter = DocumentConverter()
        result = converter.convert(
            validated_path,
            raises_on_error=True,
            max_file_size=_MAX_PDF_SIZE_BYTES,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Docling failed to convert PDF {validated_path}: {exc}"
        ) from exc

    status = getattr(result, "status", None)
    status_value = getattr(status, "value", status)
    if status_value != "success":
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
    if not markdown:
        raise ValueError(
            f"Docling conversion produced empty Markdown for PDF {validated_path}."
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
